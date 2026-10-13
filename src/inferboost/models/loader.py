"""Model and tokenizer loading.

Loading is centralised for two reasons. First, dtype and device placement must
be decided in exactly one place so the manifest can record what was actually
used rather than what was requested. Second, the KV cache in M4 needs the
model's attention geometry (layers, KV heads, head dimension), and reading
those off a HuggingFace config is fiddly enough -- especially with grouped
query attention -- that it should not be duplicated across call sites.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import torch
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
    GenerationConfig,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)

from inferboost.config import AppConfig
from inferboost.device import DeviceCapabilities, detect, dtype_name, resolve_dtype

logger = logging.getLogger(__name__)

#: Every ``generate()`` option that changes which token is picked, at the value
#: that makes it a no-op. ``None`` is the only "off" for several of them.
_NEUTRAL_GENERATION_KWARGS: dict[str, Any] = {
    "do_sample": False,
    "num_beams": 1,
    "num_beam_groups": 1,
    "num_return_sequences": 1,
    "penalty_alpha": None,
    "dola_layers": None,
    "guidance_scale": None,
    "repetition_penalty": 1.0,
    "encoder_repetition_penalty": 1.0,
    "no_repeat_ngram_size": 0,
    "encoder_no_repeat_ngram_size": 0,
    "bad_words_ids": None,
    "sequence_bias": None,
    "min_length": 0,
    "min_new_tokens": None,
    "forced_bos_token_id": None,
    "forced_eos_token_id": None,
    "exponential_decay_length_penalty": None,
    "suppress_tokens": None,
    "begin_suppress_tokens": None,
    "remove_invalid_values": False,
    "renormalize_logits": False,
    "watermarking_config": None,
}

#: The sampling-only warpers. ``generate()`` ignores them when ``do_sample`` is
#: off, and logs a warning if they are set explicitly then, so they are only
#: neutralised for sampled requests.
_NEUTRAL_SAMPLING_KWARGS: dict[str, Any] = {
    "temperature": 1.0,
    "top_k": 0,
    "top_p": 1.0,
    "min_p": None,
    "top_h": None,
    "typical_p": 1.0,
    "epsilon_cutoff": 0.0,
    "eta_cutoff": 0.0,
}


@dataclass(frozen=True)
class ModelArchitecture:
    """The attention geometry a KV cache needs to size itself."""

    num_layers: int
    num_attention_heads: int
    num_kv_heads: int
    head_dim: int
    hidden_size: int
    vocab_size: int
    max_position_embeddings: int

    @property
    def uses_grouped_query_attention(self) -> bool:
        return self.num_kv_heads < self.num_attention_heads

    def kv_bytes_per_token(self, dtype: torch.dtype) -> int:
        """Bytes of KV cache one token occupies across all layers.

        Multiplied by two for the key and value tensors. This is the number
        that decides how many concurrent sequences fit in VRAM, so it is worth
        computing from the config rather than guessing.
        """
        element_size = torch.empty(0, dtype=dtype).element_size()
        return 2 * self.num_layers * self.num_kv_heads * self.head_dim * element_size

    @classmethod
    def from_hf_config(cls, config: Any) -> ModelArchitecture:
        num_heads = int(config.num_attention_heads)
        hidden = int(config.hidden_size)

        # Multi-head attention configs omit num_key_value_heads entirely; GQA
        # configs set it below num_attention_heads. Defaulting to num_heads
        # gives the right answer for both.
        num_kv_heads = int(getattr(config, "num_key_value_heads", None) or num_heads)

        # Most models derive head_dim from hidden_size, but some (Qwen3,
        # Gemma) state it explicitly and it does not match the division.
        head_dim = int(getattr(config, "head_dim", None) or hidden // num_heads)

        return cls(
            num_layers=int(config.num_hidden_layers),
            num_attention_heads=num_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            hidden_size=hidden,
            vocab_size=int(config.vocab_size),
            max_position_embeddings=int(getattr(config, "max_position_embeddings", 2048)),
        )


@dataclass
class LoadedModel:
    """A model ready to run, with the facts about how it was loaded."""

    model: PreTrainedModel
    tokenizer: PreTrainedTokenizerBase
    architecture: ModelArchitecture
    dtype: torch.dtype
    device: torch.device
    caps: DeviceCapabilities
    name: str
    max_model_len: int

    @property
    def generate(self) -> Any:
        """HuggingFace's ``generate``.

        Resolved dynamically because ``nn.Module.__getattr__`` makes static
        analysis see it as ``Tensor | Module``. Going through this property
        keeps the escape hatch in one place instead of at every call site,
        and still respects monkeypatching of the underlying model.
        """
        return self.model.generate

    def plain_generation_kwargs(self, **overrides: Any) -> dict[str, Any]:
        """``generate()`` kwargs for plain decoding, plus ``overrides``.

        A checkpoint's ``generation_config`` fills in every option the caller
        leaves unset, and it applies logits processors such as
        ``repetition_penalty`` even under greedy (Qwen2.5-Instruct ships 1.1,
        top_k 20, top_p 0.8). So every option that affects token choice is
        passed explicitly. Kwargs rather than a ``GenerationConfig`` object:
        ``generate()`` back-fills a passed config's ``None`` fields from the
        model's, but applies kwargs last, so only kwargs can switch an option
        back off to ``None``.
        """
        neutral = dict(_NEUTRAL_GENERATION_KWARGS)
        if overrides.get("do_sample"):
            neutral.update(_NEUTRAL_SAMPLING_KWARGS)
        # Options this transformers version lacks would fall through to the
        # model's forward() as unknown kwargs.
        known = GenerationConfig()
        kwargs = {k: v for k, v in neutral.items() if hasattr(known, k)}
        kwargs["pad_token_id"] = self.tokenizer.pad_token_id
        kwargs.update(overrides)
        return kwargs

    @property
    def eos_token_ids(self) -> set[int]:
        """Every id that should terminate generation.

        Chat-tuned models routinely end turns with a token that is not the
        base EOS (Qwen uses ``<|im_end|>``), and generation_config lists them.
        Missing one produces runs that never stop until max_tokens, which
        quietly doubles every latency number in a benchmark.
        """
        ids: set[int] = set()
        eos = self.tokenizer.eos_token_id
        if eos is not None:
            ids.add(int(eos))

        gen_eos = getattr(self.model.generation_config, "eos_token_id", None)
        if isinstance(gen_eos, int):
            ids.add(gen_eos)
        elif isinstance(gen_eos, list | tuple):
            ids.update(int(i) for i in gen_eos)
        return ids

    def encode(self, text: str) -> list[int]:
        return list(self.tokenizer(text, add_special_tokens=True)["input_ids"])

    def decode(self, token_ids: list[int], skip_special_tokens: bool = True) -> str:
        return str(self.tokenizer.decode(token_ids, skip_special_tokens=skip_special_tokens))

    def decode_delta(
        self, previous_ids: list[int], new_id: int, previous_text: str, lookback: int = 8
    ) -> str:
        """Text added by ``new_id``, without decoding the whole output.

        A few tokens of lookback cover multi-byte pieces that only become
        valid UTF-8 once the next token arrives. If the suffix decode disagrees
        with a full decode (rare tokenizer edge), fall back to the full string.
        """
        start = max(0, len(previous_ids) - lookback)
        stem_ids = previous_ids[start:]
        stem = self.decode(stem_ids)
        extended = self.decode([*stem_ids, new_id])
        if extended.startswith(stem):
            return extended[len(stem) :]
        full = self.decode([*previous_ids, new_id])
        if full.startswith(previous_text):
            return full[len(previous_text) :]
        return full[len(previous_text) :] if len(full) >= len(previous_text) else full

    def describe(self) -> str:
        arch = self.architecture
        gqa = (
            f" gqa({arch.num_attention_heads}->{arch.num_kv_heads})"
            if arch.uses_grouped_query_attention
            else ""
        )
        return (
            f"{self.name} dtype={dtype_name(self.dtype)} device={self.device} "
            f"layers={arch.num_layers}{gqa} max_len={self.max_model_len}"
        )


def load_model(config: AppConfig, caps: DeviceCapabilities | None = None) -> LoadedModel:
    """Load the configured model and tokenizer onto the resolved device."""
    caps = caps or detect(config.device)
    dtype = resolve_dtype(config.model.dtype, caps)
    device = torch.device(caps.torch_device)

    model_name = config.model.name
    tokenizer_name = config.model.tokenizer or model_name

    logger.info("loading %s as %s on %s", model_name, dtype_name(dtype), device)

    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_name,
        revision=config.model.revision,
        cache_dir=config.model.cache_dir,
        trust_remote_code=config.model.trust_remote_code,
    )
    # Batched HF generation needs a pad token. Most causal LMs ship without
    # one; reusing EOS is the convention and is safe because padding is always
    # masked out.
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    # Decoder-only models must be left-padded, otherwise generation continues
    # from pad tokens and produces garbage for every sequence but the longest.
    tokenizer.padding_side = "left"

    hf_config = AutoConfig.from_pretrained(
        model_name,
        revision=config.model.revision,
        cache_dir=config.model.cache_dir,
        trust_remote_code=config.model.trust_remote_code,
    )
    architecture = ModelArchitecture.from_hf_config(hf_config)

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        revision=config.model.revision,
        cache_dir=config.model.cache_dir,
        trust_remote_code=config.model.trust_remote_code,
        dtype=dtype,
        attn_implementation=_attn_implementation(config, caps),
    )
    model.to(device)  # type: ignore[arg-type]  # transformers' decorator loses the overload
    model.eval()
    from inferboost.models.compile import apply_compile
    from inferboost.models.quantize import apply_quantization

    apply_quantization(model, config.optim.quantization)
    model = apply_compile(model, config, caps)

    max_model_len = min(config.model.max_model_len, architecture.max_position_embeddings)
    if max_model_len < config.model.max_model_len:
        logger.warning(
            "max_model_len clamped from %d to %d by the model's position embeddings",
            config.model.max_model_len,
            max_model_len,
        )

    loaded = LoadedModel(
        model=model,
        tokenizer=tokenizer,
        architecture=architecture,
        dtype=dtype,
        device=device,
        caps=caps,
        name=model_name,
        max_model_len=max_model_len,
    )
    logger.info("loaded %s", loaded.describe())
    return loaded


def _attn_implementation(config: AppConfig, caps: DeviceCapabilities) -> str:
    """Map the configured attention choice onto a HuggingFace implementation name."""
    requested = config.optim.attention
    if requested == "auto":
        return "sdpa"
    if requested in {"flash", "mem_efficient"}:
        if "flash" not in caps.attention_backends:
            logger.warning(
                "attention=%s is unavailable on %s; using sdpa", requested, caps.describe()
            )
            return "sdpa"
        return "flash_attention_2" if requested == "flash" else "sdpa"
    if requested == "math":
        return "eager"
    return "sdpa"
