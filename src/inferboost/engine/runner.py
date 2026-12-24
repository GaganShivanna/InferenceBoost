"""Forward passes that read and write *our* KV cache.

How the model talks to the cache
--------------------------------
HuggingFace decoder layers never own KV storage. Each attention layer calls
``past_key_values.update(key_states, value_states, layer_idx)`` with the
freshly projected (and already rotary-embedded) keys/values for the current
tokens, and attends over whatever tensors that call returns. That single call
is the seam we take over.

For every forward pass the runner builds a :class:`SlotCacheView`: a
``transformers.Cache`` subclass holding no tensors of its own, only the slot
ids and write positions for this batch. Its ``update`` scatters the new
keys/values into :class:`ContiguousKVCache` and returns the history the layer
should attend over. So the model computes attention exactly as it always
does -- same projections, same RoPE, same attention kernel -- while the bytes
live in buffers the engine allocates, sizes and frees.

The alternative, re-implementing the Llama/Qwen forward ourselves, would give
the same control at the cost of a second copy of every architecture and of
exact numerical parity with the reference backend, which is the M4 acceptance
criterion.

Positions and masks
-------------------
*Prefill* of a single sequence runs from an empty slot. We pass no
attention mask and the view reports an empty history, so transformers builds
precisely the causal mask it would build for ``generate()``'s first step, and
``update`` returns the new keys/values themselves -- again what HF's own
cache returns on its first call. Prefill is therefore numerically identical
to the reference. Several prefills can share one forward when
``optim.batched_prefill`` is on; that path uses an explicit 4-D mask.

*Decode* batches sequences of different lengths. Sequence ``i`` holds ``L_i``
cached tokens, so its new token sits at position ``L_i``:

* ``position_ids[i] = L_i`` drives RoPE, so each sequence sees its own
  absolute positions regardless of its neighbours;
* the new key/value is written at ``(slot_i, L_i)``;
* keys/values are gathered for all slots up to ``kv_len = max(L_i) + 1``;
* an explicit 4-D mask ``[batch, 1, 1, kv_len]`` allows position ``j`` for
  row ``i`` only if ``j <= L_i``.

Shorter sequences are thus right-padded *inside attention only*; the padding
columns come out of the softmax with weight exactly zero, so a sequence's
output does not depend on what else is in the batch. transformers returns a
ready 4-D mask unchanged, which is what makes this route supported rather
than a hack. The mask is boolean for SDPA and additive for eager attention.
FlashAttention-2 cannot take 4-D masks and is rejected up front.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Protocol

import torch
from transformers import Cache

from inferboost.engine.cuda_graphs import DecodeGraphPool
from inferboost.models.loader import LoadedModel


class KVStore(Protocol):
    """The runner's view of a KV cache: slot lengths plus scatter/gather."""

    lengths: list[int]
    dtype: torch.dtype
    device: torch.device
    max_model_len: int

    def write_prefill(
        self, layer: int, slot: int, keys: torch.Tensor, values: torch.Tensor
    ) -> None: ...

    def write_decode(
        self,
        layer: int,
        slots: torch.Tensor,
        positions: torch.Tensor,
        keys: torch.Tensor,
        values: torch.Tensor,
    ) -> None: ...

    def read(
        self, layer: int, slots: torch.Tensor, kv_len: int
    ) -> tuple[torch.Tensor, torch.Tensor]: ...


class SlotCacheView(Cache):
    """A per-forward adapter that routes HF's cache calls to our slot buffers."""

    def __init__(
        self,
        kv_cache: KVStore,
        slots: torch.Tensor,
        positions: torch.Tensor | None,
        kv_len: int,
        past_len: int,
        prefill_lengths: Sequence[int] | None = None,
    ) -> None:
        # No HF layers: all storage is ours. With an empty layer list the base
        # class sizes the mask from the query alone, which is exactly right
        # for a prefill into an empty slot.
        super().__init__(layers=[])
        self._kv = kv_cache
        self._slots = slots
        self._positions = positions
        self._kv_len = kv_len
        self._past_len = past_len
        self._prefill_lengths = None if prefill_lengths is None else list(prefill_lengths)
        self._prefill_slot = int(slots[0]) if positions is None else -1

    def update(  # type: ignore[override]
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        *args: Any,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self._positions is None:
            if self._prefill_lengths is None:
                self._kv.write_prefill(layer_idx, self._prefill_slot, key_states, value_states)
                return key_states, value_states
            for i, slot in enumerate(self._slots.tolist()):
                n = self._prefill_lengths[i]
                self._kv.write_prefill(
                    layer_idx, slot, key_states[i : i + 1, :, :n], value_states[i : i + 1, :, :n]
                )
            return key_states, value_states
        self._kv.write_decode(layer_idx, self._slots, self._positions, key_states, value_states)
        return self._kv.read(layer_idx, self._slots, self._kv_len)

    def get_seq_length(self, layer_idx: int = 0) -> int:
        return self._past_len

    @property
    def is_compileable(self) -> bool:
        return False


class ModelRunner:
    """Executes prefill and batched decode against the engine's KV cache."""

    def __init__(self, model: LoadedModel, kv_cache: KVStore, *, cuda_graphs: bool = False) -> None:
        self.model = model
        self.kv_cache = kv_cache
        self.device = model.device
        attn = str(getattr(model.model.config, "_attn_implementation", "sdpa"))
        if attn.startswith("flash_attention"):
            raise ValueError(
                f"attention implementation {attn!r} cannot take the per-sequence 4-D masks "
                "batched decode needs; use sdpa or eager"
            )
        self.uses_additive_mask = attn == "eager"
        self._additive_mask = self.uses_additive_mask
        # Paged gather is a Python loop over block tables; graphs cannot replay it.
        paged = hasattr(kv_cache, "block_size")
        self.cuda_graphs = bool(cuda_graphs and self.device.type == "cuda" and not paged)
        self._graph_pool: DecodeGraphPool | None = (
            DecodeGraphPool(self) if self.cuda_graphs else None
        )

    def _forward(self, **kwargs: Any) -> torch.Tensor:
        # Called through __call__ untyped: nn.Module's dynamic attributes make
        # the HF model opaque to mypy either way.
        module: Any = self.model.model
        with torch.inference_mode():
            out = module(use_cache=True, return_dict=True, **kwargs)
        logits: torch.Tensor = out.logits
        return logits

    def prefill(self, slot: int, token_ids: Sequence[int]) -> torch.Tensor:
        """Encode ``token_ids`` into an empty slot; return next-token logits ``[vocab]``.

        Also used to *recompute* a preempted sequence, in which case
        ``token_ids`` is its prompt plus everything generated so far.
        """
        n = len(token_ids)
        if n == 0:
            raise ValueError("cannot prefill an empty sequence")
        if n > self.kv_cache.max_model_len:
            raise ValueError(f"{n} tokens exceed max_model_len={self.kv_cache.max_model_len}")

        input_ids = torch.tensor([list(token_ids)], dtype=torch.long, device=self.device)
        position_ids = torch.arange(n, device=self.device).unsqueeze(0)
        view = SlotCacheView(
            self.kv_cache,
            slots=torch.tensor([slot], device=self.device),
            positions=None,
            kv_len=n,
            past_len=0,
        )
        # logits_to_keep=1 matches generate(): projecting only the last hidden
        # state onto the vocabulary is both cheaper and what keeps the lm_head
        # matmul shape (and so its rounding) identical to the reference.
        logits = self._forward(
            input_ids=input_ids,
            position_ids=position_ids,
            past_key_values=view,
            logits_to_keep=1,
        )
        self.kv_cache.lengths[slot] = n
        return logits[0, -1]

    def decode(self, slots: Sequence[int], token_ids: Sequence[int]) -> torch.Tensor:
        """Advance every sequence by one token; return logits ``[batch, vocab]``.

        ``token_ids[i]`` is the most recent token of the sequence in
        ``slots[i]``, not yet in the cache.
        """
        if len(slots) != len(token_ids) or not slots:
            raise ValueError("decode needs one token per slot and at least one slot")
        lengths = [self.kv_cache.lengths[s] for s in slots]
        if max(lengths) >= self.kv_cache.max_model_len:
            raise ValueError("a sequence has reached max_model_len; it should have finished")
        kv_len = max(lengths) + 1

        device = self.device
        slot_t = torch.tensor(list(slots), dtype=torch.long, device=device)
        pos_t = torch.tensor(lengths, dtype=torch.long, device=device)
        input_ids = torch.tensor([[t] for t in token_ids], dtype=torch.long, device=device)

        mask = self.decode_mask(pos_t, kv_len)

        if self._graph_pool is not None:
            logits = self._graph_pool.decode(slot_t, pos_t, input_ids, mask, kv_len)
        else:
            logits = self.run_decode_forward(slot_t, pos_t, input_ids, mask, kv_len)
        for s in slots:
            self.kv_cache.lengths[s] += 1
        return logits

    def decode_mask(self, positions: torch.Tensor, kv_len: int) -> torch.Tensor:
        """``[batch, 1, 1, kv_len]``: each row sees its own history and new token."""
        steps = torch.arange(kv_len, device=self.device)
        mask = (steps.unsqueeze(0) <= positions.unsqueeze(1))[:, None, None, :]
        if self._additive_mask:
            dtype = self.kv_cache.dtype
            mask = torch.zeros(mask.shape, dtype=dtype, device=self.device).masked_fill(
                ~mask, torch.finfo(dtype).min
            )
        return mask

    def precapture_graphs(self, max_batch: int) -> None:
        """Build every decode graph now. Only valid while no sequence is running."""
        if self._graph_pool is not None:
            self._graph_pool.precapture(max_batch)

    def run_decode_forward(
        self,
        slot_t: torch.Tensor,
        pos_t: torch.Tensor,
        input_ids: torch.Tensor,
        mask: torch.Tensor,
        kv_len: int,
    ) -> torch.Tensor:
        """One decode forward; static addresses so a CUDA graph can capture it."""
        view = SlotCacheView(
            self.kv_cache, slots=slot_t, positions=pos_t, kv_len=kv_len, past_len=kv_len - 1
        )
        logits = self._forward(
            input_ids=input_ids,
            position_ids=pos_t.unsqueeze(1),
            attention_mask=mask,
            past_key_values=view,
        )
        return logits[:, -1]

    def prefill_batch(
        self, slots: Sequence[int], token_ids_list: Sequence[Sequence[int]]
    ) -> torch.Tensor:
        """Prefill several sequences in one forward; return logits ``[batch, vocab]``.

        Prompts are right-padded. A 4-D mask keeps pad positions out of
        attention, and we read logits at each sequence's last real token so
        padding does not change the sampled token. One-sequence prefills still
        go through :meth:`prefill` so the M4 numerical path is untouched.
        """
        if len(slots) != len(token_ids_list) or not slots:
            raise ValueError("prefill_batch needs one prompt per slot and at least one slot")
        lengths = [len(ids) for ids in token_ids_list]
        if min(lengths) == 0:
            raise ValueError("cannot prefill an empty sequence")
        max_n = max(lengths)
        if max_n > self.kv_cache.max_model_len:
            raise ValueError(f"{max_n} tokens exceed max_model_len={self.kv_cache.max_model_len}")

        device = self.device
        batch = len(slots)
        input_ids = torch.zeros(batch, max_n, dtype=torch.long, device=device)
        position_ids = torch.zeros(batch, max_n, dtype=torch.long, device=device)
        for i, ids in enumerate(token_ids_list):
            n = lengths[i]
            input_ids[i, :n] = torch.tensor(list(ids), dtype=torch.long, device=device)
            position_ids[i, :n] = torch.arange(n, device=device)

        length_t = torch.tensor(lengths, dtype=torch.long, device=device)
        q_idx = torch.arange(max_n, device=device)
        k_idx = torch.arange(max_n, device=device)
        causal = q_idx.view(1, 1, max_n, 1) >= k_idx.view(1, 1, 1, max_n)
        # Mask padded keys only. Also masking the padded *queries* would leave rows
        # with nothing to attend to, which the CUDA attention kernels turn into
        # NaN; the outputs at those positions are never read anyway.
        valid_k = k_idx.view(1, 1, 1, max_n) < length_t.view(batch, 1, 1, 1)
        mask = causal & valid_k
        if self._additive_mask:
            dtype = self.kv_cache.dtype
            mask = torch.zeros(mask.shape, dtype=dtype, device=device).masked_fill(
                ~mask, torch.finfo(dtype).min
            )

        view = SlotCacheView(
            self.kv_cache,
            slots=torch.tensor(list(slots), dtype=torch.long, device=device),
            positions=None,
            kv_len=max_n,
            past_len=0,
            prefill_lengths=lengths,
        )
        # Project only positions that end some prompt. Logits for every padded
        # position would be gigabytes on a full batch of long prompts.
        ends = sorted({n - 1 for n in lengths})
        logits = self._forward(
            input_ids=input_ids,
            position_ids=position_ids,
            attention_mask=mask,
            past_key_values=view,
            logits_to_keep=torch.tensor(ends, dtype=torch.long, device=device),
        )
        for slot, n in zip(slots, lengths, strict=True):
            self.kv_cache.lengths[slot] = n
        last = torch.tensor([ends.index(n - 1) for n in lengths], device=device)
        return logits[torch.arange(batch, device=device), last]
