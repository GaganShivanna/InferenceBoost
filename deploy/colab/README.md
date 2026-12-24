# Running on Google Colab

Every GPU number in this repo (benchmarks, profiles, the fp32 CUDA quality
reference, the `-m gpu` tests) is produced by one notebook,
[`inferboost_colab.ipynb`](inferboost_colab.ipynb), on a free-tier T4. The
repo is private, so Colab clones it with a token stored as a Colab secret.

## One-time setup

1. **Create a GitHub token.** GitHub > Settings > Developer settings >
   Personal access tokens > Fine-grained tokens > Generate new token.
   Repository access: *Only select repositories* > `InferenceBoost`.
   Repository permissions: **Contents: Read and write** (Metadata: read-only
   is added automatically). Nothing else. Pick a short expiry.
2. **Add it to Colab.** In any Colab notebook, open the key icon in the left
   sidebar ("Secrets"), add a secret named `GITHUB_TOKEN` with the token as
   its value, and switch on **Notebook access** for it. Secrets are stored per
   Google account, so this is done once.
3. **Optional: `HF_TOKEN`.** The model is public, so this only avoids
   anonymous Hugging Face rate limits. Add it the same way if you have one.

## vLLM comparison (A100)

[`inferboost_vs_vllm.ipynb`](inferboost_vs_vllm.ipynb) is separate from the
notebook below, because vLLM needs a different torch from the one Colab ships.
Rehearse it on a free T4, then run it on an A100 for the numbers to quote. The
steps below are for `inferboost_colab.ipynb`, on a T4.

## Each run

1. Open
   <https://colab.research.google.com/github/GaganShivanna/InferenceBoost/blob/main/deploy/colab/inferboost_colab.ipynb>.
   Colab asks you to authorise GitHub the first time, since the repo is
   private. If the repo lives under another account, change the owner in the
   URL and in the notebook's `GITHUB_OWNER`.
2. **Runtime > Change runtime type > T4 GPU > Save.**
3. **Runtime > Run all.** If Colab asks whether the notebook may read your
   secrets, allow it. Keep the tab open and do not run anything else on the
   runtime while the benchmark and profile cells run. End to end is about
   **1.5-2 hours** on a T4 with default flags: setup, tests and the quality
   reference ~10 min, M1 ~25-35 min, M5 ~45-55 min, M7 ~5 min, M8 ~15-20 min,
   M10 TensorRT-LLM install+build ~10-30 min (skip only if the wheel/compile
   fails). `RUN_M10` is on by default; `RUN_M9` is off (see above). Set
   `RUN_M5` / `RUN_M7` / `RUN_M8` / `RUN_M9` / `RUN_M10` to False to skip those stages;
   `RUN_NSYS = True` adds an optional Nsight Systems capture.
4. The last cell prints the branch it pushed, `colab-results/<run_id>`. Merge
   it locally:

   ```bash
   git fetch origin && git merge origin/colab-results/<run_id>
   ```

The notebook never pushes to `main`. It commits only
`results/<run_id>/{manifest.json,summary.json,requests.jsonl}` for the M1 and
M5 runs, `results/<run_id>/manifest.json`,
`profiles/profile_summary.json` and `profiles/*/key_averages*.txt` for the
M7 profile, `eval/references/*.cuda.json`, and
`docs/benchmarks/{m1-baseline,m5-batching,m7-profile}.md` with the M1/M5
latency plots. Runs are written to `/content/inferboost_staging/results/`
first and copied into the checkout at commit time, so no run's manifest
records the previous run's output as a dirty tree. Chrome traces are not
committed; download them from that staging directory in the Files pane.

## Why it installs the way it does

Colab ships Python 3.13 with a CUDA build of torch matched to its driver.
`pyproject.toml` admits 3.13 for that reason (local development stays on
3.12). The notebook installs with a pip constraints file pinning the
preinstalled torch version, then asserts the version is unchanged and CUDA is
visible, so no dependency can silently swap in a CPU-only wheel.
