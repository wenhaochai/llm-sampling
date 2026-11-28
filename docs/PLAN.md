# llm-sampling: plan

**One sentence (to be earned):** _not yet._

**2026-11-28 02:xx ET, owner: the project is now a Pumpkin task in FrontierCS2 format** (docs/TASK_DESIGN.md):
the agent submits a sampling algorithm for Inkling 2 Mini, run end to end by the judge, scored by accuracy at a fixed
token budget. The Qwen manual line (E0/E1 below) is stopped (owner popup 「批准」). The analysis below stays as background.

## Anchor
Karan & Du, *Reasoning with Sampling* (arXiv 2510.14901). Target p(x)^α, α=4, sampled by block-wise Metropolis-Hastings:
proposal = base model at temperature 1/α, resample a random suffix, T_max=3072, 16 blocks of 192 tokens, 10 MH steps per block.
Qwen2.5-Math-7B, MATH500: base (τ=1) 0.496, low-temp (τ=0.25) 0.690, power sampling 0.748, GRPO 0.785.
Code: github.com/aakaran/reasoning-with-sampling @ 720a8e9 (cloned to `third_party/`, gitignored).

## What the MH step actually selects (derivation, 2026-11-28)
With proposal q(x_t|x_<t) = p(x_t|x_<t)^α / Z_t, Z_t = Σ_v p(v|x_<t)^α, the MH log-ratio for a suffix resampled from index m is

    log r = Σ_{t≥m} log Z_t(x') − Σ_{t≥m} log Z_t(x),      log Z_t = (1−α) · H_α(p(·|x_<t))

so the chain accepts the suffix whose path passes through lower total Rényi-α entropy. Power sampling = low-temperature
samples plus a filter for "confident paths". log Z_t ≤ 0, so the sum also prefers shorter suffixes.
This is exact for the released code (its `log_r` reduces to this identity). Known already: Power-SMC (2602.10273) states
the same identity for SMC weights; "A Critical Look" (2610.13653) shows MH at α=4 acts as likelihood hill-climbing.

## Things in the released code that matter
1. `random.seed(0)` is fixed; `--seed` is never used to seed anything (torch sampling stays unseeded, so seeds still differ).
2. If a proposal stops at EOS before the current length, `log_r` compares the proposal against only the first part of the
   current suffix; the current's tail is dropped from the ratio. The chain then targets something other than p^α.
3. The baselines are one sample each (τ=1, τ=0.25). There is no compute-matched baseline: power sampling uses ~8.8× the
   tokens of one sample (paper's own estimate), and HF `generate` runs one sequence at a time with no batching.

## Literature (digest 2026-11-28, details in LOG.md)
- Independent reruns of KD's MH on Qwen2.5-Math-7B give 71.4±0.6 (2605.04542) and 72.1–73.1 (2605.30327), not 74.8.
  Several papers copy 74.8 without rerunning.
- Matched-compute evidence conflicts across papers: SC@16 0.789 > MH 0.748 (2601.21590); τ-BoN@4 by mean log p 0.756 >
  rerun MH 0.714 (2605.04542); BoN@64 by log p 71.4 < Power-SMC 76.1 (2602.10273). Mean vs sum ranking: 67.2 vs 62.6.
- No paper runs KD's MH, greedy, a temperature grid, BoN-mean/sum and SC in one codebase and one grader at matched tokens
  with CIs. Greedy appears in none.
- Zenn & Geiping (2606.27359): log p predicts correctness across prompts, not across samples of one prompt.
  So the gain may come from avoiding broken samples (no answer, truncation, loops), not from ranking good reasoning.

## The question
Does power sampling beat a compute-matched, verifier-free baseline from the same base model, and which property of the
selected sequence carries the gain?

Hypotheses, each with a prediction written before any run:
- **H0 (reproduction).** Authors' code, Qwen2.5-Math-7B, MATH500, 1 seed: power 0.73–0.76, τ=0.25 0.67–0.70, τ=1 0.48–0.52.
- **H1 (matched compute).** Best-of-9 τ=0.25 samples ranked by Σ log Z_t (the MH criterion) or by log p reaches ≥ 0.73.
  Majority vote over 9 τ=0.25 samples reaches ~0.78 (needs answer extraction, so not fully general; reported as reference).
- **H2 (mechanism, the sharp one).** The gain over a τ=0.25 sample is avoiding broken samples (no boxed answer, cut at
  3072 tokens, repetition loops), not picking better reasoning among well-formed ones. Prediction: ≥ 60% of the τ=0.25
  failures that power sampling fixes are broken samples; restricted to well-formed samples, within-prompt log p (or Σ log Z)
  has AUROC ≤ 0.6 for correctness; a "discard broken, then pick any" baseline closes most of the gap.
- **H3 (cost).** A batched vLLM implementation reproduces the authors' accuracy within seed noise at ≥ 20× less GPU time.

## Steps
1. Setup (Qwen line, stopped; env deleted 2026-11-28): env `envs/llm-sampling` (vLLM 0.11.0), models in the HF cache (Qwen2.5-Math-7B, -1.5B, GRPO ckpt
   `stellalisy/rethink_rlvr_reproduce-ground_truth-qwen2.5_math_7b-lr5e-7-kl0.00-step150`).
2. E1 baselines (cheap, one smoke-size job): greedy; τ ∈ {0.25, 0.5, 0.7, 1.0} × 16 samples; per-sample log p and
   per-token log Z (α=4); score pass@1, majority@k, best-of-k by log p / mean log p / Σ log Z. GRPO ckpt greedy + τ=1.
3. E0 reproduction: authors' code unmodified except per-problem checkpointing for resume (one seed, 500 problems).
4. E2 own batched vLLM power sampler; check against E0 (accuracy, acceptance rate, length, log p histogram).
5. E3 matched-compute table and the mechanism ablation (H2).

## Approvals
Every new experiment needs the owner's approval while the owner is awake (see LOG.md for each).
