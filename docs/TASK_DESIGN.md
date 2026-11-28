# llm_sampling: a FrontierCS2 task in Pumpkin format (design draft)

Owner 2026-11-28 02:xx ET: convert the project into a Pumpkin task in FrontierCS2 format (precedent: `cycles_h100`,
`project/fcs2-pumpkin-cycles`); objective = accuracy at a fixed sampling budget; model = **Inkling 2 Mini**;
「agent需要提交一份采样算法 能够被端到端运行」.

## The task in one sentence
Write a sampling algorithm for Inkling 2 Mini that, given a math problem and a fixed token budget metered by the judge,
returns one final answer, and is scored by accuracy on hidden problems.

## Model
`thinkingmachines/Inkling-2-Mini` (Apache-2.0, released 2026-11-20): looped MoE, 26.4B total / 5.4B effective active,
~20 GB NVFP4+MXFP8 checkpoint, reasoning model (`--reasoning-parser inkling`). vLLM main / nightly (0.35.0+); verified on
H100 (context capped at 262,144 there). One H100 per role.

## Contract (draft)
- Starter `repo/sampler.py`: `solve(problem: str, lm) -> str` returns the final answer text. Starter = one sample at the
  model's default settings (temperature 1.0).
- `lm` is a client of the judge's vLLM server, which runs in a separate process the submission cannot reach otherwise:
  `generate(prompts or token ids, n, temperature, top_p, top_k, max_tokens, logprobs<=20, stop)` and `score(token ids)`
  (prompt logprobs). Everything the sampler learns about the model comes through it.
- Budget: the server meters generated tokens (and uncached prompt tokens, to be decided). Pooled over the eval set:
  mean ≤ K × the mean length of one default sample (K≈8, the power-sampling cost in Karan & Du). Requests over the pool
  are refused; an unanswered problem scores 0. Plus a wall-clock limit.
- No verifier, no other model, no network. One answer per problem; majority vote, best-of-n by likelihood, MCMC, SMC
  are all allowed: that is the research question.
- Score = 100 × accuracy on the final judge's hidden problems (exact-match integer answers where possible).
- Train calls: the train judge runs the submission on a visible split and returns accuracy, tokens used, per-item results.

## Data (to be measured before choosing)
Candidate pools with headroom for a reasoning model: AIME 1983–2026 (integer answers), HMMT Feb 2025/2026, BeyondAIME,
Omni-MATH. Pick items whose pass rate under the starter is neither ~0 nor ~1, estimated on samples **separate** from the
ones that later serve as the base (selection-bias lesson from capremoval). Split visible / hidden.

## Steps
1. Env (vLLM nightly) and model download on vis2. [running]
2. Measurement job: Inkling 2 Mini, 16 default samples per problem on the candidate pools → pass rates, token lengths.
   Needs approval.
3. Choose pool, split, K. Reference solutions: starter (single sample), majority vote at K, power sampling at K.
4. Build `tasks/llm_sampling/` in a worktree of FrontierCS-2.0-Preview (branch `task/llm_sampling`, local only; any push
   upstream needs the owner's OK): `task.star`, recipes, judge, `PORT.md`.
5. della acceptance with Pumpkin-della (reference agents), then a scripted smoke, then agent runs (approval per run).
