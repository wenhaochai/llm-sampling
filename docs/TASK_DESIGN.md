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

## Data: dev / final split (owner 2026-11-28 03:xx ET: 「切分好dev/final set ... 留出一个set来当final hidden，其他用来dev」)
Inkling 2 Mini's card reports no AIME/HMMT numbers. Its hard reasoning entries: Apex 2025 34.4%, HLE-Diamond 15.2%,
CritPt Hard 17.0%. So the hard final-answer pools are MathArena's Apex and arXivMath, plus the newest competitions.

Pool v1 (`data/pool_v1.jsonl`, 1,699 problems): all MathArena final-answer sets (AIME 2025/26, HMMT Feb 25/26 + Nov 25,
BRUMO/CMIMC/SMT 2025, Apex 2025 + shortlist, arXivMath 12/25–09/26, smallmath), BeyondAIME, 120 AIME 2000–2024,
204 Omni-MATH (difficulty ≥ 6). Graded by `src/grade.py` (exact integer, else math-verify).

**Final hidden = one whole set, chosen by these rules:**
1. Released after Inkling 2 Mini (2026-11-20), so the model cannot have trained on it.
2. Gold answers that grade exactly (integers).
3. Enough items in the useful band (starter pass rate 0.1–0.9) to separate methods: ≥ 150.
4. Never shown to the agent: in the final judge's image only (FrontierCS2 train/eval stage split).

Candidate: **MathArena smallmath** (600 problems, 2026-11-24, integer answers, 6 levels, sources include HMMT
November 2026). Final = its levels where M0 shows headroom. If smallmath is too easy for Inkling, fall back to
arXivMath 08/26–09/26 (110 problems, research level) with the integer-answer subset.

**Dev = everything else** in pool v1 with starter pass rate in 0.05–0.95 (visible to the agent; train calls score it).

M0 measures the starter (8 samples per problem) on all 1,699. Selection uses these samples only to pick sets and bands;
the score is absolute accuracy, so no base is reused.

## Steps
1. Env (vLLM nightly) and model download on vis2. [running]
2. Measurement job: Inkling 2 Mini, 16 default samples per problem on the candidate pools → pass rates, token lengths.
   Needs approval.
3. Choose pool, split, K. Reference solutions: starter (single sample), majority vote at K, power sampling at K.
4. Build `tasks/llm_sampling/` in a worktree of FrontierCS-2.0-Preview (branch `task/llm_sampling`, local only; any push
   upstream needs the owner's OK): `task.star`, recipes, judge, `PORT.md`.
5. della acceptance with Pumpkin-della (reference agents), then a scripted smoke, then agent runs (approval per run).
