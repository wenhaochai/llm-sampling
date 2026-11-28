# llm_sampling: a FrontierCS2 task in Pumpkin format (design draft)

Owner 2026-11-28 02:xx ET: convert the project into a Pumpkin task in FrontierCS2 format (precedent: `cycles_h100`,
`project/fcs2-pumpkin-cycles`); objective = accuracy at a fixed sampling budget (later: the accuracy-compute curve, see below); model = **Inkling 2 Mini**;
「agent需要提交一份采样算法 能够被端到端运行」.

## The task in one sentence
Write a sampling algorithm for Inkling 2 Mini that beats the baseline accuracy-compute frontier: score = 100 x (its
accuracy - the frontier's accuracy at its metered forward tokens), the frontier being the Pareto set of majority voting
over k = 1..16 default samples with a length cut, measured from 16 samples per problem (src/frontier.py, src/frontier_fit.py).

Owner 2026-11-28 ~22:xx ET (popups): budgets need not be set by the judge (「或者说没必要是你给好预算吧」); score =
accuracy above the baseline frontier (推荐项); 16-sample frontier jobs approved (w5717 smoke, w5718 final, w5719 dev).
v3 judge (fcs2 6a15d3314): solve(problems, report, model_path), one run; cap = the frontier's last point (~16x starter);
wall 2,400 s (lite), 9,000 s (dev, final); lease 10,200 s, wq class 3 h. raw_score = max(0, gap), score_unbounded = gap.
judge/data/frontier.json is provisional (starter point only) until the jobs finish.

Superseded (v2, same day): solve() got a budget and ran at 1/2/4/8x the starter's tokens, score = mean accuracy.

Owner 2026-11-28 ~21:xx ET: 「我的setup从来就不是fixed budget，我只是要更好的帕累托最优」; popup: 多预算曲线.
solve(problems, report, model_path, budget) is called once per budget, each a fresh run; the judge stops a run at its
budget. Score = 100 x mean accuracy over the 4 budgets. Budget unit per suite = the starter's forward tokens on it
(lite 1,183,820; dev 6,703,415; final 9,010,840). Wall per run = 1,200 s (lite) or 3,000 s (dev, final) x sqrt(multiple);
lease 24,000 s; wq class time 7 h (a judge call on dev/final runs up to ~6.5 h, not resumable).

## Model
`thinkingmachines/Inkling-2-Mini` (Apache-2.0, released 2026-11-20): looped MoE, 26.4B total / 5.4B effective active,
~20 GB NVFP4+MXFP8 checkpoint, reasoning model (`--reasoning-parser inkling`). vLLM main / nightly (0.35.0+); verified on
H100 (context capped at 262,144 there). One H100 per role.

## Contract (v2, owner 2026-11-28 03:xx ET)
Owner: 「他可以给整个vLLM上一个patch 我希望他有利用所有信息的能力（比如hidden state也可以）」; popups: budget =
forward-token count (「前向 token 数」); new weights = small heads only (「只许小头」).

- **Submission = one patch over a pinned vLLM source tree plus `task/` (the sampler)**: vLLM 0.34.1rc1.dev319+g70b67cf80
  (the first build with `Inkling2LoopForConditionalGeneration`). The agent may change any part of vLLM (scheduler,
  sampler, logits processors, model runner, KV cache) and read anything the engine has: logits, hidden states of any layer
  and loop pass, attention, the MTP/DSpark heads.
- **Entry point**: `task/solve.py` runs inside the judge's process tree with the patched vLLM installed:
  `solve(problems: list[str]) -> list[str]` (one final text per problem; the judge grades its last `\boxed{}`).
- **Weights**: Inkling 2 Mini's checkpoint is read-only and must be used as is. The patch may add small trained heads
  (e.g. a value head or a confidence probe on hidden states); the whole patch is at most 16 MiB. No other model, no
  network, no verifier.
- **Budget = forward tokens**: every token position the Inkling model's forward processes (prefill positions not served
  from the prefix cache, plus decode positions, including speculative verify positions), counted by a judge-owned counter.
  Pooled over the run: ≤ K × the forward tokens the starter (one default sample per problem) uses on the same problems
  (K≈8, to be fixed from M0). Past the budget the counter stops the engine; unanswered problems score 0.
  - Enforcement: the counter lives in files the edit scope denies (the Inkling model file and a judge hook module), and
    the judge checks that every forward of the checkpoint passes through it (forbidden content: loading the checkpoint
    by another path, a second model class over the same weights). The final judge also keeps a wall-clock cap
    (generous, e.g. 3× the reference method's time on one H100) as a backstop. Patches are reviewed (the owner accepted
    that this count can only be guaranteed by review).
  - Engineering note: vLLM replays the model forward as CUDA graphs, so Python code in `Inkling2LoopModel.forward`
    (`vllm/models/inkling2/nvidia/loop.py:321`) does not run per step. The counter must run on the device inside the
    captured graph (e.g. an atomic add of the step's real token count in the embedding op) or in a protected per-step
    host hook. **Prototyped (C0, w5522): an in-graph `counter += attn_metadata.query_start_loc[-1]` in the forward
    counts exactly the positions processed, the same with CUDA graphs and eager; reset after engine init.** (LOG.md C0)
  - MTP/DSpark draft-head forwards do not count (owner 2026-11-28: 「草稿头不算」); only the main model's positions,
    including the positions that verify drafted tokens.
- **Score** = 100 × mean accuracy over the 4 budgets on the final hidden set (superseded the single-budget score,
  owner 2026-11-28 ~21:xx). Train calls run the same harness on a dev suite and return the curve: accuracy, forward
  tokens and stop reason per budget, and per-item results.
- **Hardware**: one H100 for the agent and one for each judge.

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

## Decisions after M0 (owner popups, 2026-11-28 ~10:5x ET)
- Final hidden set = **smallmath levels 4–6** (300 problems; starter pass 0.436 at 32k; 111 in the 0.1–0.9 band,
  116 never solved in 8 samples; pass@8 0.613).
- Dev = every other set's problems with starter pass rate in [0.05, 0.95] at 32k: 280 problems (pass 0.521).
- **No per-sample length cap**: only the model's context on one H100 (262,144 tokens) and the pooled budget.
  At 32k, 53% of final samples were cut, and the hard sets fail mostly by length.
- **K = 4** (superseded by the 1/2/4/8 curve, see the top): budget = 4 × the starter's forward tokens on the same set, measured once by a reference run of the
  starter without a length cap (final ≈ 4 × ~10M tokens; final judge ≈ 3–4 h on one H100, to be re-measured).

## Dev tiers (owner 2026-11-28 11:1x ET: 「把dev set改成多级的，切一个dev lite出来，比如就是32题，这样快速迭代，work了才上真dev」)
- **Dev lite** (`data/dev_lite_v1.jsonl`, 32 problems ⊂ dev): starter pass rate in [0.25, 0.75] and at most 1 of 8
  M0 samples cut at 32k, round-robin over 12 sets (src/make_dev_lite.py). Pass 0.547, mean 14k tokens per sample.
  One run is fast; its accuracy has a standard error near 9 points, so it shows only large changes.
- **Dev** (`data/dev_v1.jsonl`, 280 problems): the full check, standard error near 3 points.
- A train call takes `--arg suite=lite|full`; each suite has its own budget, 4 × the starter's forward tokens on it
  (calibration measures lite on its own GPU). Final judge unchanged.

## Format and scope (owner 2026-11-28 ~12:xx ET)
- **Upstream lease format** (owner: 「直接做 lease」): the task follows origin/pumpkin's current format, modelled on
  `tasks/vllm_llm_serving_optimization` (agent leases an H100 runner only while it runs commands; model weights are a
  pinned asset; judges lease runners). Worktree `project/fcs2-llm-sampling`, branch `task/llm_sampling` (local).
- This needs Pumpkin-della ported to upstream b4c08dd (the pin of origin/pumpkin): worktree
  `project/pumpkin-della-lease`, branch `della-lease` (local; the fork's remote is public, no push without asking).
  Leases live in the engine (crates/decision, crates/runtime); a provider adds `assets()` (crates/provider/src/lib.rs:83).
  Plan: rebase the 12 della commits; della `assets()` on the Docker provider's AssetCache, asset dirs bound read-only
  into the Apptainer sandboxes; build and smoke on della. The live Pumpkin-della binary (wsp, token-ppl) is untouched.
- **Patch scope: Python files only** (owner: 「只允许 Python」): any `.py` in the pinned vLLM tree plus `task/`; CUDA
  extensions come from the pinned nightly wheel (vLLM 0.34.1rc1.dev319+g70b67cf80), never rebuilt; Triton kernels in
  Python are allowed.

## Steps
1. Env (vLLM nightly) and model download on vis2. [running]
2. Measurement job: Inkling 2 Mini, 16 default samples per problem on the candidate pools → pass rates, token lengths.
   Needs approval.
3. Choose pool, split, K. Reference solutions: starter (single sample), majority vote at K, power sampling at K.
4. Build `tasks/llm_sampling/` in a worktree of FrontierCS-2.0-Preview (branch `task/llm_sampling`, local only; any push
   upstream needs the owner's OK): `task.star`, recipes, judge, `PORT.md`.
5. della acceptance with Pumpkin-della (reference agents), then a scripted smoke, then agent runs (approval per run).
