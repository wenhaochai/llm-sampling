# llm-sampling: research log

Format per entry: hypothesis · setup · expectation · result · updated belief.

## 2026-11-28 01:3x ET — project start
- Owner request (via controller): study LLM sampling, starting from Yilun Du's paper. Paper: arXiv 2510.14901.
- Read the paper in full and the released code (720a8e9).
- Derived: with the τ=1/α proposal, the MH ratio depends only on per-position normalizers Z_t = Σ_v p(v|·)^α,
  i.e. on cumulative Rényi-α entropy of the path (PLAN.md). Updated belief: the "future-aware" story in the paper reduces,
  in practice, to "low-temperature samples, filtered for confident paths". Whether that filter beats best-of-N with the
  same score is the first test.
- Found: fixed `random.seed(0)`; EOS-length mismatch in `log_r`; no compute-matched baselines.

## 2026-11-28 02:0x ET — literature digest (subagent read 9 follow-ups + search)
- The Rényi-entropy form of the weights is known (Power-SMC 2602.10273). MH at α=4 ≈ likelihood hill-climbing (2610.13653).
- Reruns of KD's MH on Qwen2.5-Math-7B: 71.4±0.6 (2605.04542), 72.1–73.1 (2605.30327); KD report 74.8.
- SC@16 0.789 beats MH 0.748 and GRPO 0.785 (2601.21590, their table). τ-BoN@4 by mean log p 0.756 (2605.04542).
- Within-prompt log p does not predict correctness (2606.27359, 14 models).
- EOS bias in MH flagged by PPT (2609.38104); same as issue 2 in PLAN.md.
- Updated belief: "power sampling beats single samples" is settled; "it beats tuned matched-compute baselines" is not, and
  the carrier of the gain is untested. New sharp hypothesis H2: the gain is avoiding broken samples. E1 tests it cheaply.

## E1 (proposed, awaiting approval) — sampling baselines
- Setup: `jobs/e1_baselines.sh`, vLLM, MATH500, Qwen2.5-Math-7B (greedy; τ 0.25/0.5/0.7/1.0 × 16), GRPO ckpt (greedy; τ 1 × 16),
  Qwen2.5-Math-1.5B (as 7B). Authors' prompt and grader, top_k=50 as HF default. 8 GPUs, < 1 h.
- Expectation: greedy 0.66–0.70; τ=0.25 0.67–0.70; maj@9 (τ 0.25) ~0.78; BoN@9 mean log p ~0.73; GRPO greedy ~0.78.

## 2026-11-28 02:xx ET — switch to a Pumpkin task (owner)
- Owner: 「pumpkin格式 FrontierCS2」, objective = accuracy at a fixed budget, model = Inkling 2 Mini,
  「agent需要提交一份采样算法 能够被端到端运行」. Design: docs/TASK_DESIGN.md. Qwen E0/E1 stopped (popup 「批准」).
- Inkling 2 Mini: 26.4B / 5.4B effective active looped MoE, reasoning model, vLLM nightly ≥0.35, verified on H100.
- Pool v0: 940 integer-answer problems (AIME 1983–2026, HMMT Feb 25/26, BeyondAIME, Omni-MATH difficulty ≥5).

## M0 (approved 02:xx ET) — Inkling 2 Mini default-sampling measurement
- Hypothesis: AIME-old near ceiling (>85%), BeyondAIME and Omni-MATH ≥7 in the 20–70% band; mean length 8–15k tokens.
- Setup: `jobs/measure.sh smoke` (3 problems/GPU × 4 samples) then `full` (940 × 8, max 32k tokens, temperature 1.0).
- Expectation: ~300–500 problems with pass rate in [0.1, 0.9]; that band becomes the task's item pool.

## C0 (w5522, 2026-11-28) — forward-token counter prototype
- Hypothesis: an in-graph `counter += query_start_loc[-1]` in Inkling2LoopModel.forward counts the real forward
  positions per step, identically with CUDA graphs and in eager mode.
- Setup: src/counter_proto.py, 16 problems, n ∈ {1,2,4,8}, graph and eager, one GPU each (jobs/counter_proto.sh).
- Result: graph = eager in every config. counted = prompt + generated − 1 per sequence (the last sampled token is never
  fed back) + 31.6 tokens per extra sample of a prompt (each extra sample re-prefills the uncached tail of the prompt's
  last KV block, half a 64-token block on average) + 3. Engine init (profiling, graph capture) adds 45k–66k tokens, so
  the judge resets the counter after init. CUDA graphs are 1.3–5× faster than eager (n=1: 23 s vs 113 s).
- Updated belief: the counter design works; every counted token is a position the model really processed, prefix-cache
  hits are free, and the count cannot be lowered without changing the attention metadata the model computes with.

## 2026-11-28 03:xx ET — cleanup
- Controller: KARTHIKN file count 148.3M / 150M. Owner OK 「删」: deleted envs/llm-sampling (Qwen line, 48k files) and the
  Qwen E1 scripts. Figures now run with `uv run --with matplotlib` or the nightly env.

## M0 result (w5518, done 2026-11-28 ~07:5x ET; analysed 10:4x)
- 1,699 problems × 8 samples, 32k cap, 241M tokens, ~3.8 h on 8 H100 (≈2,200 tok/s/GPU). Overall pass 0.573.
- Near ceiling: AIME (old 0.964, 2025 0.896, 2026 0.887), BRUMO 0.929, SMT 0.870, smallmath L1–L3 0.97–0.99.
- Hard: arXivMath 0.00–0.22, Apex 0.03/0.16, smallmath L6 0.111; 42–95% of their samples cut at 32k.
- smallmath L4–L6: 300 problems, pass 0.436, band 111, zero 116, pass@8 0.613, mean 24k tokens, 53% cut.
- Prediction check (LOG M0 hypothesis): AIME-old > 85% ✓ (0.964); BeyondAIME and Omni ≥7 in 20–70% ✓ (0.544, 0.498);
  mean length 8–15k ✗ (17.8k overall, capped); 300–500 band problems ✓ (408).
- Owner decisions: final = smallmath L4–L6; no length cap; K = 4. Files: data/final_v1.jsonl (300), data/dev_v1.jsonl (280).

## H0 harness smoke (w5631, 2026-11-28 10:48–11:15 ET, cancelled after its checks passed)
- 8 parts × 24 problems, starter without length cap. Parts 0/2/3 finished in 17–23 min (accuracy 0.75/0.75/0.625,
  622k–767k forward tokens per 24 problems incl. start-up); parts 6/7 at a 150k budget were stopped by the supervisor at
  ~225 s and graded 0 (nothing reported: the starter reports only at the end). Parts 1/4/5 were still in long uncapped
  samples; cancelled to free 5 idle GPUs (controller flagged the idle cards).
- Found: grader missed `30\text{ cm}^2` and `2^{10}` for integer golds; fixed. Re-graded M0: 148 of 13,592 samples
  changed; final pass 0.436 → 0.456, dev 0.521 → 0.533, dev lite 0.547 → 0.586. Splits unchanged.
- Calibration rewritten as a shared 4-problem chunk queue (no idle GPUs while one part runs long): w5642.

## Calibration v2 (2026-11-28 ~12:xx ET)
- v1 (w5642, 4-problem chunks) ran at ~300 tok/s per GPU; owner: rewrite and validate before restarting.
- v2 smoke (w5648; first try w5645 failed on request ids: enqueue_chat returns "<n>-<suffix>", outputs carry "<n>"):
  94 of 96 done in 40 min, prompt tokens equal v1's on all 94 overlapping problems, accuracy 0.755, longest sample
  187,151 tokens (the 2 unfinished ones were longer still). 6 in flight per GPU gave ~420 tok/s; the full run uses 64.
- v1 cancelled after 41 chunks (164 problems, kept); v2 full run w5658 does the remaining ~416.

## P1 Pumpkin-della on upstream b4c08dd (2026-11-28 12:xx–13:0x ET; owner: lease format)
- Worktree project/pumpkin-della-lease, branch della-lease @8cdb95d1 (local): della provider squashed onto b4c08dd,
  plus assets (Docker provider's AssetCache, bound read-only). Separate install: project/Pumpkin-lease/{pumpkin.toml,
  pumpkin-smoke.toml, images, state, assets}; runs in /home/wc9403/pumpkin-lease/runs. Built with the scratch rustup
  (rust/cargo + rust/rustup, toolchain 1.99.1, musl) via `cargo xtask build`.
- Upstream examples on della-vis2: hello 6/6, assets 3/3 (mounted ro), smoke 18/18 (CPU leases), and an 8-GPU variant
  of smoke 24/24 (GPU lease = wq job w5659, 8 × H100, prio 31; waited 10.5 min for a pilot, then passed every check).
- Owner: a GPU lease of this task is 8 H100 (a whole pilot block).

## 2026-11-28 ~14:xx ET — exp page; corrections
- Exp page drafted (site worktree project/llm-sampling/site/wt, slug llm-sampling); owner approved the Q3 placeholder
  (starter tokens per problem), not Q4; repo wenhaochai/llm-sampling made public after a leak scan (no keys found).
- Corrections from the page build: after the regrade, M0 overall pass is 0.584 (not 0.573); final has 107 problems in
  [0.1, 0.9] and 114 never solved (not 111/116). The counter's least-squares fit is 31.5 tokens per extra sample + 1.9;
  CUDA graphs are 2.4–5x faster than eager.
- Note: data/final_v1.jsonl (the final suite's ids and answers) is now in a public repo; the problems are public on
  Hugging Face anyway, and the agent's sandbox has no network.
- 2026-11-28 ~15:xx ET: exp page live at https://wenhaochai.com/exps/llm-sampling.html (owner approved by popup via
  the controller; page commit 703999a, site main b9670a7). Later updates go to pre-release (renamed from pretrain-practice, owner 2026-11-28) from site/wt: fetch --prune, detach on origin/pre-release, push HEAD:pre-release.

## Calibration result (w5642 + w5658, 2026-11-28 ~14:xx ET) and split v2 (owner)
- Uncapped starter (1 sample/problem, temperature 1.0, 8 engines): 579/580 problems done (omni_math/3828 still
  generating after 73 min on one GPU; cancelled to free 7 idle GPUs; counted at 262,144 tokens).
- Accuracy without the 32k cap: final v1 (smallmath L4–6) 0.833 (vs 0.456 at 32k): L4 0.91, L5 0.95, L6 0.64;
  dev v1 0.846; dev lite v1 0.656. Final mean generation 50.6k tokens, max 250k.
- Updated belief: the "hard" sets were hard mostly because 32k was too short; without a cap Inkling 2 Mini solves most
  of them. Only smallmath L6 (0.64) and arXivMath (0.62) keep real headroom.
- Owner (popup): final = smallmath L6 only (100; starter 0.64; mean 85k tokens/sample); dev re-selected: drop problems
  the uncapped sample got right AND M0 pass ≥ 0.5 → dev_v2 134 (starter 0.68), dev_lite_v2 32 (≤40k tokens each,
  half wrong / half right; starter 0.50). src/make_split_v2.py.
- Budgets (K=4, incl. 8 start-ups): lite 4,735,280; dev 26,813,660; final 36,043,360 (src/calib_summary.py).
- Reference run: images all built after 5 builder fixes (fakeroot, bind targets, one runtime context, symbolic chmod,
  the stage's own /tmp); the 19.5 GB asset fetch from HF dropped its connection, so the asset cache was seeded from the
  local HF snapshot with every SHA-256 checked (src/seed_asset.py); relaunched (attempt 7).

## Multi-budget judge (owner 2026-11-28 ~21:xx ET)
- Owner: 「Sampling Inkling 2 Mini at a Fixed Budget 感觉不对，我的setup从来就不是fixed budget，我只是要更好的帕累托最优」;
  popup: 多预算曲线.
- Judge (fcs2 task/llm_sampling 2d0aa9448): solve(problems, report, model_path, budget) runs once per budget at 1, 2,
  4, 8 x the starter's forward tokens, smallest first, each a fresh run; score = 100 x mean accuracy (area under the
  accuracy vs log2-budget curve). The starter ignores the budget, so its curve is flat: lite 50, dev 67.9, final 64.
- Lease 24,000 s, judge timeout 25,200 s, wq class time 3 h -> 7 h; train cumulative 48 h.
- Exp page renamed "Pushing the Accuracy-Compute Frontier of Inkling 2 Mini"; intro, Q3/Q4, diagram and the split-v2
  counts (final 100, dev 134) updated. Run 16 (single-budget code) cancelled; reference run relaunched on the new judge.

## v3 judge: accuracy above the baseline frontier (owner 2026-11-28 ~22:xx ET)
- Owner asked why 1/2/4/8 and not 0.25..4, then: 「或者说没必要是你给好预算吧」. Popup: score = accuracy above the
  baseline frontier at equal forward tokens. The agent picks its own compute; the judge runs solve() once.
- Frontier = Pareto set of majority@k (k = 1..16) with a length cut L, expected accuracy over random k-subsets of 16
  measured samples per problem; cost = prompt once + k x mean min(gen, L) + 8 start-ups. Every point is runnable.
  The starter (k=1, no cut) lies on it, so it scores ~0. Log-T interpolation sits above the linear-T mixing chord.
- Jobs (approved): w5717 smoke (prio 31), w5718 final_v2 x16, w5719 dev_v2 x16 (prio 0, --partial).
- fcs2 6a15d3314: evaluator v3, provisional frontier.json, README/judge slot/task.star; lease 10,200 s, wq class 3 h.

## Model switch to a base model (owner 2026-11-28 ~17:xx ET)
- Owner: 「是需要base model好像」. The paper's claim is about base models; BOOTSTRAP named a base model. Inkling has no base
  release (HF: Inkling, Inkling-Small, Inkling-2-Small, Inkling-2-Mini, TML-d24-varloop are all post-trained).
- Survey of base models (HF, 2026-11-28): newest single-node bases Nanbeige4.3-33B-Base (10-24), LFM2.5-24B-A2B-Base
  (10-09), Hy4-flash-base 219B (11-17); small: LFM3-1.7B-Base (10-26), MiniCPM5-2B-Base (08-27), Nanbeige4.2-3B-Base,
  Qwen3.5-{0.8,2,4,9}B-Base (02). Qwen3.6/3.8 have no base. Owner (popups): Qwen → Qwen3.5-4B-Base (rev 1001bb4d),
  post-trained Qwen3.5-4B (rev 851bf6e8) downloaded as the RL-side reference.
- Cancelled before running: w5717/w5718/w5719 (Inkling frontier); stopped Inkling reference run 18.
- Prompt = Karan & Du's base prompt (constants.py PROMPT + COT); their max_new_tokens 3072, proposal temperature 0.25.
- Approved at prio 31: w5723 M0b (pool_v2 = pool_v1 + MATH500, 2,199 problems x 8, T=1.0, ≤4,096 tokens),
  w5724 C0b (counter in Qwen3NextModel.forward, graph/eager x n=1,4,16,64).
- Task (fcs2 3f3c43c13): model pins, meter anchor = first 3 lines of Qwen3NextModel.forward, starter with base prompt
  and 4,096-token cap. Known hole (also with Inkling): Python code can route around any Python-level meter (e.g. a new
  forward in qwen3_5.py); the trace audit must check it.

## Snowball-67B-A2B base (owner 2026-11-28 ~17:3x ET)
- Owner: 「我换成marin的mochi吧」. Mochi 535B-A23B is a true base but 1.07 TB BF16 (> 640 GB on one 8xH100 node); owner
  (popup) chose open-athena/snowball-67b-a2b-base-262k-qk175 (rev 11c9430d, step 157k, base-model tag; 67B total,
  ~2B active, 26 layers, 256 experts top-4, 5 KV heads). Same base family has Math-RL checkpoints
  (e.g. Snowball-67B-A2B-Math-RL-Hero-v3g-Step12: AIME24 19.3 / MATH-500 64.8 / OlympiadBench 18.7).
- Serving: Marin's vLLM GPU wheel marin-vllm-gpu-20261124-36cef9c0caf3 (GrugMoeForCausalLM; torch 2.14.1+cu132),
  env envs/llm-sampling-marin (wheels/marin-vllm/make_env.sh, pinned gpu-constraints.txt). One engine per node:
  DP 8 + EP, one process per rank (src/measure_dp.py). FlashInfer JIT needs the pip CUDA 13 toolkit (CUDA_HOME), a
  libcudart.so link and a prebuilt cache (wheels/marin-vllm/prebuild_flashinfer.sh); failures w5735 (curand.h),
  w5737 (system nvcc vs cu13 headers).
- Cancelled as obsolete: w5726 (Qwen C0b), w5727/w5728 (Qwen preemptible, owner-approved but never ran).
- C0c (w5741, meter at the top of GrugMoeForCausalLM.forward, uni executor in-process): per rank the meter exceeds
  prompt-once + generated by 38-115 tokens (+0.6-1.5%), as in C0; idle-rank dummy steps add nothing visible.
  Start-up 72,982 tokens per rank.
- The paper's prompt does not suit the raw base: 37% of samples end after one space token. M0c (w5742) cancelled
  before it ran; prompt-format test w5749 (paper / Problem-Solution / Minerva 4-shot) approved.
- Prompt test w5749 (64 problems x 4): Problem/Solution 0.469 (MATH500 0.703), Minerva 4-shot 0.426, paper 0.125
  (30% empty). Owner: Problem/Solution.
- M0c w5757 (2,199 x 8, <=4,096, ~6 min): overall 0.297; MATH500 0.744 (pass@8 0.928); smallmath L1-L6 0.80 / 0.70 /
  0.29 / 0.035 / 0.029 / 0.014; 0.2% cut. Owner: final = smallmath L3 (100). Split v3: dev 692 (pass 0.05-0.95),
  lite 32 (src/make_split_v3.py).
- Frontier w5763 (2,199 x 16, <=8,192): majority@k x length cut, without start-up: lite 0.363 -> 0.665 (31k -> 380k
  tokens), dev 0.460 -> 0.687, final 0.261 -> 0.571 (120k -> 1.77M). figs/frontier_snowball.png.
- Owner (popup): the meter does not count engine start-up or dummy steps. prepare.py wraps Worker.determine_available_memory,
  compile_or_warm_up_model and execute_dummy_batch with _judge_meter.pause (restore the counter after, in inference
  mode). C0d w5778 (judge's install, default executor, DP8+EP): meter 177,159 vs engine prompt-once + generated
  175,621 (+0.9%); start-up no longer counted (was 8 x 72,982).
- Reference runs on Snowball (Pumpkin, vis2 relay, lease prio 31, owner-approved): run 19-22 image fixes (jinja2 hashes,
  vLLM version string, the train judge's final-id check); asset seeded from the local snapshot (47 files, SHA-256
  checked); run 23: EPERM on chdir into a copytree'd run tree in della's sandbox -> plain copy; missing beat-spec
  metrics -> added; run 24: the meter file published paused warm-up counts (peak 407,739; judge_local w5799) -> hold the
  last value during pauses; final call ran out of judge time -> walls 1,800/3,600 s, lease 7,200 s, judge 9,000 s.
- Run 25 (20261129-011436-0e8fc7c5) passed end to end: train lite accuracy 0.25 (8/32) at 28,294 tokens, raw score 0;
  final accuracy 0.270 at 120,950 tokens vs frontier 0.262, +0.8 points, score 0.76, beats_reference=1 (noise; the
  threshold at 0 lets the starter beat the reference about half the time).
- Power sampling reference (ref_solutions/power: alpha 4, 16 x 192-token blocks, MH with log Z from top-20 raw
  logprobs; lockstep rounds per DP rank after two stalls, w5814 per-step generate(), w5818 async stream with one rank
  left). Local judge on dev lite (w5821): 3 MCMC steps 0.313 at 218,598 tokens (frontier there 0.607, -29.5 points);
  10 steps 0.406 at 741,039 tokens (2x the lite cap; frontier 0.665, -25.8). The starter is 0.363 at 31k. Power
  sampling is far below majority voting at equal compute on this base model (32 problems, SE ~8.5 points).
  figs/power_lite.png.
- Agent run 1 (owner-approved): Pumpkin 20261129-030830-ff88193b, claude-code on Carbon (vis2 shim /w/llm-sampling),
  Neon advisor (src/advisor.py) after each train result into /pumpkin/advice/ADVICE.md. Launch fixes: agent role 6
  CPUs (della vis class), agent-readme scope slot, optional .pyi extraction; advisor fixes: call_returned events, 16k
  output tokens. First train call: unchanged starter 0.25 at 27,216 tokens. The agent's own lease (w5840) idles between
  bursts; owner (popup): keep this run; next run: agent lease 1 h per instance, README asks the agent to release it
  when not running GPU work.
- Owner 2026-11-28 23:5x (via the controller): 「agent 申请到 GPU 后会一直占着……这不行 你先全部停掉让给nanotb吧。我们的逻辑应该是想完再交job啊
  跑完就释放」. The controller cancelled lease w5840; I cancelled agent run 1 and its advisor. Redesign (fcs2 792ed93cb):
  no agent lease; GPUs only through train calls (one lease per call, released at its end); train calls return the
  run's log tail. No new agent run until the owner says so.
- Diagnostics (w5829, w5830): one sample at T = 0.25 beats the T = 1.0 majority-vote frontier (dev lite 0.469 at 34k vs
  0.372, +9.7; final 0.41 at 140k vs 0.268, +14.2). Power sampling 3 steps on final 0.34 at 1.17M tokens (frontier 0.520,
  -18.0); MH acceptance 0.45 over 1,998 proposals, median log r -2.64. The MCMC adds nothing over its proposal drawn once.
  Owner (popup): the frontier spans temperatures; x16 samples at T = 0.25 (w5851), 0.5 (w5852), 0.75 (w5853).

## 2026-11-29 adaptive self-consistency, offline (src/adaptive_sim.py, no GPU)
Draw samples one at a time (or in batches of 2, 4) at temperature T, cut at L, stop once the leading answer has m votes
and a clear lead, at most K samples. Simulated from the x16 banks against the temperature frontier on final (100).
Best: T = 0.5, L = 2048, one at a time, m = 2, K = 8: 0.618 at 592k tokens, +4.4 points above the frontier. All 432
policies stay under +5. The beat bar is +10, so plain early stopping does not pass it; the bar needs a stronger method.

## 2026-11-29 one rollout per problem (owner)
Owner: 「我只希望你是单次rollout的采样」; 「这个majority vote的Frontier只是一个参考线，不是你应该效仿」. Popups: one chain per
problem, which may be resampled in part (MCMC, look-ahead), no parallel chains, no choosing or voting among answers; the
score stays 100 x (accuracy - majority-vote frontier) with the same cap. Agent run 2 (20261129-140809-9b7ff2f9) was
cancelled before its first train call got a GPU (w6120 queued, 0 GPU-s). Task fcs2 commit: single-rollout rule in the
statement, starter, judge notes and advisor context. The adaptive-voting simulation above is now only a bound on what
voting could do, not an allowed method.
- Dev check of adaptive stopping (src/adaptive_sim.py --suite full): the policy with the largest dev margin (+3.6) is
  T = 0.5, L = 4096, one at a time, m = 2, K = 8; on final it gives 0.615 at 640k tokens, +2.6 (the +4.4 above was the
  best of 432 picked on final itself). Page fig-adaptive shows this one policy (owner: 「就是一个策略」).

## 2026-12-01: project paused (owner)

The owner paused llm-sampling. Agent run 5 (20261129-193547-cb4a2536) was cancelled after a backup to results/agent5_archive/ (gitignored). Train calls on dev lite: starter 0.25 @ 28,435 tokens; low-T single chain 0.469 @ 32,189; 2-shot prompt 0.25 @ 19,182, judge score +14.44 (payload 0835d994, also the agent's final.tar). The +14.44 sits left of the frontier's cliff (19k-30k tokens) and was never run on final. Audits: results/audit/run5_audit.md, results/audit/run5_call3_audit.md. No GPU jobs remain queued.
