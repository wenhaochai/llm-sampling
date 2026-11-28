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
