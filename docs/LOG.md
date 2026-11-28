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
