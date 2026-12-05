# fly-trader rules

## Live money first and fast over paper, always

When live money is on the line, live orders execute first and fast; the pipeline makes way for them and every paper
trade comes after. In each minute the live exits go out at the minute boundary (they depend on nothing but time) and
the live entries the moment the fly has decided, before any other book's scoring, paper fill, learning, mark, state
or status write. No change may put paper, learning or bookkeeping work in front of a live order; check live order
latency first when designing or reviewing any change to the minute pipeline.

## ML, selector, and connectome fly guardrails

Before modifying any training, feature, selector, connectome fly, plasticity, replay, calibration, or Kalshi code, read:

- `docs/ML_AGENT_GUARDRAILS.md` — mandatory rules against leakage, hindsight filtering, unclipped outliers, bogus baselines, and crutching the fly behind the selector.
- `docs/CONNECTOME_FLY_ARCHITECTURE.md` — empirically verified FAFB783 connectome hop depths (`K_STEPS=6`, `KALSHI_K_STEPS=7`), degree-normalized `s_km` init, end-to-end `D` propagation, and multi-strategy masked diagnostics.
- `docs/BACKTEST_AND_DEPLOYMENT_CHECKLIST.md` — required offline backtest, parity, and test verification before deploying any code or model changes.
