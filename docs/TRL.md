# TRL assessment — GridGuard

**Level reached: TRL 5 for a public-simulator relevant environment; not field / PMU TRL 5.**

Evidence:
- UCI Electrical Grid Stability Simulated Data (10,000 cases; DOI recorded in `outputs/results.json`).
- Class-wise vs pooled conformal abstention under graded covariate tilts (reaction time / price elasticity / consumption) and a disjoint-range test.
- Class-conditional coverage, referral rate, and unsafe-automation metrics across logistic / GB / MLP.
- pytest covers UCI load and exchangeable class-wise coverage smoke.

Limits (honest):
- Single simulated four-node network; no field measurements or operator study.
- Density-ratio tilts are constructed; real topology/control changes can break the covariate-shift assumption itself.
- TRL 5 here means reproducible validation on the public simulator with class-conditional metrics, not readiness for live grid screening.
