# TRL assessment — GridGuard

**Level reached: TRL 5 for a public-simulator relevant environment; not field / PMU TRL 5.**

Evidence:
- UCI Electrical Grid Stability Simulated Data (10,000 cases; DOI in `outputs/results.json`).
- Class-wise vs pooled conformal abstention under graded covariate tilts and a disjoint-range test.
- pytest covers UCI load and exchangeable class-wise coverage smoke.

Limits (honest):
- Single simulated four-node network; no field measurements or operator study.
- Density-ratio tilts are constructed; real grid topology/control changes can break the covariate-shift assumption itself.
- TRL 5 here means reproducible validation on the public simulator with class-conditional metrics, not readiness for live grid screening.
