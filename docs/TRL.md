# TRL assessment — GridGuard

**Level reached: TRL 5** (relevant-environment validation on the public UCI electrical grid stability simulator with class-conditional reliability metrics under controlled covariate shift).

Evidence:
- Full UCI Electrical Grid Stability Simulated Data (10,000 cases) used.
- Class-wise conformal abstention with pooled and density-ratio-weighted variants under graded and disjoint shifts.
- Class-conditional coverage, referral rate and unsafe automation metrics across logistic / GB / MLP.
- Unit tests verify pipeline smoke and dataset loading.

Limits: simulated four-node star network, not field PMU/SCADA validation. Experiment repeats reduced to n_rep=3 for pack generation (pattern-stable vs longer campaigns).
