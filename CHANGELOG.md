# Changelog

All notable changes to ProductPartitionModels.jl are documented here. The
format follows Keep a Changelog. Model-version names (`v2.0`, `v2.1`, ...) are
used for the shared/common-effect hierarchy and are independent of the package
version in `Project.toml`.

## [v2.1.0] - 2026-12-07

### Fixed

- **Common-effect scale inconsistency in the regression model.** v2.0
  standardized each covariate with *cluster-specific* means and standard
  deviations inside the likelihood (`aux_moments_k`). Stored slopes therefore
  lived on a different z-scale in every cluster, yet `update_lik_params!`
  pooled them into a single `prior_mean_beta` and shrank every cluster toward
  it. That is dimensionally inconsistent. For binary covariates with
  cluster-varying prevalence (especially near-pure clusters) the same pooled
  z-scale slope implies wildly different X-scale effects, and the posterior
  predictive variance could explode (observed above `1e19` on noisy data).

- **New-cluster prior is now conditional on the common effect.** New-cluster
  slopes are drawn as `beta_new = beta* + delta` (with `delta` from the
  unconditional Dirichlet-Laplace baseline) in both the MCMC new-cluster
  proposals and `postPred`/`postPredLogdens`. v2.0 drew them from the
  unconditional prior centred at zero, contradicting the model assumption that
  subset-specific slopes are distributed around the shared effect.

- **Fixed prior centre for `beta*`.** The common-effect sampler now uses the
  user-specified fixed `prior.base.center` (default zero) instead of the
  previous draw. The old adaptive centre made the stationary distribution
  depend on the Markov state instead of a fixed proper prior.

### Changed

- The regression uses one **fixed global covariate transform**
  (`global_moments`), stored as `Xmeans`, `Xsds` and `Xconst` in
  `State_PPMx`. Cluster-specific standardization is still used by the PPMx
  similarity, which is a separate part of the model.
- Constant (and all-missing) columns get standardized value zero and do not
  enter the common-effect hierarchy.
- `llik_k`/`llik_all`, `sim_lik`, `update_lik_params!`, `update_config.jl`,
  `postPred` and `postPredLogdens` all use the same stored transform.
- X-scale common effects are reported as `beta* ./ Xsds`.

### Mathematical note: model change, not just a refactor

The form of the `beta*` update is unchanged: a Normal-Inverse-Gamma conjugate
draw followed by the posterior median. What changed is the target posterior:

1. The likelihood is now a linear model on a fixed global z-scale, so all
   cluster slopes are directly comparable and `beta_k ~ DL(beta*, scale)` is a
   coherent statement about the raw-X slopes (up to the common factor `s`).
2. The `beta*` prior centre is fixed rather than the previous draw, so the
   sampler targets a proper fixed-prior posterior.
3. New clusters follow the correct conditional prior around `beta*`.

### Validation

Same simulated data, 1000 iterations, three clusters with binary prevalence
5% / 50% / 95%:

| scenario | metric | v2.0 | v2.1 |
|---|---|---|---|
| clean (sigma=0.5) | predictive SD | 1.49 | 1.39 |
| | RMSE | 0.775 | 0.766 |
| | OOS LPS | -1.168 | -1.166 |
| noisy (sigma=2) | predictive SD | ~4.5e19 | 3.9 |
| | RMSE | ~1.3e19 | 2.11 |
| | OOS LPS | -2.827 | -2.219 (oracle -2.13) |
| very noisy (sigma=4) | predictive SD | ~6.9e17 | 6.1 |
| | RMSE | ~1.8e17 | 4.09 |
| | OOS LPS | -3.119 | -2.875 (oracle -2.823) |

`test/runtests.jl` runs 111 tests, including clean, noisy and very-noisy
binary-covariate end-to-end checks.
