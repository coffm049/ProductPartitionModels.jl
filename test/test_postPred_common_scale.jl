# test_postPred_common_scale.jl
#
# Regression tests for the v2.1 common-effect scale fix.
#
# v2.0 standardised each covariate with *cluster-specific* means/sds inside the
# likelihood (`aux_moments_k`).  The stored regression slopes therefore lived on
# a different scale in every cluster, yet `update_lik_params!` pooled them into
# a single `prior_mean_beta` and shrank each cluster toward it.  For a binary
# covariate with very different prevalence across clusters this is dimensionally
# inconsistent: the same pooled z-scale slope implies wildly different effects on
# the original X scale, which makes the posterior predictive variance (and hence
# LPS) blow up.
#
# v2.1 uses one fixed, global covariate transform for the regression, so every
# cluster's slope is on the same scale and the shared/common effect is well
# defined.  These tests pin down (1) the transform, (2) that the likelihood is
# scale-consistent across clusters, and (3) that an end-to-end fit on a small
# binary-covariate data set gives sane predictions.

using Test
using Random
using Statistics
using LinearAlgebra
using ProductPartitionModels

const PPM = ProductPartitionModels

# ---------------------------------------------------------------------------
# 1. global_moments: one transform for all regression covariates
# ---------------------------------------------------------------------------

@testset "global_moments is a fixed, global transform" begin

    X = hcat(ones(20),
             vcat(ones(5), zeros(15)),      # binary, 25% ones
             collect(1.0:20.0),             # continuous
             fill(3.0, 20))                 # constant

    means, sds, isconst = PPM.global_moments(X)

    @test isconst == [true, false, false, true]
    @test means[1] == 1.0 && sds[1] == 1.0          # intercept: z == 0
    @test means[2] ≈ 0.25
    @test sds[2] ≈ sqrt(0.25 * 0.75 * 20 / 19)      # sample sd
    @test means[3] ≈ 10.5
    @test sds[3] ≈ std(1.0:20.0)
    @test means[4] == 3.0 && sds[4] == 1.0          # constant: z == 0

    # Missing values are skipped, not treated as zero.
    Xm = Matrix{Union{Missing,Float64}}(undef, 4, 1)
    Xm[:, 1] = [1.0, missing, 3.0, missing]
    m_m, s_m, c_m = PPM.global_moments(Xm)
    @test m_m[1] ≈ 2.0
    @test s_m[1] ≈ sqrt(2.0)
    @test c_m[1] == false
end

# ---------------------------------------------------------------------------
# 2. likelihood is scale-consistent across clusters with different prevalence
# ---------------------------------------------------------------------------

@testset "binary effect is identical across clusters with different prevalence" begin

    n_per = 40
    rng = MersenneTwister(3)
    prevA, prevB = 0.05, 0.95

    xb = vcat(vcat(ones(round(Int, prevA * n_per)), zeros(n_per - round(Int, prevA * n_per))),
              vcat(ones(round(Int, prevB * n_per)), zeros(n_per - round(Int, prevB * n_per))))
    xc = randn(rng, 2n_per)
    C = vcat(fill(1, n_per), fill(2, n_per))
    X = hcat(ones(2n_per), xb, xc)
    y = randn(rng, 2n_per)

    model = PPM.Model_PPMx(y, X, C)
    _, Xstats, _ = PPM.get_lcohlsim(model.state.C, model.X,
                                    model.state.cohesion, model.state.similarity)

    # A common X-scale effect.  On the global z-scale this is beta_x .* Xsds,
    # and it is the SAME vector for every cluster, which is the point of v2.1.
    beta_x = [0.0, 1.5, 0.7]

    for k in 1:2
        lp = deepcopy(model.state.lik_params[k])
        lp.beta = beta_x .* model.state.Xsds

        means = Float64[]
        for xbinval in (0.0, 1.0)
            row = reshape([1.0, xbinval, 0.25], 1, 3)
            res = PPM.llik_k([0.0], row, [PPM.ObsXIndx(vec(row))], lp,
                             Xstats[k], model.state.similarity,
                             model.state.Xmeans, model.state.Xsds)
            push!(means, res[:means][1])
        end

        # changing the binary covariate by one unit changes the mean by exactly
        # the X-scale effect, regardless of the cluster's prevalence
        @test means[2] - means[1] ≈ beta_x[2]
    end
end

# ---------------------------------------------------------------------------
# 3. new-cluster draw leaves constant columns alone
# ---------------------------------------------------------------------------

@testset "new-cluster centering skips constant covariates" begin

    n = 30
    rng = MersenneTwister(5)
    xc = randn(rng, n)
    X = hcat(ones(n), xc)
    C = ones(Int, n)
    y = randn(rng, n)

    model = PPM.Model_PPMx(y, X, C)
    @test model.state.Xconst == [true, false]

    draw = Dict{Symbol,Any}()
    draw[:C] = copy(C)
    draw[:lik_params] = [Dict{Symbol,Any}(:mu => 0.0, :sig => 1.0,
                                         :beta => copy(model.state.lik_params[1].beta))]
    draw[:baseline] = Dict{Symbol,Any}(:mu0 => 0.0, :sig0 => 20.0)
    draw[:prior_mean_beta] = [7.0, -2.0]

    upd = [:mu, :sig, :beta, :mu0, :sig0]
    Random.seed!(11)
    raw = PPM.simpri_lik_params(deepcopy(model.state.baseline),
                                model.p, model.state.lik_params[1], upd)
    Random.seed!(11)
    got = PPM.new_cluster_params(draw, model, upd)

    # intercept column (constant) is not shifted; the free column is
    @test got.beta[1] ≈ raw.beta[1]
    @test got.beta[2] ≈ raw.beta[2] + (-2.0)
end

# ---------------------------------------------------------------------------
# 4. end-to-end: small binary-covariate fits predict sensibly
# ---------------------------------------------------------------------------

"""
Generate three clusters whose binary covariate has very different prevalence
(5%, 50%, 95%) but whose X-scale effect is the same.  This is the setting where
v2.0's cluster-specific standardisation made the shared effect inconsistent.
"""
function simulate_binary(; sig, seed=101, n_per=50,
    beta_x=[0.0, 1.5, 0.7], mu=[0.0, 1.0, -0.5], prev=[0.05, 0.5, 0.95])
    rng = MersenneTwister(seed)
    xb = Float64[]
    xc = Float64[]
    C = Int[]
    for k in 1:3
        nb = rand(rng, PPM.Binomial(n_per, prev[k]))
        append!(xb, vcat(ones(nb), zeros(n_per - nb)))
        append!(xc, randn(rng, n_per))
        append!(C, fill(k, n_per))
    end
    X = hcat(ones(length(C)), xb, xc)
    y = [mu[C[i]] + dot(X[i, :], beta_x) + sig * randn(rng) for i in 1:length(C)]
    return X, y, C, beta_x, mu, sig, prev
end

function fit_and_score(X, y, C, beta_x, mu, sig, prev; niter=250, Np=200)
    model = PPM.Model_PPMx(y, X, C)
    Random.seed!(7)
    sims = PPM.mcmc!(model, niter; save=true, mixDPM=true, upd_c_mtd=:MH,
                     report_filename=tempname(), report_freq=10^9)

    sims_post = sims[(niter ÷ 4 + 1):end]   # drop a quarter as burn-in

    # out-of-sample data from the same generative process (different seed)
    rng = MersenneTwister(999)
    g = rand(rng, 1:3, Np)
    xb_pred = [rand(rng) < prev[g[i]] ? 1.0 : 0.0 for i in 1:Np]
    xc_pred = randn(rng, Np)
    Xpred = hcat(ones(Np), xb_pred, xc_pred)
    ypred = [mu[g[i]] + dot(Xpred[i, :], beta_x) + sig * randn(rng) for i in 1:Np]

    lD = PPM.postPredLogdens(Xpred, ypred, model, sims_post; crossxy=false)
    lps = mean(PPM.logsumexp(lD; dims=1)[1, :] .- log(size(lD, 1)))

    Yp, _, Mp = PPM.postPred(Xpred, model, sims_post)
    pred_sd = mean(std(Yp, dims=1))
    pred_rmse = sqrt(mean((vec(mean(Mp, dims=1)) .- ypred) .^ 2))

    # common effect on the original X scale
    bs = reduce(hcat, [s[:prior_mean_beta] for s in sims_post])
    bs_x = vec(mean(bs, dims=2)) ./ model.state.Xsds

    return model, sims_post, lps, pred_sd, pred_rmse, bs_x
end

@testset "clean binary data (sigma=0.5)" begin
    X, y, C, beta_x, mu, sig, prev = simulate_binary(sig=0.5)
    model, sims_post, lps, pred_sd, pred_rmse, bs_x =
        fit_and_score(X, y, C, beta_x, mu, sig, prev)

    @test !isempty(sims_post)
    @test isfinite(lps)
    @test pred_sd < 2.0          # v2.0 blow-up is orders of magnitude larger
    @test pred_rmse < 1.5
    @test 0.3 < bs_x[2] < 2.5    # binary slope, truth 1.5
    @test 0.0 < bs_x[3] < 1.5    # continuous slope, truth 0.7
end

@testset "noisy binary data (sigma=2)" begin
    X, y, C, beta_x, mu, sig, prev = simulate_binary(sig=2.0)
    model, sims_post, lps, pred_sd, pred_rmse, _ =
        fit_and_score(X, y, C, beta_x, mu, sig, prev)

    # v2.0 produced predictive sds of order 1e19 here; v2.1 stays near the
    # noise scale.
    @test isfinite(lps)
    @test lps > -3.5
    @test pred_sd < 8.0
    @test pred_rmse < 6.0
end

@testset "very noisy binary data (sigma=4)" begin
    X, y, C, beta_x, mu, sig, prev = simulate_binary(sig=4.0)
    model, sims_post, lps, pred_sd, pred_rmse, _ =
        fit_and_score(X, y, C, beta_x, mu, sig, prev; niter=200)

    @test isfinite(lps)
    @test lps > -5.0
    @test pred_sd < 12.0
    @test pred_rmse < 8.0
end

println("\npostPred common-scale regression tests passed.")
