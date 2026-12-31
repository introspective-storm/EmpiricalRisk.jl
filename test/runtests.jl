using EmpiricalRisk
using Test

@testset "EmpiricalRisk.jl" begin
    @testset "Step 1: EmpiricalProfile construction" begin
        @testset "Uniform weights" begin
            raw = [0.02, -0.05, 0.01, -0.03, 0.04]
            p = @inferred EmpiricalProfile(raw; horizon=5)

            @test p isa EmpiricalProfile{Float64}
            @test p.horizon == 5
            @test length(p) == 5
            @test eltype(p) === Float64
            @test eltype(typeof(p)) === Float64
            @test p.returns == raw
            @test p.sorted_returns == [-0.05, -0.03, 0.01, 0.02, 0.04]
            @test p.sorted_weights == fill(0.2, 5)
            @test sum(p.sorted_weights) ≈ 1.0
            @test p.n_eff === 5.0

            # Defensive copy: mutating caller array does not mutate profile
            raw[1] = 999.0
            @test p.returns[1] == 0.02
            @test p.sorted_returns[end] == 0.04
        end

        @testset "Weighted & unnormalized weights" begin
            rets = [0.03, -0.04, 0.01, -0.01]
            wghts = [2.0, 4.0, 2.0, 2.0] # sums to 10.0
            p = @inferred EmpiricalProfile(rets; horizon=21, weights=wghts)

            @test p isa EmpiricalProfile{Float64}
            @test p.horizon == 21
            @test p.returns == rets
            @test p.sorted_returns == [-0.04, -0.01, 0.01, 0.03]
            @test p.sorted_weights ≈ [0.4, 0.2, 0.2, 0.2]
            @test sum(p.sorted_weights) ≈ 1.0
            @test p.n_eff ≈ 1.0 / (0.4^2 + 0.2^2 + 0.2^2 + 0.2^2)
        end

        @testset "Zero-weight observations" begin
            rets = [-0.90, -0.02, 0.01, 0.80]
            wghts = [0.0, 1.0, 3.0, 0.0]
            p = @inferred EmpiricalProfile(rets; weights=wghts)

            @test p.sorted_returns == [-0.90, -0.02, 0.01, 0.80]
            @test p.sorted_weights ≈ [0.0, 0.25, 0.75, 0.0]
            @test sum(p.sorted_weights) ≈ 1.0
            @test p.n_eff ≈ 1.0 / (0.25^2 + 0.75^2)
        end

        @testset "Type preservation & promotion" begin
            p32 = @inferred EmpiricalProfile(Float32[-0.02, 0.01, 0.03])
            @test p32 isa EmpiricalProfile{Float32}
            @test p32.n_eff === Float32(3)

            p32w = @inferred EmpiricalProfile(
                Float32[-0.02, 0.01, 0.03];
                weights=Float32[1, 2, 1],
            )
            @test p32w isa EmpiricalProfile{Float32}
            @test p32w.sorted_weights ≈ Float32[0.25, 0.5, 0.25]

            pint = @inferred EmpiricalProfile([-2, 0, 3])
            @test pint isa EmpiricalProfile{Float64}
            @test pint.sorted_returns == [-2.0, 0.0, 3.0]

            pmix = @inferred EmpiricalProfile(Float32[-0.01, 0.02]; weights=[1.0, 3.0])
            @test pmix isa EmpiricalProfile{Float64}
        end

        @testset "Validation guards" begin
            @test_throws ArgumentError EmpiricalProfile(Float64[])
            @test_throws ArgumentError EmpiricalProfile([0.01])
            @test_throws ArgumentError EmpiricalProfile([0.01, 0.02]; horizon=0)
            @test_throws ArgumentError EmpiricalProfile([0.01, 0.02]; horizon=-5)

            @test_throws ArgumentError EmpiricalProfile([0.01, NaN])
            @test_throws ArgumentError EmpiricalProfile([0.01, Inf])
            @test_throws ArgumentError EmpiricalProfile([-Inf, 0.01])

            @test_throws ArgumentError EmpiricalProfile([0.01, 0.02]; weights=[1.0])
            @test_throws ArgumentError EmpiricalProfile([0.01, 0.02]; weights=[-0.1, 1.0])
            @test_throws ArgumentError EmpiricalProfile([0.01, 0.02]; weights=[0.0, 0.0])
            @test_throws ArgumentError EmpiricalProfile([0.01, 0.02]; weights=[NaN, 1.0])
            @test_throws ArgumentError EmpiricalProfile([0.01, 0.02]; weights=[Inf, 1.0])
        end

        @testset "Verbose logging option" begin
            rets = [-0.03, 0.01, 0.04]
            @test_logs EmpiricalProfile(rets)
            @test_logs (:info, "Constructed EmpiricalProfile") EmpiricalProfile(rets; verbose=true)
            @test_logs (:info, "Constructed EmpiricalProfile") EmpiricalProfile(
                rets; weights=[0.0, 1.0, 2.0], horizon=5, verbose=true
            )
        end

        @testset "Display (Base.show)" begin
            p = EmpiricalProfile([-0.05, 0.02, 0.04]; horizon=10, weights=[0.0, 1.0, 3.0])
            compact = sprint(show, p)
            @test occursin("EmpiricalProfile{Float64}", compact)
            @test occursin("n=3", compact)
            @test occursin("horizon=10", compact)
            @test occursin("n_eff=", compact)

            detailed = sprint(show, MIME("text/plain"), p)
            @test occursin("horizon:      10", detailed)
            @test occursin("observations: 3 (2 active)", detailed)
            @test occursin("n_eff (Kish):", detailed)
            @test occursin("return range: [-0.05, 0.04]", detailed)
        end
    end

    @testset "Step 2: Empirical distribution (ecdf & quantile)" begin
        @testset "ecdf exact values & right-continuity" begin
            p = EmpiricalProfile([-0.04, -0.01, 0.01, 0.03]; weights=[4.0, 2.0, 2.0, 2.0])
            # sorted_returns = [-0.04, -0.01, 0.01, 0.03], sorted_weights = [0.4, 0.2, 0.2, 0.2]

            @test @inferred(ecdf(p, -Inf)) === 0.0
            @test @inferred(ecdf(p, -0.10)) === 0.0
            @test @inferred(ecdf(p, -0.04)) ≈ 0.4
            @test @inferred(ecdf(p, -0.02)) ≈ 0.4
            @test @inferred(ecdf(p, -0.01)) ≈ 0.6
            @test @inferred(ecdf(p, 0.01)) ≈ 0.8
            @test @inferred(ecdf(p, 0.03)) === 1.0
            @test @inferred(ecdf(p, 0.50)) === 1.0
            @test @inferred(ecdf(p, Inf)) === 1.0

            # Tied returns: right-continuous sum includes all equal observations
            pties = EmpiricalProfile([-0.05, -0.05, 0.02]; weights=[0.2, 0.3, 0.5])
            @test ecdf(pties, -0.05 - 1e-12) === 0.0
            @test ecdf(pties, -0.05) ≈ 0.5
            @test ecdf(pties, 0.0) ≈ 0.5
            @test ecdf(pties, 0.02) === 1.0
        end

        @testset "quantile exact values & left-continuity" begin
            p = EmpiricalProfile([-0.04, -0.01, 0.01, 0.03]; weights=[4.0, 2.0, 2.0, 2.0])

            @test @inferred(quantile(p, 0.0)) === -0.04
            @test @inferred(quantile(p, 0.01)) === -0.04
            @test @inferred(quantile(p, 0.4)) === -0.04
            @test @inferred(quantile(p, 0.4 + 1e-9)) === -0.01
            @test @inferred(quantile(p, 0.6)) === -0.01
            @test @inferred(quantile(p, 0.6 + 1e-9)) === 0.01
            @test @inferred(quantile(p, 0.8)) === 0.01
            @test @inferred(quantile(p, 0.8 + 1e-9)) === 0.03
            @test @inferred(quantile(p, 1.0)) === 0.03

            # Tied returns
            pties = EmpiricalProfile([-0.05, -0.05, 0.02]; weights=[0.2, 0.3, 0.5])
            @test quantile(pties, 0.0) === -0.05
            @test quantile(pties, 0.2) === -0.05
            @test quantile(pties, 0.35) === -0.05
            @test quantile(pties, 0.5) === -0.05
            @test quantile(pties, 0.5001) === 0.02
            @test quantile(pties, 1.0) === 0.02
        end

        @testset "Zero-weight outliers" begin
            p = EmpiricalProfile(
                [-0.99, -0.05, -0.02, 0.03, 0.99];
                weights=[0.0, 0.4, 0.0, 0.6, 0.0],
            )
            @test ecdf(p, -0.99) === 0.0
            @test ecdf(p, -0.05) ≈ 0.4
            @test ecdf(p, -0.02) ≈ 0.4
            @test ecdf(p, 0.03) ≈ 1.0
            @test ecdf(p, 0.99) === 1.0

            # quantile ignores leading, interior, and trailing zero-weight observations
            @test quantile(p, 0.0) === -0.05
            @test quantile(p, 0.4) === -0.05
            @test quantile(p, 0.4 + 1e-9) === 0.03
            @test quantile(p, 1.0) === 0.03
        end

        @testset "Galois connection: quantile(p, q) <= x  <=>  q <= ecdf(p, x)" begin
            p = EmpiricalProfile(
                [-0.08, -0.05, -0.05, -0.01, 0.0, 0.02, 0.07];
                weights=[0.0, 0.125, 0.125, 0.25, 0.0, 0.375, 0.125],
            )
            # Dyadic weights are exact in IEEE-754 binary floating point
            xs = [-0.10, -0.08, -0.05, -0.03, -0.01, 0.0, 0.02, 0.05, 0.07, 0.10]
            qs = [0.0625, 0.125, 0.25, 0.375, 0.5, 0.75, 0.875, 1.0]
            for x in xs, q in qs
                @test (quantile(p, q) <= x) == (q <= ecdf(p, x))
            end
        end

        @testset "Precision, type stability & zero allocations" begin
            p64 = EmpiricalProfile([-0.04, -0.01, 0.01, 0.03]; weights=[0.4, 0.2, 0.2, 0.2])
            p32 = EmpiricalProfile(
                Float32[-0.04, -0.01, 0.01, 0.03];
                weights=Float32[0.4, 0.2, 0.2, 0.2],
            )

            @test @inferred(ecdf(p32, -0.01)) isa Float32
            @test @inferred(quantile(p32, 0.5)) isa Float32
            @test @inferred(ecdf(p64, 0)) isa Float64
            @test @inferred(quantile(p64, 0)) isa Float64
            @test @inferred(quantile(p64, 1)) isa Float64

            # Warm up and verify 0 heap allocations in a function scope
            alloc_ecdf(prof, x) = @allocated ecdf(prof, x)
            alloc_quantile(prof, q) = @allocated quantile(prof, q)
            ecdf(p64, 0.0)
            quantile(p64, 0.5)
            @test alloc_ecdf(p64, 0.0) == 0
            @test alloc_quantile(p64, 0.5) == 0
        end

        @testset "Validation guards" begin
            p = EmpiricalProfile([-0.02, 0.01, 0.03])
            p32 = EmpiricalProfile(Float32[-0.02, 0.01, 0.03])

            @test_throws ArgumentError ecdf(p, NaN)
            @test_throws ArgumentError quantile(p, NaN)
            @test_throws ArgumentError quantile(p, -Inf)
            @test_throws ArgumentError quantile(p, Inf)
            @test_throws ArgumentError quantile(p, -0.001)
            @test_throws ArgumentError quantile(p, 1.001)
            # Out-of-bounds Float64 caught before Float32 rounding (Float32(nextfloat(1.0)) == 1.0f0)
            @test_throws ArgumentError quantile(p32, nextfloat(1.0))
        end
    end

    @testset "Step 3: Tail risk (value_at_risk & cvar)" begin
        # Helper: direct Rockafellar–Uryasev auxiliary function F_alpha(zeta)
        ru_objective(p, alpha, zeta) =
            zeta + sum(
                w * max(-r - zeta, 0.0) for
                (r, w) in zip(p.sorted_returns, p.sorted_weights)
            ) / (1.0 - alpha)

        @testset "Hand-checked exact uniform cases (exact knot & fractional split)" begin
            # 20 equal-weight returns: worst is -0.10, second worst is -0.05
            rets = vcat([-0.10, -0.05], collect(range(-0.04, 0.13; length=18)))
            p = EmpiricalProfile(rets)

            # alpha = 0.95 => q = 0.05 (exact knot: 19/20 have loss <= 0.05, worst 5% is -0.10)
            @test @inferred(value_at_risk(p, 0.95)) ≈ 0.05
            @test @inferred(cvar(p, 0.95)) ≈ 0.10

            # alpha = 0.90 => q = 0.10 (exact knot: worst 2 observations are -0.10 and -0.05)
            @test value_at_risk(p, 0.90) ≈ 0.04
            @test cvar(p, 0.90) ≈ (0.10 + 0.05) / 2

            # Fractional split: 10 equal-weight returns (w = 0.10 each), alpha = 0.85 => q = 0.15
            # Tail takes full 0.10 weight on -0.20 and 0.05 weight on -0.10
            p10 = EmpiricalProfile([-0.20, -0.10, -0.04, -0.02, 0.0, 0.01, 0.02, 0.03, 0.04, 0.05])
            @test value_at_risk(p10, 0.85) ≈ 0.10
            @test cvar(p10, 0.85) ≈ (0.10 * 0.20 + 0.05 * 0.10) / 0.15
        end

        @testset "Weighted regime distribution & boundary mass splitting" begin
            # Losses: [0.12 (w=0.03), 0.06 (w=0.06), 0.01 (w=0.41), -0.05 (w=0.50)]
            p = EmpiricalProfile(
                [-0.12, -0.06, -0.01, 0.05];
                weights=[0.03, 0.06, 0.41, 0.50],
            )
            # alpha = 0.95 => q = 0.05: takes 0.03 of 0.12 + 0.02 of 0.06
            @test value_at_risk(p, 0.95) ≈ 0.06
            @test cvar(p, 0.95) ≈ (0.03 * 0.12 + 0.02 * 0.06) / 0.05

            # Single-observation tail: alpha = 0.99 => q = 0.01 <= w_1 = 0.03
            @test value_at_risk(p, 0.99) ≈ 0.12
            @test cvar(p, 0.99) ≈ 0.12
        end

        @testset "Independent Rockafellar–Uryasev minimization check" begin
            p = EmpiricalProfile(
                [-0.15, -0.09, -0.09, -0.03, 0.01, 0.04, 0.11];
                weights=[0.0, 0.04, 0.06, 0.15, 0.25, 0.30, 0.20],
            )
            losses = -p.sorted_returns
            candidates = vcat(
                losses,
                [(losses[i] + losses[i + 1]) / 2 for i in 1:(length(losses) - 1)],
                [minimum(losses) - 0.1, maximum(losses) + 0.1],
            )

            for alpha in (0.50, 0.75, 0.90, 0.95, 0.99)
                v = value_at_risk(p, alpha)
                c = cvar(p, alpha)

                # Optimal zeta = VaR achieves exact CVaR
                @test c ≈ ru_objective(p, alpha, v) atol=1e-12
                # No zeta anywhere can beat CVaR (global minimum of F_alpha)
                @test all(c <= ru_objective(p, alpha, z) + 1e-12 for z in candidates)
                # VaR <= CVaR always
                @test v <= c
            end
        end

        @testset "Edge cases: zero weights, ties, constant returns, large shifts" begin
            # Zero-weight outliers (leading, interior, trailing)
            p_zero = EmpiricalProfile(
                [-0.99, -0.10, -0.05, 0.02, 0.99];
                weights=[0.0, 0.04, 0.0, 0.96, 0.0],
            )
            @test value_at_risk(p_zero, 0.95) ≈ -0.02
            @test cvar(p_zero, 0.95) ≈ (0.04 * 0.10 + 0.01 * (-0.02)) / 0.05
            @test value_at_risk(p_zero, 0.99) ≈ 0.10
            @test cvar(p_zero, 0.99) ≈ 0.10

            # Ties at the tail cutoff
            p_ties = EmpiricalProfile([-0.08, -0.08, -0.02, 0.03]; weights=[0.03, 0.05, 0.42, 0.50])
            @test value_at_risk(p_ties, 0.95) ≈ 0.08
            @test cvar(p_ties, 0.95) ≈ 0.08

            # Constant returns (exact shift invariance, zero cancellation)
            p_const = EmpiricalProfile(fill(0.05, 10); weights=collect(1.0:10.0))
            @test value_at_risk(p_const, 0.95) === -0.05
            @test cvar(p_const, 0.95) === -0.05

            # Huge constant shift (numerical stability)
            base_rets = [-0.12, -0.06, -0.01, 0.05]
            wghts = [0.03, 0.06, 0.41, 0.50]
            p_base = EmpiricalProfile(base_rets; weights=wghts)
            p_big = EmpiricalProfile(base_rets .+ 1.0e6; weights=wghts)
            @test cvar(p_big, 0.95) ≈ cvar(p_base, 0.95) - 1.0e6 atol=1e-9
        end

        @testset "Coherence axioms & monotonicity in alpha" begin
            w = [0.02, 0.05, 0.08, 0.10, 0.15, 0.20, 0.25, 0.15]
            rA = [-0.14, -0.02, -0.08, 0.03, -0.01, 0.05, 0.02, 0.09]
            rB = [-0.03, -0.15, 0.04, -0.07, 0.02, -0.01, 0.06, 0.01]
            pA = EmpiricalProfile(rA; weights=w)
            pB = EmpiricalProfile(rB; weights=w)
            pSum = EmpiricalProfile(rA .+ rB; weights=w)

            for alpha in (0.75, 0.90, 0.95, 0.99)
                # 1. Monotonicity: R_dom >= R_A pointwise => CVaR(R_dom) <= CVaR(R_A)
                pDom = EmpiricalProfile(rA .+ 0.02; weights=w)
                @test cvar(pDom, alpha) <= cvar(pA, alpha)

                # 2. Translation invariance: CVaR(R + c) == CVaR(R) - c
                c_shift = 0.035
                pShift = EmpiricalProfile(rA .+ c_shift; weights=w)
                @test cvar(pShift, alpha) ≈ cvar(pA, alpha) - c_shift atol=1e-12

                # 3. Positive homogeneity: CVaR(lambda * R) == lambda * CVaR(R)
                lambda = 2.5
                pScaled = EmpiricalProfile(lambda .* rA; weights=w)
                @test cvar(pScaled, alpha) ≈ lambda * cvar(pA, alpha) atol=1e-12

                # 4. Subadditivity (diversification): CVaR(A + B) <= CVaR(A) + CVaR(B)
                @test cvar(pSum, alpha) <= cvar(pA, alpha) + cvar(pB, alpha) + 1e-12
            end

            # Monotonicity in confidence level alpha
            @test cvar(pA, 0.99) >= cvar(pA, 0.95) >= cvar(pA, 0.90) >= cvar(pA, 0.75)
            @test value_at_risk(pA, 0.99) >= value_at_risk(pA, 0.95) >= value_at_risk(pA, 0.90)
        end

        @testset "Precision, type stability & zero allocations" begin
            p64 = EmpiricalProfile([-0.12, -0.06, -0.01, 0.05]; weights=[0.03, 0.06, 0.41, 0.50])
            p32 = EmpiricalProfile(
                Float32[-0.12, -0.06, -0.01, 0.05];
                weights=Float32[0.03, 0.06, 0.41, 0.50],
            )

            @test @inferred(value_at_risk(p32, 0.95)) isa Float32
            @test @inferred(cvar(p32, 0.95)) isa Float32
            @test @inferred(value_at_risk(p64, 0.95)) isa Float64
            @test @inferred(cvar(p64, 0.95)) isa Float64

            alloc_var(prof, a) = @allocated value_at_risk(prof, a)
            alloc_cvar(prof, a) = @allocated cvar(prof, a)
            value_at_risk(p64, 0.95)
            cvar(p64, 0.95)
            @test alloc_var(p64, 0.95) == 0
            @test alloc_cvar(p64, 0.95) == 0
        end

        @testset "Validation guards" begin
            p = EmpiricalProfile([-0.05, 0.01, 0.03])
            p32 = EmpiricalProfile(Float32[-0.05, 0.01, 0.03])

            for fn in (value_at_risk, cvar)
                @test_throws ArgumentError fn(p, 0.0)
                @test_throws ArgumentError fn(p, 1.0)
                @test_throws ArgumentError fn(p, -0.1)
                @test_throws ArgumentError fn(p, 1.1)
                @test_throws ArgumentError fn(p, NaN)
                @test_throws ArgumentError fn(p, Inf)
                @test_throws ArgumentError fn(p, -Inf)
                # Float64 prevfloat(1.0) rounds to 1.0f0 in Float32 => must throw, never NaN
                @test_throws ArgumentError fn(p32, prevfloat(1.0))
                @test_throws ArgumentError fn(p32, nextfloat(0.0))
            end
        end
    end

    @testset "Step 4: Gaussian kernel weighting & kish_neff" begin
        @testset "GaussianKernel construction & validation" begin
            k64 = @inferred GaussianKernel(0.25)
            @test k64 isa GaussianKernel{Float64}
            @test k64 isa AbstractKernel
            @test k64.bandwidth === 0.25

            k32 = @inferred GaussianKernel(0.25f0)
            @test k32 isa GaussianKernel{Float32}

            kint = @inferred GaussianKernel(2)
            @test kint isa GaussianKernel{Float64}
            @test kint.bandwidth === 2.0

            @test_throws ArgumentError GaussianKernel(0.0)
            @test_throws ArgumentError GaussianKernel(-0.5)
            @test_throws ArgumentError GaussianKernel(NaN)
            @test_throws ArgumentError GaussianKernel(Inf)
            @test_throws ArgumentError GaussianKernel(-Inf)
        end

        @testset "Exact Gaussian weights, symmetry & bandwidth limits" begin
            vols = [0.10, 0.15, 0.20, 0.25, 0.30]
            target = 0.20
            h = 0.05
            k = GaussianKernel(h)

            w = @inferred kernel_weights(k, vols, target)
            raw = [exp(-0.5 * ((v - target) / h)^2) for v in vols]
            expected = raw ./ sum(raw)

            @test w ≈ expected
            @test sum(w) ≈ 1.0
            @test all(>(0.0), w)
            # Peak at target and symmetric around target
            @test argmax(w) == 3
            @test w[1] ≈ w[5]
            @test w[2] ≈ w[4]

            # Large bandwidth approaches uniform 1/n
            w_wide = kernel_weights(GaussianKernel(1.0e6), vols, target)
            @test w_wide ≈ fill(0.2, 5) atol=1e-10

            # Small bandwidth concentrates on exact match
            w_narrow = kernel_weights(GaussianKernel(1.0e-4), vols, target)
            @test w_narrow ≈ [0.0, 0.0, 1.0, 0.0, 0.0] atol=1e-12
        end

        @testset "Numerical stability: extreme vol spikes & u^2 overflow" begin
            # Far outside history: raw exp(-0.5 * u^2) underflows to 0.0 for every point
            # Here u = [-900, -800, -700] => -0.5 * u^2 < -245000 << -745
            vols = [0.10, 0.20, 0.30]
            w_spike = kernel_weights(GaussianKernel(0.001), vols, 1.0)
            @test all(isfinite, w_spike)
            @test sum(w_spike) ≈ 1.0
            @test w_spike ≈ [0.0, 0.0, 1.0]

            # Extreme overflow where every u^2 == Inf (tests min-distance tie fallback)
            # Dyadic values guarantee exact equal distance |0.25 - 0.50| == |0.75 - 0.50| == 0.25
            vols_tie = [0.25, 0.75, 1.25]
            w_ovf = kernel_weights(GaussianKernel(1.0e-200), vols_tie, 0.50)
            @test all(isfinite, w_ovf)
            @test sum(w_ovf) ≈ 1.0
            @test w_ovf == [0.5, 0.5, 0.0]
        end

        @testset "kish_neff & end-to-end EmpiricalProfile integration" begin
            vols = [0.12, 0.14, 0.18, 0.22, 0.25, 0.35, 0.40, 0.19]
            rets = [0.02, 0.01, -0.03, -0.05, -0.08, -0.15, -0.12, 0.04]
            w = kernel_weights(GaussianKernel(0.05), vols, 0.20)

            p = EmpiricalProfile(rets; horizon=21, weights=w)
            @test @inferred(kish_neff(w)) ≈ p.n_eff
            # Unnormalized invariance
            @test kish_neff(7.5 .* w) ≈ kish_neff(w)
            @test kish_neff(fill(1.0, 10)) ≈ 10.0
            @test kish_neff([0.0, 5.0, 0.0]) ≈ 1.0

            # Full pipeline works end-to-end
            @test 0.0 <= ecdf(p, 0.0) <= 1.0
            @test value_at_risk(p, 0.95) <= cvar(p, 0.95)
        end

        @testset "Precision, type stability & zero allocations" begin
            vols64 = [0.15, 0.20, 0.25, 0.30]
            out64 = Vector{Float64}(undef, 4)
            k64 = GaussianKernel(0.05)

            @test kernel_weights!(out64, k64, vols64, 0.20) === out64
            @test out64 ≈ kernel_weights(k64, vols64, 0.20)

            vols32 = Float32[0.15, 0.20, 0.25, 0.30]
            k32 = GaussianKernel(0.05f0)
            w32 = @inferred kernel_weights(k32, vols32, 0.20f0)
            @test w32 isa Vector{Float32}
            @test sum(w32) ≈ 1.0f0

            alloc_kw!(o, k, s, t) = @allocated kernel_weights!(o, k, s, t)
            alloc_neff(w) = @allocated kish_neff(w)
            kernel_weights!(out64, k64, vols64, 0.20)
            kish_neff(out64)
            @test alloc_kw!(out64, k64, vols64, 0.20) == 0
            @test alloc_neff(out64) == 0
        end

        @testset "Validation guards" begin
            k = GaussianKernel(0.1)
            out = Vector{Float64}(undef, 3)

            @test_throws ArgumentError kernel_weights(k, Float64[], 0.2)
            @test_throws ArgumentError kernel_weights!(Vector{Float64}(undef, 2), k, [0.1, 0.2, 0.3], 0.2)
            @test_throws ArgumentError kernel_weights(k, [0.1, NaN, 0.3], 0.2)
            @test_throws ArgumentError kernel_weights(k, [0.1, Inf, 0.3], 0.2)
            @test_throws ArgumentError kernel_weights(k, [0.1, 0.2, 0.3], NaN)
            @test_throws ArgumentError kernel_weights(k, [0.1, 0.2, 0.3], Inf)
            # Float64 tiny bandwidths: subnormal (inv_h == Inf32) and zero underflow in Float32
            @test_throws ArgumentError kernel_weights!(
                Vector{Float32}(undef, 3),
                GaussianKernel(1.0e-45),
                Float32[0.1, 0.2, 0.3],
                0.2f0,
            )
            @test_throws ArgumentError kernel_weights!(
                Vector{Float32}(undef, 3),
                GaussianKernel(1.0e-50),
                Float32[0.1, 0.2, 0.3],
                0.2f0,
            )

            @test_throws ArgumentError kish_neff(Float64[])
            @test_throws ArgumentError kish_neff([-0.1, 1.0])
            @test_throws ArgumentError kish_neff([0.0, 0.0])
            @test_throws ArgumentError kish_neff([NaN, 1.0])
            @test_throws ArgumentError kish_neff([Inf, 1.0])
            @test_throws ArgumentError kish_neff([1.0e308, 1.0e308])
        end
    end
end
