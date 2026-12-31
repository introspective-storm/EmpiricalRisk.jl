function _validate_alpha(::Type{T}, alpha::Real) where {T<:AbstractFloat}
    (zero(T) < alpha < one(T)) ||
        throw(ArgumentError("confidence level alpha must be in (0, 1), got $alpha"))
    a = T(alpha)
    q = one(T) - a
    (a > zero(T) && q > zero(T)) || throw(
        ArgumentError(
            "confidence level alpha=$alpha is too close to 0 or 1 for precision $T"
        ),
    )
    return a, q
end

"""
    value_at_risk(p::EmpiricalProfile{T}, alpha::Real) -> T

Compute the empirical Value at Risk (VaR) at confidence level `alpha ∈ (0, 1)`
in **loss space** (`L = -R`, so positive values represent losses):

```math
\\mathrm{VaR}_\\alpha(L) = \\inf \\{ \\zeta \\in \\mathbb{R} : P(L \\le \\zeta) \\ge \\alpha \\}
```

This is the leftmost optimal threshold `ζ*` minimizing the Rockafellar–Uryasev
auxiliary function `F_α(ζ)`. Zero-weight observations are skipped.
"""
function value_at_risk(p::EmpiricalProfile{T}, alpha::Real) where {T}
    a, _ = _validate_alpha(T, alpha)

    sr = p.sorted_returns
    sw = p.sorted_weights
    n = length(sr)

    cum_w = zero(T)
    last_pos = 0
    @inbounds for i in n:-1:1
        w = sw[i]
        if w > zero(T)
            last_pos = i
            cum_w += w
            if cum_w >= a
                return -sr[i]
            end
        end
    end
    return @inbounds -sr[last_pos]
end

"""
    cvar(p::EmpiricalProfile{T}, alpha::Real) -> T

Compute the exact weighted empirical Conditional Value at Risk (CVaR / Expected Shortfall)
at confidence level `alpha ∈ (0, 1)` in **loss space** (`L = -R`, so positive values
represent losses) via the Rockafellar–Uryasev (2000, 2002) variational formulation:

```math
\\mathrm{CVaR}_\\alpha(L) = \\min_{\\zeta \\in \\mathbb{R}}
    \\left\\{ \\zeta + \\frac{1}{1 - \\alpha} \\mathbb{E}[\\max(L - \\zeta, 0)] \\right\\}
```

Does not depend on computing VaR first: directly identifies an optimal threshold
`ζ* = -r_{(k*)}` where `0 ∈ ∂F_α(ζ*)` (which recovers a VaR minimizer as a byproduct)
and evaluates the non-negative excess sum `ζ* + (1 / (1 - α)) * Σ w_i (r_{(k*)} - r_{(i)})`,
avoiding catastrophic cancellation and ensuring exact coherence.
"""
function cvar(p::EmpiricalProfile{T}, alpha::Real) where {T}
    _, q = _validate_alpha(T, alpha)

    sr = p.sorted_returns
    sw = p.sorted_weights
    n = length(sr)

    cum_w = zero(T)
    k_star = 0
    @inbounds for i in 1:n
        w = sw[i]
        if w > zero(T)
            k_star = i
            cum_w += w
            if cum_w >= q
                break
            end
        end
    end

    r_star = @inbounds sr[k_star]
    excess = zero(T)
    @inbounds for i in 1:(k_star - 1)
        w = sw[i]
        if w > zero(T)
            excess += w * (r_star - sr[i])
        end
    end

    return -r_star + excess / q
end
