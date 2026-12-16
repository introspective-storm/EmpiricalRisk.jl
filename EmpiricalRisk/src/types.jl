"""
    EmpiricalProfile{T<:AbstractFloat}

    A weighted, sorted empirical distriubtion over forward returns,
    retaining the original chronological order (`sample`) so autocorrelation and block-bootstrap diagnostics remain exact
"""
struct EmpiricalProfile{T<:AbstractFloat}
    horizon::Int
    returns::Vector{T}        # Chronological order (for Newey-West n_eff & block-bootstraping)
    sorted_returns::Vector{T} # Sorted ascending (for fast CDF & quantile lookup)
    sorted_weights::Vector{T} # Normalized weights summing to 1.0
    cdf_midpoints::Vector{T}  # Hazen midpoint cumulative probabilities
    kish_neff::T              # Effective sample size under regime wieghting
end

function EmpiricalProfile(
    returns::AbstractVector{<:Real};
    horizon::Int=1,
    weights::Union{Nothing,AbstractVector{<:Real}}=nothing
)
    n = length(returns)
    n >= 2 || throw(ArgumentError("returns must contain at least 2 observations"))
    horizon >= 1 || throw(ArgumentError("horizon must be >= 1"))

    rets = Float64.(collect(returns))

    if isnothing(weights)
        wghts = fill(1.0/n, n)
    else length(weights) == n || throw(ArgumentError("weights length must match returns length ($n)"))
        all(>=(0.0), weights) ||throw(ArgumentError("weights must be non-negative"))
        s = Float64(sum(weights))
        s > 0.0 || throw(ArgumentError("weights must sum to a postive value"))
        wghts = Float64.(collect(weights)) ./ s
    end

    perm = sortperm(rets)
    sorted_rets = rets[perm]
    sorted_wghts = wghts[perm]

    cdf_mid = cumsum(sorted_wghts) .- 0.5 .* sorted_wghts
    kish = 1.0 / sum(abs2, sorted_wghts)

    return EmpiricalProfile{Float64}(
        horizon,
        rets,
        sorted_rets,
        sorted_wghts,
        cdf_mid,
        kish
    )
end
