_profile_eltype(::AbstractVector{R}, ::Nothing) where {R<:Real} = float(R)
_profile_eltype(::AbstractVector{R}, ::AbstractVector{W}) where {R<:Real,W<:Real} =
    float(promote_type(R, W))

"""
    AbstractKernel

Abstract supertype for non-parametric conditioning kernels used to compute
normalized observation weights (e.g. [`GaussianKernel`](@ref)).
"""
abstract type AbstractKernel end

"""
    EmpiricalProfile{T<:AbstractFloat}

A validated, pre-indexed empirical distribution over forward returns.

Stores chronological forward returns (`returns`, positive = gain, negative = loss)
alongside ascending `sorted_returns` and aligned normalized `sorted_weights` so
downstream tail-risk and CDF queries run without re-sorting.

# Fields
- `horizon::Int`: Forward return horizon (e.g. trading days), `>= 1`.
- `returns::Vector{T}`: Defensive copy of chronological forward returns.
- `sorted_returns::Vector{T}`: Forward returns sorted ascending (left tail = worst losses).
- `sorted_weights::Vector{T}`: Non-negative normalized weights summing to `1`, aligned with `sorted_returns`.
- `n_eff::T`: Kish effective sample size `1 / sum(w^2)`.
"""
struct EmpiricalProfile{T<:AbstractFloat}
    horizon::Int
    returns::Vector{T}
    sorted_returns::Vector{T}
    sorted_weights::Vector{T}
    n_eff::T
end

"""
    EmpiricalProfile(returns; horizon=1, weights=nothing, verbose=false)

Construct an `EmpiricalProfile` from raw chronological forward `returns`.

Performs all one-time validation, normalization, sorting, and Kish effective sample
size (`n_eff`) computation upfront:
- Requires `length(returns) >= 2`, `horizon >= 1`, and all values finite.
- When `weights === nothing`, assigns uniform weights `1 / n` (`n_eff == n`).
- When `weights` is provided, requires matching length, finite non-negative entries,
  and a strictly positive sum, then normalizes weights to sum to `1`.
- Copies `returns` defensively so later mutations to the caller's vector do not
  affect the profile.
- Set `verbose=true` to emit a structured `@info` summary of the constructed profile.
"""
function EmpiricalProfile(
    returns::AbstractVector{<:Real};
    horizon::Int = 1,
    weights::Union{Nothing,AbstractVector{<:Real}} = nothing,
    verbose::Bool = false,
)
    Base.require_one_based_indexing(returns)
    n = length(returns)
    n >= 2 || throw(ArgumentError("returns must contain at least 2 observations, got $n"))
    horizon >= 1 || throw(ArgumentError("horizon must be >= 1, got $horizon"))

    T = _profile_eltype(returns, weights)

    rets = Vector{T}(undef, n)
    @inbounds for i in 1:n
        r = T(returns[i])
        isfinite(r) || throw(ArgumentError("returns must contain only finite values"))
        rets[i] = r
    end

    if isnothing(weights)
        sorted_returns = sort(rets)
        sorted_weights = fill(inv(T(n)), n)
        n_eff = T(n)
        n_active = n
    else
        Base.require_one_based_indexing(weights)
        length(weights) == n || throw(
            ArgumentError("weights length ($(length(weights))) must match returns length ($n)")
        )

        w_sum = zero(T)
        @inbounds for i in 1:n
            w = T(weights[i])
            (isfinite(w) && w >= zero(T)) ||
                throw(ArgumentError("weights must be finite and non-negative"))
            w_sum += w
        end
        (isfinite(w_sum) && w_sum > zero(T)) ||
            throw(ArgumentError("weights must sum to a finite positive value"))

        perm = sortperm(rets)
        sorted_returns = Vector{T}(undef, n)
        sorted_weights = Vector{T}(undef, n)
        sum_w2 = zero(T)
        n_active = 0
        @inbounds for i in 1:n
            idx = perm[i]
            sorted_returns[i] = rets[idx]
            w_norm = T(weights[idx]) / w_sum
            sorted_weights[i] = w_norm
            sum_w2 += w_norm * w_norm
            if w_norm > zero(T)
                n_active += 1
            end
        end
        n_eff = inv(sum_w2)
    end

    if verbose
        @info "Constructed EmpiricalProfile" horizon n n_active weighting=(
            isnothing(weights) ? :uniform : :weighted
        ) n_eff min_return=sorted_returns[1] max_return=sorted_returns[end]
    end

    return EmpiricalProfile{T}(horizon, rets, sorted_returns, sorted_weights, n_eff)
end

Base.length(p::EmpiricalProfile) = length(p.returns)
Base.eltype(::Type{EmpiricalProfile{T}}) where {T} = T
Base.eltype(p::EmpiricalProfile) = eltype(typeof(p))

function Base.show(io::IO, p::EmpiricalProfile{T}) where {T}
    print(
        io,
        "EmpiricalProfile{", T, "}(n=", length(p),
        ", horizon=", p.horizon,
        ", n_eff=", round(p.n_eff; digits=2), ")",
    )
end

function Base.show(io::IO, ::MIME"text/plain", p::EmpiricalProfile{T}) where {T}
    n = length(p)
    n_active = count(>(zero(T)), p.sorted_weights)
    println(io, "EmpiricalProfile{", T, "}")
    println(io, "  horizon:      ", p.horizon)
    println(io, "  observations: ", n, " (", n_active, " active)")
    println(io, "  n_eff (Kish): ", round(p.n_eff; digits=2))
    print(io, "  return range: [", p.sorted_returns[1], ", ", p.sorted_returns[end], "]")
end
