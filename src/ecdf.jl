"""
    ecdf(p::EmpiricalProfile{T}, x::Real) -> T

Evaluate the right-continuous empirical cumulative distribution function at `x`
in return space: `P(R <= x) = sum(w_i for r_i <= x)`.

Throws `ArgumentError` if `x` is `NaN`. Returns `zero(T)` for `x < minimum(p.sorted_returns)`
and `one(T)` for `x >= maximum(p.sorted_returns)`.
"""
function ecdf(p::EmpiricalProfile{T}, x::Real) where {T}
    isnan(x) && throw(ArgumentError("x must not be NaN"))

    sr = p.sorted_returns
    sw = p.sorted_weights
    idx = searchsortedlast(sr, x)

    idx == 0 && return zero(T)
    idx == length(sr) && return one(T)

    acc = zero(T)
    @inbounds for i in 1:idx
        acc += sw[i]
    end
    return min(acc, one(T))
end

"""
    quantile(p::EmpiricalProfile{T}, q::Real) -> T

Evaluate the left-continuous empirical quantile (generalized inverse ECDF) at
probability `q ∈ [0, 1]` in return space: `inf { x : ecdf(p, x) >= q }`.

Zero-weight observations are skipped (including at `q = 0` and `q = 1`).
Throws `ArgumentError` if `q` is not in `[0, 1]` or is `NaN`.
"""
function Statistics.quantile(p::EmpiricalProfile{T}, q::Real) where {T}
    (zero(T) <= q <= one(T)) ||
        throw(ArgumentError("quantile probability q must be in [0, 1], got $q"))

    qt = T(q)
    sr = p.sorted_returns
    sw = p.sorted_weights
    n = length(sr)

    cum_w = zero(T)
    last_pos = 0
    @inbounds for i in 1:n
        w = sw[i]
        if w > zero(T)
            last_pos = i
            cum_w += w
            if cum_w >= qt
                return sr[i]
            end
        end
    end
    return @inbounds sr[last_pos]
end
