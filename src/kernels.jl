"""
    GaussianKernel{T<:AbstractFloat} <: AbstractKernel

Gaussian conditioning kernel with strictly positive, finite `bandwidth::T`:

```math
K(u) = \\exp\\!\\left(-\\frac{1}{2} u^2\\right), \\qquad u = \\frac{v_i - v_{\\text{target}}}{h}
```

Use with [`kernel_weights`](@ref) or [`kernel_weights!`](@ref).
"""
struct GaussianKernel{T<:AbstractFloat} <: AbstractKernel
    bandwidth::T

    function GaussianKernel{T}(bandwidth::T) where {T<:AbstractFloat}
        (isfinite(bandwidth) && bandwidth > zero(T)) ||
            throw(ArgumentError("bandwidth must be finite and > 0, got $bandwidth"))
        return new{T}(bandwidth)
    end
end

GaussianKernel(bandwidth::T) where {T<:AbstractFloat} = GaussianKernel{T}(bandwidth)
GaussianKernel(bandwidth::Real) = GaussianKernel(float(bandwidth))

"""
    kernel_weights!(out, kernel::GaussianKernel, series, target) -> out

Compute normalized Gaussian kernel weights for historical feature `series` conditioned
on `target` in place into `out` (zero heap allocations).

Uses the log-sum-exp shift `exp(logw_i - max_logw)` so extreme regime spikes never
underflow to all-zeros/`NaN`, with an exact minimum-distance fallback if `u^2` overflows.
"""
function kernel_weights!(
    out::AbstractVector{T},
    kernel::GaussianKernel,
    series::AbstractVector{<:Real},
    target::Real,
) where {T<:AbstractFloat}
    Base.require_one_based_indexing(out, series)
    n = length(series)
    n >= 1 || throw(ArgumentError("series must be non-empty"))
    length(out) == n ||
        throw(ArgumentError("output length ($(length(out))) must match series length ($n)"))

    isfinite(target) || throw(ArgumentError("target must be finite, got $target"))
    tgt = T(target)
    isfinite(tgt) || throw(ArgumentError("target overflows in precision $T"))

    h = T(kernel.bandwidth)
    inv_h = inv(h)
    (isfinite(h) && h > zero(T) && isfinite(inv_h)) ||
        throw(ArgumentError("bandwidth underflows or overflows in precision $T"))

    neg_half = -T(0.5)
    max_logw = T(-Inf)

    @inbounds for i in 1:n
        v = T(series[i])
        isfinite(v) || throw(ArgumentError("series must contain only finite values"))
        u = (v - tgt) * inv_h
        logw = neg_half * u * u
        out[i] = logw
        if logw > max_logw
            max_logw = logw
        end
    end

    if isfinite(max_logw)
        w_sum = zero(T)
        @inbounds for i in 1:n
            w = exp(out[i] - max_logw)
            out[i] = w
            w_sum += w
        end
        @inbounds for i in 1:n
            out[i] /= w_sum
        end
    else
        # Every u^2 overflowed to Inf: to machine precision, only exact
        # minimum-distance observations retain non-zero probability mass.
        min_d = T(Inf)
        @inbounds for i in 1:n
            d = abs(T(series[i]) - tgt)
            if d < min_d
                min_d = d
            end
        end
        count_min = 0
        @inbounds for i in 1:n
            if abs(T(series[i]) - tgt) == min_d
                out[i] = one(T)
                count_min += 1
            else
                out[i] = zero(T)
            end
        end
        inv_c = inv(T(count_min))
        @inbounds for i in 1:n
            out[i] *= inv_c
        end
    end

    return out
end

"""
    kernel_weights(kernel::GaussianKernel, series, target) -> Vector{T}

Allocate and return normalized Gaussian kernel weights summing to `1` for `series`
conditioned on `target`. See [`kernel_weights!`](@ref) for the zero-allocation version.
"""
function kernel_weights(
    kernel::GaussianKernel{K},
    series::AbstractVector{S},
    target::R,
) where {K<:AbstractFloat,S<:Real,R<:Real}
    T = float(promote_type(K, S, R))
    out = Vector{T}(undef, length(series))
    return kernel_weights!(out, kernel, series, target)
end

"""
    kish_neff(weights::AbstractVector{<:Real}) -> T

Compute Kish's effective sample size for finite, non-negative `weights` with positive sum:

```math
n_{\\text{eff}} = \\frac{\\left(\\sum_i w_i\\right)^2}{\\sum_i w_i^2}
```

Works on both normalized and unnormalized weights with zero heap allocations.
"""
function kish_neff(weights::AbstractVector{<:Real})
    Base.require_one_based_indexing(weights)
    n = length(weights)
    n >= 1 || throw(ArgumentError("weights must be non-empty"))

    T = float(eltype(weights))
    w_sum = zero(T)
    @inbounds for i in 1:n
        w = T(weights[i])
        (isfinite(w) && w >= zero(T)) ||
            throw(ArgumentError("weights must be finite and non-negative"))
        w_sum += w
    end
    (isfinite(w_sum) && w_sum > zero(T)) ||
        throw(ArgumentError("weights must sum to a finite positive value"))

    sum_w2 = zero(T)
    @inbounds for i in 1:n
        wn = T(weights[i]) / w_sum
        sum_w2 += wn * wn
    end
    return inv(sum_w2)
end
