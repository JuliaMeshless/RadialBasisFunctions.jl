# ============================================================================
# Stencil validation
# ============================================================================

"""
    StencilError(eval_idx, neighbors, nmon)

Thrown when the local system of evaluation point `eval_idx` has no usable solution: it is
singular, or so close to singular that the computed weights fail to reproduce the
polynomials they were asked to reproduce. `neighbors` holds the data indices of the
stencil and `nmon` the number of polynomial terms.
"""
struct StencilError <: Exception
    eval_idx::Int
    neighbors::Vector{Int}
    nmon::Int
end

function Base.showerror(io::IO, e::StencilError)
    return print(
        io,
        "StencilError: no usable weights for evaluation point $(e.eval_idx); its stencil ",
        "of $(length(e.neighbors)) points cannot determine the $(e.nmon) polynomial terms. ",
        "Usual causes are duplicate or nearly coincident points, points lying on a line, ",
        "plane or small regular grid, and a shape parameter that is too small. Remove the ",
        "duplicates, increase `k`, or lower `poly_deg`. Stencil: data points $(e.neighbors).",
    )
end

function _check_stencil_size(k::Integer, dim::Integer, poly_deg::Integer)
    nmon = binomial(dim + poly_deg, dim)
    k >= nmon || throw(
        ArgumentError(
            "a stencil of k = $k points cannot determine the $nmon polynomial terms of " *
                "poly_deg = $poly_deg in $(dim)D. Use k ≥ $nmon (and at least that many " *
                "data points) or a lower poly_deg."
        )
    )
    return nothing
end

"""
    _has_coincident_points(data) -> Bool

Whether two stencil points are the same to working precision, relative to the stencil's
extent. Such a pair gets large opposite weights that cancel on polynomials, so the
reproduction check alone can miss it, but amplify any difference between the two values.
"""
function _has_coincident_points(data::AbstractVector)
    T = eltype(first(data))
    nearest, farthest = typemax(T), zero(T)
    @inbounds for j in eachindex(data), i in 1:(j - 1)
        d² = sqeuclidean(data[i], data[j])
        nearest, farthest = min(nearest, d²), max(farthest, d²)
    end
    return nearest <= cbrt(eps(T))^4 * farthest  # distance ratio eps^(2/3)
end
# Boundary nodes with different conditions may share a location (corners)
_has_coincident_points(::HermiteStencilData) = false

"""
    ReproductionCheck{T}(nmon, num_ops)

Scratch for [`_reproduces_polynomials!`](@ref).
"""
struct ReproductionCheck{T}
    p::Vector{T}
    scale::Vector{T}
    applied::Matrix{T}
end
ReproductionCheck{T}(nmon::Int, num_ops::Int) where {T} =
    ReproductionCheck{T}(zeros(T, nmon), zeros(T, nmon), zeros(T, nmon, num_ops))

"""
    _reproduces_polynomials!(check, λ, b, data, mon, k) -> Bool

Whether the solved weights satisfy the polynomial constraints `∑ᵢ λᵢ pⱼ(xᵢ) = ℒpⱼ`.

A Bunch-Kaufman solve only reports an exactly zero pivot, which roundoff usually hides, so
a near-singular stencil returns huge weights and no error. The constraints hold to about
`eps * cond` relative to the largest `ℒpⱼ`; each term is scaled by the size of `pⱼ` on the
stencil so the test does not depend on point spacing. The tolerance is loose on purpose:
it rejects weights that are wrong, not ones that are merely ill-conditioned.
"""
function _reproduces_polynomials!(check::ReproductionCheck{T}, λ, b, data, mon, k) where {T}
    (; p, scale, applied) = check
    nmon = length(p)
    all(isfinite, λ) || return false
    _has_coincident_points(data) && return false
    fill!(scale, zero(T))
    fill!(applied, zero(T))
    for i in 1:k
        nmon == 0 && break
        _poly_entry!(p, i, data, mon)
        for op in axes(applied, 2), j in 1:nmon
            applied[j, op] += λ[i, op] * p[j]
        end
        scale .= max.(scale, abs.(p))
    end
    any(iszero, scale) && return false

    tol = sqrt(sqrt(eps(T)))
    for op in axes(applied, 2)
        target = miss = zero(T)
        for j in 1:nmon
            target = max(target, abs(b[k + j, op]) / scale[j])
            miss = max(miss, abs(applied[j, op] - b[k + j, op]) / scale[j])
        end
        # target is zero when ℒ annihilates every term (a Laplacian at poly_deg = 1);
        # there is then no reference magnitude to compare against
        iszero(target) || miss <= tol * target || return false
    end
    return true
end
