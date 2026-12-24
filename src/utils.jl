using StaticArraysCore: StaticVector

# GPU → CPU conversion for KDTree compatibility
_to_cpu(x::Vector) = x
_to_cpu(x::AbstractVector) = Array(x)

"""
    find_neighbors(data, k)
    find_neighbors(data, eval_points, k)

Indices into `data` of the `k` nearest neighbors of each evaluation point (default: of each
data point), nearest first. Returns a vector of index vectors, the `adjl` accepted by every
operator constructor.
"""
find_neighbors(data::AbstractVector, k::Integer) = find_neighbors(data, data, k)

function find_neighbors(data::AbstractVector, eval_points::AbstractVector, k::Integer)
    _get_vector_dim(data)
    1 <= k <= length(data) || throw(
        ArgumentError("k = $k neighbors requested from $(length(data)) data points")
    )
    cpu_eval = _to_cpu(eval_points)
    tree = KDTree(_to_cpu(data))
    adjl = Vector{Vector{Int}}(undef, length(cpu_eval))
    chunk_size = max(1, cld(length(cpu_eval), 4 * Threads.nthreads()))
    Threads.@threads for range in collect(Iterators.partition(eachindex(cpu_eval), chunk_size))
        adjl[range] = first(knn(tree, cpu_eval[range], Int(k), true))
    end
    return adjl
end

# Dimension from the element type, so device arrays are never scalar-indexed
_get_vector_dim(data::AbstractVector) = _get_vector_dim(eltype(data))
_get_vector_dim(::Type{<:StaticVector{N, <:AbstractFloat}}) where {N} = N
function _get_vector_dim(::Type{P}) where {P}
    throw(
        ArgumentError(
            "points must be a vector of floating-point static vectors, such as " *
                "Vector{SVector{2, Float64}}; got elements of type $P. Convert with " *
                "`SVector{D, Float64}.(points)`."
        )
    )
end

"""
    autoselect_k(data::Vector, basis<:AbstractRadialBasis)

Return the stencil size `k` (number of nearest neighbors per stencil) used by
default when constructing operators: `min(N, max(2*binomial(m+d, d), 2d+1))`
where `N = length(data)`, `m` is the polynomial degree of `basis`, and `d` is
the spatial dimension.

See Bayona, 2017 - https://doi.org/10.1016/j.jcp.2016.12.008
"""
function autoselect_k(data::AbstractVector, basis::B) where {B <: AbstractRadialBasis}
    m = basis.poly_deg
    d = _get_vector_dim(data)
    return min(length(data), max(2 * binomial(m + d, d), 2 * d + 1))
end

"""
    reorder_points!(x, k)
    reorder_points!(x, adjl, k)

Reorder the points `x` in place (reverse Cuthill-McKee) so that neighbors are close in
memory, and return the permutation. Apply it to every field on those points: `u[perm]`.
Neighbor lists computed before the call are stale afterwards.
"""
function reorder_points!(
        x::AbstractVector, adjl::AbstractVector{<:AbstractVector{T}}, k::T
    ) where {T <: Int}
    i = symrcm(adjl, fill(k, length(x)))
    permute!(x, i)
    return i
end

function reorder_points!(x::AbstractVector, k::T) where {T <: Int}
    return reorder_points!(x, find_neighbors(x, k), k)
end

function check_poly_deg(poly_deg)
    if poly_deg < -1
        throw(
            ArgumentError(
                "poly_deg must be >= -1 (got $poly_deg). Use poly_deg=2 (default) for quadratic, poly_deg=0 for constant, or poly_deg=-1 to disable polynomial augmentation.",
            ),
        )
    end
    return nothing
end

_get_underlying_type(x::AbstractVector) = eltype(x)
_get_underlying_type(x::Number) = typeof(x)
