# ============================================================================
# Boundary Condition Types
# ============================================================================

"""
    BoundaryCondition{T}

Unified boundary condition representation: Bu = α*u + β*∂ₙu

Special cases:
- Dirichlet: α=1, β=0
- Neumann: α=0, β=1
- Robin: α≠0, β≠0
- Internal: α=0, β=0 (sentinel for interior points)
"""
struct BoundaryCondition{T <: Real}
    α::T
    β::T

    function BoundaryCondition(α::A, β::B) where {A, B}
        T = promote_type(A, B)
        return new{T}(α, β)
    end
end

# Accessors
α(bc::BoundaryCondition) = bc.α
β(bc::BoundaryCondition) = bc.β

# Predicates
"""
    is_dirichlet(bc::BoundaryCondition)

Whether `bc` is `Dirichlet()`: α = 1 and β = 0.
"""
is_dirichlet(bc::BoundaryCondition) = isone(bc.α) && iszero(bc.β)

"""
    is_neumann(bc::BoundaryCondition)

Whether `bc` is `Neumann()`: α = 0 and β = 1. A scaled condition such as `Robin(0, 2)` is not.
"""
is_neumann(bc::BoundaryCondition) = iszero(bc.α) && isone(bc.β)

"""
    is_robin(bc::BoundaryCondition)

Whether both coefficients of `bc` are nonzero.
"""
is_robin(bc::BoundaryCondition) = !iszero(bc.α) && !iszero(bc.β)
is_internal(bc::BoundaryCondition) = iszero(bc.α) && iszero(bc.β)

# Constructors
"""
    Dirichlet()

The condition `u = g`, for the `bc` field of the `hermite` keyword. Not exported: use
`using RadialBasisFunctions: Dirichlet, Neumann, Robin`.
"""
Dirichlet((::Type{T}) = Float64) where {T <: Real} = BoundaryCondition(one(T), zero(T))
"""
    Neumann()

The condition `∂ₙu = g`, with the derivative along the supplied normal. Not exported; see
`Dirichlet`.
"""
Neumann((::Type{T}) = Float64) where {T <: Real} = BoundaryCondition(zero(T), one(T))
"""
    Robin(α, β)

The condition `αu + β∂ₙu = g`. Not exported; see `Dirichlet`.
"""
Robin(α::Real, β::Real) = BoundaryCondition(α, β)
# Placeholder for interior points inside a stencil; not a condition users can impose
Internal((::Type{T}) = Float64) where {T <: Real} = BoundaryCondition(zero(T), zero(T))

# ============================================================================
# Hermite Stencil Data
# ============================================================================

"""
    HermiteStencilData{T}

Local stencil data for Hermite interpolation with boundary conditions.

Fields:
- `data`: Coordinates of k stencil points
- `is_boundary`: Boolean flags for each point
- `boundary_conditions`: BC for each point (use Internal() for interior)
- `normals`: Normal vectors (zero for interior points)
- `poly_workspace`: Pre-allocated buffer for polynomial operations (avoids allocations in hot path)
- `normal_workspace`: Pre-allocated scratch for in-place normal-derivative evaluation

Note: For interior points (is_boundary[i] == false), boundary_conditions[i]
and normals[i] contain sentinel values and should not be accessed.
"""
struct HermiteStencilData{T <: Real}
    data::Vector{Vector{T}}
    is_boundary::Vector{Bool}
    boundary_conditions::Vector{BoundaryCondition{T}}
    normals::Vector{Vector{T}}
    poly_workspace::Vector{T}  # Pre-allocated buffer for polynomial operations
    normal_workspace::Vector{T}  # Scratch for in-place normal-derivative evaluation

    function HermiteStencilData(
            data::AbstractVector{<:AbstractVector{T}},
            is_boundary::Vector{Bool},
            boundary_conditions::Vector{BoundaryCondition{T}},
            normals::AbstractVector{<:AbstractVector{T}},
            poly_workspace::Vector{T} = Vector{T}(undef, 0),
        ) where {T <: Real}
        if !(
                length(data) ==
                    length(is_boundary) ==
                    length(boundary_conditions) ==
                    length(normals)
            )
            throw(
                DimensionMismatch(
                    "HermiteStencilData requires equal lengths, got data = " *
                        "$(length(data)), is_boundary = $(length(is_boundary)), " *
                        "boundary_conditions = $(length(boundary_conditions)), " *
                        "normals = $(length(normals))",
                ),
            )
        end

        # Convert to Vector{Vector{T}} for internal storage
        data_vectors = [Vector{T}(point) for point in data]
        normals_vectors = [Vector{T}(normal) for normal in normals]

        return new{T}(
            data_vectors, is_boundary, boundary_conditions, normals_vectors,
            poly_workspace, Vector{T}(undef, length(poly_workspace)),
        )
    end
end

"""Pre-allocation constructor for HermiteStencilData"""
function HermiteStencilData{T}(k::Int, dim::Int, nmon::Int = 0) where {T <: Real}
    data = [Vector{T}(undef, dim) for _ in 1:k]
    is_boundary = Vector{Bool}(falses(k))
    boundary_conditions = [Internal(T) for _ in 1:k]
    normals = [Vector{T}(undef, dim) for _ in 1:k]
    poly_workspace = Vector{T}(undef, nmon)
    return HermiteStencilData(
        data, is_boundary, boundary_conditions, normals, poly_workspace
    )
end

"""
    update_hermite_stencil_data!(hermite_data, global_data, neighbors,
                                 is_boundary, boundary_conditions, normals,
                                 global_to_boundary)

Populate local Hermite stencil data from global arrays.
Used within kernels to extract boundary info for specific neighborhoods.
"""
function update_hermite_stencil_data!(
        hermite_data::HermiteStencilData{T},
        global_data::AbstractVector{<:AbstractVector{T}},
        neighbors::Vector{Int},
        is_boundary::Vector{Bool},
        boundary_conditions::Vector{BoundaryCondition{T}},
        normals::AbstractVector{<:AbstractVector{T}},
        global_to_boundary::Vector{Int},
    ) where {T}
    k = length(neighbors)

    @inbounds for local_idx in 1:k
        global_idx = neighbors[local_idx]
        hermite_data.data[local_idx] .= global_data[global_idx]
        hermite_data.is_boundary[local_idx] = is_boundary[global_idx]

        if is_boundary[global_idx]
            boundary_idx = global_to_boundary[global_idx]
            hermite_data.boundary_conditions[local_idx] = boundary_conditions[boundary_idx]
            hermite_data.normals[local_idx] .= normals[boundary_idx]
        else
            hermite_data.boundary_conditions[local_idx] = Internal(T)
            fill!(hermite_data.normals[local_idx], zero(T))
        end
    end

    return nothing
end

# ============================================================================
# Boundary Data Wrapper
# ============================================================================

"""
    BoundaryData{T,V}

Wrapper for global boundary information (replaces fragile tuples).
"""
struct BoundaryData{T, V <: AbstractVector{T}}
    is_boundary::Vector{Bool}
    boundary_conditions::Vector{BoundaryCondition{T}}
    normals::Vector{V}
end

# Accept any AbstractVector inputs (e.g. a BitVector `is_boundary` from a broadcast
# comparison) and normalize to the concrete Vector fields; exact-Vector inputs hit the
# implicit constructor and are stored as-is.
function BoundaryData(
        is_boundary::AbstractVector{Bool},
        boundary_conditions::AbstractVector{BoundaryCondition{T}},
        normals::AbstractVector{V},
    ) where {T, V <: AbstractVector{T}}
    return BoundaryData(
        convert(Vector{Bool}, is_boundary),
        convert(Vector{BoundaryCondition{T}}, boundary_conditions),
        convert(Vector{V}, normals),
    )
end

# ============================================================================
# Stencil Classification Types
# ============================================================================

"""Trait types for stencil classification"""
abstract type StencilType end
struct InteriorStencil <: StencilType end  # All neighbors are interior
struct BoundaryStencil <: StencilType end   # Eval point is a boundary node
struct HermiteStencil <: StencilType end    # Interior eval point with boundary neighbors

"""Early-exit scan; avoids materializing `is_boundary[neighbors]` per stencil."""
@inline function _any_boundary(is_boundary, neighbors)
    for n in neighbors
        is_boundary[n] && return true
    end
    return false
end

"""
    classify_stencil(is_boundary, eval_idx, neighbors)

Classify the stencil of evaluation point `eval_idx`.

A boundary node gets a `BoundaryStencil` whatever its condition. The operator input holds
the boundary data `g = αu + β∂ₙu` there, and the row passes it through unchanged, so an
assembled system imposes the condition by putting `g` on the right-hand side.
"""
function classify_stencil(
        is_boundary::Vector{Bool}, eval_idx::Int, neighbors::AbstractVector{Int}
    )
    is_boundary[eval_idx] && return BoundaryStencil()
    return _any_boundary(is_boundary, neighbors) ? HermiteStencil() : InteriorStencil()
end

# ============================================================================
# Point Type Classification (for Hermite dispatch)
# ============================================================================

"""Trait types for individual point boundary classification"""
abstract type BoundaryPointType end
struct InteriorPoint <: BoundaryPointType end
struct DirichletPoint <: BoundaryPointType end
struct NeumannRobinPoint <: BoundaryPointType end

"""Determine boundary type of a single point"""
@inline function point_type(is_bound::Bool, bc::BoundaryCondition)
    return if is_bound
        (is_dirichlet(bc) ? DirichletPoint() : NeumannRobinPoint())
    else
        InteriorPoint()
    end
end

# ============================================================================
# Operator Arity Helpers (direct Tuple dispatch)
# ============================================================================

_num_ops(::Tuple{Vararg{Any, N}}) where {N} = N
_num_ops(_) = 1

_prepare_buffer(::Tuple{Vararg{Any, N}}, T, n) where {N} = zeros(T, n, N)
_prepare_buffer(_, T, n) = zeros(T, n)

# ============================================================================
# Basis Operators Bundle (for hot loop optimization)
# ============================================================================

"""
    BasisOperators{B,G,Hess}

Bundle of pre-constructed basis operators for efficient evaluation in hot loops.
Avoids repeated functor construction inside `hermite_rbf_dispatch`.

Fields:
- `φ`: The basis function itself
- `∇φ`: Gradient operator (pre-constructed ∇(basis))
- `Hφ`: Hessian operator (pre-constructed H(basis))

Usage:
```julia
ops = BasisOperators(basis)
# In hot loop:
φ_val = ops.φ(x, xᵢ)
grad = ops.∇φ(x, xᵢ)      # Returns vector
hess = ops.Hφ(x, xᵢ)      # Returns matrix
Dφ = dot(n, grad)         # Directional derivative
D²φ = dot(ni, hess * nj)  # Second directional derivative
```
"""
struct BasisOperators{B <: AbstractRadialBasis, G, Hess}
    φ::B
    ∇φ::G
    Hφ::Hess
end

"""Construct BasisOperators from a basis function."""
BasisOperators(basis::AbstractRadialBasis) = BasisOperators(basis, ∇(basis), H(basis))
