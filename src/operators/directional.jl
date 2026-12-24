"""
    Directional{Dim,T} <: AbstractOperator{0}

Operator for the directional derivative (∇f⋅v), the inner product of the gradient and a direction vector.
"""
struct Directional{Dim, T} <: AbstractOperator{0}
    v::T
end
Directional{Dim}(v) where {Dim} = Directional{Dim, typeof(v)}(v)

_is_constant(op::Directional) = eltype(op.v) <: Number

# A constant direction is a combination of first partials, so it composes symbolically. A
# varying one scales rows, which no action on the basis can express.
function (op::Directional{Dim})(basis::AbstractBasis) where {Dim}
    _is_constant(op) || throw(
        ArgumentError("a spatially varying direction has no action on a basis function")
    )
    return SumOperator{0}(ntuple(i -> op.v[i] * Partial(1, i), Dim))(basis)
end

# Primary interface using unified keyword constructor
"""
    directional(data, v; basis=PHS(3; poly_deg=2), eval_points=data, k, adjl, hermite)

Build a `RadialBasisOperator` for the directional derivative (∇f⋅v).

# Arguments
- `data`: Vector of data points
- `v`: Direction vector. Can be:
  - A single vector of length `Dim` (constant direction)
  - A vector of vectors, one per evaluation point (spatially-varying direction)

# Keyword Arguments
$(KWARG_DOCS)

# Examples
```julia
# Constant direction
∂_x = directional(data, [1.0, 0.0])

# Spatially-varying direction (e.g., radial)
normals = normalize.(data)
∂_n = directional(data, normals)
```

See also: [`gradient`](@ref), [`partial`](@ref), [`laplacian`](@ref)
"""
function directional(data::AbstractVector, v::AbstractVector; kw...)
    Dim = length(first(data))
    return RadialBasisOperator(Directional{Dim}(v), data; kw...)
end

# Positional basis
function directional(
        data::AbstractVector, v::AbstractVector, basis::AbstractRadialBasis; kw...
    )
    Dim = length(first(data))
    return RadialBasisOperator(Directional{Dim}(v), data; basis = basis, kw...)
end

# ============================================================================
# Custom weight-building logic for Directional operator
# The directional derivative is computed by combining Jacobian weights with
# the direction vector: ∇f⋅v = Σᵢ (∂f/∂xᵢ) * vᵢ
# ============================================================================

function _validate_directional_vector(op::Directional{Dim}, N_eval::Int) where {Dim}
    v = op.v
    if _is_constant(op)
        length(v) == Dim || throw(
            DomainError(
                length(v), "a constant direction needs $Dim components, one per dimension"
            )
        )
    else
        length(v) == N_eval || throw(
            DomainError(
                length(v), "a varying direction needs one vector per evaluation point ($N_eval)"
            )
        )
        all(vᵢ -> length(vᵢ) == Dim, v) || throw(
            DomainError(v, "every direction vector needs $Dim components")
        )
    end
    return nothing
end

function _combine_directional_weights(op::Directional, weights)
    components = eachindex(weights)
    _is_constant(op) && return mapreduce(d -> weights[d] * op.v[d], +, components)
    return mapreduce(d -> Diagonal(getindex.(op.v, d)) * weights[d], +, components)
end

# Custom _build_weights: standard (non-Hermite) path
function _build_weights(ℒ::Directional{Dim}, data, eval_points, adjl, basis; device = CPU()) where {Dim}
    _validate_directional_vector(ℒ, length(eval_points))
    weights = _build_weights(Jacobian{Dim}(), data, eval_points, adjl, basis; device = device)
    return _combine_directional_weights(ℒ, weights)
end

# Custom _build_weights: Hermite path (with boundary conditions)
function _build_weights(
        ℒ::Directional{Dim},
        data::AbstractVector,
        eval_points::AbstractVector,
        adjl::AbstractVector,
        basis::AbstractRadialBasis,
        is_boundary::AbstractVector{Bool},
        boundary_conditions::AbstractVector{<:BoundaryCondition},
        normals::AbstractVector{<:AbstractVector};
        device = CPU(),
    ) where {Dim}
    _validate_directional_vector(ℒ, length(eval_points))

    # Build jacobian weights using Hermite method
    dim = length(first(data))
    mon = MonomialBasis(dim, basis.poly_deg)
    jacobian_op = Jacobian{Dim}()
    ℒmon = jacobian_op(mon)
    ℒrbf = jacobian_op(basis)

    weights = _build_weights(
        data,
        eval_points,
        adjl,
        basis,
        ℒrbf,
        ℒmon,
        mon,
        is_boundary,
        boundary_conditions,
        normals;
        centered = true,
        device = device,
    )

    # Every Jacobian component carries the same boundary rows
    combined = _combine_directional_weights(ℒ, weights)
    return _keep_boundary_rows(combined, first(weights), (; is_boundary))
end

"""
    directional(data, v, x; basis=PHS(3; poly_deg=2), k, adjl)

One-shot convenience function that creates a directional derivative operator and applies it to field `x`.
For repeated evaluations, build the operator once and call it.
"""
function directional(data::AbstractVector, v::AbstractVector, x::AbstractArray{<:Number}; kw...)
    return directional(data, v; kw...)(x)
end

# pretty printing
print_op(::Directional) = "Directional Derivative (∇f⋅v)"
