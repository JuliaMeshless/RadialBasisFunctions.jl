"""
    Partial{T<:Int} <: AbstractOperator{0}

Operator for a partial derivative of specified order with respect to a dimension.
"""
struct Partial{T <: Int} <: AbstractOperator{0}
    order::T
    dim::T
end
(op::Partial)(basis::AbstractBasis) = ∂(basis, op.order, op.dim)

# Primary interface using unified keyword constructor
"""
    partial(data, order, dim; basis=PHS(3; poly_deg=2), eval_points=data, k, adjl, hermite)

Build a `RadialBasisOperator` for a partial derivative.

# Arguments
- `data`: Vector of data points
- `order`: Derivative order (1 or 2)
- `dim`: Dimension index to differentiate

# Keyword Arguments
$(KWARG_DOCS)

# Examples
```julia
# First derivative in x-direction
∂x = partial(data, 1, 1)

# Second derivative in y-direction
∂²y = partial(data, 2, 2; basis=PHS(5; poly_deg=4))
```

See also: [`laplacian`](@ref), [`gradient`](@ref), [`directional`](@ref)
"""
function partial(data::AbstractVector, order::Int, dim::Int; kw...)
    return RadialBasisOperator(Partial(order, dim), data; kw...)
end

# Positional basis
function partial(
        data::AbstractVector, order::Int, dim::Int, basis::AbstractRadialBasis; kw...
    )
    return RadialBasisOperator(Partial(order, dim), data; basis = basis, kw...)
end

# Helper: dispatch to ∂ or ∂² based on order
function ∂(basis::AbstractBasis, order::T, dim::T) where {T <: Int}
    if order == 1
        return ∂(basis, dim)
    elseif order == 2
        return ∂²(basis, dim)
    else
        throw(
            ArgumentError(
                "Only first and second order derivatives are supported. Use the custom operator for higher orders.",
            ),
        )
    end
end

"""
    partial(data, order, dim, x; basis=PHS(3; poly_deg=2), k, adjl)

One-shot convenience function that creates a partial derivative operator and applies it to field `x`.
For repeated evaluations, build the operator once and call it.
"""
function partial(data::AbstractVector, order::Int, dim::Int, x::AbstractArray{<:Number}; kw...)
    return partial(data, order, dim; kw...)(x)
end

# pretty printing
print_op(op::Partial) = "∂ⁿf/∂xᵢ (n = $(op.order), i = $(op.dim))"
