"""
    Laplacian <: AbstractOperator{0}

Operator for the sum of the second derivatives w.r.t. each independent variable (∇²f).
"""
struct Laplacian <: AbstractOperator{0} end
(::Laplacian)(basis::AbstractBasis) = ∇²(basis)

# Primary interface using unified keyword constructor
"""
    laplacian(data; basis=PHS(3; poly_deg=2), eval_points=data, k, adjl, hermite)

Build a `RadialBasisOperator` for the Laplacian operator (∇²f).

# Arguments
- `data`: Vector of data points

# Keyword Arguments
$(KWARG_DOCS)

# Examples
```julia
# Basic usage
op = laplacian(data)

# With custom basis
op = laplacian(data; basis=PHS(5; poly_deg=3))

# With different evaluation points
op = laplacian(data; eval_points=eval_pts)
```

See also: [`partial`](@ref), [`gradient`](@ref), [`directional`](@ref)
"""
laplacian(data::AbstractVector; kw...) = RadialBasisOperator(Laplacian(), data; kw...)

# Positional basis
function laplacian(data::AbstractVector, basis::AbstractRadialBasis; kw...)
    return RadialBasisOperator(Laplacian(), data; basis = basis, kw...)
end

"""
    laplacian(data, x; basis=PHS(3; poly_deg=2), k, adjl)

One-shot convenience function that creates a Laplacian operator and applies it to field `x`.
For repeated evaluations, build the operator once and call it.
"""
function laplacian(data::AbstractVector, x::AbstractArray{<:Number}; kw...)
    return laplacian(data; kw...)(x)
end

# pretty printing
print_op(::Laplacian) = "Laplacian (∇²f)"
