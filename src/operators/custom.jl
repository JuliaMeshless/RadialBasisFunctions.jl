"""
    Custom{N, F} <: AbstractOperator{N}

Custom operator that applies a user-defined callable to basis functions. See [`custom`](@ref)
for what `ℒ` must return.

`N` is the tensor rank added to the output: `Custom{0}(ℒ)` for rank-preserving
or `Custom{1}(ℒ)` for rank+1.
"""
struct Custom{N, F} <: AbstractOperator{N}
    ℒ::F
end
Custom{N}(ℒ::F) where {N, F} = Custom{N, F}(ℒ)
(op::Custom)(basis::AbstractBasis) = op.ℒ(basis)

"""
    _infer_rank(ℒ)

Infer the tensor rank of a custom operator function by probing it with a default basis.
Returns `1` if `ℒ(basis)` produces a `Tuple` (one callable per dimension), `0` otherwise.
"""
function _infer_rank(ℒ)
    probe = ℒ(PHS(3; poly_deg = 2))
    return probe isa Tuple ? 1 : 0
end

# Primary interface using unified keyword constructor
"""
    custom(data, ℒ; rank=<auto>, basis=PHS(3; poly_deg=2), eval_points=data, k, adjl, hermite)
    custom(ℒ, data; kw...)
    custom(data, op::AbstractOperator; basis=PHS(3; poly_deg=2), eval_points=data, k, adjl, hermite)

Build a `RadialBasisOperator` with a custom operator.

# Arguments
- `data`: Vector of data points
- `ℒ`: Callable that is given a basis and returns the operator's action on it. It is called
  twice and must handle both kinds of basis:
  - for the radial basis, return `(x, xᵢ) -> value`
  - for the [`MonomialBasis`](@ref) of the polynomial augmentation, return `(b, x) -> nothing`
    that fills `b` with the operator applied to each monomial

  The package's functors (`∂`, `∇²`, ...) handle both, so returning one of them is enough.
  Combining them with arithmetic is not; use [`@operator`](@ref) or two methods.
  The function-first form supports `do` blocks.
- `op`: An `AbstractOperator` (e.g. from [`@operator`](@ref) or operator algebra)

# Keyword Arguments
- `rank::Int`: Tensor rank added to the output (0 = rank-preserving, 1 = rank+1).
  Auto-inferred when omitted: from the type parameter for `AbstractOperator`, or by
  probing the callable (tuple return → rank 1, scalar → rank 0).
$(KWARG_DOCS)

# Examples
```julia
# Using @operator macro — call the operator directly with data points
op = (@operator ∇² + k² * f)(data)

# Custom operator that returns the basis function itself (rank-preserving)
op = custom(data, basis -> (x, xᵢ) -> basis(x, xᵢ))

# Custom second partial derivative ∂²f/∂x₁² using the ∂² functor
op = custom(data, basis -> RadialBasisFunctions.∂²(basis, 1))
```
"""
function custom(data::AbstractVector, ℒ; rank::Int = _infer_rank(ℒ), kw...)
    return RadialBasisOperator(Custom{rank}(ℒ), data; kw...)
end

# Function first, for `do` blocks
custom(ℒ::Function, data::AbstractVector; kw...) = custom(data, ℒ; kw...)

# Accept AbstractOperator directly (from operator algebra or @operator macro)
function custom(data::AbstractVector, op::AbstractOperator; rank::Int = output_rank(op), kw...)
    rank == output_rank(op) || throw(
        ArgumentError("$(print_op(op)) has rank $(output_rank(op)); rank = $rank cannot override it")
    )
    return RadialBasisOperator(op, data; kw...)
end

# Positional basis
custom(data::AbstractVector, ℒ, basis::AbstractRadialBasis; kw...) =
    custom(data, ℒ; basis = basis, kw...)

# pretty printing
print_op(::Custom) = "Custom Operator"
