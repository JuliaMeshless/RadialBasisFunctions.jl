# ============================================================================
# Operator Traits
# ============================================================================
#
# Trait functions that describe operator properties for dispatch, validation,
# and introspection. These enable better error messages at construction time
# and allow generic code to query operator capabilities.

"""
    output_rank(op::AbstractOperator{N}) -> Int

Tensor rank added to the output by this operator. Returns `N` from the type parameter.
"""
output_rank(::AbstractOperator{N}) where {N} = N

"""
    requires_vector_input(op) -> Bool

Whether the operator requires a vector field (matrix) as input rather than a scalar field (vector).
Operators like [`Divergence`](@ref), [`Curl`](@ref), [`StrainRate`](@ref), and
[`RotationRate`](@ref) act on vector fields and will error on scalar input.
"""
const VectorFieldOperator = Union{Divergence, Curl, StrainRate, RotationRate}

requires_vector_input(::AbstractOperator) = false
requires_vector_input(::VectorFieldOperator) = true
requires_vector_input(s::ScaledOperator) = requires_vector_input(s.op)
requires_vector_input(s::SumOperator) = any(requires_vector_input, s.ops)

"""
    is_symmetric(op) -> Bool

Whether the operator produces a symmetric output tensor. Symmetric operators can
exploit storage savings (e.g., only storing upper-triangular entries).
"""
is_symmetric(::AbstractOperator) = false
is_symmetric(::Hessian) = true
is_symmetric(::StrainRate) = true

"""
    is_antisymmetric(op) -> Bool

Whether the operator produces an anti-symmetric output tensor (Aᵢⱼ = −Aⱼᵢ).
"""
is_antisymmetric(::AbstractOperator) = false
is_antisymmetric(::RotationRate) = true

"""
    is_self_adjoint(op) -> Bool

Whether the operator is self-adjoint (⟨ℒu, v⟩ = ⟨u, ℒv⟩). Self-adjoint operators
produce symmetric weight matrices, which matters for solver selection and
eigenvalue problems.
"""
is_self_adjoint(::AbstractOperator) = false
is_self_adjoint(::Laplacian) = true
is_self_adjoint(::Identity) = true
is_self_adjoint(s::ScaledOperator) = is_self_adjoint(s.op)
is_self_adjoint(s::SumOperator) = all(is_self_adjoint, s.ops)

"""
    derivative_order(op) -> Union{Int, Missing}

Total order of differentiation. Useful for estimating required polynomial degree
and stencil size. Returns `missing` for `Custom` operators, whose derivative
order cannot be inferred from the wrapped function.
"""
derivative_order(::Identity) = 0
derivative_order(::Regrid) = 0
derivative_order(op::Partial) = op.order
derivative_order(::MixedPartial) = 2
derivative_order(::Laplacian) = 2
derivative_order(::AbstractJacobianOperator) = 1
derivative_order(::Hessian) = 2
derivative_order(::Directional) = 1
derivative_order(::VirtualPartial) = 1
derivative_order(s::ScaledOperator) = derivative_order(s.op)
# maximum propagates missing: max(x, missing) === missing
derivative_order(s::SumOperator) = maximum(derivative_order, s.ops)
derivative_order(::Custom) = missing

"""
    _translation_invariant(ℒ) -> Bool

Whether applying `ℒ` commutes with shifting all coordinates, which lets the weight build
solve each stencil in coordinates centred on its evaluation point. `false` unless known:
a `Custom` or user-defined operator may have coefficients that depend on position.
"""
_translation_invariant(ℒ) = false
_translation_invariant(
    ::Union{
        Identity, Regrid, Partial, MixedPartial, Laplacian, AbstractJacobianOperator, Hessian,
    }
) = true
_translation_invariant(s::ScaledOperator) = _translation_invariant(s.op)
_translation_invariant(s::SumOperator) = all(_translation_invariant, s.ops)
