# ============================================================================
# Identity Operator
# ============================================================================

"""
    Identity <: AbstractOperator{0}

Identity operator — returns the basis function unchanged. Useful in operator algebra
to represent the function itself (e.g., `Laplacian() + k² * Identity()` for Helmholtz).
"""
struct Identity <: AbstractOperator{0} end
(::Identity)(basis::AbstractBasis) = basis
print_op(::Identity) = "Identity (f)"

# ============================================================================
# Action Kernels
# ============================================================================

"""
    SumKernel{Fs<:Tuple}

Callable summing component basis actions. Supports the standard `(x, xᵢ)` form and
the Hermite normal form `(x, xᵢ, normal)`.
"""
struct SumKernel{Fs <: Tuple}
    fs::Fs
end
(k::SumKernel)(x, xᵢ) = sum(f -> f(x, xᵢ), k.fs)
(k::SumKernel)(x, xᵢ, normal) = sum(f -> f(x, xᵢ, normal), k.fs)

"""
    ScaledKernel{T<:Number, F}

Callable scaling a basis action by `α`. Supports the standard `(x, xᵢ)` form and
the Hermite normal form `(x, xᵢ, normal)`.
"""
struct ScaledKernel{T <: Number, F}
    α::T
    f::F
end
(k::ScaledKernel)(x, xᵢ) = k.α * k.f(x, xᵢ)
(k::ScaledKernel)(x, xᵢ, normal) = k.α * k.f(x, xᵢ, normal)

# Normal-form support is determined by the wrapped actions, not the kernel methods
function _supports_normal_form(k::SumKernel, x, n)
    return all(f -> _supports_normal_form(f, x, n), k.fs)
end
_supports_normal_form(k::ScaledKernel, x, n) = _supports_normal_form(k.f, x, n)

# Monomial equivalents: in-place `(b, x)` form, wrapped in ℒMonomialBasis
struct MonomialSumKernel{Fs <: Tuple} <: Function
    fs::Fs
end
function (k::MonomialSumKernel)(b, x)
    cache = similar(b)
    first(k.fs)(b, x)
    for f in Base.tail(k.fs)
        f(cache, x)
        b .+= cache
    end
    return nothing
end

struct MonomialScaledKernel{T <: Number, F} <: Function
    α::T
    f::F
end
function (k::MonomialScaledKernel)(b, x)
    k.f(b, x)
    b .*= k.α
    return nothing
end

# ============================================================================
# Scaled Operator
# ============================================================================

"""
    ScaledOperator{N, T<:Number, O<:AbstractOperator{N}} <: AbstractOperator{N}

An operator multiplied by a scalar coefficient. Created via `α * op` or `op * α`.
"""
struct ScaledOperator{N, T <: Number, O <: AbstractOperator{N}} <: AbstractOperator{N}
    α::T
    op::O
end
ScaledOperator{N}(α::T, op::O) where {N, T <: Number, O <: AbstractOperator{N}} =
    ScaledOperator{N, T, O}(α, op)

(s::ScaledOperator)(basis::AbstractBasis) = _scale_action(s.α, s.op(basis))

_scale_action(α, f) = ScaledKernel(α, f)
_scale_action(α, fs::Tuple) = map(f -> ScaledKernel(α, f), fs)

function (s::ScaledOperator)(basis::MonomialBasis{Dim, Deg}) where {Dim, Deg}
    return _scale_mono_action(Dim, Deg, s.α, s.op(basis))
end

function _scale_mono_action(dim, deg, α, f)
    return ℒMonomialBasis(dim, deg, MonomialScaledKernel(α, f))
end
function _scale_mono_action(dim, deg, α, fs::Tuple)
    return map(f -> ℒMonomialBasis(dim, deg, MonomialScaledKernel(α, f)), fs)
end

print_op(s::ScaledOperator) = "$(s.α) × $(print_op(s.op))"

Base.:*(α::Number, op::AbstractOperator{N}) where {N} = ScaledOperator{N}(α, op)
Base.:*(op::AbstractOperator{N}, α::Number) where {N} = ScaledOperator{N}(α, op)
Base.:-(op::AbstractOperator{N}) where {N} = ScaledOperator{N}(-1, op)
Base.:/(op::AbstractOperator{N}, α::Number) where {N} = ScaledOperator{N}(inv(α), op)

# ============================================================================
# Sum Operator
# ============================================================================

"""
    SumOperator{N, Ops<:Tuple{Vararg{AbstractOperator}}} <: AbstractOperator{N}

Sum of operators sharing output rank `N`. Created via `op1 + op2` or `op1 - op2`
(subtraction stores `-1 * op2`); nested sums flatten into a single n-ary term tuple.
"""
struct SumOperator{N, Ops <: Tuple{Vararg{AbstractOperator}}} <: AbstractOperator{N}
    ops::Ops
end
SumOperator{N}(ops::Ops) where {N, Ops <: Tuple{Vararg{AbstractOperator}}} =
    SumOperator{N, Ops}(ops)

_terms(op::AbstractOperator) = (op,)
_terms(s::SumOperator) = s.ops

function Base.:+(op1::AbstractOperator{N}, op2::AbstractOperator{N}) where {N}
    ops = (_terms(op1)..., _terms(op2)...)
    _check_same_contraction(ops)
    return SumOperator{N}(ops)
end

# Rank-0 gradient-family operators share the identical tuple-of-∂ basis action;
# their math lives solely in per-type _eval_op contractions, so summed weights are
# only meaningful when every such term contracts identically.
function _check_same_contraction(ops)
    leads = filter(
        op -> op isa AbstractJacobianOperator{<:Any, 0}, map(_leading_op, ops)
    )
    length(leads) < 2 && return nothing
    lead = first(leads)
    for op in Base.tail(leads)
        nameof(typeof(op)) === nameof(typeof(lead)) || throw(
            ArgumentError(
                "Cannot sum operators with different contraction semantics: " *
                    "$(print_op(lead)) and $(print_op(op)). These operators share " *
                    "identical gradient weights and differ only in how the weights " *
                    "are contracted, so their sum is not expressible as a single " *
                    "weighted operator."
            )
        )
    end
    return nothing
end
Base.:-(op1::AbstractOperator{N}, op2::AbstractOperator{N}) where {N} = op1 + (-op2)

(s::SumOperator)(basis::AbstractBasis) = _combine_actions(map(op -> op(basis), s.ops)...)

function (s::SumOperator)(basis::MonomialBasis{Dim, Deg}) where {Dim, Deg}
    return _combine_mono_actions(Dim, Deg, map(op -> op(basis), s.ops)...)
end

function _combine_actions(actions...)
    _check_no_mixed_actions(actions)
    return SumKernel(actions)
end
function _combine_actions(actions::Tuple...)
    n = _check_same_arity(actions)
    return ntuple(i -> SumKernel(map(a -> a[i], actions)), n)
end

function _combine_mono_actions(dim, deg, actions...)
    _check_no_mixed_actions(actions)
    return ℒMonomialBasis(dim, deg, MonomialSumKernel(actions))
end
function _combine_mono_actions(dim, deg, actions::Tuple...)
    n = _check_same_arity(actions)
    return ntuple(
        i -> ℒMonomialBasis(dim, deg, MonomialSumKernel(map(a -> a[i], actions))), n
    )
end

function _check_no_mixed_actions(actions)
    return if any(a -> a isa Tuple, actions)
        throw(
            ArgumentError(
                "Cannot sum operators whose basis actions mix single callables and " *
                    "per-dimension tuples (e.g. a scalar operator such as Laplacian with " *
                    "a gradient-family operator such as Divergence or Jacobian)."
            )
        )
    end
end

function _check_same_arity(actions)
    n = length(first(actions))
    all(a -> length(a) == n, actions) || throw(
        ArgumentError("Cannot sum gradient-family operators with different dimensions.")
    )
    return n
end

print_op(s::SumOperator) = join(map(print_op, s.ops), " + ")

# ============================================================================
# Evaluation of Composed Operators
# ============================================================================

# Rank-0 gradient-family compositions (e.g. Divergence + Divergence) carry tuple
# weights whose contraction semantics are defined by the leading concrete operator;
# rewrap so _eval_op dispatches on that type.
_leading_op(op::AbstractOperator) = op
_leading_op(s::ScaledOperator) = _leading_op(s.op)
_leading_op(s::SumOperator) = _leading_op(first(s.ops))

function _rewrap_leading(op::RadialBasisOperator)
    return _with_weights(op, op.weights; ℒ = _leading_op(op.ℒ))
end

function _eval_op(op::RadialBasisOperator{<:SumOperator{0}}, x::AbstractMatrix)
    return _eval_op(_rewrap_leading(op), x)
end
function _eval_op(op::RadialBasisOperator{<:ScaledOperator{0}}, x::AbstractMatrix)
    return _eval_op(_rewrap_leading(op), x)
end
function _eval_op(op::RadialBasisOperator{<:SumOperator{0}}, y, x)
    return _eval_op(_rewrap_leading(op), y, x)
end
function _eval_op(op::RadialBasisOperator{<:ScaledOperator{0}}, y, x)
    return _eval_op(_rewrap_leading(op), y, x)
end

# ============================================================================
# Operator Algebra on RadialBasisOperator (precomputed weights)
# ============================================================================

for op in (:+, :-)
    @eval function Base.$op(op1::RadialBasisOperator, op2::RadialBasisOperator)
        _check_compatible(op1, op2)
        !is_cache_valid(op1) && update_weights!(op1)
        !is_cache_valid(op2) && update_weights!(op2)
        ℒ = Base.$op(op1.ℒ, op2.ℒ)
        new_weights = _combine_weights(Base.$op, op1.weights, op2.weights)
        return _with_weights(op1, _keep_boundary_rows(new_weights, op1.weights, op1.hermite); ℒ = ℒ)
    end
end

# Catch rank-mismatched operator algebra with a clear error
for op in (:+, :-)
    @eval function Base.$op(op1::AbstractOperator, op2::AbstractOperator)
        throw(
            ArgumentError(
                "Cannot combine operators with different output ranks: " *
                    "$(print_op(op1)) (rank $(output_rank(op1))) and " *
                    "$(print_op(op2)) (rank $(output_rank(op2)))"
            )
        )
    end
end

"""
    α * op::RadialBasisOperator
    op::RadialBasisOperator * α
    op::RadialBasisOperator / α
    -op::RadialBasisOperator

Scale a built operator by a scalar. The weights are scaled directly (no re-collocation)
and the symbolic operator is wrapped in a [`ScaledOperator`](@ref), so
`α * laplacian(x)` is equivalent to `(@operator α * ∇²)(x)` up to floating-point
associativity.
"""
function Base.:*(α::Number, op::RadialBasisOperator)
    !is_cache_valid(op) && update_weights!(op)
    new_weights = _scale_weights(α, op.weights)
    return _with_weights(op, _keep_boundary_rows(new_weights, op.weights, op.hermite); ℒ = α * op.ℒ)
end
Base.:*(op::RadialBasisOperator, α::Number) = α * op
Base.:/(op::RadialBasisOperator, α::Number) = inv(α) * op
Base.:-(op::RadialBasisOperator) = -1 * op

# Boundary rows of a Hermite operator pass the boundary data through and are not part of the
# operator being scaled or summed, so combined weights take them unchanged from `old`. Row
# scaling keeps this independent of the storage layout and device.
_keep_boundary_rows(new, old, ::Nothing) = new
_keep_boundary_rows(new::Tuple, old::Tuple, hermite::NamedTuple) =
    map((n, o) -> _keep_boundary_rows(n, o, hermite), new, old)
function _keep_boundary_rows(new, old, hermite::NamedTuple)
    T = eltype(old)
    backend = KernelAbstractions.get_backend(old)
    rows(f) = Diagonal(Adapt.adapt(backend, map(f, collect(Bool, hermite.is_boundary))))
    return rows(b -> T(!b)) * new + rows(b -> T(b)) * old
end

_scale_weights(α, w) = α * w
_scale_weights(α, w::Tuple) = map(wᵢ -> α * wᵢ, w)

function _check_compatible(op1::RadialBasisOperator, op2::RadialBasisOperator)
    if (length(op1.data) != length(op2.data)) || !all(op1.data .≈ op2.data)
        throw(
            ArgumentError("Can not add operators that were not built with the same data.")
        )
    end
    if op1.adjl != op2.adjl
        throw(ArgumentError("Can not add operators that do not have the same stencils."))
    end
    if op1.eval_points !== op2.eval_points && op1.eval_points != op2.eval_points
        throw(ArgumentError("Can not add operators with different evaluation points."))
    end
    if op1.basis != op2.basis
        throw(
            ArgumentError(
                "Can not add operators built with different bases " *
                    "($(print_basis(op1.basis)) and $(print_basis(op2.basis))): the sum stores " *
                    "one basis, so rebuilding its weights would change the operator."
            )
        )
    end
    if op1.hermite != op2.hermite
        throw(
            ArgumentError("Can not add operators built with different `hermite` boundary data.")
        )
    end
    return nothing
end

_combine_weights(op, w1, w2) = op(w1, w2)
_combine_weights(op, w1::Tuple, w2::Tuple) = map((a, b) -> op(a, b), w1, w2)
_combine_weights(op, w1::Tuple, w2) = _throw_mixed_weights()
_combine_weights(op, w1, w2::Tuple) = _throw_mixed_weights()
_throw_mixed_weights() = throw(
    ArgumentError(
        "Cannot combine an operator holding one weight matrix (such as Laplacian) with one " *
            "holding a matrix per dimension (such as Divergence)."
    )
)

# Weights of a composition whose terms do not all act on the basis (see _has_basis_action)
function _build_termwise(s::ScaledOperator, args...; device)
    w = _build_weights(s.op, args...; device = device)
    return _keep_boundary_rows(_scale_weights(s.α, w), w, _boundary_flags(args...))
end
function _build_termwise(s::SumOperator, args...; device)
    ws = map(op -> _build_weights(op, args...; device = device), s.ops)
    combined = reduce((a, b) -> _combine_weights(+, a, b), ws)
    return _keep_boundary_rows(combined, first(ws), _boundary_flags(args...))
end

_boundary_flags(data, eval_points, adjl, basis) = nothing
_boundary_flags(data, eval_points, adjl, basis, is_boundary, bc, normals) = (; is_boundary)
