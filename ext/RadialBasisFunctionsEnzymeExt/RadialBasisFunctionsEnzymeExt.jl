"""
    RadialBasisFunctionsEnzymeExt

Package extension that provides native Enzyme.jl AD support for RadialBasisFunctions.jl
using EnzymeRules (augmented_primal + reverse).

This extension requires Enzyme to be loaded.

Native rules are provided for:
- Basis function evaluation: all AbstractRadialBasis subtypes
- Operator evaluation, `op(x)`, for every operator
- Interpolator constructor: `Interpolator(x, y, basis)`
- Interpolator evaluation: single point and batch
- Weight construction: `_build_weights` for Partial and Laplacian operators, with respect to
  the data points, evaluation points and shape parameter
"""
module RadialBasisFunctionsEnzymeExt

using RadialBasisFunctions
using Enzyme
using EnzymeCore
using EnzymeCore.EnzymeRules
using LinearAlgebra

# Import internal functions
import RadialBasisFunctions: _eval_op, RadialBasisOperator, Interpolator, StencilWeights
import RadialBasisFunctions: accumulate_eval_pullback!, accumulate_weight_cotangent!, _eval_pullback!
import RadialBasisFunctions: IMQ, Gaussian, _tangent_basis
import RadialBasisFunctions: AbstractRadialBasis, print_op
import RadialBasisFunctions: _build_weights, Partial, Laplacian, _optype
import RadialBasisFunctions: MonomialBasis

# Import backward pass support from main package
import RadialBasisFunctions: _forward_with_cache

# Import gradient function and shared helpers
const ∇ = RadialBasisFunctions.∇
import RadialBasisFunctions: _interpolator_point_gradient!
import RadialBasisFunctions: _interpolator_constructor_backward, _interpolator_weight_cotangents!
import RadialBasisFunctions: _build_collocation_matrix!

# =============================================================================
# Return convention
# =============================================================================

# EnzymeRules requires the primal (shadow) slot to be `nothing` whenever the config says it
# is not needed. The tape keeps its own reference to the shadow either way.
function _augmented_return(config, ::Type{RT}, y, shadow, tape::TT, ::Type{T} = TT) where {RT, TT, T}
    P = EnzymeRules.needs_primal(config) ? _primal_type(RT) : Nothing
    S = EnzymeRules.needs_shadow(config) && shadow !== nothing ? _primal_type(RT) : Nothing
    return EnzymeRules.AugmentedReturn{P, S, T}(
        P === Nothing ? nothing : y, S === Nothing ? nothing : shadow, tape
    )
end

# =============================================================================
# Basis Function Rules
# =============================================================================

function EnzymeRules.augmented_primal(
        config::EnzymeRules.RevConfigWidth{1},
        func::EnzymeCore.Const{<:AbstractRadialBasis},
        ::Type{RT},
        x::EnzymeCore.Duplicated,
        xi::EnzymeCore.Duplicated,
    ) where {RT}
    basis = func.val
    y = basis(x.val, xi.val)
    tape = (copy(x.val), copy(xi.val))
    return _augmented_return(config, RT, y, nothing, tape)
end

function EnzymeRules.reverse(
        config::EnzymeRules.RevConfigWidth{1},
        func::EnzymeCore.Const{<:AbstractRadialBasis},
        dret::EnzymeCore.Active,
        tape,
        x::EnzymeCore.Duplicated,
        xi::EnzymeCore.Duplicated,
    )
    basis = func.val
    x_val, xi_val = tape
    grad_fn = ∇(basis)
    ∇φ = grad_fn(x_val, xi_val)
    x.dval .+= dret.val .* ∇φ
    xi.dval .-= dret.val .* ∇φ
    return (nothing, nothing)
end

# Variant for xi::Const (e.g. captured in closure with function_annotation=Const)
function EnzymeRules.augmented_primal(
        config::EnzymeRules.RevConfigWidth{1},
        func::EnzymeCore.Const{<:AbstractRadialBasis},
        ::Type{RT},
        x::EnzymeCore.Duplicated,
        xi::EnzymeCore.Const,
    ) where {RT}
    basis = func.val
    y = basis(x.val, xi.val)
    tape = (copy(x.val), copy(xi.val))
    return _augmented_return(config, RT, y, nothing, tape)
end

function EnzymeRules.reverse(
        config::EnzymeRules.RevConfigWidth{1},
        func::EnzymeCore.Const{<:AbstractRadialBasis},
        dret::EnzymeCore.Active,
        tape,
        x::EnzymeCore.Duplicated,
        xi::EnzymeCore.Const,
    )
    basis = func.val
    x_val, xi_val = tape
    grad_fn = ∇(basis)
    ∇φ = grad_fn(x_val, xi_val)
    x.dval .+= dret.val .* ∇φ
    return (nothing, nothing)
end

# =============================================================================
# Operator Evaluation Rules: op(x) and _eval_op(op, x), every output rank
# =============================================================================

function EnzymeRules.augmented_primal(
        config::EnzymeRules.RevConfigWidth{1},
        func::EnzymeCore.Const{typeof(_eval_op)},
        ::Type{RT},
        op::EnzymeCore.Const{<:RadialBasisOperator},
        x::EnzymeCore.Duplicated,
    ) where {RT}
    return _eval_augmented(config, RT, op.val, x.val)
end

function EnzymeRules.reverse(
        config::EnzymeRules.RevConfigWidth{1},
        func::EnzymeCore.Const{typeof(_eval_op)},
        dret,
        tape,
        op::EnzymeCore.Const{<:RadialBasisOperator},
        x::EnzymeCore.Duplicated,
    )
    _eval_pullback!(x.dval, op.val.ℒ, op.val.weights, _extract_dret_with_shadow(dret, tape))
    return (nothing, nothing)
end

function EnzymeRules.augmented_primal(
        config::EnzymeRules.RevConfigWidth{1},
        op::EnzymeCore.Const{<:RadialBasisOperator},
        ::Type{RT},
        x::EnzymeCore.Duplicated,
    ) where {RT}
    return _eval_augmented(config, RT, op.val, x.val)
end

function EnzymeRules.reverse(
        config::EnzymeRules.RevConfigWidth{1},
        op::EnzymeCore.Const{<:RadialBasisOperator},
        dret,
        tape,
        x::EnzymeCore.Duplicated,
    )
    _eval_pullback!(x.dval, op.val.ℒ, op.val.weights, _extract_dret_with_shadow(dret, tape))
    return (nothing,)
end

function _eval_augmented(config, ::Type{RT}, op, x) where {RT}
    # Rebuilds a stale cache first, like a plain call; the reverse pass reads the result
    RadialBasisFunctions.weights(op)
    y = _eval_op(op, x)
    shadow = _make_shadow_for_return(RT, y)
    return _augmented_return(config, RT, y, shadow, shadow)
end

# =============================================================================
# Weight Matvec Rules: W * x on StencilWeights
# =============================================================================
# The apply kernel is threaded, so Enzyme cannot trace it — this rule covers the bare
# matvec seams: `weights(op) * x` and losses over built weights like
# `sum((_build_weights(...) * v).^2)`. The weights may themselves be active (a
# Duplicated result of the _build_weights rule), in which case the ∂W gather fires.

# `weights(op)` only reads (or rebuilds) cached operator state; its result is constant
# under differentiation, matching the op-Const convention of the eval rules. Without this
# Enzyme's runtime-activity analysis rejects the accessor before the `*` rule can fire.
EnzymeRules.inactive(::typeof(RadialBasisFunctions.weights), args...) = nothing

const _DupOrConstW{T} = Union{EnzymeCore.Const{T}, EnzymeCore.Duplicated{T}}
const _DupOrConstX{T} = Union{EnzymeCore.Const{T}, EnzymeCore.Duplicated{T}}

function EnzymeRules.augmented_primal(
        config::EnzymeRules.RevConfigWidth{1},
        func::EnzymeCore.Const{typeof(*)},
        ::Type{RT},
        W::_DupOrConstW{<:StencilWeights},
        x::_DupOrConstX{<:AbstractVecOrMat},
    ) where {RT}
    y = W.val * x.val
    shadow = _make_shadow_for_return(RT, y)
    # x may be mutated before the reverse pass; the ∂W gather needs its forward value
    x_saved = W isa EnzymeCore.Duplicated ? copy(x.val) : nothing
    tape = (shadow, x_saved)
    return _augmented_return(config, RT, y, shadow, tape)
end

function EnzymeRules.reverse(
        config::EnzymeRules.RevConfigWidth{1},
        func::EnzymeCore.Const{typeof(*)},
        dret,
        tape,
        W::_DupOrConstW{<:StencilWeights},
        x::_DupOrConstX{<:AbstractVecOrMat},
    )
    shadow, x_saved = tape
    Δy = _extract_dret_with_shadow(dret, shadow)
    if W isa EnzymeCore.Duplicated
        accumulate_weight_cotangent!(parent(W.dval), W.val, x_saved, Δy)
    end
    if x isa EnzymeCore.Duplicated
        accumulate_eval_pullback!(x.dval, W.val, Δy)
    end
    return (nothing, nothing)
end

# =============================================================================
# Interpolator Rules
# =============================================================================

# Single point evaluation
function EnzymeRules.augmented_primal(
        config::EnzymeRules.RevConfigWidth{1},
        interp::EnzymeCore.Const{<:Interpolator},
        ::Type{RT},
        x::EnzymeCore.Duplicated,
    ) where {RT}
    y = interp.val(x.val)
    tape = (interp.val, copy(x.val))
    return _augmented_return(config, RT, y, nothing, tape)
end

function EnzymeRules.reverse(
        config::EnzymeRules.RevConfigWidth{1},
        interp_const::EnzymeCore.Const{<:Interpolator},
        dret::EnzymeCore.Active,
        tape,
        x::EnzymeCore.Duplicated,
    )
    interp, x_val = tape
    _interpolator_point_gradient!(x.dval, interp, x_val, dret.val)
    return (nothing,)
end

# Single point evaluation at an isbits point (SVector), which Enzyme passes Active
function EnzymeRules.augmented_primal(
        config::EnzymeRules.RevConfigWidth{1},
        interp::EnzymeCore.Const{<:Interpolator},
        ::Type{RT},
        x::EnzymeCore.Active,
    ) where {RT}
    return _augmented_return(config, RT, interp.val(x.val), nothing, nothing)
end

function EnzymeRules.reverse(
        config::EnzymeRules.RevConfigWidth{1},
        interp::EnzymeCore.Const{<:Interpolator},
        dret::EnzymeCore.Active,
        tape,
        x::EnzymeCore.Active{XT},
    ) where {XT}
    Δx = zeros(eltype(x.val), length(x.val))
    _interpolator_point_gradient!(Δx, interp.val, x.val, dret.val)
    return (XT(Tuple(Δx))::XT,)
end

# Batch evaluation
function EnzymeRules.augmented_primal(
        config::EnzymeRules.RevConfigWidth{1},
        interp::EnzymeCore.Const{<:Interpolator},
        ::Type{RT},
        xs::EnzymeCore.Duplicated{<:Vector{<:AbstractVector}},
    ) where {RT}
    ys = interp.val(xs.val)
    shadow = _make_shadow_for_return(RT, ys)
    tape = (interp.val, deepcopy(xs.val), shadow)
    return _augmented_return(config, RT, ys, shadow, tape)
end

function EnzymeRules.reverse(
        config::EnzymeRules.RevConfigWidth{1},
        interp_const::EnzymeCore.Const{<:Interpolator},
        dret,
        tape,
        xs::EnzymeCore.Duplicated{<:Vector{<:AbstractVector}},
    )
    interp, xs_val, shadow = tape
    Δys = _extract_dret_with_shadow(dret, shadow)

    for (i, x_val) in enumerate(xs_val)
        _interpolator_point_gradient!(xs.dval[i], interp, x_val, Δys[i])
    end

    return (nothing,)
end

# =============================================================================
# Interpolator Constructor Rule (#147)
# =============================================================================
# Makes the constructor opaque so Enzyme never traces the linear solve. The
# shadow Interpolator's y-field aliases y.dval; its weight fields collect
# cotangents deposited by the Duplicated-Interpolator evaluation rules, which
# the reverse pass pulls back to Δy via the implicit function theorem.

function EnzymeRules.augmented_primal(
        config::EnzymeRules.RevConfigWidth{1},
        func::EnzymeCore.Const{Type{Interpolator}},
        ::Type{RT},
        x::EnzymeCore.Const{<:AbstractVector},
        y::EnzymeCore.Duplicated{<:AbstractVector},
        basis::EnzymeCore.Const{<:AbstractRadialBasis},
    ) where {RT}
    x_val, y_val, basis_val = x.val, y.val, basis.val

    # Forward pass: reproduce the Interpolator constructor (interpolation.jl)
    dim = length(first(x_val))
    k = length(x_val)
    npoly = binomial(dim + basis_val.poly_deg, basis_val.poly_deg)
    n = k + npoly
    mon = MonomialBasis(dim, basis_val.poly_deg)
    data_type = promote_type(eltype(first(x_val)), eltype(y_val))
    A = Symmetric(zeros(data_type, n, n))
    _build_collocation_matrix!(A, x_val, basis_val, mon, k)
    b = vcat(y_val, zeros(data_type, npoly))
    F = bunchkaufman!(A, true)
    w = F \ b

    interp = Interpolator(x_val, y_val, w[1:k], w[(k + 1):end], basis_val, mon)
    shadow = Interpolator(
        zero(x_val), y.dval, zeros(data_type, k), zeros(data_type, npoly), basis_val, mon
    )
    tape = (F, k, shadow)
    # RT's primal is a UnionAll (MonomialBasis hides a function-type parameter), so the
    # tape type cannot be inferred either
    return _augmented_return(config, RT, interp, shadow, tape, Any)
end

function EnzymeRules.reverse(
        config::EnzymeRules.RevConfigWidth{1},
        func::EnzymeCore.Const{Type{Interpolator}},
        dret,
        tape,
        x::EnzymeCore.Const{<:AbstractVector},
        y::EnzymeCore.Duplicated{<:AbstractVector},
        basis::EnzymeCore.Const{<:AbstractRadialBasis},
    )
    F, k, shadow = tape
    # F is the cached Bunch-Kaufman factorization: O(n²) solve, no refactorization
    Δy = _interpolator_constructor_backward(shadow.rbf_weights, shadow.monomial_weights, F, k)
    y.dval .+= Δy
    fill!(shadow.rbf_weights, zero(eltype(shadow.rbf_weights)))
    fill!(shadow.monomial_weights, zero(eltype(shadow.monomial_weights)))
    return (nothing, nothing, nothing)
end

# =============================================================================
# Duplicated-Interpolator Evaluation Rules
# =============================================================================
# For an Interpolator constructed inside the differentiated region evaluated at
# constant points: the cotangent flows into the interpolator's weight shadows
# instead of the evaluation point. Enzyme annotates the interpolator Duplicated
# when the basis is float-free (PHS) but MixedDuplicated (shadow boxed in a
# RefValue) when the basis carries an active float (IMQ/Gaussian ε).

const DupInterp{T} = Union{EnzymeCore.Duplicated{T}, EnzymeCore.MixedDuplicated{T}}

_interp_shadow(interp::EnzymeCore.Duplicated) = interp.dval
_interp_shadow(interp::EnzymeCore.MixedDuplicated) = interp.dval[]

# Single point evaluation
function EnzymeRules.augmented_primal(
        config::EnzymeRules.RevConfigWidth{1},
        interp::DupInterp{<:Interpolator},
        ::Type{RT},
        x::EnzymeCore.Const,
    ) where {RT}
    y = interp.val(x.val)
    tape = copy(x.val)
    return _augmented_return(config, RT, y, nothing, tape)
end

function EnzymeRules.reverse(
        config::EnzymeRules.RevConfigWidth{1},
        interp::DupInterp{<:Interpolator},
        dret::EnzymeCore.Active,
        tape,
        x::EnzymeCore.Const,
    )
    x_val = tape
    shadow = _interp_shadow(interp)
    _interpolator_weight_cotangents!(
        shadow.rbf_weights, shadow.monomial_weights, interp.val, x_val, dret.val
    )
    return (nothing,)
end

# Single point evaluation at an isbits point (e.g. SVector): Enzyme passes it
# Active, so the point cotangent is returned by value alongside the weight
# cotangents deposited into the interpolator shadow
function EnzymeRules.augmented_primal(
        config::EnzymeRules.RevConfigWidth{1},
        interp::DupInterp{<:Interpolator},
        ::Type{RT},
        x::EnzymeCore.Active,
    ) where {RT}
    y = interp.val(x.val)
    tape = x.val
    return _augmented_return(config, RT, y, nothing, tape)
end

function EnzymeRules.reverse(
        config::EnzymeRules.RevConfigWidth{1},
        interp::DupInterp{<:Interpolator},
        dret::EnzymeCore.Active,
        tape,
        x::EnzymeCore.Active{XT},
    ) where {XT}
    x_val = tape
    shadow = _interp_shadow(interp)
    _interpolator_weight_cotangents!(
        shadow.rbf_weights, shadow.monomial_weights, interp.val, x_val, dret.val
    )
    Δx = zeros(eltype(x_val), length(x_val))
    _interpolator_point_gradient!(Δx, interp.val, x_val, dret.val)
    return (XT(Tuple(Δx))::XT,)
end

# Batch evaluation
function EnzymeRules.augmented_primal(
        config::EnzymeRules.RevConfigWidth{1},
        interp::DupInterp{<:Interpolator},
        ::Type{RT},
        xs::EnzymeCore.Const{<:Vector{<:AbstractVector}},
    ) where {RT}
    ys = interp.val(xs.val)
    shadow = _make_shadow_for_return(RT, ys)
    tape = (deepcopy(xs.val), shadow)
    return _augmented_return(config, RT, ys, shadow, tape)
end

function EnzymeRules.reverse(
        config::EnzymeRules.RevConfigWidth{1},
        interp::DupInterp{<:Interpolator},
        dret,
        tape,
        xs::EnzymeCore.Const{<:Vector{<:AbstractVector}},
    )
    xs_val, shadow = tape
    Δys = _extract_dret_with_shadow(dret, shadow)
    ishadow = _interp_shadow(interp)
    for (i, x_val) in enumerate(xs_val)
        _interpolator_weight_cotangents!(
            ishadow.rbf_weights, ishadow.monomial_weights, interp.val, x_val, Δys[i]
        )
    end
    return (nothing,)
end

# =============================================================================
# _build_weights Rules for Shape Optimization
# =============================================================================

# Import shared utilities from main package
import RadialBasisFunctions: extract_stencil_cotangent!, _get_grad_funcs
import RadialBasisFunctions: run_build_weights_pullback

# =============================================================================
# Helper functions
# =============================================================================

# For Duplicated/DuplicatedNoNeed return types, we need to allocate a shadow.
# The StencilWeights shadow zeros the value matrix but ALIASES the primal's frozen
# index structure (via _zero_shadow) — matching Enzyme's own make_zero convention
# (copy_if_inactive=Val(false)) for guaranteed-inactive arrays; nothing ever writes
# shadow indices.
function _make_shadow_for_return(::Type{<:EnzymeCore.Duplicated}, W::StencilWeights)
    return RadialBasisFunctions._zero_shadow(W)
end
function _make_shadow_for_return(::Type{<:EnzymeCore.Duplicated}, y::AbstractArray)
    return zero(y)
end
function _make_shadow_for_return(::Type{<:EnzymeCore.DuplicatedNoNeed}, W::StencilWeights)
    return RadialBasisFunctions._zero_shadow(W)
end
function _make_shadow_for_return(::Type{<:EnzymeCore.DuplicatedNoNeed}, y::AbstractArray)
    return zero(y)
end
_make_shadow_for_return(::Type, _W) = nothing

# Extract primal type T from Enzyme annotation types like Duplicated{T}, Active{T}, etc.
_primal_type(::Type{<:EnzymeCore.Duplicated{T}}) where {T} = T
_primal_type(::Type{<:EnzymeCore.DuplicatedNoNeed{T}}) where {T} = T
_primal_type(::Type{<:EnzymeCore.Active{T}}) where {T} = T
_primal_type(::Type{<:EnzymeCore.Const{T}}) where {T} = T

# Helper to extract cotangent from dret (differs between Active and Duplicated return)
_extract_dret_with_shadow(dret::EnzymeCore.Active, _shadow) = dret.val
_extract_dret_with_shadow(::Type, shadow::AbstractArray) = shadow
_extract_dret_with_shadow(::Type, shadow::StencilWeights) = shadow
_extract_dret_with_shadow(::Type, ::Nothing) = nothing

# Helper to construct Enzyme tangent for basis types. Uses the non-validating
# _tangent_basis constructor: Δε is a derivative and may be negative.
_make_enzyme_tangent(::Type{<:AbstractRadialBasis}, _basis, _Δε) = nothing  # PHS has no ε

function _make_enzyme_tangent(::Type{Gaussian{T, D}}, _basis::Gaussian{T, D}, Δε) where {T, D}
    return _tangent_basis(Gaussian{T, D}, Δε)
end

function _make_enzyme_tangent(::Type{IMQ{T, D}}, _basis::IMQ{T, D}, Δε) where {T, D}
    return _tangent_basis(IMQ{T, D}, Δε)
end

# =============================================================================
# _build_weights: any combination of active points and shape parameter
# =============================================================================

const _ConstOrDup = Union{EnzymeCore.Const, EnzymeCore.Duplicated}
const _BasisArg = Union{EnzymeCore.Const{<:AbstractRadialBasis}, EnzymeCore.Active{<:AbstractRadialBasis}}

function EnzymeRules.augmented_primal(
        config::EnzymeRules.RevConfigWidth{1},
        func::EnzymeCore.Const{typeof(_build_weights)},
        ::Type{RT},
        ℒ_arg::EnzymeCore.Const{<:Union{Partial, Laplacian}},
        data::_ConstOrDup,
        eval_points::_ConstOrDup,
        adjl::EnzymeCore.Const,
        basis::_BasisArg;
        device = nothing,  # the operator constructors pass it; the build is CPU-only
    ) where {RT}
    ℒ = ℒ_arg.val
    mon = MonomialBasis(length(first(data.val)), basis.val.poly_deg)
    W, cache = _forward_with_cache(
        data.val, eval_points.val, adjl.val, basis.val, ℒ(basis.val), ℒ(mon), mon, _optype(ℒ)
    )
    shadow = _make_shadow_for_return(RT, W)
    # The points may be mutated before the reverse pass
    tape = (cache, mon, copy(data.val), copy(eval_points.val), shadow)
    return _augmented_return(config, RT, W, shadow, tape)
end

function EnzymeRules.reverse(
        config::EnzymeRules.RevConfigWidth{1},
        func::EnzymeCore.Const{typeof(_build_weights)},
        dret, tape,
        ℒ_arg::EnzymeCore.Const{<:Union{Partial, Laplacian}},
        data::_ConstOrDup,
        eval_points::_ConstOrDup,
        adjl::EnzymeCore.Const,
        basis::_BasisArg;
        device = nothing,
    )
    ℒ = ℒ_arg.val
    cache, mon, data_val, eval_val, shadow = tape
    ΔW_vals = parent(_extract_dret_with_shadow(dret, shadow))
    grad_Lφ_x, grad_Lφ_xi = _get_grad_funcs(_optype(ℒ), basis.val, ℒ)
    Δdata, Δeval, Δε = run_build_weights_pullback(
        (Δw, eval_idx, neighbors, k) -> extract_stencil_cotangent!(Δw, ΔW_vals, eval_idx, k),
        cache, adjl.val, eval_val, data_val, basis.val, mon, ℒ, _optype(ℒ),
        grad_Lφ_x, grad_Lφ_xi
    )
    _accumulate_points!(data, Δdata)
    _accumulate_points!(eval_points, Δeval)
    return (nothing, nothing, nothing, nothing, _basis_cotangent(basis, Δε[]))
end

_accumulate_points!(::EnzymeCore.Const, Δ) = nothing
function _accumulate_points!(points::EnzymeCore.Duplicated, Δ)
    P = eltype(points.dval)
    for i in eachindex(Δ)
        points.dval[i] = points.dval[i] + P(Δ[i])
    end
    return nothing
end

_basis_cotangent(::EnzymeCore.Const, Δε) = nothing
_basis_cotangent(basis::EnzymeCore.Active{B}, Δε) where {B} =
    _make_enzyme_tangent(B, basis.val, Δε)

# Everything else would send Enzyme into the threaded solver, where it fails with an internal
# assertion that names neither the operator nor the cause.
function EnzymeRules.augmented_primal(
        config::EnzymeRules.RevConfigWidth{1},
        func::EnzymeCore.Const{typeof(_build_weights)},
        ::Type{RT},
        ℒ_arg::EnzymeCore.Annotation,
        args::EnzymeCore.Annotation...;
        kwargs...,
    ) where {RT}
    throw(
        ArgumentError(
            "weight construction is differentiable only for Partial and Laplacian operators " *
                "without `hermite` boundary conditions, not for $(print_op(ℒ_arg.val)) as called " *
                "here. If the points and basis are constant, build the operator outside the " *
                "differentiated function."
        )
    )
end

function EnzymeRules.reverse(
        config::EnzymeRules.RevConfigWidth{1},
        func::EnzymeCore.Const{typeof(_build_weights)},
        dret, tape,
        ℒ_arg::EnzymeCore.Annotation,
        args::EnzymeCore.Annotation...;
        kwargs...,
    )
    return ntuple(Returns(nothing), length(args) + 1)
end

end # module
