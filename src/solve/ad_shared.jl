#=
Shared AD utilities that depend on operator types (Partial, Laplacian).

Must be included AFTER operator definitions since it dispatches on Partial/Laplacian types.
Used by the Enzyme extension via import.
=#

"""
    _optype(ℒ)

Map operator instance to its abstract type for dispatch in AD rules.
"""
_optype(::Partial) = Partial
_optype(::Laplacian) = Laplacian

"""
    _get_grad_funcs(OpType, basis, ℒ)

Get gradient functions for the given operator type and basis.
Returns (grad_Lφ_x, grad_Lφ_xi) tuple.
"""
function _get_grad_funcs(::Type{<:Partial}, basis, ℒ)
    grad_x = ℒ.order == 1 ? grad_applied_partial_wrt_x(basis, ℒ.dim) :
        grad_applied_second_partial_wrt_x(basis, ℒ.dim)
    return grad_x, negate_grad(grad_x)
end
_get_grad_funcs(::Type{<:Laplacian}, basis, ℒ) = (
    grad_applied_laplacian_wrt_x(basis),
    grad_applied_laplacian_wrt_xi(basis),
)

"""
    _get_ε_func(OpType, ℒ, basis)

`(x, xi) -> ∂(ℒφ)/∂ε`, the shape-parameter derivative of the applied operator.
"""
function _get_ε_func(::Type{<:Partial}, ℒ, basis)
    ℒ.order == 1 && return (x, xi) -> ∂Partial_φ_∂ε(basis, ℒ.dim, x, xi)
    return (x, xi) -> ∂SecondPartial_φ_∂ε(basis, ℒ.dim, x, xi)
end
_get_ε_func(::Type{<:Laplacian}, ℒ, basis) = (x, xi) -> ∂Laplacian_φ_∂ε(basis, x, xi)

"""
    build_weights_pullback_loop!(Δdata, Δeval, Δε_acc, ΔW_extractor, ws, cache, adjl,
        eval_points, data, basis, mon, ℒ, OpType, grad_Lφ_x, grad_Lφ_xi)

Shared stencil iteration loop for _build_weights pullback across all AD backends.

`ΔW_extractor(Δw, eval_idx, neighbors, k)` is a callable that fills the stencil cotangent
buffer `Δw` given the eval index, neighbor list, and stencil size. Both backends store
cotangents as the stencil-major (`k × N_eval`) tangent of `parent(::StencilWeights)`, so
the extractors are column copies; the callable indirection remains so a backend with a
different layout can still plug in.

The whole pullback path is host-pinned and stencil-major **by design**: the AD forward
cache allocates plain `Matrix{TD}` weight buffers (mirroring the CPU-only primal
build), this loop scalar-indexes them per stencil, and `extract_stencil_cotangent!`
requires a host `Matrix` so a device array or device-oriented (SELL-resliced) layout
cannot leak in silently. Device-adapted operators do not differentiate through their
device weights — weight construction, and therefore its pullback, happens on host.
"""
function build_weights_pullback_loop!(
        Δdata::Vector{Vector{T}},
        Δeval::Vector{Vector{T}},
        Δε_acc::Base.RefValue{T},
        ΔW_extractor,
        ws::BackwardWorkspace{T},
        cache::WeightsBuildForwardCache,
        adjl::AbstractVector,
        eval_points::AbstractVector,
        data::AbstractVector,
        basis::AbstractRadialBasis,
        mon::MonomialBasis,
        ℒ,
        ::Type{OpType},
        grad_Lφ_x,
        grad_Lφ_xi,
    ) where {T, OpType}
    N_eval = length(eval_points)
    k = cache.k

    ∂Lφ_∂ε_fn = _get_ε_func(OpType, ℒ, basis)

    for eval_idx in 1:N_eval
        neighbors = adjl[eval_idx]
        eval_point = eval_points[eval_idx]
        stencil_cache = cache.stencil_caches[eval_idx]

        # Extract this stencil's cotangent into the reused buffer (pre-zeroed so an
        # extractor writing fewer than k rows stays correct).
        fill!(ws.Δw, zero(T))
        ΔW_extractor(ws.Δw, eval_idx, neighbors, k)

        # Not `sum(abs, Δw) > 0`: that is false for NaN, which must reach the gradient
        if !all(iszero, ws.Δw)
            # Gather stencil points relative to the evaluation point, as the forward pass
            # solved them, and reset the accumulator buffers for reuse
            for (local_idx, global_idx) in enumerate(neighbors)
                ws.local_data[local_idx] = data[global_idx] - eval_point
            end
            for v in ws.Δlocal_data
                fill!(v, zero(T))
            end
            fill!(ws.Δeval_pt, zero(T))

            backward_stencil_with_ε!(
                ws.Δlocal_data, ws.Δeval_pt, Δε_acc, ws.Δw, ws.ΔA, ws.Δb, ws.Δλ, ws.∇p,
                stencil_cache, ws.local_idx, zero(eval_point), ws.local_data, basis, mon, k,
                grad_Lφ_x, grad_Lφ_xi, ∂Lφ_∂ε_fn,
            )

            for (local_idx, global_idx) in enumerate(neighbors)
                Δdata[global_idx] .+= ws.Δlocal_data[local_idx]
            end
            Δeval[eval_idx] .+= ws.Δeval_pt
        end
    end

    return nothing
end

"""
    run_build_weights_pullback(ΔW_extractor, cache, adjl, eval_points, data, basis,
        mon, ℒ, OpType, grad_Lφ_x, grad_Lφ_xi)

Allocate cotangent buffers, run `build_weights_pullback_loop!`, and return
`(Δdata, Δeval, Δε_acc)`. Used by the Enzyme extension.
"""
function run_build_weights_pullback(
        ΔW_extractor,
        cache::WeightsBuildForwardCache{T},
        adjl::AbstractVector,
        eval_points::AbstractVector,
        data::AbstractVector,
        basis::AbstractRadialBasis,
        mon::MonomialBasis,
        ℒ,
        ::Type{OpType},
        grad_Lφ_x,
        grad_Lφ_xi,
    ) where {T, OpType}
    dim_space = length(first(data))
    Δdata = [zeros(T, dim_space) for _ in 1:length(data)]
    Δeval = [zeros(T, dim_space) for _ in 1:length(eval_points)]
    Δε_acc = Ref(zero(T))

    # One reused scratch workspace for the whole stencil sweep
    ws = BackwardWorkspace(cache, data)

    build_weights_pullback_loop!(
        Δdata, Δeval, Δε_acc, ΔW_extractor, ws, cache, adjl,
        eval_points, data, basis, mon, ℒ, OpType, grad_Lφ_x, grad_Lφ_xi,
    )

    return Δdata, Δeval, Δε_acc
end

# ============================================================================
# Pullback of operator evaluation
# ============================================================================

"""
    _eval_pullback!(Δx, ℒ, W, Δy)

Accumulate the input cotangent of `y = _eval_op(op, x)` into `Δx`, where `W` is the
operator's weights. Mirrors the evaluation methods one for one.
"""
_eval_pullback!(Δx, ℒ::AbstractOperator{0}, W, Δy) = accumulate_eval_pullback!(Δx, W, Δy)

function _eval_pullback!(Δx, ::AbstractOperator{1}, W::Tuple, Δy)
    for idx in CartesianIndices(Base.tail(size(Δx))), d in eachindex(W)
        accumulate_eval_pullback!(view(Δx, :, idx), W[d], view(Δy, :, idx, d))
    end
    return Δx
end

function _eval_pullback!(Δx, ::AbstractOperator{2}, W::Tuple, Δy)
    D = size(Δy, ndims(Δy))
    for idx in CartesianIndices(Base.tail(size(Δx))), k in eachindex(W)
        i, j = _kth_sym_pair(k, D)
        Δ = view(Δy, :, idx, i, j)
        # One weight matrix fills both symmetric entries, so it receives both cotangents
        accumulate_eval_pullback!(
            view(Δx, :, idx), W[k], i == j ? Δ : Δ .+ view(Δy, :, idx, j, i)
        )
    end
    return Δx
end

function _eval_pullback!(Δx, ::Divergence, W::Tuple, Δy)
    for d in eachindex(W)
        accumulate_eval_pullback!(view(Δx, :, d), W[d], Δy)
    end
    return Δx
end

function _eval_pullback!(Δx, ::Curl{2}, W::Tuple, Δy)
    accumulate_eval_pullback!(view(Δx, :, 2), W[1], Δy)
    accumulate_eval_pullback!(view(Δx, :, 1), W[2], -Δy)
    return Δx
end

function _eval_pullback!(Δx, ::Curl{3}, W::Tuple, Δy)
    # y_c = ∂_a x_b - ∂_b x_a for cyclic (a, b, c)
    for (a, b, c) in ((2, 3, 1), (3, 1, 2), (1, 2, 3))
        Δ = view(Δy, :, c)
        accumulate_eval_pullback!(view(Δx, :, b), W[a], Δ)
        accumulate_eval_pullback!(view(Δx, :, a), W[b], -Δ)
    end
    return Δx
end

# y_ij = ½(∂_j x_i ± ∂_i x_j)
_eval_pullback!(Δx, ::StrainRate, W::Tuple, Δy) = _rate_pullback!(Δx, W, Δy, 1)
_eval_pullback!(Δx, ::RotationRate, W::Tuple, Δy) = _rate_pullback!(Δx, W, Δy, -1)
function _rate_pullback!(Δx, W, Δy, sign)
    half = eltype(Δy)(0.5)
    for i in eachindex(W), j in eachindex(W)
        Δ = half .* (view(Δy, :, i, j) .+ sign .* view(Δy, :, j, i))
        accumulate_eval_pullback!(view(Δx, :, i), W[j], Δ)
    end
    return Δx
end

# Compositions evaluate through the contraction of their leading term
_eval_pullback!(Δx, ℒ::Union{ScaledOperator{0}, SumOperator{0}}, W::Tuple, Δy) =
    _eval_pullback!(Δx, _leading_op(ℒ), W, Δy)
