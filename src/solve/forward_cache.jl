#=
Forward pass with caching for backward pass of _build_weights differentiation rules.

This builds weights while storing intermediate results needed for the pullback.
=#

using LinearAlgebra: Symmetric, bunchkaufman!

# Rook pivoting matches the primal solve in `_solve_system!` (assembly.jl) so the
# AD forward pass produces bitwise-identical weights.
_stencil_factorization(A::AbstractMatrix) = bunchkaufman!(Symmetric(copy(A), :U), true)

"""
    _forward_with_cache(data, eval_points, adjl, basis, ℒrbf, ℒmon, mon, ℒType)

Forward pass that builds weights while caching intermediate results for backward pass.

Returns: (W, cache) where W is the `StencilWeights` weight matrix and cache contains
per-stencil factorizations and solutions needed for the pullback. Must produce the same
weights as the primal build. Only translation-invariant operators may use it: stencils are
always solved in coordinates relative to their evaluation point.
"""
function _forward_with_cache(
        data::AbstractVector,
        eval_points::AbstractVector,
        adjl::AbstractVector,
        basis::AbstractRadialBasis,
        ℒrbf,
        ℒmon,
        mon::MonomialBasis{Dim, Deg},
        ::Type{ℒType},
    ) where {Dim, Deg, ℒType}
    TD = eltype(first(data))
    k = _uniform_stencil_size(adjl)
    _check_stencil_size(k, Dim, Deg)
    nmon = binomial(Dim + Deg, Dim)
    n = k + nmon
    N_eval = length(eval_points)
    N_data = length(data)

    # Determine number of operators (1 for scalar operators)
    num_ops = 1

    # Allocate ELL weight storage (stencil-major, same layout the pullback reads).
    # CPU Matrix by design: the AD forward pass is a scalar-indexing loop mirroring
    # the CPU-only primal build.
    Wv = Matrix{TD}(undef, k, N_eval)
    Jm = Matrix{Int32}(undef, k, N_eval)

    # Allocate stencil caches (1×1 probe pins the concrete factorization type)
    FT = typeof(_stencil_factorization(ones(TD, 1, 1)))
    stencil_caches = Vector{StencilForwardCache{TD, typeof(Wv), FT}}(undef, N_eval)

    # Pre-allocate workspace outside the loop
    A_full = zeros(TD, n, n)
    b = zeros(TD, n, num_ops)
    local_data = Vector{eltype(data)}(undef, k)
    check = ReproductionCheck{TD}(nmon, num_ops)

    # Process each evaluation point
    for eval_idx in 1:N_eval
        neighbors = adjl[eval_idx]
        eval_point = eval_points[eval_idx]

        # Coordinates relative to the evaluation point, matching the primal build
        _gather_stencil!(local_data, data, neighbors, eval_point)

        # Reset and reuse pre-allocated collocation matrix
        fill!(A_full, zero(TD))
        A = Symmetric(A_full, :U)
        _build_collocation_matrix!(A, local_data, basis, mon, k)

        # Reset and reuse pre-allocated RHS
        fill!(b, zero(TD))
        b_vec = view(b, :, 1)
        _build_rhs!(b_vec, ℒrbf, ℒmon, local_data, zero(eval_point), basis, mon, k)

        # Factorize once (symmetric indefinite due to zero block); the backward
        # pass reuses the factorization for O(n²) adjoint solves
        F = _stencil_factorization(A_full)
        λ = F \ b
        _reproduces_polynomials!(check, λ, b, local_data, mon, k) ||
            throw(StencilError(eval_idx, collect(Int, neighbors), nmon))

        # Store the stencil's column of the ELL layout
        @inbounds for (local_idx, global_idx) in enumerate(neighbors)
            Wv[local_idx, eval_idx] = λ[local_idx, 1]
            Jm[local_idx, eval_idx] = Int32(global_idx)
        end

        stencil_caches[eval_idx] = StencilForwardCache(copy(λ), F, k, nmon)
    end

    W = StencilWeights(Wv, Jm, N_data)

    # Build global cache
    cache = WeightsBuildForwardCache(stencil_caches, k, nmon, num_ops)

    return W, cache
end
