using KernelAbstractions
using KernelAbstractions: CPU
using LinearAlgebra: Symmetric, SingularException

# ============================================================================
# Memory Allocation
# ============================================================================

"""
    allocate_ell(backend, TD, k, N_eval, num_ops)

Allocate ELL (stencil-wise) weight storage on `backend`: one dense `k × N_eval` value
matrix per operator component and a shared `k × N_eval` `Int32` neighbor-index matrix.
"""
function allocate_ell(backend, TD, k::Int, N_eval::Int, num_ops::Int)
    vals_list = [KernelAbstractions.allocate(backend, TD, k, N_eval) for _ in 1:num_ops]
    idx = KernelAbstractions.allocate(backend, Int32, k, N_eval)
    return vals_list, idx
end

"""
    construct_global_to_boundary(is_boundary)

Construct mapping from global indices to boundary-only indices.
For boundary points: global_to_boundary[i] = boundary array index
For interior points: global_to_boundary[i] = 0 (sentinel)
"""
function construct_global_to_boundary(is_boundary::AbstractVector{Bool})
    N_tot = length(is_boundary)
    global_to_boundary = Vector{Int}(undef, N_tot)

    boundary_counter = 0
    for i in 1:N_tot
        if is_boundary[i]
            boundary_counter += 1
            global_to_boundary[i] = boundary_counter
        else
            global_to_boundary[i] = 0
        end
    end

    return global_to_boundary
end

# ============================================================================
# Weight Assembly
# ============================================================================

"""
    _assemble_weights(vals_list, idx, N_data, num_ops)

Wrap the filled ELL buffers into [`StencilWeights`](@ref) — one per operator component,
all sharing the same neighbor-index matrix.
"""
function _assemble_weights(vals_list, idx, N_data, num_ops)
    first_w = StencilWeights(vals_list[1], idx, N_data)
    if num_ops == 1
        return first_w
    else
        # All components share one structure object: one idx matrix AND one transpose map
        return ntuple(
            o -> o == 1 ? first_w : _shared_component(first_w, vals_list[o]), num_ops
        )
    end
end

# ============================================================================
# Build Orchestration
# ============================================================================

"""
    build_stencil_weights(data, eval_points, adjl, basis, ℒrbf, ℒmon, mon,
                          boundary_data; centered=false, device=CPU())

Solve one local collocation system per evaluation point and collect the weights.
CPU-only — GPU stencil solves are tracked in GitHub issue #88.

`centered = true` solves each stencil in coordinates relative to its evaluation point.
The weights are mathematically unchanged, but monomials of raw coordinates lose digits as
the domain moves away from the origin. Only valid for translation-invariant operators
(see [`_translation_invariant`](@ref)).
"""
function build_stencil_weights(
        data,
        eval_points,
        adjl,
        basis,
        ℒrbf,
        ℒmon,
        mon,
        boundary_data::BoundaryData;
        centered::Bool = false,
        device = CPU(),
    )
    if !(device isa CPU)
        throw(
            ArgumentError(
                "GPU weight computation is not yet supported. " *
                    "A GPU-kernel-compatible dense solver for stencil matrices is required. " *
                    "See https://github.com/JuliaMeshless/RadialBasisFunctions.jl/issues/88"
            )
        )
    end

    TD = eltype(first(data))
    dim = length(first(data))
    k = _uniform_stencil_size(adjl)
    _check_stencil_size(k, dim, basis.poly_deg)
    nmon = binomial(dim + basis.poly_deg, dim)
    num_ops = _num_ops(ℒrbf)
    N_eval = length(eval_points)

    global_to_boundary = construct_global_to_boundary(boundary_data.is_boundary)
    vals_list, idx = allocate_ell(device, TD, k, N_eval, num_ops)

    # One task per chunk, each owning its scratch. Several chunks per thread keep the load
    # balanced when boundary stencils cluster.
    chunk_size = cld(N_eval, min(N_eval, 4 * Threads.nthreads()))
    chunks = collect(Iterators.partition(1:N_eval, chunk_size))
    failures = Vector{Union{Nothing, StencilError}}(nothing, length(chunks))
    Threads.@threads for c in eachindex(chunks)
        failures[c] = _build_chunk!(
            vals_list, idx, chunks[c], data, eval_points, adjl, basis, ℒrbf, ℒmon, mon,
            boundary_data, global_to_boundary, centered, k, nmon, num_ops,
        )
    end
    # Thrown outside the threaded region so callers catch the same type at any thread count
    failed = findfirst(!isnothing, failures)
    isnothing(failed) || throw(failures[failed])

    return _assemble_weights(vals_list, idx, length(data), num_ops)
end

# Returns the first StencilError hit in the chunk, or `nothing`.
function _build_chunk!(
        vals_list, idx, eval_range, data, eval_points, adjl, basis, ℒrbf, ℒmon, mon,
        boundary_data, global_to_boundary, centered, k, nmon, num_ops,
    )
    TD = eltype(first(data))
    n = k + nmon
    A_full = zeros(TD, n, n)
    A = Symmetric(A_full, :U)
    b = _prepare_buffer(ℒrbf, TD, n)
    λ = _prepare_buffer(ℒrbf, TD, n)
    check = ReproductionCheck{TD}(nmon, num_ops)
    workspace = _solve_workspace(TD, n)
    local_data = Vector{eltype(data)}(undef, k)
    has_boundary = any(boundary_data.is_boundary)
    hermite_data = HermiteStencilData{TD}(has_boundary ? k : 0, length(first(data)), nmon)

    for eval_idx in eval_range
        neighbors = adjl[eval_idx]
        stype = has_boundary ?
            classify_stencil(boundary_data, eval_idx, neighbors, global_to_boundary) :
            InteriorStencil()

        if stype isa DirichletStencil
            # Identity row: weight 1 at slot 1, zero pads sharing the same index
            fill_dirichlet_column!(vals_list, idx, eval_idx, k, num_ops)
            continue
        end

        fill!(A_full, zero(TD))
        fill!(b, zero(TD))
        origin = _stencil_origin(eval_points[eval_idx], centered)
        eval_point = eval_points[eval_idx] - origin
        _gather_stencil!(local_data, data, neighbors, origin)

        ok = if stype isa InteriorStencil
            _try_stencil!(λ, A, b, ℒrbf, ℒmon, local_data, eval_point, basis, mon, k, check, workspace)
        else
            update_hermite_stencil_data!(
                hermite_data, data, neighbors, boundary_data.is_boundary,
                boundary_data.boundary_conditions, boundary_data.normals,
                global_to_boundary, eval_points[eval_idx],
            )
            foreach(x -> x .-= origin, hermite_data.data)
            _try_stencil!(λ, A, b, ℒrbf, ℒmon, hermite_data, eval_point, basis, mon, k, check, workspace)
        end
        ok || return StencilError(eval_idx, collect(Int, neighbors), nmon)

        fill_entries!(vals_list, idx, _weight_view(λ, k), eval_idx, neighbors, k, num_ops)
    end
    return nothing
end

function _try_stencil!(λ, A, b, ℒrbf, ℒmon, data, eval_point, basis, mon, k, check, workspace)
    try
        _build_stencil!(λ, A, b, ℒrbf, ℒmon, data, eval_point, basis, mon, k, workspace)
    catch err
        err isa SingularException || rethrow()
        return false
    end
    return _reproduces_polynomials!(check, λ, b, data, mon, k)
end

_stencil_origin(eval_point, centered::Bool) = centered ? eval_point : zero(eval_point)

function _gather_stencil!(local_data, data, neighbors, origin)
    @inbounds for l in eachindex(local_data)
        local_data[l] = data[neighbors[l]] - origin
    end
    return local_data
end

function _uniform_stencil_size(adjl)
    k = length(first(adjl))
    if any(neighbors -> length(neighbors) != k, adjl)
        throw(
            ArgumentError(
                "stencil-wise (ELL) weight storage requires a uniform stencil size; " *
                    "adjl contains stencils of differing lengths"
            )
        )
    end
    return k
end

# ============================================================================
# Helper Utilities
# ============================================================================

"""Write one stencil's weights into its ELL column"""
@inline function fill_entries!(
        vals_list, idx, weights, eval_idx::Int, neighbors, k::Int, num_ops::Int
    )
    return @inbounds for local_idx in 1:k
        idx[local_idx, eval_idx] = Int32(neighbors[local_idx])
        if num_ops == 1
            vals_list[1][local_idx, eval_idx] = weights[local_idx]
        else
            for op in 1:num_ops
                vals_list[op][local_idx, eval_idx] = weights[local_idx, op]
            end
        end
    end
end

"""
Fill a Dirichlet identity column: weight 1 at slot 1, zero pads elsewhere. All slots
carry the eval point's own index (in-bounds; Dirichlet stencils require
`eval_points === data`), so duplicate-combining `sparse` conversion collapses the column
to a single identity entry.
"""
@inline function fill_dirichlet_column!(vals_list, idx, eval_idx::Int, k::Int, num_ops::Int)
    @inbounds for local_idx in 1:k
        idx[local_idx, eval_idx] = Int32(eval_idx)
        for op in 1:num_ops
            vals_list[op][local_idx, eval_idx] = zero(eltype(vals_list[op]))
        end
    end
    return @inbounds for op in 1:num_ops
        vals_list[op][1, eval_idx] = one(eltype(vals_list[op]))
    end
end
