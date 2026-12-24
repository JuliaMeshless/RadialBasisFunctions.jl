"""
    AbstractOperator{N}

Abstract supertype for differential operators.

The parameter `N` is the tensor rank added to the output:
- `N=0`: rank-preserving (e.g., [`Partial`](@ref), [`Laplacian`](@ref RadialBasisFunctions.Laplacian), [`Directional`](@ref))
- `N=1`: adds one trailing dimension (e.g., [`Jacobian`](@ref))
- `N=2`: adds two trailing dimensions (e.g., [`Hessian`](@ref))

Subtypes must implement `(op::MyOp)(basis::AbstractBasis)` to return a callable applied to the basis.

All `AbstractOperator` subtypes are callable with data points to construct a [`RadialBasisOperator`](@ref):

```julia
op = Laplacian()(points)
op = (@operator ∇² + k² * f)(points; basis=PHS(5; poly_deg=3))
```
"""
abstract type AbstractOperator{N} end

(op::AbstractOperator)(data::AbstractVector; kw...) = RadialBasisOperator(op, data; kw...)

"""
    AbstractJacobianOperator{Dim,N} <: AbstractOperator{N}

Abstract supertype for operators whose action on a basis is the tuple of first
partial derivatives `(∂₁, …, ∂_Dim)`: [`Jacobian`](@ref), `Divergence`, `Curl`,
`StrainRate`, and `RotationRate`.
"""
abstract type AbstractJacobianOperator{Dim, N} <: AbstractOperator{N} end

function (op::AbstractJacobianOperator{Dim, N})(basis::AbstractBasis) where {Dim, N}
    return ntuple(dim -> ∂(basis, dim), Dim)
end

# Shared keyword-arguments docstring block for operator constructors
const KWARG_DOCS = """
- `basis`: RBF basis (default: `PHS(3; poly_deg=2)`)
- `eval_points`: Evaluation points (default: `data`)
- `k`: Stencil size (default: `autoselect_k(data, basis)`)
- `adjl`: Adjacency list (default: computed via `find_neighbors`)
- `hermite`: Optional NamedTuple for Hermite interpolation"""

"""
    struct RadialBasisOperator

Operator of data using a radial basis with potential monomial augmentation.
"""
struct RadialBasisOperator{L <: AbstractOperator, W, D, C, A, B <: AbstractRadialBasis, Dev, H <: Union{Nothing, NamedTuple}}
    ℒ::L
    weights::W
    data::D
    eval_points::C
    adjl::A
    basis::B
    device::Dev
    hermite::H
    valid_cache::Base.RefValue{Bool}
    function RadialBasisOperator(
            ℒ::L,
            weights::W,
            data::D,
            eval_points::C,
            adjl::A,
            basis::B,
            cache_status::Bool = false;
            device::Dev = CPU(),
            hermite::H = nothing,
        ) where {
            L <: AbstractOperator, W, D, C, A, B <: AbstractRadialBasis, Dev,
            H <: Union{Nothing, NamedTuple},
        }
        return new{L, W, D, C, A, B, Dev, H}(
            ℒ, weights, data, eval_points, adjl, basis, device, hermite, Ref(cache_status)
        )
    end
end

# Same points, stencils, basis and boundary data with a different symbolic operator or
# weights. Every derived operator goes through here so none of that state is dropped.
function _with_weights(op::RadialBasisOperator, weights; ℒ = op.ℒ, device = op.device)
    return RadialBasisOperator(
        ℒ, weights, op.data, op.eval_points, op.adjl, op.basis, is_cache_valid(op);
        device = device, hermite = op.hermite,
    )
end

# ============================================================================
# Unified RadialBasisOperator Constructor
# ============================================================================

"""
    RadialBasisOperator(ℒ, data; eval_points, basis, k, adjl, hermite, device)

Unified constructor with keyword arguments.

# Arguments
- `ℒ`: The operator type (e.g., `Laplacian()`, `Partial(1, 2)`)
- `data`: Vector of data points

# Keyword Arguments
$(KWARG_DOCS)
- `device`: KernelAbstractions backend for weight computation (default: auto-detected from `data` via `get_backend`)

The `hermite` NamedTuple has fields `is_boundary::AbstractVector{Bool}` (a `BitVector`
works), `bc::AbstractVector{<:BoundaryCondition}`, and
`normals::AbstractVector{<:AbstractVector}`.

# Examples
```julia
# Preferred: call operator directly with data points
op = Laplacian()(data)
op = Laplacian()(data; basis=PHS(5; poly_deg=3), k=40)
op = (@operator ∇² + k² * f)(data)

# Explicit constructor form
op = RadialBasisOperator(Laplacian(), data)

# With different evaluation points
op = Laplacian()(data; eval_points=eval_pts)

# With Hermite boundary conditions
op = RadialBasisOperator(Laplacian(), data;
    hermite=(is_boundary=is_bound, bc=boundary_conds, normals=normal_vecs))

# With explicit device
using KernelAbstractions
op = RadialBasisOperator(Laplacian(), data; device=CPU())
```
"""
function RadialBasisOperator(
        ℒ::AbstractOperator,
        data::AbstractVector;
        eval_points::AbstractVector = data,
        basis::AbstractRadialBasis = PHS(3; poly_deg = 2),
        k::Int = autoselect_k(data, basis),
        adjl = find_neighbors(data, eval_points, k),
        hermite::Union{Nothing, NamedTuple} = nothing,
        device = get_backend(data),
    )
    weights = if isnothing(hermite)
        _build_weights(ℒ, data, eval_points, adjl, basis; device = device)
    else
        _build_weights(
            ℒ,
            data,
            eval_points,
            adjl,
            basis,
            hermite.is_boundary,
            hermite.bc,
            hermite.normals;
            device = device,
        )
    end
    return RadialBasisOperator(
        ℒ, weights, data, eval_points, adjl, basis, true; device = device, hermite = hermite
    )
end

# ============================================================================
# Backward compatible positional constructors (delegate to unified constructor)
# ============================================================================

# Data + basis (positional)
function RadialBasisOperator(
        ℒ::AbstractOperator,
        data::AbstractVector,
        basis::AbstractRadialBasis;
        k::Int = autoselect_k(data, basis),
        adjl = find_neighbors(data, k),
        device = get_backend(data),
    )
    return RadialBasisOperator(ℒ, data; basis = basis, k = k, adjl = adjl, device = device)
end

dim(op::RadialBasisOperator) = length(first(op.data))

# caching
invalidate_cache!(op::RadialBasisOperator) = op.valid_cache[] = false
validate_cache!(op::RadialBasisOperator) = op.valid_cache[] = true
is_cache_valid(op::RadialBasisOperator) = op.valid_cache[]

"""
    function (op::RadialBasisOperator)(x)

Evaluate the operator at `x`.
"""
function (op::RadialBasisOperator)(x)
    !is_cache_valid(op) && update_weights!(op)
    return _eval_op(op, x)
end

"""
    function (op::RadialBasisOperator)(y, x)

Evaluate the operator at `x` in-place and store the result in `y`.
"""
function (op::RadialBasisOperator)(y, x)
    !is_cache_valid(op) && update_weights!(op)
    return _eval_op(op, y, x)
end

# ============================================================================
# Symmetric index helpers for rank-2 operators (Hessian)
# ============================================================================

# Number of unique entries in symmetric D×D matrix
_num_sym(D) = D * (D + 1) ÷ 2

# Recover D from number of unique entries: n = D*(D+1)/2 → D = (-1+√(1+8n))/2
_dim_from_sym(n) = (isqrt(1 + 8n) - 1) ÷ 2

# k-th (i,j) pair in upper-triangular row-major order
# D=2: k=1→(1,1), k=2→(1,2), k=3→(2,2)
# D=3: k=1→(1,1), k=2→(1,2), k=3→(1,3), k=4→(2,2), k=5→(2,3), k=6→(3,3)
@inline function _kth_sym_pair(k, D)
    count = 0
    for i in 1:D
        for j in i:D
            count += 1
            count == k && return (i, j)
        end
    end
    return
end

# ============================================================================
# Evaluation dispatches
# ============================================================================

# dispatches for evaluation
_eval_op(op::RadialBasisOperator, x) = op.weights * x
_eval_op(op::RadialBasisOperator, y, x) = mul!(y, op.weights, x)

# Allocating wrapper for rank-0 gradient-family operators (Divergence, Curl,
# StrainRate, RotationRate): allocate via per-operator _alloc_output, then
# delegate to the in-place method
function _eval_op(
        op::RadialBasisOperator{<:AbstractJacobianOperator{<:Any, 0}}, x::AbstractMatrix
    )
    T = promote_type(eltype(x), eltype(first(op.weights)))
    return _eval_op(op, _alloc_output(op.ℒ, x, T, length(op.eval_points)), x)
end

# Generic error for operators that require vector field (matrix) input
function _eval_op(op::RadialBasisOperator, x::AbstractVector)
    if requires_vector_input(op.ℒ)
        throw(
            ArgumentError(
                "$(print_op(op.ℒ)) requires a vector field (Matrix input, N×D), got a Vector. " *
                    "Each column should be a component of the vector field."
            )
        )
    end
    return op.weights * x
end

# Rank-1 operator weights: Scalar field input → Matrix output (N×D)
function _eval_op(
        op::RadialBasisOperator{<:AbstractOperator{1}}, x::AbstractVector
    )
    D = length(op.weights)
    N_eval = length(op.eval_points)
    T = promote_type(eltype(x), eltype(first(op.weights)))
    out = similar(x, T, N_eval, D)
    for d in 1:D
        mul!(view(out, :, d), op.weights[d], x)
    end
    return out
end

# Rank-1 operator weights: Vector field input (N×D_in) → 3-tensor output (N×D_in×D)
function _eval_op(
        op::RadialBasisOperator{<:AbstractOperator{1}}, x::AbstractMatrix
    )
    D = length(op.weights)
    N_eval = length(op.eval_points)
    D_in = size(x, 2)
    T = promote_type(eltype(x), eltype(first(op.weights)))
    out = similar(x, T, N_eval, D_in, D)
    for d_out in 1:D, d_in in 1:D_in
        mul!(view(out, :, d_in, d_out), op.weights[d_out], view(x, :, d_in))
    end
    return out
end

# Rank-1 operator weights: General tensor input → tensor output with extra dimension
function _eval_op(
        op::RadialBasisOperator{<:AbstractOperator{1}}, x::AbstractArray
    )
    D = length(op.weights)
    N_eval = length(op.eval_points)
    trailing_dims = size(x)[2:end]
    T = promote_type(eltype(x), eltype(first(op.weights)))
    out = similar(x, T, N_eval, trailing_dims..., D)
    for idx in CartesianIndices(trailing_dims), d in 1:D
        mul!(view(out, :, idx, d), op.weights[d], view(x, :, idx))
    end
    return out
end

# In-place: Scalar field → Matrix
function _eval_op(
        op::RadialBasisOperator{<:AbstractOperator{1}}, y::AbstractMatrix, x::AbstractVector
    )
    D = length(op.weights)
    for d in 1:D
        mul!(view(y, :, d), op.weights[d], x)
    end
    return y
end

# In-place: Vector field → 3-tensor
function _eval_op(
        op::RadialBasisOperator{<:AbstractOperator{1}},
        y::AbstractArray{<:Any, 3},
        x::AbstractMatrix,
    )
    D = length(op.weights)
    D_in = size(x, 2)
    for d_out in 1:D, d_in in 1:D_in
        mul!(view(y, :, d_in, d_out), op.weights[d_out], view(x, :, d_in))
    end
    return y
end

# ============================================================================
# Rank-2 operator evaluation (e.g., Hessian)
# Weights: NTuple{D*(D+1)/2, StencilWeights} — upper-triangular entries only
# Symmetric (j,i) entries filled via copyto! (O(N) vs O(nnz) for duplicate mul!)
# ============================================================================

# Rank-2 operator: Scalar field input → 3-tensor output (N_eval × D × D)
function _eval_op(
        op::RadialBasisOperator{<:AbstractOperator{2}}, x::AbstractVector
    )
    n_unique = length(op.weights)
    D = _dim_from_sym(n_unique)
    N_eval = length(op.eval_points)
    T = promote_type(eltype(x), eltype(first(op.weights)))
    out = similar(x, T, N_eval, D, D)
    for k in 1:n_unique
        i, j = _kth_sym_pair(k, D)
        mul!(view(out, :, i, j), op.weights[k], x)
        if i != j
            copyto!(view(out, :, j, i), view(out, :, i, j))
        end
    end
    return out
end

# Rank-2 operator: Vector field input (N × D_in) → 4-tensor output (N_eval × D_in × D × D)
function _eval_op(
        op::RadialBasisOperator{<:AbstractOperator{2}}, x::AbstractMatrix
    )
    n_unique = length(op.weights)
    D = _dim_from_sym(n_unique)
    N_eval = length(op.eval_points)
    D_in = size(x, 2)
    T = promote_type(eltype(x), eltype(first(op.weights)))
    out = similar(x, T, N_eval, D_in, D, D)
    for k in 1:n_unique, d_in in 1:D_in
        i, j = _kth_sym_pair(k, D)
        mul!(view(out, :, d_in, i, j), op.weights[k], view(x, :, d_in))
        if i != j
            copyto!(view(out, :, d_in, j, i), view(out, :, d_in, i, j))
        end
    end
    return out
end

# Rank-2 operator: General tensor input → tensor output with 2 extra dimensions
function _eval_op(
        op::RadialBasisOperator{<:AbstractOperator{2}}, x::AbstractArray
    )
    n_unique = length(op.weights)
    D = _dim_from_sym(n_unique)
    N_eval = length(op.eval_points)
    trailing_dims = size(x)[2:end]
    T = promote_type(eltype(x), eltype(first(op.weights)))
    out = similar(x, T, N_eval, trailing_dims..., D, D)
    for idx in CartesianIndices(trailing_dims), k in 1:n_unique
        i, j = _kth_sym_pair(k, D)
        mul!(view(out, :, idx, i, j), op.weights[k], view(x, :, idx))
        if i != j
            copyto!(view(out, :, idx, j, i), view(out, :, idx, i, j))
        end
    end
    return out
end

# In-place: Scalar field → 3-tensor
function _eval_op(
        op::RadialBasisOperator{<:AbstractOperator{2}},
        y::AbstractArray{<:Any, 3},
        x::AbstractVector,
    )
    n_unique = length(op.weights)
    D = _dim_from_sym(n_unique)
    for k in 1:n_unique
        i, j = _kth_sym_pair(k, D)
        mul!(view(y, :, i, j), op.weights[k], x)
        if i != j
            copyto!(view(y, :, j, i), view(y, :, i, j))
        end
    end
    return y
end

# In-place: Vector field → 4-tensor
function _eval_op(
        op::RadialBasisOperator{<:AbstractOperator{2}},
        y::AbstractArray{<:Any, 4},
        x::AbstractMatrix,
    )
    n_unique = length(op.weights)
    D = _dim_from_sym(n_unique)
    D_in = size(x, 2)
    for k in 1:n_unique, d_in in 1:D_in
        i, j = _kth_sym_pair(k, D)
        mul!(view(y, :, d_in, i, j), op.weights[k], view(x, :, d_in))
        if i != j
            copyto!(view(y, :, d_in, j, i), view(y, :, d_in, i, j))
        end
    end
    return y
end

# ============================================================================
# LinearAlgebra.mul! interface
# ============================================================================

"""
    LinearAlgebra.mul!(y, op::RadialBasisOperator, x)
    LinearAlgebra.mul!(y, op::RadialBasisOperator, x, α, β)

Standard linear algebra interface for operator application: `y = op * x` or `y = α * op * x + β * y`.

This makes `RadialBasisOperator` composable with iterative solvers (Krylov.jl),
LinearMaps.jl, and any generic Julia code expecting a `mul!`-compatible linear map.

Only defined for rank-0 operators with scalar (non-tuple) weights, since `mul!` expects
a single linear map `y = A * x`.
"""
function LinearAlgebra.mul!(
        y, op::RadialBasisOperator{<:AbstractOperator{0}}, x
    )
    !is_cache_valid(op) && update_weights!(op)
    return _eval_op(op, y, x)
end

function LinearAlgebra.mul!(
        y, op::RadialBasisOperator{<:AbstractOperator{0}}, x,
        α::Number, β::Number,
    )
    !is_cache_valid(op) && update_weights!(op)
    return mul!(y, op.weights, x, α, β)
end

"""
    Base.size(op::RadialBasisOperator{<:AbstractOperator{0}})

Return the dimensions `(m, n)` of the operator's weight matrix.
Only defined for rank-0 operators with scalar weights.
"""
Base.size(op::RadialBasisOperator{<:AbstractOperator{0}}) = size(op.weights)

"""
    Base.eltype(op::RadialBasisOperator)

Return the element type of the operator's weight matrix.
"""
Base.eltype(op::RadialBasisOperator) = eltype(op.weights)

"""
    weights(op::RadialBasisOperator)

Return the stencil weights of `op` — a [`StencilWeights`](@ref) (dense stencil-wise ELL
storage) for scalar-valued (rank-0) operators, or a tuple of `StencilWeights` for
gradient-family operators. Rebuilds the weights first if the cache is stale.

This is the supported accessor over reaching into the `weights` field directly. For a
`SparseMatrixCSC` (global system assembly, external sparse libraries), use `sparse(op)`.
"""
function weights(op::RadialBasisOperator)
    !is_cache_valid(op) && update_weights!(op)
    return op.weights
end

"""
    sparse(op::RadialBasisOperator)
    SparseMatrixCSC(op::RadialBasisOperator)

Convert the operator's weights to a `SparseMatrixCSC` — or a tuple of them for
gradient-family operators — for global PDE system assembly or interop with sparse linear
algebra libraries. Rebuilds the weights first if the cache is stale.
"""
function SparseArrays.sparse(op::RadialBasisOperator)
    !is_cache_valid(op) && update_weights!(op)
    return _to_sparse(op.weights)
end

# The constructor alias is restricted to scalar-weight operators so that
# typeof(SparseMatrixCSC(op)) <: SparseMatrixCSC always holds; tuple-weight operators
# convert via sparse(op), which returns an NTuple of sparse matrices.
SparseArrays.SparseMatrixCSC(op::RadialBasisOperator{<:AbstractOperator, <:AbstractMatrix}) =
    sparse(op)

function SparseArrays.SparseMatrixCSC(op::RadialBasisOperator{<:AbstractOperator, <:Tuple})
    throw(
        ArgumentError(
            "multi-component operators hold a tuple of weight matrices; use sparse(op) " *
                "to get an NTuple of SparseMatrixCSC"
        )
    )
end

_to_sparse(w::AbstractMatrix) = sparse(w)
_to_sparse(w::Tuple) = map(_to_sparse, w)

# LinearAlgebra methods - divergence (dot with gradient operator)
function LinearAlgebra.:⋅(
        op::RadialBasisOperator{<:AbstractOperator{1}}, x::AbstractVector
    )
    !is_cache_valid(op) && update_weights!(op)
    result = op(x)  # Now Matrix (N×D)
    return vec(sum(result; dims = 2))  # Sum across derivative dimension → Vector (N,)
end

"""
    update_weights!(op::RadialBasisOperator)

Rebuild the stencil weights of `op` from its current `data`, `eval_points` and boundary
conditions, then mark the weight cache as valid. For `StencilWeights` storage this is a pure in-place write of
the value matrix — no sparse reassembly.
"""
function update_weights!(op::RadialBasisOperator)
    op.weights .= _build_weights(op.ℒ, op)
    validate_cache!(op)
    return nothing
end

function update_weights!(op::RadialBasisOperator{<:AbstractOperator, <:Tuple})
    new_weights = _build_weights(op.ℒ, op)
    for i in eachindex(op.weights)
        op.weights[i] .= new_weights[i]
    end
    validate_cache!(op)
    return nothing
end

function update_weights!(op::RadialBasisOperator{<:AbstractOperator, <:StencilWeights})
    copyto!(op.weights, _build_weights(op.ℒ, op))
    validate_cache!(op)
    return nothing
end

function update_weights!(
        op::RadialBasisOperator{<:AbstractOperator, <:NTuple{N, <:StencilWeights}}
    ) where {N}
    new_weights = _build_weights(op.ℒ, op)
    for i in 1:N
        copyto!(op.weights[i], new_weights[i])
    end
    validate_cache!(op)
    return nothing
end

# ============================================================================
# Adapt.jl support (GPU array conversion)
# ============================================================================

# The stored device is refreshed from the adapted weights so evaluation dispatches to the
# backend the weights actually live on after e.g. `cu(op)`.
function Adapt.adapt_structure(to, op::RadialBasisOperator)
    adapted_weights = Adapt.adapt(to, op.weights)
    return _with_weights(op, adapted_weights; device = get_backend(adapted_weights))
end

# StencilWeights operators apply the orientation policy at this boundary: reslice on
# host to the destination backend's preferred slice height (C = 32 coalesced on GPU
# backends, C = 1 on CPU), then upload. The reslice remaps the transpose map preserving
# sequence order, so device adjoints keep the CPU summation order.
function Adapt.adapt_structure(
        to, op::RadialBasisOperator{<:AbstractOperator, <:StencilWeights}
    )
    adapted_weights = StencilWeights(_adapt_preferring_layout(to, op.weights.ell))
    return _with_weights(op, adapted_weights; device = get_backend(adapted_weights))
end

function Adapt.adapt_structure(to, op::RadialBasisOperator{<:AbstractOperator, <:Tuple})
    adapted_weights = map(w -> Adapt.adapt(to, w), op.weights)
    return _with_weights(op, adapted_weights; device = get_backend(first(adapted_weights)))
end

# StencilWeights tuples reslice to the destination's preferred orientation and adapt
# the shared structure (idx matrix + transpose map) ONCE — the naive per-component map
# would upload D copies of identical index data to the device.
function Adapt.adapt_structure(
        to, op::RadialBasisOperator{<:AbstractOperator, <:NTuple{N, <:StencilWeights}}
    ) where {N}
    ells = _adapt_family_preferring_layout(to, map(w -> w.ell, op.weights))
    adapted_weights = map(StencilWeights, ells)
    return _with_weights(op, adapted_weights; device = get_backend(first(adapted_weights)))
end

# pretty printing
function _format_traits(ℒ::AbstractOperator)
    traits = String[]
    requires_vector_input(ℒ) && push!(traits, "vector-field input")
    is_self_adjoint(ℒ) && push!(traits, "self-adjoint")
    is_symmetric(ℒ) && push!(traits, "symmetric")
    is_antisymmetric(ℒ) && push!(traits, "antisymmetric")
    return join(traits, ", ")
end

function Base.show(io::IO, op::RadialBasisOperator)
    println(io, "RadialBasisOperator")
    println(io, "├─Operator: " * print_op(op.ℒ))
    traits_str = _format_traits(op.ℒ)
    if !isempty(traits_str)
        println(io, "├─Properties: ", traits_str)
    end
    println(io, "├─Data type: ", eltype(op.data))
    println(io, "├─Number of points: ", length(op.data))
    println(io, "├─Stencil size: ", length(first(op.adjl)))
    if !(op.device isa CPU)
        println(io, "├─Device: ", op.device)
    end
    return println(
        io,
        "└─Basis: ",
        print_basis(op.basis),
        " with degree $(op.basis.poly_deg) polynomial augmentation",
    )
end
