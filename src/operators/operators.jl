"""
    AbstractOperator{N}

Abstract supertype for differential operators.

The parameter `N` says how evaluation turns weights into output:
- `N=0`: one weight matrix applied to each column of the field (e.g., [`Partial`](@ref),
  [`Laplacian`](@ref RadialBasisFunctions.Laplacian), [`Directional`](@ref)), or a contraction the
  operator defines itself ([`Divergence`](@ref), [`Curl`](@ref), [`StrainRate`](@ref),
  [`RotationRate`](@ref))
- `N=1`: one weight matrix per dimension, adding a trailing dimension (e.g., [`Jacobian`](@ref))
- `N=2`: one per symmetric pair, adding two trailing dimensions (e.g., [`Hessian`](@ref))

Subtypes must implement `(op::MyOp)(basis::AbstractBasis)`, returning the action on `basis`.
The `::AbstractBasis` annotation is required: without it the method is ambiguous with the
call on data points below. Optional methods are `print_op(op)`, the name shown when a built
operator is displayed, and [`derivative_order`](@ref).

All `AbstractOperator` subtypes are callable with data points to construct a [`RadialBasisOperator`](@ref):

```julia
op = Laplacian()(points)
op = (@operator ∇² + k² * f)(points; basis=PHS(5; poly_deg=3))
```
"""
abstract type AbstractOperator{N} end

"""
    print_op(op::AbstractOperator) -> String

Name shown for `op` when a built operator is displayed. Defaults to the type name.
"""
print_op(op::AbstractOperator) = string(nameof(typeof(op)))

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
        k::Union{Nothing, Integer} = nothing,
        adjl::Union{Nothing, AbstractVector} = nothing,
        hermite::Union{Nothing, NamedTuple} = nothing,
        device = get_backend(data),
    )
    _check_operator_dim(ℒ, _get_vector_dim(data))
    if isnothing(adjl)
        adjl = find_neighbors(data, eval_points, something(k, autoselect_k(data, basis)))
    elseif !isnothing(k) && k != length(first(adjl))
        throw(
            ArgumentError(
                "k = $k disagrees with adjl, whose stencils have $(length(first(adjl))) points; " *
                    "pass one or the other"
            )
        )
    end
    weights = if isnothing(hermite)
        _build_weights(ℒ, data, eval_points, adjl, basis; device = device)
    else
        hermite = _hermite_fields(hermite)
        _build_weights(ℒ, data, eval_points, adjl, basis, hermite...; device = device)
    end
    return RadialBasisOperator(
        ℒ, weights, data, eval_points, adjl, basis, true; device = device, hermite = hermite
    )
end

function RadialBasisOperator(
        ℒ::AbstractOperator, data::AbstractVector, basis::AbstractRadialBasis; kw...
    )
    return RadialBasisOperator(ℒ, data; basis = basis, kw...)
end

function _hermite_fields(hermite::NamedTuple)
    fields = (:is_boundary, :bc, :normals)
    issubset(fields, keys(hermite)) || throw(
        ArgumentError("`hermite` needs the fields $fields; got $(keys(hermite))")
    )
    return NamedTuple{fields}(hermite)
end

dim(op::RadialBasisOperator) = length(first(op.data))

# caching
"""
    invalidate_cache!(op::RadialBasisOperator)

Mark the weights stale, so the next use rebuilds them. Call it after moving `op.data` or
`op.eval_points` in place. See also [`update_weights!`](@ref).
"""
invalidate_cache!(op::RadialBasisOperator) = op.valid_cache[] = false
validate_cache!(op::RadialBasisOperator) = op.valid_cache[] = true
"""
    is_cache_valid(op::RadialBasisOperator)

Whether the stored weights are current, i.e. not marked stale by
`RadialBasisFunctions.invalidate_cache!`. Mutated points are not detected.
"""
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

function _eval_op(op::RadialBasisOperator, x)
    if x isa AbstractVector && requires_vector_input(op.ℒ)
        throw(
            ArgumentError(
                "$(print_op(op.ℒ)) requires a vector field (Matrix input, N×D), got a Vector. " *
                    "Each column should be a component of the vector field."
            )
        )
    end
    return op.weights * x
end
_eval_op(op::RadialBasisOperator, y, x) = mul!(y, op.weights, x)

# Rank-0 gradient-family operators (Divergence, Curl, StrainRate, RotationRate) allocate
# through per-operator _alloc_output and define the contraction in their in-place method
function _eval_op(
        op::RadialBasisOperator{<:AbstractJacobianOperator{<:Any, 0}}, x::AbstractMatrix
    )
    T = promote_type(eltype(x), eltype(op))
    return _eval_op(op, _alloc_output(op.ℒ, x, T, length(op.eval_points)), x)
end

function _check_vector_field(op::RadialBasisOperator, x::AbstractMatrix)
    D = length(op.weights)
    size(x, 2) == D || throw(
        DimensionMismatch(
            "$(print_op(op.ℒ)) on $(D)D points needs a field with $D columns, one per " *
                "component; got $(size(x, 2))"
        )
    )
    return nothing
end

function _check_output_size(op::RadialBasisOperator, y, expected::Dims)
    size(y) == expected || throw(
        DimensionMismatch("$(print_op(op.ℒ)) writes an output of size $expected; got $(size(y))")
    )
    return nothing
end

# Rank-1 operators: input (N, dims...) → output (N_eval, dims..., D)
_output_size(op::RadialBasisOperator{<:AbstractOperator{1}}, x) =
    (length(op.eval_points), Base.tail(size(x))..., length(op.weights))

# Rank-2 operators: input (N, dims...) → output (N_eval, dims..., D, D). Only the upper
# triangle has weights; the symmetric entries are copied, which is O(N) instead of O(Nk).
function _output_size(op::RadialBasisOperator{<:AbstractOperator{2}}, x)
    D = _dim_from_sym(length(op.weights))
    return (length(op.eval_points), Base.tail(size(x))..., D, D)
end

const TensorRankOperator = Union{AbstractOperator{1}, AbstractOperator{2}}

function _eval_op(op::RadialBasisOperator{<:TensorRankOperator}, x::AbstractArray)
    T = promote_type(eltype(x), eltype(op))
    return _eval_op(op, similar(x, T, _output_size(op, x)), x)
end

function _eval_op(
        op::RadialBasisOperator{<:AbstractOperator{1}}, y::AbstractArray, x::AbstractArray
    )
    _check_output_size(op, y, _output_size(op, x))
    for idx in CartesianIndices(Base.tail(size(x))), d in eachindex(op.weights)
        mul!(view(y, :, idx, d), op.weights[d], view(x, :, idx))
    end
    return y
end

function _eval_op(
        op::RadialBasisOperator{<:AbstractOperator{2}}, y::AbstractArray, x::AbstractArray
    )
    _check_output_size(op, y, _output_size(op, x))
    D = size(y, ndims(y))
    for idx in CartesianIndices(Base.tail(size(x))), k in eachindex(op.weights)
        i, j = _kth_sym_pair(k, D)
        mul!(view(y, :, idx, i, j), op.weights[k], view(x, :, idx))
        i == j || copyto!(view(y, :, idx, j, i), view(y, :, idx, i, j))
    end
    return y
end

# ============================================================================
# LinearAlgebra.mul! interface
# ============================================================================

# Operators backed by one matrix, i.e. those that are a linear map from data values to
# evaluation-point values
const MatrixOperator = RadialBasisOperator{<:AbstractOperator, <:AbstractMatrix}

"""
    op * x
    LinearAlgebra.mul!(y, op::RadialBasisOperator, x)
    LinearAlgebra.mul!(y, op::RadialBasisOperator, x, α, β)

Apply the operator, the same as `op(x)` and `op(y, x)`. The five-argument form computes
`y = α * op * x + β * y`.

Operators backed by a single weight matrix also have `size`, `adjoint` and `transpose`, the
interface iterative solvers and LinearMaps.jl expect. Operators with one matrix per
component, such as [`gradient`](@ref) and [`divergence`](@ref), are not a single matrix and
support only the first two forms.
"""
LinearAlgebra.mul!(y, op::RadialBasisOperator, x) = op(y, x)
LinearAlgebra.mul!(y, op::MatrixOperator, x, α::Number, β::Number) =
    mul!(y, weights(op), x, α, β)
Base.:*(op::RadialBasisOperator, x::AbstractArray) = op(x)

Base.size(op::MatrixOperator) = size(op.weights)
Base.size(op::MatrixOperator, d::Integer) = size(op.weights, d)
Base.adjoint(op::MatrixOperator) = adjoint(weights(op))
Base.transpose(op::MatrixOperator) = transpose(weights(op))

"""
    Base.eltype(op::RadialBasisOperator)

Element type of the operator's weights.
"""
Base.eltype(op::RadialBasisOperator) = eltype(op.weights)
Base.eltype(op::RadialBasisOperator{<:AbstractOperator, <:Tuple}) = eltype(first(op.weights))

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

"""
    gradient(points) ⋅ u

Divergence ∑ᵢ ∂uᵢ/∂xᵢ of a vector field `u` (N×D) from an already built gradient operator.
See [`divergence`](@ref) for a dedicated operator.
"""
function LinearAlgebra.dot(op::RadialBasisOperator{<:AbstractOperator{1}}, u::AbstractMatrix)
    _check_vector_field(op, u)
    return mapreduce((W, uᵢ) -> W * uᵢ, +, weights(op), eachcol(u))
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
