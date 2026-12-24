"""
    Regrid

Operator for interpolating from one set of points to another.
"""
struct Regrid <: AbstractOperator{0} end
(::Regrid)(basis::AbstractBasis) = basis

# Primary interface using unified keyword constructor
"""
    regrid(data, eval_points; basis=PHS(3; poly_deg=2), k, adjl)

Build a `RadialBasisOperator` for interpolating from `data` points to `eval_points`.

# Arguments
- `data`: Source data points
- `eval_points`: Target evaluation points

# Keyword Arguments
- `basis`: RBF basis (default: `PHS(3; poly_deg=2)`)
- `k`: Stencil size (default: `autoselect_k(data, basis)`)
- `adjl`: Adjacency list (default: computed via `find_neighbors`)

# Examples
```julia
# Interpolate from coarse grid to fine grid
coarse = rand(SVector{2,Float64}, 100)
fine = rand(SVector{2,Float64}, 1000)
op = regrid(coarse, fine)

# Apply to field values
u_coarse = sin.(getindex.(coarse, 1))
u_fine = op(u_coarse)
```

See also: [`Interpolator`](@ref)
"""
function regrid(data::AbstractVector, eval_points::AbstractVector; kw...)
    return RadialBasisOperator(Regrid(), data; eval_points = eval_points, kw...)
end

# Positional basis
function regrid(
        data::AbstractVector, eval_points::AbstractVector, basis::AbstractRadialBasis; kw...
    )
    return RadialBasisOperator(Regrid(), data; eval_points = eval_points, basis = basis, kw...)
end

# pretty printing
print_op(::Regrid) = "regrid"

# A matrix of coordinates is the likeliest mistake, and a bare MethodError does not say what
# to do about it
for f in (
        :laplacian, :partial, :mixed_partial, :gradient, :jacobian, :hessian, :directional,
        :normal_derivative, :divergence, :curl, :strain_rate, :rotation_rate, :regrid,
        :custom, :find_neighbors, :Interpolator,
    )
    @eval $f(points::AbstractMatrix, args...; kw...) = _throw_matrix_points(points)
end
(::AbstractOperator)(points::AbstractMatrix; kw...) = _throw_matrix_points(points)

function _throw_matrix_points(points::AbstractMatrix)
    throw(
        ArgumentError(
            "points must be a vector of static vectors, not a $(join(size(points), "×")) " *
                "matrix. Convert with `SVector{D}.(eachrow(X))` if each row is a point, or " *
                "`SVector{D}.(eachcol(X))` if each column is."
        )
    )
end
