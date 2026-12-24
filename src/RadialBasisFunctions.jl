module RadialBasisFunctions

using Adapt
using Combinatorics
using Distances
using KernelAbstractions
using LinearAlgebra
using NearestNeighbors
using SparseArrays
using StaticArraysCore
using SymRCM

include("basis/basis.jl")
export AbstractBasis, AbstractRadialBasis
export AbstractPHS, PHS, PHS1, PHS3, PHS5, PHS7
export IMQ
export Gaussian
export MonomialBasis
export degree, dim

include("utils.jl")
export find_neighbors, autoselect_k, reorder_points!

# Generic SELL-C/ELL sparse storage (self-contained; seed of a future standalone
# package — no re-exports, use as RadialBasisFunctions.EllSparse)
include("ellsparse/EllSparse.jl")

include("stencil_weights.jl")
export StencilWeights

include("solve/types.jl")
export BoundaryCondition
export is_dirichlet, is_neumann, is_robin

include("solve/assembly.jl")
include("solve/validation.jl")
export StencilError
include("solve/execution.jl")
include("solve/api.jl")

# Backward pass support for AD (used by the Enzyme extension)
include("solve/backward_cache.jl")
include("solve/operator_second_derivatives.jl")
include("solve/shape_parameter_derivatives.jl")
include("solve/backward.jl")
include("solve/forward_cache.jl")

include("operators/operators.jl")
export RadialBasisOperator, AbstractOperator
export update_weights!, is_cache_valid, weights

include("operators/custom.jl")
export Custom, custom

include("operators/partial.jl")
export Partial, partial

include("operators/mixed_partial.jl")
export MixedPartial, mixed_partial

include("operators/laplacian.jl")
export Laplacian, laplacian

include("operators/jacobian.jl")
export Jacobian, jacobian

include("operators/hessian.jl")
export Hessian, hessian

include("operators/gradient.jl")
export gradient

include("operators/directional.jl")
export Directional, directional

include("operators/normal_derivative.jl")
export normal_derivative

include("operators/divergence.jl")
export Divergence, divergence

include("operators/curl.jl")
export Curl, curl

include("operators/strain_rate.jl")
export StrainRate, strain_rate

include("operators/rotation_rate.jl")
export RotationRate, rotation_rate

include("operators/virtual.jl")
export VirtualPartial, ∂virtual

include("operators/monomial/monomial.jl")

include("operators/operator_algebra.jl")
include("operators/operator_macro.jl")
export Identity, ScaledOperator, SumOperator, @operator

# Shared AD utilities (depends on Partial/Laplacian types defined above)
include("solve/ad_shared.jl")

include("interpolation.jl")
include("interpolation_backward.jl")
export Interpolator

include("operators/regridding.jl")
export Regrid, regrid

include("operators/operator_traits.jl")
export output_rank, requires_vector_input, is_symmetric, is_antisymmetric
export is_self_adjoint, derivative_order

include("rbf_layer.jl")
export RBFLayer

function __init__()
    Base.Experimental.register_error_hint(_rbf_layer_hint, MethodError)
    return nothing
end

# Supported API that is not exported: Dirichlet, Neumann and Robin because downstream
# physics packages export their own, the rest because the names are generic or only needed
# to extend the package
@static if VERSION >= v"1.11"
    eval(
        Expr(
            :public, :Dirichlet, :Neumann, :Robin, :EllSparse, :invalidate_cache!,
            :print_op, :print_basis, :∂, :∇, :∂², :∇², :H, :∂mixed,
        )
    )
end

# Some consts and aliases
const Δ = ∇² # some people like this notation for the Laplacian
# max guards Float16, where T(1e-16) underflows to zero
@inline avoid_inf(::Type{T}) where {T <: AbstractFloat} = max(T(1.0e-16), floatmin(T))
@inline avoid_inf(x::AbstractFloat) = avoid_inf(typeof(x))
# non-AbstractFloat Reals (e.g. ForwardDiff.Dual) get a promoted constant with zero partials
@inline avoid_inf(x::Real) = oftype(float(x), 1.0e-16)

using PrecompileTools
@setup_workload begin
    f(x) = 1 + sin(4 * x[1]) + cos(3 * x[1]) + sin(2 * x[2])
    x = rand(SVector{2, Float64}, 100)
    z = f.(x)
    @compile_workload begin
        # basis functions
        basis_funcs = [
            IMQ(1),
            Gaussian(1),
            PHS(1; poly_deg = 0),
            PHS(3; poly_deg = 0),
            PHS(5; poly_deg = 1),
            PHS(7; poly_deg = 2),
        ]

        for b in basis_funcs
            # partial
            ∂ = partial(x, 1, 1, b)
            ∂x = ∂(z)

            # gradient
            ∇ = gradient(x, b)
            ∇z = ∇(z)

            # laplacian
            ∇² = laplacian(x, b)
            ∇²z = ∇²(z)

            # interpolation
            interp = Interpolator(x, z, b)
            zz = interp(rand(SVector{2, Float64}, 2))
        end
    end
end

end # module
