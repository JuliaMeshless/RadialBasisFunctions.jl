using SafeTestsets

@safetestset "Basis - General" begin
    include("basis/basis.jl")
end

@safetestset "Polyharmonic Splines" begin
    include("basis/polyharmonic_spline.jl")
end

@safetestset "Gaussian" begin
    include("basis/gaussian.jl")
end

@safetestset "Inverse Multiquadric" begin
    include("basis/inverse_multiquadric.jl")
end

@safetestset "Monomial" begin
    include("basis/monomial.jl")
end

@safetestset "Utilities" begin
    include("utils.jl")
end

@safetestset "EllSparse - Construction" begin
    include("ellsparse/construction.jl")
end

@safetestset "EllSparse - Transpose Map Parity" begin
    include("ellsparse/transpose_parity.jl")
end

@safetestset "EllSparse - Forward Apply" begin
    include("ellsparse/mul.jl")
end

@safetestset "EllSparse - Adjoint Apply" begin
    include("ellsparse/adjoint.jl")
end

@safetestset "EllSparse - Structure Sharing" begin
    include("ellsparse/structure_sharing.jl")
end

@safetestset "EllSparse - Conversions and Algebra" begin
    include("ellsparse/conversions_algebra.jl")
end

@safetestset "EllSparse - Reslice" begin
    include("ellsparse/reslice.jl")
end

@safetestset "Stencil Weights" begin
    include("operators/stencil_weights.jl")
end

@safetestset "Operators" begin
    include("operators/operators.jl")
end

@safetestset "Weights Against a Reference Solve" begin
    include("operators/reference_weights.jl")
end

@safetestset "Partial Derivatives" begin
    include("operators/partial.jl")
end

@safetestset "Gradient" begin
    include("operators/gradient.jl")
end

@safetestset "Jacobian" begin
    include("operators/jacobian.jl")
end

@safetestset "Directional Derivative" begin
    include("operators/directional.jl")
end

@safetestset "Laplacian" begin
    include("operators/laplacian.jl")
end

@safetestset "Mixed Partial" begin
    include("operators/mixed_partial.jl")
end

@safetestset "Hessian" begin
    include("operators/hessian.jl")
end

@safetestset "Normal Derivative" begin
    include("operators/normal_derivative.jl")
end

@safetestset "Divergence" begin
    include("operators/divergence.jl")
end

@safetestset "Curl" begin
    include("operators/curl.jl")
end

@safetestset "Strain Rate" begin
    include("operators/strain_rate.jl")
end

@safetestset "Rotation Rate" begin
    include("operators/rotation_rate.jl")
end

@safetestset "Stencil Validation" begin
    include("solve/validation.jl")
end

@safetestset "Custom" begin
    include("operators/custom.jl")
end

@safetestset "Interpolation" begin
    include("operators/interpolation.jl")
end

@safetestset "Regridding" begin
    include("operators/regrid.jl")
end

@safetestset "Virtual" begin
    include("operators/virtual.jl")
end

@safetestset "Operator Algebra" begin
    include("operators/operator_algebra.jl")
end

@safetestset "API Consistency" begin
    include("operators/api.jl")
end

@safetestset "Operator Traits" begin
    include("operators/operator_traits.jl")
end

@safetestset "Device Kwarg" begin
    include("operators/device_kwarg.jl")
end

@safetestset "Monomial Operators" begin
    include("operators/monomial.jl")
end

@safetestset "Stencil" begin
    include("solve.jl")
end

@safetestset "Applied Operator Second Derivatives" begin
    include("solve/operator_second_derivatives.jl")
end

@safetestset "Boundary Types" begin
    include("boundary_types.jl")
end

@safetestset "Hermite Interpolation" begin
    include("hermite.jl")
end

@safetestset "Hermite - Convergence and Boundary Rows" begin
    include("hermite_convergence.jl")
end

@safetestset "Solve Tests" begin
    include("solve/collocation_matrix.jl")
    include("solve/rhs_vector.jl")
    include("solve/hermite_stencil.jl")
    include("solve/ell_allocation.jl")
end

@safetestset "Solve Integration Tests" begin
    include("test_utils.jl")
    include("solve/integration/solve_utils_integration.jl")
    include("solve/integration/hermite_test_utils.jl")
    include("solve/integration/laplacian_end_to_end.jl")
    include("solve/integration/gradient_end_to_end.jl")
    include("solve/integration/partial_x_end_to_end.jl")
    include("solve/integration/partial_y_end_to_end.jl")
end

@safetestset "Float32 Support" begin
    include("float32.jl")
end

if Base.find_package("LuxCore") !== nothing
    @safetestset "Lux RBFLayer" begin
        include("extensions/lux_ext.jl")
    end
end

if Base.find_package("DifferentiationInterface") !== nothing
    @safetestset "Autodiff via DifferentiationInterface" begin
        include("extensions/autodiff_di.jl")
    end
end

if Base.find_package("Enzyme") !== nothing
    @safetestset "Enzyme Extension" begin
        include("extensions/enzyme_ext.jl")
    end
end
