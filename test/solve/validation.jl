using RadialBasisFunctions
import RadialBasisFunctions as RBF
using StaticArraysCore
using Random: MersenneTwister
using Test

rng = MersenneTwister(42)
quadratic(p) = sum(abs2, p)

@testset "too few points for the polynomial throws, never returns numbers" begin
    # Roundoff hides the singularity here, so the solver alone cannot be relied on
    for _ in 1:20
        few = rand(rng, SVector{2, Float64}, 5)
        @test_throws ArgumentError laplacian(few)
        @test_throws ArgumentError Interpolator(few, quadratic.(few))
    end
    x = rand(rng, SVector{2, Float64}, 100)
    @test_throws "k ≥ 15" laplacian(x; basis = PHS(3; poly_deg = 4), k = 12)
end

@testset "degenerate stencils throw StencilError" begin
    # Off-axis line: no pivot is exactly zero
    line = [SVector(t, 0.37t + 0.1) for t in range(0, 1; length = 30)]
    @test_throws StencilError laplacian(line)

    for _ in 1:20
        y = rand(rng, SVector{2, Float64}, 100)
        y[2] = y[1] + SVector(1.0e-15, 0.0)
        @test_throws StencilError laplacian(y)
    end
    x = rand(rng, SVector{2, Float64}, 200)
    x[2] = x[1]
    err = try
        laplacian(x)
    catch e
        e
    end
    @test err isa StencilError
    @test 1 in err.neighbors && 2 in err.neighbors
    @test occursin("evaluation point $(err.eval_idx)", sprint(showerror, err))

    @test_throws ArgumentError Interpolator([x[1:20]; x[3:3]], rand(rng, 21))
end

@testset "accuracy does not depend on distance from the origin" begin
    x = rand(rng, SVector{2, Float64}, 400)
    for offset in (0.0, 1.0e4, 5.0e6)
        shifted = map(p -> p .+ offset, x)
        u = quadratic.(map(p -> p .- offset, shifted))
        err = maximum(abs, laplacian(shifted)(u) .- 4)
        @test err < 1.0e-6
    end
end

@testset "operators with position-dependent coefficients keep absolute coordinates" begin
    x = map(p -> p .+ 3, rand(rng, SVector{2, Float64}, 200))
    action(b) = (p, q) -> p[1] * RBF.∇²(b)(p, q)
    function action(m::MonomialBasis)
        lap! = RBF.∇²(m)
        return (b, p) -> (lap!(b, p); b .*= p[1]; nothing)
    end
    @test custom(x, action)(quadratic.(x)) ≈ 4 .* first.(x) rtol = 1.0e-8
end

@testset "poly_deg = -1 disables the polynomial block" begin
    x = rand(rng, SVector{2, Float64}, 40)
    basis = Gaussian(3.0; poly_deg = -1)
    u = sin.(first.(x))
    @test Interpolator(x, u, basis)(x[7]) ≈ u[7] atol = 1.0e-6
    @test size(parent(laplacian(x; basis = basis, k = 9).weights)) == (9, 40)
end

@testset "PHS(1) second-order operators stay polynomial-exact" begin
    x = rand(rng, SVector{2, Float64}, 300)
    @test all(≈(4; atol = 1.0e-6), laplacian(x; basis = PHS(1))(quadratic.(x)))
end

@testset "invalid basis arguments" begin
    @test_throws ArgumentError PHS(-3)
    @test_throws ArgumentError Gaussian(NaN)
    @test_throws ArgumentError IMQ(1; poly_deg = -5)
end

@testset "invalid points" begin
    @test_throws "SVector" laplacian([rand(rng, 2) for _ in 1:50])
    @test_throws "floating-point" laplacian([SVector(i, j) for i in 1:9 for j in 1:9])
end
