using RadialBasisFunctions
import RadialBasisFunctions as RBF
using StaticArraysCore
using LinearAlgebra
using Random: MersenneTwister
using Test

x = rand(MersenneTwister(31), SVector{2, Float64}, 120)
u = map(p -> sin(p[1]) * cos(p[2]), x)
v = hcat(u, 2u)
basis = PHS(5; poly_deg = 3)
dirs = map(p -> SVector(p[2], 1 - p[1]), x)

@testset "$name: basis positional or keyword, and one-shot" for (name, f, args, field) in (
        ("laplacian", laplacian, (), u), ("partial", partial, (1, 2), u),
        ("mixed_partial", mixed_partial, (1, 2), u), ("gradient", gradient, (), u),
        ("jacobian", jacobian, (), v), ("hessian", hessian, (), u),
        ("directional", directional, ([1.0, 2.0],), u),
        ("normal_derivative", normal_derivative, (dirs,), u),
        ("divergence", divergence, (), v), ("curl", curl, (), v),
        ("strain_rate", strain_rate, (), v), ("rotation_rate", rotation_rate, (), v),
    )
    expected = f(x, args...; basis)(field)
    @test f(x, args..., basis)(field) == expected
    @test f(x, args..., field; basis) == expected
    @test_throws "vector of static vectors" f(zeros(10, 2), args...)
end

@testset "Interpolator" begin
    @test Interpolator(x, u; basis)(x[3]) == Interpolator(x, u, basis)(x[3])
    @test_throws "vector of static vectors" Interpolator(zeros(10, 2), zeros(10), basis)
end

struct Doubled end
(::Doubled)(b) = (2 * Laplacian())(b)

@testset "custom" begin
    op = custom(x) do b
        RBF.∂(b, 1)
    end
    @test op(u) ≈ partial(x, 1, 1)(u)
    @test_throws "cannot override" custom(x, Laplacian(); rank = 1)
    @test custom(x, Doubled())(u) ≈ 2 .* laplacian(x)(u)
end

@testset "@operator needs nothing but the macro in scope" begin
    m = Module()
    Core.eval(m, :(using RadialBasisFunctions: @operator))
    ℒ = Core.eval(m, :(@operator ∇² + ∂(1) - 2.0 * f))
    @test ℒ(x)(u) ≈ laplacian(x)(u) .+ partial(x, 1, 1)(u) .- 2 .* u
    κ = 3.0
    @test (@operator -∇ ⋅ (κ * ∇))(x)(u) ≈ -κ .* laplacian(x)(u)
    @test (@operator 2.0 * ∇ ⋅ (κ * ∇))(x)(u) ≈ 2κ .* laplacian(x)(u)
end

@testset "virtual partial" begin
    @test ∂virtual(x, 1, 1.0e-3)(u) == ∂virtual(x, x, 1, 1.0e-3)(u)
    @test_throws ArgumentError ∂virtual(x, 1, 0.0)
end

@testset "every exported name has a docstring" begin
    undocumented = filter(names(RBF)) do name
        !(getfield(RBF, name) isa Module) &&
            !haskey(Base.Docs.meta(RBF), Base.Docs.Binding(RBF, name))
    end
    @test isempty(undocumented)
end
