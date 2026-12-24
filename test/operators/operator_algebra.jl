using RadialBasisFunctions
import RadialBasisFunctions as RBF
using StaticArraysCore
using LinearAlgebra
using Statistics
using HaltonSequences

include("../test_utils.jl")

f(x) = 2 * x[1] + 3 * x[2]
df_dx(x) = 2
df_dy(x) = 3

N = 1000
x = SVector{2}.(HaltonPoint(2)[1:N])
y = f.(x)

dx = partial(x, 1, 1)
dy = partial(x, 1, 2)

dxdy = dx + dy
@test mean_percent_error(dxdy(y), df_dx.(x) .+ df_dy.(x)) < 1.0e-6

dxdy = dx - dy
@test mean_percent_error(dxdy(y), df_dx.(x) .- df_dy.(x)) < 1.0e-6

# test compatibility with other operators
dy = partial(x[1:500], 1, 2)
@test_throws ArgumentError dx + dy

adjl = copy(dx.adjl)
adjl[1] = dx.adjl[2]
adjl[2] = dx.adjl[1]
dy = partial(x, 1, 2; adjl = adjl)
@test_throws ArgumentError dx + dy

# test rank-mismatched algebra gives clear error
@testset "Rank mismatch error" begin
    @test_throws ArgumentError Laplacian() + Jacobian{2}()
    @test_throws ArgumentError Partial(1, 1) - Hessian{2}()
end

# ScaledOperator algebra
@testset "ScaledOperator" begin
    p = Partial(1, 1)
    # right-multiply: op * α
    s = p * 3.0
    @test s isa RadialBasisFunctions.ScaledOperator
    @test s.α == 3.0
    # unary negation
    n = -p
    @test n isa RadialBasisFunctions.ScaledOperator
    @test n.α == -1
    # division by scalar
    d = p / 4.0
    @test d isa RadialBasisFunctions.ScaledOperator
    @test d.α ≈ 0.25
    # print_op
    @test RadialBasisFunctions.print_op(s) == "3.0 × ∂ⁿf/∂xᵢ (n = 1, i = 1)"
    @test RadialBasisFunctions.print_op(Identity()) == "Identity (f)"
end

# ============================================================================
# Structure-preserving algebra (SumOperator / typed kernels)
# ============================================================================

pts = SVector{2}.(HaltonPoint(2)[1:200])
vfx(p) = 2 * p[1] + 3 * p[2]
vfy(p) = p[1] - p[2]
quadratic(p) = p[1]^2 + p[2]^2

@testset "SumOperator structure" begin
    s = Partial(1, 1) + Partial(1, 2)
    @test s isa SumOperator
    @test length(s.ops) == 2
    # nested sums flatten into n-ary term tuples
    s3 = s + Laplacian()
    @test s3 isa SumOperator
    @test length(s3.ops) == 3
    # subtraction stores -1 × op
    sub = Partial(1, 1) - Partial(1, 2)
    @test sub isa SumOperator
    @test sub.ops[2] isa RadialBasisFunctions.ScaledOperator
    @test sub.ops[2].α == -1
end

@testset "Gradient-family sum: Divergence + Divergence" begin
    v = hcat(vfx.(pts), vfy.(pts))
    dsum = Divergence{2}() + Divergence{2}()
    @test dsum isa SumOperator
    op = dsum(pts)
    single = divergence(pts)
    @test isapprox(op(v), 2 .* single(v); rtol = 1.0e-10)
    # ∇⋅(2x + 3y, x − y) = 1, doubled = 2
    @test isapprox(op(v), fill(2.0, length(pts)); rtol = 1.0e-6)
end

@testset "Scaled gradient-family: 2.0 * Jacobian" begin
    scaled = 2.0 * Jacobian{2}()
    @test scaled isa RadialBasisFunctions.ScaledOperator
    op = scaled(pts)
    single = jacobian(pts)
    q = quadratic.(pts)
    @test isapprox(op(q), 2.0 .* single(q); rtol = 1.0e-10)
end

@testset "Gradient-family subtraction cancels" begin
    v = hcat(vfx.(pts), vfy.(pts))
    dzero = (Divergence{2}() - Divergence{2}())(pts)
    @test all(abs.(dzero(v)) .< 1.0e-8)
end

@testset "Scalar sums match weight-combining path" begin
    lap_sum = (Laplacian() + Laplacian())(pts)
    combined = laplacian(pts) + laplacian(pts)
    @test isapprox(Matrix(lap_sum.weights), Matrix(combined.weights); rtol = 1.0e-10)
    q = quadratic.(pts)
    # ∇²(x² + y²) = 4, doubled = 8
    @test isapprox(lap_sum(q), fill(8.0, length(pts)); rtol = 1.0e-6)
end

@testset "Composed trait propagation" begin
    @test derivative_order(Partial(1, 1) + Partial(2, 1)) == 2
    @test derivative_order(2.0 * (Partial(1, 1) + Partial(2, 2))) == 2
    # Custom's derivative_order is missing; it must propagate through composition
    @test ismissing(derivative_order(Laplacian() + Custom{0}(b -> (x, xᵢ) -> b(x, xᵢ))))
    @test ismissing(derivative_order(Partial(1, 1) + 2.0 * Custom{0}(b -> (x, xᵢ) -> b(x, xᵢ))))
    @test is_self_adjoint(Laplacian() + Identity())
    @test is_self_adjoint(2.0 * Laplacian())
    @test !is_self_adjoint(Laplacian() + Partial(1, 1))
end

@testset "@operator trees are structure-preserving" begin
    k2 = 1.7
    helm = @operator ∇² + k2 * f
    @test helm isa SumOperator
    @test length(helm.ops) == 2
    @test helm.ops[2] isa RadialBasisFunctions.ScaledOperator
    aniso = @operator 2.0 * ∂²(1) + 0.5 * ∂²(2)
    @test aniso isa SumOperator
    op = helm(pts)
    hand = Matrix(laplacian(pts).weights) .+ k2 .* Matrix(Identity()(pts).weights)
    @test isapprox(Matrix(op.weights), hand; rtol = 1.0e-10)
end

@testset "Composed rank mismatch and mixed-action errors" begin
    @test_throws ArgumentError (Laplacian() + Laplacian()) + Jacobian{2}()
    @test_throws ArgumentError 2.0 * Laplacian() + Jacobian{2}()
    # scalar action + per-dimension tuple action cannot combine at weight build
    @test_throws ArgumentError (Laplacian() + Divergence{2}())(pts)
end

@testset "Heterogeneous gradient-family sums are rejected" begin
    @test_throws ArgumentError Divergence{2}() + Curl{2}()
    @test_throws ArgumentError Curl{2}() + Divergence{2}()
    @test_throws ArgumentError StrainRate{2}() + RotationRate{2}()
    @test_throws ArgumentError Divergence{2}() - Curl{2}()
    @test_throws ArgumentError 2.0 * Divergence{2}() + Curl{2}()
    # precomputed-weights path routes through the same check
    @test_throws ArgumentError divergence(pts) + curl(pts)
    # homogeneous sums remain valid
    @test (Divergence{2}() + Divergence{2}()) isa SumOperator
    @test (StrainRate{2}() + StrainRate{2}()) isa SumOperator
end

@testset "requires_vector_input forwards through composition" begin
    @test requires_vector_input(Divergence{2}() + Divergence{2}())
    @test requires_vector_input(2.0 * Divergence{2}())
    @test !requires_vector_input(Laplacian() + Laplacian())
    @test !requires_vector_input(2.0 * Laplacian())
    q = quadratic.(pts)
    @test_throws ArgumentError (Divergence{2}() + Divergence{2}())(pts)(q)
    @test_throws ArgumentError (2.0 * Divergence{2}())(pts)(q)
end

@testset "Scalar algebra on built operators" begin
    q = quadratic.(pts)
    lap = laplacian(pts)
    scaled = 2.5 * lap
    @test scaled isa RadialBasisOperator
    @test scaled.ℒ isa RadialBasisFunctions.ScaledOperator
    # weights are scaled directly — no re-collocation
    @test isapprox(Matrix(scaled.weights), 2.5 .* Matrix(lap.weights); rtol = 1.0e-12)
    # matches the symbolic (fused) path
    fused = (2.5 * Laplacian())(pts)
    @test isapprox(Matrix(scaled.weights), Matrix(fused.weights); rtol = 1.0e-10)
    # ∇²(x² + y²) = 4 → scaled by 2.5 = 10
    @test isapprox(scaled(q), fill(10.0, length(pts)); rtol = 1.0e-6)
    # mirror form, division, unary negation
    @test isapprox(Matrix((lap * 2.5).weights), Matrix(scaled.weights); rtol = 1.0e-12)
    @test isapprox(Matrix((lap / 4).weights), 0.25 .* Matrix(lap.weights); rtol = 1.0e-12)
    @test isapprox(Matrix((-lap).weights), -Matrix(lap.weights); rtol = 1.0e-12)
    # composes with built-operator addition: α*A + β*B (anisotropic diffusion)
    ∂²x = partial(pts, 2, 1)
    ∂²y = partial(pts, 2, 2)
    aniso = 2.0 * ∂²x + 0.5 * ∂²y
    hand = 2.0 .* Matrix(∂²x.weights) .+ 0.5 .* Matrix(∂²y.weights)
    @test isapprox(Matrix(aniso.weights), hand; rtol = 1.0e-12)
    # gradient-family operators carry tuple weights — scale elementwise
    g = gradient(pts)
    gs = 3.0 * g
    @test gs.weights isa Tuple
    @test all(
        map((a, b) -> isapprox(Matrix(a), 3.0 .* Matrix(b); rtol = 1.0e-12), gs.weights, g.weights)
    )
end

@testset "weights accessor" begin
    lap = laplacian(pts)
    W = weights(lap)
    @test W === lap.weights
    # a stale cache is rebuilt before returning
    stale = RadialBasisOperator(
        lap.ℒ, copy(lap.weights), lap.data, lap.eval_points, lap.adjl, lap.basis, false;
        device = lap.device,
    )
    Ws = weights(stale)
    @test is_cache_valid(stale)
    @test isapprox(Matrix(Ws), Matrix(W); rtol = 1.0e-12)
    # gradient-family operators return their tuple of weight matrices
    @test weights(gradient(pts)) isa Tuple
end

@testset "In-place evaluation of composed rank-0 operators" begin
    v = hcat(vfx.(pts), vfy.(pts))
    op = (Divergence{2}() + Divergence{2}())(pts)
    y = zeros(length(pts))
    op(y, v)
    @test isapprox(y, op(v); rtol = 1.0e-10)
    scaled = (2.0 * Divergence{2}())(pts)
    ys = zeros(length(pts))
    scaled(ys, v)
    @test isapprox(ys, 2.0 .* divergence(pts)(v); rtol = 1.0e-10)
    # scalar composed sums keep working in-place
    lap_sum = (Laplacian() + Laplacian())(pts)
    q = quadratic.(pts)
    yl = zeros(length(pts))
    lap_sum(yl, q)
    @test isapprox(yl, lap_sum(q); rtol = 1.0e-10)
end

@testset "compositions with directional and virtual terms" begin
    q = quadratic.(pts)
    v = [0.4, -1.1]
    varying = map(p -> SVector(p[2], 1 - p[1]), pts)
    lap = laplacian(pts)
    cases = (
        (Laplacian() + Directional{2}(v), lap(q) + directional(pts, v)(q)),
        (2 * Directional{2}(varying), 2 * directional(pts, varying)(q)),
        (Laplacian() - Directional{2}(varying), lap(q) - directional(pts, varying)(q)),
        (2 * VirtualPartial(1, 1.0e-3, true), 2 * ∂virtual(pts, 1, 1.0e-3; backward = true)(q)),
    )
    for (ℒ, expected) in cases
        op = ℒ(pts)
        @test op(q) ≈ expected
        # Rebuilding used to throw for anything containing these operators
        update_weights!(op)
        @test op(q) ≈ expected
    end
end

@testset "incompatible built operators are rejected" begin
    adjl = find_neighbors(pts, 12)
    other = map(p -> p .+ 0.01, pts)
    @test_throws "evaluation points" regrid(pts, pts; adjl) + regrid(pts, other; adjl)
    @test_throws "different bases" partial(pts, 1, 1) + partial(pts, 1, 2; basis = PHS(5))
    @test_throws "matrix per dimension" laplacian(pts) + divergence(pts)
end

@testset "per-point directions follow the evaluation points" begin
    targets = map(p -> 0.1 .+ 0.8 .* p, pts[1:20])
    dirs = map(p -> SVector(p[2], 1 - p[1]), targets)
    op = normal_derivative(pts, dirs; eval_points = targets)
    ∇q = gradient(pts; eval_points = targets)(quadratic.(pts))
    n = map(d -> d / hypot(d...), dirs)
    @test op(quadratic.(pts)) ≈ map(i -> ∇q[i, 1] * n[i][1] + ∇q[i, 2] * n[i][2], 1:20)
    @test_throws DomainError directional(pts, dirs)
end

struct Biharmonicish <: AbstractOperator{0} end
(::Biharmonicish)(basis::RBF.AbstractBasis) = RBF.∇²(basis)

@testset "a minimal user-defined operator works and prints" begin
    op = Biharmonicish()(pts)
    @test op(quadratic.(pts)) ≈ laplacian(pts)(quadratic.(pts))
    @test contains(repr(op), "Biharmonicish")
    @test ismissing(derivative_order(op.ℒ))
end

@testset "constructor argument checks" begin
    @test_throws "points are 2D" partial(pts, 1, 3)
    @test_throws "disagrees with adjl" laplacian(pts; adjl = find_neighbors(pts, 12), k = 20)
    @test_throws "is_boundary" laplacian(pts; hermite = (; is_boundary = falses(length(pts))))
    @test_throws DimensionMismatch divergence(pts)(ones(length(pts), 3))
end
