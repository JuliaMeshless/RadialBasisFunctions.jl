include("ad_test_utils.jl")
using Enzyme
import RadialBasisFunctions as RBF
using Random: MersenneTwister

# Loss closures are passed as Const(loss): we differentiate w.r.t. the data or
# shape parameter, never the closure's captured operator/points, and Enzyme
# cannot prove the closure read-only on its own (#150).
@testset "Enzyme Extension - Operator Differentiation" begin
    points, N, values = make_operator_test_data()

    @testset "Laplacian Operator" begin
        lap = laplacian(points)
        loss(v) = sum(lap(v) .^ 2)

        dv = zeros(N)
        Enzyme.autodiff(Reverse, Const(loss), Active, Duplicated(values, dv))
        validate_gradient(dv, loss, values)
    end

    @testset "Gradient Operator" begin
        # qualified: Enzyme also exports `gradient`
        grad = RadialBasisFunctions.gradient(points)
        loss(v) = sum(grad(v) .^ 2)

        dv = zeros(N)
        Enzyme.autodiff(Reverse, Const(loss), Active, Duplicated(values, dv))
        validate_gradient(dv, loss, values)
    end

    @testset "Partial Derivative Operator" begin
        partial_x = partial(points, 1, 1)
        loss(v) = sum(partial_x(v) .^ 2)

        dv = zeros(N)
        Enzyme.autodiff(Reverse, Const(loss), Active, Duplicated(values, dv))
        validate_gradient(dv, loss, values)
    end
end

@testset "Enzyme Extension - Interpolator Differentiation" begin
    N = 30
    points = [SVector{2}(rand(), rand()) for _ in 1:N]
    values = sin.(getindex.(points, 1))
    eval_points = [SVector{2}(rand(), rand()) for _ in 1:10]

    function loss_interp(v)
        interp_local = Interpolator(points, v)
        result = interp_local(eval_points)
        return sum(result .^ 2)
    end

    dv = zeros(N)
    Enzyme.autodiff(Reverse, Const(loss_interp), Active, Duplicated(values, dv))
    validate_gradient(dv, loss_interp, values; rtol = 1.0e-3)
end

@testset "Enzyme Extension - Basis Function Differentiation" begin
    x = [0.5, 0.5]
    xi = [0.3, 0.4]

    @testset "PHS Basis Functions" begin
        for phs_type in [PHS(1), PHS(3), PHS(5), PHS(7)]
            loss(xv) = phs_type(xv, xi)^2

            dx = zeros(2)
            Enzyme.autodiff(Reverse, loss, Active, Duplicated(x, dx))
            validate_gradient(dx, loss, x)
        end
    end

    @testset "IMQ Basis Function" begin
        imq = IMQ(1.0)
        loss(xv) = imq(xv, xi)^2

        dx = zeros(2)
        Enzyme.autodiff(Reverse, Const(loss), Active, Duplicated(x, dx))
        validate_gradient(dx, loss, x)
    end

    @testset "Gaussian Basis Function" begin
        gauss = Gaussian(1.0)
        loss(xv) = gauss(xv, xi)^2

        dx = zeros(2)
        Enzyme.autodiff(Reverse, Const(loss), Active, Duplicated(x, dx))
        validate_gradient(dx, loss, x)
    end
end

@testset "Enzyme Extension - Native Rules for _build_weights" begin
    points, N, adjl, pts_flat = make_build_weights_test_data()

    @testset "Partial operator with PHS3" begin
        loss = make_build_weights_loss(Partial(1, 1), adjl, PHS(3; poly_deg = 2), N)
        dpts = zeros(length(pts_flat))
        Enzyme.autodiff(Reverse, loss, Active, Duplicated(pts_flat, dpts))
        validate_gradient(dpts, loss, pts_flat; rtol = 1.0e-3)
    end

    @testset "Laplacian operator with PHS3" begin
        loss = make_build_weights_loss(Laplacian(), adjl, PHS(3; poly_deg = 2), N)
        dpts = zeros(length(pts_flat))
        Enzyme.autodiff(Reverse, loss, Active, Duplicated(pts_flat, dpts))
        validate_gradient(dpts, loss, pts_flat; rtol = 1.0e-3)
    end

    @testset "Different PHS orders" begin
        for n in [1, 3, 5, 7]
            loss = make_build_weights_loss(Partial(1, 1), adjl, PHS(n; poly_deg = 1), N)
            dpts = zeros(length(pts_flat))
            Enzyme.autodiff(Reverse, loss, Active, Duplicated(pts_flat, dpts))
            validate_gradient(dpts, loss, pts_flat; rtol = 1.0e-2, check_nonzero = (n != 1))
        end
    end

    @testset "$BasisName basis with $OpName operator" for
        (BasisName, basis) in [("IMQ", IMQ(1.0; poly_deg = 2)), ("Gaussian", Gaussian(1.0; poly_deg = 2))],
            (OpName, op) in [("Partial", Partial(1, 1)), ("Laplacian", Laplacian())]
        loss = make_build_weights_loss(op, adjl, basis, N)
        dpts = zeros(length(pts_flat))
        Enzyme.autodiff(Reverse, loss, Active, Duplicated(pts_flat, dpts))
        validate_gradient(dpts, loss, pts_flat; rtol = 1.0e-3)
    end

    @testset "Different shape parameters" begin
        for ε in [0.5, 1.0, 2.0]
            @testset "$BasisName with ε=$ε" for (BasisName, BT) in [("IMQ", IMQ), ("Gaussian", Gaussian)]
                loss = make_build_weights_loss(Partial(1, 1), adjl, BT(ε; poly_deg = 2), N)
                dpts = zeros(length(pts_flat))
                Enzyme.autodiff(Reverse, loss, Active, Duplicated(pts_flat, dpts))
                validate_gradient(dpts, loss, pts_flat; rtol = 1.0e-2)
            end
        end
    end

    @testset "Shape parameter (ε) differentiation via Active basis" begin
        @testset "$BasisName $OpName - d(loss)/d(ε)" for
            (BasisName, BT) in [("IMQ", IMQ), ("Gaussian", Gaussian)],
                (OpName, op) in [("Partial", Partial(1, 1)), ("Laplacian", Laplacian())]
            loss = make_eps_loss(op, points, adjl, BT)
            dε = Enzyme.autodiff(Reverse, Const(loss), Active, Active(1.0))[1][1]
            validate_scalar_gradient(dε, loss, 1.0)
        end

        @testset "Different ε values" begin
            for ε_val in [0.5, 2.0, 5.0]
                @testset "$BasisName ε=$ε_val" for (BasisName, BT) in [("IMQ", IMQ), ("Gaussian", Gaussian)]
                    loss = make_eps_loss(Partial(1, 1), points, adjl, BT)
                    dε = Enzyme.autodiff(Reverse, Const(loss), Active, Active(ε_val))[1][1]
                    validate_scalar_gradient(dε, loss, ε_val; rtol = 1.0e-2)
                end
            end
        end
    end
end

# Directional derivative of `f` at 0 by 4th-order central differences
central(f, h) = (8 * (f(h) - f(-h)) - (f(2h) - f(-2h))) / 12h

weight_loss(ℒ, x, e, adjl, basis, c) = sum(c .* parent(RBF._build_weights(ℒ, x, e, adjl, basis)))

const WEIGHT_CASES = (
    (1, PHS(3; poly_deg = 3)),
    (2, PHS(3; poly_deg = 2)), (2, PHS(5; poly_deg = 3)),
    (2, IMQ(3.0; poly_deg = 2)), (2, Gaussian(3.0; poly_deg = 3)),
    (3, PHS(3; poly_deg = 3)),
)

@testset "weight gradients: $(D)D, $(RBF.print_basis(basis)), poly_deg = $(basis.poly_deg), $(RBF.print_op(ℒ))" for
    (D, basis) in WEIGHT_CASES, ℒ in (Partial(1, D), Partial(2, 1), Laplacian())

    rng = MersenneTwister(11)
    deg = basis.poly_deg
    side = (14, 7, 5)[D]
    x = [
        SVector(Tuple(I) ./ side) + 0.25 / side .* (rand(rng, SVector{D, Float64}) .- 0.5)
            for I in vec(CartesianIndices(ntuple(_ -> side, D)))
    ]
    # Evaluation points of their own, so their gradient is not mixed with the data's
    e = map(p -> p .+ 0.04 / side, x[1:6])
    adjl = find_neighbors(x, e, min(length(x), 2 * binomial(deg + D, D)))
    c = randn(rng, length(first(adjl)), length(e))

    dx, de = Enzyme.make_zero(x), Enzyme.make_zero(e)
    mode = Enzyme.set_runtime_activity(Reverse)
    Enzyme.autodiff(
        mode, Const(weight_loss), Active, Const(ℒ), Duplicated(x, dx), Duplicated(e, de),
        Const(adjl), Const(basis), Const(c),
    )
    vx, ve = randn(rng, eltype(x), length(x)), randn(rng, eltype(e), length(e))
    fd_x = central(h -> weight_loss(ℒ, x .+ h .* vx, e, adjl, basis, c), 1.0e-5)
    fd_e = central(h -> weight_loss(ℒ, x, e .+ h .* ve, adjl, basis, c), 1.0e-5)
    @test sum(dot.(dx, vx)) ≈ fd_x rtol = 1.0e-3
    @test sum(dot.(de, ve)) ≈ fd_e rtol = 1.0e-3

    if basis isa Union{IMQ, Gaussian}
        B = basis isa IMQ ? IMQ : Gaussian
        loss_ε(ε, x, e, adjl, ℒ, c) = weight_loss(ℒ, x, e, adjl, B(ε; poly_deg = deg), c)
        dε = Enzyme.autodiff(
            mode, Const(loss_ε), Active, Active(basis.ε),
            Const(x), Const(e), Const(adjl), Const(ℒ), Const(c),
        )[1][1]
        @test dε ≈ central(h -> loss_ε(basis.ε + h, x, e, adjl, ℒ, c), 1.0e-4) rtol = 1.0e-3
    end
end

@testset "evaluation gradients: $(D)D" for D in (2, 3)
    rng = MersenneTwister(12)
    x = rand(rng, SVector{D, Float64}, 80)
    scalar, vector = rand(rng, 80), rand(rng, 80, D)
    varying = map(normalize, rand(rng, SVector{D, Float64}, 80))
    cases = (
        ("laplacian", laplacian(x), scalar), ("laplacian, columns", laplacian(x), vector),
        ("gradient", RBF.gradient(x), scalar), ("jacobian", RBF.jacobian(x), vector),
        ("hessian", RBF.hessian(x), scalar), ("hessian, columns", RBF.hessian(x), vector),
        ("divergence", divergence(x), vector), ("curl", curl(x), vector),
        ("strain rate", strain_rate(x), vector), ("rotation rate", rotation_rate(x), vector),
        ("scaled divergence", 2 * divergence(x), vector),
        ("varying direction", directional(x, varying), scalar),
    )
    @testset "$name" for (name, op, u) in cases
        c = randn(rng, size(op(u)))
        loss(z) = sum(c .* op(z) .^ 2)
        du = zero(u)
        Enzyme.autodiff(Reverse, Const(loss), Active, Duplicated(copy(u), du))
        v = randn(rng, size(u))
        @test dot(du, v) ≈ central(h -> loss(u .+ h .* v), 1.0e-4) rtol = 1.0e-7
    end
end

@testset "failure modes that used to be silent" begin
    rng = MersenneTwister(13)
    x = rand(rng, SVector{2, Float64}, 60)
    u = rand(rng, 60)
    adjl = find_neighbors(x, 12)

    # A NaN loss must not look like a converged one
    nan_loss(x, adjl, basis) = NaN * sum(parent(RBF._build_weights(Laplacian(), x, x, adjl, basis)))
    dx = Enzyme.make_zero(x)
    mode = Enzyme.set_runtime_activity(Reverse)
    Enzyme.autodiff(mode, Const(nan_loss), Active, Duplicated(x, dx), Const(adjl), Const(PHS(3)))
    @test any(p -> any(isnan, p), dx)

    # A stale operator is rebuilt before it is differentiated
    moved = copy(x)
    op = laplacian(moved)
    moved .*= 2
    RBF.invalidate_cache!(op)
    du = zero(u)
    Enzyme.autodiff(Reverse, Const(z -> sum(abs2, op(z))), Active, Duplicated(copy(u), du))
    W = Matrix(weights(laplacian(moved)))
    @test du ≈ 2 * W' * (W * u)
end

@testset "reverse Jacobian, which does not ask for the primal" begin
    x = rand(MersenneTwister(14), SVector{2, Float64}, 40)
    lap = laplacian(x)
    @test Enzyme.jacobian(Reverse, Const(lap), rand(40))[1] ≈ Matrix(weights(lap))
end

@testset "unsupported weight construction names the operator" begin
    x = rand(MersenneTwister(15), SVector{2, Float64}, 40)
    adjl = find_neighbors(x, 12)
    loss(x, adjl, basis) = sum(abs2, parent(RBF._build_weights(MixedPartial(1, 2), x, x, adjl, basis)))
    @test_throws "Partial and Laplacian" Enzyme.autodiff(
        Enzyme.set_runtime_activity(Reverse), Const(loss), Active,
        Duplicated(x, Enzyme.make_zero(x)), Const(adjl), Const(PHS(3)),
    )
end
