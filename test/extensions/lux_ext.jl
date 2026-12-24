using RadialBasisFunctions
using LuxCore
using Random
using Test

const LuxExt = Base.get_extension(RadialBasisFunctions, :RadialBasisFunctionsLuxCoreExt)
using .LuxExt: _rbf_activate, _softplus, _inverse_softplus, _pairwise_sq_euclidean

const rng = Random.MersenneTwister(42)

struct TwoArgumentBasis <: AbstractRadialBasis
    poly_deg::Int
end
struct Multiquadric <: AbstractRadialBasis
    poly_deg::Int
end
(::Multiquadric)(r²) = sqrt(1 + r²)

@testset "Construction" begin
    @testset "Valid basis types" begin
        for basis in (Gaussian(), IMQ(), PHS(1), PHS(3), PHS(5), PHS(7))
            l = RBFLayer(2, 10, 1; basis = basis)
            @test l.in_dims == 2
            @test l.num_centers == 10
            @test l.out_dims == 1
            @test l.basis === basis
        end
    end

    @testset "Pair syntax" begin
        l = RBFLayer((3 => 20) => 5)
        @test l.in_dims == 3
        @test l.num_centers == 20
        @test l.out_dims == 5
        @test l.basis isa Gaussian  # default
    end

    @testset "Invalid inputs" begin
        @test_throws "no shape parameter" RBFLayer(2, 10, 1; basis = PHS(3), learn_shape = true)
        @test_throws "squared distances" RBFLayer(2, 10, 1; basis = TwoArgumentBasis(0))
        @test_throws ArgumentError RBFLayer(0, 10, 1)
        @test_throws ArgumentError RBFLayer(2, 0, 1)
        @test_throws ArgumentError RBFLayer(2, 10, 0)
    end

    @testset "Default options" begin
        l = RBFLayer(2, 10, 1)
        @test l.use_bias == true
        @test l.learn_centers == true
        @test l.learn_shape == true
        @test l.basis.ε == 1
    end
end

@testset "Parameter initialization" begin
    @testset "All learnable (Gaussian)" begin
        l = RBFLayer(3, 15, 4; basis = Gaussian())
        ps = LuxCore.initialparameters(rng, l)
        st = LuxCore.initialstates(rng, l)

        @test size(ps.weight) == (4, 15)
        @test size(ps.centers) == (3, 15)
        @test size(ps.log_shape) == (15,)
        @test size(ps.bias) == (4,)

        @test !haskey(st, :centers)
        @test !haskey(st, :log_shape)
    end

    @testset "Fixed centers and shape" begin
        l = RBFLayer(2, 10, 1; basis = IMQ(), learn_centers = false, learn_shape = false)
        ps = LuxCore.initialparameters(rng, l)
        st = LuxCore.initialstates(rng, l)

        @test haskey(ps, :weight)
        @test !haskey(ps, :centers)
        @test !haskey(ps, :log_shape)

        @test haskey(st, :centers)
        @test haskey(st, :log_shape)
        @test size(st.centers) == (2, 10)
        @test size(st.log_shape) == (10,)
    end

    @testset "No bias" begin
        l = RBFLayer(2, 10, 1; use_bias = false)
        ps = LuxCore.initialparameters(rng, l)
        @test !haskey(ps, :bias)
    end

    @testset "PHS has no shape params" begin
        for basis in (PHS(1), PHS(3), PHS(5), PHS(7))
            l = RBFLayer(2, 10, 1; basis = basis)
            ps = LuxCore.initialparameters(rng, l)
            st = LuxCore.initialstates(rng, l)
            @test !haskey(ps, :log_shape)
            @test !haskey(st, :log_shape)
        end
    end
end

@testset "Forward pass" begin
    in_dims, num_centers, out_dims, batch_size = 3, 20, 4, 16

    @testset "All basis types produce correct output shape" begin
        for basis in (Gaussian(), IMQ(), PHS(1), PHS(3), PHS(5), PHS(7))
            l = RBFLayer(in_dims, num_centers, out_dims; basis = basis)
            ps = LuxCore.initialparameters(rng, l)
            st = LuxCore.initialstates(rng, l)
            x = randn(rng, Float32, in_dims, batch_size)

            y, st_out = l(x, ps, st)
            @test size(y) == (out_dims, batch_size)
            @test all(isfinite, y)
            @test st_out === st
        end
    end

    @testset "Single sample input (vector)" begin
        l = RBFLayer(2, 10, 3; basis = Gaussian())
        ps = LuxCore.initialparameters(rng, l)
        st = LuxCore.initialstates(rng, l)
        x = randn(rng, Float32, 2)

        y, _ = l(x, ps, st)
        @test size(y) == (3,)
        @test all(isfinite, y)
    end

    @testset "With and without bias" begin
        l_bias = RBFLayer(2, 10, 3; basis = Gaussian(), use_bias = true)
        l_nobias = RBFLayer(2, 10, 3; basis = Gaussian(), use_bias = false)
        ps_bias = LuxCore.initialparameters(rng, l_bias)
        ps_nobias = LuxCore.initialparameters(rng, l_nobias)
        st_bias = LuxCore.initialstates(rng, l_bias)
        st_nobias = LuxCore.initialstates(rng, l_nobias)

        x = randn(rng, Float32, 2, 8)

        y_bias, _ = l_bias(x, ps_bias, st_bias)
        y_nobias, _ = l_nobias(x, ps_nobias, st_nobias)

        @test size(y_bias) == (3, 8)
        @test size(y_nobias) == (3, 8)
    end

    @testset "Fixed centers produce correct output" begin
        l = RBFLayer(2, 10, 1; basis = Gaussian(), learn_centers = false)
        ps = LuxCore.initialparameters(rng, l)
        st = LuxCore.initialstates(rng, l)
        x = randn(rng, Float32, 2, 5)

        y, _ = l(x, ps, st)
        @test size(y) == (1, 5)
        @test all(isfinite, y)
    end

    @testset "Fixed shape produces correct output" begin
        l = RBFLayer(2, 10, 1; basis = IMQ(), learn_shape = false)
        ps = LuxCore.initialparameters(rng, l)
        st = LuxCore.initialstates(rng, l)
        x = randn(rng, Float32, 2, 5)

        y, _ = l(x, ps, st)
        @test size(y) == (1, 5)
        @test all(isfinite, y)
    end
end

@testset "Output matches the definition, including user-defined bases" begin
    x = randn(rng, Float32, 2, 5)
    for (basis, φ) in (
            (IMQ(2), r -> 1 / sqrt(1 + (2r)^2)), (PHS(3), r -> r^3), (Multiquadric(0), r -> sqrt(1 + r^2)),
        )
        l = RBFLayer(2, 7, 3; basis)
        ps, st = LuxCore.setup(rng, l)
        Φ = [φ(sqrt(sum(abs2, x[:, j] - ps.centers[:, i]))) for i in 1:7, j in 1:5]
        @test first(l(x, ps, st)) ≈ ps.weight * Φ .+ ps.bias rtol = 1.0e-4
    end
end

@testset "Output dimensions" begin
    configs = [(1, 5, 1), (2, 10, 3), (5, 50, 10), (3, 100, 1)]
    for (d, n, o) in configs
        l = RBFLayer(d, n, o; basis = Gaussian())
        ps = LuxCore.initialparameters(rng, l)
        st = LuxCore.initialstates(rng, l)
        x = randn(rng, Float32, d, 8)
        y, _ = l(x, ps, st)
        @test size(y) == (o, 8)
    end
end

@testset "Activation math" begin
    D2 = Float32[0.0 1.0 4.0; 0.25 2.0 9.0]
    log_shape = Float32[0.5, 0.5]

    @testset "Gaussian bounded in (0, 1]" begin
        Phi = LuxExt._rbf_activate(Gaussian(), D2, log_shape)
        @test all(0 .< Phi .<= 1)
        @test Phi[1, 1] ≈ 1.0 atol = 1.0e-6
    end

    @testset "IMQ bounded in (0, 1]" begin
        Phi = LuxExt._rbf_activate(IMQ(), D2, log_shape)
        @test all(0 .< Phi .<= 1)
        @test Phi[1, 1] ≈ 1.0 atol = 1.0e-6
    end

    @testset "PHS monotonically increasing" begin
        D2_sorted = Float32[0.01 0.25 1.0 4.0]

        for basis in (PHS(1), PHS(3), PHS(5), PHS(7))
            Phi = LuxExt._rbf_activate(basis, D2_sorted, nothing)
            for j in 1:(size(Phi, 2) - 1)
                @test Phi[1, j] < Phi[1, j + 1]
            end
        end
    end
end

@testset "Softplus constraint" begin
    @testset "Negative log_shape still produces valid output" begin
        l = RBFLayer(2, 10, 1; basis = Gaussian())
        ps = LuxCore.initialparameters(rng, l)
        st = LuxCore.initialstates(rng, l)
        ps = (; ps..., log_shape = fill(Float32(-5.0), 10))
        x = randn(rng, Float32, 2, 8)
        y, _ = l(x, ps, st)
        @test all(isfinite, y)
    end

    @testset "Softplus invertibility" begin
        for val in [0.01f0, 0.5f0, 1.0f0, 5.0f0, 25.0f0]
            inv = LuxExt._inverse_softplus(val)
            recovered = LuxExt._softplus(inv)
            @test recovered ≈ val atol = 1.0e-5
        end
    end
end

@testset "Pairwise squared Euclidean" begin
    C = Float32[1.0 0.0; 0.0 1.0; 0.0 0.0]
    X = Float32[1.0 0.0; 0.0 1.0; 0.0 0.0]

    D2 = LuxExt._pairwise_sq_euclidean(C, X)
    @test size(D2) == (2, 2)
    @test D2[1, 1] ≈ 0.0 atol = 1.0e-6
    @test D2[2, 2] ≈ 0.0 atol = 1.0e-6
    @test D2[1, 2] ≈ 2.0 atol = 1.0e-6
    @test D2[2, 1] ≈ 2.0 atol = 1.0e-6

    @testset "Non-negative distances" begin
        @test all(D2 .>= 0)
    end
end

@testset "Pretty printing" begin
    l = RBFLayer(2, 10, 1; basis = Gaussian())
    str = sprint(show, l)
    @test contains(str, "RBFLayer")
    @test contains(str, "2 => 10 => 1")
    @test contains(str, "Gaussian")

    l2 = RBFLayer(3, 20, 5; basis = PHS(3), use_bias = false)
    str2 = sprint(show, l2)
    @test contains(str2, "use_bias=false")
    @test contains(str2, "PHS3")

    l3 = RBFLayer(2, 10, 1; basis = IMQ(), learn_shape = false)
    str3 = sprint(show, l3)
    @test contains(str3, "learn_shape=false")
end

if Base.find_package("Enzyme") !== nothing
    @testset "Gradient correctness (Enzyme)" begin
        using DifferentiationInterface
        using Enzyme

        # Runtime activity: with learn_centers/learn_shape = false a parameter array
        # lives in the constant state NamedTuple while its siblings are active, which
        # Enzyme's static activity analysis cannot prove safe.
        backend = AutoEnzyme(;
            mode = Enzyme.set_runtime_activity(Enzyme.Reverse),
            function_annotation = Enzyme.Const,
        )

        @testset "Gaussian - all learnable" begin
            l = RBFLayer(2, 10, 1; basis = Gaussian())
            ps = LuxCore.initialparameters(rng, l)
            st = LuxCore.initialstates(rng, l)
            x = randn(rng, Float32, 2, 8)

            loss(ps) = sum(first(l(x, ps, st)))
            gs = DifferentiationInterface.gradient(loss, backend, ps)

            # Against central differences along a random direction, in Float64
            f64(nt) = map(a -> Float64.(a), nt)
            ps64, x64 = f64(ps), Float64.(x)
            loss64(ps) = sum(abs2, first(l(x64, ps, st)))
            g = DifferentiationInterface.gradient(loss64, backend, ps64)
            v = map(a -> randn(rng, size(a)), ps64)
            shifted(h) = map((a, d) -> a .+ h .* d, ps64, v)
            fd = (loss64(shifted(1.0e-5)) - loss64(shifted(-1.0e-5))) / 2.0e-5
            @test sum(map((a, d) -> sum(a .* d), g, v)) ≈ fd rtol = 1.0e-6
            @test all(isfinite, gs.log_shape)
        end

        @testset "IMQ - all learnable" begin
            l = RBFLayer(2, 10, 1; basis = IMQ())
            ps = LuxCore.initialparameters(rng, l)
            st = LuxCore.initialstates(rng, l)
            x = randn(rng, Float32, 2, 8)

            loss(ps) = sum(first(l(x, ps, st)))
            gs = DifferentiationInterface.gradient(loss, backend, ps)

            @test all(isfinite, gs.weight)
            @test all(isfinite, gs.centers)
            @test all(isfinite, gs.log_shape)
            @test all(isfinite, gs.bias)
        end

        @testset "PHS basis types" begin
            for basis in (PHS(1), PHS(3), PHS(5), PHS(7))
                l = RBFLayer(2, 10, 1; basis = basis)
                ps = LuxCore.initialparameters(rng, l)
                st = LuxCore.initialstates(rng, l)
                x = randn(rng, Float32, 2, 8)

                loss(ps) = sum(first(l(x, ps, st)))
                gs = DifferentiationInterface.gradient(loss, backend, ps)

                @test all(isfinite, gs.weight)
                @test all(isfinite, gs.bias)
            end
        end

        @testset "Fixed centers" begin
            l = RBFLayer(2, 10, 1; basis = Gaussian(), learn_centers = false)
            ps = LuxCore.initialparameters(rng, l)
            st = LuxCore.initialstates(rng, l)
            x = randn(rng, Float32, 2, 8)

            loss(ps) = sum(first(l(x, ps, st)))
            gs = DifferentiationInterface.gradient(loss, backend, ps)

            @test all(isfinite, gs.weight)
            @test all(isfinite, gs.log_shape)
            @test all(isfinite, gs.bias)
        end

        @testset "Fixed shape" begin
            l = RBFLayer(2, 10, 1; basis = IMQ(), learn_shape = false)
            ps = LuxCore.initialparameters(rng, l)
            st = LuxCore.initialstates(rng, l)
            x = randn(rng, Float32, 2, 8)

            loss(ps) = sum(first(l(x, ps, st)))
            gs = DifferentiationInterface.gradient(loss, backend, ps)

            @test all(isfinite, gs.weight)
            @test all(isfinite, gs.centers)
            @test all(isfinite, gs.bias)
        end

        @testset "No bias" begin
            l = RBFLayer(2, 10, 1; basis = Gaussian(), use_bias = false)
            ps = LuxCore.initialparameters(rng, l)
            st = LuxCore.initialstates(rng, l)
            x = randn(rng, Float32, 2, 8)

            loss(ps) = sum(first(l(x, ps, st)))
            gs = DifferentiationInterface.gradient(loss, backend, ps)

            @test all(isfinite, gs.weight)
            @test all(isfinite, gs.centers)
            @test all(isfinite, gs.log_shape)
        end
    end
end
