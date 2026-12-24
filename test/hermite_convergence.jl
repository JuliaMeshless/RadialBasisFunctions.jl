# Non-polynomial fields: the polynomial block reproduces quadratics exactly whatever the RBF
# part does, so only these expose a wrong basis action or boundary row.
using RadialBasisFunctions
using RadialBasisFunctions: Dirichlet, Neumann, Robin
import RadialBasisFunctions as RBF
using StaticArraysCore
using LinearAlgebra
using SparseArrays: sparse
using Test

u(p) = sin(2p[1] + 0.3) * cos(3p[2])
∇u(p) = SVector(2cos(2p[1] + 0.3) * cos(3p[2]), -3sin(2p[1] + 0.3) * sin(3p[2]))
∂xyu(p) = -6cos(2p[1] + 0.3) * sin(3p[2])

function unit_square(n, bc)
    side = range(0, 1; length = n)
    # Offset interior rows so stencils are not symmetric
    pts = [SVector(a, b) for a in side for b in side]
    is_boundary = [any(c -> c == 0 || c == 1, p) for p in pts]
    pts = map(pts, is_boundary) do p, b
        b ? p : p + SVector(0.2, 0.15) ./ n .* SVector(sin(9p[2]), cos(7p[1]))
    end
    normals = map(pts[is_boundary]) do p
        p[1] == 0 ? SVector(-1.0, 0.0) : p[1] == 1 ? SVector(1.0, 0.0) :
            p[2] == 0 ? SVector(0.0, -1.0) : SVector(0.0, 1.0)
    end
    # Dirichlet on y = 0 and y = 1, `bc` on x = 0 and x = 1
    bcs = [iszero(n[1]) ? Dirichlet() : bc for n in normals]
    hermite = (; is_boundary, bc = bcs, normals)
    g = u.(pts)
    g[is_boundary] = map(pts[is_boundary], bcs, normals) do p, c, n
        RBF.α(c) * u(p) + RBF.β(c) * dot(n, ∇u(p))
    end
    return pts, hermite, g
end

@testset "boundary rows return the boundary data: $bc" for bc in (Neumann(), Robin(2.0, 3.0))
    pts, hermite, g = unit_square(13, bc)
    b = hermite.is_boundary
    v = [0.7, -1.3]
    L, D = laplacian(pts; hermite), partial(pts, 1, 1; hermite)
    for op in (L, D, directional(pts, v; hermite), 2 * L, L + D, L - D, (2 * Laplacian())(pts; hermite))
        @test op(g)[b] == g[b]
    end
    @test (2 * L)(g) ≈ (2 * Laplacian())(pts; hermite)(g)
end

const BASES = (PHS(3), PHS(5), IMQ(2.0), Gaussian(2.0))
const CONDITIONS = (Neumann(), Robin(0.0, 2.0), Robin(1.0, 1.0))

@testset "Poisson solve: $(nameof(typeof(basis))), $bc" for basis in BASES, bc in CONDITIONS
    errors = map((11, 21)) do n
        pts, hermite, g = unit_square(n, bc)
        A = sparse(laplacian(pts; basis, hermite))
        rhs = ifelse.(hermite.is_boundary, g, -13 .* u.(pts))
        solution = A \ rhs
        interior = .!hermite.is_boundary
        maximum(abs, solution[interior] - u.(pts)[interior])
    end
    @info "Poisson" basis bc errors
    @test errors[2] < 0.06
    # IMQ and Gaussian stagnate under refinement at fixed ε
    @test errors[2] < (basis isa AbstractPHS ? 0.7 : 1.0) * errors[1]
end

@testset "operators with an identity or mixed term accept Neumann nodes" begin
    pts, hermite, g = unit_square(31, Neumann())
    interior = .!hermite.is_boundary
    helmholtz = (@operator ∇² + 2.0 * f)(pts; hermite)
    @test helmholtz(g)[interior] ≈ -11 .* u.(pts)[interior] rtol = 0.05
    @test mixed_partial(pts, 1, 2; hermite)(g)[interior] ≈ ∂xyu.(pts)[interior] rtol = 0.05
    @test hessian(pts; hermite)(g)[interior, 1, 2] ≈ ∂xyu.(pts)[interior] rtol = 0.05
end

@testset "a corner shared by two conditions" begin
    # Interior rows must not depend on which boundary node comes first
    pts, hermite, _ = unit_square(11, Neumann())
    bcs = map(n -> Neumann(), hermite.bc)
    normals = map(pts[hermite.is_boundary], hermite.normals) do p, n
        all(c -> c == 0 || c == 1, p) ? normalize(SVector(p[1] - 0.5, p[2] - 0.5)) : n
    end
    op = laplacian(pts; hermite = (; hermite.is_boundary, bc = bcs, normals))
    @test all(isfinite, parent(op.weights))
end

@testset "update_weights! keeps the boundary conditions" begin
    pts, hermite, g = unit_square(11, Neumann())
    for op in (laplacian(pts; hermite), gradient(pts; hermite), 2 * laplacian(pts; hermite))
        before = op(g)
        update_weights!(op)
        @test op(g) ≈ before
    end
end

@testset "Float32 points with default boundary conditions" begin
    pts, hermite, _ = unit_square(9, Neumann())
    op = laplacian(SVector{2, Float32}.(pts); hermite)
    @test eltype(op) == Float32
end
