# The accuracy tests elsewhere barely see the RBF part of a stencil: with polynomial
# augmentation, scaling ∇²φ by -1 changes their error by a few thousandths of a percent. Here
# one stencil is solved from scratch, with every derivative taken by ForwardDiff, so a wrong
# constant in any basis derivative shows up in the weights at full size.
using RadialBasisFunctions
import RadialBasisFunctions as RBF
using ForwardDiff
using LinearAlgebra
using StaticArraysCore
using Random: MersenneTwister
using Test

# φ as a function of r², written independently of the package
const PROFILES = (
    PHS(3; poly_deg = 1) => s -> s^(3 / 2), PHS(5; poly_deg = 2) => s -> s^(5 / 2),
    PHS(7; poly_deg = 3) => s -> s^(7 / 2), IMQ(1.7; poly_deg = 1) => s -> 1 / sqrt(1 + 1.7^2 * s),
    Gaussian(1.7; poly_deg = 0) => s -> exp(-1.7^2 * s),
)

exponents(D, deg) = filter(e -> sum(e) <= deg, vec(collect(Iterators.product(ntuple(_ -> 0:deg, D)...))))

function reference_weights(L, φ, x, e, deg)
    D, k = length(e), length(x)
    monomials = [p -> prod(p .^ ex) for ex in exponents(D, deg)]
    P = [m(xᵢ - e) for xᵢ in x, m in monomials]
    Φ = [φ(sum(abs2, a - b)) for a in x, b in x]
    A = [Φ P; P' zeros(length(monomials), length(monomials))]
    rhs = [
        [L(p -> φ(sum(abs2, p - xᵢ)), e) for xᵢ in x]
        [L(p -> m(p - e), e) for m in monomials]
    ]
    return (A \ rhs)[1:k]
end

grad(f, p) = ForwardDiff.gradient(f, p)
hess(f, p) = ForwardDiff.hessian(f, p)

@testset "$(D)D $(RBF.print_basis(basis)): $name" for D in (2, 3),
        (basis, φ) in PROFILES,
        (name, ℒ, L) in (
            ("∂₁", Partial(1, 1), (f, p) -> grad(f, p)[1]),
            ("∂²₂", Partial(2, 2), (f, p) -> hess(f, p)[2, 2]),
            ("∂²₁₂", MixedPartial(1, 2), (f, p) -> hess(f, p)[1, 2]),
            ("∇²", Laplacian(), (f, p) -> tr(hess(f, p))),
            ("v⋅∇", Directional{D}(collect(1.0:D)), (f, p) -> dot(1:D, grad(f, p))),
            ("∇² + 2f", Laplacian() + 2 * Identity(), (f, p) -> tr(hess(f, p)) + 2 * f(p)),
        )

    x = rand(MersenneTwister(41), SVector{D, Float64}, 24)
    e = SVector(ntuple(i -> 0.4 + 0.05i, D))
    op = ℒ(x; eval_points = [e], basis, adjl = [collect(1:24)])
    expected = reference_weights(L, φ, x, e, basis.poly_deg)
    @test vec(parent(op.weights)) ≈ expected rtol = 1.0e-6
end
