# ============================================================================
# Derivatives shared by all built-in bases
# ============================================================================
#
# Every built-in basis is radial, so with Δ = x - xᵢ its Cartesian derivatives follow from
# three scalar functions of r:
#
#   f₁ = φ'/r,   f₂ = f₁'/r,   f₃ = f₂'/r
#
#   ∂ₐφ     = Δₐ f₁
#   ∂ₐᵦφ    = δₐᵦ f₁ + ΔₐΔᵦ f₂
#   ∂ₐᵦ꜀φ   = (δₐᵦΔ꜀ + δₐ꜀Δᵦ + δᵦ꜀Δₐ) f₂ + ΔₐΔᵦΔ꜀ f₃

"""
    _radial_factors(basis, r²) -> (f₁, f₂, f₃)

The scalar factors above. At r = 0 all three are zero for polyharmonic splines: whatever
does not vanish there is singular, and every use multiplies by Δ or is regularized to zero.
"""
function _radial_factors(::P, r²) where {P <: AbstractPHS}
    iszero(r²) && return (zero(r²), zero(r²), zero(r²))
    n = _phs_order(P)
    r = sqrt(r²)
    f₁ = n * r^(n - 2)
    f₂ = (n - 2) * f₁ / r²
    f₃ = (n - 4) * f₂ / r²
    return (f₁, f₂, f₃)
end

function _radial_factors(basis::Gaussian, r²)
    c = -2 * basis.ε^2
    f₁ = c * exp(-basis.ε^2 * r²)
    return (f₁, c * f₁, c^2 * f₁)
end

function _radial_factors(basis::IMQ, r²)
    ε² = basis.ε^2
    s = ε² * r² + 1
    f₁ = -ε² / sqrt(s^3)
    f₂ = -3 * ε² * f₁ / s
    f₃ = -5 * ε² * f₂ / s
    return (f₁, f₂, f₃)
end

_phs_order(::Type{<:PHS1}) = 1
_phs_order(::Type{<:PHS3}) = 3
_phs_order(::Type{<:PHS5}) = 5
_phs_order(::Type{<:PHS7}) = 7

# ----------------------------------------------------------------------------
# Normal-derivative forms ℒφ(x, xᵢ, n) = ℒ(-n ⋅ ∇φ), the derivative along n taken at xᵢ.
# Hermite stencils need them at Neumann and Robin nodes.
# ----------------------------------------------------------------------------

# The function value itself: Identity and Regrid return the basis as their action
(basis::AbstractRadialBasis)(x, xᵢ, normal) = -LinearAlgebra.dot(normal, ∇(basis)(x, xᵢ))

function (op::∂{<:Union{Gaussian, IMQ}})(x, xᵢ, normal)
    Δ = x .- xᵢ
    f₁, f₂, _ = _radial_factors(op.basis, sum(abs2, Δ))
    return -(normal[op.dim] * f₁ + Δ[op.dim] * LinearAlgebra.dot(normal, Δ) * f₂)
end

function (op::∇{<:Union{Gaussian, IMQ}})(x, xᵢ, normal)
    Δ = x .- xᵢ
    f₁, f₂, _ = _radial_factors(op.basis, sum(abs2, Δ))
    return -(normal .* f₁ .+ Δ .* (LinearAlgebra.dot(normal, Δ) * f₂))
end

function (op::∂²{<:Union{Gaussian, IMQ}})(x, xᵢ, normal)
    return _mixed_normal(op.basis, op.dim, op.dim, x, xᵢ, normal)
end

function (op::∇²{<:Union{Gaussian, IMQ}})(x, xᵢ, normal)
    Δ = x .- xᵢ
    r² = sum(abs2, Δ)
    _, f₂, f₃ = _radial_factors(op.basis, r²)
    return -LinearAlgebra.dot(normal, Δ) * ((length(x) + 2) * f₂ + r² * f₃)
end

function (op::∂mixed{<:Union{AbstractPHS, Gaussian, IMQ}})(x, xᵢ, normal)
    return _mixed_normal(op.basis, op.dim1, op.dim2, x, xᵢ, normal)
end

function _mixed_normal(basis, a::Int, b::Int, x, xᵢ, normal)
    Δ = x .- xᵢ
    _, f₂, f₃ = _radial_factors(basis, sum(abs2, Δ))
    nΔ = LinearAlgebra.dot(normal, Δ)
    return -(((a == b) * nΔ + Δ[a] * normal[b] + Δ[b] * normal[a]) * f₂ + Δ[a] * Δ[b] * nΔ * f₃)
end
