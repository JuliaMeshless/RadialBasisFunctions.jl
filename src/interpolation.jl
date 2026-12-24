"""
    struct Interpolator

Construct a radial basis interpolation.
"""
struct Interpolator{X, Y, R, M, RB, MB}
    x::X
    y::Y
    rbf_weights::R
    monomial_weights::M
    rbf_basis::RB
    monomial_basis::MB
end

"""
    Interpolator(x, y; basis=PHS(3; poly_deg=2))
    Interpolator(x, y, basis)

Construct a radial basis interpolator of the values `y` at the distinct points `x`. Call it
with a point or a vector of points.

See also: [`regrid`](@ref) for local stencil-based interpolation between point sets.
"""
function Interpolator(x::AbstractVector, y, basis::AbstractRadialBasis)
    x = _to_cpu(x)
    dim = length(first(x))
    k = length(x)  # number of data in influence/support domain
    npoly = binomial(dim + basis.poly_deg, basis.poly_deg)
    _check_stencil_size(k, dim, basis.poly_deg)
    allunique(x) || throw(
        ArgumentError(
            "interpolation points must be distinct; two points at the same location make " *
                "the system singular"
        )
    )
    n = k + npoly
    mon = MonomialBasis(dim, basis.poly_deg)
    data_type = promote_type(eltype(first(x)), eltype(y))
    A = Symmetric(zeros(data_type, n, n))
    _build_collocation_matrix!(A, x, basis, mon, k)
    b = vcat(y, zeros(data_type, npoly))
    # Bunch-Kaufman as in _solve_system!: A is symmetric indefinite (zero polynomial
    # block), and generic `A \ b` hits Union-typed factorize(), breaking Enzyme (#150)
    w = bunchkaufman!(A, true) \ b
    all(isfinite, w) || throw(SingularException(0))
    return Interpolator(x, y, w[1:k], w[(k + 1):end], basis, mon)
end

function (rbfi::Interpolator)(x::T) where {T}
    rbf = zero(eltype(T))
    @inbounds for i in eachindex(rbfi.rbf_weights)
        rbf += rbfi.rbf_weights[i] * rbfi.rbf_basis(x, rbfi.x[i])
    end

    poly = zero(eltype(T))
    if !isempty(rbfi.monomial_weights)
        poly = LinearAlgebra.dot(rbfi.monomial_weights, rbfi.monomial_basis(x))
    end
    return rbf + poly
end

Interpolator(x::AbstractVector, y; basis::AbstractRadialBasis = PHS()) = Interpolator(x, y, basis)

(rbfi::Interpolator)(x::AbstractVector{<:AbstractVector}) = map(rbfi, x)

# ============================================================================
# Adapt.jl support (GPU array conversion)
# ============================================================================

function Adapt.adapt_structure(to, interp::Interpolator)
    return Interpolator(
        Adapt.adapt(to, interp.x),
        Adapt.adapt(to, interp.y),
        Adapt.adapt(to, interp.rbf_weights),
        Adapt.adapt(to, interp.monomial_weights),
        interp.rbf_basis,
        interp.monomial_basis,
    )
end

# pretty printing
function Base.show(io::IO, op::Interpolator)
    println(io, "Interpolator")
    println(io, "├─Input type: ", eltype(op.x))
    println(io, "├─Output type: ", eltype(op.y))
    println(io, "├─Number of points: ", length(op.x))
    return print(
        io,
        "└─Basis: ",
        print_basis(op.rbf_basis),
        " with degree $(degree(op.monomial_basis)) Monomial",
    )
end
