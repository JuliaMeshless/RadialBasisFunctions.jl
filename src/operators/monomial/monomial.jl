"""
    ℒMonomialBasis{Dim,Deg,F}

A differentiated `MonomialBasis`: wraps an in-place evaluator `f(b, x)` that fills `b`
with the operator applied to each monomial term at `x`.

This is the monomial half of the package's two basis-differentiation protocols: for
`MonomialBasis`, `∂`/`∇`/`∂²`/`∇²`/`H`/`∂mixed` are factory functions returning an
`ℒMonomialBasis`, whereas for `AbstractRadialBasis` the same names are functor structs
(see `src/basis/basis.jl`). Operator actions such as `(op::Partial)(basis)` are written
once and serve both protocols.
"""
struct ℒMonomialBasis{Dim, Deg, F <: Function}
    f::F
    function ℒMonomialBasis(dim::T, deg::T, f) where {T <: Int}
        if deg < -1
            throw(ArgumentError("Monomial basis degree must be ≥ -1 (-1 is the empty basis), got $deg"))
        end
        return new{dim, deg, typeof(f)}(f)
    end
end
function (ℒmon::ℒMonomialBasis{Dim, Deg})(x) where {Dim, Deg}
    b = ones(_get_underlying_type(x), binomial(Dim + Deg, Dim))
    ℒmon(b, x)
    return b
end
(m::ℒMonomialBasis)(b, x) = m.f(b, x)

degree(::ℒMonomialBasis{Dim, Deg}) where {Dim, Deg} = Deg
dim(::ℒMonomialBasis{Dim, Deg}) where {Dim, Deg} = Dim

# include partial definitions for monomials
include("partial.jl")
∂(mb::MonomialBasis, differentiation_dim::Int) = ∂(mb, Val(differentiation_dim))
∂²(mb::MonomialBasis, differentiation_dim::Int) = ∂²(mb, Val(differentiation_dim))

∂(basis::MonomialBasis, ::Val{N}) where {N} = _∂(basis, 1, Val(N))
∂²(basis::MonomialBasis, ::Val{N}) where {N} = _∂(basis, 2, Val(N))

# Every derivative of the empty basis is the empty basis
_empty_ℒmonomial(dim::Int) = ℒMonomialBasis(dim, -1, _empty_monomial_basis)
∂(::MonomialBasis{Dim, -1}, ::Int) where {Dim} = _empty_ℒmonomial(Dim)
∂²(::MonomialBasis{Dim, -1}, ::Int) where {Dim} = _empty_ℒmonomial(Dim)
∂mixed(::MonomialBasis{Dim, -1}, ::Int, ::Int) where {Dim} = _empty_ℒmonomial(Dim)

function ∂mixed(m::MonomialBasis, dim1::Int, dim2::Int)
    dim1 == dim2 && return ∂²(m, dim1)
    return _∂mixed(m, dim1, dim2)
end

function _∂mixed(m::MonomialBasis{Dim, Deg}, dim1::Int, dim2::Int) where {Dim, Deg}
    me = ∂exponents_mixed(m, dim1, dim2)
    ids = monomial_recursive_list(m, me)
    basis! = build_monomial_basis(ids, me.coeffs)
    return ℒMonomialBasis(Dim, Deg, basis!)
end

function ∂exponents_mixed(::MonomialBasis{Dim, Deg}, dim1::T, dim2::T) where {Dim, Deg, T <: Int}
    ex = collect(Vector{Int}, multiexponents(Dim + 1, Deg))
    N = binomial(Dim + Deg, Deg)
    e = [zeros(Int, N) for _ in 1:Dim]
    for i in 1:(Dim), j in 1:N
        e[i][j] = ex[j][i]
    end
    c = ones(T, length(e[dim1]))
    ∂exponents!(e, c, 1, dim1)
    ∂exponents!(e, c, 1, dim2)
    return Monomial(e, c)
end

function H(m::MonomialBasis{Dim, Deg}) where {Dim, Deg}
    n_unique = _num_sym(Dim)
    return ntuple(n_unique) do k
        i, j = _kth_sym_pair(k, Dim)
        ∂mixed(m, i, j)
    end
end

function _∂(m::MonomialBasis{Dim, Deg}, order::Int, ::Val{N}) where {Dim, Deg, N}
    me = ∂exponents(m, order, N)
    ids = monomial_recursive_list(m, me)
    basis! = build_monomial_basis(ids, me.coeffs)
    return ℒMonomialBasis(Dim, Deg, basis!)
end

function ∇(m::MonomialBasis{Dim, Deg}) where {Dim, Deg}
    ∂¹_ops = ntuple(dim -> ∂(m, dim), Dim)
    function basis!(b, x)
        for (i, ∂¹!) in enumerate(∂¹_ops)
            ∂¹!(view(b, :, i), x)
        end
        return nothing
    end
    return ℒMonomialBasis(Dim, Deg, basis!)
end

function ∇²(m::MonomialBasis{Dim, Deg}) where {Dim, Deg}
    ∂²_ops = ntuple(dim -> ∂²(m, dim), Dim)
    function basis!(b, x)
        cache = ones(eltype(x), size(b))
        b .= zero(eltype(x))
        for ∂²! in ∂²_ops
            ∂²!(cache, x)
            b .+= cache
        end
        return nothing
    end
    return ℒMonomialBasis(Dim, Deg, basis!)
end

struct Monomial{E, C}
    exponents::E
    coeffs::C
end

function build_monomial_basis(ids::Vector{Vector{Vector{T}}}, c::Vector{T}) where {T <: Int}
    function basis!(db::AbstractVector{B}, x::AbstractVector) where {B}
        db .= one(eltype(x))
        _monomial_products!(db, ids, x)
        db .*= c
        return nothing
    end
    return basis!
end

function ∂exponents(::MonomialBasis{Dim, Deg}, order::T, dim::T) where {Dim, Deg, T <: Int}
    ex = collect(Vector{Int}, multiexponents(Dim + 1, Deg))
    N = binomial(Dim + Deg, Deg)
    e = [zeros(Int, N) for _ in 1:Dim]
    for i in 1:(Dim), j in 1:N
        e[i][j] = ex[j][i]
    end
    c = ones(T, length(e[dim]))
    ∂exponents!(e, c, order, dim)
    return Monomial(e, c)
end

function ∂exponents!(e, c, order::Int, dim::Int)
    order == 0 && return nothing
    for i in eachindex(e[dim])
        e[dim][i] == 0 && (c[i] = 0)
        if e[dim][i] > 0
            c[i] *= e[dim][i]
            e[dim][i] -= 1
        end
    end
    return ∂exponents!(e, c, order - 1, dim)
end

function monomial_recursive_list(::MonomialBasis{Dim, Deg}, me::Monomial) where {Dim, Deg}
    return Vector{Vector{Int}}[
        Vector{Int}[findall(x -> x >= i, me.exponents[j]) for i in 1:(Deg)] for j in 1:(Dim)
    ]
end

function monomial_recursive_list(m::MonomialBasis, me::Vector{<:Monomial})
    return [monomial_recursive_list(m, me[i]) for i in eachindex(me)]
end

function Base.show(io::IO, ::ℒMonomialBasis{Dim, Deg}) where {Dim, Deg}
    return print(io, "ℒMonomialBasis of degree $(Deg) in $(Dim) dimensions")
end
