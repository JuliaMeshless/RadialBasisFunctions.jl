module RadialBasisFunctionsLuxCoreExt

using RadialBasisFunctions: RadialBasisFunctions, AbstractRadialBasis, Gaussian, IMQ, RBFLayer
using LuxCore: AbstractLuxLayer, LuxCore
using Random: AbstractRNG

# --- Struct ---

# The public name RBFLayer is a function owned by the parent module, because a type defined
# in an extension cannot be reached with `using`.
struct RBFLayerImpl{B <: AbstractRadialBasis, F1, F2} <: AbstractLuxLayer
    in_dims::Int
    num_centers::Int
    out_dims::Int
    basis::B
    use_bias::Bool
    learn_centers::Bool
    learn_shape::Bool
    init_centers::F1
    init_weight::F2
end

_default_init_centers(rng, dims...) = randn(rng, Float32, dims...) .* 0.5f0
_default_init_weight(rng, dims...) =
    (randn(rng, Float32, dims...) .* Float32(sqrt(2.0f0 / sum(dims))))

const ShapedBasis = Union{Gaussian, IMQ}

function RadialBasisFunctions.RBFLayer(
        in_dims::Integer,
        num_centers::Integer,
        out_dims::Integer;
        basis::AbstractRadialBasis = Gaussian(),
        use_bias::Bool = true,
        learn_centers::Bool = true,
        learn_shape::Bool = basis isa ShapedBasis,
        init_centers = _default_init_centers,
        init_weight = _default_init_weight,
    )
    in_dims > 0 || throw(ArgumentError("in_dims must be > 0, got $in_dims"))
    num_centers > 0 || throw(ArgumentError("num_centers must be > 0, got $num_centers"))
    out_dims > 0 || throw(ArgumentError("out_dims must be > 0, got $out_dims"))
    if learn_shape && !(basis isa ShapedBasis)
        throw(ArgumentError("$(nameof(typeof(basis))) has no shape parameter to learn"))
    end
    applicable(basis, 1.0f0) || throw(
        ArgumentError(
            "RBFLayer evaluates the basis on squared distances; define " *
                "(basis::$(nameof(typeof(basis))))(r²)"
        )
    )
    return RBFLayerImpl(
        Int(in_dims), Int(num_centers), Int(out_dims), basis, use_bias, learn_centers,
        learn_shape, init_centers, init_weight,
    )
end

function RadialBasisFunctions.RBFLayer(
        mapping::Pair{<:Pair{<:Integer, <:Integer}, <:Integer}; kwargs...
    )
    (in_dims, num_centers), out_dims = mapping
    return RBFLayer(in_dims, num_centers, out_dims; kwargs...)
end

function Base.show(io::IO, l::RBFLayerImpl)
    print(io, "RBFLayer($(l.in_dims) => $(l.num_centers) => $(l.out_dims)")
    print(io, ", basis=$(nameof(typeof(l.basis)))")
    l.use_bias || print(io, ", use_bias=false")
    l.learn_centers || print(io, ", learn_centers=false")
    l.basis isa ShapedBasis && !l.learn_shape && print(io, ", learn_shape=false")
    return print(io, ")")
end

# --- Initialization ---

function LuxCore.initialparameters(rng::AbstractRNG, l::RBFLayerImpl)
    ps = (; weight = l.init_weight(rng, l.out_dims, l.num_centers))
    if l.learn_centers
        ps = (; ps..., centers = l.init_centers(rng, l.in_dims, l.num_centers))
    end
    if l.basis isa ShapedBasis && l.learn_shape
        ps = (;
            ps...,
            log_shape = fill(_inverse_softplus(Float32(l.basis.ε)), l.num_centers),
        )
    end
    if l.use_bias
        ps = (; ps..., bias = zeros(Float32, l.out_dims))
    end
    return ps
end

function LuxCore.initialstates(rng::AbstractRNG, l::RBFLayerImpl)
    st = (;)
    if !l.learn_centers
        st = (; st..., centers = l.init_centers(rng, l.in_dims, l.num_centers))
    end
    if l.basis isa ShapedBasis && !l.learn_shape
        st = (;
            st...,
            log_shape = fill(_inverse_softplus(Float32(l.basis.ε)), l.num_centers),
        )
    end
    return st
end

LuxCore.setup(rng::AbstractRNG, l::RBFLayerImpl) =
    (LuxCore.initialparameters(rng, l), LuxCore.initialstates(rng, l))

# --- Forward pass ---

function (l::RBFLayerImpl)(x::AbstractMatrix, ps, st)
    centers = l.learn_centers ? ps.centers : st.centers
    log_shape = if l.basis isa ShapedBasis
        l.learn_shape ? ps.log_shape : st.log_shape
    else
        nothing
    end

    D2 = _pairwise_sq_euclidean(centers, x)
    Phi = _rbf_activate(l.basis, D2, log_shape)
    y = ps.weight * Phi
    if l.use_bias
        y = y .+ ps.bias
    end
    return y, st
end

function (l::RBFLayerImpl)(x::AbstractVector, ps, st)
    y, st = l(reshape(x, :, 1), ps, st)
    return vec(y), st
end

# --- Pairwise squared Euclidean distance ---

function _pairwise_sq_euclidean(C::AbstractMatrix, X::AbstractMatrix)
    # Out of place, so AD backends that reject mutation (Zygote) can differentiate it
    D2 = sum(abs2, C; dims = 1)' .+ sum(abs2, X; dims = 1) .- 2 .* (C' * X)
    return max.(D2, zero(eltype(D2)))
end

# --- Activation functions ---

function _rbf_activate(::Gaussian, D2::AbstractMatrix, log_shape)
    eps2 = _softplus.(log_shape) .^ 2
    return @. exp(-eps2 * D2)
end

function _rbf_activate(::IMQ, D2::AbstractMatrix, log_shape)
    eps2 = _softplus.(log_shape) .^ 2
    return @. 1 / sqrt(eps2 * D2 + 1)
end

# The offset keeps the gradient of √r² finite where a sample sits on a center
_rbf_activate(basis::AbstractRadialBasis, D2::AbstractMatrix, ::Nothing) =
    basis.(D2 .+ eps(eltype(D2)))

# --- Utilities ---

_softplus(x) = x > 20 ? x : log1p(exp(x))
_inverse_softplus(y) = y > 20 ? y : log(expm1(y))

end
