"""
    RBFLayer(in_dims, num_centers, out_dims; kwargs...)
    RBFLayer((in_dims => num_centers) => out_dims; kwargs...)

Radial basis function network layer for [Lux.jl](https://github.com/LuxDL/Lux.jl):
`y = W * Φ(x) + b` with `Φᵢ(x) = φ(‖x - cᵢ‖)`.

Available once Lux (or LuxCore) is loaded.

# Arguments
- `in_dims`: Input dimension
- `num_centers`: Number of centers (hidden neurons)
- `out_dims`: Output dimension

# Keyword Arguments
- `basis = Gaussian()`: The radial basis, an instance as everywhere else in the package. The
  `ε` of `Gaussian` and `IMQ` is the initial shape parameter of every center. `poly_deg` has
  no effect: the layer has no polynomial term. Any other basis needs a method taking the
  squared distance, `basis(r²)`.
- `use_bias = true`: Add the bias `b`
- `learn_centers = true`: Train the centers `cᵢ`
- `learn_shape`: Train one `ε` per center. Defaults to `true` for `Gaussian` and `IMQ`; other
  bases have no shape parameter.
- `init_centers`, `init_weight`: Initializers `(rng, dims...) -> Array`

# Examples
```julia
using RadialBasisFunctions, Lux, Random

layer = RBFLayer(2, 50, 1; basis = IMQ(3.0))
ps, st = Lux.setup(Random.default_rng(), layer)
y, st = layer(rand(Float32, 2, 16), ps, st)
```
"""
function RBFLayer end

function _rbf_layer_hint(io, exc, argtypes, kwargs)
    if exc.f === RBFLayer && isempty(methods(RBFLayer))
        print(io, "\nRBFLayer needs Lux: run `using Lux` (or `using LuxCore`) first.")
    end
    return nothing
end
