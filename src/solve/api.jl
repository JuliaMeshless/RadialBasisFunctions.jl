using KernelAbstractions: CPU, get_backend

# ============================================================================
# Entry Points from Operators
# ============================================================================

"""
    _build_weights(ℒ, op)

Entry point from operator construction.
Extracts configuration from operator and routes to appropriate implementation.
"""
function _build_weights(ℒ, op)
    data = op.data
    eval_points = op.eval_points
    adjl = op.adjl
    basis = op.basis
    isnothing(op.hermite) &&
        return _build_weights(ℒ, data, eval_points, adjl, basis; device = op.device)
    (; is_boundary, bc, normals) = op.hermite
    return _build_weights(
        ℒ, data, eval_points, adjl, basis, is_boundary, bc, normals; device = op.device
    )
end

"""
    _build_weights(ℒ, data, eval_points, adjl, basis)

Apply operator to basis functions and route to weight computation.
"""
function _build_weights(ℒ, data, eval_points, adjl, basis; device = CPU())
    if !_has_basis_action(ℒ)
        return _build_termwise(ℒ, data, eval_points, adjl, basis; device = device)
    end
    dim = length(first(data))

    # Build monomial basis and apply operator
    mon = MonomialBasis(dim, basis.poly_deg)
    ℒmon = ℒ(mon)
    ℒrbf = ℒ(basis)

    return _build_weights(
        data, eval_points, adjl, basis, ℒrbf, ℒmon, mon;
        centered = _translation_invariant(ℒ), device = device,
    )
end

# ============================================================================
# Standard Path (No Boundary Conditions)
# ============================================================================

"""
    _build_weights(data, eval_points, adjl, basis, ℒrbf, ℒmon, mon;
                  centered=false, device=CPU())

Build weights for interior-only problems (no boundary conditions).
Creates empty BoundaryData to indicate all interior points.
"""
function _build_weights(
        data, eval_points, adjl, basis, ℒrbf, ℒmon, mon; centered::Bool = false, device = CPU()
    )
    # Create empty boundary data for interior-only case
    TD = eltype(first(data))
    is_boundary = fill(false, max(length(data), length(eval_points)))
    boundary_conditions = BoundaryCondition{TD}[]
    normals = similar(data, 0)
    boundary_data = BoundaryData(is_boundary, boundary_conditions, normals)

    return build_stencil_weights(
        data,
        eval_points,
        adjl,
        basis,
        ℒrbf,
        ℒmon,
        mon,
        boundary_data;
        centered = centered,
        device = device,
    )
end

# ============================================================================
# Hermite Path (With Boundary Conditions)
# ============================================================================

_supports_normal_form(f, x, n) = applicable(f, x, x, n)
_supports_normal_form(fs::Tuple, x, n) = all(f -> _supports_normal_form(f, x, n), fs)

function _check_normal_form_support(ℒrbf, basis, data, boundary_conditions, normals)
    needs_normal = any(!is_dirichlet, boundary_conditions)
    if needs_normal && !_supports_normal_form(ℒrbf, first(data), first(normals))
        throw(
            ArgumentError(
                "Neumann/Robin boundary conditions require the operator's basis action to " *
                    "support the normal-derivative form ℒrbf(x, xᵢ, normal), which is not " *
                    "implemented for $(typeof(ℒrbf)) with $(nameof(typeof(basis))). Every " *
                    "built-in operator and basis has one; a custom action needs a " *
                    "three-argument method returning ℒ applied to -n ⋅ ∇φ.",
            ),
        )
    end
    return nothing
end

function _validate_boundary_inputs(data, is_boundary, boundary_conditions, normals)
    if length(is_boundary) != length(data)
        throw(
            DimensionMismatch(
                "length(is_boundary) = $(length(is_boundary)) must equal the number of " *
                    "data points ($(length(data)))",
            ),
        )
    end
    n_boundary = count(is_boundary)
    if length(boundary_conditions) != n_boundary || length(normals) != n_boundary
        throw(
            DimensionMismatch(
                "boundary_conditions ($(length(boundary_conditions))) and normals " *
                    "($(length(normals))) must each have one entry per boundary point " *
                    "(count(is_boundary) = $n_boundary)",
            ),
        )
    end
    any(is_internal, boundary_conditions) && throw(
        ArgumentError(
            "Internal() marks interior points and imposes no condition; boundary points " *
                "need Dirichlet(), Neumann() or Robin(α, β)"
        )
    )
    for (bc, n) in zip(boundary_conditions, normals)
        if !iszero(β(bc)) && iszero(n)
            throw(ArgumentError("Neumann and Robin boundary points need a nonzero normal"))
        end
    end
    return nothing
end

"""
    _build_weights(data, eval_points, adjl, basis, ℒrbf, ℒmon, mon,
                  is_boundary, boundary_conditions, normals;
                  centered=false, device=CPU())

Build weights for problems with boundary conditions using Hermite interpolation.
Boundary points get an identity row, interior points a full stencil.
"""
function _build_weights(
        data,
        eval_points,
        adjl,
        basis,
        ℒrbf,
        ℒmon,
        mon,
        is_boundary::AbstractVector{Bool},
        boundary_conditions::AbstractVector{<:BoundaryCondition},
        normals::AbstractVector{<:AbstractVector};
        centered::Bool = false,
        device = CPU(),
    )
    # Identity rows assume eval index i IS data index i: both the classification and the
    # stored identity entry index data-length arrays by eval_idx.
    if eval_points !== data && eval_points != data
        throw(
            ArgumentError(
                "Hermite (boundary-condition) operators require eval_points to be the " *
                    "same point set as data; got different point sets."
            )
        )
    end
    _validate_boundary_inputs(data, is_boundary, boundary_conditions, normals)
    _check_normal_form_support(ℒrbf, basis, data, boundary_conditions, normals)
    # Dirichlet() is Float64 by default; the stencil solve needs the points' precision
    TD = eltype(first(data))
    boundary_data = BoundaryData(
        is_boundary,
        BoundaryCondition{TD}[BoundaryCondition(TD(α(bc)), TD(β(bc))) for bc in boundary_conditions],
        # `map` over an empty vector has no element type to go by
        isempty(normals) ? similar(data, 0) : map(n -> TD.(n), normals),
    )
    return build_stencil_weights(
        data,
        eval_points,
        adjl,
        basis,
        ℒrbf,
        ℒmon,
        mon,
        boundary_data;
        centered = centered,
        device = device,
    )
end

"""
    _build_weights(ℒ, data, eval_points, adjl, basis,
                  is_boundary, boundary_conditions, normals)

Generic Hermite dispatcher for operators.
Applies operator to basis and routes to Hermite weight computation.

This eliminates repetitive _build_weights methods across operator files.
Note: Type constraint removed to avoid circular dependency with operators.jl
"""
function _build_weights(
        ℒ,  # Any operator type
        data::AbstractVector,
        eval_points::AbstractVector,
        adjl::AbstractVector,
        basis::AbstractRadialBasis,
        is_boundary::AbstractVector{Bool},
        boundary_conditions::AbstractVector{<:BoundaryCondition},
        normals::AbstractVector{<:AbstractVector};
        device = CPU(),
    )
    if !_has_basis_action(ℒ)
        return _build_termwise(
            ℒ, data, eval_points, adjl, basis, is_boundary, boundary_conditions, normals;
            device = device,
        )
    end
    dim = length(first(data))
    mon = MonomialBasis(dim, basis.poly_deg)
    ℒmon = ℒ(mon)
    ℒrbf = ℒ(basis)

    return _build_weights(
        data,
        eval_points,
        adjl,
        basis,
        ℒrbf,
        ℒmon,
        mon,
        is_boundary,
        boundary_conditions,
        normals;
        centered = _translation_invariant(ℒ),
        device = device,
    )
end
