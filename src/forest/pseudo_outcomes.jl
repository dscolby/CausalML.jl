using Statistics
using LinearAlgebra

"""
    pseudo_outcomes(ỹ, t̃, idx)

Calculate generalized random forest pseudo-outcomes for a scalar outcome
and a scalar treatment.

The function calculates pseudo-outcomes using the residualized outcome and
treatment scores within a parent node. It first estimates the local treatment
coefficient using the centered scores, then calculates an observation-level
pseudo-outcome based on the residual from that estimate.

For each observation `i` in the parent node, the pseudo-outcome is

    ρᵢ = (dᵢ / A) * (dyᵢ - dᵢ * β)

where `dyᵢ` and `dᵢ` are the centered residualized outcome and treatment
scores, respectively, `A` is the parent-node treatment second moment, and
`β` is the parent-node treatment coefficient.

# Arguments
- `ỹ::AbstractVector{<:Real}`: Residualized outcome scores.
- `t̃::AbstractVector{<:Real}`: Residualized treatment scores.
- `idx::AbstractVector{<:Integer}`: Indices identifying the observations
  belonging to the parent node.
"""
function pseudo_outcomes(
    ỹ::AbstractVector{<:Real}, t̃::AbstractVector{<:Real}, idx::AbstractVector{<:Integer}
)
    n = length(idx)
    n >= 2 || throw(ArgumentError("Parent node must contain at least two observations."))

    # Parent-node means
    ȳ, t̄ = mean(@view ỹ[idx]), mean(@view t̃[idx])

    # Centered residualized scores
    dy, dw = ỹ[idx] .- ȳ, t̃[idx] .- t̄

    # Parent-node treatment second moment
    A = mean(abs2, dw)

    A > eps(Float64) ||
        throw(ArgumentError("Insufficient treatment variation in parent node."))

    # Parent-node treatment coefficient
    β = dot(dw, dy) / sum(abs2, dw)

    # Pseudo-outcomes
    ρ = (dw ./ A) .* (dy .- dw .* β)

    return ρ
end

"""
    pseudo_outcomes(ỹ, t̃, idx)

Calculate generalized random forest pseudo-outcomes for a scalar outcome
and multiple treatments.

Each column of `t̃` represents the residualized score for one treatment
variable. The function estimates a vector of treatment coefficients using
the centered residualized treatment matrix and outcome scores within the
parent node.

The pseudo-outcome for observation `i` is

    ρᵢ = A⁻¹ dᵢ (dyᵢ - dᵢ'β)

where `dᵢ` is the centered residualized treatment vector, `dyᵢ` is the
centered residualized outcome score, `A` is the parent-node treatment
second-moment matrix, and `β` is the vector of parent-node treatment
coefficients.

# Arguments
- `ỹ::AbstractVector{<:Real}`: Residualized outcome scores.
- `t̃::AbstractMatrix{<:Real}`: Matrix of residualized treatment scores,
  with one column per treatment variable.
- `idx::AbstractVector{<:Integer}`: Indices identifying the observations
  belonging to the parent node.
"""
function pseudo_outcomes(
    ỹ::AbstractVector{<:Real}, t̃::AbstractMatrix{<:Real}, idx::AbstractVector{<:Integer}
)
    n = length(idx)
    n >= 2 || throw(ArgumentError("Parent node must contain at least two observations."))

    # Parent-node means
    ȳ = mean(ỹ[idx])
    t̄ = vec(mean(t̃[idx, :]; dims=1))

    # Centered residualized treatments
    D = t̃[idx, :] .- t̄'

    # Centered residualized outcomes
    dy = ỹ[idx] .- ȳ

    # Treatment second-moment matrix
    A = (D' * D) / n

    # Parent-node treatment coefficient
    β = A \ ((D' * dy) / n)

    # Scalar residual for each observation
    r = dy .- D * β

    # Vector-valued pseudo-outcomes
    ρ = D .* reshape(r, :, 1)

    # Apply inverse second-moment matrix
    ρ = Matrix((A \ ρ')')

    return ρ
end

"""
    pseudo_outcomes(ỹ, t̃, idx)

Calculate generalized random forest pseudo-outcomes for multiple outcomes
and a scalar treatment.

Each column of `ỹ` represents a separate residualized outcome. The function
calculates pseudo-outcomes independently for each outcome using the same
residualized treatment scores and parent-node indices.

# Arguments
- `ỹ::AbstractMatrix{<:Real}`: Matrix of residualized outcome scores,
  with one column per outcome variable.
- `t̃::AbstractVector{<:Real}`: Residualized treatment scores.
- `idx::AbstractVector{<:Integer}`: Indices identifying the observations
  belonging to the parent node.
"""
function pseudo_outcomes(
    ỹ::AbstractMatrix{<:Real}, t̃::AbstractVector{<:Real}, idx::AbstractVector{<:Integer}
)
    # Calculate pseudo-outcomes independently for each outcome
    ρ = reduce(hcat, pseudo_outcomes.(eachcol(ỹ), Ref(t̃), Ref(idx)))

    return ρ
end

"""
    pseudo_outcomes(ỹ, t̃, idx)

Calculate generalized random forest pseudo-outcomes for multiple outcomes
and multiple treatments.

Each column of `ỹ` represents a residualized outcome, and each column of
`t̃` represents a residualized treatment variable. The function calculates
the multi-treatment pseudo-outcomes independently for each outcome.

# Arguments
- `ỹ::AbstractMatrix{<:Real}`: Matrix of residualized outcome scores,
  with one column per outcome variable.
- `t̃::AbstractMatrix{<:Real}`: Matrix of residualized treatment scores,
  with one column per treatment variable.
- `idx::AbstractVector{<:Integer}`: Indices identifying the observations
  belonging to the parent node.
"""
function pseudo_outcomes(
    ỹ::AbstractMatrix{<:Real}, t̃::AbstractMatrix{<:Real}, idx::AbstractVector{<:Integer}
)
    ρ = pseudo_outcomes.(eachcol(ỹ), Ref(t̃), Ref(idx))
    ρ = cat(ρ...; dims=3)

    return ρ
end

"""
    pseudo_outcomes(ỹ, w̃, z̃, idx)

Calculate generalized random forest pseudo-outcomes for an instrumental
variables model with a scalar outcome, endogenous treatment, and instrument.

The function calculates pseudo-outcomes using the residualized outcome,
treatment, and instrument scores within a parent node.

The parent-node instrumental variables coefficient is estimated as

    β = sum(z̃ᵢ * ỹᵢ) / sum(z̃ᵢ * w̃ᵢ)

The pseudo-outcome for observation `i` is

    ρᵢ = z̃ᵢ * (ỹᵢ - β * w̃ᵢ) / A

where

    A = sum(z̃ᵢ * w̃ᵢ) / n

is the parent-node IV Jacobian.

# Arguments
- `ỹ::AbstractVector{<:Real}`: Residualized outcome scores.
- `w̃::AbstractVector{<:Real}`: Residualized endogenous treatment scores.
- `z̃::AbstractVector{<:Real}`: Residualized instrument scores.
- `idx::AbstractVector{<:Integer}`: Indices identifying the observations
  belonging to the parent node.

# Notes
The residualized scores should be constructed using out-of-sample nuisance
predictions. Interpretation of the resulting treatment effect depends on
the instrumental variables identification assumptions, including instrument
relevance and the exclusion restriction.
"""
function pseudo_outcomes(
    ỹ::AbstractVector{<:Real},
    w̃::AbstractVector{<:Real},
    z̃::AbstractVector{<:Real},
    idx::AbstractVector{<:Integer},
)
    n = length(idx)
    n >= 2 || throw(ArgumentError("Node must contain at least two observations."))

    yP = @view ỹ[idx]
    wP = @view w̃[idx]
    zP = @view z̃[idx]

    # IV Jacobian
    A = dot(zP, wP) / n

    isapprox(A, 0; atol=eps(Float64)) &&
        throw(ArgumentError("Weak or unidentified instrument in parent node."))

    # Parent-node IV estimate
    β = dot(zP, yP) / dot(zP, wP)

    # IV estimating-equation residual
    r = yP .- β .* wP

    # Scaled estimating-equation scores
    ρ = zP .* r ./ A

    return ρ
end
