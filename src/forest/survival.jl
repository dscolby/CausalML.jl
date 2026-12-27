"""
    survival_ipcw(time, censor_survival, τ; min_censor_survival=1e-6)

Construct inverse-probability-of-censoring-weighted (IPCW) survival
pseudo-outcomes at a fixed time horizon `τ`.

The pseudo-outcome for observation `i` is

    Zᵢ(τ) = I(timeᵢ > τ) / Gᵢ(τ)

where `timeᵢ` is the observed event or censoring time and `Gᵢ(τ)`
is the estimated probability of remaining uncensored through `τ`.

The resulting pseudo-outcomes can be used as outcomes in downstream
causal estimation procedures, such as residualized regression or
generalized random forests.

# Arguments
- `time`: Vector of observed event or censoring times.
- `censor_survival`: Vector of estimated censoring survival probabilities
  evaluated at `τ`.
- `τ`: Time horizon at which survival is evaluated.
- `min_censor_survival`: Minimum permitted censoring survival probability.
  Values below this threshold raise an `ArgumentError` to avoid excessively
  large IPCW weights. Defaults to `1e-6`.

# Notes
The IPCW construction relies on conditional independent censoring and
positivity: the probability of remaining uncensored through `τ` must be
positive conditional on the variables used to estimate the censoring
distribution.
"""
function survival_ipcw(
    time::AbstractVector{<:Real},
    censor_survival::AbstractVector{<:Real},
    τ::Real;
    min_censor_survival::Real=1e-6,
)
    length(time) == length(censor_survival) ||
        throw(DimensionMismatch("Input lengths must match."))

    all(censor_survival .>= min_censor_survival) ||
        throw(ArgumentError("Censoring survival probability is too small."))

    return Float64.(time .> τ) ./ censor_survival
end

"""
    rmst_ipcw(time, censor_survival, grid; min_censor_survival=1e-6)

Construct inverse-probability-of-censoring-weighted (IPCW) restricted
mean survival time (RMST) pseudo-outcomes by numerically integrating
IPCW survival indicators over a specified time grid.

For observation `i`, the pseudo-outcome is

    Zᵢ = ∫₀ᴸ I(timeᵢ > t) / Gᵢ(t) dt

where `L` is the final point in `grid` and `Gᵢ(t)` is the estimated
probability of remaining uncensored through time `t`.

The integral is approximated using the trapezoidal rule.

The resulting pseudo-outcomes can be used as outcomes in downstream
causal estimation procedures, such as residualized regression or
generalized random forests.

# Arguments
- `time`: Vector of observed event or censoring times.
- `censor_survival`: Matrix of estimated censoring survival probabilities.
  Rows correspond to observations and columns correspond to the time points
  in `grid`.
- `grid`: Strictly increasing vector of time points at which censoring
  survival probabilities are evaluated. Must contain at least two points
  and start at zero.
- `min_censor_survival`: Minimum permitted censoring survival probability.
  Values below this threshold raise an `ArgumentError` to avoid excessively
  large IPCW weights. Defaults to `1e-6`.

# Notes
The integration horizon is `grid[end]`. The censoring survival probabilities
should be estimated conditional on the variables needed to make censoring
independent of the event time, and should satisfy positivity over the
integration interval.
"""
function rmst_ipcw(
    time::AbstractVector{<:Real},
    censor_survival::AbstractMatrix{<:Real},
    grid::AbstractVector{<:Real};
    min_censor_survival::Real=1e-6,
)
    n = length(time)
    length(grid) >= 2 || throw(ArgumentError("Grid needs at least two points."))

    size(censor_survival) == (n, length(grid)) ||
        throw(DimensionMismatch("censor_survival must have size (n, length(grid))."))

    all(diff(grid) .> 0) || throw(ArgumentError("Grid must be strictly increasing."))

    grid[1] == 0 || throw(ArgumentError("Grid must start at zero."))

    all(censor_survival .>= min_censor_survival) ||
        throw(ArgumentError("Censoring survival probability is too small."))

    # Trapezoidal integration weights
    Δ = diff(grid)
    weights = similar(grid, Float64)

    weights[1] = Δ[1] / 2
    weights[end] = Δ[end] / 2

    for j in 2:(length(grid) - 1)
        weights[j] = (grid[j + 1] - grid[j - 1]) / 2
    end

    # IPCW survival indicators, one column per time point
    survival_scores = Float64.(reshape(time, :, 1) .> reshape(grid, 1, :))
    survival_scores = survival_scores ./ censor_survival

    return survival_scores * weights
end
