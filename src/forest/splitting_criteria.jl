using Statistics

"""
    validate_treatment_groups(treatment, outcome; min_per_group=1)

Validate binary treatment coding and the number of observations in each group.
"""
function validate_treatment_groups(
    treatment::AbstractVector{<:Real},
    outcome::AbstractVector{<:Real};
    min_per_group::Integer=1,
)
    length(treatment) == length(outcome) ||
        throw(DimensionMismatch("Treatment and outcome lengths must match."))

    min_per_group >= 1 || throw(ArgumentError("min_per_group must be positive."))

    all(x -> x == 0 || x == 1, treatment) ||
        throw(ArgumentError("Treatment must be binary and coded as 0 and 1."))

    n_treated, n_control = count(==(1), treatment), count(==(0), treatment)

    n_treated >= min_per_group || throw(ArgumentError("Insufficient treated observations."))
    n_control >= min_per_group || throw(ArgumentError("Insufficient control observations."))

    return nothing
end

"""
    emse_gain(p, y_left, y_right, t_left, t_right, n_tr, n_est)

Calculate the gain in expected mean squared error (EMSE) for a proposed split.

The criterion compares the parent-node EMSE with the weighted average
of the two child-node EMSE values.

# Arguments
- `p::Real`: Treatment assignment probability, strictly between zero and one.
- `y_left::AbstractVector{<:Real}`: Outcomes in the left child.
- `y_right::AbstractVector{<:Real}`: Outcomes in the right child.
- `t_left::AbstractVector{<:Real}`: Binary treatment assignments in the left child.
- `t_right::AbstractVector{<:Real}`: Binary treatment assignments in the right child.
- `n_tr::Integer`: Number of observations in the tree's training sample.
- `n_est::Integer`: Number of observations in the tree's estimation sample.

# Returns
A real-valued EMSE gain. Larger values indicate more favorable splits.

# Throws
- `ArgumentError` for invalid treatment probabilities, sample sizes, or
  insufficient treatment-group observations.
- `DimensionMismatch` when treatment and outcome lengths do not match.
"""
function emse_gain(
    p::Real,
    y_left::AbstractVector{<:Real},
    y_right::AbstractVector{<:Real},
    t_left::AbstractVector{<:Real},
    t_right::AbstractVector{<:Real},
    n_tr::Integer,
    n_est::Integer,
)
    # Validate both children before calculating their means.
    validate_treatment_groups(t_left, y_left; min_per_group=2)
    validate_treatment_groups(t_right, y_right; min_per_group=2)

    n_left, n_right = length(y_left), length(y_right)

    left_emse = child_emse(
        p,
        mean(y_left[t_left .== 1]),
        mean(y_left[t_left .== 0]),
        n_tr,
        n_est,
        t_left,
        y_left,
    )

    right_emse = child_emse(
        p,
        mean(y_right[t_right .== 1]),
        mean(y_right[t_right .== 0]),
        n_tr,
        n_est,
        t_right,
        y_right,
    )

    ancestor_emse = parent_emse(
        mean(y_left[t_left .== 1]),
        mean(y_left[t_left .== 0]),
        mean(y_right[t_right .== 1]),
        mean(y_right[t_right .== 0]),
        y_left,
        y_right,
        t_left,
        t_right,
    )

    return ancestor_emse - (left_emse * n_left + right_emse * n_right) / (n_left + n_right)
end

"""
    child_emse(p, μₜ, μ꜀, n_tr, n_est, t_child, y_child)

Calculate the expected mean squared error of a child node.

# Arguments
- `p::Real`: Treatment assignment probability, strictly between zero and one.
- `μₜ::Real`: Mean outcome among treated units in the child.
- `μ꜀::Real`: Mean outcome among control units in the child.
- `n_tr::Integer`: Number of observations in the tree's training sample.
- `n_est::Integer`: Number of observations in the tree's estimation sample.
- `t_child::AbstractVector{<:Real}`: Binary treatment assignments in the child.
- `y_child::AbstractVector{<:Real}`: Outcomes in the child.

# Returns
The child-node EMSE.
"""
function child_emse(
    p::Real,
    μₜ::Real,
    μ꜀::Real,
    n_tr::Integer,
    n_est::Integer,
    t_child::AbstractVector{<:Real},
    y_child::AbstractVector{<:Real},
)
    isfinite(p) && 0 < p < 1 ||
        throw(ArgumentError("Treatment probability p must be in (0, 1)."))

    n_tr > 0 || throw(ArgumentError("n_tr must be positive."))
    n_est > 0 || throw(ArgumentError("n_est must be positive."))
    validate_treatment_groups(t_child, y_child; min_per_group=2)

    # Naive estimate of ATE in the child.
    τ̂ = μₜ - μ꜀

    S²ₜ, S²꜀ = var(y_child[t_child .== 1]), var(y_child[t_child .== 0])

    # Squared ATE, penalized by outcome variance.
    return τ̂^2 - (1 / n_tr + 1 / n_est) * (S²ₜ / p + S²꜀ / (1 - p))
end

"""
    parent_emse(μₜ_l, μ꜀_l, μₜ_r, μ꜀_r,
                y_left, y_right, t_left, t_right)

Calculate the parent-node EMSE implied by the two child nodes.

The parent treatment and control means are reconstructed by weighting
the child means by their respective treatment-group sample sizes.

# Arguments
- `μₜ_l::Real`: Treated mean outcome in the left child.
- `μ꜀_l::Real`: Control mean outcome in the left child.
- `μₜ_r::Real`: Treated mean outcome in the right child.
- `μ꜀_r::Real`: Control mean outcome in the right child.
- `y_left`, `y_right`: Child outcome vectors.
- `t_left`, `t_right`: Child binary treatment vectors.

# Returns
The squared difference between the reconstructed parent treated and
control means.
"""
function parent_emse(
    μₜ_l::Real,
    μ꜀_l::Real,
    μₜ_r::Real,
    μ꜀_r::Real,
    y_left::AbstractVector{<:Real},
    y_right::AbstractVector{<:Real},
    t_left::AbstractVector{<:Real},
    t_right::AbstractVector{<:Real},
)
    validate_treatment_groups(t_left, y_left)
    validate_treatment_groups(t_right, y_right)

    left_t_len, left_c_len = count(==(1), t_left), count(==(0), t_left)
    right_t_len, right_c_len = count(==(1), t_right), count(==(0), t_right)

    # Reconstruct the parent treated and control means.
    μₜ_parent = (μₜ_l * left_t_len + μₜ_r * right_t_len) / (left_t_len + right_t_len)
    μ꜀_parent = (μ꜀_l * left_c_len + μ꜀_r * right_c_len) / (left_c_len + right_c_len)

    return (μₜ_parent - μ꜀_parent)^2
end

"""
    regression_split_gain(y, parent, left, right)

Calculate the reduction in within-node squared error for a scalar or
matrix-valued regression target.

For matrix-valued targets, gains are summed across columns.

# Arguments
- `y`: Vector or matrix of regression targets.
- `parent`: Indices belonging to the parent node.
- `left`: Indices belonging to the left child.
- `right`: Indices belonging to the right child.

# Returns
The reduction in residual sum of squares.
"""
function regression_split_gain(
    y::AbstractVector{<:Real},
    parent::AbstractVector{<:Integer},
    left::AbstractVector{<:Integer},
    right::AbstractVector{<:Integer},
)
    isempty(parent) && throw(ArgumentError("Parent node must not be empty."))
    isempty(left) && throw(ArgumentError("Left child must not be empty."))
    isempty(right) && throw(ArgumentError("Right child must not be empty."))

    parent_sum = sum(y[parent])

    return sum(y[left])^2 / length(left) + sum(y[right])^2 / length(right) -
           parent_sum^2 / length(parent)
end

function regression_split_gain(
    Y::AbstractMatrix{<:Real},
    parent::AbstractVector{<:Integer},
    left::AbstractVector{<:Integer},
    right::AbstractVector{<:Integer},
)
    isempty(parent) && throw(ArgumentError("Parent node must not be empty."))
    isempty(left) && throw(ArgumentError("Left child must not be empty."))
    isempty(right) && throw(ArgumentError("Right child must not be empty."))

    parent_sum = vec(sum(Y[parent, :]; dims=1))
    left_sum = vec(sum(Y[left, :]; dims=1))
    right_sum = vec(sum(Y[right, :]; dims=1))

    return sum(abs2, left_sum) / length(left) + sum(abs2, right_sum) / length(right) -
           sum(abs2, parent_sum) / length(parent)
end

"""
    best_regression_split(X, y, idx; kwargs...)

Find the best squared-error split for a scalar or matrix-valued target.

Matrix-valued targets are treated as multivariate regression targets,
with squared-error gains summed across output dimensions.

# Arguments
- `X::AbstractMatrix{<:Real}`: Feature matrix.
- `y`: Vector or matrix of regression targets.
- `idx`: Indices of observations in the current node.

# Keyword arguments
Forwarded to `best_split`.
"""
function best_regression_split(
    X::AbstractMatrix{<:Real},
    y::Union{AbstractVector{<:Real},AbstractMatrix{<:Real}},
    idx::AbstractVector{<:Integer};
    kwargs...,
)
    size(X, 1) == size(y, 1) ||
        throw(DimensionMismatch("X and y must have matching observations."))

    return best_split(
        X,
        idx,
        (parent, left, right) -> regression_split_gain(y, parent, left, right);
        kwargs...,
    )
end

"""
    gini_impurity(y, idx)

Calculate Gini impurity for categorical observations in `idx`.

# Arguments
- `y::AbstractVector`: Categorical target labels.
- `idx::AbstractVector{<:Integer}`: Observation indices.

# Returns
Gini impurity, between zero and one for a nonempty categorical target.
"""
function gini_impurity(y::AbstractVector, idx::AbstractVector{<:Integer})
    isempty(idx) && throw(ArgumentError("Node must not be empty."))

    counts = Dict{Any,Int}()

    for i in idx
        counts[y[i]] = get(counts, y[i], 0) + 1
    end

    n = length(idx)
    return 1.0 - sum((count / n)^2 for count in values(counts))
end

"""
    classification_split_gain(y, parent, left, right)

Calculate the weighted reduction in Gini impurity.

# Arguments
- `y`: Categorical target labels.
- `parent`: Indices belonging to the parent node.
- `left`: Indices belonging to the left child.
- `right`: Indices belonging to the right child.

# Returns
The reduction in weighted Gini impurity.
"""
function classification_split_gain(
    y::AbstractVector,
    parent::AbstractVector{<:Integer},
    left::AbstractVector{<:Integer},
    right::AbstractVector{<:Integer},
)
    n = length(parent)

    n > 0 || throw(ArgumentError("Parent node must not be empty."))
    isempty(left) && throw(ArgumentError("Left child must not be empty."))
    isempty(right) && throw(ArgumentError("Right child must not be empty."))

    parent_impurity = gini_impurity(y, parent)

    child_impurity =
        length(left) / n * gini_impurity(y, left) +
        length(right) / n * gini_impurity(y, right)

    return parent_impurity - child_impurity
end

"""
    best_classification_split(X, y, idx; kwargs...)

Find the best Gini-impurity split for a categorical target.

# Arguments
- `X::AbstractMatrix{<:Real}`: Feature matrix.
- `y::AbstractVector`: Categorical target labels.
- `idx::AbstractVector{<:Integer}`: Indices of observations in the current node.

# Keyword arguments
Forwarded to `best_split`.
"""
function best_classification_split(
    X::AbstractMatrix{<:Real}, y::AbstractVector, idx::AbstractVector{<:Integer}; kwargs...
)
    size(X, 1) == length(y) ||
        throw(DimensionMismatch("X and y must have matching observations."))

    return best_split(
        X,
        idx,
        (idx, left, right) -> classification_split_gain(y, idx, left, right);
        kwargs...,
    )
end

"""
    best_pseudo_outcome_split(X, rho, idx; kwargs...)

Find the best squared-error split using scalar or vector-valued
generalized random forest (GRF) pseudo-outcomes.

A matrix-valued `rho` is treated as a multivariate regression target,
with squared-error gains summed across output dimensions.

# Arguments
- `X::AbstractMatrix{<:Real}`: Feature matrix.
- `rho`: Vector or matrix of GRF pseudo-outcomes.
- `idx::AbstractVector{<:Integer}`: Indices of observations in the current node.

# Keyword arguments
Forwarded to `best_split` through `best_regression_split`.
"""
function best_pseudo_outcome_split(
    X::AbstractMatrix{<:Real},
    rho::Union{AbstractVector{<:Real},AbstractMatrix{<:Real}},
    idx::AbstractVector{<:Integer};
    kwargs...,
)
    return best_regression_split(X, rho, idx; kwargs...)
end
