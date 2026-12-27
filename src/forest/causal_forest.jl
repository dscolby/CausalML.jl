"""
    CausalForestState

Store the fitted trees and training data required for causal forest prediction.

# Fields
- `trees::Vector{DecisionTree}`: Fitted honest causal trees.
- `outcome::Vector{Float64}`: Training outcomes.
- `treatment::Vector{Int}`: Binary training treatment assignments.
- `n_features::Int`: Number of features used during fitting.
"""
struct CausalForestState
    trees::Vector{DecisionTree}
    outcome::Vector{Float64}
    treatment::Vector{Int}
    n_features::Int

    function CausalForestState(
        trees::Vector{DecisionTree},
        outcome::Vector{Float64},
        treatment::Vector{Int},
        n_features::Int,
    )
        isempty(trees) &&
            throw(ArgumentError("A causal forest must contain at least one tree."))

        length(outcome) == length(treatment) ||
            throw(DimensionMismatch("Outcome and treatment lengths must match."))

        n_features > 0 || throw(ArgumentError("n_features must be positive."))

        return new(trees, outcome, treatment, n_features)
    end
end

"""
    CausalForest

Represent an honest causal forest using the EMSE splitting criterion.

The forest estimates conditional average treatment effects for a binary
randomized treatment. Each tree uses separate splitting and estimation samples.
"""
mutable struct CausalForest <: AbstractCausalEstimator
    n_trees::Int
    treatment_probability::Float64
    sample_fraction::Float64
    estimation_fraction::Float64
    min_estimation_per_arm::Int
    min_samples_split::Int
    min_samples_leaf::Int
    max_depth::Int
    max_features::Int
    max_candidates::Int
    min_gain::Float64
    alpha::Float64
    state::Union{Nothing,CausalForestState}
end

"""
    CausalForest(; <keyword arguments>)

Construct an honest causal forest using the EMSE splitting criterion.

# Arguments
- `n_trees::Int=100`: Number of trees in the forest.
- `treatment_probability::Real=0.5`: Known probability of treatment assignment.
- `sample_fraction::Real=0.5`: Fraction of each treatment arm sampled for each tree.
- `estimation_fraction::Real=0.5`: Fraction of each tree's subsample reserved for
  estimation.
- `min_estimation_per_arm::Int=2`: Minimum number of observations from each
  treatment arm in an estimation leaf.
- `min_samples_split::Int=10`: Minimum number of splitting observations required
  to consider splitting a node.
- `min_samples_leaf::Int=5`: Minimum number of splitting observations in each
  child node.
- `max_depth::Int=10`: Maximum tree depth.
- `max_features::Int=typemax(Int)`: Maximum number of features considered at
  each split.
- `max_candidates::Int=typemax(Int)`: Maximum number of candidate thresholds
  considered for each feature.
- `min_gain::Real=0.0`: Minimum split gain required to split a node.
- `alpha::Real=0.05`: Significance level used by the split validation procedure.
"""
function CausalForest(;
    n_trees::Int=100,
    treatment_probability::Real=0.5,
    sample_fraction::Real=0.5,
    estimation_fraction::Real=0.5,
    min_estimation_per_arm::Int=2,
    min_samples_split::Int=10,
    min_samples_leaf::Int=5,
    max_depth::Int=10,
    max_features::Int=typemax(Int),
    max_candidates::Int=typemax(Int),
    min_gain::Real=0.0,
    alpha::Real=0.05,
)
    estimator = CausalForest(
        n_trees,
        Float64(treatment_probability),
        Float64(sample_fraction),
        Float64(estimation_fraction),
        min_estimation_per_arm,
        min_samples_split,
        min_samples_leaf,
        max_depth,
        max_features,
        max_candidates,
        Float64(min_gain),
        Float64(alpha),
        nothing,
    )

    validate_hyperparameters(estimator)

    return estimator
end

effect_capability(::Type{<:CausalForest}) = ConditionalEffect()

"""
    is_fitted(estimator::CausalForest)

Return whether the causal forest has been fitted.
"""
is_fitted(estimator::CausalForest) = !isnothing(estimator.state)

"""
    check_fitted(estimator::CausalForest)

Throw an `ArgumentError` if the causal forest has not been fitted.
"""
function check_fitted(estimator::CausalForest)
    is_fitted(estimator) ||
        throw(ArgumentError("CausalForest has not been fitted. Call fit! first."))

    return nothing
end

"""
    validate_hyperparameters(estimator::CausalForest)

Validate the hyperparameters of a causal forest.

Throw an `ArgumentError` if any hyperparameter is outside its allowed range.
"""
function validate_hyperparameters(estimator::CausalForest)
    estimator.n_trees > 0 || throw(ArgumentError("n_trees must be positive."))

    (
        isfinite(estimator.treatment_probability) &&
        0.0 < estimator.treatment_probability < 1.0
    ) || throw(ArgumentError("treatment_probability must be between 0 and 1."))

    (isfinite(estimator.sample_fraction) && 0.0 < estimator.sample_fraction <= 1.0) ||
        throw(ArgumentError("sample_fraction must be in (0, 1]."))

    (
        isfinite(estimator.estimation_fraction) && 0.0 < estimator.estimation_fraction < 1.0
    ) || throw(ArgumentError("estimation_fraction must be in (0, 1)."))

    estimator.min_estimation_per_arm >= 1 ||
        throw(ArgumentError("min_estimation_per_arm must be at least 1."))

    estimator.min_samples_split >= 2 ||
        throw(ArgumentError("min_samples_split must be at least 2."))

    estimator.min_samples_leaf >= 1 ||
        throw(ArgumentError("min_samples_leaf must be positive."))

    estimator.max_depth >= 0 || throw(ArgumentError("max_depth must be nonnegative."))

    estimator.max_features >= 1 || throw(ArgumentError("max_features must be positive."))

    estimator.max_candidates >= 1 ||
        throw(ArgumentError("max_candidates must be positive."))

    (isfinite(estimator.min_gain) && estimator.min_gain >= 0.0) ||
        throw(ArgumentError("min_gain must be finite and nonnegative."))

    (isfinite(estimator.alpha) && 0.0 <= estimator.alpha < 0.5) ||
        throw(ArgumentError("alpha must be finite and in [0, 0.5)."))

    return nothing
end

"""
    validate_causal_forest(X, y, treatment, estimator)

Validate the training data and hyperparameters for a causal forest.

Throw an appropriate exception if the inputs are incompatible or invalid.
"""
function validate_causal_forest(
    X::AbstractMatrix{<:Real},
    y::AbstractVector{<:Real},
    treatment::AbstractVector{<:Integer},
    estimator::CausalForest,
)
    n, p = size(X)

    n > 0 || throw(ArgumentError("X must contain at least one observation."))

    p > 0 || throw(ArgumentError("X must contain at least one feature."))

    length(y) == n ||
        throw(DimensionMismatch("X and y must have the same number of observations."))

    length(treatment) == n || throw(
        DimensionMismatch("X and treatment must have the same number of observations.")
    )

    all(isfinite, X) || throw(ArgumentError("X must contain only finite values."))

    all(isfinite, y) || throw(ArgumentError("y must contain only finite values."))

    all(t -> t == 0 || t == 1, treatment) ||
        throw(ArgumentError("treatment must be binary and coded as 0 and 1."))

    n_control, n_treated = count(==(0), treatment), count(==(1), treatment)

    n_control > 0 && n_treated > 0 ||
        throw(ArgumentError("The data must contain both treatment groups."))

    validate_hyperparameters(estimator)

    return nothing
end

"""
    honest_subsample(treatment; <keyword arguments>)

Draw a stratified subsample and divide it into splitting and estimation samples.

Sampling is performed separately within each treatment arm. The returned index
vectors are disjoint and refer to positions in the original data.

# Arguments
- `treatment::AbstractVector{<:Integer}`: Binary treatment assignments coded as
  `0` and `1`.
- `sample_fraction::Real=0.5`: Fraction of each treatment arm selected.
- `estimation_fraction::Real=0.5`: Fraction of the selected observations
  reserved for estimation.
- `min_split_per_arm::Int=2`: Minimum splitting observations required from each
  treatment arm.
- `min_estimation_per_arm::Int=1`: Minimum estimation observations required
  from each treatment arm.
- `rng::AbstractRNG=Random.default_rng()`: Random number generator.

# Returns
A tuple `(splitting_indices, estimation_indices)` containing the indices assigned
to the splitting and estimation samples, respectively.
"""
function honest_subsample(
    treatment::AbstractVector{<:Integer};
    sample_fraction::Real=0.5,
    estimation_fraction::Real=0.5,
    min_split_per_arm::Int=2,
    min_estimation_per_arm::Int=1,
    rng::AbstractRNG=Random.default_rng(),
)
    (isfinite(sample_fraction) && 0.0 < sample_fraction <= 1.0) ||
        throw(ArgumentError("sample_fraction must be in (0, 1]."))

    (isfinite(estimation_fraction) && 0.0 < estimation_fraction < 1.0) ||
        throw(ArgumentError("estimation_fraction must be in (0, 1)."))

    min_split_per_arm >= 1 || throw(ArgumentError("min_split_per_arm must be positive."))

    min_estimation_per_arm >= 1 ||
        throw(ArgumentError("min_estimation_per_arm must be positive."))

    all(t -> t == 0 || t == 1, treatment) ||
        throw(ArgumentError("treatment must be binary and coded as 0 and 1."))

    splitting_indices, estimation_indices = Int[], Int[]

    for arm in (0, 1)
        arm_indices = findall(==(arm), treatment)
        n_selected = floor(Int, length(arm_indices) * sample_fraction)
        n_estimation = floor(Int, n_selected * estimation_fraction)
        n_splitting = n_selected - n_estimation

        n_splitting >= min_split_per_arm || throw(
            ArgumentError("Insufficient splitting observations in treatment arm $arm.")
        )

        n_estimation >= min_estimation_per_arm || throw(
            ArgumentError("Insufficient estimation observations in treatment arm $arm.")
        )

        shuffle!(rng, arm_indices)
        append!(estimation_indices, @view arm_indices[1:n_estimation])
        append!(splitting_indices, @view arm_indices[(n_estimation + 1):n_selected])
    end

    shuffle!(rng, splitting_indices)
    shuffle!(rng, estimation_indices)

    return splitting_indices, estimation_indices
end

"""
    fit_causal_tree(estimator, X, y, treatment; max_features, rng)

Fit one honest causal tree using the EMSE splitting criterion.

The splitting sample determines the tree structure, while the estimation sample
is used to calculate treatment effects in terminal leaves.

# Arguments
- `estimator::CausalForest`: Forest configuration supplying the tree
  hyperparameters.
- `X::AbstractMatrix{<:Real}`: Feature matrix.
- `y::AbstractVector{<:Real}`: Outcome vector.
- `treatment::AbstractVector{<:Integer}`: Binary treatment assignments.
- `max_features::Int`: Number of candidate features considered at each split.
- `rng::AbstractRNG=Random.default_rng()`: Random number generator.

# Returns
A fitted `DecisionTree`.
"""
function fit_causal_tree(
    estimator::CausalForest,
    X::AbstractMatrix{<:Real},
    y::AbstractVector{<:Real},
    treatment::AbstractVector{<:Integer};
    max_features::Int,
    rng::AbstractRNG=Random.default_rng(),
)
    splitting_indices, estimation_indices = honest_subsample(
        treatment;
        sample_fraction=estimator.sample_fraction,
        estimation_fraction=estimator.estimation_fraction,
        min_split_per_arm=2,
        min_estimation_per_arm=estimator.min_estimation_per_arm,
        rng=rng,
    )

    n_splitting, n_estimation = length(splitting_indices), length(estimation_indices)

    score_split_emse = function (_, left, right)
        left_treated = count(i -> treatment[i] == 1, left)
        left_control = count(i -> treatment[i] == 0, left)
        right_treated = count(i -> treatment[i] == 1, right)
        right_control = count(i -> treatment[i] == 0, right)

        if min(left_treated, left_control, right_treated, right_control) < 2
            return -Inf
        end

        return emse_gain(
            estimator.treatment_probability,
            y[left],
            y[right],
            treatment[left],
            treatment[right],
            n_splitting,
            n_estimation,
        )
    end

    valid_estimation_leaf = function (indices)
        n_treated = count(i -> treatment[i] == 1, indices)
        n_control = count(i -> treatment[i] == 0, indices)

        return (
            n_treated >= estimator.min_estimation_per_arm &&
            n_control >= estimator.min_estimation_per_arm
        )
    end

    return fit_tree(
        X,
        splitting_indices;
        estimation_indices=estimation_indices,
        score_split=score_split_emse,
        valid_estimation_leaf=valid_estimation_leaf,
        max_depth=estimator.max_depth,
        min_samples_split=estimator.min_samples_split,
        min_samples_leaf=estimator.min_samples_leaf,
        min_estimation_leaf=2 * estimator.min_estimation_per_arm,
        max_features=max_features,
        max_candidates=estimator.max_candidates,
        min_gain=estimator.min_gain,
        alpha=estimator.alpha,
        rng=rng,
    )
end

"""
    fit!(estimator::CausalForest, X, y, treatment; rng)

Fit the causal forest using honest subsampling and EMSE-based tree construction.

The estimator's fitted state is updated only after all trees have been
successfully constructed. If fitting fails, any previously fitted state remains
unchanged.

# Arguments
- `estimator::CausalForest`: Causal forest to fit.
- `X::AbstractMatrix{<:Real}`: Feature matrix.
- `y::AbstractVector{<:Real}`: Outcome vector.
- `treatment::AbstractVector{<:Integer}`: Binary treatment assignments coded as
  `0` and `1`.
- `rng::AbstractRNG=Random.default_rng()`: Random number generator.

# Returns
The fitted `estimator`.
"""
function fit!(
    estimator::CausalForest,
    X::AbstractMatrix{<:Real},
    y::AbstractVector{<:Real},
    treatment::AbstractVector{<:Integer};
    rng::AbstractRNG=Random.default_rng(),
)
    validate_causal_forest(X, y, treatment, estimator)

    X_float, y_float = Matrix{Float64}(X), Vector{Float64}(y)
    treatment_int = Vector{Int}(treatment)
    n_features = size(X_float, 2)
    n_features_to_sample = min(estimator.max_features, n_features)
    trees = Vector{DecisionTree}(undef, estimator.n_trees)

    for i in eachindex(trees)
        trees[i] = fit_causal_tree(
            estimator,
            X_float,
            y_float,
            treatment_int;
            max_features=n_features_to_sample,
            rng=rng,
        )
    end

    estimator.state = CausalForestState(trees, y_float, treatment_int, n_features)

    return estimator
end

"""
    predict(forest::CausalForest, X)

Estimate conditional average treatment effects for the supplied observations.

For each observation, calculate the difference between the treated and control
outcome means in the corresponding estimation leaf of each tree, then average
those estimates across trees.

# Arguments
- `forest::CausalForest`: Fitted causal forest.
- `X::AbstractMatrix{<:Real}`: Feature matrix containing the observations to
  predict.

# Returns
A vector of estimated conditional average treatment effects.
"""
function predict(forest::CausalForest, X::AbstractMatrix{<:Real})
    check_fitted(forest)

    state = forest.state::CausalForestState

    size(X, 2) == state.n_features ||
        throw(DimensionMismatch("X must have $(state.n_features) features."))

    all(isfinite, X) || throw(ArgumentError("X must contain only finite values."))

    n = size(X, 1)
    n == 0 && return Float64[]

    n_trees = length(state.trees)
    predictions = zeros(Float64, n)

    for tree in state.trees
        terminal_leaf_indices = leaf_indices(tree, X)

        for i in 1:n
            leaf_indices_i = terminal_leaf_indices[i]
            treated_indices = filter(j -> state.treatment[j] == 1, leaf_indices_i)
            control_indices = filter(j -> state.treatment[j] == 0, leaf_indices_i)

            isempty(treated_indices) && throw(
                ArgumentError(
                    "A terminal estimation leaf contains no treated observations."
                ),
            )

            isempty(control_indices) && throw(
                ArgumentError(
                    "A terminal estimation leaf contains no control observations."
                ),
            )

            treated_mean = mean(state.outcome[treated_indices])
            control_mean = mean(state.outcome[control_indices])
            predictions[i] += treated_mean - control_mean
        end
    end

    predictions ./= n_trees

    return predictions
end
