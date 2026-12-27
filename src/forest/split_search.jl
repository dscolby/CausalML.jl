using Random

"""
    candidate_thresholds(x, idx; max_candidates=typemax(Int))

Generate candidate split thresholds from the unique finite values of `x`
at observation indices `idx`.

Thresholds are midpoints between consecutive sorted unique values.

If the number of thresholds exceeds `max_candidates`, select an evenly
spaced subset, including the first and last thresholds.

This function is deterministic.
"""
function candidate_thresholds(
    x::AbstractVector{<:Real},
    idx::AbstractVector{<:Integer};
    max_candidates::Int=typemax(Int),
)
    max_candidates >= 1 || throw(ArgumentError("max_candidates must be positive."))

    isempty(idx) && return Float64[]

    values = Float64.(x[idx])
    filter!(isfinite, values)
    sort!(unique!(values))

    length(values) >= 2 || return Float64[]

    thresholds = [values[i] / 2 + values[i + 1] / 2 for i in 1:(length(values) - 1)]

    if length(thresholds) > max_candidates
        positions = if max_candidates == 1
            [1]
        else
            round.(Int, range(1, length(thresholds); length=max_candidates))
        end
        thresholds = thresholds[positions]
    end

    return thresholds
end

"""
    split_indices(x, idx, threshold)

Partition observation indices into left and right children.

Observations satisfying `x[i] <= threshold` go to the left child.
All others go to the right child.
"""
function split_indices(x::AbstractVector, idx::AbstractVector{<:Integer}, threshold::Real)
    left, right = Int[], Int[]

    sizehint!(left, length(idx))
    sizehint!(right, length(idx))

    for i in idx
        if x[i] <= threshold
            push!(left, i)
        else
            push!(right, i)
        end
    end

    return left, right
end

"""
    validate_split(left, right, n_parent;
                   min_samples_leaf=5, alpha=0.05)

Check whether a proposed split satisfies the minimum child-size
requirements.

Each child must contain at least `min_samples_leaf` observations and
at least `ceil(alpha * n_parent)` observations.
"""
function validate_split(
    left::AbstractVector,
    right::AbstractVector,
    n_parent::Integer;
    min_samples_leaf::Int=5,
    alpha::Real=0.05,
)
    (isfinite(alpha) && 0 <= alpha < 0.5) ||
        throw(ArgumentError("alpha must be finite and in [0, 0.5)."))

    min_samples_leaf >= 1 || throw(ArgumentError("min_samples_leaf must be positive."))

    n_parent >= 1 || throw(ArgumentError("n_parent must be positive."))

    min_child_size = max(min_samples_leaf, ceil(Int, alpha * n_parent))

    return (length(left) >= min_child_size && length(right) >= min_child_size)
end

"""
    validate_data(
        n_features,
        n_observations,
        idx,
        estimation_indices,
        min_samples_split,
        min_samples_leaf,
        min_estimation_leaf,
        max_candidates,
        max_features,
        alpha,
    )

Validate the inputs and hyperparameters used by `best_split`.
"""
function validate_data(
    n_features::Integer,
    n_observations::Integer,
    idx::AbstractVector{<:Integer},
    estimation_indices::AbstractVector{<:Integer},
    min_samples_split::Int,
    min_samples_leaf::Int,
    min_estimation_leaf::Int,
    max_candidates::Int,
    max_features::Int,
    alpha::Real,
)
    n_features >= 1 || throw(ArgumentError("X must contain at least one feature."))

    n_observations >= 1 || throw(ArgumentError("X must contain at least one observation."))

    min_samples_split >= 2 || throw(ArgumentError("min_samples_split must be at least 2."))

    min_samples_leaf >= 1 || throw(ArgumentError("min_samples_leaf must be positive."))

    max_candidates >= 1 || throw(ArgumentError("max_candidates must be positive."))

    isempty(idx) && throw(ArgumentError("Splitting indices must not be empty."))

    isempty(estimation_indices) &&
        throw(ArgumentError("Estimation indices must not be empty."))

    min_estimation_leaf >= 1 ||
        throw(ArgumentError("min_estimation_leaf must be positive."))

    1 <= max_features <= n_features ||
        throw(ArgumentError("max_features must be between 1 and the number of features."))

    isfinite(alpha) && 0 <= alpha < 0.5 ||
        throw(ArgumentError("alpha must be finite and in [0, 0.5)."))

    all(i -> 1 <= i <= n_observations, idx) || throw(BoundsError(1:n_observations, idx))

    all(i -> 1 <= i <= n_observations, estimation_indices) ||
        throw(BoundsError(1:n_observations, estimation_indices))

    length(unique(idx)) == length(idx) ||
        throw(ArgumentError("Splitting indices must be unique."))

    length(unique(estimation_indices)) == length(estimation_indices) ||
        throw(ArgumentError("Estimation indices must be unique."))

    return nothing
end

"""
    best_split(X, idx, score_split; kwargs...)

Find the best split of the observations in `idx`.

`score_split` must be callable with exactly three arguments:

    score_split(parent_indices, left_indices, right_indices)

The splitting sample determines the split score. The estimation sample
is partitioned using the same threshold and checked against
`min_estimation_leaf` and the optional `valid_estimation_leaf` callback.
The callback receives each candidate estimation child and must return
`true` when that child satisfies any additional leaf-specific constraints.

At each node, a random subset of `max_features` features is evaluated.
The supplied RNG controls feature subsampling.
"""
function best_split(
    X::AbstractMatrix{<:Real},
    idx::AbstractVector{<:Integer},
    score_split;
    estimation_indices::AbstractVector{<:Integer}=idx,
    min_samples_split::Int=2,
    min_samples_leaf::Int=5,
    min_estimation_leaf::Int=1,
    valid_estimation_leaf=(_ -> true),
    alpha::Real=0.05,
    max_candidates::Int=typemax(Int),
    max_features::Int=size(X, 2),
    rng::AbstractRNG=Random.default_rng(),
)
    n, p = size(X)

    validate_data(
        p,
        n,
        idx,
        estimation_indices,
        min_samples_split,
        min_samples_leaf,
        min_estimation_leaf,
        max_candidates,
        max_features,
        alpha,
    )

    length(idx) >= min_samples_split || return nothing

    # Randomly select the features considered at this node.
    # Sorting only controls evaluation order; it does not change the
    # randomly selected subset
    features = max_features == p ? collect(1:p) : randperm(rng, p)[1:max_features]
    best, best_gain = nothing, -Inf

    for j in features
        x = view(X, :, j)
        thresholds = candidate_thresholds(x, idx; max_candidates=max_candidates)

        for threshold in thresholds
            left, right = split_indices(x, idx, threshold)

            validate_split(
                left, right, length(idx); min_samples_leaf=min_samples_leaf, alpha=alpha
            ) || continue

            left_estimation, right_estimation = split_indices(
                x, estimation_indices, threshold
            )

            # The estimation sample has its own minimum leaf-size
            # requirement. No splitting-sample proportion constraint
            # is applied to the estimation sample.
            validate_split(
                left_estimation,
                right_estimation,
                length(estimation_indices);
                min_samples_leaf=min_estimation_leaf,
                alpha=0.0,
            ) || continue

            # Apply any additional constraints to each estimation child.
            valid_estimation_leaf(left_estimation) || continue
            valid_estimation_leaf(right_estimation) || continue

            # All scoring functions use this three-argument interface.
            gain = score_split(idx, left, right)

            isfinite(gain) || continue

            if gain > best_gain
                best_gain = Float64(gain)

                best = (
                    feature=j,
                    threshold=Float64(threshold),
                    gain=Float64(gain),
                    left=left,
                    right=right,
                    left_estimation=left_estimation,
                    right_estimation=right_estimation,
                )
            end
        end
    end

    return best
end
