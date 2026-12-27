using Random
"""
    TreeNode

A node in a binary decision tree.

An internal node stores the feature and threshold used to partition
observations, along with references to its left and right children.

A leaf node stores the indices of observations assigned to that leaf
in the estimation sample.

A node is identified as a leaf when `feature == 0`.
"""
mutable struct TreeNode
    feature::Int
    threshold::Float64
    left::Union{Nothing,TreeNode}
    right::Union{Nothing,TreeNode}
    estimation_indices::Vector{Int}
    gain::Float64
end

"""
    DecisionTree

A fitted binary decision tree.

# Fields
- `root`: Root node of the tree.
- `n_features`: Number of features used to construct the tree.
- `feature_importance`: Normalized feature importance scores.
- `n_leaves`: Number of terminal nodes.
- `n_splits`: Number of accepted splits.
"""
struct DecisionTree
    root::TreeNode
    n_features::Int
    feature_importance::Vector{Float64}
    n_leaves::Int
    n_splits::Int
end

"""
    isleaf(node::TreeNode)

Determine whether a tree node is terminal.

Returns `true` when `node` is a leaf and `false` otherwise.
"""
isleaf(node::TreeNode) = node.feature == 0

"""
    fit_tree(
        X,
        split_indices;
        estimation_indices=split_indices,
        score_split,
        min_samples_split=10,
        min_samples_leaf=5,
        min_estimation_leaf=1,
        valid_estimation_leaf=(_ -> true),
        max_depth=10,
        max_features=size(X, 2),
        max_candidates=typemax(Int),
        min_gain=0.0,
        alpha=0.05,
        rng=Random.default_rng(),
    )

Grow a binary decision tree using a user-specified splitting criterion.

The splitting sample determines the tree structure, while the estimation
sample determines which observations are assigned to terminal leaves.

The splitting criterion receives observation indices belonging to the
parent and child nodes in the splitting sample. Larger scores must
indicate better splits.

`valid_estimation_leaf` is an optional callback accepting the estimation
indices assigned to a candidate leaf. It must return `true` when the
indices satisfy any additional leaf-specific constraints.

The callback is checked for the root estimation sample and for both
children of every candidate split.

Returns a fitted `DecisionTree`.
"""
function fit_tree(
    X::AbstractMatrix{<:Real},
    split_indices::AbstractVector{<:Integer};
    estimation_indices::AbstractVector{<:Integer}=split_indices,
    score_split,
    min_samples_split::Int=10,
    min_samples_leaf::Int=5,
    min_estimation_leaf::Int=1,
    valid_estimation_leaf=(_ -> true),
    max_depth::Int=10,
    max_features::Int=size(X, 2),
    max_candidates::Int=typemax(Int),
    min_gain::Real=0.0,
    alpha::Real=0.05,
    rng::AbstractRNG=Random.default_rng(),
)
    n, p = size(X)

    validate_tree_inputs(
        n,
        p,
        split_indices,
        estimation_indices,
        min_samples_split,
        min_samples_leaf,
        min_estimation_leaf,
        max_depth,
        max_features,
        max_candidates,
        min_gain,
        alpha,
    )

    split_idx = Int.(split_indices)
    estimate_idx = Int.(estimation_indices)

    # Ensure that even a tree consisting of a single root leaf satisfies
    # the caller's estimation-leaf constraints.
    valid_estimation_leaf(estimate_idx) || throw(
        ArgumentError(
            "The root estimation sample does not satisfy " * "valid_estimation_leaf."
        ),
    )

    n_leaves, n_splits = Ref(0), Ref(0)

    n_split_total = length(split_idx)

    root, importance = grow(
        X,
        score_split,
        split_idx,
        estimate_idx;
        min_samples_split=min_samples_split,
        max_depth=max_depth,
        n_leaves=n_leaves,
        n_splits=n_splits,
        max_features=max_features,
        max_candidates=max_candidates,
        min_samples_leaf=min_samples_leaf,
        min_estimation_leaf=min_estimation_leaf,
        valid_estimation_leaf=valid_estimation_leaf,
        alpha=alpha,
        min_gain=min_gain,
        n_split_total=n_split_total,
        depth=0,
        rng=rng,
    )

    # Normalize feature importance.
    importance_sum = sum(importance)

    if importance_sum > 0
        importance ./= importance_sum
    end

    return DecisionTree(root, p, importance, n_leaves[], n_splits[])
end

"""
    grow(X, score_split, split_idx, estimate_idx; kwargs...)

Recursively construct a binary decision tree.

Candidate split selection is delegated to `best_split`. This function
handles stopping conditions, recursive tree construction, and feature
importance accumulation.
"""
function grow(
    X::AbstractMatrix{<:Real},
    score_split,
    split_idx::Vector{Int},
    estimate_idx::Vector{Int};
    min_samples_split::Int,
    max_depth::Int,
    n_leaves::Base.RefValue{Int},
    n_splits::Base.RefValue{Int},
    max_features::Int,
    max_candidates::Int,
    min_samples_leaf::Int,
    min_estimation_leaf::Int,
    valid_estimation_leaf,
    alpha::Real,
    min_gain::Real,
    n_split_total::Int,
    depth::Int,
    rng::AbstractRNG,
)
    p = size(X, 2)
    importance = zeros(Float64, p)

    # Stop when structural constraints are reached.
    if length(split_idx) < min_samples_split || depth >= max_depth
        return make_leaf(n_leaves, estimate_idx), importance
    end

    # Find the best valid candidate split.
    best = best_split(
        X,
        split_idx,
        score_split;
        estimation_indices=estimate_idx,
        min_samples_split=min_samples_split,
        min_samples_leaf=min_samples_leaf,
        min_estimation_leaf=min_estimation_leaf,
        valid_estimation_leaf=valid_estimation_leaf,
        alpha=alpha,
        max_candidates=max_candidates,
        max_features=max_features,
        rng=rng,
    )

    # Stop if no valid improvement was found.
    if best === nothing || best.gain <= min_gain
        return make_leaf(n_leaves, estimate_idx), importance
    end

    n_splits[] += 1
    importance[best.feature] += best.gain * length(split_idx) / n_split_total

    # Recursively construct the left child
    left_node, left_importance = grow(
        X,
        score_split,
        best.left,
        best.left_estimation;
        min_samples_split=min_samples_split,
        max_depth=max_depth,
        n_leaves=n_leaves,
        n_splits=n_splits,
        max_features=max_features,
        max_candidates=max_candidates,
        min_samples_leaf=min_samples_leaf,
        min_estimation_leaf=min_estimation_leaf,
        valid_estimation_leaf=valid_estimation_leaf,
        alpha=alpha,
        min_gain=min_gain,
        n_split_total=n_split_total,
        depth=depth + 1,
        rng=rng,
    )

    # Recursively construct the right child
    right_node, right_importance = grow(
        X,
        score_split,
        best.right,
        best.right_estimation;
        min_samples_split=min_samples_split,
        max_depth=max_depth,
        n_leaves=n_leaves,
        n_splits=n_splits,
        max_features=max_features,
        max_candidates=max_candidates,
        min_samples_leaf=min_samples_leaf,
        min_estimation_leaf=min_estimation_leaf,
        valid_estimation_leaf=valid_estimation_leaf,
        alpha=alpha,
        min_gain=min_gain,
        n_split_total=n_split_total,
        depth=depth + 1,
        rng=rng,
    )

    importance .+= left_importance .+ right_importance
    node = TreeNode(best.feature, best.threshold, left_node, right_node, Int[], best.gain)

    return node, importance
end

"""
    make_leaf(n_leaves, estimation_indices)

Construct a terminal tree node.

The supplied estimation indices are stored in the resulting node.
The leaf counter is incremented as a side effect.

# Arguments
- `n_leaves`: Reference counter tracking the number of terminal nodes.
- `estimation_indices`: Indices of observations assigned to the leaf.

# Returns
A `TreeNode` representing a terminal node.
"""
function make_leaf(
    n_leaves::Base.RefValue{Int}, estimation_indices::AbstractVector{<:Integer}
)
    n_leaves[] += 1

    return TreeNode(0, NaN, nothing, nothing, Int.(estimation_indices), 0.0)
end

"""
    validate_tree_inputs(
        n, p, split_indices, estimation_indices,
        min_samples_split, min_samples_leaf,
        min_estimation_leaf, max_depth,
        max_features, max_candidates, min_gain, alpha
    )

Validate the inputs and hyperparameters supplied to `fit_tree`.

Checks that:
- The feature matrix has at least one feature.
- The splitting and estimation samples are nonempty.
- All observation indices are within bounds and unique.
- Tree hyperparameters satisfy their required constraints.

Throws an `ArgumentError` for invalid hyperparameters or duplicate
indices, and a `BoundsError` when an observation index is out of bounds.
"""
function validate_tree_inputs(
    n::Int,
    p::Int,
    split_indices::AbstractVector{<:Integer},
    estimation_indices::AbstractVector{<:Integer},
    min_samples_split::Int,
    min_samples_leaf::Int,
    min_estimation_leaf::Int,
    max_depth::Int,
    max_features::Int,
    max_candidates::Int,
    min_gain::Real,
    alpha::Real,
)
    n >= 1 || throw(ArgumentError("X must contain at least one observation."))
    p >= 1 || throw(ArgumentError("X must contain at least one feature."))

    isempty(split_indices) && throw(ArgumentError("Splitting sample must not be empty."))
    isempty(estimation_indices) &&
        throw(ArgumentError("Estimation sample must not be empty."))

    min_samples_split >= 2 ||
        throw(ArgumentError("min_samples_split must be at least two."))
    min_samples_leaf >= 1 || throw(ArgumentError("min_samples_leaf must be positive."))
    min_estimation_leaf >= 1 ||
        throw(ArgumentError("min_estimation_leaf must be positive."))

    max_depth >= 0 || throw(ArgumentError("max_depth must be nonnegative."))
    1 <= max_features <= p ||
        throw(ArgumentError("max_features must be between 1 and the number of features."))
    max_candidates >= 1 || throw(ArgumentError("max_candidates must be positive."))

    isfinite(min_gain) && min_gain >= 0 ||
        throw(ArgumentError("min_gain must be finite and nonnegative."))
    isfinite(alpha) && 0 <= alpha < 0.5 ||
        throw(ArgumentError("alpha must be finite and in [0, 0.5)."))

    all(i -> 1 <= i <= n, split_indices) || throw(BoundsError(1:n, split_indices))
    all(i -> 1 <= i <= n, estimation_indices) || throw(BoundsError(1:n, estimation_indices))

    length(unique(split_indices)) == length(split_indices) ||
        throw(ArgumentError("Splitting indices must be unique."))
    length(unique(estimation_indices)) == length(estimation_indices) ||
        throw(ArgumentError("Estimation indices must be unique."))

    return nothing
end

"""
    apply_tree(tree::DecisionTree, X::AbstractMatrix{<:Real})

Assign observations in `X` to terminal nodes of `tree`.

Each observation is traversed from the root until a terminal node is
reached. At each internal node, the observation is sent to the left
child when its feature value is less than or equal to the node threshold,
and to the right child otherwise.

# Arguments
- `tree`: Fitted decision tree.
- `X`: Feature matrix with observations in rows and features in columns.

# Returns
A vector containing the terminal `TreeNode` corresponding to each
observation in `X`.

The terminal node's `estimation_indices` field contains the training
observations assigned to that leaf.
"""
function apply_tree(tree::DecisionTree, X::AbstractMatrix{<:Real})
    size(X, 2) == tree.n_features ||
        throw(DimensionMismatch("X has an incorrect number of features."))

    nodes = Vector{TreeNode}(undef, size(X, 1))

    for i in axes(X, 1)
        node = tree.root

        while !isleaf(node)
            if X[i, node.feature] <= node.threshold
                node = node.left::TreeNode
            else
                node = node.right::TreeNode
            end
        end

        nodes[i] = node
    end

    return nodes
end

"""
    leaf_indices(tree::DecisionTree, X::AbstractMatrix{<:Real})

Return the estimation-sample indices associated with the terminal leaf
assigned to each observation in `X`.

# Arguments
- `tree`: Fitted decision tree.
- `X`: Feature matrix with observations in rows and features in columns.

# Returns
A vector containing one estimation-index vector per observation.

Observations assigned to the same leaf share the same estimation-index
vector.
"""
function leaf_indices(tree::DecisionTree, X::AbstractMatrix{<:Real})
    nodes = apply_tree(tree, X)

    return [node.estimation_indices for node in nodes]
end
