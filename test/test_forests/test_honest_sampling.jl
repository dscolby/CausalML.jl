using Test
using Random
using Statistics
using CausalML

@testset "Best split with estimation constraints" begin
    X = reshape(Float64.(1:20), :, 1)
    split_idx = collect(1:20)
    estimation_idx = collect(1:20)

    # Prefer a split that divides the splitting sample into equal halves.
    score_split = (parent, left, right) -> length(left) == 10 ? 1.0 : 0.0

    # Both estimation children must contain at least four observations.
    valid_leaf = idx -> length(idx) >= 4

    split = CausalML.best_split(
        X,
        split_idx,
        score_split;
        estimation_indices=estimation_idx,
        valid_estimation_leaf=valid_leaf,
        min_samples_split=4,
        min_samples_leaf=2,
        min_estimation_leaf=4,
        max_features=1,
        rng=MersenneTwister(123),
    )

    @test split !== nothing

    if split !== nothing
        @test length(split.left_estimation) >= 4
        @test length(split.right_estimation) >= 4

        @test valid_leaf(split.left_estimation)
        @test valid_leaf(split.right_estimation)

        @test length(split.left) >= 2
        @test length(split.right) >= 2

        @test sort(vcat(split.left, split.right)) == split_idx
        @test sort(vcat(split.left_estimation, split.right_estimation)) == estimation_idx

        @test isempty(intersect(split.left_estimation, split.right_estimation))
    end
end

@testset "fit_tree estimation-leaf callback" begin
    X = reshape(Float64.(1:40), :, 1)
    idx = collect(1:40)

    score_split = (parent, left, right) -> abs(mean(left) - mean(right))

    valid_leaf = idx -> length(idx) >= 4

    tree = CausalML.fit_tree(
        X,
        idx;
        estimation_indices=idx,
        score_split=score_split,
        min_samples_split=8,
        min_samples_leaf=2,
        min_estimation_leaf=4,
        valid_estimation_leaf=valid_leaf,
        max_depth=3,
        max_features=1,
        rng=MersenneTwister(123),
    )

    terminal_nodes = CausalML.apply_tree(tree, X)

    @test tree.n_leaves >= 1
    @test tree.n_splits == tree.n_leaves - 1

    # Every terminal estimation sample must satisfy the callback.
    for node in unique(terminal_nodes)
        @test valid_leaf(node.estimation_indices)
    end

    # Verify that the estimation observations are partitioned
    # across the terminal leaves without duplication or omission.
    leaf_indices = [node.estimation_indices for node in unique(terminal_nodes)]

    all_estimation_indices = reduce(vcat, leaf_indices; init=Int[])

    @test sort(all_estimation_indices) == idx
    @test length(unique(all_estimation_indices)) == length(idx)

    @test_throws ArgumentError CausalML.fit_tree(
        X,
        idx;
        estimation_indices=idx,
        score_split=score_split,
        min_samples_split=8,
        min_samples_leaf=2,
        min_estimation_leaf=4,
        valid_estimation_leaf=_ -> false,
        max_depth=3,
        max_features=1,
        rng=MersenneTwister(123),
    )
end

@testset "honest_subsample with separate group constraints" begin
    treatment = repeat([0, 1], 100)

    splitting_idx, estimation_idx = CausalML.honest_subsample(
        treatment;
        sample_fraction=0.8,
        estimation_fraction=0.5,
        min_split_per_arm=2,
        min_estimation_per_arm=1,
        rng=MersenneTwister(123),
    )

    # The two samples must be disjoint.
    @test isempty(intersect(splitting_idx, estimation_idx))

    # Each sample must contain the required number of observations
    # from both treatment arms.
    @test count(==(0), treatment[splitting_idx]) >= 2
    @test count(==(1), treatment[splitting_idx]) >= 2

    @test count(==(0), treatment[estimation_idx]) >= 1
    @test count(==(1), treatment[estimation_idx]) >= 1

    # Neither sample should contain duplicate observations.
    @test length(unique(splitting_idx)) == length(splitting_idx)
    @test length(unique(estimation_idx)) == length(estimation_idx)

    # With these settings, 80% of each arm is selected, then
    # divided equally between splitting and estimation.
    @test length(splitting_idx) == 80
    @test length(estimation_idx) == 80

    # Every selected observation belongs to exactly one sample.
    @test length(union(splitting_idx, estimation_idx)) == 160
end
