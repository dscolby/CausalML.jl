@testset "Honest Sampling" begin
    @testset "Best Split with Estimation Constraints" begin
        X = reshape(Float64.(1:20), :, 1)
        split_idx = collect(1:20)
        estimation_idx = collect(1:20)

        # Prefer a split that divides the splitting sample into equal halves.
        score_split = (_, left, _) -> length(left) == 10 ? 1.0 : 0.0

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
            @test sort(vcat(split.left_estimation, split.right_estimation)) ==
                estimation_idx

            @test isempty(intersect(split.left_estimation, split.right_estimation))
        end
    end

    @testset "Tree Fitting Leaf Estimation Callback" begin
        X, idx = reshape(Float64.(1:40), :, 1), collect(1:40)

        score_split = (_, left, right) -> abs(mean(left) - mean(right))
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

    @testset "Honest Sampling with Separate Group Constraints" begin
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

    @testset "Honest Subsampling" begin
        treatment = vcat(zeros(Int, 20), ones(Int, 20))

        splitting_indices, estimation_indices = CausalML.honest_subsample(
            treatment;
            sample_fraction=0.8,
            estimation_fraction=0.5,
            min_split_per_arm=2,
            min_estimation_per_arm=2,
            rng=MersenneTwister(123),
        )

        @test length(splitting_indices) == 16
        @test length(estimation_indices) == 16

        @test length(unique(splitting_indices)) == 16
        @test length(unique(estimation_indices)) == 16

        @test isempty(intersect(splitting_indices, estimation_indices))

        @test all(i -> 1 <= i <= length(treatment), splitting_indices)
        @test all(i -> 1 <= i <= length(treatment), estimation_indices)

        @test count(i -> treatment[i] == 0, splitting_indices) == 8
        @test count(i -> treatment[i] == 1, splitting_indices) == 8

        @test count(i -> treatment[i] == 0, estimation_indices) == 8
        @test count(i -> treatment[i] == 1, estimation_indices) == 8

        # Repeated calls with the same seed should produce identical samples.
        splitting_2, estimation_2 = CausalML.honest_subsample(
            treatment;
            sample_fraction=0.8,
            estimation_fraction=0.5,
            min_split_per_arm=2,
            min_estimation_per_arm=2,
            rng=MersenneTwister(123),
        )

        @test splitting_indices == splitting_2
        @test estimation_indices == estimation_2
    end

    @testset "Honest Subsampling Validation" begin
        treatment = vcat(zeros(Int, 10), ones(Int, 10))

        @test_throws ArgumentError CausalML.honest_subsample(treatment; sample_fraction=0.0)

        @test_throws ArgumentError CausalML.honest_subsample(treatment; sample_fraction=1.1)

        @test_throws ArgumentError CausalML.honest_subsample(
            treatment; estimation_fraction=0.0
        )

        @test_throws ArgumentError CausalML.honest_subsample(
            treatment; estimation_fraction=1.0
        )

        @test_throws ArgumentError CausalML.honest_subsample(treatment; min_split_per_arm=0)

        @test_throws ArgumentError CausalML.honest_subsample(
            treatment; min_estimation_per_arm=0
        )

        @test_throws ArgumentError CausalML.honest_subsample(fill(2, 20))

        # Insufficient observations in one treatment arm.
        small_treatment = vcat(zeros(Int, 2), ones(Int, 2))

        @test_throws ArgumentError CausalML.honest_subsample(
            small_treatment;
            sample_fraction=0.5,
            estimation_fraction=0.5,
            min_split_per_arm=1,
            min_estimation_per_arm=1,
        )
    end
end
