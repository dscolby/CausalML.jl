using Statistics

include("../../src/forest/split_search.jl")

# A test scoring function using the required three-argument interface.
struct MeanDifferenceScore{T}
    y::T
end

function (score::MeanDifferenceScore)(parent, left, right)
    return abs(mean(score.y[left]) - mean(score.y[right]))
end

@testset "Split Search" begin
    @testset "Candidate Thresholds" begin
        x = collect(1.0:10.0)
        idx = collect(eachindex(x))

        thresholds = candidate_thresholds(x, idx)

        @test thresholds == collect(1.5:1.0:9.5)

        # Candidate reduction is deterministic and retains endpoints.
        reduced = candidate_thresholds(x, idx; max_candidates=3)

        @test reduced == [1.5, 5.5, 9.5]

        # Fewer than two unique finite values cannot produce a threshold.
        @test isempty(candidate_thresholds([1.0, 1.0, 1.0], [1, 2, 3]))
        @test isempty(candidate_thresholds([1.0, NaN, Inf], [1, 2, 3]))

        # Only values at the supplied observation indices are considered.
        @test candidate_thresholds([100.0, 1.0, 2.0, 3.0, 200.0], [2, 3, 4]) == [1.5, 2.5]

        @test_throws ArgumentError candidate_thresholds(x, idx; max_candidates=0)
    end

    @testset "Split Indices" begin
        x = collect(1.0:6.0)
        idx = collect(eachindex(x))

        left, right = split_indices(x, idx, 3.5)

        @test left == [1, 2, 3]
        @test right == [4, 5, 6]

        # Indices need not be consecutive or ordered.
        left, right = split_indices(x, [6, 2, 4, 1], 3.5)

        @test left == [2, 1]
        @test right == [6, 4]
    end

    @testset "Validate Split" begin
        left, right = [1, 2, 3], [4, 5, 6, 7, 8]

        @test validate_split(left, right, 8; min_samples_leaf=2, alpha=0.05)
        @test !validate_split([1], right, 6; min_samples_leaf=2)

        # alpha imposes a minimum child proportion.
        @test validate_split([1, 2], [3, 4, 5, 6, 7, 8], 8; min_samples_leaf=1, alpha=0.25)

        @test !validate_split([1, 2], [3, 4, 5, 6, 7, 8], 8; min_samples_leaf=1, alpha=0.30)
        @test_throws ArgumentError validate_split(left, right, 8; min_samples_leaf=0)
        @test_throws ArgumentError validate_split(left, right, 8; alpha=-0.1)
        @test_throws ArgumentError validate_split(left, right, 8; alpha=0.5)
        @test_throws ArgumentError validate_split(left, right, 8; alpha=NaN)
        @test_throws ArgumentError validate_split(left, right, 0)
    end

    @testset "Validate Data" begin
        idx = collect(1:10)

        @test isnothing(validate_data(3, 10, idx, idx, 2, 2, 1, 10, 2, 0.05))
        @test_throws ArgumentError validate_data(0, 10, idx, idx, 2, 2, 1, 10, 1, 0.05)
        @test_throws ArgumentError validate_data(3, 0, idx, idx, 2, 2, 1, 10, 1, 0.05)
        @test_throws ArgumentError validate_data(3, 10, Int[], idx, 2, 2, 1, 10, 1, 0.05)
        @test_throws ArgumentError validate_data(3, 10, idx, Int[], 2, 2, 1, 10, 1, 0.05)
        @test_throws ArgumentError validate_data(3, 10, idx, idx, 1, 2, 1, 10, 1, 0.05)
        @test_throws ArgumentError validate_data(3, 10, idx, idx, 2, 0, 1, 10, 1, 0.05)
        @test_throws ArgumentError validate_data(3, 10, idx, idx, 2, 2, 0, 10, 1, 0.05)
        @test_throws ArgumentError validate_data(3, 10, idx, idx, 2, 2, 1, 0, 1, 0.05)
        @test_throws ArgumentError validate_data(3, 10, idx, idx, 2, 2, 1, 10, 0, 0.05)
        @test_throws ArgumentError validate_data(3, 10, idx, idx, 2, 2, 1, 10, 4, 0.05)
        @test_throws ArgumentError validate_data(3, 10, idx, idx, 2, 2, 1, 10, 1, -0.1)
        @test_throws ArgumentError validate_data(3, 10, idx, idx, 2, 2, 1, 10, 1, 0.5)
        @test_throws BoundsError validate_data(3, 10, [1, 2, 11], idx, 2, 2, 1, 10, 1, 0.05)
        @test_throws BoundsError validate_data(3, 10, idx, [1, 2, 11], 2, 2, 1, 10, 1, 0.05)
        @test_throws ArgumentError validate_data(
            3, 10, [1, 2, 2], idx, 2, 2, 1, 10, 1, 0.05
        )
        @test_throws ArgumentError validate_data(
            3, 10, idx, [1, 2, 2], 2, 2, 1, 10, 1, 0.05
        )
    end

    @testset "Best Split" begin
        X = reshape(collect(1.0:6.0), :, 1)
        y = [0.0, 0.0, 0.0, 1.0, 1.0, 1.0]
        idx = collect(1:6)

        score_split = MeanDifferenceScore(y)

        split = best_split(
            X,
            idx,
            score_split;
            min_samples_split=2,
            min_samples_leaf=2,
            min_estimation_leaf=2,
            rng=MersenneTwister(123),
        )

        @test !isnothing(split)
        @test split.feature == 1
        @test split.threshold == 3.5
        @test split.gain ≈ 1.0
        @test split.left == [1, 2, 3]
        @test split.right == [4, 5, 6]
        @test split.left_estimation == [1, 2, 3]
        @test split.right_estimation == [4, 5, 6]

        # The scoring callback receives the parent, left, and right indices.
        parent_aware_score = function (parent, left, right)
            @assert parent == idx
            return abs(mean(y[left]) - mean(y[right]))
        end

        split_parent_aware = best_split(
            X,
            idx,
            parent_aware_score;
            min_samples_leaf=2,
            min_estimation_leaf=2,
            rng=MersenneTwister(123),
        )

        @test !isnothing(split_parent_aware)
        @test split_parent_aware.threshold == 3.5

        # Constant features cannot produce a split.
        X_constant = ones(6, 1)

        @test isnothing(
            best_split(
                X_constant, idx, score_split; min_samples_leaf=2, rng=MersenneTwister(123)
            ),
        )

        # A node that is too small cannot be split.
        @test isnothing(
            best_split(
                X,
                [1, 2],
                score_split;
                min_samples_split=3,
                min_samples_leaf=1,
                min_estimation_leaf=1,
                rng=MersenneTwister(123),
            ),
        )

        # Estimation leaves must independently satisfy their minimum size.
        @test isnothing(
            best_split(
                X,
                idx,
                score_split;
                estimation_indices=[1, 2, 3, 4],
                min_samples_leaf=2,
                min_estimation_leaf=3,
                rng=MersenneTwister(123),
            ),
        )
    end

    @testset "Random Feature Subsampling" begin
        # All features encode the same split, so whichever feature is
        # sampled should yield the same threshold and score.
        x = collect(1.0:10.0)
        X = repeat(reshape(x, :, 1), 1, 5)
        y = [zeros(5); ones(5)]
        idx = collect(1:10)

        score_split = MeanDifferenceScore(y)

        split_a = best_split(
            X,
            idx,
            score_split;
            max_features=2,
            min_samples_leaf=2,
            min_estimation_leaf=2,
            rng=MersenneTwister(42),
        )

        split_b = best_split(
            X,
            idx,
            score_split;
            max_features=2,
            min_samples_leaf=2,
            min_estimation_leaf=2,
            rng=MersenneTwister(42),
        )

        @test !isnothing(split_a)
        @test !isnothing(split_b)

        # The same seed selects the same feature subset and result.
        @test split_a.feature == split_b.feature
        @test split_a.threshold == split_b.threshold
        @test split_a.gain == split_b.gain

        @test 1 <= split_a.feature <= size(X, 2)
    end
end
