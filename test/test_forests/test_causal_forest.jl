@testset "Causal Forest" begin
    @testset "Causal Forest Constructor" begin
        forest = CausalML.CausalForest()

        @test forest.n_trees == 100
        @test forest.treatment_probability == 0.5
        @test forest.sample_fraction == 0.5
        @test forest.estimation_fraction == 0.5
        @test forest.min_estimation_per_arm == 2
        @test forest.min_samples_split == 10
        @test forest.min_samples_leaf == 5
        @test forest.max_depth == 10
        @test forest.max_features == typemax(Int)
        @test forest.max_candidates == typemax(Int)
        @test forest.min_gain == 0.0
        @test forest.alpha == 0.05
        @test forest.state === nothing
        @test !CausalML.is_fitted(forest)

        @test CausalML.effect_capability(typeof(forest)) isa CausalML.ConditionalEffect

        custom_forest = CausalML.CausalForest(
            n_trees=20,
            treatment_probability=0.4,
            sample_fraction=0.8,
            estimation_fraction=0.6,
            min_estimation_per_arm=3,
            min_samples_split=12,
            min_samples_leaf=6,
            max_depth=5,
            max_features=2,
            max_candidates=50,
            min_gain=0.01,
            alpha=0.1,
        )

        @test custom_forest.n_trees == 20
        @test custom_forest.treatment_probability == 0.4
        @test custom_forest.sample_fraction == 0.8
        @test custom_forest.estimation_fraction == 0.6
        @test custom_forest.min_estimation_per_arm == 3
        @test custom_forest.min_samples_split == 12
        @test custom_forest.min_samples_leaf == 6
        @test custom_forest.max_depth == 5
        @test custom_forest.max_features == 2
        @test custom_forest.max_candidates == 50
        @test custom_forest.min_gain == 0.01
        @test custom_forest.alpha == 0.1
    end

    @testset "Causal Forest Hyperparameter Validation" begin
        @test_throws ArgumentError CausalML.CausalForest(n_trees=0)
        @test_throws ArgumentError CausalML.CausalForest(treatment_probability=0.0)
        @test_throws ArgumentError CausalML.CausalForest(treatment_probability=1.0)
        @test_throws ArgumentError CausalML.CausalForest(treatment_probability=NaN)
        @test_throws ArgumentError CausalML.CausalForest(sample_fraction=0.0)
        @test_throws ArgumentError CausalML.CausalForest(sample_fraction=1.1)
        @test_throws ArgumentError CausalML.CausalForest(estimation_fraction=0.0)
        @test_throws ArgumentError CausalML.CausalForest(estimation_fraction=1.0)
        @test_throws ArgumentError CausalML.CausalForest(min_estimation_per_arm=0)
        @test_throws ArgumentError CausalML.CausalForest(min_samples_split=1)
        @test_throws ArgumentError CausalML.CausalForest(min_samples_leaf=0)
        @test_throws ArgumentError CausalML.CausalForest(max_depth=-1)
        @test_throws ArgumentError CausalML.CausalForest(max_features=0)
        @test_throws ArgumentError CausalML.CausalForest(max_candidates=0)
        @test_throws ArgumentError CausalML.CausalForest(min_gain=-1.0)
        @test_throws ArgumentError CausalML.CausalForest(min_gain=Inf)
        @test_throws ArgumentError CausalML.CausalForest(alpha=-0.1)
        @test_throws ArgumentError CausalML.CausalForest(alpha=0.5)
        @test_throws ArgumentError CausalML.CausalForest(alpha=NaN)
    end

    # Construct a deterministic dataset with heterogeneous treatment effects.
    function make_causal_forest_data(n_per_arm=200)
        x = collect(range(-1.0, 1.0; length=n_per_arm))

        X = reshape(vcat(x, x), :, 1)

        treatment = vcat(zeros(Int, n_per_arm), ones(Int, n_per_arm))

        baseline = 1.5 .* x .+ 0.25 .* x .^ 2
        treatment_effect = ifelse.(x .<= 0.0, 2.0, -1.0)

        y = vcat(baseline, baseline .+ treatment_effect)

        return X, y, treatment
    end

    @testset "Causal Tree Fitting" begin
        X, y, treatment = make_causal_forest_data()

        forest = CausalML.CausalForest(
            sample_fraction=0.8,
            estimation_fraction=0.5,
            min_estimation_per_arm=3,
            min_samples_split=10,
            min_samples_leaf=8,
            max_depth=3,
            max_features=1,
            max_candidates=20,
        )

        tree = CausalML.fit_causal_tree(
            forest, X, y, treatment; max_features=1, rng=MersenneTwister(123)
        )

        @test tree isa CausalML.DecisionTree
        @test tree.n_features == size(X, 2)
        @test tree.n_leaves >= 1
        @test tree.n_splits >= 0
        @test tree.n_splits == tree.n_leaves - 1

        @test length(tree.feature_importance) == size(X, 2)
        @test all(isfinite, tree.feature_importance)
        @test all(>=(0.0), tree.feature_importance)

        @test isapprox(sum(tree.feature_importance), 1.0; atol=1e-12) ||
            isapprox(sum(tree.feature_importance), 0.0; atol=1e-12)

        # Every terminal estimation leaf must contain both treatment arms.
        terminal_indices = CausalML.leaf_indices(tree, X)

        for indices in terminal_indices
            @test count(i -> treatment[i] == 1, indices) >= 3
            @test count(i -> treatment[i] == 0, indices) >= 3
        end
    end

    @testset "Causal Forest Fitting" begin
        X, y, treatment = make_causal_forest_data()

        forest = CausalML.CausalForest(
            n_trees=12,
            sample_fraction=0.8,
            estimation_fraction=0.5,
            min_estimation_per_arm=3,
            min_samples_split=10,
            min_samples_leaf=8,
            max_depth=3,
            max_features=1,
            max_candidates=20,
        )

        @test !CausalML.is_fitted(forest)
        @test forest.state === nothing

        fitted_forest = CausalML.fit!(forest, X, y, treatment; rng=MersenneTwister(123))

        @test fitted_forest === forest
        @test CausalML.is_fitted(forest)
        @test forest.state !== nothing

        state = something(forest.state)

        @test length(state.trees) == forest.n_trees
        @test length(state.outcome) == length(y)
        @test length(state.treatment) == length(treatment)
        @test state.n_features == size(X, 2)

        @test state.outcome == Float64.(y)
        @test state.treatment == Int.(treatment)

        for tree in state.trees
            @test tree isa CausalML.DecisionTree
            @test tree.n_features == size(X, 2)
            @test tree.n_leaves >= 1
            @test tree.n_splits == tree.n_leaves - 1
        end
    end

    @testset "Causal Forest Prediction" begin
        X, y, treatment = make_causal_forest_data()

        forest = CausalML.CausalForest(
            n_trees=12,
            sample_fraction=0.8,
            estimation_fraction=0.5,
            min_estimation_per_arm=3,
            min_samples_split=10,
            min_samples_leaf=8,
            max_depth=3,
            max_features=1,
            max_candidates=20,
        )

        CausalML.fit!(forest, X, y, treatment; rng=MersenneTwister(123))

        predictions = CausalML.predict(forest, X)

        @test predictions isa Vector{Float64}
        @test length(predictions) == size(X, 1)
        @test all(isfinite, predictions)

        # Prediction should also work for new observations.
        X_new = reshape([-0.75, -0.25, 0.25, 0.75], :, 1)
        new_predictions = CausalML.predict(forest, X_new)

        @test length(new_predictions) == size(X_new, 1)
        @test all(isfinite, new_predictions)

        # Empty prediction input should return an empty vector.
        empty_X = Matrix{Float64}(undef, 0, size(X, 2))
        empty_predictions = CausalML.predict(forest, empty_X)

        @test isempty(empty_predictions)
        @test empty_predictions isa Vector{Float64}
    end

    @testset "Prediction Validation" begin
        X, y, treatment = make_causal_forest_data()

        forest = CausalML.CausalForest(
            n_trees=5,
            sample_fraction=0.8,
            estimation_fraction=0.5,
            min_estimation_per_arm=3,
            max_depth=2,
            max_features=1,
        )

        @test_throws ArgumentError CausalML.predict(forest, X)

        CausalML.fit!(forest, X, y, treatment; rng=MersenneTwister(123))

        # Incorrect number of features.
        X_wrong_features = zeros(size(X, 1), 2)

        @test_throws DimensionMismatch CausalML.predict(forest, X_wrong_features)

        # Non-finite prediction features.
        X_nonfinite = copy(X)
        X_nonfinite[1, 1] = NaN

        @test_throws ArgumentError CausalML.predict(forest, X_nonfinite)
    end

    @testset "Training Data Validation" begin
        X, y, treatment = make_causal_forest_data()

        forest = CausalML.CausalForest(n_trees=5, max_features=1)

        @test_throws DimensionMismatch CausalML.fit!(
            forest, X, y[1:(end - 1)], treatment; rng=MersenneTwister(123)
        )

        @test_throws DimensionMismatch CausalML.fit!(
            forest, X, y, treatment[1:(end - 1)]; rng=MersenneTwister(123)
        )

        # Non-finite feature values.
        X_nonfinite = copy(X)
        X_nonfinite[1, 1] = Inf

        @test_throws ArgumentError CausalML.fit!(
            forest, X_nonfinite, y, treatment; rng=MersenneTwister(123)
        )

        # Non-finite outcomes.
        y_nonfinite = copy(y)
        y_nonfinite[1] = NaN

        @test_throws ArgumentError CausalML.fit!(
            forest, X, y_nonfinite, treatment; rng=MersenneTwister(123)
        )

        # Treatment must be binary.
        invalid_treatment = copy(treatment)
        invalid_treatment[1] = 2

        @test_throws ArgumentError CausalML.fit!(
            forest, X, y, invalid_treatment; rng=MersenneTwister(123)
        )

        # Both treatment groups must be represented.
        no_control = ones(Int, length(treatment))

        @test_throws ArgumentError CausalML.fit!(
            forest, X, y, no_control; rng=MersenneTwister(123)
        )
    end

    @testset "Failed Fit Preserves Previous State" begin
        X, y, treatment = make_causal_forest_data()

        forest = CausalML.CausalForest(
            n_trees=5,
            sample_fraction=0.8,
            estimation_fraction=0.5,
            min_estimation_per_arm=3,
            max_depth=2,
            max_features=1,
        )

        CausalML.fit!(forest, X, y, treatment; rng=MersenneTwister(123))

        previous_state = forest.state

        invalid_y = copy(y)
        invalid_y[1] = NaN

        @test_throws ArgumentError CausalML.fit!(
            forest, X, invalid_y, treatment; rng=MersenneTwister(456)
        )

        @test forest.state === previous_state
        @test CausalML.is_fitted(forest)
    end

    @testset "Reproducibility" begin
        X, y, treatment = make_causal_forest_data()

        forest_1 = CausalML.CausalForest(
            n_trees=5,
            sample_fraction=0.8,
            estimation_fraction=0.5,
            min_estimation_per_arm=3,
            max_depth=3,
            max_features=1,
            max_candidates=20,
        )

        forest_2 = CausalML.CausalForest(
            n_trees=5,
            sample_fraction=0.8,
            estimation_fraction=0.5,
            min_estimation_per_arm=3,
            max_depth=3,
            max_features=1,
            max_candidates=20,
        )

        CausalML.fit!(forest_1, X, y, treatment; rng=MersenneTwister(123))

        CausalML.fit!(forest_2, X, y, treatment; rng=MersenneTwister(123))

        predictions_1 = CausalML.predict(forest_1, X)
        predictions_2 = CausalML.predict(forest_2, X)

        @test predictions_1 == predictions_2
    end
end
