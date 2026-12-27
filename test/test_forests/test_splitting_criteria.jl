"""
Generate a deterministic vector with a specified sample mean
and sample variance.

Uses symmetric values around the mean to avoid random variation.
"""
function make_group(n::Int, μ::Float64, σ²::Float64)
    @assert iseven(n)

    a = sqrt(σ² * (n - 1) / n)

    return vcat(fill(μ - a, n ÷ 2), fill(μ + a, n ÷ 2))
end

@testset "Splitting Criteria" begin
    # Test data is based on the examples in the CausalML book:
    # https://www.causalmlbook.com/causal-trees-and-forests.html#honest-causal-tree-ct-h-method

    # Left child
    y_left_treated, y_left_control = make_group(1500, 5.5, 4.0), make_group(1000, 3.0, 5.0)
    y_left, t_left = vcat(y_left_treated, y_left_control),
    vcat(ones(Int, 1500), zeros(Int, 1000))

    # Right child
    y_right_treated, y_right_control = make_group(2300, 6.0, 6.0),
    make_group(1200, 4.5, 4.0)
    y_right, t_right = vcat(y_right_treated, y_right_control),
    vcat(ones(Int, 2300), zeros(Int, 1200))

    # Tree parameters
    n_tr, n_est = 6000, 4000
    p = mean(vcat(t_left, t_right))

    # Intermediate values
    μₜ_l, μ꜀_l = mean(y_left[t_left .== 1]), mean(y_left[t_left .== 0])
    μₜ_r, μ꜀_r = mean(y_right[t_right .== 1]), mean(y_right[t_right .== 0])

    @testset "Expected Mean Squared Error" begin
        @testset "Child EMSE" begin
            left_emse = CausalML.child_emse(p, μₜ_l, μ꜀_l, n_tr, n_est, t_left, y_left)
            right_emse = CausalML.child_emse(p, μₜ_r, μ꜀_r, n_tr, n_est, t_right, y_right)

            @test isapprox(left_emse, 6.241686602870813, atol=1e-10)
            @test isapprox(right_emse, 2.2415071770334927, atol=1e-10)

            @test_throws ArgumentError CausalML.child_emse(
                0.0, μₜ_l, μ꜀_l, n_tr, n_est, t_left, y_left
            )
            @test_throws ArgumentError CausalML.child_emse(
                1.0, μₜ_l, μ꜀_l, n_tr, n_est, t_left, y_left
            )
            @test_throws ArgumentError CausalML.child_emse(
                p, μₜ_l, μ꜀_l, 0, n_est, t_left, y_left
            )
            @test_throws ArgumentError CausalML.child_emse(
                p, μₜ_l, μ꜀_l, n_tr, 0, t_left, y_left
            )
            @test_throws ArgumentError CausalML.child_emse(
                p, μₜ_l, μ꜀_l, n_tr, n_est, zeros(Int, length(t_left)), y_left
            )
        end

        @testset "Parent EMSE" begin
            ancestor_emse = CausalML.parent_emse(
                μₜ_l, μ꜀_l, μₜ_r, μ꜀_r, y_left, y_right, t_left, t_right
            )

            @test isapprox(ancestor_emse, 3.9380408530024478, atol=1e-10)

            @test_throws ArgumentError CausalML.parent_emse(
                μₜ_l, μ꜀_l, μₜ_r, μ꜀_r, y_left, y_right, ones(Int, length(t_left)), t_right
            )
        end

        @testset "EMSE gain" begin
            gain = CausalML.emse_gain(p, y_left, y_right, t_left, t_right, n_tr, n_est)

            @test isapprox(gain, 0.02979224853673834, atol=1e-10)
            @test gain > 0

            @test_throws ArgumentError CausalML.emse_gain(
                0.0, y_left, y_right, t_left, t_right, n_tr, n_est
            )
            @test_throws ArgumentError CausalML.emse_gain(
                p, y_left, y_right, ones(Int, length(t_left)), t_right, n_tr, n_est
            )
        end
    end

    @testset "Treatment Group Validation" begin
        treatment = [1, 1, 0, 0]
        outcome = [2.0, 3.0, 1.0, 2.0]

        @test CausalML.validate_treatment_groups(treatment, outcome) === nothing
        @test CausalML.validate_treatment_groups(
            [1, 1, 1, 0, 0, 0], [2.0, 3.0, 4.0, 1.0, 2.0, 3.0]; min_per_group=2
        ) === nothing

        @test_throws DimensionMismatch CausalML.validate_treatment_groups([1, 0], [1.0])
        @test_throws ArgumentError CausalML.validate_treatment_groups(
            [1, 1, 1, 1], [1.0, 2.0, 3.0, 4.0]
        )
        @test_throws ArgumentError CausalML.validate_treatment_groups(
            [0, 0, 0, 0], [1.0, 2.0, 3.0, 4.0]
        )
        @test_throws ArgumentError CausalML.validate_treatment_groups(
            [0, 1, 2, 1], [1.0, 2.0, 3.0, 4.0]
        )

        @test_throws ArgumentError CausalML.validate_treatment_groups(
            [0, 0, 1, 1], [1.0, 2.0, 3.0, 4.0]; min_per_group=3
        )
    end

    @testset "Regression Split Criteria" begin
        @testset "Vector Regression Gain" begin
            y = [0.0, 0.0, 0.0, 1.0, 1.0, 1.0]
            parent = collect(1:6)
            left, right = [1, 2, 3], [4, 5, 6]

            gain = CausalML.regression_split_gain(y, parent, left, right)

            @test isapprox(gain, 1.5; atol=1e-12)
            @test gain > 0

            # A split that does not separate the outcomes has no gain.
            y_constant = fill(2.0, 6)
            @test isapprox(
                CausalML.regression_split_gain(y_constant, parent, left, right),
                0.0;
                atol=1e-12,
            )

            @test_throws ArgumentError CausalML.regression_split_gain(y, Int[], left, right)
            @test_throws ArgumentError CausalML.regression_split_gain(
                y, parent, Int[], right
            )
            @test_throws ArgumentError CausalML.regression_split_gain(
                y, parent, left, Int[]
            )
        end

        @testset "Matrix Regression Gain" begin
            Y = [
                0.0 1.0
                0.0 1.0
                0.0 1.0
                1.0 0.0
                1.0 0.0
                1.0 0.0
            ]

            parent = collect(1:6)
            left = [1, 2, 3]
            right = [4, 5, 6]

            gain = CausalML.regression_split_gain(Y, parent, left, right)

            # The two columns each contribute a gain of 1.5.
            @test isapprox(gain, 3.0; atol=1e-12)

            @test_throws ArgumentError CausalML.regression_split_gain(Y, Int[], left, right)
            @test_throws ArgumentError CausalML.regression_split_gain(
                Y, parent, Int[], right
            )
            @test_throws ArgumentError CausalML.regression_split_gain(
                Y, parent, left, Int[]
            )
        end

        @testset "Best Regression Split" begin
            X = reshape(Float64.(1:6), :, 1)
            y = [0.0, 0.0, 0.0, 1.0, 1.0, 1.0]
            idx = collect(1:6)

            split = CausalML.best_regression_split(
                X, y, idx; min_samples_leaf=2, min_estimation_leaf=1, alpha=0.0
            )

            @test split !== nothing
            @test split.feature == 1
            @test isapprox(split.threshold, 3.5; atol=1e-12)
            @test split.left == [1, 2, 3]
            @test split.right == [4, 5, 6]
            @test isapprox(split.gain, 1.5; atol=1e-12)

            # Matrix-valued regression targets are supported.
            Y = hcat(y, reverse(y))
            matrix_split = CausalML.best_regression_split(
                X, Y, idx; min_samples_split=2, min_samples_leaf=1, alpha=0.0
            )

            @test matrix_split !== nothing
            @test matrix_split.feature == 1
            @test matrix_split.left == [1, 2, 3]
            @test matrix_split.right == [4, 5, 6]
            @test isapprox(matrix_split.gain, 3.0; atol=1e-12)

            @test_throws DimensionMismatch CausalML.best_regression_split(
                X, y[1:5], idx; min_samples_split=2, min_samples_leaf=1, alpha=0.0
            )

            # A constant feature cannot produce a valid split.
            constant_X = ones(6, 1)

            @test CausalML.best_regression_split(
                constant_X, y, idx; min_samples_split=2, min_samples_leaf=1, alpha=0.0
            ) === nothing
        end
    end

    @testset "Classification Split Criteria" begin
        @testset "Gini Impurity" begin
            y = [:a, :a, :b, :b]

            @test isapprox(CausalML.gini_impurity(y, 1:4), 0.5; atol=1e-12)
            @test isapprox(CausalML.gini_impurity(y, [1, 2]), 0.0; atol=1e-12)
            @test_throws ArgumentError CausalML.gini_impurity(y, Int[])
        end

        @testset "Classification Gain" begin
            y = [:a, :a, :a, :b, :b, :b]
            parent = collect(1:6)
            left = [1, 2, 3]
            right = [4, 5, 6]

            gain = CausalML.classification_split_gain(y, parent, left, right)

            @test isapprox(gain, 0.5; atol=1e-12)
            @test gain > 0

            # No reduction in impurity when both children retain the same mix.
            # No reduction in impurity when both children retain the same class proportions.
            y_mixed = [:a, :a, :b, :b, :a, :a, :b, :b]
            parent = collect(1:8)
            left = [1, 2, 3, 4]
            right = [5, 6, 7, 8]

            @test isapprox(
                CausalML.classification_split_gain(y_mixed, parent, left, right),
                0.0;
                atol=1e-12,
            )

            @test_throws ArgumentError CausalML.classification_split_gain(
                y, Int[], left, right
            )
            @test_throws ArgumentError CausalML.classification_split_gain(
                y, parent, Int[], right
            )
            @test_throws ArgumentError CausalML.classification_split_gain(
                y, parent, left, Int[]
            )
        end

        @testset "Best Classification Split" begin
            X = reshape(Float64.(1:6), :, 1)
            y = [:a, :a, :a, :b, :b, :b]
            idx = collect(1:6)

            split = CausalML.best_classification_split(
                X, y, idx; min_samples_split=2, min_samples_leaf=1, alpha=0.0
            )

            @test split !== nothing
            @test split.feature == 1
            @test isapprox(split.threshold, 3.5; atol=1e-12)
            @test split.left == [1, 2, 3]
            @test split.right == [4, 5, 6]
            @test isapprox(split.gain, 0.5; atol=1e-12)

            @test_throws DimensionMismatch CausalML.best_classification_split(
                X, y[1:5], idx; min_samples_split=2, min_samples_leaf=1, alpha=0.0
            )

            constant_X = ones(6, 1)
            @test CausalML.best_classification_split(
                constant_X, y, idx; min_samples_split=2, min_samples_leaf=1, alpha=0.0
            ) === nothing
        end
    end

    @testset "Pseudo-Outcome Splitting" begin
        X = reshape(Float64.(1:6), :, 1)
        idx = collect(1:6)

        @testset "Vector Pseudo-Outcomes" begin
            rho = [0.0, 0.0, 0.0, 1.0, 1.0, 1.0]

            split = CausalML.best_pseudo_outcome_split(
                X, rho, idx; min_samples_split=2, min_samples_leaf=1, alpha=0.0
            )

            @test split !== nothing
            @test split.feature == 1
            @test isapprox(split.threshold, 3.5; atol=1e-12)
            @test split.left == [1, 2, 3]
            @test split.right == [4, 5, 6]
            @test isapprox(split.gain, 1.5; atol=1e-12)
        end

        @testset "Matrix Pseudo-Outcomes" begin
            rho = [
                0.0 1.0
                0.0 1.0
                0.0 1.0
                1.0 0.0
                1.0 0.0
                1.0 0.0
            ]

            split = CausalML.best_pseudo_outcome_split(
                X, rho, idx; min_samples_split=2, min_samples_leaf=1, alpha=0.0
            )

            @test split !== nothing
            @test split.feature == 1
            @test split.left == [1, 2, 3]
            @test split.right == [4, 5, 6]
            @test isapprox(split.gain, 3.0; atol=1e-12)
        end

        @testset "Dimension Mismatch" begin
            rho = [0.0, 0.0, 0.0, 1.0, 1.0, 1.0]

            @test_throws DimensionMismatch CausalML.best_pseudo_outcome_split(
                X, rho[1:5], idx; min_samples_split=2, min_samples_leaf=1, alpha=0.0
            )
        end
    end
end
