include("../../src/forest/pseudo_outcomes.jl")

@testset "Generalized Random Forest Pseudo-Outcomes" begin
    @testset "Scalar Outcome and Scalar Treatment" begin
        ỹ = [1.0, 2.0, 4.0, 8.0]
        t̃ = [0.0, 1.0, 2.0, 3.0]
        idx = [1, 2, 3, 4]

        ρ = pseudo_outcomes(ỹ, t̃, idx)

        # Centered treatment scores:
        # dw = [-1.5, -0.5, 0.5, 1.5]
        #
        # Centered outcome scores:
        # dy = [-2.75, -1.75, 0.25, 4.25]
        #
        # Treatment second moment:
        # A = mean(dw.^2) = 1.25
        #
        # Treatment coefficient:
        # β = dot(dw, dy) / sum(dw.^2) = 2.3
        #
        # Expected pseudo-outcomes:
        expected = [-0.84, 0.24, -0.36, 0.96]

        @test ρ isa Vector{Float64}
        @test length(ρ) == length(idx)
        @test isapprox(ρ, expected; atol=1e-10)

        # Parent node must contain at least two observations.
        @test_throws ArgumentError pseudo_outcomes(ỹ, t̃, [1])

        # Treatment must have sufficient variation.
        constant_treatment = ones(4)

        @test_throws ArgumentError pseudo_outcomes(ỹ, constant_treatment, idx)
    end

    @testset "Scalar Outcome and Multiple Treatments" begin
        ỹ = [1.0, 2.0, 3.0, 7.0]

        # Orthogonal, centered treatment scores.
        t̃ = [
            -1.0 -1.0
            -1.0 1.0
            1.0 -1.0
            1.0 1.0
        ]

        idx = [1, 2, 3, 4]

        ρ = pseudo_outcomes(ỹ, t̃, idx)

        # Treatment second-moment matrix:
        # A = D' * D / 4 = I
        #
        # Treatment coefficients:
        # β = [1.75, 1.25]
        #
        # Residuals:
        # r = [0.75, -0.75, -0.75, 0.75]
        #
        # Expected pseudo-outcomes:
        expected = [
            -0.75 -0.75
            0.75 -0.75
            -0.75 0.75
            0.75 0.75
        ]

        @test ρ isa Matrix{Float64}
        @test size(ρ) == (length(idx), size(t̃, 2))
        @test isapprox(ρ, expected; atol=1e-10)

        # Parent node must contain at least two observations.
        @test_throws ArgumentError pseudo_outcomes(ỹ, t̃, [1])

        # Linearly dependent treatments produce a singular matrix.
        singular_treatment = [
            -1.0 -1.0
            -1.0 -1.0
            1.0 1.0
            1.0 1.0
        ]

        @test_throws SingularException pseudo_outcomes(ỹ, singular_treatment, idx)
    end

    @testset "Multiple Outcomes and Scalar Treatment" begin
        ỹ = [
            1.0 2.0
            2.0 4.0
            4.0 8.0
            8.0 16.0
        ]

        t̃ = [0.0, 1.0, 2.0, 3.0]
        idx = [1, 2, 3, 4]

        ρ = pseudo_outcomes(ỹ, t̃, idx)

        # The second outcome is twice the first outcome.
        # Its pseudo-outcomes should therefore also be twice as large.
        expected = [
            -0.84 -1.68
            0.24 0.48
            -0.36 -0.72
            0.96 1.92
        ]

        @test ρ isa Matrix{Float64}
        @test size(ρ) == (length(idx), size(ỹ, 2))
        @test isapprox(ρ, expected; atol=1e-10)

        # Each column should match the corresponding scalar-outcome call.
        for j in axes(ỹ, 2)
            expected_column = pseudo_outcomes(ỹ[:, j], t̃, idx)

            @test isapprox(ρ[:, j], expected_column; atol=1e-10)
        end
    end

    @testset "Multiple Outcomes and Multiple Treatments" begin
        ỹ = [
            1.0 2.0
            2.0 4.0
            3.0 6.0
            7.0 14.0
        ]

        t̃ = [
            -1.0 -1.0
            -1.0 1.0
            1.0 -1.0
            1.0 1.0
        ]

        idx = [1, 2, 3, 4]

        ρ = pseudo_outcomes(ỹ, t̃, idx)

        expected = zeros(4, 2, 2)

        expected[:, :, 1] = [
            -0.75 -0.75
            0.75 -0.75
            -0.75 0.75
            0.75 0.75
        ]

        # The second outcome is twice the first outcome.
        expected[:, :, 2] = 2 .* expected[:, :, 1]

        @test ρ isa Array{Float64,3}
        @test size(ρ) == (length(idx), size(t̃, 2), size(ỹ, 2))
        @test isapprox(ρ, expected; atol=1e-10)

        # Each outcome slice should match the corresponding
        # scalar-outcome, multiple-treatment call.
        for j in axes(ỹ, 2)
            expected_slice = pseudo_outcomes(ỹ[:, j], t̃, idx)

            @test isapprox(ρ[:, :, j], expected_slice; atol=1e-10)
        end
    end

    @testset "Instrumental Variables" begin
        ỹ = [1.0, 3.0, 2.0, 7.0]
        w̃ = [0.0, 1.0, 2.0, 3.0]
        z̃ = [1.0, 2.0, 1.0, 2.0]
        idx = [1, 2, 3, 4]

        ρ = pseudo_outcomes(ỹ, w̃, z̃, idx)

        # IV Jacobian:
        # A = dot(z̃, w̃) / 4 = 2.5
        #
        # IV coefficient:
        # β = dot(z̃, ỹ) / dot(z̃, w̃) = 2.3
        #
        # Estimating-equation residual:
        # r = [1.0, 0.7, -2.6, 0.1]
        #
        # Expected pseudo-outcomes:
        expected = [0.4, 0.56, -1.04, 0.08]

        @test ρ isa Vector{Float64}
        @test length(ρ) == length(idx)
        @test isapprox(ρ, expected; atol=1e-10)

        # Parent node must contain at least two observations.
        @test_throws ArgumentError pseudo_outcomes(ỹ, w̃, z̃, [1])

        # A zero IV Jacobian indicates an unidentified local coefficient.
        zero_instrument = zeros(4)

        @test_throws ArgumentError pseudo_outcomes(ỹ, w̃, zero_instrument, idx)

        # A zero endogenous treatment also produces a zero Jacobian.
        zero_treatment = zeros(4)

        @test_throws ArgumentError pseudo_outcomes(ỹ, zero_treatment, z̃, idx)
    end
end
