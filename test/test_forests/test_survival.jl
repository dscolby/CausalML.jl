using Statistics
using CausalML

@testset "IPCW Survival Functions" begin
    @testset "Survival IPCW" begin
        time = [2.0, 4.0, 6.0, 8.0]
        censor_survival = [0.5, 0.8, 1.0, 0.4]
        τ = 5.0

        z = CausalML.survival_ipcw(time, censor_survival, τ)

        # Expected: I(time > τ) / G(τ)
        expected = [0.0, 0.0, 1.0, 2.5]

        @test z isa Vector{Float64}
        @test length(z) == length(time)
        @test isapprox(z, expected; atol=1e-10)

        # Observations exactly at τ are not counted as surviving beyond τ.
        time_boundary, censor_boundary = [5.0, 5.1], [0.8, 0.8]

        z_boundary = CausalML.survival_ipcw(time_boundary, censor_boundary, τ)

        @test isapprox(z_boundary, [0.0, 1.25]; atol=1e-10)

        # Custom minimum censoring survival threshold.
        @test_throws ArgumentError CausalML.survival_ipcw(
            time, censor_survival, τ; min_censor_survival=0.5
        )

        # Input validation.
        @test_throws DimensionMismatch CausalML.survival_ipcw(time, censor_survival[1:3], τ)
    end

    @testset "RMST IPCW" begin
        time = [0.5, 1.5, 2.5]

        grid = [0.0, 1.0, 2.0]

        censor_survival = [
            1.0 0.8 0.5
            1.0 0.5 0.25
            1.0 1.0 0.8
        ]

        z = CausalML.rmst_ipcw(time, censor_survival, grid)

        # Trapezoidal integration weights:
        # [0.5, 1.0, 0.5]
        #
        # Observation 1:
        # [1/1.0, 0/0.8, 0/0.5] ⋅ weights = 0.5
        #
        # Observation 2:
        # [1/1.0, 1/0.5, 0/0.25] ⋅ weights = 2.5
        #
        # Observation 3:
        # [1/1.0, 1/1.0, 1/0.8] ⋅ weights = 2.125
        expected = [0.5, 2.5, 2.125]

        @test z isa Vector{Float64}
        @test length(z) == length(time)
        @test isapprox(z, expected; atol=1e-10)

        # All observations survive beyond the integration horizon.
        time_all_survive = [3.0, 4.0]

        censor_all_survive = [
            1.0 1.0 1.0
            1.0 1.0 1.0
        ]

        z_all_survive = CausalML.rmst_ipcw(time_all_survive, censor_all_survive, grid)

        @test isapprox(z_all_survive, [2.0, 2.0]; atol=1e-10)

        # No observations survive beyond the integration horizon.
        time_none_survive = [0.0, 0.5]
        censor_none_survive = [
            1.0 1.0 1.0
            1.0 1.0 1.0
        ]

        z_none_survive = CausalML.rmst_ipcw(time_none_survive, censor_none_survive, grid)

        @test isapprox(z_none_survive, [0.0, 0.5]; atol=1e-10)

        # Custom minimum censoring survival threshold.
        @test_throws ArgumentError CausalML.rmst_ipcw(
            time, censor_survival, grid; min_censor_survival=0.5
        )

        # Input validation.
        @test_throws DimensionMismatch CausalML.rmst_ipcw(
            time, censor_survival[1:2, :], grid
        )
        @test_throws DimensionMismatch CausalML.rmst_ipcw(
            time, censor_survival[:, 1:2], grid
        )
        @test_throws ArgumentError CausalML.rmst_ipcw(time, censor_survival, [0.0])
        @test_throws ArgumentError CausalML.rmst_ipcw(
            time, censor_survival, [0.0, 2.0, 1.0]
        )
        @test_throws ArgumentError CausalML.rmst_ipcw(
            time, censor_survival, [1.0, 2.0, 3.0]
        )
    end
end
