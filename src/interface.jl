"""The top-level type for all estimators in CausalML"""
abstract type AbstractCausalEstimator end

"""The top-level capability type for all estimators in CausalML"""
abstract type EffectCapability end

"""
Concrete struct for estimators that estimate average (unconditional) effects such as 
ATE/ATT etc.
"""
struct AverageEffect <: EffectCapability end

"""Concrete struct for estimators that estimate the CATE."""
struct ConditionalEffect <: EffectCapability end

"""Concrete struct for estimators that estimate unconditonal (ATE/ATT) and conditional 
(CATE) effects.
"""
struct DualEffect <: EffectCapability end

"""Struct for policy learners."""
struct PolicyLearning <: EffectCapability end

"""All estimators must implement this method and return the appropriate capability type."""
effect_capability(::Type{<:AbstractCausalEstimator}) = nothing
effect_capability(estimator::AbstractCausalEstimator) = effect_capability(typeof(estimator))

# Methods common to all estimators

"""
    is_fitted(estimator)

Throws an error if the estimator has not been fitted.

All estimators must implement this method.
"""
function is_fitted(estimator::AbstractCausalEstimator)
    return throw(MethodError(is_fitted, (estimator,)))
end

"""
    check_fitted(estimator)

This function wraps is_fitted and throws an error if the estimator has not been fitted.

All estimators must implement this method.
"""
function check_fitted(estimator::AbstractCausalEstimator)
    is_fitted(estimator) || throw(
        ArgumentError(
            "$(typeof(estimator)) has not been fitted. Call fit! before inference."
        ),
    )
    return nothing
end

"""
    fit!(estimator)

Fit an estimator to its data.
"""
fit!(estimator::AbstractCausalEstimator) = throw(MethodError(fit!, (estimator,)))

# Methods for CATE type estimators

"""
    predict(estimator, X)

Predict the CATE (or local CATE) for the given X.
"""
function predict(
    ::Union{ConditionalEffect,DualEffect},
    estimator::AbstractCausalEstimator,
    X::AbstractMatrix{<:Real},
)
    return throw(MethodError(predict, (estimator,)))
end
