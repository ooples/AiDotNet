using AiDotNet.Interfaces;
using AiDotNet.Regression;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.Regression;

public class TimeSeriesRegressionTests : RegressionModelTestBase
{
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new TimeSeriesRegression<double>();

    /// <summary>
    /// This model fits an inner time series estimator (ARIMA by default) over a design matrix built
    /// from lagged targets and lagged predictors. The harness generates independent cross-sectional
    /// rows with no temporal ordering, so the lag structure the model exists to exploit carries no
    /// signal, and held-out R-squared and per-feature coefficient recovery measure that mismatch
    /// rather than the estimator. Its forecasting behaviour is exercised by the time series suites.
    /// </summary>
    protected override bool PredictiveQualityInvariantsApplicable => false;

    /// <summary>
    /// The monotonic-response probe varies one feature and expects the prediction to follow it. With the default
    /// ARIMA inner model nothing follows it: ARIMA is univariate in the target and reads a design row only for its
    /// time index (unknown here, since the harness's first column is not an evenly spaced clock), so every probe row
    /// gets the same one-step forecast, adjusted only by the recursive lag and Cochrane-Orcutt carry from the row
    /// before. The probe's predictions are identical whatever the probed and fixed features hold, and they settle
    /// toward a fixed point in the fourth decimal. Whether that settling counts as rising or falling depends on the
    /// fitted coefficients alone, so the invariant measured the direction of a feature-independent drift, not a learned
    /// coefficient direction: it passed under the Hannan-Rissanen fit and fails under the exact maximum-likelihood fit
    /// with neither saying anything about the feature.
    /// </summary>
    protected override bool MonotonicResponseInvariantApplicable => false;
}
