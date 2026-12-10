using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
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
    /// The default inner model is ARIMA, a univariate forecaster: it fits the target series from its own past and
    /// does not use the regressors of the lag design, so raising one feature cannot raise the forecast. The feature
    /// response of the regression configuration (ARIMAX(0,0,0) on the lag design, with the Cochrane-Orcutt step) is
    /// checked row by row against statsmodels by <c>ReferenceImplementation_ReproducesHeldOutPredictions</c>.
    /// </summary>
    protected override bool MonotonicResponseInvariantApplicable => false;

    protected override string? Reference => "statsmodels.OLS on [x_t, x_(t-1), y_(t-1), trend] + two-step Cochrane-Orcutt, recursive forecast";

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateReferenceModel(RegressionReference reference, int featureCount)
        => new TimeSeriesRegression<double>(new ARIMAXModelOptions<double>
        {
            // A regression on the lag design with white-noise errors: ARIMAX(0,0,0) over
            // [x_t, x_(t-1), y_(t-1), trend], i.e. 2 + 2 + 1 + 1 exogenous columns.
            ModelType = TimeSeriesModelType.ARIMAX, AROrder = 0, MAOrder = 0, DifferenceOrder = 0,
            ExogenousVariables = 2 * featureCount + 2, LagOrder = 1, IncludeTrend = true, AutocorrelationCorrection = true,
        });
}
