using AiDotNet.Interfaces;
using AiDotNet.TimeSeries.AnomalyDetection;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.TimeSeries;

public class TimeSeriesIsolationForestTests : TimeSeriesModelTestBase
{
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new TimeSeriesIsolationForest<double>();

    // TimeSeriesIsolationForest is an anomaly detector, not a forecaster
    protected override bool IsForecastingModel => false;
    protected override bool CanCaptureTrend => false;

    public override ReferenceExemption? ReferenceExemption => new(
        "sklearn's IsolationForest implements the algorithm, but its random feature and split draws cannot be "
        + "reproduced by another implementation, and it has no time-series feature engineering; the exact-answer "
        + "tests use series whose scores the randomness cannot change (a constant series: s = 0.5 exactly) or changes "
        + "only through an integer tree count (an identical pair and an outlier: h = c(3), 1 + c(2) or 1 + c(1)), "
        + "checking s = 2^(-E[h]/c(psi)) with c(n) = 2H(n-1) - 2(n-1)/n by hand.",
        typeof(AiDotNet.Tests.UnitTests.TimeSeries.TimeSeriesIsolationForestExactAnswerTests));
}
