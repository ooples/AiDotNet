using AiDotNet.Interfaces;
using AiDotNet.TimeSeries;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;
using AiDotNet.Tests.UnitTests.TimeSeries;

namespace AiDotNet.Tests.ModelFamilyTests.TimeSeries;

public class ProphetModelTests : TimeSeriesModelTestBase
{
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new ProphetModel<double, Matrix<double>, Vector<double>>();

    public override ReferenceExemption? ReferenceExemption => new(
        "The prophet package (Stan MAP fit) is not in the reference environment (statsmodels/scipy/sklearn/numpy). " +
        "The exact-answer tests set [m, k, changepoint deltas, Fourier a/b] and check predictions and forecasts " +
        "against the hand-evaluated piecewise-linear trend plus Fourier seasonality, and check that the MAP fit " +
        "of an exactly linear series (with Prophet's y-range and [0,1] time scaling undone) recovers m, k, zero " +
        "deltas and continues the line exactly.",
        typeof(ProphetModelExactAnswerTests));
}
