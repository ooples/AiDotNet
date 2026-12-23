using AiDotNet.Interfaces;
using AiDotNet.TimeSeries;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;
using AiDotNet.Tests.UnitTests.TimeSeries;

namespace AiDotNet.Tests.ModelFamilyTests.TimeSeries;

public class TBATSModelTests : TimeSeriesModelTestBase
{
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new TBATSModel<double>(new AiDotNet.Models.Options.TBATSModelOptions<double>
        {
            SeasonalPeriods = new[] { 20.0 } // Match test data period, fits in 100 points
        });

    public override ReferenceExemption? ReferenceExemption => new(
        "The Python tbats package stops short of the paper's optimum (it keeps the starting state of its first guess), so its " +
        "forecasts are no reference. The exact-answer tests compare the fit with the least squared innovations scipy finds for " +
        "an independent implementation, and train on series that are exactly Box-Cox(level + trend + trigonometric season) " +
        "for lambda 1, 0.5 and 0, where the forecast equals the hand-stepped state recursion to 1e-9.",
        typeof(TBATSModelExactAnswerTests));
}
