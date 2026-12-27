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
            ARMAOrder = 1, SeasonalPeriods = new[] { 20 } // Match test data period, fits in 100 points
        });

    public override ReferenceExemption? ReferenceExemption => new(
        "The fit with ARMA errors is compared with the Python package tbats in JointEstimationReferenceTests. The exact-answer tests train on series that are exactly " +
        "Box-Cox(level + trend + trigonometric season) for lambda 1, 0.5 and 0 and check the forecast equals the " +
        "hand-stepped state recursion (level += trend, harmonics rotated by 2*pi*j/m) to 1e-9.",
        typeof(TBATSModelExactAnswerTests));
}
