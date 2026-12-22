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
        "No library in the reference environment (statsmodels/scipy/sklearn/numpy) implements TBATS; the R forecast " +
        "and Python tbats packages are not installed. The exact-answer tests train on series that are exactly " +
        "Box-Cox(level + trend + trigonometric season) for lambda 1, 0.5 and 0 and check the forecast equals the " +
        "hand-stepped state recursion (level += trend, harmonics rotated by 2*pi*j/m) to 1e-9.",
        typeof(TBATSModelExactAnswerTests));
}
