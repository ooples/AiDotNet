using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.TimeSeries;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.TimeSeries;

public class STLDecompositionTests : TimeSeriesModelTestBase
{
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new STLDecomposition<double>(new STLDecompositionOptions<double>
        {
            SeasonalPeriod = 20 // Match test data's seasonal period
        });

    public override string? Reference => "statsmodels.tsa.seasonal.STL(period=12, robust=False)";

    // statsmodels' STL defaults for period 12: seasonal window 7, trend window 23 (the smallest odd integer
    // >= 1.5 * 12 / (1 - 1.5 / 7)), low-pass window 13 (the smallest odd integer > 12), local-linear loess
    // everywhere, every jump 1, five inner passes (fit()'s default without robustness) and no outer passes.
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateReferenceModel(TimeSeriesReferenceFixture.ReferenceCase reference)
        => new STLDecomposition<double>(new STLDecompositionOptions<double>
        {
            SeasonalPeriod = 12,
            SeasonalLoessWindow = 7,
            TrendLoessWindow = 23,
            LowPassFilterWindowSize = 13,
            SeasonalDegree = 1,
            TrendDegree = 1,
            SeasonalJump = 1,
            TrendJump = 1,
            InnerLoopPasses = 5,
            AlgorithmType = AiDotNet.Enums.AlgorithmTypes.STLAlgorithmType.Standard,
        });

    protected override IReadOnlyDictionary<string, double[]> ReferenceOutputs(
        IFullModel<double, Matrix<double>, Vector<double>> model, TimeSeriesReferenceFixture.ReferenceCase reference)
    {
        double[] series = reference.Train;
        var x = new Matrix<double>(series.Length, 1);
        for (int i = 0; i < series.Length; i++) x[i, 0] = i;
        model.Train(x, new Vector<double>(series));
        var stl = (STLDecomposition<double>)model;
        return new Dictionary<string, double[]>
        {
            ["trend"] = stl.GetTrend().ToArray(),
            ["seasonal"] = stl.GetSeasonal().ToArray(),
            ["resid"] = stl.GetResidual().ToArray(),
        };
    }
}
