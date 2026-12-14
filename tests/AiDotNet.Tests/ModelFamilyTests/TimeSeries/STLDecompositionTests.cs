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

    // SeasonalPeriod = 0 means no seasonal component. Twenty-four alternating 1, -1 values used to be fitted as a
    // two-observation cycle; the seasonal component must stay exactly zero and the trend take the whole series.
    [Xunit.Fact(Timeout = 120000)]
    public async System.Threading.Tasks.Task SeasonalPeriodZero_LeavesTheSeasonalComponentZero()
    {
        await System.Threading.Tasks.Task.Yield();
        const int n = 24;
        var x = new Matrix<double>(n, 1);
        var y = new Vector<double>(n);
        for (int i = 0; i < n; i++) { x[i, 0] = i; y[i] = i % 2 == 0 ? 1.0 : -1.0; }
        var model = new STLDecomposition<double>(new STLDecompositionOptions<double>
        {
            SeasonalPeriod = 0,
            AlgorithmType = AiDotNet.Enums.AlgorithmTypes.STLAlgorithmType.Standard,
        });
        model.Train(x, y);

        var seasonal = model.GetSeasonal();
        var trend = model.GetTrend();
        var residual = model.GetResidual();
        for (int i = 0; i < n; i++)
        {
            Xunit.Assert.Equal(0.0, seasonal[i]);
            Xunit.Assert.Equal(y[i], trend[i] + residual[i], 12);
        }
    }

    // RobustWeightThreshold is a minimum weight. Residuals 1, 1, 1, 1.2, 1 give h = 6 median |r| = 6, so their
    // bisquare weights are (1 - (1/6)^2)^2 = 1225/1296 and (1 - 0.2^2)^2 = 0.9216. A cutoff of 0.25 keeps both
    // (it used to be read as 0.25 h, which raised every weight to 1), and a cutoff of 0.93 zeroes only the 0.9216.
    [Xunit.Fact]
    public void RobustWeightThreshold_IsAMinimumWeight()
    {
        var method = typeof(STLDecomposition<double>).GetMethod(
            "BisquareWeights", System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Static)!;
        var y = new[] { 1.0, 1.0, 1.0, 1.2, 1.0 };
        var fit = new double[5];

        var lenient = (double[])method.Invoke(null, new object[] { y, fit, 0.25 })!;
        var strict = (double[])method.Invoke(null, new object[] { y, fit, 0.93 })!;

        double unit = 1225.0 / 1296.0;
        Xunit.Assert.Equal(new[] { unit, unit, unit, 0.9216, unit }, lenient, new ToleranceComparer(1e-12));
        Xunit.Assert.Equal(new[] { unit, unit, unit, 0.0, unit }, strict, new ToleranceComparer(1e-12));
    }

    // A training deadline that has passed stops the Cleveland passes after the first complete one: with 10000
    // inner passes and three robust passes requested, the decomposition is the one-pass decomposition.
    [Xunit.Fact(Timeout = 120000)]
    public async System.Threading.Tasks.Task CancelledTraining_KeepsTheLastCompletePass()
    {
        await System.Threading.Tasks.Task.Yield();
        const int n = 48;
        var x = new Matrix<double>(n, 1);
        var y = new Vector<double>(n);
        for (int i = 0; i < n; i++) { x[i, 0] = i; y[i] = 0.5 * i + 10 * Math.Sin(2 * Math.PI * i / 12) + (i % 5) * 0.3; }

        var onePass = new STLDecomposition<double>(new STLDecompositionOptions<double>
        {
            SeasonalPeriod = 12, InnerLoopPasses = 1, RobustIterations = 0,
            AlgorithmType = AiDotNet.Enums.AlgorithmTypes.STLAlgorithmType.Standard,
        });
        onePass.Train(x, y);

        var cancelled = new STLDecomposition<double>(new STLDecompositionOptions<double>
        {
            SeasonalPeriod = 12, InnerLoopPasses = 10000, RobustIterations = 3,
            AlgorithmType = AiDotNet.Enums.AlgorithmTypes.STLAlgorithmType.Robust,
        });
        using var source = new System.Threading.CancellationTokenSource();
        source.Cancel();
        typeof(TimeSeriesModelBase<double>)
            .GetProperty("TrainingCancellationToken", System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance)!
            .SetValue(cancelled, source.Token);
        typeof(STLDecomposition<double>)
            .GetMethod("RunCleveland", System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance)!
            .Invoke(cancelled, new object[] { y, 3 });

        Xunit.Assert.Equal(onePass.GetTrend().ToArray(), cancelled.GetTrend().ToArray());
        Xunit.Assert.Equal(onePass.GetSeasonal().ToArray(), cancelled.GetSeasonal().ToArray());
    }

    private sealed class ToleranceComparer : IEqualityComparer<double>
    {
        private readonly double _tolerance;
        public ToleranceComparer(double tolerance) => _tolerance = tolerance;
        public bool Equals(double a, double b) => Math.Abs(a - b) <= _tolerance;
        public int GetHashCode(double value) => 0;
    }
}
