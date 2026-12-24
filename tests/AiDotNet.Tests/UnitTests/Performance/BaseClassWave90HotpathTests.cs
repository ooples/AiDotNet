using AiDotNet.Tests.Helpers;
using System.Diagnostics;
using AiDotNet.Preprocessing.FeatureSelection.Multivariate;
using AiDotNet.Preprocessing.FeatureSelection.Nonlinear;
using AiDotNet.Preprocessing.FeatureSelection.Nonparametric;
using AiDotNet.Preprocessing.FeatureSelection.Quantile;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNet.Tests.UnitTests.Performance;

public class BaseClassWave90HotpathTests
{
    private readonly ITestOutputHelper _output;

    public BaseClassWave90HotpathTests(ITestOutputHelper output)
    {
        _output = output;
    }

    private static Matrix<double> MakeFeatureMatrix(int rows, int cols, int seed)
    {
        var rng = new Random(seed);
        var m = new Matrix<double>(rows, cols);
        for (int i = 0; i < rows; i++)
        {
            for (int j = 0; j < cols; j++)
            {
                if (j == cols - 1)
                {
                    m[i, j] = 3.5; // binary-exact constant column
                }
                else
                {
                    double wave = Math.Sin(2.0 * Math.PI * (j + 1) * i / rows);
                    m[i, j] = 1.5 + 0.25 * j + wave + 0.4 * (rng.NextDouble() * 2.0 - 1.0);
                }
            }
        }

        return m;
    }

    private static Matrix<float> ToFloatMatrix(Matrix<double> src)
    {
        var dst = new Matrix<float>(src.Rows, src.Columns);
        for (int i = 0; i < src.Rows; i++)
        {
            for (int j = 0; j < src.Columns; j++)
            {
                dst[i, j] = (float)src[i, j];
            }
        }

        return dst;
    }

    private static Vector<double> MakeContinuousTarget(Matrix<double> x, int seed)
    {
        var rng = new Random(seed);
        var v = new Vector<double>(x.Rows);
        for (int i = 0; i < x.Rows; i++)
        {
            v[i] = 1.6 * x[i, 0] - 0.9 * x[i, 2] + 0.35 * x[i, 1] * x[i, 1] + 0.2 * (rng.NextDouble() * 2.0 - 1.0);
        }

        return v;
    }

    private static Vector<float> ToFloatVector(Vector<double> src)
    {
        var dst = new Vector<float>(src.Length);
        for (int i = 0; i < src.Length; i++)
        {
            dst[i] = (float)src[i];
        }

        return dst;
    }

    private static void AssertMatrixClose(Matrix<double> expected, Matrix<double> actual, double tol)
    {
        Assert.Equal(expected.Rows, actual.Rows);
        Assert.Equal(expected.Columns, actual.Columns);
        for (int i = 0; i < expected.Rows; i++)
        {
            for (int j = 0; j < expected.Columns; j++)
            {
                Assert.True(
                    Math.Abs(expected[i, j] - actual[i, j]) <= tol,
                    $"Matrix mismatch at [{i},{j}]: expected={expected[i, j]}, actual={actual[i, j]}");
            }
        }
    }

    private static void AssertMatrixClose(Matrix<float> expected, Matrix<float> actual, float tol)
    {
        Assert.Equal(expected.Rows, actual.Rows);
        Assert.Equal(expected.Columns, actual.Columns);
        for (int i = 0; i < expected.Rows; i++)
        {
            for (int j = 0; j < expected.Columns; j++)
            {
                Assert.True(
                    Math.Abs(expected[i, j] - actual[i, j]) <= tol,
                    $"Matrix<float> mismatch at [{i},{j}]: expected={expected[i, j]}, actual={actual[i, j]}");
            }
        }
    }

    private static void AssertVectorClose(Vector<double>? expected, Vector<double>? actual, double tol)
    {
        Assert.NotNull(expected);
        Assert.NotNull(actual);
        if (expected is null || actual is null) return;
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
        {
            Assert.True(
                Math.Abs(expected[i] - actual[i]) <= tol,
                $"Vector mismatch at [{i}]: expected={expected[i]}, actual={actual[i]}");
        }
    }

    private static void AssertVectorClose(Vector<float>? expected, Vector<float>? actual, float tol)
    {
        Assert.NotNull(expected);
        Assert.NotNull(actual);
        if (expected is null || actual is null) return;
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
        {
            Assert.True(
                Math.Abs(expected[i] - actual[i]) <= tol,
                $"Vector<float> mismatch at [{i}]: expected={expected[i]}, actual={actual[i]}");
        }
    }

    [Fact]
    public void CMIMSelector_DirectCpuMatchesTapeFallback_DoubleAndFloat()
    {
        var x = MakeFeatureMatrix(80, 10, 9001);
        var y = MakeContinuousTarget(x, 9011);
        var xf = ToFloatMatrix(x);
        var yf = ToFloatVector(y);

        var fastD = new CMIMSelector<double>(nFeaturesToSelect: 4, nBins: 6);
        var fastOutD = fastD.FitTransform(x, y);

        var tapeD = new CMIMSelector<double>(nFeaturesToSelect: 4, nBins: 6);
        Matrix<double> tapeOutD;
        using (new GradientTape<double>())
        {
            tapeOutD = tapeD.FitTransform(x, y);
        }

        AssertVectorClose(tapeD.CMIMScores, fastD.CMIMScores, 1e-10);
        Assert.Equal(tapeD.SelectedIndices, fastD.SelectedIndices);
        AssertMatrixClose(tapeOutD, fastOutD, 1e-12);

        var fastF = new CMIMSelector<float>(nFeaturesToSelect: 4, nBins: 6);
        var fastOutF = fastF.FitTransform(xf, yf);

        var tapeF = new CMIMSelector<float>(nFeaturesToSelect: 4, nBins: 6);
        Matrix<float> tapeOutF;
        using (new GradientTape<float>())
        {
            tapeOutF = tapeF.FitTransform(xf, yf);
        }

        AssertVectorClose(tapeF.CMIMScores, fastF.CMIMScores, 1e-4f);
        Assert.Equal(tapeF.SelectedIndices, fastF.SelectedIndices);
        AssertMatrixClose(tapeOutF, fastOutF, 1e-5f);
    }

    [Fact]
    public void JointMISelector_DirectCpuMatchesTapeFallback_DoubleAndFloat()
    {
        var x = MakeFeatureMatrix(80, 10, 9002);
        var y = MakeContinuousTarget(x, 9012);
        var xf = ToFloatMatrix(x);
        var yf = ToFloatVector(y);

        var fastD = new JointMISelector<double>(nFeaturesToSelect: 4, nBins: 6, redundancyPenalty: 0.8);
        var fastOutD = fastD.FitTransform(x, y);

        var tapeD = new JointMISelector<double>(nFeaturesToSelect: 4, nBins: 6, redundancyPenalty: 0.8);
        Matrix<double> tapeOutD;
        using (new GradientTape<double>())
        {
            tapeOutD = tapeD.FitTransform(x, y);
        }

        AssertVectorClose(tapeD.JMIScores, fastD.JMIScores, 1e-10);
        Assert.Equal(tapeD.SelectedIndices, fastD.SelectedIndices);
        AssertMatrixClose(tapeOutD, fastOutD, 1e-12);

        var fastF = new JointMISelector<float>(nFeaturesToSelect: 4, nBins: 6, redundancyPenalty: 0.8);
        var fastOutF = fastF.FitTransform(xf, yf);

        var tapeF = new JointMISelector<float>(nFeaturesToSelect: 4, nBins: 6, redundancyPenalty: 0.8);
        Matrix<float> tapeOutF;
        using (new GradientTape<float>())
        {
            tapeOutF = tapeF.FitTransform(xf, yf);
        }

        AssertVectorClose(tapeF.JMIScores, fastF.JMIScores, 1e-4f);
        Assert.Equal(tapeF.SelectedIndices, fastF.SelectedIndices);
        AssertMatrixClose(tapeOutF, fastOutF, 1e-5f);
    }

    [Fact]
    public void DistanceCorrelationSelector_DirectCpuMatchesTapeFallback_DoubleAndFloat()
    {
        var x = MakeFeatureMatrix(64, 8, 9003);
        var y = MakeContinuousTarget(x, 9013);
        var xf = ToFloatMatrix(x);
        var yf = ToFloatVector(y);

        var fastD = new AiDotNet.Preprocessing.FeatureSelection.Nonlinear.DistanceCorrelationSelector<double>(nFeaturesToSelect: 4);
        var fastOutD = fastD.FitTransform(x, y);

        var tapeD = new AiDotNet.Preprocessing.FeatureSelection.Nonlinear.DistanceCorrelationSelector<double>(nFeaturesToSelect: 4);
        Matrix<double> tapeOutD;
        using (new GradientTape<double>())
        {
            tapeOutD = tapeD.FitTransform(x, y);
        }

        AssertVectorClose(tapeD.DCorValues, fastD.DCorValues, 1e-10);
        Assert.Equal(tapeD.SelectedIndices, fastD.SelectedIndices);
        AssertMatrixClose(tapeOutD, fastOutD, 1e-12);

        var fastF = new AiDotNet.Preprocessing.FeatureSelection.Nonlinear.DistanceCorrelationSelector<float>(nFeaturesToSelect: 4);
        var fastOutF = fastF.FitTransform(xf, yf);

        var tapeF = new AiDotNet.Preprocessing.FeatureSelection.Nonlinear.DistanceCorrelationSelector<float>(nFeaturesToSelect: 4);
        Matrix<float> tapeOutF;
        using (new GradientTape<float>())
        {
            tapeOutF = tapeF.FitTransform(xf, yf);
        }

        AssertVectorClose(tapeF.DCorValues, fastF.DCorValues, 1e-4f);
        Assert.Equal(tapeF.SelectedIndices, fastF.SelectedIndices);
        AssertMatrixClose(tapeOutF, fastOutF, 1e-5f);
    }

    [Fact]
    public void HilbertSchmidtSelector_DirectCpuMatchesTapeFallback_DoubleAndFloat()
    {
        var x = MakeFeatureMatrix(64, 8, 9004);
        var y = MakeContinuousTarget(x, 9014);
        var xf = ToFloatMatrix(x);
        var yf = ToFloatVector(y);

        var fastD = new HilbertSchmidtSelector<double>(nFeaturesToSelect: 4, kernelWidth: 1.0);
        var fastOutD = fastD.FitTransform(x, y);

        var tapeD = new HilbertSchmidtSelector<double>(nFeaturesToSelect: 4, kernelWidth: 1.0);
        Matrix<double> tapeOutD;
        using (new GradientTape<double>())
        {
            tapeOutD = tapeD.FitTransform(x, y);
        }

        AssertVectorClose(tapeD.HSICValues, fastD.HSICValues, 1e-10);
        Assert.Equal(tapeD.SelectedIndices, fastD.SelectedIndices);
        AssertMatrixClose(tapeOutD, fastOutD, 1e-12);

        var fastF = new HilbertSchmidtSelector<float>(nFeaturesToSelect: 4, kernelWidth: 1.0);
        var fastOutF = fastF.FitTransform(xf, yf);

        var tapeF = new HilbertSchmidtSelector<float>(nFeaturesToSelect: 4, kernelWidth: 1.0);
        Matrix<float> tapeOutF;
        using (new GradientTape<float>())
        {
            tapeOutF = tapeF.FitTransform(xf, yf);
        }

        AssertVectorClose(tapeF.HSICValues, fastF.HSICValues, 1e-4f);
        Assert.Equal(tapeF.SelectedIndices, fastF.SelectedIndices);
        AssertMatrixClose(tapeOutF, fastOutF, 1e-5f);
    }

    [Fact]
    public void KendallTauSelector_DirectCpuMatchesTapeFallback_DoubleAndFloat()
    {
        var x = MakeFeatureMatrix(64, 8, 9005);
        var y = MakeContinuousTarget(x, 9015);
        var xf = ToFloatMatrix(x);
        var yf = ToFloatVector(y);

        var fastD = new KendallTauSelector<double>(nFeaturesToSelect: 4);
        var fastOutD = fastD.FitTransform(x, y);

        var tapeD = new KendallTauSelector<double>(nFeaturesToSelect: 4);
        Matrix<double> tapeOutD;
        using (new GradientTape<double>())
        {
            tapeOutD = tapeD.FitTransform(x, y);
        }

        AssertVectorClose(tapeD.TauScores, fastD.TauScores, 1e-10);
        Assert.Equal(tapeD.SelectedIndices, fastD.SelectedIndices);
        AssertMatrixClose(tapeOutD, fastOutD, 1e-12);

        var fastF = new KendallTauSelector<float>(nFeaturesToSelect: 4);
        var fastOutF = fastF.FitTransform(xf, yf);

        var tapeF = new KendallTauSelector<float>(nFeaturesToSelect: 4);
        Matrix<float> tapeOutF;
        using (new GradientTape<float>())
        {
            tapeOutF = tapeF.FitTransform(xf, yf);
        }

        AssertVectorClose(tapeF.TauScores, fastF.TauScores, 1e-4f);
        Assert.Equal(tapeF.SelectedIndices, fastF.SelectedIndices);
        AssertMatrixClose(tapeOutF, fastOutF, 1e-5f);
    }

    [Fact]
    public void QuantileDispersionSelector_DirectCpuMatchesTapeFallback_DoubleAndFloat()
    {
        var x = MakeFeatureMatrix(96, 10, 9006);
        var xf = ToFloatMatrix(x);

        var fastD = new QuantileDispersionSelector<double>(nFeaturesToSelect: 4);
        var fastOutD = fastD.FitTransform(x);

        var tapeD = new QuantileDispersionSelector<double>(nFeaturesToSelect: 4);
        Matrix<double> tapeOutD;
        using (new GradientTape<double>())
        {
            tapeOutD = tapeD.FitTransform(x);
        }

        AssertVectorClose(tapeD.QCDValues, fastD.QCDValues, 1e-10);
        Assert.Equal(tapeD.SelectedIndices, fastD.SelectedIndices);
        AssertMatrixClose(tapeOutD, fastOutD, 1e-12);

        var fastF = new QuantileDispersionSelector<float>(nFeaturesToSelect: 4);
        var fastOutF = fastF.FitTransform(xf);

        var tapeF = new QuantileDispersionSelector<float>(nFeaturesToSelect: 4);
        Matrix<float> tapeOutF;
        using (new GradientTape<float>())
        {
            tapeOutF = tapeF.FitTransform(xf);
        }

        AssertVectorClose(tapeF.QCDValues, fastF.QCDValues, 1e-4f);
        Assert.Equal(tapeF.SelectedIndices, fastF.SelectedIndices);
        AssertMatrixClose(tapeOutF, fastOutF, 1e-5f);
    }

    [Fact]
    public void Wave90_Benchmarks_RawStopwatchAndGcAllocations()
    {
        var xMi = MakeFeatureMatrix(256, 24, 9099);
        var yMi = MakeContinuousTarget(xMi, 9098);
        var xPair = MakeFeatureMatrix(128, 16, 9097);
        var yPair = MakeContinuousTarget(xPair, 9096);
        var xQuant = MakeFeatureMatrix(256, 32, 9095);

        RunBench("CMIMSelector(256x24,bins=6,k=6)", 256, 6, () =>
        {
            var sel = new CMIMSelector<double>(nFeaturesToSelect: 6, nBins: 6);
            return sel.FitTransform(xMi, yMi);
        });

        RunBench("JointMISelector(256x24,bins=6,k=6)", 256, 6, () =>
        {
            var sel = new JointMISelector<double>(nFeaturesToSelect: 6, nBins: 6, redundancyPenalty: 1.0);
            return sel.FitTransform(xMi, yMi);
        });

        RunBench("DistanceCorrelationSelector(128x16)", 128, 6, () =>
        {
            var sel = new AiDotNet.Preprocessing.FeatureSelection.Nonlinear.DistanceCorrelationSelector<double>(nFeaturesToSelect: 6);
            return sel.FitTransform(xPair, yPair);
        });

        RunBench("HilbertSchmidtSelector(128x16)", 128, 6, () =>
        {
            var sel = new HilbertSchmidtSelector<double>(nFeaturesToSelect: 6, kernelWidth: 1.0);
            return sel.FitTransform(xPair, yPair);
        });

        RunBench("KendallTauSelector(128x16)", 128, 6, () =>
        {
            var sel = new KendallTauSelector<double>(nFeaturesToSelect: 6);
            return sel.FitTransform(xPair, yPair);
        });

        RunBench("QuantileDispersionSelector(256x32)", 256, 8, () =>
        {
            var sel = new QuantileDispersionSelector<double>(nFeaturesToSelect: 8);
            return sel.FitTransform(xQuant);
        });
    }

    private void RunBench(string name, int expectedRows, int expectedColumns, Func<Matrix<double>> action)
    {
        const int warmup = 2;
        const int runs = 7;
        for (int i = 0; i < warmup; i++)
        {
            var warm = action();
            Assert.Equal(expectedRows, warm.Rows);
            Assert.Equal(expectedColumns, warm.Columns);
        }

        var ms = new double[runs];
        var bytes = new long[runs];
        for (int i = 0; i < runs; i++)
        {
            long allocBefore = AllocationMeter.GetAllocatedBytes();
            long t0 = Stopwatch.GetTimestamp();
            var result = action();
            long t1 = Stopwatch.GetTimestamp();
            long allocAfter = AllocationMeter.GetAllocatedBytes();
            Assert.Equal(expectedRows, result.Rows);
            Assert.Equal(expectedColumns, result.Columns);
            ms[i] = (t1 - t0) * 1000.0 / Stopwatch.Frequency;
            bytes[i] = allocAfter - allocBefore;
            Assert.True(ms[i] >= 0.0);
            Assert.True(bytes[i] >= 0);
        }

        Array.Sort(ms);
        Array.Sort(bytes);
        _output.WriteLine($"BENCH|{name}|median_ms={ms[runs / 2]:F4}|median_bytes={bytes[runs / 2]}");
    }
}
