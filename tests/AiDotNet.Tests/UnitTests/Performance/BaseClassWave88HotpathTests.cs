using AiDotNet.Tests.Helpers;
using System.Diagnostics;
using AiDotNet.Preprocessing.FeatureSelection.Information;
using AiDotNet.Preprocessing.FeatureSelection.Interaction;
using AiDotNet.Preprocessing.FeatureSelection.Kernel;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNet.Tests.UnitTests.Performance;

public class BaseClassWave88HotpathTests
{
    private readonly ITestOutputHelper _output;

    public BaseClassWave88HotpathTests(ITestOutputHelper output)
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
                    m[i, j] = wave + 0.4 * (rng.NextDouble() * 2.0 - 1.0);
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
            v[i] = 1.4 * x[i, 0] + 0.9 * x[i, 1] * x[i, 2] + 0.25 * (rng.NextDouble() * 2.0 - 1.0);
        }

        return v;
    }

    private static Vector<double> MakeClassTarget(int rows, int classes, int seed)
    {
        var rng = new Random(seed);
        var v = new Vector<double>(rows);
        for (int i = 0; i < rows; i++)
        {
            v[i] = rng.Next(0, classes);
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
    public void ConditionalEntropySelector_DirectCpuMatchesTapeFallback_DoubleAndFloat()
    {
        var x = MakeFeatureMatrix(96, 10, 8801);
        var y = MakeContinuousTarget(x, 8811);
        var xf = ToFloatMatrix(x);
        var yf = ToFloatVector(y);

        var fastD = new ConditionalEntropySelector<double>(nFeaturesToSelect: 4, nBins: 8);
        var fastOutD = fastD.FitTransform(x, y);

        var tapeD = new ConditionalEntropySelector<double>(nFeaturesToSelect: 4, nBins: 8);
        Matrix<double> tapeOutD;
        using (new GradientTape<double>())
        {
            tapeOutD = tapeD.FitTransform(x, y);
        }

        AssertVectorClose(tapeD.ConditionalEntropies, fastD.ConditionalEntropies, 1e-10);
        Assert.Equal(tapeD.SelectedIndices, fastD.SelectedIndices);
        AssertMatrixClose(tapeOutD, fastOutD, 1e-12);

        var fastF = new ConditionalEntropySelector<float>(nFeaturesToSelect: 4, nBins: 8);
        var fastOutF = fastF.FitTransform(xf, yf);

        var tapeF = new ConditionalEntropySelector<float>(nFeaturesToSelect: 4, nBins: 8);
        Matrix<float> tapeOutF;
        using (new GradientTape<float>())
        {
            tapeOutF = tapeF.FitTransform(xf, yf);
        }

        AssertVectorClose(tapeF.ConditionalEntropies, fastF.ConditionalEntropies, 1e-4f);
        Assert.Equal(tapeF.SelectedIndices, fastF.SelectedIndices);
        AssertMatrixClose(tapeOutF, fastOutF, 1e-5f);
    }

    [Fact]
    public void InteractionInformationSelector_DirectCpuMatchesTapeFallback_DoubleAndFloat()
    {
        var x = MakeFeatureMatrix(80, 8, 8802);
        var y = MakeContinuousTarget(x, 8812);
        var xf = ToFloatMatrix(x);
        var yf = ToFloatVector(y);

        var fastD = new InteractionInformationSelector<double>(nFeaturesToSelect: 4, nBins: 6);
        var fastOutD = fastD.FitTransform(x, y);

        var tapeD = new InteractionInformationSelector<double>(nFeaturesToSelect: 4, nBins: 6);
        Matrix<double> tapeOutD;
        using (new GradientTape<double>())
        {
            tapeOutD = tapeD.FitTransform(x, y);
        }

        AssertVectorClose(tapeD.InteractionScores, fastD.InteractionScores, 1e-10);
        Assert.Equal(tapeD.SelectedIndices, fastD.SelectedIndices);
        AssertMatrixClose(tapeOutD, fastOutD, 1e-12);

        var fastF = new InteractionInformationSelector<float>(nFeaturesToSelect: 4, nBins: 6);
        var fastOutF = fastF.FitTransform(xf, yf);

        var tapeF = new InteractionInformationSelector<float>(nFeaturesToSelect: 4, nBins: 6);
        Matrix<float> tapeOutF;
        using (new GradientTape<float>())
        {
            tapeOutF = tapeF.FitTransform(xf, yf);
        }

        AssertVectorClose(tapeF.InteractionScores, fastF.InteractionScores, 1e-4f);
        Assert.Equal(tapeF.SelectedIndices, fastF.SelectedIndices);
        AssertMatrixClose(tapeOutF, fastOutF, 1e-5f);
    }

    [Fact]
    public void SynergySelector_DirectCpuMatchesTapeFallback_DoubleAndFloat()
    {
        var x = MakeFeatureMatrix(80, 10, 8803);
        var y = MakeContinuousTarget(x, 8813);
        var xf = ToFloatMatrix(x);
        var yf = ToFloatVector(y);

        var fastD = new SynergySelector<double>(nFeaturesToSelect: 4, nBins: 5);
        var fastOutD = fastD.FitTransform(x, y);

        var tapeD = new SynergySelector<double>(nFeaturesToSelect: 4, nBins: 5);
        Matrix<double> tapeOutD;
        using (new GradientTape<double>())
        {
            tapeOutD = tapeD.FitTransform(x, y);
        }

        AssertVectorClose(tapeD.SynergyScores, fastD.SynergyScores, 1e-10);
        Assert.Equal(tapeD.SelectedIndices, fastD.SelectedIndices);
        AssertMatrixClose(tapeOutD, fastOutD, 1e-12);

        var fastF = new SynergySelector<float>(nFeaturesToSelect: 4, nBins: 5);
        var fastOutF = fastF.FitTransform(xf, yf);

        var tapeF = new SynergySelector<float>(nFeaturesToSelect: 4, nBins: 5);
        Matrix<float> tapeOutF;
        using (new GradientTape<float>())
        {
            tapeOutF = tapeF.FitTransform(xf, yf);
        }

        AssertVectorClose(tapeF.SynergyScores, fastF.SynergyScores, 1e-4f);
        Assert.Equal(tapeF.SelectedIndices, fastF.SelectedIndices);
        AssertMatrixClose(tapeOutF, fastOutF, 1e-5f);
    }

    [Fact]
    public void InteractionStrengthSelector_DirectCpuMatchesTapeFallback_DoubleAndFloat()
    {
        var x = MakeFeatureMatrix(80, 10, 8804);
        var y = MakeContinuousTarget(x, 8814);
        var xf = ToFloatMatrix(x);
        var yf = ToFloatVector(y);

        var fastD = new InteractionStrengthSelector<double>(nFeaturesToSelect: 4, topInteractions: 4);
        var fastOutD = fastD.FitTransform(x, y);

        var tapeD = new InteractionStrengthSelector<double>(nFeaturesToSelect: 4, topInteractions: 4);
        Matrix<double> tapeOutD;
        using (new GradientTape<double>())
        {
            tapeOutD = tapeD.FitTransform(x, y);
        }

        AssertVectorClose(tapeD.InteractionScores, fastD.InteractionScores, 1e-10);
        Assert.Equal(tapeD.SelectedIndices, fastD.SelectedIndices);
        AssertMatrixClose(tapeOutD, fastOutD, 1e-12);

        var fastF = new InteractionStrengthSelector<float>(nFeaturesToSelect: 4, topInteractions: 4);
        var fastOutF = fastF.FitTransform(xf, yf);

        var tapeF = new InteractionStrengthSelector<float>(nFeaturesToSelect: 4, topInteractions: 4);
        Matrix<float> tapeOutF;
        using (new GradientTape<float>())
        {
            tapeOutF = tapeF.FitTransform(xf, yf);
        }

        AssertVectorClose(tapeF.InteractionScores, fastF.InteractionScores, 1e-4f);
        Assert.Equal(tapeF.SelectedIndices, fastF.SelectedIndices);
        AssertMatrixClose(tapeOutF, fastOutF, 1e-5f);
    }

    [Fact]
    public void HSICSelector_DirectCpuMatchesTapeFallback_DoubleAndFloat()
    {
        var x = MakeFeatureMatrix(64, 8, 8805);
        var y = MakeContinuousTarget(x, 8815);
        var xf = ToFloatMatrix(x);
        var yf = ToFloatVector(y);

        var fastD = new HSICSelector<double>(nFeaturesToSelect: 4, gammaX: 0.5, gammaY: 0.5);
        var fastOutD = fastD.FitTransform(x, y);

        var tapeD = new HSICSelector<double>(nFeaturesToSelect: 4, gammaX: 0.5, gammaY: 0.5);
        Matrix<double> tapeOutD;
        using (new GradientTape<double>())
        {
            tapeOutD = tapeD.FitTransform(x, y);
        }

        AssertVectorClose(tapeD.HSICScores, fastD.HSICScores, 1e-10);
        Assert.Equal(tapeD.SelectedIndices, fastD.SelectedIndices);
        AssertMatrixClose(tapeOutD, fastOutD, 1e-12);

        var fastF = new HSICSelector<float>(nFeaturesToSelect: 4, gammaX: 0.5, gammaY: 0.5);
        var fastOutF = fastF.FitTransform(xf, yf);

        var tapeF = new HSICSelector<float>(nFeaturesToSelect: 4, gammaX: 0.5, gammaY: 0.5);
        Matrix<float> tapeOutF;
        using (new GradientTape<float>())
        {
            tapeOutF = tapeF.FitTransform(xf, yf);
        }

        AssertVectorClose(tapeF.HSICScores, fastF.HSICScores, 1e-4f);
        Assert.Equal(tapeF.SelectedIndices, fastF.SelectedIndices);
        AssertMatrixClose(tapeOutF, fastOutF, 1e-5f);
    }

    [Fact]
    public void KernelFisherSelector_DirectCpuMatchesTapeFallback_DoubleAndFloat()
    {
        var x = MakeFeatureMatrix(64, 8, 8806);
        var y = MakeClassTarget(64, 3, 8816);
        var xf = ToFloatMatrix(x);
        var yf = ToFloatVector(y);

        var fastD = new KernelFisherSelector<double>(nFeaturesToSelect: 4, gamma: 0.5);
        var fastOutD = fastD.FitTransform(x, y);

        var tapeD = new KernelFisherSelector<double>(nFeaturesToSelect: 4, gamma: 0.5);
        Matrix<double> tapeOutD;
        using (new GradientTape<double>())
        {
            tapeOutD = tapeD.FitTransform(x, y);
        }

        AssertVectorClose(tapeD.FisherScores, fastD.FisherScores, 1e-10);
        Assert.Equal(tapeD.SelectedIndices, fastD.SelectedIndices);
        AssertMatrixClose(tapeOutD, fastOutD, 1e-12);

        var fastF = new KernelFisherSelector<float>(nFeaturesToSelect: 4, gamma: 0.5);
        var fastOutF = fastF.FitTransform(xf, yf);

        var tapeF = new KernelFisherSelector<float>(nFeaturesToSelect: 4, gamma: 0.5);
        Matrix<float> tapeOutF;
        using (new GradientTape<float>())
        {
            tapeOutF = tapeF.FitTransform(xf, yf);
        }

        AssertVectorClose(tapeF.FisherScores, fastF.FisherScores, 1e-4f);
        Assert.Equal(tapeF.SelectedIndices, fastF.SelectedIndices);
        AssertMatrixClose(tapeOutF, fastOutF, 1e-5f);
    }

    [Fact]
    public void Wave88_Benchmarks_RawStopwatchAndGcAllocations()
    {
        var xLarge = MakeFeatureMatrix(256, 24, 8899);
        var yCont = MakeContinuousTarget(xLarge, 8898);
        var xKernel = MakeFeatureMatrix(128, 16, 8897);
        var yKernelCont = MakeContinuousTarget(xKernel, 8896);
        var yKernelCls = MakeClassTarget(128, 3, 8895);

        RunBench("ConditionalEntropySelector(256x24,bins=10)", 256, 6, () =>
        {
            var sel = new ConditionalEntropySelector<double>(nFeaturesToSelect: 6, nBins: 10);
            return sel.FitTransform(xLarge, yCont);
        });

        RunBench("InteractionInformationSelector(256x24,bins=6)", 256, 6, () =>
        {
            var sel = new InteractionInformationSelector<double>(nFeaturesToSelect: 6, nBins: 6);
            return sel.FitTransform(xLarge, yCont);
        });

        RunBench("SynergySelector(256x24,bins=5)", 256, 6, () =>
        {
            var sel = new SynergySelector<double>(nFeaturesToSelect: 6, nBins: 5);
            return sel.FitTransform(xLarge, yCont);
        });

        RunBench("InteractionStrengthSelector(256x24,top=5)", 256, 6, () =>
        {
            var sel = new InteractionStrengthSelector<double>(nFeaturesToSelect: 6, topInteractions: 5);
            return sel.FitTransform(xLarge, yCont);
        });

        RunBench("HSICSelector(128x16)", 128, 6, () =>
        {
            var sel = new HSICSelector<double>(nFeaturesToSelect: 6, gammaX: 0.5, gammaY: 0.5);
            return sel.FitTransform(xKernel, yKernelCont);
        });

        RunBench("KernelFisherSelector(128x16)", 128, 6, () =>
        {
            var sel = new KernelFisherSelector<double>(nFeaturesToSelect: 6, gamma: 0.5);
            return sel.FitTransform(xKernel, yKernelCls);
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
