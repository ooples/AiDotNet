using AiDotNet.Tests.Helpers;
using System.Diagnostics;
using AiDotNet.Preprocessing.FeatureSelection.Entropy;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNet.Tests.UnitTests.Performance;

public class BaseClassWave84HotpathTests
{
    private readonly ITestOutputHelper _output;

    public BaseClassWave84HotpathTests(ITestOutputHelper output)
    {
        _output = output;
    }

    private static (Matrix<double> X, Vector<double> Y) MakeSupervisedDouble(int rows, int cols, int seed)
    {
        var rng = new Random(seed);
        var x = new Matrix<double>(rows, cols);
        var y = new Vector<double>(rows);
        for (int i = 0; i < rows; i++)
        {
            double yi = Math.Sin(i * 0.13) + (rng.NextDouble() * 2.0 - 1.0) * 0.5;
            y[i] = yi;
            for (int j = 0; j < cols; j++)
            {
                if (j < 6)
                    x[i, j] = yi * (1.8 - 0.2 * j) + (rng.NextDouble() * 2.0 - 1.0) * 0.4;
                else
                    x[i, j] = rng.NextDouble() * 4.0 - 2.0;
            }
        }
        return (x, y);
    }

    private static (Matrix<float> X, Vector<float> Y) MakeSupervisedFloat(int rows, int cols, int seed)
    {
        var (xd, yd) = MakeSupervisedDouble(rows, cols, seed);
        var xf = new Matrix<float>(rows, cols);
        var yf = new Vector<float>(rows);
        for (int i = 0; i < rows; i++)
        {
            yf[i] = (float)yd[i];
            for (int j = 0; j < cols; j++)
                xf[i, j] = (float)xd[i, j];
        }
        return (xf, yf);
    }

    private static Matrix<double> MakeSeriesDouble(int rows, int cols, int seed)
    {
        var rng = new Random(seed);
        var x = new Matrix<double>(rows, cols);
        for (int j = 0; j < cols; j++)
        {
            for (int i = 0; i < rows; i++)
            {
                if (j % 3 == 0)
                    x[i, j] = Math.Sin(i * 0.2 * (j + 1)) + (rng.NextDouble() * 2.0 - 1.0) * 0.15;
                else if (j % 3 == 1)
                    x[i, j] = (rng.NextDouble() * 2.0 - 1.0) * (1.0 + 0.1 * j);
                else
                    x[i, j] = Math.Cos(i * 0.15) * Math.Sin(i * 0.05 * (j + 1)) + (rng.NextDouble() * 2.0 - 1.0) * 0.4;
            }
        }
        return x;
    }

    private static Matrix<float> MakeSeriesFloat(int rows, int cols, int seed)
    {
        var xd = MakeSeriesDouble(rows, cols, seed);
        var xf = new Matrix<float>(rows, cols);
        for (int i = 0; i < rows; i++)
            for (int j = 0; j < cols; j++)
                xf[i, j] = (float)xd[i, j];
        return xf;
    }

    private static void AssertMatrixClose(Matrix<double> a, Matrix<double> b, double tol)
    {
        Assert.Equal(a.Rows, b.Rows);
        Assert.Equal(a.Columns, b.Columns);
        for (int i = 0; i < a.Rows; i++)
            for (int j = 0; j < a.Columns; j++)
                Assert.True(Math.Abs(a[i, j] - b[i, j]) <= tol, $"Mismatch at [{i},{j}]: {a[i, j]} vs {b[i, j]}");
    }

    private static void AssertMatrixClose(Matrix<float> a, Matrix<float> b, float tol)
    {
        Assert.Equal(a.Rows, b.Rows);
        Assert.Equal(a.Columns, b.Columns);
        for (int i = 0; i < a.Rows; i++)
            for (int j = 0; j < a.Columns; j++)
                Assert.True(Math.Abs(a[i, j] - b[i, j]) <= tol, $"Mismatch at [{i},{j}]: {a[i, j]} vs {b[i, j]}");
    }

    private static void AssertVectorClose(Vector<double>? a, Vector<double>? b, double tol)
    {
        Assert.NotNull(a);
        Assert.NotNull(b);
        if (a is null || b is null) return;
        Assert.Equal(a.Length, b.Length);
        for (int i = 0; i < a.Length; i++)
        {
            double allowed = tol + tol * Math.Abs(a[i]);
            Assert.True(Math.Abs(a[i] - b[i]) <= allowed, $"Score mismatch at [{i}]: {a[i]} vs {b[i]}");
        }
    }

    private static void AssertVectorClose(Vector<float>? a, Vector<float>? b, float tol)
    {
        Assert.NotNull(a);
        Assert.NotNull(b);
        if (a is null || b is null) return;
        Assert.Equal(a.Length, b.Length);
        for (int i = 0; i < a.Length; i++)
        {
            float allowed = tol + tol * Math.Abs(a[i]);
            Assert.True(Math.Abs(a[i] - b[i]) <= allowed, $"Score mismatch at [{i}]: {a[i]} vs {b[i]}");
        }
    }

    [Fact]
    public void ApproximateEntropySelector_DirectCpuMatchesTapeFallback()
    {
        var xd = MakeSeriesDouble(80, 12, 8401);
        var fastD = new ApproximateEntropySelector<double>(nFeaturesToSelect: 5, embeddingDimension: 2, tolerance: 0.25);
        var outFastD = fastD.FitTransform(xd);

        var tapeD = new ApproximateEntropySelector<double>(nFeaturesToSelect: 5, embeddingDimension: 2, tolerance: 0.25);
        Matrix<double> outTapeD;
        using (new GradientTape<double>())
        {
            outTapeD = tapeD.FitTransform(xd);
        }

        Assert.Equal(tapeD.SelectedIndices, fastD.SelectedIndices);
        AssertVectorClose(tapeD.ApEnValues, fastD.ApEnValues, 1e-10);
        AssertMatrixClose(outTapeD, outFastD, 1e-12);

        var xf = MakeSeriesFloat(80, 12, 8402);
        var fastF = new ApproximateEntropySelector<float>(nFeaturesToSelect: 5, embeddingDimension: 2, tolerance: 0.25);
        var outFastF = fastF.FitTransform(xf);

        var tapeF = new ApproximateEntropySelector<float>(nFeaturesToSelect: 5, embeddingDimension: 2, tolerance: 0.25);
        Matrix<float> outTapeF;
        using (new GradientTape<float>())
        {
            outTapeF = tapeF.FitTransform(xf);
        }

        Assert.Equal(tapeF.SelectedIndices, fastF.SelectedIndices);
        AssertVectorClose(tapeF.ApEnValues, fastF.ApEnValues, 1e-3f);
        AssertMatrixClose(outTapeF, outFastF, 1e-6f);
    }

    [Fact]
    public void SampleEntropySelector_DirectCpuMatchesTapeFallback()
    {
        var xd = MakeSeriesDouble(80, 12, 8403);
        var fastD = new SampleEntropySelector<double>(nFeaturesToSelect: 5, embeddingDimension: 2, tolerance: 0.25);
        var outFastD = fastD.FitTransform(xd);

        var tapeD = new SampleEntropySelector<double>(nFeaturesToSelect: 5, embeddingDimension: 2, tolerance: 0.25);
        Matrix<double> outTapeD;
        using (new GradientTape<double>())
        {
            outTapeD = tapeD.FitTransform(xd);
        }

        Assert.Equal(tapeD.SelectedIndices, fastD.SelectedIndices);
        AssertVectorClose(tapeD.SampEnValues, fastD.SampEnValues, 1e-10);
        AssertMatrixClose(outTapeD, outFastD, 1e-12);

        var xf = MakeSeriesFloat(80, 12, 8404);
        var fastF = new SampleEntropySelector<float>(nFeaturesToSelect: 5, embeddingDimension: 2, tolerance: 0.25);
        var outFastF = fastF.FitTransform(xf);

        var tapeF = new SampleEntropySelector<float>(nFeaturesToSelect: 5, embeddingDimension: 2, tolerance: 0.25);
        Matrix<float> outTapeF;
        using (new GradientTape<float>())
        {
            outTapeF = tapeF.FitTransform(xf);
        }

        Assert.Equal(tapeF.SelectedIndices, fastF.SelectedIndices);
        AssertVectorClose(tapeF.SampEnValues, fastF.SampEnValues, 1e-3f);
        AssertMatrixClose(outTapeF, outFastF, 1e-6f);
    }

    [Fact]
    public void DifferentialEntropySelector_DirectCpuMatchesTapeFallback()
    {
        var xd = MakeSeriesDouble(120, 14, 8405);
        var fastD = new DifferentialEntropySelector<double>(nFeaturesToSelect: 5, kNeighbors: 5);
        var outFastD = fastD.FitTransform(xd);

        var tapeD = new DifferentialEntropySelector<double>(nFeaturesToSelect: 5, kNeighbors: 5);
        Matrix<double> outTapeD;
        using (new GradientTape<double>())
        {
            outTapeD = tapeD.FitTransform(xd);
        }

        Assert.Equal(tapeD.SelectedIndices, fastD.SelectedIndices);
        AssertVectorClose(tapeD.EntropyValues, fastD.EntropyValues, 1e-10);
        AssertMatrixClose(outTapeD, outFastD, 1e-12);

        var xf = MakeSeriesFloat(120, 14, 8406);
        var fastF = new DifferentialEntropySelector<float>(nFeaturesToSelect: 5, kNeighbors: 5);
        var outFastF = fastF.FitTransform(xf);

        var tapeF = new DifferentialEntropySelector<float>(nFeaturesToSelect: 5, kNeighbors: 5);
        Matrix<float> outTapeF;
        using (new GradientTape<float>())
        {
            outTapeF = tapeF.FitTransform(xf);
        }

        Assert.Equal(tapeF.SelectedIndices, fastF.SelectedIndices);
        AssertVectorClose(tapeF.EntropyValues, fastF.EntropyValues, 1e-3f);
        AssertMatrixClose(outTapeF, outFastF, 1e-6f);
    }

    [Fact]
    public void ConditionalEntropySelector_DirectCpuMatchesTapeFallback()
    {
        var (xd, yd) = MakeSupervisedDouble(120, 16, 8407);
        var fastD = new ConditionalEntropySelector<double>(nFeaturesToSelect: 6, nBins: 10);
        var outFastD = fastD.FitTransform(xd, yd);

        var tapeD = new ConditionalEntropySelector<double>(nFeaturesToSelect: 6, nBins: 10);
        Matrix<double> outTapeD;
        using (new GradientTape<double>())
        {
            outTapeD = tapeD.FitTransform(xd, yd);
        }

        Assert.Equal(tapeD.SelectedIndices, fastD.SelectedIndices);
        AssertVectorClose(tapeD.EntropyReductions, fastD.EntropyReductions, 1e-10);
        AssertMatrixClose(outTapeD, outFastD, 1e-12);

        var (xf, yf) = MakeSupervisedFloat(120, 16, 8408);
        var fastF = new ConditionalEntropySelector<float>(nFeaturesToSelect: 6, nBins: 10);
        var outFastF = fastF.FitTransform(xf, yf);

        var tapeF = new ConditionalEntropySelector<float>(nFeaturesToSelect: 6, nBins: 10);
        Matrix<float> outTapeF;
        using (new GradientTape<float>())
        {
            outTapeF = tapeF.FitTransform(xf, yf);
        }

        Assert.Equal(tapeF.SelectedIndices, fastF.SelectedIndices);
        AssertVectorClose(tapeF.EntropyReductions, fastF.EntropyReductions, 1e-3f);
        AssertMatrixClose(outTapeF, outFastF, 1e-6f);
    }

    [Fact]
    public void JointEntropySelector_DirectCpuMatchesTapeFallback()
    {
        var (xd, yd) = MakeSupervisedDouble(120, 16, 8409);
        var fastD = new JointEntropySelector<double>(nFeaturesToSelect: 6, nBins: 10);
        var outFastD = fastD.FitTransform(xd, yd);

        var tapeD = new JointEntropySelector<double>(nFeaturesToSelect: 6, nBins: 10);
        Matrix<double> outTapeD;
        using (new GradientTape<double>())
        {
            outTapeD = tapeD.FitTransform(xd, yd);
        }

        Assert.Equal(tapeD.SelectedIndices, fastD.SelectedIndices);
        AssertVectorClose(tapeD.NormalizedMutualInfo, fastD.NormalizedMutualInfo, 1e-10);
        AssertMatrixClose(outTapeD, outFastD, 1e-12);

        var (xf, yf) = MakeSupervisedFloat(120, 16, 8410);
        var fastF = new JointEntropySelector<float>(nFeaturesToSelect: 6, nBins: 10);
        var outFastF = fastF.FitTransform(xf, yf);

        var tapeF = new JointEntropySelector<float>(nFeaturesToSelect: 6, nBins: 10);
        Matrix<float> outTapeF;
        using (new GradientTape<float>())
        {
            outTapeF = tapeF.FitTransform(xf, yf);
        }

        Assert.Equal(tapeF.SelectedIndices, fastF.SelectedIndices);
        AssertVectorClose(tapeF.NormalizedMutualInfo, fastF.NormalizedMutualInfo, 1e-3f);
        AssertMatrixClose(outTapeF, outFastF, 1e-6f);
    }

    [Fact]
    public void RenyiEntropySelector_DirectCpuMatchesTapeFallback()
    {
        var xd = MakeSeriesDouble(120, 16, 8411);
        var fastD = new RenyiEntropySelector<double>(nFeaturesToSelect: 6, nBins: 12, alpha: 2.0);
        var outFastD = fastD.FitTransform(xd);

        var tapeD = new RenyiEntropySelector<double>(nFeaturesToSelect: 6, nBins: 12, alpha: 2.0);
        Matrix<double> outTapeD;
        using (new GradientTape<double>())
        {
            outTapeD = tapeD.FitTransform(xd);
        }

        Assert.Equal(tapeD.SelectedIndices, fastD.SelectedIndices);
        AssertVectorClose(tapeD.RenyiEntropies, fastD.RenyiEntropies, 1e-10);
        AssertMatrixClose(outTapeD, outFastD, 1e-12);

        var xf = MakeSeriesFloat(120, 16, 8412);
        var fastF = new RenyiEntropySelector<float>(nFeaturesToSelect: 6, nBins: 12, alpha: 2.0);
        var outFastF = fastF.FitTransform(xf);

        var tapeF = new RenyiEntropySelector<float>(nFeaturesToSelect: 6, nBins: 12, alpha: 2.0);
        Matrix<float> outTapeF;
        using (new GradientTape<float>())
        {
            outTapeF = tapeF.FitTransform(xf);
        }

        Assert.Equal(tapeF.SelectedIndices, fastF.SelectedIndices);
        AssertVectorClose(tapeF.RenyiEntropies, fastF.RenyiEntropies, 1e-3f);
        AssertMatrixClose(outTapeF, outFastF, 1e-6f);
    }

    [Fact]
    public void Wave84_Benchmarks_RawStopwatchAndGcAllocations()
    {
        var xSer = MakeSeriesDouble(160, 20, 8491);
        var xDiff = MakeSeriesDouble(250, 24, 8492);
        var (xSup, ySup) = MakeSupervisedDouble(300, 32, 8493);

        RunBench("EntropyApproximateEntropy.FitTransform", () =>
        {
            var s = new ApproximateEntropySelector<double>(nFeaturesToSelect: 8, embeddingDimension: 2, tolerance: 0.2);
            return s.FitTransform(xSer);
        });

        RunBench("EntropySampleEntropy.FitTransform", () =>
        {
            var s = new SampleEntropySelector<double>(nFeaturesToSelect: 8, embeddingDimension: 2, tolerance: 0.2);
            return s.FitTransform(xSer);
        });

        RunBench("EntropyDifferentialEntropy.FitTransform", () =>
        {
            var s = new DifferentialEntropySelector<double>(nFeaturesToSelect: 8, kNeighbors: 5);
            return s.FitTransform(xDiff);
        });

        RunBench("EntropyConditionalEntropy.FitTransform", () =>
        {
            var s = new ConditionalEntropySelector<double>(nFeaturesToSelect: 10, nBins: 10);
            return s.FitTransform(xSup, ySup);
        });

        RunBench("EntropyJointEntropy.FitTransform", () =>
        {
            var s = new JointEntropySelector<double>(nFeaturesToSelect: 10, nBins: 10);
            return s.FitTransform(xSup, ySup);
        });

        RunBench("EntropyRenyiEntropy.FitTransform", () =>
        {
            var s = new RenyiEntropySelector<double>(nFeaturesToSelect: 10, nBins: 10, alpha: 2.0);
            return s.FitTransform(xSup);
        });
    }

    private void RunBench(string name, Func<object> action)
    {
        for (int w = 0; w < 2; w++)
            _ = action();

        const int runs = 7;
        var timesMs = new double[runs];
        var allocBytes = new long[runs];
        for (int r = 0; r < runs; r++)
        {
            long beforeAlloc = AllocationMeter.GetAllocatedBytes();
            long t0 = Stopwatch.GetTimestamp();
            _ = action();
            long t1 = Stopwatch.GetTimestamp();
            long afterAlloc = AllocationMeter.GetAllocatedBytes();
            timesMs[r] = (t1 - t0) * 1000.0 / Stopwatch.Frequency;
            allocBytes[r] = afterAlloc - beforeAlloc;
        }

        Array.Sort(timesMs);
        Array.Sort(allocBytes);
        _output.WriteLine($"BENCH|{name}|{timesMs[runs / 2]:F4}|{allocBytes[runs / 2]}");
    }
}
