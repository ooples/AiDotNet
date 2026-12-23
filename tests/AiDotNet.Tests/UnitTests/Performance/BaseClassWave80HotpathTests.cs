using AiDotNet.Tests.Helpers;
using System.Diagnostics;
using AiDotNet.Preprocessing.FeatureSelection.Boundary;
using AiDotNet.Preprocessing.FeatureSelection.Distance;
using AiDotNet.Preprocessing.FeatureSelection.Distribution;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNet.Tests.UnitTests.Performance;

public class BaseClassWave80HotpathTests
{
    private readonly ITestOutputHelper _output;

    public BaseClassWave80HotpathTests(ITestOutputHelper output)
    {
        _output = output;
    }

    private static (Matrix<double> X, Vector<double> Y) MakeClassificationDouble(int rows, int cols, int nClasses, int seed)
    {
        var rng = new Random(seed);
        var x = new Matrix<double>(rows, cols);
        var y = new Vector<double>(rows);
        for (int i = 0; i < rows; i++)
        {
            int cls = i % nClasses;
            y[i] = cls;
            for (int j = 0; j < cols; j++)
            {
                double signal = (j < 6) ? (cls - (nClasses - 1) * 0.5) * (2.2 - 0.18 * j) : 0.0;
                x[i, j] = signal + (rng.NextDouble() * 2.0 - 1.0) * 0.65;
            }
        }
        return (x, y);
    }

    private static (Matrix<float> X, Vector<float> Y) MakeClassificationFloat(int rows, int cols, int nClasses, int seed)
    {
        var (xd, yd) = MakeClassificationDouble(rows, cols, nClasses, seed);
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

    private static Matrix<double> MakeDistributionDouble(int rows, int cols, int seed)
    {
        var rng = new Random(seed);
        var x = new Matrix<double>(rows, cols);
        for (int j = 0; j < cols; j++)
        {
            for (int i = 0; i < rows; i++)
            {
                if (j == cols - 1)
                {
                    // Constant column edge case (exact in binary FP32/FP64)
                    x[i, j] = 3.5;
                }
                else if (j % 3 == 0)
                {
                    // Approximate Gaussian via Box-Muller
                    double u1 = Math.Max(1e-12, rng.NextDouble());
                    double u2 = rng.NextDouble();
                    x[i, j] = Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2.0 * Math.PI * u2);
                }
                else if (j % 3 == 1)
                {
                    // Uniform [0, 1]
                    x[i, j] = rng.NextDouble();
                }
                else
                {
                    // Skewed exponential-like
                    double u = Math.Max(1e-6, rng.NextDouble());
                    x[i, j] = -Math.Log(u);
                }
            }
        }
        return x;
    }

    private static Matrix<float> MakeDistributionFloat(int rows, int cols, int seed)
    {
        var xd = MakeDistributionDouble(rows, cols, seed);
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
            if (a[i] == double.MaxValue && b[i] == double.MaxValue) continue;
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
            if (a[i] == float.MaxValue && b[i] == float.MaxValue) continue;
            float allowed = tol + tol * Math.Abs(a[i]);
            Assert.True(Math.Abs(a[i] - b[i]) <= allowed, $"Score mismatch at [{i}]: {a[i]} vs {b[i]}");
        }
    }

    [Fact]
    public void DecisionBoundarySelector_DirectCpuMatchesTapeFallback()
    {
        var (xd, yd) = MakeClassificationDouble(120, 16, 4, 8001);
        var fastD = new DecisionBoundarySelector<double>(nFeaturesToSelect: 6);
        var outFastD = fastD.FitTransform(xd, yd);

        var tapeD = new DecisionBoundarySelector<double>(nFeaturesToSelect: 6);
        Matrix<double> outTapeD;
        using (new GradientTape<double>())
        {
            outTapeD = tapeD.FitTransform(xd, yd);
        }

        Assert.Equal(tapeD.SelectedIndices, fastD.SelectedIndices);
        AssertVectorClose(tapeD.BoundaryClarityScores, fastD.BoundaryClarityScores, 1e-10);
        AssertMatrixClose(outTapeD, outFastD, 1e-12);

        var (xf, yf) = MakeClassificationFloat(120, 16, 4, 8002);
        var fastF = new DecisionBoundarySelector<float>(nFeaturesToSelect: 6);
        var outFastF = fastF.FitTransform(xf, yf);

        var tapeF = new DecisionBoundarySelector<float>(nFeaturesToSelect: 6);
        Matrix<float> outTapeF;
        using (new GradientTape<float>())
        {
            outTapeF = tapeF.FitTransform(xf, yf);
        }

        Assert.Equal(tapeF.SelectedIndices, fastF.SelectedIndices);
        AssertVectorClose(tapeF.BoundaryClarityScores, fastF.BoundaryClarityScores, 1e-4f);
        AssertMatrixClose(outTapeF, outFastF, 1e-6f);
    }

    [Fact]
    public void ManhattanDistanceSelector_DirectCpuMatchesTapeFallback()
    {
        var (xd, yd) = MakeClassificationDouble(120, 16, 4, 8003);
        var fastD = new ManhattanDistanceSelector<double>(nFeaturesToSelect: 6);
        var outFastD = fastD.FitTransform(xd, yd);

        var tapeD = new ManhattanDistanceSelector<double>(nFeaturesToSelect: 6);
        Matrix<double> outTapeD;
        using (new GradientTape<double>())
        {
            outTapeD = tapeD.FitTransform(xd, yd);
        }

        Assert.Equal(tapeD.SelectedIndices, fastD.SelectedIndices);
        AssertVectorClose(tapeD.DistanceScores, fastD.DistanceScores, 1e-10);
        AssertMatrixClose(outTapeD, outFastD, 1e-12);

        var (xf, yf) = MakeClassificationFloat(120, 16, 4, 8004);
        var fastF = new ManhattanDistanceSelector<float>(nFeaturesToSelect: 6);
        var outFastF = fastF.FitTransform(xf, yf);

        var tapeF = new ManhattanDistanceSelector<float>(nFeaturesToSelect: 6);
        Matrix<float> outTapeF;
        using (new GradientTape<float>())
        {
            outTapeF = tapeF.FitTransform(xf, yf);
        }

        Assert.Equal(tapeF.SelectedIndices, fastF.SelectedIndices);
        AssertVectorClose(tapeF.DistanceScores, fastF.DistanceScores, 1e-4f);
        AssertMatrixClose(outTapeF, outFastF, 1e-6f);
    }

    [Fact]
    public void ChebyshevDistanceSelector_DirectCpuMatchesTapeFallback()
    {
        var (xd, yd) = MakeClassificationDouble(120, 16, 4, 8005);
        var fastD = new ChebyshevDistanceSelector<double>(nFeaturesToSelect: 6);
        var outFastD = fastD.FitTransform(xd, yd);

        var tapeD = new ChebyshevDistanceSelector<double>(nFeaturesToSelect: 6);
        Matrix<double> outTapeD;
        using (new GradientTape<double>())
        {
            outTapeD = tapeD.FitTransform(xd, yd);
        }

        Assert.Equal(tapeD.SelectedIndices, fastD.SelectedIndices);
        AssertVectorClose(tapeD.DistanceScores, fastD.DistanceScores, 1e-10);
        AssertMatrixClose(outTapeD, outFastD, 1e-12);

        var (xf, yf) = MakeClassificationFloat(120, 16, 4, 8006);
        var fastF = new ChebyshevDistanceSelector<float>(nFeaturesToSelect: 6);
        var outFastF = fastF.FitTransform(xf, yf);

        var tapeF = new ChebyshevDistanceSelector<float>(nFeaturesToSelect: 6);
        Matrix<float> outTapeF;
        using (new GradientTape<float>())
        {
            outTapeF = tapeF.FitTransform(xf, yf);
        }

        Assert.Equal(tapeF.SelectedIndices, fastF.SelectedIndices);
        AssertVectorClose(tapeF.DistanceScores, fastF.DistanceScores, 1e-4f);
        AssertMatrixClose(outTapeF, outFastF, 1e-6f);
    }

    [Fact]
    public void MahalanobisDistanceSelector_DirectCpuMatchesTapeFallback()
    {
        var (xd, yd) = MakeClassificationDouble(120, 16, 4, 8007);
        var fastD = new MahalanobisDistanceSelector<double>(nFeaturesToSelect: 6);
        var outFastD = fastD.FitTransform(xd, yd);

        var tapeD = new MahalanobisDistanceSelector<double>(nFeaturesToSelect: 6);
        Matrix<double> outTapeD;
        using (new GradientTape<double>())
        {
            outTapeD = tapeD.FitTransform(xd, yd);
        }

        Assert.Equal(tapeD.SelectedIndices, fastD.SelectedIndices);
        AssertVectorClose(tapeD.DistanceContributions, fastD.DistanceContributions, 1e-10);
        AssertMatrixClose(outTapeD, outFastD, 1e-12);

        var (xf, yf) = MakeClassificationFloat(120, 16, 4, 8008);
        var fastF = new MahalanobisDistanceSelector<float>(nFeaturesToSelect: 6);
        var outFastF = fastF.FitTransform(xf, yf);

        var tapeF = new MahalanobisDistanceSelector<float>(nFeaturesToSelect: 6);
        Matrix<float> outTapeF;
        using (new GradientTape<float>())
        {
            outTapeF = tapeF.FitTransform(xf, yf);
        }

        Assert.Equal(tapeF.SelectedIndices, fastF.SelectedIndices);
        AssertVectorClose(tapeF.DistanceContributions, fastF.DistanceContributions, 1e-4f);
        AssertMatrixClose(outTapeF, outFastF, 1e-6f);
    }

    [Fact]
    public void GaussianitySelector_DirectCpuMatchesTapeFallback()
    {
        var xd = MakeDistributionDouble(150, 15, 8009);
        var fastD = new GaussianitySelector<double>(nFeaturesToSelect: 5, preferGaussian: true);
        var outFastD = fastD.FitTransform(xd);

        var tapeD = new GaussianitySelector<double>(nFeaturesToSelect: 5, preferGaussian: true);
        Matrix<double> outTapeD;
        using (new GradientTape<double>())
        {
            outTapeD = tapeD.FitTransform(xd);
        }

        Assert.Equal(tapeD.SelectedIndices, fastD.SelectedIndices);
        AssertVectorClose(tapeD.JBStatistics, fastD.JBStatistics, 1e-9);
        AssertMatrixClose(outTapeD, outFastD, 1e-12);

        var xf = MakeDistributionFloat(150, 15, 8010);
        var fastF = new GaussianitySelector<float>(nFeaturesToSelect: 5, preferGaussian: false);
        var outFastF = fastF.FitTransform(xf);

        var tapeF = new GaussianitySelector<float>(nFeaturesToSelect: 5, preferGaussian: false);
        Matrix<float> outTapeF;
        using (new GradientTape<float>())
        {
            outTapeF = tapeF.FitTransform(xf);
        }

        Assert.Equal(tapeF.SelectedIndices, fastF.SelectedIndices);
        AssertVectorClose(tapeF.JBStatistics, fastF.JBStatistics, 1e-3f);
        AssertMatrixClose(outTapeF, outFastF, 1e-6f);
    }

    [Fact]
    public void UniformitySelector_DirectCpuMatchesTapeFallback()
    {
        var xd = MakeDistributionDouble(150, 15, 8011);
        var fastD = new UniformitySelector<double>(nFeaturesToSelect: 5, nBins: 16, preferUniform: true);
        var outFastD = fastD.FitTransform(xd);

        var tapeD = new UniformitySelector<double>(nFeaturesToSelect: 5, nBins: 16, preferUniform: true);
        Matrix<double> outTapeD;
        using (new GradientTape<double>())
        {
            outTapeD = tapeD.FitTransform(xd);
        }

        Assert.Equal(tapeD.SelectedIndices, fastD.SelectedIndices);
        AssertVectorClose(tapeD.UniformityScores, fastD.UniformityScores, 1e-10);
        AssertMatrixClose(outTapeD, outFastD, 1e-12);

        var xf = MakeDistributionFloat(150, 15, 8012);
        var fastF = new UniformitySelector<float>(nFeaturesToSelect: 5, nBins: 16, preferUniform: false);
        var outFastF = fastF.FitTransform(xf);

        var tapeF = new UniformitySelector<float>(nFeaturesToSelect: 5, nBins: 16, preferUniform: false);
        Matrix<float> outTapeF;
        using (new GradientTape<float>())
        {
            outTapeF = tapeF.FitTransform(xf);
        }

        Assert.Equal(tapeF.SelectedIndices, fastF.SelectedIndices);
        AssertVectorClose(tapeF.UniformityScores, fastF.UniformityScores, 1e-4f);
        AssertMatrixClose(outTapeF, outFastF, 1e-6f);
    }

    [Fact]
    public void Wave80_Benchmarks_RawStopwatchAndGcAllocations()
    {
        var (xCls, yCls) = MakeClassificationDouble(300, 32, 4, 8091);
        var xDist = MakeDistributionDouble(300, 32, 8092);

        RunBench("BoundaryDecisionBoundary.FitTransform", () =>
        {
            var s = new DecisionBoundarySelector<double>(nFeaturesToSelect: 10);
            return s.FitTransform(xCls, yCls);
        });

        RunBench("DistanceManhattanSelector.FitTransform", () =>
        {
            var s = new ManhattanDistanceSelector<double>(nFeaturesToSelect: 10);
            return s.FitTransform(xCls, yCls);
        });

        RunBench("DistanceChebyshevSelector.FitTransform", () =>
        {
            var s = new ChebyshevDistanceSelector<double>(nFeaturesToSelect: 10);
            return s.FitTransform(xCls, yCls);
        });

        RunBench("DistanceMahalanobisSelector.FitTransform", () =>
        {
            var s = new MahalanobisDistanceSelector<double>(nFeaturesToSelect: 10);
            return s.FitTransform(xCls, yCls);
        });

        RunBench("DistributionGaussianity.FitTransform", () =>
        {
            var s = new GaussianitySelector<double>(nFeaturesToSelect: 10, preferGaussian: true);
            return s.FitTransform(xDist);
        });

        RunBench("DistributionUniformity.FitTransform", () =>
        {
            var s = new UniformitySelector<double>(nFeaturesToSelect: 10, nBins: 20, preferUniform: true);
            return s.FitTransform(xDist);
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
