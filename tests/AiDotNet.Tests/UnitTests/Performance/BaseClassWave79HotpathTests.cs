using AiDotNet.Tests.Helpers;
using System.Diagnostics;
using AiDotNet.Preprocessing.FeatureSelection.Bioinformatics;
using AiDotNet.Preprocessing.FeatureSelection.Boundary;
using AiDotNet.Preprocessing.FeatureSelection.Classification;
using AiDotNet.Preprocessing.FeatureSelection.Complexity;
using AiDotNet.Preprocessing.FeatureSelection.Density;
using AiDotNet.Preprocessing.FeatureSelection.Distance;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNet.Tests.UnitTests.Performance;

public class BaseClassWave79HotpathTests
{
    private readonly ITestOutputHelper _output;

    public BaseClassWave79HotpathTests(ITestOutputHelper output)
    {
        _output = output;
    }

    private static (Matrix<double> X, Vector<double> Y) MakePositiveBinaryDouble(int rows, int cols, int seed)
    {
        var rng = new Random(seed);
        var x = new Matrix<double>(rows, cols);
        var y = new Vector<double>(rows);
        for (int i = 0; i < rows; i++)
        {
            int cls = i % 2;
            y[i] = cls;
            for (int j = 0; j < cols; j++)
            {
                double baseVal = 2.0 + rng.NextDouble() * 1.5;
                if (j < 6)
                    baseVal *= cls == 1 ? (2.5 - 0.15 * j) : 1.0;
                x[i, j] = baseVal;
            }
        }
        return (x, y);
    }

    private static (Matrix<float> X, Vector<float> Y) MakePositiveBinaryFloat(int rows, int cols, int seed)
    {
        var (xd, yd) = MakePositiveBinaryDouble(rows, cols, seed);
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
                double signal = (j < 6) ? (cls - (nClasses - 1) * 0.5) * (2.0 - 0.15 * j) : 0.0;
                x[i, j] = signal + (rng.NextDouble() * 2.0 - 1.0) * 0.6;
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

    private static Matrix<double> MakeSignalDouble(int rows, int cols, int seed)
    {
        var rng = new Random(seed);
        var x = new Matrix<double>(rows, cols);
        for (int j = 0; j < cols; j++)
        {
            double acc = 0.0;
            for (int i = 0; i < rows; i++)
            {
                double noise = rng.NextDouble() * 2.0 - 1.0;
                if (j % 2 == 0)
                {
                    acc += noise * 0.3 + 0.05;
                    x[i, j] = acc;
                }
                else
                {
                    x[i, j] = Math.Sin(i * 0.1 * (j + 1)) + noise * (0.2 + 0.05 * j);
                }
            }
        }
        return x;
    }

    private static Matrix<float> MakeSignalFloat(int rows, int cols, int seed)
    {
        var xd = MakeSignalDouble(rows, cols, seed);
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
            Assert.True(Math.Abs(a[i] - b[i]) <= tol, $"Score mismatch at [{i}]: {a[i]} vs {b[i]}");
    }

    private static void AssertVectorClose(Vector<float>? a, Vector<float>? b, float tol)
    {
        Assert.NotNull(a);
        Assert.NotNull(b);
        if (a is null || b is null) return;
        Assert.Equal(a.Length, b.Length);
        for (int i = 0; i < a.Length; i++)
            Assert.True(Math.Abs(a[i] - b[i]) <= tol, $"Score mismatch at [{i}]: {a[i]} vs {b[i]}");
    }

    [Fact]
    public void FoldChangeSelector_DirectCpuMatchesTapeFallback()
    {
        var (xd, yd) = MakePositiveBinaryDouble(120, 16, 7901);
        var fastD = new FoldChangeSelector<double>(nFeaturesToSelect: 6, minFoldChange: 1.5);
        var outFastD = fastD.FitTransform(xd, yd);

        var tapeD = new FoldChangeSelector<double>(nFeaturesToSelect: 6, minFoldChange: 1.5);
        Matrix<double> outTapeD;
        using (new GradientTape<double>())
        {
            outTapeD = tapeD.FitTransform(xd, yd);
        }

        Assert.Equal(tapeD.SelectedIndices, fastD.SelectedIndices);
        AssertVectorClose(tapeD.FoldChanges, fastD.FoldChanges, 1e-10);
        AssertVectorClose(tapeD.Log2FoldChanges, fastD.Log2FoldChanges, 1e-10);
        AssertMatrixClose(outTapeD, outFastD, 1e-12);

        var (xf, yf) = MakePositiveBinaryFloat(120, 16, 7902);
        var fastF = new FoldChangeSelector<float>(nFeaturesToSelect: 6, minFoldChange: 1.5);
        var outFastF = fastF.FitTransform(xf, yf);

        var tapeF = new FoldChangeSelector<float>(nFeaturesToSelect: 6, minFoldChange: 1.5);
        Matrix<float> outTapeF;
        using (new GradientTape<float>())
        {
            outTapeF = tapeF.FitTransform(xf, yf);
        }

        Assert.Equal(tapeF.SelectedIndices, fastF.SelectedIndices);
        AssertVectorClose(tapeF.FoldChanges, fastF.FoldChanges, 1e-4f);
        AssertVectorClose(tapeF.Log2FoldChanges, fastF.Log2FoldChanges, 1e-4f);
        AssertMatrixClose(outTapeF, outFastF, 1e-6f);
    }

    [Fact]
    public void MarginSelector_DirectCpuMatchesTapeFallback()
    {
        var (xd, yd) = MakeClassificationDouble(120, 16, 4, 7903);
        var fastD = new MarginSelector<double>(nFeaturesToSelect: 6);
        var outFastD = fastD.FitTransform(xd, yd);

        var tapeD = new MarginSelector<double>(nFeaturesToSelect: 6);
        Matrix<double> outTapeD;
        using (new GradientTape<double>())
        {
            outTapeD = tapeD.FitTransform(xd, yd);
        }

        Assert.Equal(tapeD.SelectedIndices, fastD.SelectedIndices);
        AssertVectorClose(tapeD.MarginScores, fastD.MarginScores, 1e-10);
        AssertMatrixClose(outTapeD, outFastD, 1e-12);

        var (xf, yf) = MakeClassificationFloat(120, 16, 4, 7904);
        var fastF = new MarginSelector<float>(nFeaturesToSelect: 6);
        var outFastF = fastF.FitTransform(xf, yf);

        var tapeF = new MarginSelector<float>(nFeaturesToSelect: 6);
        Matrix<float> outTapeF;
        using (new GradientTape<float>())
        {
            outTapeF = tapeF.FitTransform(xf, yf);
        }

        Assert.Equal(tapeF.SelectedIndices, fastF.SelectedIndices);
        AssertVectorClose(tapeF.MarginScores, fastF.MarginScores, 1e-4f);
        AssertMatrixClose(outTapeF, outFastF, 1e-6f);
    }

    [Fact]
    public void LDAProjectionSelector_DirectCpuMatchesTapeFallback()
    {
        var (xd, yd) = MakeClassificationDouble(120, 16, 4, 7905);
        var fastD = new LDAProjectionSelector<double>(nFeaturesToSelect: 6);
        var outFastD = fastD.FitTransform(xd, yd);

        var tapeD = new LDAProjectionSelector<double>(nFeaturesToSelect: 6);
        Matrix<double> outTapeD;
        using (new GradientTape<double>())
        {
            outTapeD = tapeD.FitTransform(xd, yd);
        }

        Assert.Equal(tapeD.SelectedIndices, fastD.SelectedIndices);
        AssertVectorClose(tapeD.LDAScores, fastD.LDAScores, 1e-10);
        AssertMatrixClose(outTapeD, outFastD, 1e-12);

        var (xf, yf) = MakeClassificationFloat(120, 16, 4, 7906);
        var fastF = new LDAProjectionSelector<float>(nFeaturesToSelect: 6);
        var outFastF = fastF.FitTransform(xf, yf);

        var tapeF = new LDAProjectionSelector<float>(nFeaturesToSelect: 6);
        Matrix<float> outTapeF;
        using (new GradientTape<float>())
        {
            outTapeF = tapeF.FitTransform(xf, yf);
        }

        Assert.Equal(tapeF.SelectedIndices, fastF.SelectedIndices);
        AssertVectorClose(tapeF.LDAScores, fastF.LDAScores, 1e-4f);
        AssertMatrixClose(outTapeF, outFastF, 1e-6f);
    }

    [Fact]
    public void FractalDimensionSelector_DirectCpuMatchesTapeFallback()
    {
        var xd = MakeSignalDouble(160, 14, 7907);
        var fastD = new FractalDimensionSelector<double>(nFeaturesToSelect: 5, kMax: 10);
        var outFastD = fastD.FitTransform(xd);

        var tapeD = new FractalDimensionSelector<double>(nFeaturesToSelect: 5, kMax: 10);
        Matrix<double> outTapeD;
        using (new GradientTape<double>())
        {
            outTapeD = tapeD.FitTransform(xd);
        }

        Assert.Equal(tapeD.SelectedIndices, fastD.SelectedIndices);
        AssertVectorClose(tapeD.FractalDimensions, fastD.FractalDimensions, 1e-10);
        AssertMatrixClose(outTapeD, outFastD, 1e-12);

        var xf = MakeSignalFloat(160, 14, 7908);
        var fastF = new FractalDimensionSelector<float>(nFeaturesToSelect: 5, kMax: 10);
        var outFastF = fastF.FitTransform(xf);

        var tapeF = new FractalDimensionSelector<float>(nFeaturesToSelect: 5, kMax: 10);
        Matrix<float> outTapeF;
        using (new GradientTape<float>())
        {
            outTapeF = tapeF.FitTransform(xf);
        }

        Assert.Equal(tapeF.SelectedIndices, fastF.SelectedIndices);
        AssertVectorClose(tapeF.FractalDimensions, fastF.FractalDimensions, 1e-4f);
        AssertMatrixClose(outTapeF, outFastF, 1e-6f);
    }

    [Fact]
    public void LOFBasedSelector_DirectCpuMatchesTapeFallback()
    {
        var (xd, _) = MakeClassificationDouble(45, 10, 3, 7909);
        var fastD = new LOFBasedSelector<double>(nFeaturesToSelect: 4, nNeighbors: 8);
        var outFastD = fastD.FitTransform(xd);

        var tapeD = new LOFBasedSelector<double>(nFeaturesToSelect: 4, nNeighbors: 8);
        Matrix<double> outTapeD;
        using (new GradientTape<double>())
        {
            outTapeD = tapeD.FitTransform(xd);
        }

        Assert.Equal(tapeD.SelectedIndices, fastD.SelectedIndices);
        AssertVectorClose(tapeD.LOFContributions, fastD.LOFContributions, 1e-10);
        AssertMatrixClose(outTapeD, outFastD, 1e-12);

        var (xf, _) = MakeClassificationFloat(45, 10, 3, 7910);
        var fastF = new LOFBasedSelector<float>(nFeaturesToSelect: 4, nNeighbors: 8);
        var outFastF = fastF.FitTransform(xf);

        var tapeF = new LOFBasedSelector<float>(nFeaturesToSelect: 4, nNeighbors: 8);
        Matrix<float> outTapeF;
        using (new GradientTape<float>())
        {
            outTapeF = tapeF.FitTransform(xf);
        }

        Assert.Equal(tapeF.SelectedIndices, fastF.SelectedIndices);
        AssertVectorClose(tapeF.LOFContributions, fastF.LOFContributions, 1e-3f);
        AssertMatrixClose(outTapeF, outFastF, 1e-6f);
    }

    [Fact]
    public void EuclideanDistanceSelector_DirectCpuMatchesTapeFallback()
    {
        var (xd, yd) = MakeClassificationDouble(120, 16, 4, 7911);
        var fastD = new EuclideanDistanceSelector<double>(nFeaturesToSelect: 6);
        var outFastD = fastD.FitTransform(xd, yd);

        var tapeD = new EuclideanDistanceSelector<double>(nFeaturesToSelect: 6);
        Matrix<double> outTapeD;
        using (new GradientTape<double>())
        {
            outTapeD = tapeD.FitTransform(xd, yd);
        }

        Assert.Equal(tapeD.SelectedIndices, fastD.SelectedIndices);
        AssertVectorClose(tapeD.DistanceScores, fastD.DistanceScores, 1e-10);
        AssertMatrixClose(outTapeD, outFastD, 1e-12);

        var (xf, yf) = MakeClassificationFloat(120, 16, 4, 7912);
        var fastF = new EuclideanDistanceSelector<float>(nFeaturesToSelect: 6);
        var outFastF = fastF.FitTransform(xf, yf);

        var tapeF = new EuclideanDistanceSelector<float>(nFeaturesToSelect: 6);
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
    public void Wave79_Benchmarks_RawStopwatchAndGcAllocations()
    {
        var (xPos, yPos) = MakePositiveBinaryDouble(300, 32, 7991);
        var (xCls, yCls) = MakeClassificationDouble(300, 32, 4, 7992);
        var xSig = MakeSignalDouble(300, 32, 7993);
        var (xLof, _) = MakeClassificationDouble(80, 16, 4, 7994);

        RunBench("BioinformaticsFoldChange.FitTransform", () =>
        {
            var s = new FoldChangeSelector<double>(nFeaturesToSelect: 10, minFoldChange: 1.5);
            return s.FitTransform(xPos, yPos);
        });

        RunBench("BoundaryMarginSelector.FitTransform", () =>
        {
            var s = new MarginSelector<double>(nFeaturesToSelect: 10);
            return s.FitTransform(xCls, yCls);
        });

        RunBench("ClassificationLDAProjection.FitTransform", () =>
        {
            var s = new LDAProjectionSelector<double>(nFeaturesToSelect: 10);
            return s.FitTransform(xCls, yCls);
        });

        RunBench("ComplexityFractalDimension.FitTransform", () =>
        {
            var s = new FractalDimensionSelector<double>(nFeaturesToSelect: 10, kMax: 10);
            return s.FitTransform(xSig);
        });

        RunBench("DensityLOFBasedSelector.FitTransform", () =>
        {
            var s = new LOFBasedSelector<double>(nFeaturesToSelect: 6, nNeighbors: 10);
            return s.FitTransform(xLof);
        });

        RunBench("DistanceEuclideanSelector.FitTransform", () =>
        {
            var s = new EuclideanDistanceSelector<double>(nFeaturesToSelect: 10);
            return s.FitTransform(xCls, yCls);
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
