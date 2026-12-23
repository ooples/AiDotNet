using AiDotNet.Tests.Helpers;
using System.Diagnostics;
using AiDotNet.Preprocessing.FeatureSelection.Embedded;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNet.Tests.UnitTests.Performance;

public class BaseClassWave82HotpathTests
{
    private readonly ITestOutputHelper _output;

    public BaseClassWave82HotpathTests(ITestOutputHelper output)
    {
        _output = output;
    }

    private static (Matrix<double> X, Vector<double> Y) MakeRegressionDouble(int rows, int cols, int seed)
    {
        var rng = new Random(seed);
        var x = new Matrix<double>(rows, cols);
        var y = new Vector<double>(rows);
        double[] trueW = new double[cols];
        for (int j = 0; j < cols; j++)
            trueW[j] = j < 5 ? (2.5 - 0.35 * j) * (j % 2 == 0 ? 1.0 : -1.0) : 0.0;

        for (int i = 0; i < rows; i++)
        {
            double yi = 0.0;
            for (int j = 0; j < cols; j++)
            {
                double v = (rng.NextDouble() * 2.0 - 1.0) * (1.0 + 0.05 * j);
                x[i, j] = v;
                yi += v * trueW[j];
            }
            y[i] = yi + (rng.NextDouble() * 2.0 - 1.0) * 0.25;
        }
        return (x, y);
    }

    private static (Matrix<float> X, Vector<float> Y) MakeRegressionFloat(int rows, int cols, int seed)
    {
        var (xd, yd) = MakeRegressionDouble(rows, cols, seed);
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
                double signal = (j < 5) ? (cls - (nClasses - 1) * 0.5) * (2.0 - 0.2 * j) : 0.0;
                x[i, j] = signal + (rng.NextDouble() * 2.0 - 1.0) * 0.7;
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
    public void LassoFS_DirectCpuMatchesTapeFallback()
    {
        var (xd, yd) = MakeRegressionDouble(80, 12, 8201);
        var fastD = new LassoFS<double>(nFeaturesToSelect: 5, alpha: 0.1, maxIterations: 100, tolerance: 1e-5);
        var outFastD = fastD.FitTransform(xd, yd);

        var tapeD = new LassoFS<double>(nFeaturesToSelect: 5, alpha: 0.1, maxIterations: 100, tolerance: 1e-5);
        Matrix<double> outTapeD;
        using (new GradientTape<double>())
        {
            outTapeD = tapeD.FitTransform(xd, yd);
        }

        Assert.Equal(tapeD.SelectedIndices, fastD.SelectedIndices);
        AssertVectorClose(tapeD.Coefficients, fastD.Coefficients, 1e-9);
        AssertMatrixClose(outTapeD, outFastD, 1e-12);

        var (xf, yf) = MakeRegressionFloat(80, 12, 8202);
        var fastF = new LassoFS<float>(nFeaturesToSelect: 5, alpha: 0.1, maxIterations: 100, tolerance: 1e-5);
        var outFastF = fastF.FitTransform(xf, yf);

        var tapeF = new LassoFS<float>(nFeaturesToSelect: 5, alpha: 0.1, maxIterations: 100, tolerance: 1e-5);
        Matrix<float> outTapeF;
        using (new GradientTape<float>())
        {
            outTapeF = tapeF.FitTransform(xf, yf);
        }

        Assert.Equal(tapeF.SelectedIndices, fastF.SelectedIndices);
        AssertVectorClose(tapeF.Coefficients, fastF.Coefficients, 1e-3f);
        AssertMatrixClose(outTapeF, outFastF, 1e-6f);
    }

    [Fact]
    public void ElasticNetFS_DirectCpuMatchesTapeFallback()
    {
        var (xd, yd) = MakeRegressionDouble(80, 12, 8203);
        var fastD = new ElasticNetFS<double>(nFeaturesToSelect: 5, alpha: 0.1, l1Ratio: 0.5, maxIterations: 100, tolerance: 1e-5);
        var outFastD = fastD.FitTransform(xd, yd);

        var tapeD = new ElasticNetFS<double>(nFeaturesToSelect: 5, alpha: 0.1, l1Ratio: 0.5, maxIterations: 100, tolerance: 1e-5);
        Matrix<double> outTapeD;
        using (new GradientTape<double>())
        {
            outTapeD = tapeD.FitTransform(xd, yd);
        }

        Assert.Equal(tapeD.SelectedIndices, fastD.SelectedIndices);
        AssertVectorClose(tapeD.Coefficients, fastD.Coefficients, 1e-9);
        AssertMatrixClose(outTapeD, outFastD, 1e-12);

        var (xf, yf) = MakeRegressionFloat(80, 12, 8204);
        var fastF = new ElasticNetFS<float>(nFeaturesToSelect: 5, alpha: 0.1, l1Ratio: 0.5, maxIterations: 100, tolerance: 1e-5);
        var outFastF = fastF.FitTransform(xf, yf);

        var tapeF = new ElasticNetFS<float>(nFeaturesToSelect: 5, alpha: 0.1, l1Ratio: 0.5, maxIterations: 100, tolerance: 1e-5);
        Matrix<float> outTapeF;
        using (new GradientTape<float>())
        {
            outTapeF = tapeF.FitTransform(xf, yf);
        }

        Assert.Equal(tapeF.SelectedIndices, fastF.SelectedIndices);
        AssertVectorClose(tapeF.Coefficients, fastF.Coefficients, 1e-3f);
        AssertMatrixClose(outTapeF, outFastF, 1e-6f);
    }

    [Fact]
    public void MCP_DirectCpuMatchesTapeFallback()
    {
        var (xd, yd) = MakeRegressionDouble(80, 12, 8205);
        var fastD = new MCP<double>(nFeaturesToSelect: 5, lambda: 0.2, gamma: 3.0, maxIterations: 100, tolerance: 1e-5);
        var outFastD = fastD.FitTransform(xd, yd);

        var tapeD = new MCP<double>(nFeaturesToSelect: 5, lambda: 0.2, gamma: 3.0, maxIterations: 100, tolerance: 1e-5);
        Matrix<double> outTapeD;
        using (new GradientTape<double>())
        {
            outTapeD = tapeD.FitTransform(xd, yd);
        }

        Assert.Equal(tapeD.SelectedIndices, fastD.SelectedIndices);
        AssertVectorClose(tapeD.Coefficients, fastD.Coefficients, 1e-9);
        AssertMatrixClose(outTapeD, outFastD, 1e-12);

        var (xf, yf) = MakeRegressionFloat(80, 12, 8206);
        var fastF = new MCP<float>(nFeaturesToSelect: 5, lambda: 0.2, gamma: 3.0, maxIterations: 100, tolerance: 1e-5);
        var outFastF = fastF.FitTransform(xf, yf);

        var tapeF = new MCP<float>(nFeaturesToSelect: 5, lambda: 0.2, gamma: 3.0, maxIterations: 100, tolerance: 1e-5);
        Matrix<float> outTapeF;
        using (new GradientTape<float>())
        {
            outTapeF = tapeF.FitTransform(xf, yf);
        }

        Assert.Equal(tapeF.SelectedIndices, fastF.SelectedIndices);
        AssertVectorClose(tapeF.Coefficients, fastF.Coefficients, 1e-3f);
        AssertMatrixClose(outTapeF, outFastF, 1e-6f);
    }

    [Fact]
    public void SCAD_DirectCpuMatchesTapeFallback()
    {
        var (xd, yd) = MakeRegressionDouble(80, 12, 8207);
        var fastD = new SCAD<double>(nFeaturesToSelect: 5, lambda: 0.2, a: 3.7, maxIterations: 100, tolerance: 1e-5);
        var outFastD = fastD.FitTransform(xd, yd);

        var tapeD = new SCAD<double>(nFeaturesToSelect: 5, lambda: 0.2, a: 3.7, maxIterations: 100, tolerance: 1e-5);
        Matrix<double> outTapeD;
        using (new GradientTape<double>())
        {
            outTapeD = tapeD.FitTransform(xd, yd);
        }

        Assert.Equal(tapeD.SelectedIndices, fastD.SelectedIndices);
        AssertVectorClose(tapeD.Coefficients, fastD.Coefficients, 1e-9);
        AssertMatrixClose(outTapeD, outFastD, 1e-12);

        var (xf, yf) = MakeRegressionFloat(80, 12, 8208);
        var fastF = new SCAD<float>(nFeaturesToSelect: 5, lambda: 0.2, a: 3.7, maxIterations: 100, tolerance: 1e-5);
        var outFastF = fastF.FitTransform(xf, yf);

        var tapeF = new SCAD<float>(nFeaturesToSelect: 5, lambda: 0.2, a: 3.7, maxIterations: 100, tolerance: 1e-5);
        Matrix<float> outTapeF;
        using (new GradientTape<float>())
        {
            outTapeF = tapeF.FitTransform(xf, yf);
        }

        Assert.Equal(tapeF.SelectedIndices, fastF.SelectedIndices);
        AssertVectorClose(tapeF.Coefficients, fastF.Coefficients, 1e-3f);
        AssertMatrixClose(outTapeF, outFastF, 1e-6f);
    }

    [Fact]
    public void RidgeFS_DirectCpuMatchesTapeFallback()
    {
        var (xd, yd) = MakeRegressionDouble(120, 16, 8209);
        var fastD = new RidgeFS<double>(nFeaturesToSelect: 6, alpha: 1.0);
        var outFastD = fastD.FitTransform(xd, yd);

        var tapeD = new RidgeFS<double>(nFeaturesToSelect: 6, alpha: 1.0);
        Matrix<double> outTapeD;
        using (new GradientTape<double>())
        {
            outTapeD = tapeD.FitTransform(xd, yd);
        }

        Assert.Equal(tapeD.SelectedIndices, fastD.SelectedIndices);
        AssertVectorClose(tapeD.Coefficients, fastD.Coefficients, 1e-9);
        AssertMatrixClose(outTapeD, outFastD, 1e-12);

        var (xf, yf) = MakeRegressionFloat(120, 16, 8210);
        var fastF = new RidgeFS<float>(nFeaturesToSelect: 6, alpha: 1.0);
        var outFastF = fastF.FitTransform(xf, yf);

        var tapeF = new RidgeFS<float>(nFeaturesToSelect: 6, alpha: 1.0);
        Matrix<float> outTapeF;
        using (new GradientTape<float>())
        {
            outTapeF = tapeF.FitTransform(xf, yf);
        }

        Assert.Equal(tapeF.SelectedIndices, fastF.SelectedIndices);
        AssertVectorClose(tapeF.Coefficients, fastF.Coefficients, 1e-3f);
        AssertMatrixClose(outTapeF, outFastF, 1e-6f);
    }

    [Fact]
    public void TreeBasedFS_DirectCpuMatchesTapeFallback()
    {
        var (xd, yd) = MakeClassificationDouble(100, 14, 3, 8211);
        var fastD = new TreeBasedFS<double>(nFeaturesToSelect: 5, maxDepth: 4, minSamplesLeaf: 5, randomState: 8211);
        var outFastD = fastD.FitTransform(xd, yd);

        var tapeD = new TreeBasedFS<double>(nFeaturesToSelect: 5, maxDepth: 4, minSamplesLeaf: 5, randomState: 8211);
        Matrix<double> outTapeD;
        using (new GradientTape<double>())
        {
            outTapeD = tapeD.FitTransform(xd, yd);
        }

        Assert.Equal(tapeD.SelectedIndices, fastD.SelectedIndices);
        AssertVectorClose(tapeD.FeatureImportances, fastD.FeatureImportances, 1e-9);
        AssertMatrixClose(outTapeD, outFastD, 1e-12);

        var (xf, yf) = MakeClassificationFloat(100, 14, 3, 8212);
        var fastF = new TreeBasedFS<float>(nFeaturesToSelect: 5, maxDepth: 4, minSamplesLeaf: 5, randomState: 8212);
        var outFastF = fastF.FitTransform(xf, yf);

        var tapeF = new TreeBasedFS<float>(nFeaturesToSelect: 5, maxDepth: 4, minSamplesLeaf: 5, randomState: 8212);
        Matrix<float> outTapeF;
        using (new GradientTape<float>())
        {
            outTapeF = tapeF.FitTransform(xf, yf);
        }

        Assert.Equal(tapeF.SelectedIndices, fastF.SelectedIndices);
        AssertVectorClose(tapeF.FeatureImportances, fastF.FeatureImportances, 1e-3f);
        AssertMatrixClose(outTapeF, outFastF, 1e-6f);
    }

    [Fact]
    public void Wave82_Benchmarks_RawStopwatchAndGcAllocations()
    {
        var (xCd, yCd) = MakeRegressionDouble(150, 20, 8291);
        var (xRidge, yRidge) = MakeRegressionDouble(300, 32, 8292);
        var (xTree, yTree) = MakeClassificationDouble(200, 24, 4, 8293);

        RunBench("EmbeddedLassoFS.FitTransform", () =>
        {
            var s = new LassoFS<double>(nFeaturesToSelect: 6, alpha: 0.1, maxIterations: 80, tolerance: 1e-4);
            return s.FitTransform(xCd, yCd);
        });

        RunBench("EmbeddedElasticNetFS.FitTransform", () =>
        {
            var s = new ElasticNetFS<double>(nFeaturesToSelect: 6, alpha: 0.1, l1Ratio: 0.5, maxIterations: 80, tolerance: 1e-4);
            return s.FitTransform(xCd, yCd);
        });

        RunBench("EmbeddedMCP.FitTransform", () =>
        {
            var s = new MCP<double>(nFeaturesToSelect: 6, lambda: 0.2, gamma: 3.0, maxIterations: 80, tolerance: 1e-4);
            return s.FitTransform(xCd, yCd);
        });

        RunBench("EmbeddedSCAD.FitTransform", () =>
        {
            var s = new SCAD<double>(nFeaturesToSelect: 6, lambda: 0.2, a: 3.7, maxIterations: 80, tolerance: 1e-4);
            return s.FitTransform(xCd, yCd);
        });

        RunBench("EmbeddedRidgeFS.FitTransform", () =>
        {
            var s = new RidgeFS<double>(nFeaturesToSelect: 10, alpha: 1.0);
            return s.FitTransform(xRidge, yRidge);
        });

        RunBench("EmbeddedTreeBasedFS.FitTransform", () =>
        {
            var s = new TreeBasedFS<double>(nFeaturesToSelect: 8, maxDepth: 5, minSamplesLeaf: 5, randomState: 8299);
            return s.FitTransform(xTree, yTree);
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
