using AiDotNet.Tests.Helpers;
using System.Diagnostics;
using AiDotNet.Preprocessing.FeatureSelection.Embedded;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNet.Tests.UnitTests.Performance;

public class BaseClassWave81HotpathTests
{
    private readonly ITestOutputHelper _output;

    public BaseClassWave81HotpathTests(ITestOutputHelper output)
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
    public void LassoSelector_DirectCpuMatchesTapeFallback()
    {
        var (xd, yd) = MakeRegressionDouble(80, 12, 8101);
        var fastD = new LassoSelector<double>(nFeaturesToSelect: 5, alpha: 0.1, maxIterations: 100, tolerance: 1e-5);
        var outFastD = fastD.FitTransform(xd, yd);

        var tapeD = new LassoSelector<double>(nFeaturesToSelect: 5, alpha: 0.1, maxIterations: 100, tolerance: 1e-5);
        Matrix<double> outTapeD;
        using (new GradientTape<double>())
        {
            outTapeD = tapeD.FitTransform(xd, yd);
        }

        Assert.Equal(tapeD.SelectedIndices, fastD.SelectedIndices);
        AssertVectorClose(tapeD.Coefficients, fastD.Coefficients, 1e-9);
        AssertMatrixClose(outTapeD, outFastD, 1e-12);

        var (xf, yf) = MakeRegressionFloat(80, 12, 8102);
        var fastF = new LassoSelector<float>(nFeaturesToSelect: 5, alpha: 0.1, maxIterations: 100, tolerance: 1e-5);
        var outFastF = fastF.FitTransform(xf, yf);

        var tapeF = new LassoSelector<float>(nFeaturesToSelect: 5, alpha: 0.1, maxIterations: 100, tolerance: 1e-5);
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
    public void ElasticNetSelector_DirectCpuMatchesTapeFallback()
    {
        var (xd, yd) = MakeRegressionDouble(80, 12, 8103);
        var fastD = new ElasticNetSelector<double>(nFeaturesToSelect: 5, alpha: 0.1, l1Ratio: 0.5, maxIterations: 100, tolerance: 1e-5);
        var outFastD = fastD.FitTransform(xd, yd);

        var tapeD = new ElasticNetSelector<double>(nFeaturesToSelect: 5, alpha: 0.1, l1Ratio: 0.5, maxIterations: 100, tolerance: 1e-5);
        Matrix<double> outTapeD;
        using (new GradientTape<double>())
        {
            outTapeD = tapeD.FitTransform(xd, yd);
        }

        Assert.Equal(tapeD.SelectedIndices, fastD.SelectedIndices);
        AssertVectorClose(tapeD.Coefficients, fastD.Coefficients, 1e-9);
        AssertMatrixClose(outTapeD, outFastD, 1e-12);

        var (xf, yf) = MakeRegressionFloat(80, 12, 8104);
        var fastF = new ElasticNetSelector<float>(nFeaturesToSelect: 5, alpha: 0.1, l1Ratio: 0.5, maxIterations: 100, tolerance: 1e-5);
        var outFastF = fastF.FitTransform(xf, yf);

        var tapeF = new ElasticNetSelector<float>(nFeaturesToSelect: 5, alpha: 0.1, l1Ratio: 0.5, maxIterations: 100, tolerance: 1e-5);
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
    public void MCPSelector_DirectCpuMatchesTapeFallback()
    {
        var (xd, yd) = MakeRegressionDouble(80, 12, 8105);
        var fastD = new MCPSelector<double>(nFeaturesToSelect: 5, lambda: 0.2, gamma: 3.0, maxIterations: 100, tolerance: 1e-5);
        var outFastD = fastD.FitTransform(xd, yd);

        var tapeD = new MCPSelector<double>(nFeaturesToSelect: 5, lambda: 0.2, gamma: 3.0, maxIterations: 100, tolerance: 1e-5);
        Matrix<double> outTapeD;
        using (new GradientTape<double>())
        {
            outTapeD = tapeD.FitTransform(xd, yd);
        }

        Assert.Equal(tapeD.SelectedIndices, fastD.SelectedIndices);
        AssertVectorClose(tapeD.Coefficients, fastD.Coefficients, 1e-9);
        AssertMatrixClose(outTapeD, outFastD, 1e-12);

        var (xf, yf) = MakeRegressionFloat(80, 12, 8106);
        var fastF = new MCPSelector<float>(nFeaturesToSelect: 5, lambda: 0.2, gamma: 3.0, maxIterations: 100, tolerance: 1e-5);
        var outFastF = fastF.FitTransform(xf, yf);

        var tapeF = new MCPSelector<float>(nFeaturesToSelect: 5, lambda: 0.2, gamma: 3.0, maxIterations: 100, tolerance: 1e-5);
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
    public void SCADSelector_DirectCpuMatchesTapeFallback()
    {
        var (xd, yd) = MakeRegressionDouble(80, 12, 8107);
        var fastD = new SCADSelector<double>(nFeaturesToSelect: 5, lambda: 0.2, a: 3.7, maxIterations: 100, tolerance: 1e-5);
        var outFastD = fastD.FitTransform(xd, yd);

        var tapeD = new SCADSelector<double>(nFeaturesToSelect: 5, lambda: 0.2, a: 3.7, maxIterations: 100, tolerance: 1e-5);
        Matrix<double> outTapeD;
        using (new GradientTape<double>())
        {
            outTapeD = tapeD.FitTransform(xd, yd);
        }

        Assert.Equal(tapeD.SelectedIndices, fastD.SelectedIndices);
        AssertVectorClose(tapeD.Coefficients, fastD.Coefficients, 1e-9);
        AssertMatrixClose(outTapeD, outFastD, 1e-12);

        var (xf, yf) = MakeRegressionFloat(80, 12, 8108);
        var fastF = new SCADSelector<float>(nFeaturesToSelect: 5, lambda: 0.2, a: 3.7, maxIterations: 100, tolerance: 1e-5);
        var outFastF = fastF.FitTransform(xf, yf);

        var tapeF = new SCADSelector<float>(nFeaturesToSelect: 5, lambda: 0.2, a: 3.7, maxIterations: 100, tolerance: 1e-5);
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
    public void RidgeSelector_DirectCpuMatchesTapeFallback()
    {
        var (xd, yd) = MakeRegressionDouble(120, 16, 8109);
        var fastD = new RidgeSelector<double>(nFeaturesToSelect: 6, alpha: 1.0);
        var outFastD = fastD.FitTransform(xd, yd);

        var tapeD = new RidgeSelector<double>(nFeaturesToSelect: 6, alpha: 1.0);
        Matrix<double> outTapeD;
        using (new GradientTape<double>())
        {
            outTapeD = tapeD.FitTransform(xd, yd);
        }

        Assert.Equal(tapeD.SelectedIndices, fastD.SelectedIndices);
        AssertVectorClose(tapeD.Coefficients, fastD.Coefficients, 1e-9);
        AssertMatrixClose(outTapeD, outFastD, 1e-12);

        var (xf, yf) = MakeRegressionFloat(120, 16, 8110);
        var fastF = new RidgeSelector<float>(nFeaturesToSelect: 6, alpha: 1.0);
        var outFastF = fastF.FitTransform(xf, yf);

        var tapeF = new RidgeSelector<float>(nFeaturesToSelect: 6, alpha: 1.0);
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
    public void RandomForestImportance_DirectCpuMatchesTapeFallback()
    {
        var (xd, yd) = MakeRegressionDouble(80, 12, 8111);
        var fastD = new RandomForestImportance<double>(nFeaturesToSelect: 5, nTrees: 10, maxDepth: 4, minSamplesLeaf: 5, randomState: 8111);
        var outFastD = fastD.FitTransform(xd, yd);

        var tapeD = new RandomForestImportance<double>(nFeaturesToSelect: 5, nTrees: 10, maxDepth: 4, minSamplesLeaf: 5, randomState: 8111);
        Matrix<double> outTapeD;
        using (new GradientTape<double>())
        {
            outTapeD = tapeD.FitTransform(xd, yd);
        }

        Assert.Equal(tapeD.SelectedIndices, fastD.SelectedIndices);
        AssertVectorClose(tapeD.FeatureImportances, fastD.FeatureImportances, 1e-9);
        AssertMatrixClose(outTapeD, outFastD, 1e-12);

        var (xf, yf) = MakeRegressionFloat(80, 12, 8112);
        var fastF = new RandomForestImportance<float>(nFeaturesToSelect: 5, nTrees: 10, maxDepth: 4, minSamplesLeaf: 5, randomState: 8112);
        var outFastF = fastF.FitTransform(xf, yf);

        var tapeF = new RandomForestImportance<float>(nFeaturesToSelect: 5, nTrees: 10, maxDepth: 4, minSamplesLeaf: 5, randomState: 8112);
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
    public void Wave81_Benchmarks_RawStopwatchAndGcAllocations()
    {
        var (xCd, yCd) = MakeRegressionDouble(150, 20, 8191);
        var (xRidge, yRidge) = MakeRegressionDouble(300, 32, 8192);
        var (xRf, yRf) = MakeRegressionDouble(120, 16, 8193);

        RunBench("EmbeddedLassoSelector.FitTransform", () =>
        {
            var s = new LassoSelector<double>(nFeaturesToSelect: 6, alpha: 0.1, maxIterations: 80, tolerance: 1e-4);
            return s.FitTransform(xCd, yCd);
        });

        RunBench("EmbeddedElasticNetSelector.FitTransform", () =>
        {
            var s = new ElasticNetSelector<double>(nFeaturesToSelect: 6, alpha: 0.1, l1Ratio: 0.5, maxIterations: 80, tolerance: 1e-4);
            return s.FitTransform(xCd, yCd);
        });

        RunBench("EmbeddedMCPSelector.FitTransform", () =>
        {
            var s = new MCPSelector<double>(nFeaturesToSelect: 6, lambda: 0.2, gamma: 3.0, maxIterations: 80, tolerance: 1e-4);
            return s.FitTransform(xCd, yCd);
        });

        RunBench("EmbeddedSCADSelector.FitTransform", () =>
        {
            var s = new SCADSelector<double>(nFeaturesToSelect: 6, lambda: 0.2, a: 3.7, maxIterations: 80, tolerance: 1e-4);
            return s.FitTransform(xCd, yCd);
        });

        RunBench("EmbeddedRidgeSelector.FitTransform", () =>
        {
            var s = new RidgeSelector<double>(nFeaturesToSelect: 10, alpha: 1.0);
            return s.FitTransform(xRidge, yRidge);
        });

        RunBench("EmbeddedRandomForestImp.FitTransform", () =>
        {
            var s = new RandomForestImportance<double>(nFeaturesToSelect: 6, nTrees: 15, maxDepth: 4, minSamplesLeaf: 5, randomState: 8199);
            return s.FitTransform(xRf, yRf);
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
