using AiDotNet.Tests.Helpers;
using System.Diagnostics;
using AiDotNet.Preprocessing.FeatureSelection.Density;
using AiDotNet.Preprocessing.FeatureSelection.Embedded;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNet.Tests.UnitTests.Performance;

public class BaseClassWave83HotpathTests
{
    private readonly ITestOutputHelper _output;

    public BaseClassWave83HotpathTests(ITestOutputHelper output)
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
    public void LassoFeatureSelection_DirectCpuMatchesTapeFallback()
    {
        var (xd, yd) = MakeRegressionDouble(80, 12, 8301);
        var fastD = new LassoFeatureSelection<double>(nFeaturesToSelect: 5, alpha: 0.1, maxIterations: 100, tolerance: 1e-5);
        var outFastD = fastD.FitTransform(xd, yd);

        var tapeD = new LassoFeatureSelection<double>(nFeaturesToSelect: 5, alpha: 0.1, maxIterations: 100, tolerance: 1e-5);
        Matrix<double> outTapeD;
        using (new GradientTape<double>())
        {
            outTapeD = tapeD.FitTransform(xd, yd);
        }

        Assert.Equal(tapeD.SelectedIndices, fastD.SelectedIndices);
        AssertVectorClose(tapeD.Coefficients, fastD.Coefficients, 1e-9);
        AssertMatrixClose(outTapeD, outFastD, 1e-12);

        var (xf, yf) = MakeRegressionFloat(80, 12, 8302);
        var fastF = new LassoFeatureSelection<float>(nFeaturesToSelect: 5, alpha: 0.1, maxIterations: 100, tolerance: 1e-5);
        var outFastF = fastF.FitTransform(xf, yf);

        var tapeF = new LassoFeatureSelection<float>(nFeaturesToSelect: 5, alpha: 0.1, maxIterations: 100, tolerance: 1e-5);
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
    public void ElasticNetFeatureSelection_DirectCpuMatchesTapeFallback()
    {
        var (xd, yd) = MakeRegressionDouble(80, 12, 8303);
        var fastD = new ElasticNetFeatureSelection<double>(nFeaturesToSelect: 5, alpha: 0.1, l1Ratio: 0.5, maxIterations: 100, tolerance: 1e-5);
        var outFastD = fastD.FitTransform(xd, yd);

        var tapeD = new ElasticNetFeatureSelection<double>(nFeaturesToSelect: 5, alpha: 0.1, l1Ratio: 0.5, maxIterations: 100, tolerance: 1e-5);
        Matrix<double> outTapeD;
        using (new GradientTape<double>())
        {
            outTapeD = tapeD.FitTransform(xd, yd);
        }

        Assert.Equal(tapeD.SelectedIndices, fastD.SelectedIndices);
        AssertVectorClose(tapeD.Coefficients, fastD.Coefficients, 1e-9);
        AssertMatrixClose(outTapeD, outFastD, 1e-12);

        var (xf, yf) = MakeRegressionFloat(80, 12, 8304);
        var fastF = new ElasticNetFeatureSelection<float>(nFeaturesToSelect: 5, alpha: 0.1, l1Ratio: 0.5, maxIterations: 100, tolerance: 1e-5);
        var outFastF = fastF.FitTransform(xf, yf);

        var tapeF = new ElasticNetFeatureSelection<float>(nFeaturesToSelect: 5, alpha: 0.1, l1Ratio: 0.5, maxIterations: 100, tolerance: 1e-5);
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
    public void BorutaSelector_DirectCpuMatchesTapeFallback()
    {
        var (xd, yd) = MakeClassificationDouble(60, 10, 3, 8305);
        var fastD = new BorutaSelector<double>(nIterations: 5, nTrees: 6, randomState: 8305);
        var outFastD = fastD.FitTransform(xd, yd);

        var tapeD = new BorutaSelector<double>(nIterations: 5, nTrees: 6, randomState: 8305);
        Matrix<double> outTapeD;
        using (new GradientTape<double>())
        {
            outTapeD = tapeD.FitTransform(xd, yd);
        }

        Assert.Equal(tapeD.SelectedIndices, fastD.SelectedIndices);
        Assert.Equal(tapeD.ConfirmedFeatures, fastD.ConfirmedFeatures);
        Assert.Equal(tapeD.TentativeFeatures, fastD.TentativeFeatures);
        AssertVectorClose(tapeD.FeatureImportances, fastD.FeatureImportances, 1e-9);
        AssertMatrixClose(outTapeD, outFastD, 1e-12);

        var (xf, yf) = MakeClassificationFloat(60, 10, 3, 8306);
        var fastF = new BorutaSelector<float>(nIterations: 5, nTrees: 6, randomState: 8306);
        var outFastF = fastF.FitTransform(xf, yf);

        var tapeF = new BorutaSelector<float>(nIterations: 5, nTrees: 6, randomState: 8306);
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
    public void TreeBasedImportance_DirectCpuMatchesTapeFallback()
    {
        var (xd, yd) = MakeClassificationDouble(90, 12, 3, 8307);
        var fastD = new TreeBasedImportance<double>(nFeaturesToSelect: 5, nTrees: 8, maxDepth: 4, minSamplesPerLeaf: 5, randomState: 8307);
        var outFastD = fastD.FitTransform(xd, yd);

        var tapeD = new TreeBasedImportance<double>(nFeaturesToSelect: 5, nTrees: 8, maxDepth: 4, minSamplesPerLeaf: 5, randomState: 8307);
        Matrix<double> outTapeD;
        using (new GradientTape<double>())
        {
            outTapeD = tapeD.FitTransform(xd, yd);
        }

        Assert.Equal(tapeD.SelectedIndices, fastD.SelectedIndices);
        AssertVectorClose(tapeD.Importances, fastD.Importances, 1e-9);
        AssertVectorClose(tapeD.ImportanceStds, fastD.ImportanceStds, 1e-9);
        AssertMatrixClose(outTapeD, outFastD, 1e-12);

        var (xf, yf) = MakeClassificationFloat(90, 12, 3, 8308);
        var fastF = new TreeBasedImportance<float>(nFeaturesToSelect: 5, nTrees: 8, maxDepth: 4, minSamplesPerLeaf: 5, randomState: 8308);
        var outFastF = fastF.FitTransform(xf, yf);

        var tapeF = new TreeBasedImportance<float>(nFeaturesToSelect: 5, nTrees: 8, maxDepth: 4, minSamplesPerLeaf: 5, randomState: 8308);
        Matrix<float> outTapeF;
        using (new GradientTape<float>())
        {
            outTapeF = tapeF.FitTransform(xf, yf);
        }

        Assert.Equal(tapeF.SelectedIndices, fastF.SelectedIndices);
        AssertVectorClose(tapeF.Importances, fastF.Importances, 1e-3f);
        AssertVectorClose(tapeF.ImportanceStds, fastF.ImportanceStds, 1e-3f);
        AssertMatrixClose(outTapeF, outFastF, 1e-6f);
    }

    [Fact]
    public void KDESelector_DirectCpuMatchesTapeFallback()
    {
        var (xd, yd) = MakeClassificationDouble(100, 14, 4, 8309);
        var fastD = new KDESelector<double>(nFeaturesToSelect: 5, bandwidth: 0.5);
        var outFastD = fastD.FitTransform(xd, yd);

        var tapeD = new KDESelector<double>(nFeaturesToSelect: 5, bandwidth: 0.5);
        Matrix<double> outTapeD;
        using (new GradientTape<double>())
        {
            outTapeD = tapeD.FitTransform(xd, yd);
        }

        Assert.Equal(tapeD.SelectedIndices, fastD.SelectedIndices);
        AssertVectorClose(tapeD.SeparationScores, fastD.SeparationScores, 1e-9);
        AssertMatrixClose(outTapeD, outFastD, 1e-12);

        var (xf, yf) = MakeClassificationFloat(100, 14, 4, 8310);
        var fastF = new KDESelector<float>(nFeaturesToSelect: 5, bandwidth: 0.5);
        var outFastF = fastF.FitTransform(xf, yf);

        var tapeF = new KDESelector<float>(nFeaturesToSelect: 5, bandwidth: 0.5);
        Matrix<float> outTapeF;
        using (new GradientTape<float>())
        {
            outTapeF = tapeF.FitTransform(xf, yf);
        }

        Assert.Equal(tapeF.SelectedIndices, fastF.SelectedIndices);
        AssertVectorClose(tapeF.SeparationScores, fastF.SeparationScores, 1e-3f);
        AssertMatrixClose(outTapeF, outFastF, 1e-6f);
    }

    [Fact]
    public void LocalDensitySelector_DirectCpuMatchesTapeFallback()
    {
        var (xd, yd) = MakeClassificationDouble(100, 14, 4, 8311);
        var fastD = new LocalDensitySelector<double>(nFeaturesToSelect: 5, nNeighbors: 5);
        var outFastD = fastD.FitTransform(xd, yd);

        var tapeD = new LocalDensitySelector<double>(nFeaturesToSelect: 5, nNeighbors: 5);
        Matrix<double> outTapeD;
        using (new GradientTape<double>())
        {
            outTapeD = tapeD.FitTransform(xd, yd);
        }

        Assert.Equal(tapeD.SelectedIndices, fastD.SelectedIndices);
        AssertVectorClose(tapeD.DensityScores, fastD.DensityScores, 1e-9);
        AssertMatrixClose(outTapeD, outFastD, 1e-12);

        var (xf, yf) = MakeClassificationFloat(100, 14, 4, 8312);
        var fastF = new LocalDensitySelector<float>(nFeaturesToSelect: 5, nNeighbors: 5);
        var outFastF = fastF.FitTransform(xf, yf);

        var tapeF = new LocalDensitySelector<float>(nFeaturesToSelect: 5, nNeighbors: 5);
        Matrix<float> outTapeF;
        using (new GradientTape<float>())
        {
            outTapeF = tapeF.FitTransform(xf, yf);
        }

        Assert.Equal(tapeF.SelectedIndices, fastF.SelectedIndices);
        AssertVectorClose(tapeF.DensityScores, fastF.DensityScores, 1e-3f);
        AssertMatrixClose(outTapeF, outFastF, 1e-6f);
    }

    [Fact]
    public void Wave83_Benchmarks_RawStopwatchAndGcAllocations()
    {
        var (xCd, yCd) = MakeRegressionDouble(150, 20, 8391);
        var (xBoruta, yBoruta) = MakeClassificationDouble(80, 12, 3, 8392);
        var (xTree, yTree) = MakeClassificationDouble(120, 16, 4, 8393);
        var (xDens, yDens) = MakeClassificationDouble(200, 24, 4, 8394);

        RunBench("EmbeddedLassoFeatureSel.FitTransform", () =>
        {
            var s = new LassoFeatureSelection<double>(nFeaturesToSelect: 6, alpha: 0.1, maxIterations: 80, tolerance: 1e-4);
            return s.FitTransform(xCd, yCd);
        });

        RunBench("EmbeddedElasticNetFeatureSel.FitTransform", () =>
        {
            var s = new ElasticNetFeatureSelection<double>(nFeaturesToSelect: 6, alpha: 0.1, l1Ratio: 0.5, maxIterations: 80, tolerance: 1e-4);
            return s.FitTransform(xCd, yCd);
        });

        RunBench("EmbeddedBorutaSelector.FitTransform", () =>
        {
            var s = new BorutaSelector<double>(nIterations: 5, nTrees: 6, randomState: 8399);
            return s.FitTransform(xBoruta, yBoruta);
        });

        RunBench("EmbeddedTreeBasedImp.FitTransform", () =>
        {
            var s = new TreeBasedImportance<double>(nFeaturesToSelect: 6, nTrees: 12, maxDepth: 4, minSamplesPerLeaf: 5, randomState: 8398);
            return s.FitTransform(xTree, yTree);
        });

        RunBench("DensityKDESelector.FitTransform", () =>
        {
            var s = new KDESelector<double>(nFeaturesToSelect: 8, bandwidth: 0.5);
            return s.FitTransform(xDens, yDens);
        });

        RunBench("DensityLocalDensitySelector.FitTransform", () =>
        {
            var s = new LocalDensitySelector<double>(nFeaturesToSelect: 8, nNeighbors: 5);
            return s.FitTransform(xDens, yDens);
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
