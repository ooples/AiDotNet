using System.Diagnostics;
using AiDotNet.Preprocessing.FeatureSelection.Bayesian;
using AiDotNet.Preprocessing.FeatureSelection.Causal;
using AiDotNet.Preprocessing.FeatureSelection.Clustering;
using AiDotNet.Preprocessing.FeatureSelection.Metaheuristic;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNet.Tests.UnitTests.Performance;

public class BaseClassWave67HotpathTests
{
    private readonly ITestOutputHelper _output;

    public BaseClassWave67HotpathTests(ITestOutputHelper output)
    {
        _output = output;
    }

    private static (Matrix<double> X, Vector<double> y) CreateDataDouble(int n, int p, int seed = 42, bool binaryTarget = false)
    {
        var rng = new Random(seed);
        var x = new Matrix<double>(n, p);
        var y = new Vector<double>(n);
        for (int r = 0; r < n; r++)
        {
            double signal = 0.0;
            for (int c = 0; c < p; c++)
            {
                double val = rng.NextDouble() * 2.0 - 1.0;
                x[r, c] = val;
                if (c < 4)
                    signal += (4 - c) * 0.7 * val;
            }
            double raw = signal + 0.1 * (rng.NextDouble() - 0.5);
            y[r] = binaryTarget ? (raw > 0.0 ? 1.0 : 0.0) : raw;
        }
        return (x, y);
    }

    private static (Matrix<float> X, Vector<float> y) CreateDataFloat(int n, int p, int seed = 42, bool binaryTarget = false)
    {
        var (xd, yd) = CreateDataDouble(n, p, seed, binaryTarget);
        var xf = new Matrix<float>(n, p);
        var yf = new Vector<float>(n);
        for (int r = 0; r < n; r++)
        {
            yf[r] = (float)yd[r];
            for (int c = 0; c < p; c++)
                xf[r, c] = (float)xd[r, c];
        }
        return (xf, yf);
    }

    private static void AssertMatrixEqual(Matrix<double> expected, Matrix<double> actual, double tol)
    {
        Assert.Equal(expected.Rows, actual.Rows);
        Assert.Equal(expected.Columns, actual.Columns);
        for (int r = 0; r < expected.Rows; r++)
            for (int c = 0; c < expected.Columns; c++)
                Assert.True(Math.Abs(expected[r, c] - actual[r, c]) <= tol,
                    $"Matrix mismatch at ({r},{c}): expected={expected[r, c]}, actual={actual[r, c]}");
    }

    private static void AssertVectorEqual(Vector<double>? expected, Vector<double>? actual, double tol)
    {
        Assert.NotNull(expected);
        Assert.NotNull(actual);
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
            Assert.True(Math.Abs(expected[i] - actual[i]) <= tol,
                $"Vector mismatch at {i}: expected={expected[i]}, actual={actual[i]}");
    }

    [Fact]
    public void FireflyAlgorithm_Parity_And_TapeFallback()
    {
        var (x, y) = CreateDataDouble(80, 16, 301);
        var fast = new FireflyAlgorithm<double>(nFeaturesToSelect: 5, populationSize: 10, maxIterations: 10, randomState: 77);
        var fastOut = fast.FitTransform(x, y);

        var tapeSel = new FireflyAlgorithm<double>(nFeaturesToSelect: 5, populationSize: 10, maxIterations: 10, randomState: 77);
        Matrix<double> tapeOut;
        using (new GradientTape<double>())
        {
            tapeOut = tapeSel.FitTransform(x, y);
        }

        Assert.Equal(tapeSel.SelectedIndices, fast.SelectedIndices);
        AssertVectorEqual(tapeSel.FeatureScores, fast.FeatureScores, 1e-8);
        AssertMatrixEqual(tapeOut, fastOut, 1e-12);

        var (xf, yf) = CreateDataFloat(60, 12, 302);
        var fastF = new FireflyAlgorithm<float>(nFeaturesToSelect: 4, populationSize: 8, maxIterations: 6, randomState: 77);
        var outF = fastF.FitTransform(xf, yf);
        Assert.Equal(60, outF.Rows);
        Assert.Equal(4, outF.Columns);
    }

    [Fact]
    public void WhaleOptimization_Parity_And_TapeFallback()
    {
        var (x, y) = CreateDataDouble(80, 16, 303);
        var fast = new WhaleOptimization<double>(nFeaturesToSelect: 5, populationSize: 12, maxIterations: 12, randomState: 77);
        var fastOut = fast.FitTransform(x, y);

        var tapeSel = new WhaleOptimization<double>(nFeaturesToSelect: 5, populationSize: 12, maxIterations: 12, randomState: 77);
        Matrix<double> tapeOut;
        using (new GradientTape<double>())
        {
            tapeOut = tapeSel.FitTransform(x, y);
        }

        Assert.Equal(tapeSel.SelectedIndices, fast.SelectedIndices);
        AssertVectorEqual(tapeSel.FeatureScores, fast.FeatureScores, 1e-8);
        AssertMatrixEqual(tapeOut, fastOut, 1e-12);

        var (xf, yf) = CreateDataFloat(60, 12, 304);
        var fastF = new WhaleOptimization<float>(nFeaturesToSelect: 4, populationSize: 10, maxIterations: 8, randomState: 77);
        var outF = fastF.FitTransform(xf, yf);
        Assert.Equal(60, outF.Rows);
        Assert.Equal(4, outF.Columns);
    }

    [Fact]
    public void SpikeAndSlabSelector_Parity_And_TapeFallback()
    {
        var (x, y) = CreateDataDouble(120, 24, 305);
        var fast = new SpikeAndSlabSelector<double>(nFeaturesToSelect: 6);
        var fastOut = fast.FitTransform(x, y);

        var tapeSel = new SpikeAndSlabSelector<double>(nFeaturesToSelect: 6);
        Matrix<double> tapeOut;
        using (new GradientTape<double>())
        {
            tapeOut = tapeSel.FitTransform(x, y);
        }

        Assert.Equal(tapeSel.SelectedIndices, fast.SelectedIndices);
        AssertVectorEqual(tapeSel.InclusionProbabilities, fast.InclusionProbabilities, 1e-8);
        AssertMatrixEqual(tapeOut, fastOut, 1e-12);

        var (xf, yf) = CreateDataFloat(80, 16, 306);
        var fastF = new SpikeAndSlabSelector<float>(nFeaturesToSelect: 5);
        var outF = fastF.FitTransform(xf, yf);
        Assert.Equal(80, outF.Rows);
        Assert.Equal(5, outF.Columns);
    }

    [Fact]
    public void BayesianFeatureSelector_Parity_And_TapeFallback()
    {
        var (x, y) = CreateDataDouble(120, 24, 307, binaryTarget: true);
        var fast = new BayesianFeatureSelector<double>(nFeaturesToSelect: 6, priorProbability: 0.5, threshold: 0.5);
        var fastOut = fast.FitTransform(x, y);

        var tapeSel = new BayesianFeatureSelector<double>(nFeaturesToSelect: 6, priorProbability: 0.5, threshold: 0.5);
        Matrix<double> tapeOut;
        using (new GradientTape<double>())
        {
            tapeOut = tapeSel.FitTransform(x, y);
        }

        Assert.Equal(tapeSel.SelectedIndices, fast.SelectedIndices);
        AssertVectorEqual(tapeSel.PosteriorProbabilities, fast.PosteriorProbabilities, 1e-8);
        AssertMatrixEqual(tapeOut, fastOut, 1e-12);

        var (xf, yf) = CreateDataFloat(80, 16, 308, binaryTarget: true);
        var fastF = new BayesianFeatureSelector<float>(nFeaturesToSelect: 5, priorProbability: 0.5, threshold: 0.5);
        var outF = fastF.FitTransform(xf, yf);
        Assert.Equal(80, outF.Rows);
        Assert.InRange(outF.Columns, 0, 5);
    }

    [Fact]
    public void HierarchicalFS_Parity_And_TapeFallback()
    {
        var (x, _) = CreateDataDouble(100, 24, 309);
        foreach (string linkage in new[] { "average", "single", "complete" })
        {
            var fast = new HierarchicalFS<double>(nFeaturesToSelect: 6, linkage: linkage);
            var fastOut = fast.FitTransform(x);

            var tapeSel = new HierarchicalFS<double>(nFeaturesToSelect: 6, linkage: linkage);
            Matrix<double> tapeOut;
            using (new GradientTape<double>())
            {
                tapeOut = tapeSel.FitTransform(x);
            }

            Assert.Equal(tapeSel.SelectedIndices, fast.SelectedIndices);
            AssertVectorEqual(tapeSel.FeatureScores, fast.FeatureScores, 1e-8);
            AssertMatrixEqual(tapeOut, fastOut, 1e-12);
        }

        var (xf, _) = CreateDataFloat(80, 16, 310);
        var fastF = new HierarchicalFS<float>(nFeaturesToSelect: 5, linkage: "average");
        var outF = fastF.FitTransform(xf);
        Assert.Equal(80, outF.Rows);
        Assert.Equal(5, outF.Columns);
    }

    [Fact]
    public void MMPCSelector_Parity_And_TapeFallback()
    {
        var (x, y) = CreateDataDouble(120, 24, 311);
        var fast = new MMPCSelector<double>(nFeaturesToSelect: 6, minAssociationThreshold: 0.05);
        var fastOut = fast.FitTransform(x, y);

        var tapeSel = new MMPCSelector<double>(nFeaturesToSelect: 6, minAssociationThreshold: 0.05);
        Matrix<double> tapeOut;
        using (new GradientTape<double>())
        {
            tapeOut = tapeSel.FitTransform(x, y);
        }

        Assert.Equal(tapeSel.SelectedIndices, fast.SelectedIndices);
        AssertVectorEqual(tapeSel.AssociationScores, fast.AssociationScores, 1e-8);
        AssertMatrixEqual(tapeOut, fastOut, 1e-12);

        var (xf, yf) = CreateDataFloat(80, 16, 312);
        var fastF = new MMPCSelector<float>(nFeaturesToSelect: 5, minAssociationThreshold: 0.05);
        var outF = fastF.FitTransform(xf, yf);
        Assert.Equal(80, outF.Rows);
        Assert.Equal(5, outF.Columns);
    }

    private void Bench(string name, Action action)
    {
        for (int w = 0; w < 2; w++)
            action();

        const int runs = 7;
        double[] times = new double[runs];
        long[] allocs = new long[runs];
        for (int i = 0; i < runs; i++)
        {
#if NETCOREAPP3_0_OR_GREATER
            long a0 = GC.GetAllocatedBytesForCurrentThread();
#else
            long a0 = 0L;
#endif
            long t0 = Stopwatch.GetTimestamp();
            action();
            long t1 = Stopwatch.GetTimestamp();
#if NETCOREAPP3_0_OR_GREATER
            long a1 = GC.GetAllocatedBytesForCurrentThread();
#else
            long a1 = 0L;
#endif
            times[i] = (t1 - t0) * 1000.0 / Stopwatch.Frequency;
            allocs[i] = a1 - a0;
        }
        Array.Sort(times);
        Array.Sort(allocs);
        _output.WriteLine($"WAVE67_BENCH|{name}|{times[runs / 2]:F4}|{allocs[runs / 2]}");
    }

    [Fact]
    public void Wave67_Benchmarks_Report()
    {
        var (x24, y24) = CreateDataDouble(100, 24, 670);
        var (x200, y200) = CreateDataDouble(256, 64, 671);
        var (xBin, yBin) = CreateDataDouble(256, 64, 672, binaryTarget: true);
        var (xClust, _) = CreateDataDouble(128, 48, 673);

        Bench("MetaheuristicFireflyAlgorithm.FitTransform", () =>
        {
            var sel = new FireflyAlgorithm<double>(nFeaturesToSelect: 6, populationSize: 16, maxIterations: 15, randomState: 42);
            _ = sel.FitTransform(x24, y24);
        });

        Bench("MetaheuristicWhaleOptimization.FitTransform", () =>
        {
            var sel = new WhaleOptimization<double>(nFeaturesToSelect: 6, populationSize: 20, maxIterations: 25, randomState: 42);
            _ = sel.FitTransform(x24, y24);
        });

        Bench("BayesianSpikeAndSlabSelector.FitTransform", () =>
        {
            var sel = new SpikeAndSlabSelector<double>(nFeaturesToSelect: 10);
            _ = sel.FitTransform(x200, y200);
        });

        Bench("BayesianFeatureSelector.FitTransform", () =>
        {
            var sel = new BayesianFeatureSelector<double>(nFeaturesToSelect: 10, priorProbability: 0.5, threshold: 0.5);
            _ = sel.FitTransform(xBin, yBin);
        });

        Bench("ClusteringHierarchicalFS.FitTransform", () =>
        {
            var sel = new HierarchicalFS<double>(nFeaturesToSelect: 8, linkage: "average");
            _ = sel.FitTransform(xClust);
        });

        Bench("CausalMMPCSelector.FitTransform", () =>
        {
            var sel = new MMPCSelector<double>(nFeaturesToSelect: 10, minAssociationThreshold: 0.05);
            _ = sel.FitTransform(x200, y200);
        });
    }
}
