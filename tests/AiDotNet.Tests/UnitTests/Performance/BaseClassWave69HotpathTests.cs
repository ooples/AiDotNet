using System.Diagnostics;
using AiDotNet.Preprocessing.FeatureSelection.Causal;
using AiDotNet.Preprocessing.FeatureSelection.Embedded;
using AiDotNet.Preprocessing.FeatureSelection.Ensemble;
using AiDotNet.Preprocessing.FeatureSelection.RoughSet;
using AiDotNet.Preprocessing.FeatureSelection.SemiSupervised;
using AiDotNet.Preprocessing.FeatureSelection.Wrapper;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNet.Tests.UnitTests.Performance;

public class BaseClassWave69HotpathTests
{
    private readonly ITestOutputHelper _output;

    public BaseClassWave69HotpathTests(ITestOutputHelper output)
    {
        _output = output;
    }

    private static (Matrix<double> X, Vector<double> y) CreateDataDouble(int n, int p, int seed = 42, bool discreteTarget = false)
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
            y[r] = discreteTarget ? (raw > 0.5 ? 2.0 : (raw < -0.5 ? 0.0 : 1.0)) : raw;
        }
        return (x, y);
    }

    private static (Matrix<float> X, Vector<float> y) CreateDataFloat(int n, int p, int seed = 42, bool discreteTarget = false)
    {
        var (xd, yd) = CreateDataDouble(n, p, seed, discreteTarget);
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
    public void ParticleSwarmFS_Parity_And_TapeFallback()
    {
        var (x, y) = CreateDataDouble(60, 14, 501);
        var fast = new ParticleSwarmFS<double>(nFeaturesToSelect: 5, nParticles: 10, nIterations: 10, randomState: 77);
        var fastOut = fast.FitTransform(x, y);

        var tapeSel = new ParticleSwarmFS<double>(nFeaturesToSelect: 5, nParticles: 10, nIterations: 10, randomState: 77);
        Matrix<double> tapeOut;
        using (new GradientTape<double>())
        {
            tapeOut = tapeSel.FitTransform(x, y);
        }

        Assert.Equal(tapeSel.SelectedIndices, fast.SelectedIndices);
        AssertVectorEqual(tapeSel.FeatureScores, fast.FeatureScores, 1e-8);
        AssertMatrixEqual(tapeOut, fastOut, 1e-12);

        var (xf, yf) = CreateDataFloat(50, 10, 502);
        var fastF = new ParticleSwarmFS<float>(nFeaturesToSelect: 4, nParticles: 8, nIterations: 8, randomState: 77);
        var outF = fastF.FitTransform(xf, yf);
        Assert.Equal(50, outF.Rows);
        Assert.Equal(4, outF.Columns);
    }

    [Fact]
    public void GES_Selector_Parity_And_TapeFallback()
    {
        var (x, y) = CreateDataDouble(100, 16, 503);
        var fast = new GES_Selector<double>(nFeaturesToSelect: 5, penaltyDiscount: 1.0);
        var fastOut = fast.FitTransform(x, y);

        var tapeSel = new GES_Selector<double>(nFeaturesToSelect: 5, penaltyDiscount: 1.0);
        Matrix<double> tapeOut;
        using (new GradientTape<double>())
        {
            tapeOut = tapeSel.FitTransform(x, y);
        }

        Assert.Equal(tapeSel.SelectedIndices, fast.SelectedIndices);
        Assert.NotNull(tapeSel.CausalScores);
        Assert.NotNull(fast.CausalScores);
        for (int i = 0; i < tapeSel.CausalScores.Length; i++)
            Assert.True(Math.Abs(tapeSel.CausalScores[i] - fast.CausalScores[i]) <= 1e-8);
        AssertMatrixEqual(tapeOut, fastOut, 1e-12);

        var (xf, yf) = CreateDataFloat(80, 12, 504);
        var fastF = new GES_Selector<float>(nFeaturesToSelect: 4, penaltyDiscount: 1.0);
        var outF = fastF.FitTransform(xf, yf);
        Assert.Equal(80, outF.Rows);
        Assert.Equal(4, outF.Columns);
    }

    [Fact]
    public void RoughSetSelector_Parity_And_TapeFallback()
    {
        var (x, y) = CreateDataDouble(80, 12, 505, discreteTarget: true);
        var fast = new RoughSetSelector<double>(maxFeatures: 5, nBins: 5);
        var fastOut = fast.FitTransform(x, y);

        var tapeSel = new RoughSetSelector<double>(maxFeatures: 5, nBins: 5);
        Matrix<double> tapeOut;
        using (new GradientTape<double>())
        {
            tapeOut = tapeSel.FitTransform(x, y);
        }

        Assert.Equal(tapeSel.SelectedIndices, fast.SelectedIndices);
        AssertVectorEqual(tapeSel.DependencyDegrees, fast.DependencyDegrees, 1e-8);
        AssertMatrixEqual(tapeOut, fastOut, 1e-12);

        var (xf, yf) = CreateDataFloat(60, 10, 506, discreteTarget: true);
        var fastF = new RoughSetSelector<float>(maxFeatures: 4, nBins: 4);
        var outF = fastF.FitTransform(xf, yf);
        Assert.Equal(60, outF.Rows);
        Assert.InRange(outF.Columns, 1, 4);
    }

    [Fact]
    public void GroupLassoSelector_Parity_And_TapeFallback()
    {
        var (x, y) = CreateDataDouble(100, 16, 507);
        int[][] groups = new[]
        {
            new[] { 0, 1 }, new[] { 2, 3 }, new[] { 4, 5 }, new[] { 6, 7 },
            new[] { 8, 9 }, new[] { 10, 11 }, new[] { 12, 13 }, new[] { 14, 15 }
        };
        var fast = new GroupLassoSelector<double>(nGroupsToSelect: 3, groups: groups, alpha: 0.1, maxIterations: 100);
        var fastOut = fast.FitTransform(x, y);

        var tapeSel = new GroupLassoSelector<double>(nGroupsToSelect: 3, groups: groups, alpha: 0.1, maxIterations: 100);
        Matrix<double> tapeOut;
        using (new GradientTape<double>())
        {
            tapeOut = tapeSel.FitTransform(x, y);
        }

        Assert.Equal(tapeSel.SelectedGroups, fast.SelectedGroups);
        Assert.Equal(tapeSel.SelectedIndices, fast.SelectedIndices);
        AssertVectorEqual(tapeSel.GroupNorms, fast.GroupNorms, 1e-7);
        AssertMatrixEqual(tapeOut, fastOut, 1e-12);

        var (xf, yf) = CreateDataFloat(80, 12, 508);
        var fastF = new GroupLassoSelector<float>(nGroupsToSelect: 4, alpha: 0.1, maxIterations: 50);
        var outF = fastF.FitTransform(xf, yf);
        Assert.Equal(80, outF.Rows);
        Assert.Equal(4, outF.Columns);
    }

    [Fact]
    public void SemiSupervisedLaplacian_Parity_And_TapeFallback()
    {
        var (x, y) = CreateDataDouble(80, 16, 509);
        var isLabeled = new bool[80];
        for (int i = 0; i < 40; i++) isLabeled[i] = true;

        var fast = new SemiSupervisedLaplacian<double>(nFeaturesToSelect: 5, nNeighbors: 5, alpha: 0.5);
        var fastOut = fast.FitTransform(x, y, isLabeled);

        var tapeSel = new SemiSupervisedLaplacian<double>(nFeaturesToSelect: 5, nNeighbors: 5, alpha: 0.5);
        Matrix<double> tapeOut;
        using (new GradientTape<double>())
        {
            tapeOut = tapeSel.FitTransform(x, y, isLabeled);
        }

        Assert.Equal(tapeSel.SelectedIndices, fast.SelectedIndices);
        AssertVectorEqual(tapeSel.FeatureScores, fast.FeatureScores, 1e-8);
        AssertMatrixEqual(tapeOut, fastOut, 1e-12);

        var (xf, yf) = CreateDataFloat(60, 12, 510);
        var labF = new bool[60];
        for (int i = 0; i < 30; i++) labF[i] = true;
        var fastF = new SemiSupervisedLaplacian<float>(nFeaturesToSelect: 4, nNeighbors: 5, alpha: 0.5);
        var outF = fastF.FitTransform(xf, yf, labF);
        Assert.Equal(60, outF.Rows);
        Assert.Equal(4, outF.Columns);
    }

    [Fact]
    public void BorutaFS_Parity_And_TapeFallback()
    {
        var (x, y) = CreateDataDouble(80, 14, 511);
        var fast = new BorutaFS<double>(nIterations: 15, percentile: 95.0, randomState: 77);
        var fastOut = fast.FitTransform(x, y);

        var tapeSel = new BorutaFS<double>(nIterations: 15, percentile: 95.0, randomState: 77);
        Matrix<double> tapeOut;
        using (new GradientTape<double>())
        {
            tapeOut = tapeSel.FitTransform(x, y);
        }

        Assert.Equal(tapeSel.SelectedIndices, fast.SelectedIndices);
        AssertVectorEqual(tapeSel.FeatureImportances, fast.FeatureImportances, 1e-8);
        AssertMatrixEqual(tapeOut, fastOut, 1e-12);

        var (xf, yf) = CreateDataFloat(60, 10, 512);
        var fastF = new BorutaFS<float>(nIterations: 10, percentile: 95.0, randomState: 77);
        var outF = fastF.FitTransform(xf, yf);
        Assert.Equal(60, outF.Rows);
        Assert.InRange(outF.Columns, 1, 10);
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
        _output.WriteLine($"WAVE69_BENCH|{name}|{times[runs / 2]:F4}|{allocs[runs / 2]}");
    }

    [Fact]
    public void Wave69_Benchmarks_Report()
    {
        var (x20, y20) = CreateDataDouble(100, 20, 690);
        var (xDisc, yDisc) = CreateDataDouble(100, 16, 691, discreteTarget: true);
        var (xSemi, ySemi) = CreateDataDouble(128, 24, 692);
        var isLabeled = new bool[128];
        for (int i = 0; i < 64; i++) isLabeled[i] = true;
        int[][] groups = Enumerable.Range(0, 10).Select(g => new[] { 2 * g, 2 * g + 1 }).ToArray();

        Bench("WrapperParticleSwarmFS.FitTransform", () =>
        {
            var sel = new ParticleSwarmFS<double>(nFeaturesToSelect: 6, nParticles: 12, nIterations: 12, randomState: 42);
            _ = sel.FitTransform(x20, y20);
        });

        Bench("CausalGESSelector.FitTransform", () =>
        {
            var sel = new GES_Selector<double>(nFeaturesToSelect: 6, penaltyDiscount: 1.0);
            _ = sel.FitTransform(x20, y20);
        });

        Bench("RoughSetSelector.FitTransform", () =>
        {
            var sel = new RoughSetSelector<double>(maxFeatures: 6, nBins: 5);
            _ = sel.FitTransform(xDisc, yDisc);
        });

        Bench("EmbeddedGroupLassoSelector.FitTransform", () =>
        {
            var sel = new GroupLassoSelector<double>(nGroupsToSelect: 4, groups: groups, alpha: 0.1, maxIterations: 80);
            _ = sel.FitTransform(x20, y20);
        });

        Bench("SemiSupervisedLaplacian.FitTransform", () =>
        {
            var sel = new SemiSupervisedLaplacian<double>(nFeaturesToSelect: 6, nNeighbors: 5, alpha: 0.5);
            _ = sel.FitTransform(xSemi, ySemi, isLabeled);
        });

        Bench("EnsembleBorutaFS.FitTransform", () =>
        {
            var sel = new BorutaFS<double>(nIterations: 20, percentile: 95.0, randomState: 42);
            _ = sel.FitTransform(x20, y20);
        });
    }
}
