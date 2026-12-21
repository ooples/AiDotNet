using System.Diagnostics;
using AiDotNet.Preprocessing.FeatureSelection.Metaheuristic;
using AiDotNet.Preprocessing.FeatureSelection.MultiObjective;
using AiDotNet.Preprocessing.FeatureSelection.Optimization;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNet.Tests.UnitTests.Performance;

public class BaseClassWave65HotpathTests
{
    private readonly ITestOutputHelper _output;

    public BaseClassWave65HotpathTests(ITestOutputHelper output)
    {
        _output = output;
    }

    private static (Matrix<double> X, Vector<double> y) CreateDataDouble(int n, int p, int seed = 42)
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
            y[r] = signal + 0.1 * (rng.NextDouble() - 0.5);
        }
        return (x, y);
    }

    private static (Matrix<float> X, Vector<float> y) CreateDataFloat(int n, int p, int seed = 42)
    {
        var (xd, yd) = CreateDataDouble(n, p, seed);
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
    private static void AssertMatrixEqual(Matrix<float> expected, Matrix<float> actual, float tol)
    {
        Assert.Equal(expected.Rows, actual.Rows);
        Assert.Equal(expected.Columns, actual.Columns);
        for (int r = 0; r < expected.Rows; r++)
            for (int c = 0; c < expected.Columns; c++)
                Assert.True(Math.Abs(expected[r, c] - actual[r, c]) <= tol,
                    $"Matrix mismatch at ({r},{c}): expected={expected[r, c]}, actual={actual[r, c]}");
    }

    private static void AssertVectorEqual(Vector<float>? expected, Vector<float>? actual, float tol)
    {
        Assert.NotNull(expected);
        Assert.NotNull(actual);
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
            Assert.True(Math.Abs(expected[i] - actual[i]) <= tol,
                $"Vector mismatch at {i}: expected={expected[i]}, actual={actual[i]}");
    }

    private static void AssertSelectedColumnsEqual(Matrix<float> input, int[]? selectedIndices, Matrix<float> output)
    {
        Assert.NotNull(selectedIndices);
        Assert.Equal(input.Rows, output.Rows);
        Assert.Equal(selectedIndices.Length, output.Columns);
        for (int r = 0; r < output.Rows; r++)
            for (int c = 0; c < output.Columns; c++)
                Assert.Equal(input[r, selectedIndices[c]], output[r, c]);
    }


    [Fact]
    public void BatAlgorithm_Parity_And_TapeFallback()
    {
        var (x, y) = CreateDataDouble(80, 16, 101);
        var fast = new BatAlgorithm<double>(nFeaturesToSelect: 5, populationSize: 12, maxIterations: 15, randomState: 77);
        var fastOut = fast.FitTransform(x, y);

        var tapeSel = new BatAlgorithm<double>(nFeaturesToSelect: 5, populationSize: 12, maxIterations: 15, randomState: 77);
        Matrix<double> tapeOut;
        using (new GradientTape<double>())
        {
            tapeOut = tapeSel.FitTransform(x, y);
        }

        Assert.Equal(tapeSel.SelectedIndices, fast.SelectedIndices);
        AssertVectorEqual(tapeSel.FeatureScores, fast.FeatureScores, 1e-8);
        AssertMatrixEqual(tapeOut, fastOut, 1e-12);

        var (xf, yf) = CreateDataFloat(60, 12, 102);
        var fastF = new BatAlgorithm<float>(nFeaturesToSelect: 4, populationSize: 10, maxIterations: 10, randomState: 77);
        var outF = fastF.FitTransform(xf, yf);
        var tapeF = new BatAlgorithm<float>(nFeaturesToSelect: 4, populationSize: 10, maxIterations: 10, randomState: 77);
        Matrix<float> tapeOutF;
        using (new GradientTape<float>())
        {
            tapeOutF = tapeF.FitTransform(xf, yf);
        }

        Assert.Equal(tapeF.SelectedIndices, fastF.SelectedIndices);
        AssertVectorEqual(tapeF.FeatureScores, fastF.FeatureScores, 1e-4f);
        AssertMatrixEqual(tapeOutF, outF, 1e-6f);
        AssertSelectedColumnsEqual(xf, fastF.SelectedIndices, outF);
    }

    [Fact]
    public void CuckooSearch_Parity_And_TapeFallback()
    {
        var (x, y) = CreateDataDouble(80, 16, 103);
        var fast = new CuckooSearch<double>(nFeaturesToSelect: 5, populationSize: 12, maxIterations: 15, discoveryRate: 0.25, randomState: 77);
        var fastOut = fast.FitTransform(x, y);

        var tapeSel = new CuckooSearch<double>(nFeaturesToSelect: 5, populationSize: 12, maxIterations: 15, discoveryRate: 0.25, randomState: 77);
        Matrix<double> tapeOut;
        using (new GradientTape<double>())
        {
            tapeOut = tapeSel.FitTransform(x, y);
        }

        Assert.Equal(tapeSel.SelectedIndices, fast.SelectedIndices);
        AssertVectorEqual(tapeSel.FeatureScores, fast.FeatureScores, 1e-8);
        AssertMatrixEqual(tapeOut, fastOut, 1e-12);

        var (xf, yf) = CreateDataFloat(60, 12, 104);
        var fastF = new CuckooSearch<float>(nFeaturesToSelect: 4, populationSize: 10, maxIterations: 10, discoveryRate: 0.25, randomState: 77);
        var outF = fastF.FitTransform(xf, yf);
        var tapeF = new CuckooSearch<float>(nFeaturesToSelect: 4, populationSize: 10, maxIterations: 10, discoveryRate: 0.25, randomState: 77);
        Matrix<float> tapeOutF;
        using (new GradientTape<float>())
        {
            tapeOutF = tapeF.FitTransform(xf, yf);
        }

        Assert.Equal(tapeF.SelectedIndices, fastF.SelectedIndices);
        AssertVectorEqual(tapeF.FeatureScores, fastF.FeatureScores, 1e-4f);
        AssertMatrixEqual(tapeOutF, outF, 1e-6f);
        AssertSelectedColumnsEqual(xf, fastF.SelectedIndices, outF);
    }

    [Fact]
    public void AntColonyOptimization_Parity_And_TapeFallback()
    {
        var (x, y) = CreateDataDouble(80, 16, 105);
        var fast = new AntColonyOptimization<double>(nFeaturesToSelect: 5, nAnts: 10, nIterations: 12, randomState: 77);
        var fastOut = fast.FitTransform(x, y);

        var tapeSel = new AntColonyOptimization<double>(nFeaturesToSelect: 5, nAnts: 10, nIterations: 12, randomState: 77);
        Matrix<double> tapeOut;
        using (new GradientTape<double>())
        {
            tapeOut = tapeSel.FitTransform(x, y);
        }

        Assert.Equal(tapeSel.SelectedIndices, fast.SelectedIndices);
        AssertVectorEqual(tapeSel.FeatureScores, fast.FeatureScores, 1e-8);
        AssertVectorEqual(tapeSel.Pheromones, fast.Pheromones, 1e-6);
        AssertMatrixEqual(tapeOut, fastOut, 1e-12);

        var (xf, yf) = CreateDataFloat(60, 12, 106);
        var fastF = new AntColonyOptimization<float>(nFeaturesToSelect: 4, nAnts: 8, nIterations: 8, randomState: 77);
        var outF = fastF.FitTransform(xf, yf);
        var tapeF = new AntColonyOptimization<float>(nFeaturesToSelect: 4, nAnts: 8, nIterations: 8, randomState: 77);
        Matrix<float> tapeOutF;
        using (new GradientTape<float>())
        {
            tapeOutF = tapeF.FitTransform(xf, yf);
        }

        Assert.Equal(tapeF.SelectedIndices, fastF.SelectedIndices);
        AssertVectorEqual(tapeF.FeatureScores, fastF.FeatureScores, 1e-4f);
        AssertVectorEqual(tapeF.Pheromones, fastF.Pheromones, 1e-4f);
        AssertMatrixEqual(tapeOutF, outF, 1e-6f);
        AssertSelectedColumnsEqual(xf, fastF.SelectedIndices, outF);
    }

    [Fact]
    public void TabuSearchSelector_Parity_And_TapeFallback()
    {
        var (x, y) = CreateDataDouble(80, 16, 107);
        var fast = new TabuSearchSelector<double>(nFeaturesToSelect: 5, tabuTenure: 5, nIterations: 40, randomState: 77);
        var fastOut = fast.FitTransform(x, y);

        var tapeSel = new TabuSearchSelector<double>(nFeaturesToSelect: 5, tabuTenure: 5, nIterations: 40, randomState: 77);
        Matrix<double> tapeOut;
        using (new GradientTape<double>())
        {
            tapeOut = tapeSel.FitTransform(x, y);
        }

        Assert.Equal(tapeSel.SelectedIndices, fast.SelectedIndices);
        AssertVectorEqual(tapeSel.FeatureImportances, fast.FeatureImportances, 1e-8);
        AssertMatrixEqual(tapeOut, fastOut, 1e-12);

        var (xf, yf) = CreateDataFloat(60, 12, 108);
        var fastF = new TabuSearchSelector<float>(nFeaturesToSelect: 4, tabuTenure: 4, nIterations: 25, randomState: 77);
        var outF = fastF.FitTransform(xf, yf);
        var tapeF = new TabuSearchSelector<float>(nFeaturesToSelect: 4, tabuTenure: 4, nIterations: 25, randomState: 77);
        Matrix<float> tapeOutF;
        using (new GradientTape<float>())
        {
            tapeOutF = tapeF.FitTransform(xf, yf);
        }

        Assert.Equal(tapeF.SelectedIndices, fastF.SelectedIndices);
        AssertVectorEqual(tapeF.FeatureImportances, fastF.FeatureImportances, 1e-4f);
        AssertMatrixEqual(tapeOutF, outF, 1e-6f);
        AssertSelectedColumnsEqual(xf, fastF.SelectedIndices, outF);
    }

    [Fact]
    public void NSGAIISelector_Parity_And_TapeFallback()
    {
        var (x, y) = CreateDataDouble(80, 16, 109);
        var fast = new NSGAIISelector<double>(maxFeatures: 5, populationSize: 16, nGenerations: 10);
        var fastOut = fast.FitTransform(x, y);
        Assert.NotNull(fast.SelectedIndices);
        Assert.NotNull(fast.FeatureImportances);
        Assert.InRange(fast.SelectedIndices.Length, 1, 5);
        Assert.Equal(80, fastOut.Rows);
        Assert.Equal(fast.SelectedIndices.Length, fastOut.Columns);
        for (int r = 0; r < 5; r++)
            for (int c = 0; c < fast.SelectedIndices.Length; c++)
                Assert.Equal(x[r, fast.SelectedIndices[c]], fastOut[r, c]);

        var tapeSel = new NSGAIISelector<double>(maxFeatures: 5, populationSize: 12, nGenerations: 5);
        Matrix<double> tapeOut;
        using (new GradientTape<double>())
        {
            tapeOut = tapeSel.FitTransform(x, y);
        }
        Assert.NotNull(tapeSel.SelectedIndices);
        Assert.Equal(80, tapeOut.Rows);
        Assert.Equal(tapeSel.SelectedIndices.Length, tapeOut.Columns);

        var (xf, yf) = CreateDataFloat(60, 12, 110);
        var fastF = new NSGAIISelector<float>(maxFeatures: 4, populationSize: 12, nGenerations: 6);
        var outF = fastF.FitTransform(xf, yf);
        Assert.NotNull(fastF.SelectedIndices);
        Assert.NotNull(fastF.FeatureImportances);
        Assert.Equal(12, fastF.FeatureImportances.Length);
        Assert.InRange(fastF.SelectedIndices.Length, 1, 4);
        AssertSelectedColumnsEqual(xf, fastF.SelectedIndices, outF);

        var tapeF = new NSGAIISelector<float>(maxFeatures: 4, populationSize: 12, nGenerations: 6);
        Matrix<float> tapeOutF;
        using (new GradientTape<float>())
        {
            tapeOutF = tapeF.FitTransform(xf, yf);
        }
        Assert.NotNull(tapeF.SelectedIndices);
        Assert.NotNull(tapeF.FeatureImportances);
        Assert.Equal(12, tapeF.FeatureImportances.Length);
        Assert.InRange(tapeF.SelectedIndices.Length, 1, 4);
        AssertSelectedColumnsEqual(xf, tapeF.SelectedIndices, tapeOutF);
    }

    [Fact]
    public void SPEAIISelector_Parity_And_TapeFallback()
    {
        var (x, y) = CreateDataDouble(80, 16, 111);
        var fast = new SPEAIISelector<double>(nFeaturesToSelect: 5, populationSize: 16, archiveSize: 8, nGenerations: 10);
        var fastOut = fast.FitTransform(x, y);
        Assert.NotNull(fast.SelectedIndices);
        Assert.NotNull(fast.FeatureImportances);
        Assert.InRange(fast.SelectedIndices.Length, 1, 5);
        Assert.Equal(80, fastOut.Rows);
        Assert.Equal(fast.SelectedIndices.Length, fastOut.Columns);
        for (int r = 0; r < 5; r++)
            for (int c = 0; c < fast.SelectedIndices.Length; c++)
                Assert.Equal(x[r, fast.SelectedIndices[c]], fastOut[r, c]);

        var tapeSel = new SPEAIISelector<double>(nFeaturesToSelect: 5, populationSize: 12, archiveSize: 6, nGenerations: 5);
        Matrix<double> tapeOut;
        using (new GradientTape<double>())
        {
            tapeOut = tapeSel.FitTransform(x, y);
        }
        Assert.NotNull(tapeSel.SelectedIndices);
        Assert.Equal(80, tapeOut.Rows);
        Assert.Equal(tapeSel.SelectedIndices.Length, tapeOut.Columns);

        var (xf, yf) = CreateDataFloat(60, 12, 112);
        var fastF = new SPEAIISelector<float>(nFeaturesToSelect: 4, populationSize: 12, archiveSize: 6, nGenerations: 6);
        var outF = fastF.FitTransform(xf, yf);
        Assert.NotNull(fastF.SelectedIndices);
        Assert.NotNull(fastF.FeatureImportances);
        Assert.Equal(12, fastF.FeatureImportances.Length);
        Assert.InRange(fastF.SelectedIndices.Length, 1, 4);
        AssertSelectedColumnsEqual(xf, fastF.SelectedIndices, outF);

        var tapeF = new SPEAIISelector<float>(nFeaturesToSelect: 4, populationSize: 12, archiveSize: 6, nGenerations: 6);
        Matrix<float> tapeOutF;
        using (new GradientTape<float>())
        {
            tapeOutF = tapeF.FitTransform(xf, yf);
        }
        Assert.NotNull(tapeF.SelectedIndices);
        Assert.NotNull(tapeF.FeatureImportances);
        Assert.Equal(12, tapeF.FeatureImportances.Length);
        Assert.InRange(tapeF.SelectedIndices.Length, 1, 4);
        AssertSelectedColumnsEqual(xf, tapeF.SelectedIndices, tapeOutF);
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
        _output.WriteLine($"WAVE65_BENCH|{name}|{times[runs / 2]:F4}|{allocs[runs / 2]}");
    }

    [Fact]
    public void Wave65_Benchmarks_Report()
    {
        var (x24, y24) = CreateDataDouble(100, 24, 650);
        var (x20, y20) = CreateDataDouble(100, 20, 651);

        Bench("MetaheuristicBatAlgorithm.FitTransform", () =>
        {
            var sel = new BatAlgorithm<double>(nFeaturesToSelect: 6, populationSize: 20, maxIterations: 25, randomState: 42);
            _ = sel.FitTransform(x24, y24);
        });

        Bench("MetaheuristicCuckooSearch.FitTransform", () =>
        {
            var sel = new CuckooSearch<double>(nFeaturesToSelect: 6, populationSize: 20, maxIterations: 30, discoveryRate: 0.25, randomState: 42);
            _ = sel.FitTransform(x24, y24);
        });

        Bench("MetaheuristicAntColonyOptimization.FitTransform", () =>
        {
            var sel = new AntColonyOptimization<double>(nFeaturesToSelect: 6, nAnts: 12, nIterations: 15, randomState: 42);
            _ = sel.FitTransform(x24, y24);
        });

        Bench("OptimizationTabuSearchSelector.FitTransform", () =>
        {
            var sel = new TabuSearchSelector<double>(nFeaturesToSelect: 6, tabuTenure: 6, nIterations: 60, randomState: 42);
            _ = sel.FitTransform(x24, y24);
        });

        Bench("MultiObjectiveNSGAIISelector.FitTransform", () =>
        {
            var sel = new NSGAIISelector<double>(maxFeatures: 6, populationSize: 20, nGenerations: 15);
            _ = sel.FitTransform(x20, y20);
        });

        Bench("MultiObjectiveSPEAIISelector.FitTransform", () =>
        {
            var sel = new SPEAIISelector<double>(nFeaturesToSelect: 6, populationSize: 20, archiveSize: 10, nGenerations: 15);
            _ = sel.FitTransform(x20, y20);
        });
    }
}
