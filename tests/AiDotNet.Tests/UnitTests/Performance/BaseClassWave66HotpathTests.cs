using System.Diagnostics;
using AiDotNet.Preprocessing.FeatureSelection.MultiObjective;
using AiDotNet.Preprocessing.FeatureSelection.Wrapper;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNet.Tests.UnitTests.Performance;

public class BaseClassWave66HotpathTests
{
    private readonly ITestOutputHelper _output;

    public BaseClassWave66HotpathTests(ITestOutputHelper output)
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

    private static void AssertSelectedColumnsEqual(Matrix<double> input, int[]? selectedIndices, Matrix<double> output)
    {
        Assert.NotNull(selectedIndices);
        Assert.Equal(input.Rows, output.Rows);
        Assert.Equal(selectedIndices.Length, output.Columns);
        for (int r = 0; r < output.Rows; r++)
            for (int c = 0; c < output.Columns; c++)
                Assert.Equal(input[r, selectedIndices[c]], output[r, c]);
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
    public void MOEADSelector_Parity_And_TapeFallback()
    {
        var (x, y) = CreateDataDouble(80, 16, 201);
        var fast = new MOEADSelector<double>(nFeaturesToSelect: 5, populationSize: 12, nGenerations: 8, neighborhoodSize: 4);
        var fastOut = fast.FitTransform(x, y);
        Assert.NotNull(fast.SelectedIndices);
        Assert.NotNull(fast.FeatureImportances);
        Assert.Equal(5, fast.SelectedIndices.Length);
        AssertSelectedColumnsEqual(x, fast.SelectedIndices, fastOut);

        var tapeSel = new MOEADSelector<double>(nFeaturesToSelect: 5, populationSize: 10, nGenerations: 4, neighborhoodSize: 3);
        Matrix<double> tapeOut;
        using (new GradientTape<double>())
        {
            tapeOut = tapeSel.FitTransform(x, y);
        }
        Assert.NotNull(tapeSel.SelectedIndices);
        Assert.NotNull(tapeSel.FeatureImportances);
        Assert.Equal(5, tapeSel.SelectedIndices.Length);
        AssertSelectedColumnsEqual(x, tapeSel.SelectedIndices, tapeOut);

        var (xf, yf) = CreateDataFloat(60, 12, 202);
        var fastF = new MOEADSelector<float>(nFeaturesToSelect: 4, populationSize: 10, nGenerations: 5, neighborhoodSize: 3);
        var outF = fastF.FitTransform(xf, yf);
        Assert.NotNull(fastF.SelectedIndices);
        Assert.NotNull(fastF.FeatureImportances);
        Assert.Equal(4, fastF.SelectedIndices.Length);
        AssertSelectedColumnsEqual(xf, fastF.SelectedIndices, outF);

        var tapeF = new MOEADSelector<float>(nFeaturesToSelect: 4, populationSize: 10, nGenerations: 5, neighborhoodSize: 3);
        Matrix<float> tapeOutF;
        using (new GradientTape<float>())
        {
            tapeOutF = tapeF.FitTransform(xf, yf);
        }
        Assert.NotNull(tapeF.SelectedIndices);
        Assert.NotNull(tapeF.FeatureImportances);
        Assert.Equal(4, tapeF.SelectedIndices.Length);
        AssertSelectedColumnsEqual(xf, tapeF.SelectedIndices, tapeOutF);
    }

    [Fact]
    public void CuckooSearchFS_Parity_And_TapeFallback()
    {
        var (x, y) = CreateDataDouble(60, 14, 203);
        var fast = new CuckooSearchFS<double>(nFeaturesToSelect: 5, populationSize: 8, nIterations: 6, discoveryProbability: 0.25, randomState: 77);
        var fastOut = fast.FitTransform(x, y);

        var tapeSel = new CuckooSearchFS<double>(nFeaturesToSelect: 5, populationSize: 8, nIterations: 6, discoveryProbability: 0.25, randomState: 77);
        Matrix<double> tapeOut;
        using (new GradientTape<double>())
        {
            tapeOut = tapeSel.FitTransform(x, y);
        }

        Assert.Equal(tapeSel.SelectedIndices, fast.SelectedIndices);
        AssertVectorEqual(tapeSel.FeatureImportances, fast.FeatureImportances, 1e-6);
        AssertMatrixEqual(tapeOut, fastOut, 1e-12);

        var (xf, yf) = CreateDataFloat(50, 10, 204);
        var fastF = new CuckooSearchFS<float>(nFeaturesToSelect: 4, populationSize: 8, nIterations: 5, randomState: 77);
        var outF = fastF.FitTransform(xf, yf);
        var tapeF = new CuckooSearchFS<float>(nFeaturesToSelect: 4, populationSize: 8, nIterations: 5, randomState: 77);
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
    public void GreyWolfFS_Parity_And_TapeFallback()
    {
        var (x, y) = CreateDataDouble(60, 14, 205);
        var fast = new GreyWolfFS<double>(nFeaturesToSelect: 5, populationSize: 8, nIterations: 6, randomState: 77);
        var fastOut = fast.FitTransform(x, y);

        var tapeSel = new GreyWolfFS<double>(nFeaturesToSelect: 5, populationSize: 8, nIterations: 6, randomState: 77);
        Matrix<double> tapeOut;
        using (new GradientTape<double>())
        {
            tapeOut = tapeSel.FitTransform(x, y);
        }

        Assert.Equal(tapeSel.SelectedIndices, fast.SelectedIndices);
        AssertVectorEqual(tapeSel.FeatureImportances, fast.FeatureImportances, 1e-6);
        AssertMatrixEqual(tapeOut, fastOut, 1e-12);

        var (xf, yf) = CreateDataFloat(50, 10, 206);
        var fastF = new GreyWolfFS<float>(nFeaturesToSelect: 4, populationSize: 8, nIterations: 5, randomState: 77);
        var outF = fastF.FitTransform(xf, yf);
        var tapeF = new GreyWolfFS<float>(nFeaturesToSelect: 4, populationSize: 8, nIterations: 5, randomState: 77);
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
    public void GeneticAlgorithmFS_Parity_And_TapeFallback()
    {
        var (x, y) = CreateDataDouble(60, 14, 207);
        var fast = new GeneticAlgorithmFS<double>(nFeaturesToSelect: 5, populationSize: 10, nGenerations: 8, randomState: 77);
        var fastOut = fast.FitTransform(x, y);

        var tapeSel = new GeneticAlgorithmFS<double>(nFeaturesToSelect: 5, populationSize: 10, nGenerations: 8, randomState: 77);
        Matrix<double> tapeOut;
        using (new GradientTape<double>())
        {
            tapeOut = tapeSel.FitTransform(x, y);
        }

        Assert.Equal(tapeSel.SelectedIndices, fast.SelectedIndices);
        AssertVectorEqual(tapeSel.FeatureScores, fast.FeatureScores, 1e-6);
        AssertMatrixEqual(tapeOut, fastOut, 1e-12);

        var (xf, yf) = CreateDataFloat(50, 10, 208);
        var fastF = new GeneticAlgorithmFS<float>(nFeaturesToSelect: 4, populationSize: 8, nGenerations: 6, randomState: 77);
        var outF = fastF.FitTransform(xf, yf);
        var tapeF = new GeneticAlgorithmFS<float>(nFeaturesToSelect: 4, populationSize: 8, nGenerations: 6, randomState: 77);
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
    public void AntColonyFS_Parity_And_TapeFallback()
    {
        var (x, y) = CreateDataDouble(60, 14, 209);
        var fast = new AntColonyFS<double>(nFeaturesToSelect: 5, nAnts: 8, nIterations: 6, randomState: 77);
        var fastOut = fast.FitTransform(x, y);

        var tapeSel = new AntColonyFS<double>(nFeaturesToSelect: 5, nAnts: 8, nIterations: 6, randomState: 77);
        Matrix<double> tapeOut;
        using (new GradientTape<double>())
        {
            tapeOut = tapeSel.FitTransform(x, y);
        }

        Assert.Equal(tapeSel.SelectedIndices, fast.SelectedIndices);
        AssertVectorEqual(tapeSel.Pheromones, fast.Pheromones, 1e-6);
        AssertMatrixEqual(tapeOut, fastOut, 1e-12);

        var (xf, yf) = CreateDataFloat(50, 10, 210);
        var fastF = new AntColonyFS<float>(nFeaturesToSelect: 4, nAnts: 6, nIterations: 5, randomState: 77);
        var outF = fastF.FitTransform(xf, yf);
        var tapeF = new AntColonyFS<float>(nFeaturesToSelect: 4, nAnts: 6, nIterations: 5, randomState: 77);
        Matrix<float> tapeOutF;
        using (new GradientTape<float>())
        {
            tapeOutF = tapeF.FitTransform(xf, yf);
        }

        Assert.Equal(tapeF.SelectedIndices, fastF.SelectedIndices);
        AssertVectorEqual(tapeF.Pheromones, fastF.Pheromones, 1e-4f);
        AssertMatrixEqual(tapeOutF, outF, 1e-6f);
        AssertSelectedColumnsEqual(xf, fastF.SelectedIndices, outF);
    }

    [Fact]
    public void BatAlgorithmFS_Parity_And_TapeFallback()
    {
        var (x, y) = CreateDataDouble(60, 14, 211);
        var fast = new BatAlgorithmFS<double>(nFeaturesToSelect: 5, populationSize: 8, maxIterations: 6, randomState: 77);
        var fastOut = fast.FitTransform(x, y);

        var tapeSel = new BatAlgorithmFS<double>(nFeaturesToSelect: 5, populationSize: 8, maxIterations: 6, randomState: 77);
        Matrix<double> tapeOut;
        using (new GradientTape<double>())
        {
            tapeOut = tapeSel.FitTransform(x, y);
        }

        Assert.Equal(tapeSel.SelectedIndices, fast.SelectedIndices);
        AssertVectorEqual(tapeSel.FeatureImportances, fast.FeatureImportances, 1e-6);
        AssertMatrixEqual(tapeOut, fastOut, 1e-12);

        var (xf, yf) = CreateDataFloat(50, 10, 212);
        var fastF = new BatAlgorithmFS<float>(nFeaturesToSelect: 4, populationSize: 8, maxIterations: 5, randomState: 77);
        var outF = fastF.FitTransform(xf, yf);
        var tapeF = new BatAlgorithmFS<float>(nFeaturesToSelect: 4, populationSize: 8, maxIterations: 5, randomState: 77);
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
        _output.WriteLine($"WAVE66_BENCH|{name}|{times[runs / 2]:F4}|{allocs[runs / 2]}");
    }

    [Fact]
    public void Wave66_Benchmarks_Report()
    {
        var (x, y) = CreateDataDouble(80, 20, 660);

        Bench("MultiObjectiveMOEADSelector.FitTransform", () =>
        {
            var sel = new MOEADSelector<double>(nFeaturesToSelect: 6, populationSize: 16, nGenerations: 12, neighborhoodSize: 4);
            _ = sel.FitTransform(x, y);
        });

        Bench("WrapperCuckooSearchFS.FitTransform", () =>
        {
            var sel = new CuckooSearchFS<double>(nFeaturesToSelect: 6, populationSize: 12, nIterations: 10, discoveryProbability: 0.25, randomState: 42);
            _ = sel.FitTransform(x, y);
        });

        Bench("WrapperGreyWolfFS.FitTransform", () =>
        {
            var sel = new GreyWolfFS<double>(nFeaturesToSelect: 6, populationSize: 12, nIterations: 10, randomState: 42);
            _ = sel.FitTransform(x, y);
        });

        Bench("WrapperGeneticAlgorithmFS.FitTransform", () =>
        {
            var sel = new GeneticAlgorithmFS<double>(nFeaturesToSelect: 6, populationSize: 12, nGenerations: 10, randomState: 42);
            _ = sel.FitTransform(x, y);
        });

        Bench("WrapperAntColonyFS.FitTransform", () =>
        {
            var sel = new AntColonyFS<double>(nFeaturesToSelect: 6, nAnts: 10, nIterations: 10, randomState: 42);
            _ = sel.FitTransform(x, y);
        });

        Bench("WrapperBatAlgorithmFS.FitTransform", () =>
        {
            var sel = new BatAlgorithmFS<double>(nFeaturesToSelect: 6, populationSize: 12, maxIterations: 10, randomState: 42);
            _ = sel.FitTransform(x, y);
        });
    }
}
