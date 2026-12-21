using System.Diagnostics;
using AiDotNet.Preprocessing.FeatureSelection.Bandit;
using AiDotNet.Preprocessing.FeatureSelection.Complexity;
using AiDotNet.Preprocessing.FeatureSelection.Embedded;
using AiDotNet.Preprocessing.FeatureSelection.Genetic;
using AiDotNet.Preprocessing.FeatureSelection.Metaheuristic;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using Xunit.Abstractions;
using BioBorutaDouble = AiDotNet.Preprocessing.FeatureSelection.Bioinformatics.Boruta<double>;
using BioBorutaFloat = AiDotNet.Preprocessing.FeatureSelection.Bioinformatics.Boruta<float>;

namespace AiDotNet.Tests.UnitTests.Performance;

public class BaseClassWave70HotpathTests
{
    private readonly ITestOutputHelper _output;

    public BaseClassWave70HotpathTests(ITestOutputHelper output)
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
    public void SalpSwarm_Parity_And_TapeFallback()
    {
        var (x, y) = CreateDataDouble(80, 16, 601);
        var fast = new SalpSwarm<double>(nFeaturesToSelect: 5, populationSize: 12, nIterations: 15, randomState: 77);
        var fastOut = fast.FitTransform(x, y);

        var tapeSel = new SalpSwarm<double>(nFeaturesToSelect: 5, populationSize: 12, nIterations: 15, randomState: 77);
        Matrix<double> tapeOut;
        using (new GradientTape<double>())
        {
            tapeOut = tapeSel.FitTransform(x, y);
        }

        Assert.Equal(tapeSel.SelectedIndices, fast.SelectedIndices);
        AssertVectorEqual(tapeSel.FeatureScores, fast.FeatureScores, 1e-8);
        AssertMatrixEqual(tapeOut, fastOut, 1e-12);

        var (xf, yf) = CreateDataFloat(60, 12, 602);
        var fastF = new SalpSwarm<float>(nFeaturesToSelect: 4, populationSize: 10, nIterations: 10, randomState: 77);
        var outF = fastF.FitTransform(xf, yf);
        var tapeF = new SalpSwarm<float>(nFeaturesToSelect: 4, populationSize: 10, nIterations: 10, randomState: 77);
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
    public void AntColonySelector_Parity_And_TapeFallback()
    {
        var (x, y) = CreateDataDouble(80, 16, 603);
        var fast = new AntColonySelector<double>(nFeaturesToSelect: 5, nAnts: 10, nIterations: 12, randomState: 77);
        var fastOut = fast.FitTransform(x, y);

        var tapeSel = new AntColonySelector<double>(nFeaturesToSelect: 5, nAnts: 10, nIterations: 12, randomState: 77);
        Matrix<double> tapeOut;
        using (new GradientTape<double>())
        {
            tapeOut = tapeSel.FitTransform(x, y);
        }

        Assert.Equal(tapeSel.SelectedIndices, fast.SelectedIndices);
        AssertVectorEqual(tapeSel.Pheromones, fast.Pheromones, 1e-6);
        AssertMatrixEqual(tapeOut, fastOut, 1e-12);

        var (xf, yf) = CreateDataFloat(60, 12, 604);
        var fastF = new AntColonySelector<float>(nFeaturesToSelect: 4, nAnts: 8, nIterations: 8, randomState: 77);
        var outF = fastF.FitTransform(xf, yf);
        var tapeF = new AntColonySelector<float>(nFeaturesToSelect: 4, nAnts: 8, nIterations: 8, randomState: 77);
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
    public void ThompsonSamplingSelector_Parity_And_TapeFallback()
    {
        var (x, y) = CreateDataDouble(100, 16, 605);
        var fast = new ThompsonSamplingSelector<double>(nFeaturesToSelect: 5, nIterations: 50, randomState: 77);
        var fastOut = fast.FitTransform(x, y);

        var tapeSel = new ThompsonSamplingSelector<double>(nFeaturesToSelect: 5, nIterations: 50, randomState: 77);
        Matrix<double> tapeOut;
        using (new GradientTape<double>())
        {
            tapeOut = tapeSel.FitTransform(x, y);
        }

        Assert.Equal(tapeSel.SelectedIndices, fast.SelectedIndices);
        Assert.NotNull(tapeSel.PosteriorMeans);
        Assert.NotNull(fast.PosteriorMeans);
        for (int i = 0; i < tapeSel.PosteriorMeans.Length; i++)
            Assert.True(Math.Abs(tapeSel.PosteriorMeans[i] - fast.PosteriorMeans[i]) <= 1e-12);
        AssertMatrixEqual(tapeOut, fastOut, 1e-12);

        var (xf, yf) = CreateDataFloat(80, 12, 606);
        var fastF = new ThompsonSamplingSelector<float>(nFeaturesToSelect: 4, nIterations: 30, randomState: 77);
        var outF = fastF.FitTransform(xf, yf);
        var tapeF = new ThompsonSamplingSelector<float>(nFeaturesToSelect: 4, nIterations: 30, randomState: 77);
        Matrix<float> tapeOutF;
        using (new GradientTape<float>())
        {
            tapeOutF = tapeF.FitTransform(xf, yf);
        }

        Assert.Equal(tapeF.SelectedIndices, fastF.SelectedIndices);
        Assert.NotNull(tapeF.PosteriorMeans);
        Assert.NotNull(fastF.PosteriorMeans);
        Assert.Equal(tapeF.PosteriorMeans.Length, fastF.PosteriorMeans.Length);
        for (int i = 0; i < tapeF.PosteriorMeans.Length; i++)
            Assert.True(Math.Abs(tapeF.PosteriorMeans[i] - fastF.PosteriorMeans[i]) <= 1e-5f);
        AssertMatrixEqual(tapeOutF, outF, 1e-6f);
        AssertSelectedColumnsEqual(xf, fastF.SelectedIndices, outF);
    }

    [Fact]
    public void GradientBoostingImportance_Parity_And_TapeFallback()
    {
        var (x, y) = CreateDataDouble(80, 14, 607);
        var fast = new GradientBoostingImportance<double>(nFeaturesToSelect: 5, nEstimators: 15, maxDepth: 3, learningRate: 0.1, randomState: 77);
        var fastOut = fast.FitTransform(x, y);

        var tapeSel = new GradientBoostingImportance<double>(nFeaturesToSelect: 5, nEstimators: 15, maxDepth: 3, learningRate: 0.1, randomState: 77);
        Matrix<double> tapeOut;
        using (new GradientTape<double>())
        {
            tapeOut = tapeSel.FitTransform(x, y);
        }

        Assert.Equal(tapeSel.SelectedIndices, fast.SelectedIndices);
        AssertVectorEqual(tapeSel.Importances, fast.Importances, 1e-7);
        AssertMatrixEqual(tapeOut, fastOut, 1e-12);

        var (xf, yf) = CreateDataFloat(60, 10, 608);
        var fastF = new GradientBoostingImportance<float>(nFeaturesToSelect: 4, nEstimators: 10, maxDepth: 3, randomState: 77);
        var outF = fastF.FitTransform(xf, yf);
        var tapeF = new GradientBoostingImportance<float>(nFeaturesToSelect: 4, nEstimators: 10, maxDepth: 3, randomState: 77);
        Matrix<float> tapeOutF;
        using (new GradientTape<float>())
        {
            tapeOutF = tapeF.FitTransform(xf, yf);
        }

        Assert.Equal(tapeF.SelectedIndices, fastF.SelectedIndices);
        AssertVectorEqual(tapeF.Importances, fastF.Importances, 1e-4f);
        AssertMatrixEqual(tapeOutF, outF, 1e-6f);
        AssertSelectedColumnsEqual(xf, fastF.SelectedIndices, outF);
    }

    [Fact]
    public void LyapunovSelector_Parity_And_TapeFallback()
    {
        var (x, _) = CreateDataDouble(80, 12, 609);
        var fast = new LyapunovSelector<double>(nFeaturesToSelect: 5, embeddingDimension: 3, delay: 1);
        var fastOut = fast.FitTransform(x);

        var tapeSel = new LyapunovSelector<double>(nFeaturesToSelect: 5, embeddingDimension: 3, delay: 1);
        Matrix<double> tapeOut;
        using (new GradientTape<double>())
        {
            tapeOut = tapeSel.FitTransform(x);
        }

        Assert.Equal(tapeSel.SelectedIndices, fast.SelectedIndices);
        AssertVectorEqual(tapeSel.LyapunovValues, fast.LyapunovValues, 1e-8);
        AssertMatrixEqual(tapeOut, fastOut, 1e-12);

        var (xf, _) = CreateDataFloat(60, 10, 610);
        var fastF = new LyapunovSelector<float>(nFeaturesToSelect: 4, embeddingDimension: 3, delay: 1);
        var outF = fastF.FitTransform(xf);
        var tapeF = new LyapunovSelector<float>(nFeaturesToSelect: 4, embeddingDimension: 3, delay: 1);
        Matrix<float> tapeOutF;
        using (new GradientTape<float>())
        {
            tapeOutF = tapeF.FitTransform(xf);
        }

        Assert.Equal(tapeF.SelectedIndices, fastF.SelectedIndices);
        AssertVectorEqual(tapeF.LyapunovValues, fastF.LyapunovValues, 1e-4f);
        AssertMatrixEqual(tapeOutF, outF, 1e-6f);
        AssertSelectedColumnsEqual(xf, fastF.SelectedIndices, outF);
    }

    [Fact]
    public void BioinformaticsBoruta_Parity_And_TapeFallback()
    {
        var (x, y) = CreateDataDouble(80, 14, 611);
        var fast = new BioBorutaDouble(maxIterations: 15, pValue: 0.05, randomState: 77);
        var fastOut = fast.FitTransform(x, y);

        var tapeSel = new BioBorutaDouble(maxIterations: 15, pValue: 0.05, randomState: 77);
        Matrix<double> tapeOut;
        using (new GradientTape<double>())
        {
            tapeOut = tapeSel.FitTransform(x, y);
        }

        Assert.Equal(tapeSel.SelectedIndices, fast.SelectedIndices);
        Assert.Equal(tapeSel.Decisions, fast.Decisions);
        AssertVectorEqual(tapeSel.Importances, fast.Importances, 1e-8);
        AssertMatrixEqual(tapeOut, fastOut, 1e-12);

        var (xf, yf) = CreateDataFloat(60, 10, 612);
        var fastF = new BioBorutaFloat(maxIterations: 12, pValue: 0.05, randomState: 77);
        var outF = fastF.FitTransform(xf, yf);
        Assert.Equal(60, outF.Rows);
        Assert.InRange(outF.Columns, 1, 10);

        var tapeF = new BioBorutaFloat(maxIterations: 12, pValue: 0.05, randomState: 77);
        Matrix<float> tapeOutF;
        using (new GradientTape<float>())
        {
            tapeOutF = tapeF.FitTransform(xf, yf);
        }

        Assert.Equal(tapeF.SelectedIndices, fastF.SelectedIndices);
        Assert.Equal(tapeF.Decisions, fastF.Decisions);
        AssertVectorEqual(tapeF.Importances, fastF.Importances, 1e-5f);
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
        _output.WriteLine($"WAVE70_BENCH|{name}|{times[runs / 2]:F4}|{allocs[runs / 2]}");
    }

    [Fact]
    public void Wave70_Benchmarks_Report()
    {
        var (x20, y20) = CreateDataDouble(100, 20, 700);
        var (xLyap, _) = CreateDataDouble(120, 16, 701);

        Bench("MetaheuristicSalpSwarm.FitTransform", () =>
        {
            var sel = new SalpSwarm<double>(nFeaturesToSelect: 6, populationSize: 20, nIterations: 25, randomState: 42);
            _ = sel.FitTransform(x20, y20);
        });

        Bench("GeneticAntColonySelector.FitTransform", () =>
        {
            var sel = new AntColonySelector<double>(nFeaturesToSelect: 6, nAnts: 12, nIterations: 20, randomState: 42);
            _ = sel.FitTransform(x20, y20);
        });

        Bench("BanditThompsonSamplingSelector.FitTransform", () =>
        {
            var sel = new ThompsonSamplingSelector<double>(nFeaturesToSelect: 6, nIterations: 80, randomState: 42);
            _ = sel.FitTransform(x20, y20);
        });

        Bench("EmbeddedGradientBoostingImportance.FitTransform", () =>
        {
            var sel = new GradientBoostingImportance<double>(nFeaturesToSelect: 6, nEstimators: 25, maxDepth: 3, learningRate: 0.1, randomState: 42);
            _ = sel.FitTransform(x20, y20);
        });

        Bench("ComplexityLyapunovSelector.FitTransform", () =>
        {
            var sel = new LyapunovSelector<double>(nFeaturesToSelect: 6, embeddingDimension: 3, delay: 1);
            _ = sel.FitTransform(xLyap);
        });

        Bench("BioinformaticsBoruta.FitTransform", () =>
        {
            var sel = new BioBorutaDouble(maxIterations: 20, pValue: 0.05, randomState: 42);
            _ = sel.FitTransform(x20, y20);
        });
    }
}
