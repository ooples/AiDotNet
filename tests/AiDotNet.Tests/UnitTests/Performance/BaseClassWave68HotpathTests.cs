using System.Diagnostics;
using AiDotNet.Preprocessing.FeatureSelection.Causal;
using AiDotNet.Preprocessing.FeatureSelection.Embedded;
using AiDotNet.Preprocessing.FeatureSelection.Genetic;
using AiDotNet.Preprocessing.FeatureSelection.MultiLabel;
using AiDotNet.Preprocessing.FeatureSelection.Wrapper;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNet.Tests.UnitTests.Performance;

public class BaseClassWave68HotpathTests
{
    private readonly ITestOutputHelper _output;

    public BaseClassWave68HotpathTests(ITestOutputHelper output)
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

    private static Matrix<double> CreateMultiLabelsDouble(int n, int numLabels, int seed = 99)
    {
        var rng = new Random(seed);
        var labels = new Matrix<double>(n, numLabels);
        for (int r = 0; r < n; r++)
            for (int l = 0; l < numLabels; l++)
                labels[r, l] = rng.NextDouble() > 0.5 ? 1.0 : 0.0;
        return labels;
    }

    private static Matrix<float> CreateMultiLabelsFloat(int n, int numLabels, int seed = 99)
    {
        var ld = CreateMultiLabelsDouble(n, numLabels, seed);
        var lf = new Matrix<float>(n, numLabels);
        for (int r = 0; r < n; r++)
            for (int l = 0; l < numLabels; l++)
                lf[r, l] = (float)ld[r, l];
        return lf;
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
    public void HarmonySearchFS_Parity_And_TapeFallback()
    {
        var (x, y) = CreateDataDouble(60, 14, 401);
        var fast = new HarmonySearchFS<double>(nFeaturesToSelect: 5, harmonyMemorySize: 10, nIterations: 20, randomState: 77);
        var fastOut = fast.FitTransform(x, y);

        var tapeSel = new HarmonySearchFS<double>(nFeaturesToSelect: 5, harmonyMemorySize: 10, nIterations: 20, randomState: 77);
        Matrix<double> tapeOut;
        using (new GradientTape<double>())
        {
            tapeOut = tapeSel.FitTransform(x, y);
        }

        Assert.Equal(tapeSel.SelectedIndices, fast.SelectedIndices);
        AssertVectorEqual(tapeSel.FeatureImportances, fast.FeatureImportances, 1e-6);
        AssertMatrixEqual(tapeOut, fastOut, 1e-12);

        var (xf, yf) = CreateDataFloat(50, 10, 402);
        var fastF = new HarmonySearchFS<float>(nFeaturesToSelect: 4, harmonyMemorySize: 8, nIterations: 15, randomState: 77);
        var outF = fastF.FitTransform(xf, yf);
        var tapeF = new HarmonySearchFS<float>(nFeaturesToSelect: 4, harmonyMemorySize: 8, nIterations: 15, randomState: 77);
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
    public void ParticleSwarmSelector_Parity_And_TapeFallback()
    {
        var (x, y) = CreateDataDouble(80, 16, 403);
        var fast = new ParticleSwarmSelector<double>(nFeaturesToSelect: 5, swarmSize: 12, nIterations: 15, randomState: 77);
        var fastOut = fast.FitTransform(x, y);

        var tapeSel = new ParticleSwarmSelector<double>(nFeaturesToSelect: 5, swarmSize: 12, nIterations: 15, randomState: 77);
        Matrix<double> tapeOut;
        using (new GradientTape<double>())
        {
            tapeOut = tapeSel.FitTransform(x, y);
        }

        Assert.Equal(tapeSel.SelectedIndices, fast.SelectedIndices);
        AssertVectorEqual(tapeSel.FeatureImportances, fast.FeatureImportances, 1e-6);
        AssertMatrixEqual(tapeOut, fastOut, 1e-12);

        var (xf, yf) = CreateDataFloat(60, 12, 404);
        var fastF = new ParticleSwarmSelector<float>(nFeaturesToSelect: 4, swarmSize: 10, nIterations: 10, randomState: 77);
        var outF = fastF.FitTransform(xf, yf);
        var tapeF = new ParticleSwarmSelector<float>(nFeaturesToSelect: 4, swarmSize: 10, nIterations: 10, randomState: 77);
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
    public void MarkovBlanketSelector_Parity_And_TapeFallback()
    {
        var (x, y) = CreateDataDouble(120, 16, 405);
        var fast = new MarkovBlanketSelector<double>(maxFeatures: 6, threshold: 0.01, nBins: 6);
        var fastOut = fast.FitTransform(x, y);

        var tapeSel = new MarkovBlanketSelector<double>(maxFeatures: 6, threshold: 0.01, nBins: 6);
        Matrix<double> tapeOut;
        using (new GradientTape<double>())
        {
            tapeOut = tapeSel.FitTransform(x, y);
        }

        Assert.Equal(tapeSel.SelectedIndices, fast.SelectedIndices);
        AssertVectorEqual(tapeSel.RelevanceScores, fast.RelevanceScores, 1e-8);
        AssertMatrixEqual(tapeOut, fastOut, 1e-12);

        var (xf, yf) = CreateDataFloat(80, 12, 406);
        var fastF = new MarkovBlanketSelector<float>(maxFeatures: 5, threshold: 0.01, nBins: 5);
        var outF = fastF.FitTransform(xf, yf);
        var tapeF = new MarkovBlanketSelector<float>(maxFeatures: 5, threshold: 0.01, nBins: 5);
        Matrix<float> tapeOutF;
        using (new GradientTape<float>())
        {
            tapeOutF = tapeF.FitTransform(xf, yf);
        }

        Assert.Equal(tapeF.SelectedIndices, fastF.SelectedIndices);
        AssertVectorEqual(tapeF.RelevanceScores, fastF.RelevanceScores, 1e-4f);
        AssertMatrixEqual(tapeOutF, outF, 1e-6f);
        AssertSelectedColumnsEqual(xf, fastF.SelectedIndices, outF);
    }

    [Fact]
    public void MultiLabelReliefF_Parity_And_TapeFallback()
    {
        var (x, _) = CreateDataDouble(80, 16, 407);
        var labels = CreateMultiLabelsDouble(80, 4, 407);
        var fast = new MultiLabelReliefF<double>(nFeaturesToSelect: 5, nNeighbors: 6, nIterations: 20, randomState: 77);
        var fastOut = fast.FitTransform(x, labels);

        var tapeSel = new MultiLabelReliefF<double>(nFeaturesToSelect: 5, nNeighbors: 6, nIterations: 20, randomState: 77);
        Matrix<double> tapeOut;
        using (new GradientTape<double>())
        {
            tapeOut = tapeSel.FitTransform(x, labels);
        }

        Assert.Equal(tapeSel.SelectedIndices, fast.SelectedIndices);
        AssertVectorEqual(tapeSel.FeatureWeights, fast.FeatureWeights, 1e-8);
        AssertMatrixEqual(tapeOut, fastOut, 1e-12);

        var (xf, _) = CreateDataFloat(60, 12, 408);
        var lf = CreateMultiLabelsFloat(60, 3, 408);
        var fastF = new MultiLabelReliefF<float>(nFeaturesToSelect: 4, nNeighbors: 5, nIterations: 15, randomState: 77);
        var outF = fastF.FitTransform(xf, lf);
        var tapeF = new MultiLabelReliefF<float>(nFeaturesToSelect: 4, nNeighbors: 5, nIterations: 15, randomState: 77);
        Matrix<float> tapeOutF;
        using (new GradientTape<float>())
        {
            tapeOutF = tapeF.FitTransform(xf, lf);
        }

        Assert.Equal(tapeF.SelectedIndices, fastF.SelectedIndices);
        AssertVectorEqual(tapeF.FeatureWeights, fastF.FeatureWeights, 1e-4f);
        AssertMatrixEqual(tapeOutF, outF, 1e-6f);
        AssertSelectedColumnsEqual(xf, fastF.SelectedIndices, outF);
    }

    [Fact]
    public void DropColumnImportance_Parity_And_TapeFallback()
    {
        var (x, y) = CreateDataDouble(100, 16, 409);
        var fast = new DropColumnImportance<double>(nFeaturesToSelect: 5, nFolds: 4);
        var fastOut = fast.FitTransform(x, y);

        var tapeSel = new DropColumnImportance<double>(nFeaturesToSelect: 5, nFolds: 4);
        Matrix<double> tapeOut;
        using (new GradientTape<double>())
        {
            tapeOut = tapeSel.FitTransform(x, y);
        }

        Assert.Equal(tapeSel.SelectedIndices, fast.SelectedIndices);
        Assert.True(Math.Abs(tapeSel.BaselineScore - fast.BaselineScore) <= 1e-8);
        AssertVectorEqual(tapeSel.Importances, fast.Importances, 1e-8);
        AssertMatrixEqual(tapeOut, fastOut, 1e-12);

        var (xf, yf) = CreateDataFloat(80, 12, 410);
        var fastF = new DropColumnImportance<float>(nFeaturesToSelect: 4, nFolds: 4);
        var outF = fastF.FitTransform(xf, yf);
        var tapeF = new DropColumnImportance<float>(nFeaturesToSelect: 4, nFolds: 4);
        Matrix<float> tapeOutF;
        using (new GradientTape<float>())
        {
            tapeOutF = tapeF.FitTransform(xf, yf);
        }

        Assert.Equal(tapeF.SelectedIndices, fastF.SelectedIndices);
        Assert.True(Math.Abs(tapeF.BaselineScore - fastF.BaselineScore) <= 1e-4f);
        AssertVectorEqual(tapeF.Importances, fastF.Importances, 1e-4f);
        AssertMatrixEqual(tapeOutF, outF, 1e-6f);
        AssertSelectedColumnsEqual(xf, fastF.SelectedIndices, outF);
    }

    [Fact]
    public void PermutationImportance_Parity_And_TapeFallback()
    {
        var (x, y) = CreateDataDouble(100, 16, 411);
        var fast = new PermutationImportance<double>(nFeaturesToSelect: 5, nRepeats: 4, randomState: 77);
        var fastOut = fast.FitTransform(x, y);

        var tapeSel = new PermutationImportance<double>(nFeaturesToSelect: 5, nRepeats: 4, randomState: 77);
        Matrix<double> tapeOut;
        using (new GradientTape<double>())
        {
            tapeOut = tapeSel.FitTransform(x, y);
        }

        Assert.Equal(tapeSel.SelectedIndices, fast.SelectedIndices);
        Assert.True(Math.Abs(tapeSel.BaselineScore - fast.BaselineScore) <= 1e-8);
        AssertVectorEqual(tapeSel.Importances, fast.Importances, 1e-8);
        AssertVectorEqual(tapeSel.ImportanceStds, fast.ImportanceStds, 1e-8);
        AssertMatrixEqual(tapeOut, fastOut, 1e-12);

        var (xf, yf) = CreateDataFloat(80, 12, 412);
        var fastF = new PermutationImportance<float>(nFeaturesToSelect: 4, nRepeats: 3, randomState: 77);
        var outF = fastF.FitTransform(xf, yf);
        var tapeF = new PermutationImportance<float>(nFeaturesToSelect: 4, nRepeats: 3, randomState: 77);
        Matrix<float> tapeOutF;
        using (new GradientTape<float>())
        {
            tapeOutF = tapeF.FitTransform(xf, yf);
        }

        Assert.Equal(tapeF.SelectedIndices, fastF.SelectedIndices);
        Assert.True(Math.Abs(tapeF.BaselineScore - fastF.BaselineScore) <= 1e-4f);
        AssertVectorEqual(tapeF.Importances, fastF.Importances, 1e-4f);
        AssertVectorEqual(tapeF.ImportanceStds, fastF.ImportanceStds, 1e-4f);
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
        _output.WriteLine($"WAVE68_BENCH|{name}|{times[runs / 2]:F4}|{allocs[runs / 2]}");
    }

    [Fact]
    public void Wave68_Benchmarks_Report()
    {
        var (x20, y20) = CreateDataDouble(100, 20, 680);
        var (x24, y24) = CreateDataDouble(150, 24, 681);
        var labels20 = CreateMultiLabelsDouble(100, 4, 682);

        Bench("WrapperHarmonySearchFS.FitTransform", () =>
        {
            var sel = new HarmonySearchFS<double>(nFeaturesToSelect: 6, harmonyMemorySize: 12, nIterations: 40, randomState: 42);
            _ = sel.FitTransform(x20, y20);
        });

        Bench("GeneticParticleSwarmSelector.FitTransform", () =>
        {
            var sel = new ParticleSwarmSelector<double>(nFeaturesToSelect: 6, swarmSize: 16, nIterations: 25, randomState: 42);
            _ = sel.FitTransform(x20, y20);
        });

        Bench("CausalMarkovBlanketSelector.FitTransform", () =>
        {
            var sel = new MarkovBlanketSelector<double>(maxFeatures: 8, threshold: 0.01, nBins: 6);
            _ = sel.FitTransform(x24, y24);
        });

        Bench("MultiLabelReliefF.FitTransform", () =>
        {
            var sel = new MultiLabelReliefF<double>(nFeaturesToSelect: 6, nNeighbors: 8, nIterations: 30, randomState: 42);
            _ = sel.FitTransform(x20, labels20);
        });

        Bench("EmbeddedDropColumnImportance.FitTransform", () =>
        {
            var sel = new DropColumnImportance<double>(nFeaturesToSelect: 6, nFolds: 5);
            _ = sel.FitTransform(x24, y24);
        });

        Bench("EmbeddedPermutationImportance.FitTransform", () =>
        {
            var sel = new PermutationImportance<double>(nFeaturesToSelect: 6, nRepeats: 5, randomState: 42);
            _ = sel.FitTransform(x24, y24);
        });
    }
}
