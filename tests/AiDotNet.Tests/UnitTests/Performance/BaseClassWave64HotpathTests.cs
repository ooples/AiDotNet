using System;
using System.Diagnostics;
using AiDotNet.Preprocessing.FeatureSelection.Causal;
using AiDotNet.Preprocessing.FeatureSelection.Metaheuristic;
using AiDotNet.Preprocessing.FeatureSelection.ModelAgnostic;
using AiDotNet.Preprocessing.FeatureSelection.Online;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNet.Tests.UnitTests.Performance;

public class BaseClassWave64HotpathTests
{
    private readonly ITestOutputHelper _output;

    public BaseClassWave64HotpathTests(ITestOutputHelper output)
    {
        _output = output;
    }

    private static (Matrix<double> X, Vector<double> y) MakeRegressionData(int n, int p, int seed)
    {
        var rng = new Random(seed);
        var x = new Matrix<double>(n, p);
        var y = new Vector<double>(n);
        for (int i = 0; i < n; i++)
        {
            double s0 = rng.NextDouble() * 2.0 - 1.0;
            double s1 = rng.NextDouble() * 2.0 - 1.0;
            double s2 = rng.NextDouble() * 2.0 - 1.0;
            y[i] = 2.4 * s0 - 1.7 * s1 + 1.2 * s2 + 0.2 * (rng.NextDouble() - 0.5);
            for (int j = 0; j < p; j++)
            {
                if (j == 0) x[i, j] = s0 + 0.05 * (rng.NextDouble() - 0.5);
                else if (j == 1) x[i, j] = s1 + 0.05 * (rng.NextDouble() - 0.5);
                else if (j == 2) x[i, j] = s2 + 0.05 * (rng.NextDouble() - 0.5);
                else if (j == 3) x[i, j] = 0.7 * s0 + 0.1 * (rng.NextDouble() - 0.5);
                else if (j == 4) x[i, j] = 0.5 * s0 - 0.6 * s1 + 0.2 * (rng.NextDouble() - 0.5);
                else x[i, j] = rng.NextDouble() * 2.0 - 1.0;
            }
        }
        return (x, y);
    }

    private static (Matrix<float> X, Vector<float> y) ToFloat(Matrix<double> x, Vector<double> y)
    {
        var xf = new Matrix<float>(x.Rows, x.Columns);
        for (int i = 0; i < x.Rows; i++)
            for (int j = 0; j < x.Columns; j++)
                xf[i, j] = (float)x[i, j];
        var yf = new Vector<float>(y.Length);
        for (int i = 0; i < y.Length; i++)
            yf[i] = (float)y[i];
        return (xf, yf);
    }

    private static void AssertMatrixClose(Matrix<double> expected, Matrix<double> actual, double tol)
    {
        Assert.Equal(expected.Rows, actual.Rows);
        Assert.Equal(expected.Columns, actual.Columns);
        for (int i = 0; i < expected.Rows; i++)
            for (int j = 0; j < expected.Columns; j++)
                Assert.True(Math.Abs(expected[i, j] - actual[i, j]) <= tol,
                    $"Mismatch at ({i},{j}): expected={expected[i, j]}, actual={actual[i, j]}");
    }

    private static void AssertVectorClose(Vector<double> expected, Vector<double> actual, double tol)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
        {
            double scale = Math.Max(1.0, Math.Abs(expected[i]));
            Assert.True(Math.Abs(expected[i] - actual[i]) <= tol * scale,
                $"Mismatch at {i}: expected={expected[i]}, actual={actual[i]}");
        }
    }

    private static (double MedianMs, long MedianAllocBytes) Measure(Action action, int warmups = 2, int iters = 7)
    {
        for (int i = 0; i < warmups; i++)
            action();

        var times = new double[iters];
        var allocs = new long[iters];
        for (int i = 0; i < iters; i++)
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
        return (times[iters / 2], allocs[iters / 2]);
    }

    [Fact]
    public void OnlineOSFS_FitTransform_Parity()
    {
        var (x, y) = MakeRegressionData(140, 14, 101);
        var fast = new OSFS<double>(nFeaturesToSelect: 6, alpha: 0.05, maxConditioningSetSize: 2);
        var fastOut = fast.FitTransform(x, y);

        var refSel = new OSFS<double>(nFeaturesToSelect: 6, alpha: 0.05, maxConditioningSetSize: 2);
        Matrix<double> refOut;
        using (new GradientTape<double>())
        {
            refOut = refSel.FitTransform(x, y);
        }

        Assert.Equal(refSel.SelectedIndices, fast.SelectedIndices);
        Assert.NotNull(refSel.FeatureScores);
        Assert.NotNull(fast.FeatureScores);
        AssertVectorClose(refSel.FeatureScores, fast.FeatureScores, 1e-8);
        AssertMatrixClose(refOut, fastOut, 1e-12);

        var (xf, yf) = ToFloat(x, y);
        var fastF = new OSFS<float>(nFeaturesToSelect: 6, alpha: 0.05, maxConditioningSetSize: 2);
        var refF = new OSFS<float>(nFeaturesToSelect: 6, alpha: 0.05, maxConditioningSetSize: 2);
        fastF.FitTransform(xf, yf);
        using (new GradientTape<float>())
            refF.FitTransform(xf, yf);
        Assert.Equal(refF.SelectedIndices, fastF.SelectedIndices);
    }

    [Fact]
    public void CausalFCISelector_FitTransform_Parity()
    {
        var (x, y) = MakeRegressionData(120, 10, 202);
        var fast = new FCI_Selector<double>(nFeaturesToSelect: 5, alpha: 0.05, maxConditioningSetSize: 2);
        var fastOut = fast.FitTransform(x, y);

        var refSel = new FCI_Selector<double>(nFeaturesToSelect: 5, alpha: 0.05, maxConditioningSetSize: 2);
        Matrix<double> refOut;
        using (new GradientTape<double>())
        {
            refOut = refSel.FitTransform(x, y);
        }

        Assert.Equal(refSel.SelectedIndices, fast.SelectedIndices);
        Assert.NotNull(refSel.CausalScores);
        Assert.NotNull(fast.CausalScores);
        for (int i = 0; i < refSel.CausalScores.Length; i++)
            Assert.True(Math.Abs(refSel.CausalScores[i] - fast.CausalScores[i]) <= 1e-8);
        AssertMatrixClose(refOut, fastOut, 1e-12);

        var (xf, yf) = ToFloat(x, y);
        var fastF = new FCI_Selector<float>(nFeaturesToSelect: 5, alpha: 0.05, maxConditioningSetSize: 2);
        var refF = new FCI_Selector<float>(nFeaturesToSelect: 5, alpha: 0.05, maxConditioningSetSize: 2);
        fastF.FitTransform(xf, yf);
        using (new GradientTape<float>())
            refF.FitTransform(xf, yf);
        Assert.Equal(refF.SelectedIndices, fastF.SelectedIndices);
    }

    [Fact]
    public void ModelAgnosticSHAPSelector_FitTransform_Parity()
    {
        var (x, y) = MakeRegressionData(60, 10, 303);
        var fast = new SHAPSelector<double>(predictFunc: null, nFeaturesToSelect: 4, nSamples: 12, nCoalitions: 40, randomState: 77);
        var fastOut = fast.FitTransform(x, y);

        var refSel = new SHAPSelector<double>(predictFunc: null, nFeaturesToSelect: 4, nSamples: 12, nCoalitions: 40, randomState: 77);
        Matrix<double> refOut;
        using (new GradientTape<double>())
        {
            refOut = refSel.FitTransform(x, y);
        }

        Assert.Equal(refSel.SelectedIndices, fast.SelectedIndices);
        Assert.NotNull(refSel.ShapValues);
        Assert.NotNull(fast.ShapValues);
        AssertVectorClose(refSel.ShapValues, fast.ShapValues, 1e-6);
        AssertMatrixClose(refOut, fastOut, 1e-12);

        var (xf, yf) = ToFloat(x, y);
        var fastF = new SHAPSelector<float>(predictFunc: null, nFeaturesToSelect: 4, nSamples: 12, nCoalitions: 40, randomState: 77);
        var refF = new SHAPSelector<float>(predictFunc: null, nFeaturesToSelect: 4, nSamples: 12, nCoalitions: 40, randomState: 77);
        fastF.FitTransform(xf, yf);
        using (new GradientTape<float>())
            refF.FitTransform(xf, yf);
        Assert.Equal(refF.SelectedIndices, fastF.SelectedIndices);
    }

    [Fact]
    public void ModelAgnosticLIMESelector_FitTransform_Parity()
    {
        var (x, y) = MakeRegressionData(60, 10, 404);
        var fast = new LIMESelector<double>(predictFunc: null, nFeaturesToSelect: 4, nSamplesToExplain: 10, nPerturbations: 50, kernelWidth: 0.75, randomState: 88);
        var fastOut = fast.FitTransform(x, y);

        var refSel = new LIMESelector<double>(predictFunc: null, nFeaturesToSelect: 4, nSamplesToExplain: 10, nPerturbations: 50, kernelWidth: 0.75, randomState: 88);
        Matrix<double> refOut;
        using (new GradientTape<double>())
        {
            refOut = refSel.FitTransform(x, y);
        }

        Assert.Equal(refSel.SelectedIndices, fast.SelectedIndices);
        Assert.NotNull(refSel.Importances);
        Assert.NotNull(fast.Importances);
        AssertVectorClose(refSel.Importances, fast.Importances, 1e-6);
        AssertMatrixClose(refOut, fastOut, 1e-12);

        var (xf, yf) = ToFloat(x, y);
        var fastF = new LIMESelector<float>(predictFunc: null, nFeaturesToSelect: 4, nSamplesToExplain: 10, nPerturbations: 50, kernelWidth: 0.75, randomState: 88);
        var refF = new LIMESelector<float>(predictFunc: null, nFeaturesToSelect: 4, nSamplesToExplain: 10, nPerturbations: 50, kernelWidth: 0.75, randomState: 88);
        fastF.FitTransform(xf, yf);
        using (new GradientTape<float>())
            refF.FitTransform(xf, yf);
        Assert.Equal(refF.SelectedIndices, fastF.SelectedIndices);
    }

    [Fact]
    public void MetaheuristicDragonflyAlgorithm_FitTransform_Parity()
    {
        var (x, y) = MakeRegressionData(100, 12, 505);
        var fast = new DragonflyAlgorithm<double>(nFeaturesToSelect: 5, populationSize: 12, nIterations: 25, randomState: 99);
        var fastOut = fast.FitTransform(x, y);

        var refSel = new DragonflyAlgorithm<double>(nFeaturesToSelect: 5, populationSize: 12, nIterations: 25, randomState: 99);
        Matrix<double> refOut;
        using (new GradientTape<double>())
        {
            refOut = refSel.FitTransform(x, y);
        }

        Assert.Equal(refSel.SelectedIndices, fast.SelectedIndices);
        Assert.NotNull(refSel.FeatureScores);
        Assert.NotNull(fast.FeatureScores);
        AssertVectorClose(refSel.FeatureScores, fast.FeatureScores, 1e-8);
        AssertMatrixClose(refOut, fastOut, 1e-12);

        var (xf, yf) = ToFloat(x, y);
        var fastF = new DragonflyAlgorithm<float>(nFeaturesToSelect: 5, populationSize: 12, nIterations: 25, randomState: 99);
        var refF = new DragonflyAlgorithm<float>(nFeaturesToSelect: 5, populationSize: 12, nIterations: 25, randomState: 99);
        fastF.FitTransform(xf, yf);
        using (new GradientTape<float>())
            refF.FitTransform(xf, yf);
        Assert.Equal(refF.SelectedIndices, fastF.SelectedIndices);
    }

    [Fact]
    public void MetaheuristicArtificialBeeColony_FitTransform_Parity()
    {
        var (x, y) = MakeRegressionData(100, 12, 606);
        var fast = new ArtificialBeeColony<double>(nFeaturesToSelect: 5, colonySize: 14, maxIterations: 25, limit: 10, randomState: 111);
        var fastOut = fast.FitTransform(x, y);

        var refSel = new ArtificialBeeColony<double>(nFeaturesToSelect: 5, colonySize: 14, maxIterations: 25, limit: 10, randomState: 111);
        Matrix<double> refOut;
        using (new GradientTape<double>())
        {
            refOut = refSel.FitTransform(x, y);
        }

        Assert.Equal(refSel.SelectedIndices, fast.SelectedIndices);
        Assert.NotNull(refSel.FeatureScores);
        Assert.NotNull(fast.FeatureScores);
        AssertVectorClose(refSel.FeatureScores, fast.FeatureScores, 1e-8);
        AssertMatrixClose(refOut, fastOut, 1e-12);

        var (xf, yf) = ToFloat(x, y);
        var fastF = new ArtificialBeeColony<float>(nFeaturesToSelect: 5, colonySize: 14, maxIterations: 25, limit: 10, randomState: 111);
        var refF = new ArtificialBeeColony<float>(nFeaturesToSelect: 5, colonySize: 14, maxIterations: 25, limit: 10, randomState: 111);
        fastF.FitTransform(xf, yf);
        using (new GradientTape<float>())
            refF.FitTransform(xf, yf);
        Assert.Equal(refF.SelectedIndices, fastF.SelectedIndices);
    }

    [Fact]
    public void Wave64_Benchmarks_Report()
    {
        var (xOsfs, yOsfs) = MakeRegressionData(200, 16, 11);
        var (xFci, yFci) = MakeRegressionData(160, 12, 22);
        var (xExp, yExp) = MakeRegressionData(80, 12, 33);
        var (xMeta, yMeta) = MakeRegressionData(150, 16, 44);

        var (t1, a1) = Measure(() => new OSFS<double>(6, 0.05, 2).FitTransform(xOsfs, yOsfs));
        _output.WriteLine($"WAVE64_BENCH|OnlineOSFS.FitTransform|{t1:F4}|{a1}");

        var (t2, a2) = Measure(() => new FCI_Selector<double>(6, 0.05, 2).FitTransform(xFci, yFci));
        _output.WriteLine($"WAVE64_BENCH|CausalFCISelector.FitTransform|{t2:F4}|{a2}");

        var (t3, a3) = Measure(() => new SHAPSelector<double>(null, 5, 12, 50, 77).FitTransform(xExp, yExp));
        _output.WriteLine($"WAVE64_BENCH|ModelAgnosticSHAPSelector.FitTransform|{t3:F4}|{a3}");

        var (t4, a4) = Measure(() => new LIMESelector<double>(null, 5, 10, 60, 0.75, 88).FitTransform(xExp, yExp));
        _output.WriteLine($"WAVE64_BENCH|ModelAgnosticLIMESelector.FitTransform|{t4:F4}|{a4}");

        var (t5, a5) = Measure(() => new DragonflyAlgorithm<double>(6, 16, 30, 99).FitTransform(xMeta, yMeta));
        _output.WriteLine($"WAVE64_BENCH|MetaheuristicDragonflyAlgorithm.FitTransform|{t5:F4}|{a5}");

        var (t6, a6) = Measure(() => new ArtificialBeeColony<double>(6, 16, 30, 10, 111).FitTransform(xMeta, yMeta));
        _output.WriteLine($"WAVE64_BENCH|MetaheuristicArtificialBeeColony.FitTransform|{t6:F4}|{a6}");
    }
}
