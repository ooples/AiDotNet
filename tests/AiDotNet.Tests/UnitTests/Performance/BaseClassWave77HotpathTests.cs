using AiDotNet.Tests.Helpers;
using System.Diagnostics;
using AiDotNet.Preprocessing.FeatureGeneration;
using AiDotNet.Preprocessing.FeatureSelection.Density;
using AiDotNet.Preprocessing.FeatureSelection.DomainSpecific;
using AiDotNet.Preprocessing.FeatureSelection.Ensemble;
using AiDotNet.Preprocessing.FeatureSelection.TimeSeries;
using AiDotNet.Preprocessing.FeatureSelection.Transfer;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNet.Tests.UnitTests.Performance;

public class BaseClassWave77HotpathTests
{
    private readonly ITestOutputHelper _output;

    public BaseClassWave77HotpathTests(ITestOutputHelper output)
    {
        _output = output;
    }

    private static (Matrix<double> X, Vector<double> Y) CreateRegressionDataDouble(int n, int p, int seed)
    {
        var rng = new Random(seed);
        var x = new Matrix<double>(n, p);
        var y = new Vector<double>(n);
        for (int i = 0; i < n; i++)
        {
            for (int j = 0; j < p; j++)
                x[i, j] = rng.NextDouble() * 4.0 - 2.0;
            y[i] = 2.2 * x[i, 0] - 1.5 * x[i, 1] + 0.9 * x[i, 2] + 0.2 * (rng.NextDouble() - 0.5);
        }

        return (x, y);
    }

    private static (Matrix<float> X, Vector<float> Y) CreateRegressionDataFloat(int n, int p, int seed)
    {
        var (xd, yd) = CreateRegressionDataDouble(n, p, seed);
        var x = new Matrix<float>(n, p);
        var y = new Vector<float>(n);
        for (int i = 0; i < n; i++)
        {
            for (int j = 0; j < p; j++)
                x[i, j] = (float)xd[i, j];
            y[i] = (float)yd[i];
        }

        return (x, y);
    }

    private static (Matrix<double> X, Vector<double> Y) CreateClassificationDataDouble(int n, int p, int nClasses, int seed)
    {
        var rng = new Random(seed);
        var x = new Matrix<double>(n, p);
        var y = new Vector<double>(n);
        for (int i = 0; i < n; i++)
        {
            int cls = i % nClasses;
            y[i] = cls;
            for (int j = 0; j < p; j++)
            {
                double shift = j < 5 ? cls * 1.4 * (j % 2 == 0 ? 1.0 : -1.0) : 0.0;
                x[i, j] = shift + rng.NextDouble() * 2.0 - 1.0;
            }
        }

        return (x, y);
    }

    private static (Matrix<float> X, Vector<float> Y) CreateClassificationDataFloat(int n, int p, int nClasses, int seed)
    {
        var (xd, yd) = CreateClassificationDataDouble(n, p, nClasses, seed);
        var x = new Matrix<float>(n, p);
        var y = new Vector<float>(n);
        for (int i = 0; i < n; i++)
        {
            for (int j = 0; j < p; j++)
                x[i, j] = (float)xd[i, j];
            y[i] = (float)yd[i];
        }

        return (x, y);
    }

    private static Matrix<double> CreateAutoCorrDataDouble(int n, int p, int seed)
    {
        var rng = new Random(seed);
        var x = new Matrix<double>(n, p);
        for (int j = 0; j < p; j++)
        {
            double phi = j < 6 ? 0.85 : 0.05;
            x[0, j] = rng.NextDouble() * 2.0 - 1.0;
            for (int i = 1; i < n; i++)
                x[i, j] = phi * x[i - 1, j] + (rng.NextDouble() * 2.0 - 1.0);
        }

        return x;
    }

    private static Matrix<float> CreateAutoCorrDataFloat(int n, int p, int seed)
    {
        var xd = CreateAutoCorrDataDouble(n, p, seed);
        var x = new Matrix<float>(n, p);
        for (int i = 0; i < n; i++)
            for (int j = 0; j < p; j++)
                x[i, j] = (float)xd[i, j];
        return x;
    }

    private static void AssertVectorClose(Vector<double>? a, Vector<double>? b, double tol)
    {
        Assert.NotNull(a);
        Assert.NotNull(b);
        if (a is null || b is null) return;
        Assert.Equal(a.Length, b.Length);
        for (int i = 0; i < a.Length; i++)
            Assert.True(Math.Abs(a[i] - b[i]) <= tol, $"Index {i}: expected {a[i]}, actual {b[i]} (diff={Math.Abs(a[i] - b[i])})");
    }

    private static void AssertVectorClose(Vector<float>? a, Vector<float>? b, float tol)
    {
        Assert.NotNull(a);
        Assert.NotNull(b);
        if (a is null || b is null) return;
        Assert.Equal(a.Length, b.Length);
        for (int i = 0; i < a.Length; i++)
            Assert.True(Math.Abs(a[i] - b[i]) <= tol, $"Index {i}: expected {a[i]}, actual {b[i]} (diff={Math.Abs(a[i] - b[i])})");
    }

    private static void AssertMatrixClose(Matrix<double> a, Matrix<double> b, double tol)
    {
        Assert.Equal(a.Rows, b.Rows);
        Assert.Equal(a.Columns, b.Columns);
        for (int i = 0; i < a.Rows; i++)
            for (int j = 0; j < a.Columns; j++)
                Assert.True(Math.Abs(a[i, j] - b[i, j]) <= tol, $"({i},{j}): expected {a[i, j]}, actual {b[i, j]}");
    }

    private static void AssertMatrixClose(Matrix<float> a, Matrix<float> b, float tol)
    {
        Assert.Equal(a.Rows, b.Rows);
        Assert.Equal(a.Columns, b.Columns);
        for (int i = 0; i < a.Rows; i++)
            for (int j = 0; j < a.Columns; j++)
                Assert.True(Math.Abs(a[i, j] - b[i, j]) <= tol, $"({i},{j}): expected {a[i, j]}, actual {b[i, j]}");
    }

    private (double MedianMs, long MedianBytes) Measure(Action action, int warmups = 2, int iters = 7)
    {
        for (int w = 0; w < warmups; w++)
            action();

        var times = new double[iters];
        var bytes = new long[iters];
        double ticksToMs = 1000.0 / Stopwatch.Frequency;
        for (int i = 0; i < iters; i++)
        {
            long b0 = AllocationMeter.GetAllocatedBytes();
            long t0 = Stopwatch.GetTimestamp();
            action();
            long t1 = Stopwatch.GetTimestamp();
            long b1 = AllocationMeter.GetAllocatedBytes();
            times[i] = (t1 - t0) * ticksToMs;
            bytes[i] = b1 - b0;
        }

        Array.Sort(times);
        Array.Sort(bytes);
        return (times[iters / 2], bytes[iters / 2]);
    }

    [Fact]
    public void FunctionTransformer_Parity_And_TapeFallback()
    {
        var (x, _) = CreateRegressionDataDouble(64, 16, 7701);
        var fastAll = FunctionTransformer<double>.FromElementFunction(v => v * v + 1.0, v => Math.Sqrt(Math.Max(0.0, v - 1.0)));
        var outFastAll = fastAll.FitTransform(x);

        Matrix<double> outTapeAll;
        using (new GradientTape<double>())
        {
            var tapeAll = FunctionTransformer<double>.FromElementFunction(v => v * v + 1.0, v => Math.Sqrt(Math.Max(0.0, v - 1.0)));
            outTapeAll = tapeAll.FitTransform(x);
        }
        AssertMatrixClose(outTapeAll, outFastAll, 1e-12);

        int[] subCols = new[] { 1, 4, 7, 10 };
        var fastSub = FunctionTransformer<double>.FromElementFunction(v => v * 2.0, v => v * 0.5, columnIndices: subCols);
        var outFastSub = fastSub.FitTransform(x);
        var invFastSub = fastSub.InverseTransform(outFastSub);

        Matrix<double> outTapeSub;
        Matrix<double> invTapeSub;
        using (new GradientTape<double>())
        {
            var tapeSub = FunctionTransformer<double>.FromElementFunction(v => v * 2.0, v => v * 0.5, columnIndices: subCols);
            outTapeSub = tapeSub.FitTransform(x);
            invTapeSub = tapeSub.InverseTransform(outTapeSub);
        }
        AssertMatrixClose(outTapeSub, outFastSub, 1e-12);
        AssertMatrixClose(invTapeSub, invFastSub, 1e-12);

        var (xf, _) = CreateRegressionDataFloat(48, 12, 7702);
        var fastF = FunctionTransformer<float>.FromElementFunction(v => v * 3.0f - 1.0f);
        var outFastF = fastF.FitTransform(xf);
        Matrix<float> outTapeF;
        using (new GradientTape<float>())
        {
            var tapeF = FunctionTransformer<float>.FromElementFunction(v => v * 3.0f - 1.0f);
            outTapeF = tapeF.FitTransform(xf);
        }
        AssertMatrixClose(outTapeF, outFastF, 1e-5f);
    }

    [Fact]
    public void AutocorrelationSelector_Parity_And_TapeFallback()
    {
        var x = CreateAutoCorrDataDouble(96, 16, 7711);
        var fast = new AutocorrelationSelector<double>(nFeaturesToSelect: 6, maxLag: 8);
        var outFast = fast.FitTransform(x);

        AutocorrelationSelector<double> tape;
        Matrix<double> outTape;
        using (new GradientTape<double>())
        {
            tape = new AutocorrelationSelector<double>(nFeaturesToSelect: 6, maxLag: 8);
            outTape = tape.FitTransform(x);
        }

        Assert.Equal(tape.SelectedIndices, fast.SelectedIndices);
        AssertVectorClose(tape.AutocorrelationScores, fast.AutocorrelationScores, 1e-10);
        AssertMatrixClose(outTape, outFast, 1e-12);

        var xf = CreateAutoCorrDataFloat(72, 12, 7712);
        var fastF = new AutocorrelationSelector<float>(nFeaturesToSelect: 5, maxLag: 6);
        var outFastF = fastF.FitTransform(xf);

        AutocorrelationSelector<float> tapeF;
        Matrix<float> outTapeF;
        using (new GradientTape<float>())
        {
            tapeF = new AutocorrelationSelector<float>(nFeaturesToSelect: 5, maxLag: 6);
            outTapeF = tapeF.FitTransform(xf);
        }

        Assert.Equal(tapeF.SelectedIndices, fastF.SelectedIndices);
        AssertVectorClose(tapeF.AutocorrelationScores, fastF.AutocorrelationScores, 1e-4f);
        AssertMatrixClose(outTapeF, outFastF, 1e-5f);
    }

    [Fact]
    public void KDEBasedSelector_Parity_And_TapeFallback()
    {
        var (x, y) = CreateClassificationDataDouble(60, 12, 3, 7721);
        var fast = new KDEBasedSelector<double>(nFeaturesToSelect: 5, bandwidth: 0.5);
        var outFast = fast.FitTransform(x, y);

        KDEBasedSelector<double> tape;
        Matrix<double> outTape;
        using (new GradientTape<double>())
        {
            tape = new KDEBasedSelector<double>(nFeaturesToSelect: 5, bandwidth: 0.5);
            outTape = tape.FitTransform(x, y);
        }

        Assert.Equal(tape.SelectedIndices, fast.SelectedIndices);
        AssertVectorClose(tape.KDESeparationScores, fast.KDESeparationScores, 1e-10);
        AssertMatrixClose(outTape, outFast, 1e-12);

        var (xf, yf) = CreateClassificationDataFloat(45, 10, 3, 7722);
        var fastF = new KDEBasedSelector<float>(nFeaturesToSelect: 4, bandwidth: 0.5);
        var outFastF = fastF.FitTransform(xf, yf);

        KDEBasedSelector<float> tapeF;
        Matrix<float> outTapeF;
        using (new GradientTape<float>())
        {
            tapeF = new KDEBasedSelector<float>(nFeaturesToSelect: 4, bandwidth: 0.5);
            outTapeF = tapeF.FitTransform(xf, yf);
        }

        Assert.Equal(tapeF.SelectedIndices, fastF.SelectedIndices);
        AssertVectorClose(tapeF.KDESeparationScores, fastF.KDESeparationScores, 1e-4f);
        AssertMatrixClose(outTapeF, outFastF, 1e-5f);
    }

    [Fact]
    public void ImageFeatureSelector_Parity_And_TapeFallback()
    {
        var (x, y) = CreateRegressionDataDouble(64, 36, 7731);
        var fast = new ImageFeatureSelector<double>(nFeaturesToSelect: 8, imageWidth: 6, imageHeight: 6, numChannels: 1, useSpatialCorrelation: true);
        var outFast = fast.FitTransform(x, y);

        ImageFeatureSelector<double> tape;
        Matrix<double> outTape;
        using (new GradientTape<double>())
        {
            tape = new ImageFeatureSelector<double>(nFeaturesToSelect: 8, imageWidth: 6, imageHeight: 6, numChannels: 1, useSpatialCorrelation: true);
            outTape = tape.FitTransform(x, y);
        }

        Assert.Equal(tape.SelectedIndices, fast.SelectedIndices);
        AssertVectorClose(tape.FeatureScores, fast.FeatureScores, 1e-10);
        AssertMatrixClose(outTape, outFast, 1e-12);

        var (xf, yf) = CreateRegressionDataFloat(48, 25, 7732);
        var fastF = new ImageFeatureSelector<float>(nFeaturesToSelect: 6, imageWidth: 5, imageHeight: 5, numChannels: 1, useSpatialCorrelation: true);
        var outFastF = fastF.FitTransform(xf, yf);

        ImageFeatureSelector<float> tapeF;
        Matrix<float> outTapeF;
        using (new GradientTape<float>())
        {
            tapeF = new ImageFeatureSelector<float>(nFeaturesToSelect: 6, imageWidth: 5, imageHeight: 5, numChannels: 1, useSpatialCorrelation: true);
            outTapeF = tapeF.FitTransform(xf, yf);
        }

        Assert.Equal(tapeF.SelectedIndices, fastF.SelectedIndices);
        AssertVectorClose(tapeF.FeatureScores, fastF.FeatureScores, 1e-4f);
        AssertMatrixClose(outTapeF, outFastF, 1e-5f);
    }

    [Fact]
    public void BoostingFeatureSelector_Parity_And_TapeFallback()
    {
        var (x, y) = CreateRegressionDataDouble(64, 16, 7741);
        var fast = new BoostingFeatureSelector<double>(nFeaturesToSelect: 6, nRounds: 12, learningRate: 0.1);
        var outFast = fast.FitTransform(x, y);

        BoostingFeatureSelector<double> tape;
        Matrix<double> outTape;
        using (new GradientTape<double>())
        {
            tape = new BoostingFeatureSelector<double>(nFeaturesToSelect: 6, nRounds: 12, learningRate: 0.1);
            outTape = tape.FitTransform(x, y);
        }

        Assert.Equal(tape.SelectedIndices, fast.SelectedIndices);
        AssertVectorClose(tape.BoostingScores, fast.BoostingScores, 1e-10);
        AssertMatrixClose(outTape, outFast, 1e-12);

        var (xf, yf) = CreateRegressionDataFloat(48, 12, 7742);
        var fastF = new BoostingFeatureSelector<float>(nFeaturesToSelect: 5, nRounds: 10, learningRate: 0.1);
        var outFastF = fastF.FitTransform(xf, yf);

        BoostingFeatureSelector<float> tapeF;
        Matrix<float> outTapeF;
        using (new GradientTape<float>())
        {
            tapeF = new BoostingFeatureSelector<float>(nFeaturesToSelect: 5, nRounds: 10, learningRate: 0.1);
            outTapeF = tapeF.FitTransform(xf, yf);
        }

        Assert.Equal(tapeF.SelectedIndices, fastF.SelectedIndices);
        AssertVectorClose(tapeF.BoostingScores, fastF.BoostingScores, 1e-4f);
        AssertMatrixClose(outTapeF, outFastF, 1e-5f);
    }

    [Fact]
    public void TransferLearningSelector_Parity_And_TapeFallback()
    {
        var (x, y) = CreateRegressionDataDouble(96, 16, 7751);
        var srcImp = new Vector<double>(16);
        for (int j = 0; j < 16; j++) srcImp[j] = (16 - j) / 16.0;

        var fast = new TransferLearningSelector<double>(nFeaturesToSelect: 6, sourceImportances: srcImp, transferWeight: 0.4);
        var outFast = fast.FitTransform(x, y);

        TransferLearningSelector<double> tape;
        Matrix<double> outTape;
        using (new GradientTape<double>())
        {
            tape = new TransferLearningSelector<double>(nFeaturesToSelect: 6, sourceImportances: srcImp, transferWeight: 0.4);
            outTape = tape.FitTransform(x, y);
        }

        Assert.Equal(tape.SelectedIndices, fast.SelectedIndices);
        AssertVectorClose(tape.TargetImportances, fast.TargetImportances, 1e-10);
        AssertVectorClose(tape.CombinedImportances, fast.CombinedImportances, 1e-10);
        AssertMatrixClose(outTape, outFast, 1e-12);

        var (xf, yf) = CreateRegressionDataFloat(72, 12, 7752);
        var srcImpF = new Vector<float>(12);
        for (int j = 0; j < 12; j++) srcImpF[j] = (12 - j) / 12.0f;
        var fastF = new TransferLearningSelector<float>(nFeaturesToSelect: 5, sourceImportances: srcImpF, transferWeight: 0.4);
        var outFastF = fastF.FitTransform(xf, yf);

        TransferLearningSelector<float> tapeF;
        Matrix<float> outTapeF;
        using (new GradientTape<float>())
        {
            tapeF = new TransferLearningSelector<float>(nFeaturesToSelect: 5, sourceImportances: srcImpF, transferWeight: 0.4);
            outTapeF = tapeF.FitTransform(xf, yf);
        }

        Assert.Equal(tapeF.SelectedIndices, fastF.SelectedIndices);
        AssertVectorClose(tapeF.TargetImportances, fastF.TargetImportances, 1e-4f);
        AssertVectorClose(tapeF.CombinedImportances, fastF.CombinedImportances, 1e-4f);
        AssertMatrixClose(outTapeF, outFastF, 1e-5f);
    }

    [Fact]
    public void Wave77_Benchmarks_Report()
    {
        var (xMat, yReg) = CreateRegressionDataDouble(512, 64, 7761);
        var (mFunc, bFunc) = Measure(() =>
        {
            var tr = FunctionTransformer<double>.FromElementFunction(v => v * v + 1.0);
            _ = tr.FitTransform(xMat);
        });
        _output.WriteLine($"WAVE77_BENCH|FeatureGenFunctionTransformer.FitTransform|{mFunc:F4}|{bFunc}");

        var xAuto = CreateAutoCorrDataDouble(512, 64, 7762);
        var (mAuto, bAuto) = Measure(() =>
        {
            var sel = new AutocorrelationSelector<double>(nFeaturesToSelect: 12, maxLag: 10);
            _ = sel.FitTransform(xAuto);
        });
        _output.WriteLine($"WAVE77_BENCH|TimeSeriesAutocorrelation.FitTransform|{mAuto:F4}|{bAuto}");

        var (xKde, yKde) = CreateClassificationDataDouble(96, 24, 3, 7763);
        var (mKde, bKde) = Measure(() =>
        {
            var sel = new KDEBasedSelector<double>(nFeaturesToSelect: 8, bandwidth: 0.5);
            _ = sel.FitTransform(xKde, yKde);
        });
        _output.WriteLine($"WAVE77_BENCH|DensityKDEBasedSelector.FitTransform|{mKde:F4}|{bKde}");

        var (xImg, yImg) = CreateRegressionDataDouble(256, 64, 7764);
        var (mImg, bImg) = Measure(() =>
        {
            var sel = new ImageFeatureSelector<double>(nFeaturesToSelect: 12, imageWidth: 8, imageHeight: 8, numChannels: 1, useSpatialCorrelation: true);
            _ = sel.FitTransform(xImg, yImg);
        });
        _output.WriteLine($"WAVE77_BENCH|DomainImageFeatureSelector.FitTransform|{mImg:F4}|{bImg}");

        var (mBoost, bBoost) = Measure(() =>
        {
            var sel = new BoostingFeatureSelector<double>(nFeaturesToSelect: 12, nRounds: 15, learningRate: 0.1);
            _ = sel.FitTransform(xImg, yImg);
        });
        _output.WriteLine($"WAVE77_BENCH|EnsembleBoostingFS.FitTransform|{mBoost:F4}|{bBoost}");

        var srcImp = new Vector<double>(64);
        for (int j = 0; j < 64; j++) srcImp[j] = (64 - j) / 64.0;
        var (mTrans, bTrans) = Measure(() =>
        {
            var sel = new TransferLearningSelector<double>(nFeaturesToSelect: 12, sourceImportances: srcImp, transferWeight: 0.4);
            _ = sel.FitTransform(xMat, yReg);
        });
        _output.WriteLine($"WAVE77_BENCH|TransferLearningSelector.FitTransform|{mTrans:F4}|{bTrans}");

        Assert.True(mFunc > 0 && mAuto > 0 && mKde > 0 && mImg > 0 && mBoost > 0 && mTrans > 0);
    }
}
