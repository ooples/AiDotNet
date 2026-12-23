using AiDotNet.Tests.Helpers;
using System.Diagnostics;
using AiDotNet.Enums;
using AiDotNet.Preprocessing.FeatureSelection;
using AiDotNet.Preprocessing.FeatureSelection.Association;
using AiDotNet.Preprocessing.FeatureSelection.Complexity;
using AiDotNet.Preprocessing.FeatureSelection.Compression;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNet.Tests.UnitTests.Performance;

public class BaseClassWave86HotpathTests
{
    private readonly ITestOutputHelper _output;

    public BaseClassWave86HotpathTests(ITestOutputHelper output)
    {
        _output = output;
    }

    private static Matrix<double> MakeFeatureMatrix(int rows, int cols, int seed)
    {
        var rng = new Random(seed);
        var m = new Matrix<double>(rows, cols);
        for (int i = 0; i < rows; i++)
        {
            for (int j = 0; j < cols; j++)
            {
                if (j == cols - 1)
                {
                    m[i, j] = 3.5; // binary-exact constant column
                }
                else
                {
                    double wave = Math.Sin(2.0 * Math.PI * (j + 1) * i / rows);
                    m[i, j] = wave + 0.4 * (rng.NextDouble() * 2.0 - 1.0);
                }
            }
        }

        return m;
    }

    private static Matrix<float> ToFloatMatrix(Matrix<double> src)
    {
        var dst = new Matrix<float>(src.Rows, src.Columns);
        for (int i = 0; i < src.Rows; i++)
        {
            for (int j = 0; j < src.Columns; j++)
            {
                dst[i, j] = (float)src[i, j];
            }
        }

        return dst;
    }

    private static Vector<double> MakeBinaryTarget(Matrix<double> x, int seed)
    {
        var rng = new Random(seed);
        var v = new Vector<double>(x.Rows);
        for (int i = 0; i < x.Rows; i++)
        {
            v[i] = (x[i, 0] + 0.5 * x[i, 1] + 0.3 * (rng.NextDouble() * 2.0 - 1.0)) > 0.0 ? 1.0 : 0.0;
        }

        return v;
    }

    private static Vector<double> MakeContinuousTarget(Matrix<double> x, int seed)
    {
        var rng = new Random(seed);
        var v = new Vector<double>(x.Rows);
        for (int i = 0; i < x.Rows; i++)
        {
            v[i] = 1.8 * x[i, 0] - 0.9 * x[i, 2] + 0.25 * (rng.NextDouble() * 2.0 - 1.0);
        }

        return v;
    }

    private static Vector<float> ToFloatVector(Vector<double> src)
    {
        var dst = new Vector<float>(src.Length);
        for (int i = 0; i < src.Length; i++)
        {
            dst[i] = (float)src[i];
        }

        return dst;
    }

    private static void AssertMatrixClose(Matrix<double> expected, Matrix<double> actual, double tol)
    {
        Assert.Equal(expected.Rows, actual.Rows);
        Assert.Equal(expected.Columns, actual.Columns);
        for (int i = 0; i < expected.Rows; i++)
        {
            for (int j = 0; j < expected.Columns; j++)
            {
                Assert.True(
                    Math.Abs(expected[i, j] - actual[i, j]) <= tol,
                    $"Matrix mismatch at [{i},{j}]: expected={expected[i, j]}, actual={actual[i, j]}");
            }
        }
    }

    private static void AssertMatrixClose(Matrix<float> expected, Matrix<float> actual, float tol)
    {
        Assert.Equal(expected.Rows, actual.Rows);
        Assert.Equal(expected.Columns, actual.Columns);
        for (int i = 0; i < expected.Rows; i++)
        {
            for (int j = 0; j < expected.Columns; j++)
            {
                Assert.True(
                    Math.Abs(expected[i, j] - actual[i, j]) <= tol,
                    $"Matrix<float> mismatch at [{i},{j}]: expected={expected[i, j]}, actual={actual[i, j]}");
            }
        }
    }

    private static void AssertVectorClose(Vector<double>? expected, Vector<double>? actual, double tol)
    {
        Assert.NotNull(expected);
        Assert.NotNull(actual);
        if (expected is null || actual is null) return;
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
        {
            if (double.IsPositiveInfinity(expected[i]) && double.IsPositiveInfinity(actual[i])) continue;
            Assert.True(
                Math.Abs(expected[i] - actual[i]) <= tol,
                $"Vector mismatch at [{i}]: expected={expected[i]}, actual={actual[i]}");
        }
    }

    private static void AssertVectorClose(Vector<float>? expected, Vector<float>? actual, float tol)
    {
        Assert.NotNull(expected);
        Assert.NotNull(actual);
        if (expected is null || actual is null) return;
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
        {
            if (float.IsPositiveInfinity(expected[i]) && float.IsPositiveInfinity(actual[i])) continue;
            Assert.True(
                Math.Abs(expected[i] - actual[i]) <= tol,
                $"Vector<float> mismatch at [{i}]: expected={expected[i]}, actual={actual[i]}");
        }
    }

    [Fact]
    public void LempelZivSelector_DirectCpuMatchesTapeFallback_DoubleAndFloat()
    {
        var x = MakeFeatureMatrix(96, 10, 8601);
        var xf = ToFloatMatrix(x);

        var fastD = new LempelZivSelector<double>(nFeaturesToSelect: 4, nBins: 4);
        var fastOutD = fastD.FitTransform(x);

        var tapeD = new LempelZivSelector<double>(nFeaturesToSelect: 4, nBins: 4);
        Matrix<double> tapeOutD;
        using (new GradientTape<double>())
        {
            tapeOutD = tapeD.FitTransform(x);
        }

        AssertVectorClose(tapeD.ComplexityValues, fastD.ComplexityValues, 1e-10);
        Assert.Equal(tapeD.SelectedIndices, fastD.SelectedIndices);
        AssertMatrixClose(tapeOutD, fastOutD, 1e-12);

        var fastF = new LempelZivSelector<float>(nFeaturesToSelect: 4, nBins: 4);
        var fastOutF = fastF.FitTransform(xf);

        var tapeF = new LempelZivSelector<float>(nFeaturesToSelect: 4, nBins: 4);
        Matrix<float> tapeOutF;
        using (new GradientTape<float>())
        {
            tapeOutF = tapeF.FitTransform(xf);
        }

        AssertVectorClose(tapeF.ComplexityValues, fastF.ComplexityValues, 1e-4f);
        Assert.Equal(tapeF.SelectedIndices, fastF.SelectedIndices);
        AssertMatrixClose(tapeOutF, fastOutF, 1e-5f);
    }

    [Fact]
    public void FrequentPatternSelector_DirectCpuMatchesTapeFallback_DoubleAndFloat()
    {
        var x = MakeFeatureMatrix(96, 8, 8602);
        var y = MakeBinaryTarget(x, 8612);
        var xf = ToFloatMatrix(x);
        var yf = ToFloatVector(y);

        var fastD = new FrequentPatternSelector<double>(nFeaturesToSelect: 4, minSupport: 0.1, maxPatternSize: 3);
        var fastOutD = fastD.FitTransform(x, y);

        var tapeD = new FrequentPatternSelector<double>(nFeaturesToSelect: 4, minSupport: 0.1, maxPatternSize: 3);
        Matrix<double> tapeOutD;
        using (new GradientTape<double>())
        {
            tapeOutD = tapeD.FitTransform(x, y);
        }

        AssertVectorClose(tapeD.PatternScores, fastD.PatternScores, 1e-10);
        Assert.Equal(tapeD.SelectedIndices, fastD.SelectedIndices);
        AssertMatrixClose(tapeOutD, fastOutD, 1e-12);

        var fastF = new FrequentPatternSelector<float>(nFeaturesToSelect: 4, minSupport: 0.1, maxPatternSize: 3);
        var fastOutF = fastF.FitTransform(xf, yf);

        var tapeF = new FrequentPatternSelector<float>(nFeaturesToSelect: 4, minSupport: 0.1, maxPatternSize: 3);
        Matrix<float> tapeOutF;
        using (new GradientTape<float>())
        {
            tapeOutF = tapeF.FitTransform(xf, yf);
        }

        AssertVectorClose(tapeF.PatternScores, fastF.PatternScores, 1e-4f);
        Assert.Equal(tapeF.SelectedIndices, fastF.SelectedIndices);
        AssertMatrixClose(tapeOutF, fastOutF, 1e-5f);
    }

    [Fact]
    public void AprioriBasedSelector_DirectCpuMatchesTapeFallback_DoubleAndFloat()
    {
        var x = MakeFeatureMatrix(96, 10, 8603);
        var y = MakeBinaryTarget(x, 8613);
        var xf = ToFloatMatrix(x);
        var yf = ToFloatVector(y);

        var fastD = new AprioriBasedSelector<double>(nFeaturesToSelect: 4, minSupport: 0.05, minConfidence: 0.4, nBins: 5);
        var fastOutD = fastD.FitTransform(x, y);

        var tapeD = new AprioriBasedSelector<double>(nFeaturesToSelect: 4, minSupport: 0.05, minConfidence: 0.4, nBins: 5);
        Matrix<double> tapeOutD;
        using (new GradientTape<double>())
        {
            tapeOutD = tapeD.FitTransform(x, y);
        }

        AssertVectorClose(tapeD.AssociationScores, fastD.AssociationScores, 1e-10);
        Assert.Equal(tapeD.SelectedIndices, fastD.SelectedIndices);
        AssertMatrixClose(tapeOutD, fastOutD, 1e-12);

        var fastF = new AprioriBasedSelector<float>(nFeaturesToSelect: 4, minSupport: 0.05, minConfidence: 0.4, nBins: 5);
        var fastOutF = fastF.FitTransform(xf, yf);

        var tapeF = new AprioriBasedSelector<float>(nFeaturesToSelect: 4, minSupport: 0.05, minConfidence: 0.4, nBins: 5);
        Matrix<float> tapeOutF;
        using (new GradientTape<float>())
        {
            tapeOutF = tapeF.FitTransform(xf, yf);
        }

        AssertVectorClose(tapeF.AssociationScores, fastF.AssociationScores, 1e-4f);
        Assert.Equal(tapeF.SelectedIndices, fastF.SelectedIndices);
        AssertMatrixClose(tapeOutF, fastOutF, 1e-5f);
    }

    [Fact]
    public void CompressionRatioSelector_DirectCpuMatchesTapeFallback_DoubleAndFloat()
    {
        var x = MakeFeatureMatrix(96, 10, 8604);
        var xf = ToFloatMatrix(x);

        var fastD = new CompressionRatioSelector<double>(nFeaturesToSelect: 4, nBins: 12);
        var fastOutD = fastD.FitTransform(x);

        var tapeD = new CompressionRatioSelector<double>(nFeaturesToSelect: 4, nBins: 12);
        Matrix<double> tapeOutD;
        using (new GradientTape<double>())
        {
            tapeOutD = tapeD.FitTransform(x);
        }

        AssertVectorClose(tapeD.EntropyScores, fastD.EntropyScores, 1e-10);
        Assert.Equal(tapeD.SelectedIndices, fastD.SelectedIndices);
        AssertMatrixClose(tapeOutD, fastOutD, 1e-12);

        var fastF = new CompressionRatioSelector<float>(nFeaturesToSelect: 4, nBins: 12);
        var fastOutF = fastF.FitTransform(xf);

        var tapeF = new CompressionRatioSelector<float>(nFeaturesToSelect: 4, nBins: 12);
        Matrix<float> tapeOutF;
        using (new GradientTape<float>())
        {
            tapeOutF = tapeF.FitTransform(xf);
        }

        AssertVectorClose(tapeF.EntropyScores, fastF.EntropyScores, 1e-4f);
        Assert.Equal(tapeF.SelectedIndices, fastF.SelectedIndices);
        AssertMatrixClose(tapeOutF, fastOutF, 1e-5f);
    }

    [Fact]
    public void NormalizedCompressionSelector_DirectCpuMatchesTapeFallback_DoubleAndFloat()
    {
        var x = MakeFeatureMatrix(96, 10, 8605);
        var y = MakeContinuousTarget(x, 8615);
        var xf = ToFloatMatrix(x);
        var yf = ToFloatVector(y);

        var fastD = new NormalizedCompressionSelector<double>(nFeaturesToSelect: 4, nBins: 10);
        var fastOutD = fastD.FitTransform(x, y);

        var tapeD = new NormalizedCompressionSelector<double>(nFeaturesToSelect: 4, nBins: 10);
        Matrix<double> tapeOutD;
        using (new GradientTape<double>())
        {
            tapeOutD = tapeD.FitTransform(x, y);
        }

        AssertVectorClose(tapeD.NCDScores, fastD.NCDScores, 1e-10);
        Assert.Equal(tapeD.SelectedIndices, fastD.SelectedIndices);
        AssertMatrixClose(tapeOutD, fastOutD, 1e-12);

        var fastF = new NormalizedCompressionSelector<float>(nFeaturesToSelect: 4, nBins: 10);
        var fastOutF = fastF.FitTransform(xf, yf);

        var tapeF = new NormalizedCompressionSelector<float>(nFeaturesToSelect: 4, nBins: 10);
        Matrix<float> tapeOutF;
        using (new GradientTape<float>())
        {
            tapeOutF = tapeF.FitTransform(xf, yf);
        }

        AssertVectorClose(tapeF.NCDScores, fastF.NCDScores, 1e-4f);
        Assert.Equal(tapeF.SelectedIndices, fastF.SelectedIndices);
        AssertMatrixClose(tapeOutF, fastOutF, 1e-5f);
    }

    [Fact]
    public void GenericUnivariateSelect_DirectCpuMatchesTapeFallback_DoubleAndFloat()
    {
        var x = MakeFeatureMatrix(96, 10, 8606);
        var yCls = MakeBinaryTarget(x, 8616);
        var yReg = MakeContinuousTarget(x, 8626);
        var xf = ToFloatMatrix(x);
        var yClsF = ToFloatVector(yCls);
        var yRegF = ToFloatVector(yReg);

        // FClassif + FDR
        var fastClsD = new GenericUnivariateSelect<double>(SelectionMode.FDR, param: 0.2, defaultScoreFunc: UnivariateScoreFunction.FClassif);
        var fastClsOutD = fastClsD.FitTransform(x, yCls);
        var tapeClsD = new GenericUnivariateSelect<double>(SelectionMode.FDR, param: 0.2, defaultScoreFunc: UnivariateScoreFunction.FClassif);
        Matrix<double> tapeClsOutD;
        using (new GradientTape<double>())
        {
            tapeClsOutD = tapeClsD.FitTransform(x, yCls);
        }

        AssertVectorClose(tapeClsD.Scores, fastClsD.Scores, 1e-8);
        AssertVectorClose(tapeClsD.PValues, fastClsD.PValues, 1e-8);
        Assert.Equal(tapeClsD.SelectedIndices, fastClsD.SelectedIndices);
        AssertMatrixClose(tapeClsOutD, fastClsOutD, 1e-12);

        // FRegression + KBest (double & float)
        var fastRegD = new GenericUnivariateSelect<double>(SelectionMode.KBest, param: 4, defaultScoreFunc: UnivariateScoreFunction.FRegression);
        var fastRegOutD = fastRegD.FitTransform(x, yReg);
        var tapeRegD = new GenericUnivariateSelect<double>(SelectionMode.KBest, param: 4, defaultScoreFunc: UnivariateScoreFunction.FRegression);
        Matrix<double> tapeRegOutD;
        using (new GradientTape<double>())
        {
            tapeRegOutD = tapeRegD.FitTransform(x, yReg);
        }

        AssertVectorClose(tapeRegD.Scores, fastRegD.Scores, 1e-8);
        AssertVectorClose(tapeRegD.PValues, fastRegD.PValues, 1e-8);
        Assert.Equal(tapeRegD.SelectedIndices, fastRegD.SelectedIndices);
        AssertMatrixClose(tapeRegOutD, fastRegOutD, 1e-12);

        var fastClsF = new GenericUnivariateSelect<float>(SelectionMode.FPR, param: 0.2, defaultScoreFunc: UnivariateScoreFunction.FClassif);
        var fastClsOutF = fastClsF.FitTransform(xf, yClsF);
        var tapeClsF = new GenericUnivariateSelect<float>(SelectionMode.FPR, param: 0.2, defaultScoreFunc: UnivariateScoreFunction.FClassif);
        Matrix<float> tapeClsOutF;
        using (new GradientTape<float>())
        {
            tapeClsOutF = tapeClsF.FitTransform(xf, yClsF);
        }

        AssertVectorClose(tapeClsF.Scores, fastClsF.Scores, 1e-3f);
        AssertVectorClose(tapeClsF.PValues, fastClsF.PValues, 1e-3f);
        Assert.Equal(tapeClsF.SelectedIndices, fastClsF.SelectedIndices);
        AssertMatrixClose(tapeClsOutF, fastClsOutF, 1e-5f);

        var fastRegF = new GenericUnivariateSelect<float>(SelectionMode.Percentile, param: 40, defaultScoreFunc: UnivariateScoreFunction.FRegression);
        var fastRegOutF = fastRegF.FitTransform(xf, yRegF);
        var tapeRegF = new GenericUnivariateSelect<float>(SelectionMode.Percentile, param: 40, defaultScoreFunc: UnivariateScoreFunction.FRegression);
        Matrix<float> tapeRegOutF;
        using (new GradientTape<float>())
        {
            tapeRegOutF = tapeRegF.FitTransform(xf, yRegF);
        }

        AssertVectorClose(tapeRegF.Scores, fastRegF.Scores, 1e-2f);
        AssertVectorClose(tapeRegF.PValues, fastRegF.PValues, 1e-3f);
        Assert.Equal(tapeRegF.SelectedIndices, fastRegF.SelectedIndices);
        AssertMatrixClose(tapeRegOutF, fastRegOutF, 1e-5f);
    }

    [Fact]
    public void Wave86_Benchmarks_RawStopwatchAndGcAllocations()
    {
        var xLarge = MakeFeatureMatrix(256, 32, 8699);
        var yBin = MakeBinaryTarget(xLarge, 8698);
        var yCont = MakeContinuousTarget(xLarge, 8697);
        var xFp = MakeFeatureMatrix(256, 12, 8696);
        var yFp = MakeBinaryTarget(xFp, 8695);

        RunBench("LempelZivSelector(256x32,bins=4)", () =>
        {
            var sel = new LempelZivSelector<double>(nFeaturesToSelect: 8, nBins: 4);
            return sel.FitTransform(xLarge).Rows;
        });

        RunBench("FrequentPatternSelector(256x12,maxSize=3)", () =>
        {
            var sel = new FrequentPatternSelector<double>(nFeaturesToSelect: 4, minSupport: 0.1, maxPatternSize: 3);
            return sel.FitTransform(xFp, yFp).Rows;
        });

        RunBench("AprioriBasedSelector(256x32,bins=8)", () =>
        {
            var sel = new AprioriBasedSelector<double>(nFeaturesToSelect: 8, minSupport: 0.05, minConfidence: 0.4, nBins: 8);
            return sel.FitTransform(xLarge, yBin).Rows;
        });

        RunBench("CompressionRatioSelector(256x32,bins=20)", () =>
        {
            var sel = new CompressionRatioSelector<double>(nFeaturesToSelect: 8, nBins: 20);
            return sel.FitTransform(xLarge).Rows;
        });

        RunBench("NormalizedCompressionSelector(256x32,bins=16)", () =>
        {
            var sel = new NormalizedCompressionSelector<double>(nFeaturesToSelect: 8, nBins: 16);
            return sel.FitTransform(xLarge, yCont).Rows;
        });

        RunBench("GenericUnivariateSelect(256x32,FClassif+FDR)", () =>
        {
            var sel = new GenericUnivariateSelect<double>(SelectionMode.FDR, param: 0.2, defaultScoreFunc: UnivariateScoreFunction.FClassif);
            return sel.FitTransform(xLarge, yBin).Rows;
        });
    }

    private void RunBench(string name, Func<int> action)
    {
        const int warmup = 2;
        const int runs = 7;
        for (int i = 0; i < warmup; i++)
        {
            Assert.True(action() > 0);
        }

        var ms = new double[runs];
        var bytes = new long[runs];
        for (int i = 0; i < runs; i++)
        {
            long allocBefore = AllocationMeter.GetAllocatedBytes();
            long t0 = Stopwatch.GetTimestamp();
            int sink = action();
            long t1 = Stopwatch.GetTimestamp();
            long allocAfter = AllocationMeter.GetAllocatedBytes();
            Assert.True(sink > 0);
            ms[i] = (t1 - t0) * 1000.0 / Stopwatch.Frequency;
            bytes[i] = allocAfter - allocBefore;
        }

        Array.Sort(ms);
        Array.Sort(bytes);
        _output.WriteLine($"BENCH|{name}|median_ms={ms[runs / 2]:F4}|median_bytes={bytes[runs / 2]}");
    }
}
