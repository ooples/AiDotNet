using AiDotNet.Tests.Helpers;
using System.Diagnostics;
using AiDotNet.Preprocessing.FeatureSelection.Entropy;
using AiDotNet.Preprocessing.FeatureSelection.Frequency;
using AiDotNet.Preprocessing.FeatureSelection.Gain;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNet.Tests.UnitTests.Performance;

public class BaseClassWave85HotpathTests
{
    private readonly ITestOutputHelper _output;

    public BaseClassWave85HotpathTests(ITestOutputHelper output)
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
                    m[i, j] = wave + 0.35 * (rng.NextDouble() * 2.0 - 1.0);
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

    private static Vector<double> MakeClassTarget(int rows, int classes, int seed)
    {
        var rng = new Random(seed);
        var v = new Vector<double>(rows);
        for (int i = 0; i < rows; i++)
        {
            v[i] = rng.Next(0, classes);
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
            Assert.True(
                Math.Abs(expected[i] - actual[i]) <= tol,
                $"Vector<float> mismatch at [{i}]: expected={expected[i]}, actual={actual[i]}");
        }
    }

    [Fact]
    public void PermutationEntropySelector_DirectCpuMatchesTapeFallback_DoubleAndFloat()
    {
        var x = MakeFeatureMatrix(96, 10, 8501);
        var xf = ToFloatMatrix(x);

        var fastD = new PermutationEntropySelector<double>(nFeaturesToSelect: 4, embeddingDimension: 3, delay: 1);
        var fastOutD = fastD.FitTransform(x);

        var tapeD = new PermutationEntropySelector<double>(nFeaturesToSelect: 4, embeddingDimension: 3, delay: 1);
        Matrix<double> tapeOutD;
        using (new GradientTape<double>())
        {
            tapeOutD = tapeD.FitTransform(x);
        }

        AssertVectorClose(tapeD.EntropyValues, fastD.EntropyValues, 1e-10);
        Assert.Equal(tapeD.SelectedIndices, fastD.SelectedIndices);
        AssertMatrixClose(tapeOutD, fastOutD, 1e-12);

        var fastF = new PermutationEntropySelector<float>(nFeaturesToSelect: 4, embeddingDimension: 3, delay: 1);
        var fastOutF = fastF.FitTransform(xf);

        var tapeF = new PermutationEntropySelector<float>(nFeaturesToSelect: 4, embeddingDimension: 3, delay: 1);
        Matrix<float> tapeOutF;
        using (new GradientTape<float>())
        {
            tapeOutF = tapeF.FitTransform(xf);
        }

        AssertVectorClose(tapeF.EntropyValues, fastF.EntropyValues, 1e-4f);
        Assert.Equal(tapeF.SelectedIndices, fastF.SelectedIndices);
        AssertMatrixClose(tapeOutF, fastOutF, 1e-5f);
    }

    [Fact]
    public void TsallisEntropySelector_DirectCpuMatchesTapeFallback_DoubleAndFloat()
    {
        var x = MakeFeatureMatrix(96, 10, 8502);
        var xf = ToFloatMatrix(x);

        foreach (double q in new[] { 2.0, 1.0 })
        {
            var fastD = new TsallisEntropySelector<double>(nFeaturesToSelect: 4, q: q, nBins: 10);
            var fastOutD = fastD.FitTransform(x);

            var tapeD = new TsallisEntropySelector<double>(nFeaturesToSelect: 4, q: q, nBins: 10);
            Matrix<double> tapeOutD;
            using (new GradientTape<double>())
            {
                tapeOutD = tapeD.FitTransform(x);
            }

            AssertVectorClose(tapeD.TsallisEntropies, fastD.TsallisEntropies, 1e-10);
            Assert.Equal(tapeD.SelectedIndices, fastD.SelectedIndices);
            AssertMatrixClose(tapeOutD, fastOutD, 1e-12);

            var fastF = new TsallisEntropySelector<float>(nFeaturesToSelect: 4, q: q, nBins: 10);
            var fastOutF = fastF.FitTransform(xf);

            var tapeF = new TsallisEntropySelector<float>(nFeaturesToSelect: 4, q: q, nBins: 10);
            Matrix<float> tapeOutF;
            using (new GradientTape<float>())
            {
                tapeOutF = tapeF.FitTransform(xf);
            }

            AssertVectorClose(tapeF.TsallisEntropies, fastF.TsallisEntropies, 1e-4f);
            Assert.Equal(tapeF.SelectedIndices, fastF.SelectedIndices);
            AssertMatrixClose(tapeOutF, fastOutF, 1e-5f);
        }
    }

    [Fact]
    public void FourierMagnitudeSelector_DirectCpuMatchesTapeFallback_DoubleAndFloat()
    {
        var x = MakeFeatureMatrix(80, 10, 8503);
        var xf = ToFloatMatrix(x);

        var fastD = new FourierMagnitudeSelector<double>(nFeaturesToSelect: 4);
        var fastOutD = fastD.FitTransform(x);

        var tapeD = new FourierMagnitudeSelector<double>(nFeaturesToSelect: 4);
        Matrix<double> tapeOutD;
        using (new GradientTape<double>())
        {
            tapeOutD = tapeD.FitTransform(x);
        }

        AssertVectorClose(tapeD.SpectralEnergies, fastD.SpectralEnergies, 1e-8);
        Assert.Equal(tapeD.SelectedIndices, fastD.SelectedIndices);
        AssertMatrixClose(tapeOutD, fastOutD, 1e-12);

        var fastF = new FourierMagnitudeSelector<float>(nFeaturesToSelect: 4);
        var fastOutF = fastF.FitTransform(xf);

        var tapeF = new FourierMagnitudeSelector<float>(nFeaturesToSelect: 4);
        Matrix<float> tapeOutF;
        using (new GradientTape<float>())
        {
            tapeOutF = tapeF.FitTransform(xf);
        }

        AssertVectorClose(tapeF.SpectralEnergies, fastF.SpectralEnergies, 1e-2f);
        Assert.Equal(tapeF.SelectedIndices, fastF.SelectedIndices);
        AssertMatrixClose(tapeOutF, fastOutF, 1e-5f);
    }

    [Fact]
    public void PowerSpectralDensitySelector_DirectCpuMatchesTapeFallback_DoubleAndFloat()
    {
        var x = MakeFeatureMatrix(80, 10, 8504);
        var xf = ToFloatMatrix(x);

        foreach (var band in new[] { (0.05, 0.25), (0.0, 0.5) })
        {
            var fastD = new PowerSpectralDensitySelector<double>(nFeaturesToSelect: 4, lowFreqCutoff: band.Item1, highFreqCutoff: band.Item2);
            var fastOutD = fastD.FitTransform(x);

            var tapeD = new PowerSpectralDensitySelector<double>(nFeaturesToSelect: 4, lowFreqCutoff: band.Item1, highFreqCutoff: band.Item2);
            Matrix<double> tapeOutD;
            using (new GradientTape<double>())
            {
                tapeOutD = tapeD.FitTransform(x);
            }

            AssertVectorClose(tapeD.PSDScores, fastD.PSDScores, 1e-8);
            Assert.Equal(tapeD.SelectedIndices, fastD.SelectedIndices);
            AssertMatrixClose(tapeOutD, fastOutD, 1e-12);

            var fastF = new PowerSpectralDensitySelector<float>(nFeaturesToSelect: 4, lowFreqCutoff: band.Item1, highFreqCutoff: band.Item2);
            var fastOutF = fastF.FitTransform(xf);

            var tapeF = new PowerSpectralDensitySelector<float>(nFeaturesToSelect: 4, lowFreqCutoff: band.Item1, highFreqCutoff: band.Item2);
            Matrix<float> tapeOutF;
            using (new GradientTape<float>())
            {
                tapeOutF = tapeF.FitTransform(xf);
            }

            AssertVectorClose(tapeF.PSDScores, fastF.PSDScores, 1e-3f);
            Assert.Equal(tapeF.SelectedIndices, fastF.SelectedIndices);
            AssertMatrixClose(tapeOutF, fastOutF, 1e-5f);
        }
    }

    [Fact]
    public void GiniImpuritySelector_DirectCpuMatchesTapeFallback_DoubleAndFloat()
    {
        var x = MakeFeatureMatrix(96, 10, 8505);
        var y = MakeClassTarget(96, 3, 8515);
        var xf = ToFloatMatrix(x);
        var yf = ToFloatVector(y);

        var fastD = new GiniImpuritySelector<double>(nFeaturesToSelect: 4, nBins: 10);
        var fastOutD = fastD.FitTransform(x, y);

        var tapeD = new GiniImpuritySelector<double>(nFeaturesToSelect: 4, nBins: 10);
        Matrix<double> tapeOutD;
        using (new GradientTape<double>())
        {
            tapeOutD = tapeD.FitTransform(x, y);
        }

        AssertVectorClose(tapeD.GiniReductions, fastD.GiniReductions, 1e-10);
        Assert.Equal(tapeD.SelectedIndices, fastD.SelectedIndices);
        AssertMatrixClose(tapeOutD, fastOutD, 1e-12);

        var fastF = new GiniImpuritySelector<float>(nFeaturesToSelect: 4, nBins: 10);
        var fastOutF = fastF.FitTransform(xf, yf);

        var tapeF = new GiniImpuritySelector<float>(nFeaturesToSelect: 4, nBins: 10);
        Matrix<float> tapeOutF;
        using (new GradientTape<float>())
        {
            tapeOutF = tapeF.FitTransform(xf, yf);
        }

        AssertVectorClose(tapeF.GiniReductions, fastF.GiniReductions, 1e-4f);
        Assert.Equal(tapeF.SelectedIndices, fastF.SelectedIndices);
        AssertMatrixClose(tapeOutF, fastOutF, 1e-5f);
    }

    [Fact]
    public void InformationGainRatioSelector_DirectCpuMatchesTapeFallback_DoubleAndFloat()
    {
        var x = MakeFeatureMatrix(96, 10, 8506);
        var y = MakeClassTarget(96, 4, 8516);
        var xf = ToFloatMatrix(x);
        var yf = ToFloatVector(y);

        var fastD = new InformationGainRatioSelector<double>(nFeaturesToSelect: 4, nBins: 10);
        var fastOutD = fastD.FitTransform(x, y);

        var tapeD = new InformationGainRatioSelector<double>(nFeaturesToSelect: 4, nBins: 10);
        Matrix<double> tapeOutD;
        using (new GradientTape<double>())
        {
            tapeOutD = tapeD.FitTransform(x, y);
        }

        AssertVectorClose(tapeD.GainRatios, fastD.GainRatios, 1e-10);
        Assert.Equal(tapeD.SelectedIndices, fastD.SelectedIndices);
        AssertMatrixClose(tapeOutD, fastOutD, 1e-12);

        var fastF = new InformationGainRatioSelector<float>(nFeaturesToSelect: 4, nBins: 10);
        var fastOutF = fastF.FitTransform(xf, yf);

        var tapeF = new InformationGainRatioSelector<float>(nFeaturesToSelect: 4, nBins: 10);
        Matrix<float> tapeOutF;
        using (new GradientTape<float>())
        {
            tapeOutF = tapeF.FitTransform(xf, yf);
        }

        AssertVectorClose(tapeF.GainRatios, fastF.GainRatios, 1e-4f);
        Assert.Equal(tapeF.SelectedIndices, fastF.SelectedIndices);
        AssertMatrixClose(tapeOutF, fastOutF, 1e-5f);
    }

    [Fact]
    public void Wave85_Benchmarks_RawStopwatchAndGcAllocations()
    {
        var xLarge = MakeFeatureMatrix(256, 32, 8599);
        var yLarge = MakeClassTarget(256, 4, 8598);

        RunBench("PermutationEntropySelector(256x32,m=3)", () =>
        {
            var sel = new PermutationEntropySelector<double>(nFeaturesToSelect: 8, embeddingDimension: 3, delay: 1);
            return sel.FitTransform(xLarge).Rows;
        });

        RunBench("TsallisEntropySelector(256x32,q=2)", () =>
        {
            var sel = new TsallisEntropySelector<double>(nFeaturesToSelect: 8, q: 2.0, nBins: 16);
            return sel.FitTransform(xLarge).Rows;
        });

        RunBench("FourierMagnitudeSelector(256x32)", () =>
        {
            var sel = new FourierMagnitudeSelector<double>(nFeaturesToSelect: 8);
            return sel.FitTransform(xLarge).Rows;
        });

        RunBench("PowerSpectralDensitySelector(256x32,band=0.05..0.25)", () =>
        {
            var sel = new PowerSpectralDensitySelector<double>(nFeaturesToSelect: 8, lowFreqCutoff: 0.05, highFreqCutoff: 0.25);
            return sel.FitTransform(xLarge).Rows;
        });

        RunBench("GiniImpuritySelector(256x32,bins=12)", () =>
        {
            var sel = new GiniImpuritySelector<double>(nFeaturesToSelect: 8, nBins: 12);
            return sel.FitTransform(xLarge, yLarge).Rows;
        });

        RunBench("InformationGainRatioSelector(256x32,bins=12)", () =>
        {
            var sel = new InformationGainRatioSelector<double>(nFeaturesToSelect: 8, nBins: 12);
            return sel.FitTransform(xLarge, yLarge).Rows;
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
