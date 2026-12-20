using System;
using System.Diagnostics;
using System.Globalization;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Tests.Helpers;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using Xunit.Abstractions;
using MifsDouble = AiDotNet.Preprocessing.FeatureSelection.Filter.Multivariate.MIFS<double>;
using MifsFloat = AiDotNet.Preprocessing.FeatureSelection.Filter.Multivariate.MIFS<float>;
using GainRatioDouble = AiDotNet.Preprocessing.FeatureSelection.Filter.InformationTheory.GainRatio<double>;
using GainRatioFloat = AiDotNet.Preprocessing.FeatureSelection.Filter.InformationTheory.GainRatio<float>;
using UnivIgDouble = AiDotNet.Preprocessing.FeatureSelection.Filter.Univariate.InformationGain<double>;
using UnivIgFloat = AiDotNet.Preprocessing.FeatureSelection.Filter.Univariate.InformationGain<float>;
using UnivChiDouble = AiDotNet.Preprocessing.FeatureSelection.Filter.Univariate.ChiSquareTest<double>;
using UnivChiFloat = AiDotNet.Preprocessing.FeatureSelection.Filter.Univariate.ChiSquareTest<float>;
using StatAnovaDouble = AiDotNet.Preprocessing.FeatureSelection.Filter.Statistical.ANOVASelector<double>;
using StatAnovaFloat = AiDotNet.Preprocessing.FeatureSelection.Filter.Statistical.ANOVASelector<float>;
using StatMwuDouble = AiDotNet.Preprocessing.FeatureSelection.Filter.Statistical.MannWhitneyU<double>;
using StatMwuFloat = AiDotNet.Preprocessing.FeatureSelection.Filter.Statistical.MannWhitneyU<float>;

namespace AiDotNet.Tests.UnitTests.Performance;

public class BaseClassWave56HotpathTests
{
    private readonly ITestOutputHelper _output;

    public BaseClassWave56HotpathTests(ITestOutputHelper output)
    {
        _output = output;
    }

    private static (Matrix<double> X, Vector<double> Y) MakeClassData(int rows, int cols, int classes, int seed)
    {
        var rng = new Random(seed);
        var x = new Matrix<double>(rows, cols);
        var y = new Vector<double>(rows);
        ref double xRef = ref MemoryMarshal.GetReference(x.AsWritableSpan());
        ref double yRef = ref MemoryMarshal.GetReference(y.AsWritableSpan());
        for (int i = 0; i < rows; i++)
        {
            int cls = i % classes;
            Unsafe.Add(ref yRef, i) = cls;
            int rowOff = i * cols;
            for (int j = 0; j < cols; j++)
            {
                double val;
                if (j == 0)
                    val = cls * 2.2 + (rng.NextDouble() - 0.5) * 3.0;
                else if (j == 1)
                    val = (classes - 1 - cls) * 1.8 + (rng.NextDouble() - 0.5) * 3.4;
                else if (j == 2)
                    val = 5.0; // constant feature edge case
                else if (j < 8)
                    val = cls * (1.4 - j * 0.13) + (rng.NextDouble() - 0.5) * (2.5 + j * 0.3);
                else
                    val = (rng.NextDouble() - 0.5) * 4.0 + (cls == (j % classes) ? 0.4 : 0.0);
                Unsafe.Add(ref xRef, rowOff + j) = val;
            }
        }
        return (x, y);
    }

    private static Matrix<float> ToFloat(Matrix<double> m)
    {
        var r = new Matrix<float>(m.Rows, m.Columns);
        ref double src = ref MemoryMarshal.GetReference(m.AsSpan());
        ref float dst = ref MemoryMarshal.GetReference(r.AsWritableSpan());
        int n = m.Rows * m.Columns;
        for (int i = 0; i < n; i++)
            Unsafe.Add(ref dst, i) = (float)Unsafe.Add(ref src, i);
        return r;
    }

    private static Vector<float> ToFloat(Vector<double> v)
    {
        var r = new Vector<float>(v.Length);
        ref double src = ref MemoryMarshal.GetReference(v.AsSpan());
        ref float dst = ref MemoryMarshal.GetReference(r.AsWritableSpan());
        for (int i = 0; i < v.Length; i++)
            Unsafe.Add(ref dst, i) = (float)Unsafe.Add(ref src, i);
        return r;
    }

    private static void AssertVectorsClose(Vector<double>? expected, Vector<double>? actual, double tol = 1e-9)
    {
        Assert.NotNull(expected);
        Assert.NotNull(actual);
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
        {
            double diff = Math.Abs(expected[i] - actual[i]);
            Assert.True(diff <= tol, $"Index {i}: expected {expected[i]:G17}, actual {actual[i]:G17}, diff {diff:G6}");
        }
    }

    private static void AssertVectorsCloseFloat(Vector<float>? expected, Vector<float>? actual, float tol = 1e-4f)
    {
        Assert.NotNull(expected);
        Assert.NotNull(actual);
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
        {
            float diff = Math.Abs(expected[i] - actual[i]);
            Assert.True(diff <= tol, $"Index {i}: expected {expected[i]:G9}, actual {actual[i]:G9}, diff {diff:G6}");
        }
    }

    private static void AssertMatricesClose(Matrix<double> expected, Matrix<double> actual, double tol = 1e-12)
    {
        Assert.Equal(expected.Rows, actual.Rows);
        Assert.Equal(expected.Columns, actual.Columns);
        var eSpan = expected.AsSpan();
        var aSpan = actual.AsSpan();
        for (int i = 0; i < eSpan.Length; i++)
        {
            double diff = Math.Abs(eSpan[i] - aSpan[i]);
            Assert.True(diff <= tol, $"Flat index {i}: expected {eSpan[i]:G17}, actual {aSpan[i]:G17}");
        }
    }

    private static void AssertMatricesCloseFloat(Matrix<float> expected, Matrix<float> actual, float tol = 1e-5f)
    {
        Assert.Equal(expected.Rows, actual.Rows);
        Assert.Equal(expected.Columns, actual.Columns);
        var eSpan = expected.AsSpan();
        var aSpan = actual.AsSpan();
        for (int i = 0; i < eSpan.Length; i++)
        {
            float diff = Math.Abs(eSpan[i] - aSpan[i]);
            Assert.True(diff <= tol, $"Flat index {i}: expected {eSpan[i]:G9}, actual {aSpan[i]:G9}");
        }
    }

    [Fact]
    public void MultivariateMIFS_FitTransform_Parity()
    {
        var (x, y) = MakeClassData(96, 16, 3, 5601);

        var fast = new MifsDouble(nFeaturesToSelect: 6, nBins: 8, beta: 0.7);
        var fastOut = fast.FitTransform(x, y);

        var slow = new MifsDouble(nFeaturesToSelect: 6, nBins: 8, beta: 0.7);
        Matrix<double> slowOut;
        using (new GradientTape<double>())
        {
            slowOut = slow.FitTransform(x, y);
        }

        AssertVectorsClose(slow.RelevanceScores, fast.RelevanceScores, 1e-10);
        Assert.Equal(slow.SelectedIndices, fast.SelectedIndices);
        AssertMatricesClose(slowOut, fastOut);

        var xf = ToFloat(x);
        var yf = ToFloat(y);
        var fastF = new MifsFloat(nFeaturesToSelect: 6, nBins: 8, beta: 0.7);
        var fastOutF = fastF.FitTransform(xf, yf);
        var slowF = new MifsFloat(nFeaturesToSelect: 6, nBins: 8, beta: 0.7);
        Matrix<float> slowOutF;
        using (new GradientTape<float>())
        {
            slowOutF = slowF.FitTransform(xf, yf);
        }
        AssertVectorsCloseFloat(slowF.RelevanceScores, fastF.RelevanceScores, 1e-4f);
        Assert.Equal(slowF.SelectedIndices, fastF.SelectedIndices);
        AssertMatricesCloseFloat(slowOutF, fastOutF);
    }

    [Fact]
    public void InformationTheoryGainRatio_FitTransform_Parity()
    {
        var (x, y) = MakeClassData(96, 16, 3, 5602);

        var fast = new GainRatioDouble(nFeaturesToSelect: 6, nBins: 8);
        var fastOut = fast.FitTransform(x, y);

        var slow = new GainRatioDouble(nFeaturesToSelect: 6, nBins: 8);
        Matrix<double> slowOut;
        using (new GradientTape<double>())
        {
            slowOut = slow.FitTransform(x, y);
        }

        AssertVectorsClose(slow.InformationGains, fast.InformationGains, 1e-10);
        AssertVectorsClose(slow.IntrinsicValues, fast.IntrinsicValues, 1e-10);
        AssertVectorsClose(slow.GainRatios, fast.GainRatios, 1e-10);
        Assert.Equal(slow.SelectedIndices, fast.SelectedIndices);
        AssertMatricesClose(slowOut, fastOut);

        var xf = ToFloat(x);
        var yf = ToFloat(y);
        var fastF = new GainRatioFloat(nFeaturesToSelect: 6, nBins: 8);
        var fastOutF = fastF.FitTransform(xf, yf);
        var slowF = new GainRatioFloat(nFeaturesToSelect: 6, nBins: 8);
        Matrix<float> slowOutF;
        using (new GradientTape<float>())
        {
            slowOutF = slowF.FitTransform(xf, yf);
        }
        AssertVectorsCloseFloat(slowF.GainRatios, fastF.GainRatios, 1e-4f);
        Assert.Equal(slowF.SelectedIndices, fastF.SelectedIndices);
        AssertMatricesCloseFloat(slowOutF, fastOutF);
    }

    [Fact]
    public void UnivariateInformationGain_FitTransform_Parity()
    {
        var (x, y) = MakeClassData(96, 16, 3, 5603);

        var fast = new UnivIgDouble(nFeaturesToSelect: 6, nBins: 8, useGainRatio: true);
        var fastOut = fast.FitTransform(x, y);

        var slow = new UnivIgDouble(nFeaturesToSelect: 6, nBins: 8, useGainRatio: true);
        Matrix<double> slowOut;
        using (new GradientTape<double>())
        {
            slowOut = slow.FitTransform(x, y);
        }

        AssertVectorsClose(slow.Scores, fast.Scores, 1e-10);
        Assert.Equal(slow.SelectedIndices, fast.SelectedIndices);
        AssertMatricesClose(slowOut, fastOut);

        var xf = ToFloat(x);
        var yf = ToFloat(y);
        var fastF = new UnivIgFloat(nFeaturesToSelect: 6, nBins: 8, useGainRatio: false);
        var fastOutF = fastF.FitTransform(xf, yf);
        var slowF = new UnivIgFloat(nFeaturesToSelect: 6, nBins: 8, useGainRatio: false);
        Matrix<float> slowOutF;
        using (new GradientTape<float>())
        {
            slowOutF = slowF.FitTransform(xf, yf);
        }
        AssertVectorsCloseFloat(slowF.Scores, fastF.Scores, 1e-4f);
        Assert.Equal(slowF.SelectedIndices, fastF.SelectedIndices);
        AssertMatricesCloseFloat(slowOutF, fastOutF);
    }

    [Fact]
    public void UnivariateChiSquareTest_FitTransform_Parity()
    {
        var (x, y) = MakeClassData(96, 16, 4, 5604);

        var fast = new UnivChiDouble(nFeaturesToSelect: 6, pValueThreshold: 0.05, nBins: 8);
        var fastOut = fast.FitTransform(x, y);

        var slow = new UnivChiDouble(nFeaturesToSelect: 6, pValueThreshold: 0.05, nBins: 8);
        Matrix<double> slowOut;
        using (new GradientTape<double>())
        {
            slowOut = slow.FitTransform(x, y);
        }

        AssertVectorsClose(slow.ChiSquareStats, fast.ChiSquareStats, 1e-9);
        AssertVectorsClose(slow.PValues, fast.PValues, 1e-9);
        Assert.Equal(slow.SelectedIndices, fast.SelectedIndices);
        AssertMatricesClose(slowOut, fastOut);

        var xf = ToFloat(x);
        var yf = ToFloat(y);
        var fastF = new UnivChiFloat(nFeaturesToSelect: 6, pValueThreshold: 0.05, nBins: 8);
        var fastOutF = fastF.FitTransform(xf, yf);
        var slowF = new UnivChiFloat(nFeaturesToSelect: 6, pValueThreshold: 0.05, nBins: 8);
        Matrix<float> slowOutF;
        using (new GradientTape<float>())
        {
            slowOutF = slowF.FitTransform(xf, yf);
        }
        AssertVectorsCloseFloat(slowF.ChiSquareStats, fastF.ChiSquareStats, 1e-3f);
        AssertVectorsCloseFloat(slowF.PValues, fastF.PValues, 1e-3f);
        Assert.Equal(slowF.SelectedIndices, fastF.SelectedIndices);
        AssertMatricesCloseFloat(slowOutF, fastOutF);
    }

    [Fact]
    public void StatisticalANOVASelector_FitTransform_Parity()
    {
        var (x, y) = MakeClassData(96, 16, 4, 5605);

        var fast = new StatAnovaDouble(nFeaturesToSelect: 6);
        var fastOut = fast.FitTransform(x, y);

        var slow = new StatAnovaDouble(nFeaturesToSelect: 6);
        Matrix<double> slowOut;
        using (new GradientTape<double>())
        {
            slowOut = slow.FitTransform(x, y);
        }

        AssertVectorsClose(slow.FStatistics, fast.FStatistics, 1e-9);
        Assert.Equal(slow.SelectedIndices, fast.SelectedIndices);
        AssertMatricesClose(slowOut, fastOut);

        var xf = ToFloat(x);
        var yf = ToFloat(y);
        var fastF = new StatAnovaFloat(nFeaturesToSelect: 6);
        var fastOutF = fastF.FitTransform(xf, yf);
        var slowF = new StatAnovaFloat(nFeaturesToSelect: 6);
        Matrix<float> slowOutF;
        using (new GradientTape<float>())
        {
            slowOutF = slowF.FitTransform(xf, yf);
        }
        AssertVectorsCloseFloat(slowF.FStatistics, fastF.FStatistics, 1e-3f);
        Assert.Equal(slowF.SelectedIndices, fastF.SelectedIndices);
        AssertMatricesCloseFloat(slowOutF, fastOutF);
    }

    [Fact]
    public void StatisticalMannWhitneyU_FitTransform_Parity()
    {
        var (x, y) = MakeClassData(96, 16, 2, 5606);

        var fast = new StatMwuDouble(nFeaturesToSelect: 6, alpha: 0.05);
        var fastOut = fast.FitTransform(x, y);

        var slow = new StatMwuDouble(nFeaturesToSelect: 6, alpha: 0.05);
        Matrix<double> slowOut;
        using (new GradientTape<double>())
        {
            slowOut = slow.FitTransform(x, y);
        }

        AssertVectorsClose(slow.UStatistics, fast.UStatistics, 1e-9);
        AssertVectorsClose(slow.PValues, fast.PValues, 1e-9);
        Assert.Equal(slow.SelectedIndices, fast.SelectedIndices);
        AssertMatricesClose(slowOut, fastOut);

        var xf = ToFloat(x);
        var yf = ToFloat(y);
        var fastF = new StatMwuFloat(nFeaturesToSelect: 6, alpha: 0.05);
        var fastOutF = fastF.FitTransform(xf, yf);
        var slowF = new StatMwuFloat(nFeaturesToSelect: 6, alpha: 0.05);
        Matrix<float> slowOutF;
        using (new GradientTape<float>())
        {
            slowOutF = slowF.FitTransform(xf, yf);
        }
        AssertVectorsCloseFloat(slowF.UStatistics, fastF.UStatistics, 1e-3f);
        AssertVectorsCloseFloat(slowF.PValues, fastF.PValues, 1e-3f);
        Assert.Equal(slowF.SelectedIndices, fastF.SelectedIndices);
        AssertMatricesCloseFloat(slowOutF, fastOutF);
    }

    [Fact]
    public void Wave56_Benchmarks_Report()
    {
        var (xInfo, yInfo) = MakeClassData(512, 64, 4, 5610);
        var (xMulti, yMulti) = MakeClassData(1024, 64, 4, 5611);
        var (xBin, yBin) = MakeClassData(512, 64, 2, 5612);

        var r1 = RunBench("MultivariateMIFS.FitTransform", () => new MifsDouble(nFeaturesToSelect: 10, nBins: 10, beta: 1.0).FitTransform(xInfo, yInfo));
        Assert.Equal(xInfo.Rows, r1.Rows);
        Assert.Equal(10, r1.Columns);

        var r2 = RunBench("InformationTheoryGainRatio.FitTransform", () => new GainRatioDouble(nFeaturesToSelect: 10, nBins: 10).FitTransform(xMulti, yMulti));
        Assert.Equal(xMulti.Rows, r2.Rows);
        Assert.Equal(10, r2.Columns);

        var r3 = RunBench("UnivariateInformationGain.FitTransform", () => new UnivIgDouble(nFeaturesToSelect: 10, nBins: 10, useGainRatio: true).FitTransform(xMulti, yMulti));
        Assert.Equal(xMulti.Rows, r3.Rows);
        Assert.Equal(10, r3.Columns);

        var r4 = RunBench("UnivariateChiSquareTest.FitTransform", () => new UnivChiDouble(nFeaturesToSelect: 10, pValueThreshold: 0.05, nBins: 10).FitTransform(xMulti, yMulti));
        Assert.Equal(xMulti.Rows, r4.Rows);
        Assert.True(r4.Columns > 0);

        var r5 = RunBench("StatisticalANOVASelector.FitTransform", () => new StatAnovaDouble(nFeaturesToSelect: 10).FitTransform(xMulti, yMulti));
        Assert.Equal(xMulti.Rows, r5.Rows);
        Assert.Equal(10, r5.Columns);

        var r6 = RunBench("StatisticalMannWhitneyU.FitTransform", () => new StatMwuDouble(nFeaturesToSelect: 10, alpha: 0.05).FitTransform(xBin, yBin));
        Assert.Equal(xBin.Rows, r6.Rows);
        Assert.True(r6.Columns > 0);
    }

    private TResult RunBench<TResult>(string name, Func<TResult> action)
    {
        TResult result = action();
        result = action();

        const int runs = 7;
        var times = new double[runs];
        var allocs = new long[runs];
        double freq = Stopwatch.Frequency;

        for (int r = 0; r < runs; r++)
        {
            long b0 = AllocationMeter.GetAllocatedBytes();
            long t0 = Stopwatch.GetTimestamp();
            result = action();
            long t1 = Stopwatch.GetTimestamp();
            long b1 = AllocationMeter.GetAllocatedBytes();
            times[r] = (t1 - t0) * 1000.0 / freq;
            allocs[r] = b1 - b0;
        }

        Array.Sort(times);
        Array.Sort(allocs);
        double medMs = times[runs / 2];
        long medBytes = allocs[runs / 2];
        _output.WriteLine(string.Format(
            CultureInfo.InvariantCulture,
            "WAVE56_BENCH|{0}|{1:F4}|{2}",
            name, medMs, medBytes));
        return result;
    }
}
