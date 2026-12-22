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
using SymUncDouble = AiDotNet.Preprocessing.FeatureSelection.Filter.SymmetricUncertainty<double>;
using SymUncFloat = AiDotNet.Preprocessing.FeatureSelection.Filter.SymmetricUncertainty<float>;
using CovDouble = AiDotNet.Preprocessing.FeatureSelection.Filter.CoefficientOfVariation<double>;
using CovFloat = AiDotNet.Preprocessing.FeatureSelection.Filter.CoefficientOfVariation<float>;
using UnivKwhDouble = AiDotNet.Preprocessing.FeatureSelection.Filter.Univariate.KruskalWallisH<double>;
using UnivKwhFloat = AiDotNet.Preprocessing.FeatureSelection.Filter.Univariate.KruskalWallisH<float>;
using UnivKwDouble = AiDotNet.Preprocessing.FeatureSelection.Filter.Univariate.KruskalWallis<double>;
using UnivKwFloat = AiDotNet.Preprocessing.FeatureSelection.Filter.Univariate.KruskalWallis<float>;
using PearsonDouble = AiDotNet.Preprocessing.FeatureSelection.Filter.PearsonCorrelation<double>;
using PearsonFloat = AiDotNet.Preprocessing.FeatureSelection.Filter.PearsonCorrelation<float>;
using WilcoxonDouble = AiDotNet.Preprocessing.FeatureSelection.Filter.Statistical.WilcoxonSignedRank<double>;
using WilcoxonFloat = AiDotNet.Preprocessing.FeatureSelection.Filter.Statistical.WilcoxonSignedRank<float>;

namespace AiDotNet.Tests.UnitTests.Performance;

public class BaseClassWave58HotpathTests
{
    private readonly ITestOutputHelper _output;

    public BaseClassWave58HotpathTests(ITestOutputHelper output)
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

    private static (Matrix<double> X, Vector<double> Y) MakeContinuousData(int rows, int cols, int seed)
    {
        var rng = new Random(seed);
        var x = new Matrix<double>(rows, cols);
        var y = new Vector<double>(rows);
        ref double xRef = ref MemoryMarshal.GetReference(x.AsWritableSpan());
        ref double yRef = ref MemoryMarshal.GetReference(y.AsWritableSpan());
        for (int i = 0; i < rows; i++)
        {
            double baseY = (rng.NextDouble() - 0.5) * 4.0 + 2.0;
            Unsafe.Add(ref yRef, i) = baseY;
            int rowOff = i * cols;
            for (int j = 0; j < cols; j++)
            {
                double val;
                if (j == 0) val = baseY * 1.4 + 1.0 + (rng.NextDouble() - 0.5) * 0.6;
                else if (j == 1) val = -baseY * 0.9 + 3.0 + (rng.NextDouble() - 0.5) * 0.9;
                else if (j == 2) val = 4.0; // constant feature
                else if (j < 6) val = baseY + (j - 2) * 0.35 + (rng.NextDouble() - 0.5) * 2.0;
                else val = (rng.NextDouble() - 0.5) * 4.0 + (j % 3 + 1.0);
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
    public void FilterSymmetricUncertainty_FitTransform_Parity()
    {
        var (x, y) = MakeContinuousData(96, 16, 5801);

        var fast = new SymUncDouble(nFeaturesToSelect: 6, nBins: 8);
        var fastOut = fast.FitTransform(x, y);

        var slow = new SymUncDouble(nFeaturesToSelect: 6, nBins: 8);
        Matrix<double> slowOut;
        using (new GradientTape<double>())
        {
            slowOut = slow.FitTransform(x, y);
        }

        AssertVectorsClose(slow.UncertaintyScores, fast.UncertaintyScores, 1e-10);
        Assert.Equal(slow.SelectedIndices, fast.SelectedIndices);
        AssertMatricesClose(slowOut, fastOut);

        var xf = ToFloat(x);
        var yf = ToFloat(y);
        var fastF = new SymUncFloat(nFeaturesToSelect: 6, nBins: 8);
        var fastOutF = fastF.FitTransform(xf, yf);
        var slowF = new SymUncFloat(nFeaturesToSelect: 6, nBins: 8);
        Matrix<float> slowOutF;
        using (new GradientTape<float>())
        {
            slowOutF = slowF.FitTransform(xf, yf);
        }
        AssertVectorsCloseFloat(slowF.UncertaintyScores, fastF.UncertaintyScores, 1e-4f);
        Assert.Equal(slowF.SelectedIndices, fastF.SelectedIndices);
        AssertMatricesCloseFloat(slowOutF, fastOutF);
    }

    [Fact]
    public void FilterCoefficientOfVariation_FitTransform_Parity()
    {
        var (x, _) = MakeContinuousData(96, 16, 5802);

        var fast = new CovDouble(nFeaturesToSelect: 6, minCV: 0.1);
        var fastOut = fast.FitTransform(x);

        var slow = new CovDouble(nFeaturesToSelect: 6, minCV: 0.1);
        Matrix<double> slowOut;
        using (new GradientTape<double>())
        {
            slowOut = slow.FitTransform(x);
        }

        AssertVectorsClose(slow.CVValues, fast.CVValues, 1e-10);
        Assert.Equal(slow.SelectedIndices, fast.SelectedIndices);
        AssertMatricesClose(slowOut, fastOut);

        var xf = ToFloat(x);
        var fastF = new CovFloat(nFeaturesToSelect: 6, minCV: 0.1);
        var fastOutF = fastF.FitTransform(xf);
        var slowF = new CovFloat(nFeaturesToSelect: 6, minCV: 0.1);
        Matrix<float> slowOutF;
        using (new GradientTape<float>())
        {
            slowOutF = slowF.FitTransform(xf);
        }
        AssertVectorsCloseFloat(slowF.CVValues, fastF.CVValues, 1e-4f);
        Assert.Equal(slowF.SelectedIndices, fastF.SelectedIndices);
        AssertMatricesCloseFloat(slowOutF, fastOutF);
    }

    [Fact]
    public void UnivariateKruskalWallisH_FitTransform_Parity()
    {
        var (x, y) = MakeClassData(96, 16, 4, 5803);

        var fast = new UnivKwhDouble(nFeaturesToSelect: 6);
        var fastOut = fast.FitTransform(x, y);

        var slow = new UnivKwhDouble(nFeaturesToSelect: 6);
        Matrix<double> slowOut;
        using (new GradientTape<double>())
        {
            slowOut = slow.FitTransform(x, y);
        }

        AssertVectorsClose(slow.HStatistics, fast.HStatistics, 1e-9);
        AssertVectorsClose(slow.PValues, fast.PValues, 1e-9);
        Assert.Equal(slow.SelectedIndices, fast.SelectedIndices);
        AssertMatricesClose(slowOut, fastOut);

        var xf = ToFloat(x);
        var yf = ToFloat(y);
        var fastF = new UnivKwhFloat(nFeaturesToSelect: 6);
        var fastOutF = fastF.FitTransform(xf, yf);
        var slowF = new UnivKwhFloat(nFeaturesToSelect: 6);
        Matrix<float> slowOutF;
        using (new GradientTape<float>())
        {
            slowOutF = slowF.FitTransform(xf, yf);
        }
        AssertVectorsCloseFloat(slowF.HStatistics, fastF.HStatistics, 1e-3f);
        AssertVectorsCloseFloat(slowF.PValues, fastF.PValues, 1e-3f);
        Assert.Equal(slowF.SelectedIndices, fastF.SelectedIndices);
        AssertMatricesCloseFloat(slowOutF, fastOutF);
    }

    [Fact]
    public void UnivariateKruskalWallis_FitTransform_Parity()
    {
        var (x, y) = MakeClassData(96, 16, 4, 5804);

        var fast = new UnivKwDouble(nFeaturesToSelect: 6);
        var fastOut = fast.FitTransform(x, y);

        var slow = new UnivKwDouble(nFeaturesToSelect: 6);
        Matrix<double> slowOut;
        using (new GradientTape<double>())
        {
            slowOut = slow.FitTransform(x, y);
        }

        AssertVectorsClose(slow.HStatistics, fast.HStatistics, 1e-9);
        AssertVectorsClose(slow.PValues, fast.PValues, 1e-9);
        Assert.Equal(slow.SelectedIndices, fast.SelectedIndices);
        AssertMatricesClose(slowOut, fastOut);

        var xf = ToFloat(x);
        var yf = ToFloat(y);
        var fastF = new UnivKwFloat(nFeaturesToSelect: 6);
        var fastOutF = fastF.FitTransform(xf, yf);
        var slowF = new UnivKwFloat(nFeaturesToSelect: 6);
        Matrix<float> slowOutF;
        using (new GradientTape<float>())
        {
            slowOutF = slowF.FitTransform(xf, yf);
        }
        AssertVectorsCloseFloat(slowF.HStatistics, fastF.HStatistics, 1e-3f);
        AssertVectorsCloseFloat(slowF.PValues, fastF.PValues, 1e-3f);
        Assert.Equal(slowF.SelectedIndices, fastF.SelectedIndices);
        AssertMatricesCloseFloat(slowOutF, fastOutF);
    }

    [Fact]
    public void FilterPearsonCorrelation_FitTransform_Parity()
    {
        var (x, y) = MakeContinuousData(96, 16, 5805);

        var fast = new PearsonDouble(nFeaturesToSelect: 6, minCorrelation: 0.1);
        var fastOut = fast.FitTransform(x, y);

        var slow = new PearsonDouble(nFeaturesToSelect: 6, minCorrelation: 0.1);
        Matrix<double> slowOut;
        using (new GradientTape<double>())
        {
            slowOut = slow.FitTransform(x, y);
        }

        AssertVectorsClose(slow.Correlations, fast.Correlations, 1e-10);
        Assert.Equal(slow.SelectedIndices, fast.SelectedIndices);
        AssertMatricesClose(slowOut, fastOut);

        var xf = ToFloat(x);
        var yf = ToFloat(y);
        var fastF = new PearsonFloat(nFeaturesToSelect: 6, minCorrelation: 0.1);
        var fastOutF = fastF.FitTransform(xf, yf);
        var slowF = new PearsonFloat(nFeaturesToSelect: 6, minCorrelation: 0.1);
        Matrix<float> slowOutF;
        using (new GradientTape<float>())
        {
            slowOutF = slowF.FitTransform(xf, yf);
        }
        AssertVectorsCloseFloat(slowF.Correlations, fastF.Correlations, 1e-4f);
        Assert.Equal(slowF.SelectedIndices, fastF.SelectedIndices);
        AssertMatricesCloseFloat(slowOutF, fastOutF);
    }

    [Fact]
    public void StatisticalWilcoxonSignedRank_FitTransform_Parity()
    {
        var (x, y) = MakeContinuousData(96, 16, 5806);

        var fast = new WilcoxonDouble(nFeaturesToSelect: 6, alpha: 0.05);
        var fastOut = fast.FitTransform(x, y);

        var slow = new WilcoxonDouble(nFeaturesToSelect: 6, alpha: 0.05);
        Matrix<double> slowOut;
        using (new GradientTape<double>())
        {
            slowOut = slow.FitTransform(x, y);
        }

        AssertVectorsClose(slow.WStatistics, fast.WStatistics, 1e-9);
        AssertVectorsClose(slow.PValues, fast.PValues, 1e-9);
        Assert.Equal(slow.SelectedIndices, fast.SelectedIndices);
        AssertMatricesClose(slowOut, fastOut);

        var xf = ToFloat(x);
        var yf = ToFloat(y);
        var fastF = new WilcoxonFloat(nFeaturesToSelect: 6, alpha: 0.05);
        var fastOutF = fastF.FitTransform(xf, yf);
        var slowF = new WilcoxonFloat(nFeaturesToSelect: 6, alpha: 0.05);
        Matrix<float> slowOutF;
        using (new GradientTape<float>())
        {
            slowOutF = slowF.FitTransform(xf, yf);
        }
        AssertVectorsCloseFloat(slowF.WStatistics, fastF.WStatistics, 1e-3f);
        AssertVectorsCloseFloat(slowF.PValues, fastF.PValues, 1e-3f);
        Assert.Equal(slowF.SelectedIndices, fastF.SelectedIndices);
        AssertMatricesCloseFloat(slowOutF, fastOutF);
    }

    [Fact]
    public void Wave58_Benchmarks_Report()
    {
        var (xCont, yCont) = MakeContinuousData(512, 64, 5810);
        var (xMulti, yMulti) = MakeClassData(512, 64, 4, 5811);

        RunBench("FilterSymmetricUncertainty.FitTransform", () => new SymUncDouble(nFeaturesToSelect: 10, nBins: 10).FitTransform(xCont, yCont));
        RunBench("FilterCoefficientOfVariation.FitTransform", () => new CovDouble(nFeaturesToSelect: 10, minCV: 0.05).FitTransform(xCont));
        RunBench("UnivariateKruskalWallisH.FitTransform", () => new UnivKwhDouble(nFeaturesToSelect: 10).FitTransform(xMulti, yMulti));
        RunBench("UnivariateKruskalWallis.FitTransform", () => new UnivKwDouble(nFeaturesToSelect: 10).FitTransform(xMulti, yMulti));
        RunBench("FilterPearsonCorrelation.FitTransform", () => new PearsonDouble(nFeaturesToSelect: 10, minCorrelation: 0.05).FitTransform(xCont, yCont));
        RunBench("StatisticalWilcoxonSignedRank.FitTransform", () => new WilcoxonDouble(nFeaturesToSelect: 10, alpha: 0.05).FitTransform(xCont, yCont));
    }

    private void RunBench(string name, Action action)
    {
        for (int w = 0; w < 2; w++) action();

        const int runs = 7;
        var times = new double[runs];
        var allocs = new long[runs];
        double freq = Stopwatch.Frequency;

        for (int r = 0; r < runs; r++)
        {
            long b0 = AllocationMeter.GetAllocatedBytes();
            long t0 = Stopwatch.GetTimestamp();
            action();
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
            "WAVE58_BENCH|{0}|{1:F4}|{2}",
            name, medMs, medBytes));
    }
}
