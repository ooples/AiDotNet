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
using SpearmanDouble = AiDotNet.Preprocessing.FeatureSelection.Filter.SpearmanCorrelation<double>;
using SpearmanFloat = AiDotNet.Preprocessing.FeatureSelection.Filter.SpearmanCorrelation<float>;
using IcapDouble = AiDotNet.Preprocessing.FeatureSelection.Filter.Multivariate.ICAP<double>;
using IcapFloat = AiDotNet.Preprocessing.FeatureSelection.Filter.Multivariate.ICAP<float>;
using MultiMrmrDouble = AiDotNet.Preprocessing.FeatureSelection.Filter.Multivariate.MRMR<double>;
using MultiMrmrFloat = AiDotNet.Preprocessing.FeatureSelection.Filter.Multivariate.MRMR<float>;
using InfoCmimDouble = AiDotNet.Preprocessing.FeatureSelection.Filter.InformationTheory.CMIM<double>;
using InfoCmimFloat = AiDotNet.Preprocessing.FeatureSelection.Filter.InformationTheory.CMIM<float>;
using InfoJmiDouble = AiDotNet.Preprocessing.FeatureSelection.Filter.InformationTheory.JMI<double>;
using InfoJmiFloat = AiDotNet.Preprocessing.FeatureSelection.Filter.InformationTheory.JMI<float>;
using StatKwDouble = AiDotNet.Preprocessing.FeatureSelection.Filter.Statistical.KruskalWallis<double>;
using StatKwFloat = AiDotNet.Preprocessing.FeatureSelection.Filter.Statistical.KruskalWallis<float>;

namespace AiDotNet.Tests.UnitTests.Performance;

public class BaseClassWave57HotpathTests
{
    private readonly ITestOutputHelper _output;

    public BaseClassWave57HotpathTests(ITestOutputHelper output)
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

    private static (Matrix<double> X, Vector<double> Y) MakeMonotonicData(int rows, int cols, int seed)
    {
        var rng = new Random(seed);
        var x = new Matrix<double>(rows, cols);
        var y = new Vector<double>(rows);
        ref double xRef = ref MemoryMarshal.GetReference(x.AsWritableSpan());
        ref double yRef = ref MemoryMarshal.GetReference(y.AsWritableSpan());
        for (int i = 0; i < rows; i++)
        {
            double t = (i + 0.5) / rows;
            double yVal = t * t * 10.0 + (rng.NextDouble() - 0.5) * 0.6;
            Unsafe.Add(ref yRef, i) = yVal;
            int rowOff = i * cols;
            for (int j = 0; j < cols; j++)
            {
                double val;
                if (j == 0) val = Math.Exp(t * 2.0) + (rng.NextDouble() - 0.5) * 0.5;
                else if (j == 1) val = -t * 5.0 + (rng.NextDouble() - 0.5) * 0.8;
                else if (j == 2) val = 4.0; // constant feature
                else if (j < 6) val = t * (4.0 - j * 0.5) + (rng.NextDouble() - 0.5) * 1.8;
                else val = (rng.NextDouble() - 0.5) * 6.0;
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
    public void FilterSpearmanCorrelation_FitTransform_Parity()
    {
        var (x, y) = MakeMonotonicData(96, 16, 5701);

        var fast = new SpearmanDouble(nFeaturesToSelect: 6, minCorrelation: 0.1);
        var fastOut = fast.FitTransform(x, y);

        var slow = new SpearmanDouble(nFeaturesToSelect: 6, minCorrelation: 0.1);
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
        var fastF = new SpearmanFloat(nFeaturesToSelect: 6, minCorrelation: 0.1);
        var fastOutF = fastF.FitTransform(xf, yf);
        var slowF = new SpearmanFloat(nFeaturesToSelect: 6, minCorrelation: 0.1);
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
    public void MultivariateICAP_FitTransform_Parity()
    {
        var (x, y) = MakeClassData(96, 16, 3, 5702);

        var fast = new IcapDouble(nFeaturesToSelect: 6, nBins: 8);
        var fastOut = fast.FitTransform(x, y);

        var slow = new IcapDouble(nFeaturesToSelect: 6, nBins: 8);
        Matrix<double> slowOut;
        using (new GradientTape<double>())
        {
            slowOut = slow.FitTransform(x, y);
        }

        AssertVectorsClose(slow.ICAPScores, fast.ICAPScores, 1e-10);
        Assert.Equal(slow.SelectedIndices, fast.SelectedIndices);
        AssertMatricesClose(slowOut, fastOut);

        var xf = ToFloat(x);
        var yf = ToFloat(y);
        var fastF = new IcapFloat(nFeaturesToSelect: 6, nBins: 8);
        var fastOutF = fastF.FitTransform(xf, yf);
        var slowF = new IcapFloat(nFeaturesToSelect: 6, nBins: 8);
        Matrix<float> slowOutF;
        using (new GradientTape<float>())
        {
            slowOutF = slowF.FitTransform(xf, yf);
        }
        AssertVectorsCloseFloat(slowF.ICAPScores, fastF.ICAPScores, 1e-4f);
        Assert.Equal(slowF.SelectedIndices, fastF.SelectedIndices);
        AssertMatricesCloseFloat(slowOutF, fastOutF);
    }

    [Fact]
    public void MultivariateMRMR_FitTransform_Parity()
    {
        var (x, y) = MakeClassData(96, 16, 3, 5703);

        var fast = new MultiMrmrDouble(nFeaturesToSelect: 6, nBins: 8);
        var fastOut = fast.FitTransform(x, y);

        var slow = new MultiMrmrDouble(nFeaturesToSelect: 6, nBins: 8);
        Matrix<double> slowOut;
        using (new GradientTape<double>())
        {
            slowOut = slow.FitTransform(x, y);
        }

        AssertVectorsClose(slow.MRMRScores, fast.MRMRScores, 1e-10);
        Assert.Equal(slow.SelectedIndices, fast.SelectedIndices);
        AssertMatricesClose(slowOut, fastOut);

        var xf = ToFloat(x);
        var yf = ToFloat(y);
        var fastF = new MultiMrmrFloat(nFeaturesToSelect: 6, nBins: 8);
        var fastOutF = fastF.FitTransform(xf, yf);
        var slowF = new MultiMrmrFloat(nFeaturesToSelect: 6, nBins: 8);
        Matrix<float> slowOutF;
        using (new GradientTape<float>())
        {
            slowOutF = slowF.FitTransform(xf, yf);
        }
        AssertVectorsCloseFloat(slowF.MRMRScores, fastF.MRMRScores, 1e-4f);
        Assert.Equal(slowF.SelectedIndices, fastF.SelectedIndices);
        AssertMatricesCloseFloat(slowOutF, fastOutF);
    }

    [Fact]
    public void InformationTheoryCMIM_FitTransform_Parity()
    {
        var (x, y) = MakeClassData(96, 16, 3, 5704);

        var fast = new InfoCmimDouble(nFeaturesToSelect: 6, nBins: 8);
        var fastOut = fast.FitTransform(x, y);

        var slow = new InfoCmimDouble(nFeaturesToSelect: 6, nBins: 8);
        Matrix<double> slowOut;
        using (new GradientTape<double>())
        {
            slowOut = slow.FitTransform(x, y);
        }

        AssertVectorsClose(slow.MIScores, fast.MIScores, 1e-10);
        AssertVectorsClose(slow.CMIMScores, fast.CMIMScores, 1e-10);
        Assert.Equal(slow.SelectedIndices, fast.SelectedIndices);
        AssertMatricesClose(slowOut, fastOut);

        var xf = ToFloat(x);
        var yf = ToFloat(y);
        var fastF = new InfoCmimFloat(nFeaturesToSelect: 6, nBins: 8);
        var fastOutF = fastF.FitTransform(xf, yf);
        var slowF = new InfoCmimFloat(nFeaturesToSelect: 6, nBins: 8);
        Matrix<float> slowOutF;
        using (new GradientTape<float>())
        {
            slowOutF = slowF.FitTransform(xf, yf);
        }
        AssertVectorsCloseFloat(slowF.MIScores, fastF.MIScores, 1e-4f);
        AssertVectorsCloseFloat(slowF.CMIMScores, fastF.CMIMScores, 1e-4f);
        Assert.Equal(slowF.SelectedIndices, fastF.SelectedIndices);
        AssertMatricesCloseFloat(slowOutF, fastOutF);
    }

    [Fact]
    public void InformationTheoryJMI_FitTransform_Parity()
    {
        var (x, y) = MakeClassData(96, 16, 3, 5705);

        var fast = new InfoJmiDouble(nFeaturesToSelect: 6, nBins: 8);
        var fastOut = fast.FitTransform(x, y);

        var slow = new InfoJmiDouble(nFeaturesToSelect: 6, nBins: 8);
        Matrix<double> slowOut;
        using (new GradientTape<double>())
        {
            slowOut = slow.FitTransform(x, y);
        }

        AssertVectorsClose(slow.JMIScores, fast.JMIScores, 1e-10);
        Assert.Equal(slow.SelectedIndices, fast.SelectedIndices);
        AssertMatricesClose(slowOut, fastOut);

        var xf = ToFloat(x);
        var yf = ToFloat(y);
        var fastF = new InfoJmiFloat(nFeaturesToSelect: 6, nBins: 8);
        var fastOutF = fastF.FitTransform(xf, yf);
        var slowF = new InfoJmiFloat(nFeaturesToSelect: 6, nBins: 8);
        Matrix<float> slowOutF;
        using (new GradientTape<float>())
        {
            slowOutF = slowF.FitTransform(xf, yf);
        }
        AssertVectorsCloseFloat(slowF.JMIScores, fastF.JMIScores, 1e-4f);
        Assert.Equal(slowF.SelectedIndices, fastF.SelectedIndices);
        AssertMatricesCloseFloat(slowOutF, fastOutF);
    }

    [Fact]
    public void StatisticalKruskalWallis_FitTransform_Parity()
    {
        var (x, y) = MakeClassData(96, 16, 4, 5706);

        var fast = new StatKwDouble(nFeaturesToSelect: 6);
        var fastOut = fast.FitTransform(x, y);

        var slow = new StatKwDouble(nFeaturesToSelect: 6);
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
        var fastF = new StatKwFloat(nFeaturesToSelect: 6);
        var fastOutF = fastF.FitTransform(xf, yf);
        var slowF = new StatKwFloat(nFeaturesToSelect: 6);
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
    public void Wave57_Benchmarks_Report()
    {
        var (xMono, yMono) = MakeMonotonicData(512, 64, 5710);
        var (xInfo, yInfo) = MakeClassData(512, 64, 4, 5711);

        RunBench("FilterSpearmanCorrelation.FitTransform", () => new SpearmanDouble(nFeaturesToSelect: 10, minCorrelation: 0.05).FitTransform(xMono, yMono));
        RunBench("MultivariateICAP.FitTransform", () => new IcapDouble(nFeaturesToSelect: 10, nBins: 10).FitTransform(xInfo, yInfo));
        RunBench("MultivariateMRMR.FitTransform", () => new MultiMrmrDouble(nFeaturesToSelect: 10, nBins: 10).FitTransform(xInfo, yInfo));
        RunBench("InformationTheoryCMIM.FitTransform", () => new InfoCmimDouble(nFeaturesToSelect: 10, nBins: 10).FitTransform(xInfo, yInfo));
        RunBench("InformationTheoryJMI.FitTransform", () => new InfoJmiDouble(nFeaturesToSelect: 10, nBins: 10).FitTransform(xInfo, yInfo));
        RunBench("StatisticalKruskalWallis.FitTransform", () => new StatKwDouble(nFeaturesToSelect: 10).FitTransform(xInfo, yInfo));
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
            "WAVE57_BENCH|{0}|{1:F4}|{2}",
            name, medMs, medBytes));
    }
}
