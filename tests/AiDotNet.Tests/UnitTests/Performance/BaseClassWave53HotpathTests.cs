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
using FcbfDouble = AiDotNet.Preprocessing.FeatureSelection.Filter.Multivariate.FCBF<double>;
using FcbfFloat = AiDotNet.Preprocessing.FeatureSelection.Filter.Multivariate.FCBF<float>;
using DisrDouble = AiDotNet.Preprocessing.FeatureSelection.Filter.Multivariate.DISR<double>;
using DisrFloat = AiDotNet.Preprocessing.FeatureSelection.Filter.Multivariate.DISR<float>;
using CmimDouble = AiDotNet.Preprocessing.FeatureSelection.Filter.Multivariate.CMIM<double>;
using CmimFloat = AiDotNet.Preprocessing.FeatureSelection.Filter.Multivariate.CMIM<float>;
using CifeDouble = AiDotNet.Preprocessing.FeatureSelection.Filter.InformationTheory.CIFE<double>;
using CifeFloat = AiDotNet.Preprocessing.FeatureSelection.Filter.InformationTheory.CIFE<float>;
using ReliefDouble = AiDotNet.Preprocessing.FeatureSelection.Filter.Relief.Relief<double>;
using ReliefFloat = AiDotNet.Preprocessing.FeatureSelection.Filter.Relief.Relief<float>;
using KwDouble = AiDotNet.Preprocessing.FeatureSelection.Filter.Univariate.KruskalWallisTest<double>;
using KwFloat = AiDotNet.Preprocessing.FeatureSelection.Filter.Univariate.KruskalWallisTest<float>;

namespace AiDotNet.Tests.UnitTests.Performance;

public class BaseClassWave53HotpathTests
{
    private readonly ITestOutputHelper _output;

    public BaseClassWave53HotpathTests(ITestOutputHelper output)
    {
        _output = output;
    }

    private static (Matrix<double> X, Vector<double> Y) MakeMulticlassData(int rows, int cols, int classes, int seed)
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
                    val = cls * 2.2 + (rng.NextDouble() - 0.5) * 3.2;
                else if (j == 1)
                    val = (classes - 1 - cls) * 1.9 + (rng.NextDouble() - 0.5) * 3.6;
                else if (j == 2)
                    val = 5.0; // constant feature edge case
                else if (j < 8)
                    val = cls * (1.5 - j * 0.14) + (rng.NextDouble() - 0.5) * (2.6 + j * 0.35);
                else
                    val = (rng.NextDouble() - 0.5) * 4.0 + (cls == (j % classes) ? 0.45 : 0.0);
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
    public void MultivariateFCBF_FitTransform_Parity()
    {
        var (x, y) = MakeMulticlassData(96, 16, 3, 5301);

        var fast = new FcbfDouble(threshold: 0.05);
        var fastOut = fast.FitTransform(x, y);

        var slow = new FcbfDouble(threshold: 0.05);
        Matrix<double> slowOut;
        using (new GradientTape<double>())
        {
            slowOut = slow.FitTransform(x, y);
        }

        AssertVectorsClose(slow.SymmetricalUncertainties, fast.SymmetricalUncertainties, 1e-10);
        Assert.Equal(slow.SelectedIndices, fast.SelectedIndices);
        AssertMatricesClose(slowOut, fastOut);

        var xf = ToFloat(x);
        var yf = ToFloat(y);
        var fastF = new FcbfFloat(threshold: 0.05);
        var fastOutF = fastF.FitTransform(xf, yf);
        var slowF = new FcbfFloat(threshold: 0.05);
        Matrix<float> slowOutF;
        using (new GradientTape<float>())
        {
            slowOutF = slowF.FitTransform(xf, yf);
        }
        AssertVectorsCloseFloat(slowF.SymmetricalUncertainties, fastF.SymmetricalUncertainties, 1e-4f);
        Assert.Equal(slowF.SelectedIndices, fastF.SelectedIndices);
        AssertMatricesCloseFloat(slowOutF, fastOutF);
    }

    [Fact]
    public void MultivariateDISR_FitTransform_Parity()
    {
        var (x, y) = MakeMulticlassData(96, 16, 3, 5302);

        var fast = new DisrDouble(nFeaturesToSelect: 6, nBins: 8);
        var fastOut = fast.FitTransform(x, y);

        var slow = new DisrDouble(nFeaturesToSelect: 6, nBins: 8);
        Matrix<double> slowOut;
        using (new GradientTape<double>())
        {
            slowOut = slow.FitTransform(x, y);
        }

        AssertVectorsClose(slow.RelevanceScores, fast.RelevanceScores, 1e-10);
        AssertVectorsClose(slow.DisrScores, fast.DisrScores, 1e-10);
        Assert.Equal(slow.SelectedIndices, fast.SelectedIndices);
        AssertMatricesClose(slowOut, fastOut);

        var xf = ToFloat(x);
        var yf = ToFloat(y);
        var fastF = new DisrFloat(nFeaturesToSelect: 6, nBins: 8);
        var fastOutF = fastF.FitTransform(xf, yf);
        var slowF = new DisrFloat(nFeaturesToSelect: 6, nBins: 8);
        Matrix<float> slowOutF;
        using (new GradientTape<float>())
        {
            slowOutF = slowF.FitTransform(xf, yf);
        }
        AssertVectorsCloseFloat(slowF.RelevanceScores, fastF.RelevanceScores, 1e-4f);
        AssertVectorsCloseFloat(slowF.DisrScores, fastF.DisrScores, 1e-4f);
        Assert.Equal(slowF.SelectedIndices, fastF.SelectedIndices);
        AssertMatricesCloseFloat(slowOutF, fastOutF);
    }

    [Fact]
    public void MultivariateCMIM_FitTransform_Parity()
    {
        var (x, y) = MakeMulticlassData(96, 16, 3, 5303);

        var fast = new CmimDouble(nFeaturesToSelect: 6, nBins: 8);
        var fastOut = fast.FitTransform(x, y);

        var slow = new CmimDouble(nFeaturesToSelect: 6, nBins: 8);
        Matrix<double> slowOut;
        using (new GradientTape<double>())
        {
            slowOut = slow.FitTransform(x, y);
        }

        AssertVectorsClose(slow.RelevanceScores, fast.RelevanceScores, 1e-10);
        AssertVectorsClose(slow.CmimScores, fast.CmimScores, 1e-10);
        Assert.Equal(slow.SelectedIndices, fast.SelectedIndices);
        AssertMatricesClose(slowOut, fastOut);

        var xf = ToFloat(x);
        var yf = ToFloat(y);
        var fastF = new CmimFloat(nFeaturesToSelect: 6, nBins: 8);
        var fastOutF = fastF.FitTransform(xf, yf);
        var slowF = new CmimFloat(nFeaturesToSelect: 6, nBins: 8);
        Matrix<float> slowOutF;
        using (new GradientTape<float>())
        {
            slowOutF = slowF.FitTransform(xf, yf);
        }
        AssertVectorsCloseFloat(slowF.RelevanceScores, fastF.RelevanceScores, 1e-4f);
        AssertVectorsCloseFloat(slowF.CmimScores, fastF.CmimScores, 1e-4f);
        Assert.Equal(slowF.SelectedIndices, fastF.SelectedIndices);
        AssertMatricesCloseFloat(slowOutF, fastOutF);
    }

    [Fact]
    public void InformationTheoryCIFE_FitTransform_Parity()
    {
        var (x, y) = MakeMulticlassData(96, 16, 3, 5304);

        var fast = new CifeDouble(nFeaturesToSelect: 6, nBins: 8, beta: 1.0);
        var fastOut = fast.FitTransform(x, y);

        var slow = new CifeDouble(nFeaturesToSelect: 6, nBins: 8, beta: 1.0);
        Matrix<double> slowOut;
        using (new GradientTape<double>())
        {
            slowOut = slow.FitTransform(x, y);
        }

        AssertVectorsClose(slow.CIFEScores, fast.CIFEScores, 1e-10);
        Assert.Equal(slow.SelectedIndices, fast.SelectedIndices);
        AssertMatricesClose(slowOut, fastOut);

        var xf = ToFloat(x);
        var yf = ToFloat(y);
        var fastF = new CifeFloat(nFeaturesToSelect: 6, nBins: 8, beta: 1.0);
        var fastOutF = fastF.FitTransform(xf, yf);
        var slowF = new CifeFloat(nFeaturesToSelect: 6, nBins: 8, beta: 1.0);
        Matrix<float> slowOutF;
        using (new GradientTape<float>())
        {
            slowOutF = slowF.FitTransform(xf, yf);
        }
        AssertVectorsCloseFloat(slowF.CIFEScores, fastF.CIFEScores, 1e-4f);
        Assert.Equal(slowF.SelectedIndices, fastF.SelectedIndices);
        AssertMatricesCloseFloat(slowOutF, fastOutF);
    }

    [Fact]
    public void ReliefRelief_FitTransform_Parity()
    {
        var (x, y) = MakeMulticlassData(80, 14, 3, 5305);

        var fast = new ReliefDouble(nFeaturesToSelect: 6, nIterations: 50, randomState: 42);
        var fastOut = fast.FitTransform(x, y);

        var slow = new ReliefDouble(nFeaturesToSelect: 6, nIterations: 50, randomState: 42);
        Matrix<double> slowOut;
        using (new GradientTape<double>())
        {
            slowOut = slow.FitTransform(x, y);
        }

        AssertVectorsClose(slow.FeatureWeights, fast.FeatureWeights, 1e-10);
        Assert.Equal(slow.SelectedIndices, fast.SelectedIndices);
        AssertMatricesClose(slowOut, fastOut);

        var xf = ToFloat(x);
        var yf = ToFloat(y);
        var fastF = new ReliefFloat(nFeaturesToSelect: 6, nIterations: 50, randomState: 42);
        var fastOutF = fastF.FitTransform(xf, yf);
        var slowF = new ReliefFloat(nFeaturesToSelect: 6, nIterations: 50, randomState: 42);
        Matrix<float> slowOutF;
        using (new GradientTape<float>())
        {
            slowOutF = slowF.FitTransform(xf, yf);
        }
        AssertVectorsCloseFloat(slowF.FeatureWeights, fastF.FeatureWeights, 1e-4f);
        Assert.Equal(slowF.SelectedIndices, fastF.SelectedIndices);
        AssertMatricesCloseFloat(slowOutF, fastOutF);
    }

    [Fact]
    public void UnivariateKruskalWallis_FitTransform_Parity()
    {
        var (x, y) = MakeMulticlassData(96, 16, 4, 5306);

        var fast = new KwDouble(nFeaturesToSelect: 6, pValueThreshold: 0.05);
        var fastOut = fast.FitTransform(x, y);

        var slow = new KwDouble(nFeaturesToSelect: 6, pValueThreshold: 0.05);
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
        var fastF = new KwFloat(nFeaturesToSelect: 6, pValueThreshold: 0.05);
        var fastOutF = fastF.FitTransform(xf, yf);
        var slowF = new KwFloat(nFeaturesToSelect: 6, pValueThreshold: 0.05);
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
    public void Wave53_Benchmarks_Report()
    {
        var (xInfo, yInfo) = MakeMulticlassData(512, 64, 4, 5310);
        var (xRel, yRel) = MakeMulticlassData(256, 48, 3, 5311);
        var (xKw, yKw) = MakeMulticlassData(512, 64, 4, 5312);

        RunBench("MultivariateFCBF.FitTransform", () => new FcbfDouble(threshold: 0.02).FitTransform(xInfo, yInfo));
        RunBench("MultivariateDISR.FitTransform", () => new DisrDouble(nFeaturesToSelect: 10, nBins: 10).FitTransform(xInfo, yInfo));
        RunBench("MultivariateCMIM.FitTransform", () => new CmimDouble(nFeaturesToSelect: 10, nBins: 10).FitTransform(xInfo, yInfo));
        RunBench("InformationTheoryCIFE.FitTransform", () => new CifeDouble(nFeaturesToSelect: 10, nBins: 10, beta: 1.0).FitTransform(xInfo, yInfo));
        RunBench("ReliefRelief.FitTransform", () => new ReliefDouble(nFeaturesToSelect: 10, nIterations: 128, randomState: 42).FitTransform(xRel, yRel));
        RunBench("UnivariateKruskalWallis.FitTransform", () => new KwDouble(nFeaturesToSelect: 10, pValueThreshold: 0.05).FitTransform(xKw, yKw));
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
            "WAVE53_BENCH|{0}|{1:F4}|{2}",
            name, medMs, medBytes));
    }
}
