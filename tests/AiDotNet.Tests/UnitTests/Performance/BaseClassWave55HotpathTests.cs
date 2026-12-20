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
using CorrSelDouble = AiDotNet.Preprocessing.FeatureSelection.Filter.Correlation.CorrelationSelector<double>;
using CorrSelFloat = AiDotNet.Preprocessing.FeatureSelection.Filter.Correlation.CorrelationSelector<float>;
using TraceRatioDouble = AiDotNet.Preprocessing.FeatureSelection.Filter.Spectral.TraceRatio<double>;
using TraceRatioFloat = AiDotNet.Preprocessing.FeatureSelection.Filter.Spectral.TraceRatio<float>;
using MultiClusterDouble = AiDotNet.Preprocessing.FeatureSelection.Filter.Spectral.MultiClusterFS<double>;
using MultiClusterFloat = AiDotNet.Preprocessing.FeatureSelection.Filter.Spectral.MultiClusterFS<float>;
using InfoJmiDouble = AiDotNet.Preprocessing.FeatureSelection.Filter.InformationTheory.JointMutualInformation<double>;
using InfoJmiFloat = AiDotNet.Preprocessing.FeatureSelection.Filter.InformationTheory.JointMutualInformation<float>;
using MrmrDouble = AiDotNet.Preprocessing.FeatureSelection.Filter.InformationTheory.MRMR<double>;
using MrmrFloat = AiDotNet.Preprocessing.FeatureSelection.Filter.InformationTheory.MRMR<float>;
using MultiJmiDouble = AiDotNet.Preprocessing.FeatureSelection.Filter.Multivariate.JMI<double>;
using MultiJmiFloat = AiDotNet.Preprocessing.FeatureSelection.Filter.Multivariate.JMI<float>;

namespace AiDotNet.Tests.UnitTests.Performance;

public class BaseClassWave55HotpathTests
{
    private readonly ITestOutputHelper _output;

    public BaseClassWave55HotpathTests(ITestOutputHelper output)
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

    private static Matrix<double> MakeCorrelatedData(int rows, int cols, int seed)
    {
        var rng = new Random(seed);
        var x = new Matrix<double>(rows, cols);
        ref double xRef = ref MemoryMarshal.GetReference(x.AsWritableSpan());
        for (int i = 0; i < rows; i++)
        {
            int rowOff = i * cols;
            double b0 = (rng.NextDouble() - 0.5) * 4.0;
            double b1 = (rng.NextDouble() - 0.5) * 4.0;
            for (int j = 0; j < cols; j++)
            {
                double val;
                if (j == 0) val = b0;
                else if (j == 1) val = b0 * 0.9 + (rng.NextDouble() - 0.5) * 0.3;
                else if (j == 2) val = 3.0; // constant column
                else if (j == 3) val = b1;
                else if (j == 4) val = -b1 * 0.85 + (rng.NextDouble() - 0.5) * 0.4;
                else val = (rng.NextDouble() - 0.5) * 4.0;
                Unsafe.Add(ref xRef, rowOff + j) = val;
            }
        }
        return x;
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

    private static void AssertMatricesClose(Matrix<double>? expected, Matrix<double>? actual, double tol = 1e-10)
    {
        Assert.NotNull(expected);
        Assert.NotNull(actual);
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

    private static void AssertMatricesCloseFloat(Matrix<float>? expected, Matrix<float>? actual, float tol = 1e-4f)
    {
        Assert.NotNull(expected);
        Assert.NotNull(actual);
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
    public void CorrelationSelector_FitTransform_Parity()
    {
        var x = MakeCorrelatedData(96, 16, 5501);

        var fast = new CorrSelDouble(threshold: 0.5);
        var fastOut = fast.FitTransform(x);

        var slow = new CorrSelDouble(threshold: 0.5);
        Matrix<double> slowOut;
        using (new GradientTape<double>())
        {
            slowOut = slow.FitTransform(x);
        }

        AssertMatricesClose(slow.CorrelationMatrix, fast.CorrelationMatrix, 1e-10);
        Assert.Equal(slow.SelectedFeatures, fast.SelectedFeatures);
        AssertMatricesClose(slowOut, fastOut);

        var xf = ToFloat(x);
        var fastF = new CorrSelFloat(threshold: 0.5);
        var fastOutF = fastF.FitTransform(xf);
        var slowF = new CorrSelFloat(threshold: 0.5);
        Matrix<float> slowOutF;
        using (new GradientTape<float>())
        {
            slowOutF = slowF.FitTransform(xf);
        }
        AssertMatricesCloseFloat(slowF.CorrelationMatrix, fastF.CorrelationMatrix, 1e-4f);
        Assert.Equal(slowF.SelectedFeatures, fastF.SelectedFeatures);
        AssertMatricesCloseFloat(slowOutF, fastOutF);
    }

    [Fact]
    public void SpectralTraceRatio_FitTransform_Parity()
    {
        var (x, y) = MakeClassData(96, 16, 4, 5502);

        var fast = new TraceRatioDouble(nFeaturesToSelect: 6);
        var fastOut = fast.FitTransform(x, y);

        var slow = new TraceRatioDouble(nFeaturesToSelect: 6);
        Matrix<double> slowOut;
        using (new GradientTape<double>())
        {
            slowOut = slow.FitTransform(x, y);
        }

        AssertVectorsClose(slow.FeatureScores, fast.FeatureScores, 1e-9);
        Assert.True(Math.Abs(slow.TraceRatioValue - fast.TraceRatioValue) <= 1e-9);
        Assert.Equal(slow.SelectedIndices, fast.SelectedIndices);
        AssertMatricesClose(slowOut, fastOut);

        var xf = ToFloat(x);
        var yf = ToFloat(y);
        var fastF = new TraceRatioFloat(nFeaturesToSelect: 6);
        var fastOutF = fastF.FitTransform(xf, yf);
        var slowF = new TraceRatioFloat(nFeaturesToSelect: 6);
        Matrix<float> slowOutF;
        using (new GradientTape<float>())
        {
            slowOutF = slowF.FitTransform(xf, yf);
        }
        AssertVectorsCloseFloat(slowF.FeatureScores, fastF.FeatureScores, 1e-3f);
        Assert.True(Math.Abs(slowF.TraceRatioValue - fastF.TraceRatioValue) <= 1e-3f);
        Assert.Equal(slowF.SelectedIndices, fastF.SelectedIndices);
        AssertMatricesCloseFloat(slowOutF, fastOutF);
    }

    [Fact]
    public void SpectralMultiClusterFS_FitTransform_Parity()
    {
        var (x, _) = MakeClassData(64, 14, 3, 5503);

        var fast = new MultiClusterDouble(nFeaturesToSelect: 5, nClusters: 4, nNeighbors: 5, sigma: 2.0, randomState: 42);
        var fastOut = fast.FitTransform(x);

        var slow = new MultiClusterDouble(nFeaturesToSelect: 5, nClusters: 4, nNeighbors: 5, sigma: 2.0, randomState: 42);
        Matrix<double> slowOut;
        using (new GradientTape<double>())
        {
            slowOut = slow.FitTransform(x);
        }

        AssertVectorsClose(slow.McfsScores, fast.McfsScores, 1e-8);
        Assert.Equal(slow.SelectedIndices, fast.SelectedIndices);
        AssertMatricesClose(slowOut, fastOut);

        var xf = ToFloat(x);
        var fastF = new MultiClusterFloat(nFeaturesToSelect: 5, nClusters: 4, nNeighbors: 5, sigma: 2.0, randomState: 42);
        var fastOutF = fastF.FitTransform(xf);
        var slowF = new MultiClusterFloat(nFeaturesToSelect: 5, nClusters: 4, nNeighbors: 5, sigma: 2.0, randomState: 42);
        Matrix<float> slowOutF;
        using (new GradientTape<float>())
        {
            slowOutF = slowF.FitTransform(xf);
        }
        AssertVectorsCloseFloat(slowF.McfsScores, fastF.McfsScores, 1e-3f);
        Assert.Equal(slowF.SelectedIndices, fastF.SelectedIndices);
        AssertMatricesCloseFloat(slowOutF, fastOutF);
    }

    [Fact]
    public void InformationTheoryJMI_FitTransform_Parity()
    {
        var (x, y) = MakeClassData(96, 16, 3, 5504);

        var fast = new InfoJmiDouble(nFeaturesToSelect: 6, nBins: 8);
        var fastOut = fast.FitTransform(x, y);

        var slow = new InfoJmiDouble(nFeaturesToSelect: 6, nBins: 8);
        Matrix<double> slowOut;
        using (new GradientTape<double>())
        {
            slowOut = slow.FitTransform(x, y);
        }

        AssertVectorsClose(slow.MIScores, fast.MIScores, 1e-10);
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
        AssertVectorsCloseFloat(slowF.MIScores, fastF.MIScores, 1e-4f);
        AssertVectorsCloseFloat(slowF.JMIScores, fastF.JMIScores, 1e-4f);
        Assert.Equal(slowF.SelectedIndices, fastF.SelectedIndices);
        AssertMatricesCloseFloat(slowOutF, fastOutF);
    }

    [Fact]
    public void InformationTheoryMRMR_FitTransform_Parity()
    {
        var (x, y) = MakeClassData(96, 16, 3, 5505);

        var fast = new MrmrDouble(nFeaturesToSelect: 6, nBins: 8);
        var fastOut = fast.FitTransform(x, y);

        var slow = new MrmrDouble(nFeaturesToSelect: 6, nBins: 8);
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
        var fastF = new MrmrFloat(nFeaturesToSelect: 6, nBins: 8);
        var fastOutF = fastF.FitTransform(xf, yf);
        var slowF = new MrmrFloat(nFeaturesToSelect: 6, nBins: 8);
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
    public void MultivariateJMI_FitTransform_Parity()
    {
        var (x, y) = MakeClassData(96, 16, 3, 5506);

        var fast = new MultiJmiDouble(nFeaturesToSelect: 6, nBins: 8);
        var fastOut = fast.FitTransform(x, y);

        var slow = new MultiJmiDouble(nFeaturesToSelect: 6, nBins: 8);
        Matrix<double> slowOut;
        using (new GradientTape<double>())
        {
            slowOut = slow.FitTransform(x, y);
        }

        AssertVectorsClose(slow.RelevanceScores, fast.RelevanceScores, 1e-10);
        AssertVectorsClose(slow.JmiScores, fast.JmiScores, 1e-10);
        Assert.Equal(slow.SelectedIndices, fast.SelectedIndices);
        AssertMatricesClose(slowOut, fastOut);

        var xf = ToFloat(x);
        var yf = ToFloat(y);
        var fastF = new MultiJmiFloat(nFeaturesToSelect: 6, nBins: 8);
        var fastOutF = fastF.FitTransform(xf, yf);
        var slowF = new MultiJmiFloat(nFeaturesToSelect: 6, nBins: 8);
        Matrix<float> slowOutF;
        using (new GradientTape<float>())
        {
            slowOutF = slowF.FitTransform(xf, yf);
        }
        AssertVectorsCloseFloat(slowF.RelevanceScores, fastF.RelevanceScores, 1e-4f);
        AssertVectorsCloseFloat(slowF.JmiScores, fastF.JmiScores, 1e-4f);
        Assert.Equal(slowF.SelectedIndices, fastF.SelectedIndices);
        AssertMatricesCloseFloat(slowOutF, fastOutF);
    }

    [Fact]
    public void Wave55_Benchmarks_Report()
    {
        var xCorr = MakeCorrelatedData(512, 64, 5510);
        var (xTr, yTr) = MakeClassData(1024, 64, 4, 5511);
        var (xMc, _) = MakeClassData(128, 32, 4, 5512);
        var (xInfo, yInfo) = MakeClassData(512, 64, 4, 5513);

        RunBench("CorrelationSelector.FitTransform", () => new CorrSelDouble(threshold: 0.5).FitTransform(xCorr));
        RunBench("SpectralTraceRatio.FitTransform", () => new TraceRatioDouble(nFeaturesToSelect: 10).FitTransform(xTr, yTr));
        RunBench("SpectralMultiClusterFS.FitTransform", () => new MultiClusterDouble(nFeaturesToSelect: 10, nClusters: 5, nNeighbors: 5, sigma: 2.0, randomState: 42).FitTransform(xMc));
        RunBench("InformationTheoryJMI.FitTransform", () => new InfoJmiDouble(nFeaturesToSelect: 10, nBins: 10).FitTransform(xInfo, yInfo));
        RunBench("InformationTheoryMRMR.FitTransform", () => new MrmrDouble(nFeaturesToSelect: 10, nBins: 10).FitTransform(xInfo, yInfo));
        RunBench("MultivariateJMI.FitTransform", () => new MultiJmiDouble(nFeaturesToSelect: 10, nBins: 10).FitTransform(xInfo, yInfo));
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
            "WAVE55_BENCH|{0}|{1:F4}|{2}",
            name, medMs, medBytes));
    }
}
