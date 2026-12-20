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
using PointBiserialDouble = AiDotNet.Preprocessing.FeatureSelection.Filter.PointBiserial<double>;
using PointBiserialFloat = AiDotNet.Preprocessing.FeatureSelection.Filter.PointBiserial<float>;
using ChiSqDouble = AiDotNet.Preprocessing.FeatureSelection.Filter.ChiSquaredSelection<double>;
using ChiSqFloat = AiDotNet.Preprocessing.FeatureSelection.Filter.ChiSquaredSelection<float>;
using SpectralFisherDouble = AiDotNet.Preprocessing.FeatureSelection.Filter.Spectral.FisherScore<double>;
using SpectralFisherFloat = AiDotNet.Preprocessing.FeatureSelection.Filter.Spectral.FisherScore<float>;
using FilterFisherDouble = AiDotNet.Preprocessing.FeatureSelection.Filter.FisherScore<double>;
using FilterFisherFloat = AiDotNet.Preprocessing.FeatureSelection.Filter.FisherScore<float>;
using SpecDouble = AiDotNet.Preprocessing.FeatureSelection.Filter.Spectral.SPEC<double>;
using SpecFloat = AiDotNet.Preprocessing.FeatureSelection.Filter.Spectral.SPEC<float>;
using PartialCorrDouble = AiDotNet.Preprocessing.FeatureSelection.Filter.Correlation.PartialCorrelation<double>;
using PartialCorrFloat = AiDotNet.Preprocessing.FeatureSelection.Filter.Correlation.PartialCorrelation<float>;

namespace AiDotNet.Tests.UnitTests.Performance;

public class BaseClassWave54HotpathTests
{
    private readonly ITestOutputHelper _output;

    public BaseClassWave54HotpathTests(ITestOutputHelper output)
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

    private static (Matrix<double> X, Vector<double> Y) MakeRegressionData(int rows, int cols, int seed)
    {
        var rng = new Random(seed);
        var x = new Matrix<double>(rows, cols);
        var y = new Vector<double>(rows);
        ref double xRef = ref MemoryMarshal.GetReference(x.AsWritableSpan());
        ref double yRef = ref MemoryMarshal.GetReference(y.AsWritableSpan());
        for (int i = 0; i < rows; i++)
        {
            int rowOff = i * cols;
            double acc = 0.0;
            for (int j = 0; j < cols; j++)
            {
                double v = (rng.NextDouble() - 0.5) * 4.0;
                Unsafe.Add(ref xRef, rowOff + j) = v;
                if (j < 4)
                    acc += (4 - j) * 0.6 * v;
            }
            Unsafe.Add(ref yRef, i) = acc + (rng.NextDouble() - 0.5) * 0.8;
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
    public void FilterPointBiserial_FitTransform_Parity()
    {
        var (x, y) = MakeClassData(96, 16, 2, 5401);

        var fast = new PointBiserialDouble(nFeaturesToSelect: 6, minCorrelation: 0.1);
        var fastOut = fast.FitTransform(x, y);

        var slow = new PointBiserialDouble(nFeaturesToSelect: 6, minCorrelation: 0.1);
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
        var fastF = new PointBiserialFloat(nFeaturesToSelect: 6, minCorrelation: 0.1);
        var fastOutF = fastF.FitTransform(xf, yf);
        var slowF = new PointBiserialFloat(nFeaturesToSelect: 6, minCorrelation: 0.1);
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
    public void FilterChiSquaredSelection_FitTransform_Parity()
    {
        var (x, y) = MakeClassData(96, 16, 3, 5402);

        var fast = new ChiSqDouble(nFeaturesToSelect: 6, nBins: 8);
        var fastOut = fast.FitTransform(x, y);

        var slow = new ChiSqDouble(nFeaturesToSelect: 6, nBins: 8);
        Matrix<double> slowOut;
        using (new GradientTape<double>())
        {
            slowOut = slow.FitTransform(x, y);
        }

        AssertVectorsClose(slow.ChiSquaredScores, fast.ChiSquaredScores, 1e-9);
        AssertVectorsClose(slow.PValues, fast.PValues, 1e-9);
        Assert.Equal(slow.SelectedIndices, fast.SelectedIndices);
        AssertMatricesClose(slowOut, fastOut);

        var xf = ToFloat(x);
        var yf = ToFloat(y);
        var fastF = new ChiSqFloat(nFeaturesToSelect: 6, nBins: 8);
        var fastOutF = fastF.FitTransform(xf, yf);
        var slowF = new ChiSqFloat(nFeaturesToSelect: 6, nBins: 8);
        Matrix<float> slowOutF;
        using (new GradientTape<float>())
        {
            slowOutF = slowF.FitTransform(xf, yf);
        }
        AssertVectorsCloseFloat(slowF.ChiSquaredScores, fastF.ChiSquaredScores, 1e-3f);
        AssertVectorsCloseFloat(slowF.PValues, fastF.PValues, 1e-3f);
        Assert.Equal(slowF.SelectedIndices, fastF.SelectedIndices);
        AssertMatricesCloseFloat(slowOutF, fastOutF);
    }

    [Fact]
    public void SpectralFisherScore_FitTransform_Parity()
    {
        var (x, y) = MakeClassData(96, 16, 4, 5403);

        var fast = new SpectralFisherDouble(nFeaturesToSelect: 6);
        var fastOut = fast.FitTransform(x, y);

        var slow = new SpectralFisherDouble(nFeaturesToSelect: 6);
        Matrix<double> slowOut;
        using (new GradientTape<double>())
        {
            slowOut = slow.FitTransform(x, y);
        }

        AssertVectorsClose(slow.FisherScores, fast.FisherScores, 1e-9);
        Assert.Equal(slow.SelectedIndices, fast.SelectedIndices);
        AssertMatricesClose(slowOut, fastOut);

        var xf = ToFloat(x);
        var yf = ToFloat(y);
        var fastF = new SpectralFisherFloat(nFeaturesToSelect: 6);
        var fastOutF = fastF.FitTransform(xf, yf);
        var slowF = new SpectralFisherFloat(nFeaturesToSelect: 6);
        Matrix<float> slowOutF;
        using (new GradientTape<float>())
        {
            slowOutF = slowF.FitTransform(xf, yf);
        }
        AssertVectorsCloseFloat(slowF.FisherScores, fastF.FisherScores, 1e-3f);
        Assert.Equal(slowF.SelectedIndices, fastF.SelectedIndices);
        AssertMatricesCloseFloat(slowOutF, fastOutF);
    }

    [Fact]
    public void FilterFisherScore_FitTransform_Parity()
    {
        var (x, y) = MakeClassData(96, 16, 4, 5404);

        var fast = new FilterFisherDouble(nFeaturesToSelect: 6);
        var fastOut = fast.FitTransform(x, y);

        var slow = new FilterFisherDouble(nFeaturesToSelect: 6);
        Matrix<double> slowOut;
        using (new GradientTape<double>())
        {
            slowOut = slow.FitTransform(x, y);
        }

        AssertVectorsClose(slow.FisherScores, fast.FisherScores, 1e-9);
        Assert.Equal(slow.SelectedIndices, fast.SelectedIndices);
        AssertMatricesClose(slowOut, fastOut);

        var xf = ToFloat(x);
        var yf = ToFloat(y);
        var fastF = new FilterFisherFloat(nFeaturesToSelect: 6);
        var fastOutF = fastF.FitTransform(xf, yf);
        var slowF = new FilterFisherFloat(nFeaturesToSelect: 6);
        Matrix<float> slowOutF;
        using (new GradientTape<float>())
        {
            slowOutF = slowF.FitTransform(xf, yf);
        }
        AssertVectorsCloseFloat(slowF.FisherScores, fastF.FisherScores, 1e-3f);
        Assert.Equal(slowF.SelectedIndices, fastF.SelectedIndices);
        AssertMatricesCloseFloat(slowOutF, fastOutF);
    }

    [Fact]
    public void SpectralSPEC_FitTransform_Parity()
    {
        var (x, _) = MakeClassData(48, 12, 3, 5405);

        var fast = new SpecDouble(nFeaturesToSelect: 5, nNeighbors: 5, sigma: 2.0, nEigenvectors: 4);
        var fastOut = fast.FitTransform(x);

        var slow = new SpecDouble(nFeaturesToSelect: 5, nNeighbors: 5, sigma: 2.0, nEigenvectors: 4);
        Matrix<double> slowOut;
        using (new GradientTape<double>())
        {
            slowOut = slow.FitTransform(x);
        }

        AssertVectorsClose(slow.SpecScores, fast.SpecScores, 1e-8);
        Assert.Equal(slow.SelectedIndices, fast.SelectedIndices);
        AssertMatricesClose(slowOut, fastOut);

        var xf = ToFloat(x);
        var fastF = new SpecFloat(nFeaturesToSelect: 5, nNeighbors: 5, sigma: 2.0, nEigenvectors: 4);
        var fastOutF = fastF.FitTransform(xf);
        var slowF = new SpecFloat(nFeaturesToSelect: 5, nNeighbors: 5, sigma: 2.0, nEigenvectors: 4);
        Matrix<float> slowOutF;
        using (new GradientTape<float>())
        {
            slowOutF = slowF.FitTransform(xf);
        }
        AssertVectorsCloseFloat(slowF.SpecScores, fastF.SpecScores, 1e-3f);
        Assert.Equal(slowF.SelectedIndices, fastF.SelectedIndices);
        AssertMatricesCloseFloat(slowOutF, fastOutF);
    }

    [Fact]
    public void CorrelationPartialCorrelation_FitTransform_Parity()
    {
        var (x, y) = MakeRegressionData(120, 14, 5406);

        var fast = new PartialCorrDouble(nFeaturesToSelect: 6, controlForAllOthers: true);
        var fastOut = fast.FitTransform(x, y);

        var slow = new PartialCorrDouble(nFeaturesToSelect: 6, controlForAllOthers: true);
        Matrix<double> slowOut;
        using (new GradientTape<double>())
        {
            slowOut = slow.FitTransform(x, y);
        }

        AssertVectorsClose(slow.PartialCorrelations, fast.PartialCorrelations, 1e-8);
        Assert.Equal(slow.SelectedIndices, fast.SelectedIndices);
        AssertMatricesClose(slowOut, fastOut);

        var xf = ToFloat(x);
        var yf = ToFloat(y);
        var fastF = new PartialCorrFloat(nFeaturesToSelect: 6, controlForAllOthers: true);
        var fastOutF = fastF.FitTransform(xf, yf);
        var slowF = new PartialCorrFloat(nFeaturesToSelect: 6, controlForAllOthers: true);
        Matrix<float> slowOutF;
        using (new GradientTape<float>())
        {
            slowOutF = slowF.FitTransform(xf, yf);
        }
        AssertVectorsCloseFloat(slowF.PartialCorrelations, fastF.PartialCorrelations, 1e-3f);
        Assert.Equal(slowF.SelectedIndices, fastF.SelectedIndices);
        AssertMatricesCloseFloat(slowOutF, fastOutF);
    }

    [Fact]
    public void Wave54_Benchmarks_Report()
    {
        var (xBin, yBin) = MakeClassData(1024, 64, 2, 5410);
        var (xMulti, yMulti) = MakeClassData(1024, 64, 4, 5411);
        var (xSpec, _) = MakeClassData(96, 32, 3, 5412);
        var (xReg, yReg) = MakeRegressionData(512, 48, 5413);

        RunBench("FilterPointBiserial.FitTransform", () => new PointBiserialDouble(nFeaturesToSelect: 10, minCorrelation: 0.05).FitTransform(xBin, yBin));
        RunBench("FilterChiSquaredSelection.FitTransform", () => new ChiSqDouble(nFeaturesToSelect: 10, nBins: 10).FitTransform(xMulti, yMulti));
        RunBench("SpectralFisherScore.FitTransform", () => new SpectralFisherDouble(nFeaturesToSelect: 10).FitTransform(xMulti, yMulti));
        RunBench("FilterFisherScore.FitTransform", () => new FilterFisherDouble(nFeaturesToSelect: 10).FitTransform(xMulti, yMulti));
        RunBench("SpectralSPEC.FitTransform", () => new SpecDouble(nFeaturesToSelect: 10, nNeighbors: 5, sigma: 2.0, nEigenvectors: 4).FitTransform(xSpec));
        RunBench("CorrelationPartialCorrelation.FitTransform", () => new PartialCorrDouble(nFeaturesToSelect: 10, controlForAllOthers: true).FitTransform(xReg, yReg));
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
            "WAVE54_BENCH|{0}|{1:F4}|{2}",
            name, medMs, medBytes));
    }
}
