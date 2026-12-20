using System;
using System.Diagnostics;
using AiDotNet.Tests.Helpers;
using AiDotNet.LinearAlgebra;
using AiDotNet.Preprocessing.Imputers;
using AiDotNet.Preprocessing.OutlierHandling;
using AiDotNet.Tensors.Engines.Autodiff;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNet.Tests.UnitTests.Performance;

public class BaseClassWave37HotpathTests
{
    private readonly ITestOutputHelper _output;

    public BaseClassWave37HotpathTests(ITestOutputHelper output)
    {
        _output = output;
    }

    private static Matrix<double> MakeDoubleMatrix(int rows, int cols, int seed, double scale = 10.0, bool withNaN = false)
    {
        var rng = new Random(seed);
        var m = new Matrix<double>(rows, cols);
        var span = m.AsWritableSpan();
        for (int i = 0; i < span.Length; i++)
        {
            span[i] = (rng.NextDouble() * 2.0 - 1.0) * scale;
        }
        if (rows > 6 && cols > 3)
        {
            span[1 * cols + 0] = scale * 25.0;
            span[2 * cols + 1] = -scale * 25.0;
            if (withNaN)
            {
                span[0 * cols + 1] = double.NaN;
                span[3 * cols + 2] = double.NaN;
            }
            for (int r = 0; r < rows; r++)
            {
                span[r * cols + (cols - 1)] = 5.0;
            }
        }
        return m;
    }

    private static Matrix<float> MakeFloatMatrix(int rows, int cols, int seed, float scale = 10.0f, bool withNaN = false)
    {
        var rng = new Random(seed);
        var m = new Matrix<float>(rows, cols);
        var span = m.AsWritableSpan();
        for (int i = 0; i < span.Length; i++)
        {
            span[i] = (float)(rng.NextDouble() * 2.0 - 1.0) * scale;
        }
        if (rows > 6 && cols > 3)
        {
            span[1 * cols + 0] = scale * 25.0f;
            span[2 * cols + 1] = -scale * 25.0f;
            if (withNaN)
            {
                span[0 * cols + 1] = float.NaN;
                span[3 * cols + 2] = float.NaN;
            }
            for (int r = 0; r < rows; r++)
            {
                span[r * cols + (cols - 1)] = 5.0f;
            }
        }
        return m;
    }

    private static void AssertMatricesClose(Matrix<double> expected, Matrix<double> actual, double tol = 1e-11)
    {
        Assert.Equal(expected.Rows, actual.Rows);
        Assert.Equal(expected.Columns, actual.Columns);
        var e = expected.AsSpan();
        var a = actual.AsSpan();
        for (int i = 0; i < e.Length; i++)
        {
            if (double.IsNaN(e[i]))
            {
                Assert.True(double.IsNaN(a[i]), $"Expected NaN at {i}, got {a[i]}");
            }
            else
            {
                double diff = Math.Abs(e[i] - a[i]);
                double bound = tol + tol * Math.Abs(e[i]);
                Assert.True(diff <= bound, $"Mismatch at {i}: expected={e[i]}, actual={a[i]}, diff={diff}");
            }
        }
    }

    private static void AssertMatricesClose(Matrix<float> expected, Matrix<float> actual, float tol = 1e-4f)
    {
        Assert.Equal(expected.Rows, actual.Rows);
        Assert.Equal(expected.Columns, actual.Columns);
        var e = expected.AsSpan();
        var a = actual.AsSpan();
        for (int i = 0; i < e.Length; i++)
        {
            if (float.IsNaN(e[i]))
            {
                Assert.True(float.IsNaN(a[i]), $"Expected NaN at {i}, got {a[i]}");
            }
            else
            {
                float diff = Math.Abs(e[i] - a[i]);
                float bound = tol + tol * Math.Abs(e[i]);
                Assert.True(diff <= bound, $"Mismatch at {i}: expected={e[i]}, actual={a[i]}, diff={diff}");
            }
        }
    }

    private static void AssertBoolMasksEqual(bool[,] expected, bool[,] actual)
    {
        Assert.Equal(expected.GetLength(0), actual.GetLength(0));
        Assert.Equal(expected.GetLength(1), actual.GetLength(1));
        for (int r = 0; r < expected.GetLength(0); r++)
        {
            for (int c = 0; c < expected.GetLength(1); c++)
            {
                Assert.Equal(expected[r, c], actual[r, c]);
            }
        }
    }

    [Fact]
    public void MADClipper_FitTransform_ZScores_Mask_Parity()
    {
        var mD = MakeDoubleMatrix(64, 16, 3701, 10.0, withNaN: true);
        var fastD = new MADClipper<double>(3.0);
        var fastOutD = fastD.FitTransform(mD);
        var fastZD = fastD.GetModifiedZScores(mD);
        var fastMaskD = fastD.GetOutlierMask(mD);

        var tapeD = new MADClipper<double>(3.0);
        Matrix<double> tapeOutD, tapeZD;
        bool[,] tapeMaskD;
        using (new GradientTape<double>())
        {
            tapeOutD = tapeD.FitTransform(mD);
            tapeZD = tapeD.GetModifiedZScores(mD);
            tapeMaskD = tapeD.GetOutlierMask(mD);
        }
        AssertMatricesClose(tapeOutD, fastOutD, 1e-11);
        AssertMatricesClose(tapeZD, fastZD, 1e-11);
        AssertBoolMasksEqual(tapeMaskD, fastMaskD);

        var mF = MakeFloatMatrix(64, 16, 3702, 10.0f, withNaN: true);
        var fastF = new MADClipper<float>(3.0);
        var fastOutF = fastF.FitTransform(mF);
        var tapeF = new MADClipper<float>(3.0);
        Matrix<float> tapeOutF;
        using (new GradientTape<float>())
        {
            tapeOutF = tapeF.FitTransform(mF);
        }
        AssertMatricesClose(tapeOutF, fastOutF, 1e-4f);
    }

    [Fact]
    public void Winsorizer_Percentile_And_IQR_Parity()
    {
        var mD = MakeDoubleMatrix(64, 16, 3711, 10.0, withNaN: true);
        var cols = new[] { 0, 1, 2, 5, 15 };

        var fastPct = new Winsorizer<double>(5.0, 95.0, WinsorizerLimitType.Percentile, cols);
        var fastPctOut = fastPct.FitTransform(mD);
        var tapePct = new Winsorizer<double>(5.0, 95.0, WinsorizerLimitType.Percentile, cols);
        Matrix<double> tapePctOut;
        using (new GradientTape<double>())
        {
            tapePctOut = tapePct.FitTransform(mD);
        }
        AssertMatricesClose(tapePctOut, fastPctOut, 1e-12);

        var fastIqr = new Winsorizer<double>(1.5, 1.5, WinsorizerLimitType.IQR, cols);
        var fastIqrOut = fastIqr.FitTransform(mD);
        var tapeIqr = new Winsorizer<double>(1.5, 1.5, WinsorizerLimitType.IQR, cols);
        Matrix<double> tapeIqrOut;
        using (new GradientTape<double>())
        {
            tapeIqrOut = tapeIqr.FitTransform(mD);
        }
        AssertMatricesClose(tapeIqrOut, fastIqrOut, 1e-12);

        var mF = MakeFloatMatrix(64, 16, 3712, 10.0f, withNaN: true);
        var fastF = new Winsorizer<float>(5.0, 95.0, WinsorizerLimitType.Percentile);
        var fastOutF = fastF.FitTransform(mF);
        var tapeF = new Winsorizer<float>(5.0, 95.0, WinsorizerLimitType.Percentile);
        Matrix<float> tapeOutF;
        using (new GradientTape<float>())
        {
            tapeOutF = tapeF.FitTransform(mF);
        }
        AssertMatricesClose(tapeOutF, fastOutF, 1e-4f);
    }

    [Fact]
    public void IQRClipper_FitTransform_Mask_Counts_Parity()
    {
        var mD = MakeDoubleMatrix(64, 16, 3721, 10.0, withNaN: true);
        var cols = new[] { 0, 1, 2, 4, 15 };
        var fastD = new IQRClipper<double>(1.5, cols);
        var fastOutD = fastD.FitTransform(mD);
        var fastMaskD = fastD.GetOutlierMask(mD);
        var fastCountsD = fastD.CountOutliersPerFeature(mD);

        var tapeD = new IQRClipper<double>(1.5, cols);
        Matrix<double> tapeOutD;
        bool[,] tapeMaskD;
        int[] tapeCountsD;
        using (new GradientTape<double>())
        {
            tapeOutD = tapeD.FitTransform(mD);
            tapeMaskD = tapeD.GetOutlierMask(mD);
            tapeCountsD = tapeD.CountOutliersPerFeature(mD);
        }
        AssertMatricesClose(tapeOutD, fastOutD, 1e-12);
        AssertBoolMasksEqual(tapeMaskD, fastMaskD);
        Assert.Equal(tapeCountsD, fastCountsD);

        var mF = MakeFloatMatrix(64, 16, 3722, 10.0f, withNaN: true);
        var fastF = new IQRClipper<float>(1.5);
        var fastOutF = fastF.FitTransform(mF);
        var tapeF = new IQRClipper<float>(1.5);
        Matrix<float> tapeOutF;
        using (new GradientTape<float>())
        {
            tapeOutF = tapeF.FitTransform(mF);
        }
        AssertMatricesClose(tapeOutF, fastOutF, 1e-4f);
    }

    [Fact]
    public void ThresholdClipper_Transform_Mask_Counts_Parity()
    {
        var mD = MakeDoubleMatrix(64, 16, 3731, 10.0, withNaN: true);
        var cols = new[] { 0, 1, 3, 7 };
        var fastD = new ThresholdClipper<double>(-5.0, 5.0, cols);
        var fastOutD = fastD.FitTransform(mD);
        var fastMaskD = fastD.GetOutlierMask(mD);
        var (fastBelow, fastAbove) = fastD.CountOutliers(mD);

        var tapeD = new ThresholdClipper<double>(-5.0, 5.0, cols);
        Matrix<double> tapeOutD;
        bool[,] tapeMaskD;
        int[] tapeBelow, tapeAbove;
        using (new GradientTape<double>())
        {
            tapeOutD = tapeD.FitTransform(mD);
            tapeMaskD = tapeD.GetOutlierMask(mD);
            (tapeBelow, tapeAbove) = tapeD.CountOutliers(mD);
        }
        AssertMatricesClose(tapeOutD, fastOutD, 1e-12);
        AssertBoolMasksEqual(tapeMaskD, fastMaskD);
        Assert.Equal(tapeBelow, fastBelow);
        Assert.Equal(tapeAbove, fastAbove);

        var mF = MakeFloatMatrix(64, 16, 3732, 10.0f, withNaN: true);
        var fastF = new ThresholdClipper<float>(-5.0, 5.0);
        var fastOutF = fastF.FitTransform(mF);
        var tapeF = new ThresholdClipper<float>(-5.0, 5.0);
        Matrix<float> tapeOutF;
        using (new GradientTape<float>())
        {
            tapeOutF = tapeF.FitTransform(mF);
        }
        AssertMatricesClose(tapeOutF, fastOutF, 1e-5f);
    }

    [Fact]
    public void OutlierClipper_FitTransform_Parity()
    {
        var mD = MakeDoubleMatrix(64, 16, 3741, 10.0, withNaN: true);
        var cols = new[] { 0, 1, 2, 15 };
        var fastD = new OutlierClipper<double>(2.0, 98.0, cols);
        var fastOutD = fastD.FitTransform(mD);

        var tapeD = new OutlierClipper<double>(2.0, 98.0, cols);
        Matrix<double> tapeOutD;
        using (new GradientTape<double>())
        {
            tapeOutD = tapeD.FitTransform(mD);
        }
        AssertMatricesClose(tapeOutD, fastOutD, 1e-12);

        var mF = MakeFloatMatrix(64, 16, 3742, 10.0f, withNaN: true);
        var fastF = new OutlierClipper<float>(2.0, 98.0);
        var fastOutF = fastF.FitTransform(mF);
        var tapeF = new OutlierClipper<float>(2.0, 98.0);
        Matrix<float> tapeOutF;
        using (new GradientTape<float>())
        {
            tapeOutF = tapeF.FitTransform(mF);
        }
        AssertMatricesClose(tapeOutF, fastOutF, 1e-4f);
    }

    [Fact]
    public void MissingIndicator_MissingOnly_And_All_Parity()
    {
        var mD = MakeDoubleMatrix(64, 16, 3751, 10.0, withNaN: true);
        foreach (var feat in new[] { MissingIndicatorFeatures.MissingOnly, MissingIndicatorFeatures.All })
        {
            var fastD = new MissingIndicator<double>(feat);
            var fastOutD = fastD.FitTransform(mD);

            var tapeD = new MissingIndicator<double>(feat);
            Matrix<double> tapeOutD;
            using (new GradientTape<double>())
            {
                tapeOutD = tapeD.FitTransform(mD);
            }
            Assert.Equal(tapeD.FeaturesWithMissing, fastD.FeaturesWithMissing);
            AssertMatricesClose(tapeOutD, fastOutD, 1e-12);
        }

        var mF = MakeFloatMatrix(64, 16, 3752, 10.0f, withNaN: true);
        var fastF = new MissingIndicator<float>(MissingIndicatorFeatures.MissingOnly);
        var fastOutF = fastF.FitTransform(mF);
        var tapeF = new MissingIndicator<float>(MissingIndicatorFeatures.MissingOnly);
        Matrix<float> tapeOutF;
        using (new GradientTape<float>())
        {
            tapeOutF = tapeF.FitTransform(mF);
        }
        Assert.Equal(tapeF.FeaturesWithMissing, fastF.FeaturesWithMissing);
        AssertMatricesClose(tapeOutF, fastOutF, 1e-5f);
    }

    private void Bench(string name, Action action)
    {
        const int warmups = 2;
        const int runs = 7;
        for (int i = 0; i < warmups; i++)
        {
            action();
        }

        double[] times = new double[runs];
        long[] allocs = new long[runs];
        for (int i = 0; i < runs; i++)
        {
            long beforeAlloc = AllocationMeter.GetAllocatedBytes();
            long t0 = Stopwatch.GetTimestamp();
            action();
            long t1 = Stopwatch.GetTimestamp();
            long afterAlloc = AllocationMeter.GetAllocatedBytes();
            times[i] = (t1 - t0) * 1000.0 / Stopwatch.Frequency;
            allocs[i] = afterAlloc - beforeAlloc;
        }

        Array.Sort(times);
        Array.Sort(allocs);
        _output.WriteLine($"WAVE37_BENCH|{name}|{times[runs / 2]:F4}|{allocs[runs / 2]}");
    }

    [Fact]
    public void Wave37_Benchmarks_Report()
    {
        var mat = MakeDoubleMatrix(1024, 64, 3790, 10.0, withNaN: false);
        var matNaN = MakeDoubleMatrix(1024, 64, 3791, 10.0, withNaN: true);

        var mad = new MADClipper<double>(3.5);
        mad.Fit(mat);
        var winsor = new Winsorizer<double>(5.0, 95.0, WinsorizerLimitType.Percentile);
        winsor.Fit(mat);
        var iqr = new IQRClipper<double>(1.5);
        iqr.Fit(mat);
        var thresh = new ThresholdClipper<double>(-5.0, 5.0);
        thresh.Fit(mat);
        var outlier = new OutlierClipper<double>(1.0, 99.0);
        outlier.Fit(mat);
        var missing = new MissingIndicator<double>(MissingIndicatorFeatures.All);
        missing.Fit(matNaN);

        Bench("MADClipper.FitTransform_1024x64_x5", () =>
        {
            for (int i = 0; i < 5; i++) _ = mad.FitTransform(mat);
        });
        Bench("MADClipper.Transform_1024x64_x10", () =>
        {
            for (int i = 0; i < 10; i++) _ = mad.Transform(mat);
        });
        Bench("Winsorizer.FitTransform_1024x64_x5", () =>
        {
            for (int i = 0; i < 5; i++) _ = winsor.FitTransform(mat);
        });
        Bench("IQRClipper.FitTransform_1024x64_x5", () =>
        {
            for (int i = 0; i < 5; i++) _ = iqr.FitTransform(mat);
        });
        Bench("IQRClipper.Transform_1024x64_x10", () =>
        {
            for (int i = 0; i < 10; i++) _ = iqr.Transform(mat);
        });
        Bench("ThresholdClipper.Transform_1024x64_x10", () =>
        {
            for (int i = 0; i < 10; i++) _ = thresh.Transform(mat);
        });
        Bench("OutlierClipper.FitTransform_1024x64_x5", () =>
        {
            for (int i = 0; i < 5; i++) _ = outlier.FitTransform(mat);
        });
        Bench("MissingIndicator.FitTransform_1024x64_x5", () =>
        {
            for (int i = 0; i < 5; i++) _ = missing.FitTransform(matNaN);
        });
        Bench("MissingIndicator.Transform_1024x64_x10", () =>
        {
            for (int i = 0; i < 10; i++) _ = missing.Transform(matNaN);
        });
    }
}
