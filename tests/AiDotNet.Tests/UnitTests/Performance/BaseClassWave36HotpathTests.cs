using System;
using System.Diagnostics;
using AiDotNet.Tests.Helpers;
using AiDotNet.LinearAlgebra;
using AiDotNet.Preprocessing.Imputers;
using AiDotNet.Preprocessing.OutlierHandling;
using AiDotNet.Preprocessing.Scalers;
using AiDotNet.Tensors.Engines.Autodiff;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNet.Tests.UnitTests.Performance;

public class BaseClassWave36HotpathTests
{
    private readonly ITestOutputHelper _output;

    public BaseClassWave36HotpathTests(ITestOutputHelper output)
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
        if (withNaN && rows > 4 && cols > 2)
        {
            span[0 * cols + 1] = double.NaN;
            span[2 * cols + 0] = double.NaN;
            span[3 * cols + 2] = double.NaN;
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
        if (withNaN && rows > 4 && cols > 2)
        {
            span[0 * cols + 1] = float.NaN;
            span[2 * cols + 0] = float.NaN;
            span[3 * cols + 2] = float.NaN;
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

    [Fact]
    public void LpNormScaler_FitTransformInverse_Parity()
    {
        var mD = MakeDoubleMatrix(64, 16, 3601, 10.0, withNaN: false);
        foreach (double p in new[] { 1.0, 2.0, 3.0 })
        {
            var fastD = new LpNormScaler<double>(p);
            var fastOutD = fastD.FitTransform(mD);
            var fastInvD = fastD.InverseTransform(fastOutD);

            var tapeD = new LpNormScaler<double>(p);
            Matrix<double> tapeOutD, tapeInvD;
            using (new GradientTape<double>())
            {
                tapeOutD = tapeD.FitTransform(mD);
                tapeInvD = tapeD.InverseTransform(tapeOutD);
            }
            AssertMatricesClose(tapeOutD, fastOutD, 1e-11);
            AssertMatricesClose(tapeInvD, fastInvD, 1e-11);
        }

        var mF = MakeFloatMatrix(64, 16, 3602, 10.0f, withNaN: false);
        var fastF = new LpNormScaler<float>(2.0);
        var fastOutF = fastF.FitTransform(mF);
        var fastInvF = fastF.InverseTransform(fastOutF);
        var tapeF = new LpNormScaler<float>(2.0);
        Matrix<float> tapeOutF, tapeInvF;
        using (new GradientTape<float>())
        {
            tapeOutF = tapeF.FitTransform(mF);
            tapeInvF = tapeF.InverseTransform(tapeOutF);
        }
        AssertMatricesClose(tapeOutF, fastOutF, 1e-5f);
        AssertMatricesClose(tapeInvF, fastInvF, 1e-5f);
    }

    [Fact]
    public void LogMeanVarianceScaler_FitTransformInverse_Parity()
    {
        var mD = MakeDoubleMatrix(64, 16, 3611, 10.0, withNaN: false);
        var fastD = new LogMeanVarianceScaler<double>();
        var fastOutD = fastD.FitTransform(mD);
        var fastInvD = fastD.InverseTransform(fastOutD);

        var tapeD = new LogMeanVarianceScaler<double>();
        Matrix<double> tapeOutD, tapeInvD;
        using (new GradientTape<double>())
        {
            tapeOutD = tapeD.FitTransform(mD);
            tapeInvD = tapeD.InverseTransform(tapeOutD);
        }
        AssertMatricesClose(tapeOutD, fastOutD, 1e-10);
        AssertMatricesClose(tapeInvD, fastInvD, 1e-9);

        var mF = MakeFloatMatrix(64, 16, 3612, 10.0f, withNaN: false);
        var fastF = new LogMeanVarianceScaler<float>();
        var fastOutF = fastF.FitTransform(mF);
        var fastInvF = fastF.InverseTransform(fastOutF);

        var tapeF = new LogMeanVarianceScaler<float>();
        Matrix<float> tapeOutF, tapeInvF;
        using (new GradientTape<float>())
        {
            tapeOutF = tapeF.FitTransform(mF);
            tapeInvF = tapeF.InverseTransform(tapeOutF);
        }
        AssertMatricesClose(tapeOutF, fastOutF, 1e-4f);
        AssertMatricesClose(tapeInvF, fastInvF, 1e-3f);
    }

    [Fact]
    public void GlobalContrastScaler_FitTransformInverse_Parity()
    {
        var mD = MakeDoubleMatrix(64, 16, 3621, 10.0, withNaN: true);
        var cols = new[] { 0, 2, 5, 15 };
        var fastD = new GlobalContrastScaler<double>(cols);
        var fastOutD = fastD.FitTransform(mD);
        var fastInvD = fastD.InverseTransform(fastOutD);

        var tapeD = new GlobalContrastScaler<double>(cols);
        Matrix<double> tapeOutD, tapeInvD;
        using (new GradientTape<double>())
        {
            tapeOutD = tapeD.FitTransform(mD);
            tapeInvD = tapeD.InverseTransform(tapeOutD);
        }
        AssertMatricesClose(tapeOutD, fastOutD, 1e-12);
        AssertMatricesClose(tapeInvD, fastInvD, 1e-12);

        var mF = MakeFloatMatrix(64, 16, 3622, 10.0f, withNaN: true);
        var fastF = new GlobalContrastScaler<float>(cols);
        var fastOutF = fastF.FitTransform(mF);
        var fastInvF = fastF.InverseTransform(fastOutF);

        var tapeF = new GlobalContrastScaler<float>(cols);
        Matrix<float> tapeOutF, tapeInvF;
        using (new GradientTape<float>())
        {
            tapeOutF = tapeF.FitTransform(mF);
            tapeInvF = tapeF.InverseTransform(tapeOutF);
        }
        AssertMatricesClose(tapeOutF, fastOutF, 1e-5f);
        AssertMatricesClose(tapeInvF, fastInvF, 1e-5f);
    }

    [Fact]
    public void DecimalScaler_FitTransformInverse_Parity()
    {
        var mD = MakeDoubleMatrix(64, 16, 3631, 500.0, withNaN: true);
        var fastD = new DecimalScaler<double>();
        var fastOutD = fastD.FitTransform(mD);
        var fastInvD = fastD.InverseTransform(fastOutD);

        var tapeD = new DecimalScaler<double>();
        Matrix<double> tapeOutD, tapeInvD;
        using (new GradientTape<double>())
        {
            tapeOutD = tapeD.FitTransform(mD);
            tapeInvD = tapeD.InverseTransform(tapeOutD);
        }
        AssertMatricesClose(tapeOutD, fastOutD, 1e-12);
        AssertMatricesClose(tapeInvD, fastInvD, 1e-12);

        var mF = MakeFloatMatrix(64, 16, 3632, 500.0f, withNaN: true);
        var fastF = new DecimalScaler<float>();
        var fastOutF = fastF.FitTransform(mF);
        var fastInvF = fastF.InverseTransform(fastOutF);

        var tapeF = new DecimalScaler<float>();
        Matrix<float> tapeOutF, tapeInvF;
        using (new GradientTape<float>())
        {
            tapeOutF = tapeF.FitTransform(mF);
            tapeInvF = tapeF.InverseTransform(tapeOutF);
        }
        AssertMatricesClose(tapeOutF, fastOutF, 1e-5f);
        AssertMatricesClose(tapeInvF, fastInvF, 1e-5f);
    }

    [Fact]
    public void SimpleImputer_Strategies_Parity()
    {
        var mD = MakeDoubleMatrix(64, 16, 3641, 10.0, withNaN: true);
        foreach (var strat in new[] { ImputationStrategy.Mean, ImputationStrategy.Median, ImputationStrategy.MostFrequent, ImputationStrategy.Constant })
        {
            var fastD = new SimpleImputer<double>(strat, fillValue: -99.0);
            var fastOutD = fastD.FitTransform(mD);

            var tapeD = new SimpleImputer<double>(strat, fillValue: -99.0);
            Matrix<double> tapeOutD;
            using (new GradientTape<double>())
            {
                tapeOutD = tapeD.FitTransform(mD);
            }
            AssertMatricesClose(tapeOutD, fastOutD, 1e-12);
        }

        var mF = MakeFloatMatrix(64, 16, 3642, 10.0f, withNaN: true);
        var fastF = new SimpleImputer<float>(ImputationStrategy.Mean);
        var fastOutF = fastF.FitTransform(mF);
        var tapeF = new SimpleImputer<float>(ImputationStrategy.Mean);
        Matrix<float> tapeOutF;
        using (new GradientTape<float>())
        {
            tapeOutF = tapeF.FitTransform(mF);
        }
        AssertMatricesClose(tapeOutF, fastOutF, 1e-5f);
    }

    [Fact]
    public void ZScoreClipper_FitTransform_ZScores_Mask_Parity()
    {
        var mD = MakeDoubleMatrix(64, 16, 3651, 10.0, withNaN: true);
        mD[5, 0] = 500.0;
        mD[6, 1] = -500.0;

        var fastD = new ZScoreClipper<double>(2.5);
        var fastOutD = fastD.FitTransform(mD);
        var fastZD = fastD.GetZScores(mD);
        var fastMaskD = fastD.GetOutlierMask(mD);

        var tapeD = new ZScoreClipper<double>(2.5);
        Matrix<double> tapeOutD, tapeZD;
        bool[,] tapeMaskD;
        using (new GradientTape<double>())
        {
            tapeOutD = tapeD.FitTransform(mD);
            tapeZD = tapeD.GetZScores(mD);
            tapeMaskD = tapeD.GetOutlierMask(mD);
        }
        AssertMatricesClose(tapeOutD, fastOutD, 1e-12);
        AssertMatricesClose(tapeZD, fastZD, 1e-12);
        for (int r = 0; r < mD.Rows; r++)
        {
            for (int c = 0; c < mD.Columns; c++)
            {
                Assert.Equal(tapeMaskD[r, c], fastMaskD[r, c]);
            }
        }

        var mF = MakeFloatMatrix(64, 16, 3652, 10.0f, withNaN: true);
        mF[5, 0] = 500.0f;
        var fastF = new ZScoreClipper<float>(2.5);
        var fastOutF = fastF.FitTransform(mF);
        var tapeF = new ZScoreClipper<float>(2.5);
        Matrix<float> tapeOutF;
        using (new GradientTape<float>())
        {
            tapeOutF = tapeF.FitTransform(mF);
        }
        AssertMatricesClose(tapeOutF, fastOutF, 1e-4f);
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
        _output.WriteLine($"WAVE36_BENCH|{name}|{times[runs / 2]:F4}|{allocs[runs / 2]}");
    }

    [Fact]
    public void Wave36_Benchmarks_Report()
    {
        var mat = MakeDoubleMatrix(1024, 64, 3690, 100.0, withNaN: false);
        var matNaN = MakeDoubleMatrix(1024, 64, 3691, 100.0, withNaN: true);

        var lpNorm = new LpNormScaler<double>(2.0);
        lpNorm.Fit(mat);
        var logMV = new LogMeanVarianceScaler<double>();
        logMV.Fit(mat);
        var globalContrast = new GlobalContrastScaler<double>();
        globalContrast.Fit(mat);
        var decimalScaler = new DecimalScaler<double>();
        decimalScaler.Fit(mat);
        var imputer = new SimpleImputer<double>(ImputationStrategy.Mean);
        imputer.Fit(matNaN);
        var zClip = new ZScoreClipper<double>(3.0);
        zClip.Fit(mat);

        Bench("LpNormScaler.FitTransform_1024x64_x5", () =>
        {
            for (int i = 0; i < 5; i++) _ = lpNorm.FitTransform(mat);
        });
        Bench("LogMeanVariance.FitTransform_1024x64_x5", () =>
        {
            for (int i = 0; i < 5; i++) _ = logMV.FitTransform(mat);
        });
        Bench("LogMeanVariance.Transform_1024x64_x10", () =>
        {
            for (int i = 0; i < 10; i++) _ = logMV.Transform(mat);
        });
        Bench("GlobalContrast.FitTransform_1024x64_x5", () =>
        {
            for (int i = 0; i < 5; i++) _ = globalContrast.FitTransform(mat);
        });
        Bench("GlobalContrast.Transform_1024x64_x10", () =>
        {
            for (int i = 0; i < 10; i++) _ = globalContrast.Transform(mat);
        });
        Bench("DecimalScaler.FitTransform_1024x64_x5", () =>
        {
            for (int i = 0; i < 5; i++) _ = decimalScaler.FitTransform(mat);
        });
        Bench("SimpleImputer.Mean_FitTransform_1024x64_x5", () =>
        {
            for (int i = 0; i < 5; i++) _ = imputer.FitTransform(matNaN);
        });
        Bench("SimpleImputer.Transform_1024x64_x10", () =>
        {
            for (int i = 0; i < 10; i++) _ = imputer.Transform(matNaN);
        });
        Bench("ZScoreClipper.FitTransform_1024x64_x5", () =>
        {
            for (int i = 0; i < 5; i++) _ = zClip.FitTransform(mat);
        });
        Bench("ZScoreClipper.Transform_1024x64_x10", () =>
        {
            for (int i = 0; i < 10; i++) _ = zClip.Transform(mat);
        });
    }
}
