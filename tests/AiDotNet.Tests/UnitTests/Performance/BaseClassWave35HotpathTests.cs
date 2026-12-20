using System;
using System.Diagnostics;
using AiDotNet.Tests.Helpers;
using AiDotNet.LinearAlgebra;
using AiDotNet.Preprocessing.Scalers;
using AiDotNet.Tensors.Engines.Autodiff;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNet.Tests.UnitTests.Performance;

public class BaseClassWave35HotpathTests
{
    private readonly ITestOutputHelper _output;

    public BaseClassWave35HotpathTests(ITestOutputHelper output)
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
        if (withNaN && rows > 3 && cols > 2)
        {
            span[0 * cols + 1] = double.NaN;
            span[2 * cols + 0] = double.NaN;
            // Make last column constant to test HandleZerosInScale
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
        if (withNaN && rows > 3 && cols > 2)
        {
            span[0 * cols + 1] = float.NaN;
            span[2 * cols + 0] = float.NaN;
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
    public void StandardScaler_FitTransformInverse_Parity()
    {
        var mD = MakeDoubleMatrix(64, 16, 3501, 10.0, withNaN: true);
        var fastD = new StandardScaler<double>();
        var fastOutD = fastD.FitTransform(mD);
        var fastInvD = fastD.InverseTransform(fastOutD);

        var tapeD = new StandardScaler<double>();
        Matrix<double> tapeOutD, tapeInvD;
        using (new GradientTape<double>())
        {
            tapeOutD = tapeD.FitTransform(mD);
            tapeInvD = tapeD.InverseTransform(tapeOutD);
        }
        AssertMatricesClose(tapeOutD, fastOutD, 1e-12);
        AssertMatricesClose(tapeInvD, fastInvD, 1e-12);

        var mF = MakeFloatMatrix(64, 16, 3502, 10.0f, withNaN: true);
        var fastF = new StandardScaler<float>();
        var fastOutF = fastF.FitTransform(mF);
        var fastInvF = fastF.InverseTransform(fastOutF);

        var tapeF = new StandardScaler<float>();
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
    public void MinMaxScaler_FitTransformInverse_Parity()
    {
        var mD = MakeDoubleMatrix(64, 16, 3511, 10.0, withNaN: true);
        var cols = new[] { 0, 2, 4, 6, 15 };
        var fastD = new MinMaxScaler<double>(-1.0, 2.0, cols);
        var fastOutD = fastD.FitTransform(mD);
        var fastInvD = fastD.InverseTransform(fastOutD);

        var tapeD = new MinMaxScaler<double>(-1.0, 2.0, cols);
        Matrix<double> tapeOutD, tapeInvD;
        using (new GradientTape<double>())
        {
            tapeOutD = tapeD.FitTransform(mD);
            tapeInvD = tapeD.InverseTransform(tapeOutD);
        }
        AssertMatricesClose(tapeOutD, fastOutD, 1e-12);
        AssertMatricesClose(tapeInvD, fastInvD, 1e-12);

        var mF = MakeFloatMatrix(64, 16, 3512, 10.0f, withNaN: true);
        var fastF = new MinMaxScaler<float>(-1.0, 2.0, cols);
        var fastOutF = fastF.FitTransform(mF);
        var fastInvF = fastF.InverseTransform(fastOutF);

        var tapeF = new MinMaxScaler<float>(-1.0, 2.0, cols);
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
    public void MaxAbsScaler_FitTransformInverse_Parity()
    {
        var mD = MakeDoubleMatrix(64, 16, 3521, 10.0, withNaN: true);
        var fastD = new MaxAbsScaler<double>();
        var fastOutD = fastD.FitTransform(mD);
        var fastInvD = fastD.InverseTransform(fastOutD);

        var tapeD = new MaxAbsScaler<double>();
        Matrix<double> tapeOutD, tapeInvD;
        using (new GradientTape<double>())
        {
            tapeOutD = tapeD.FitTransform(mD);
            tapeInvD = tapeD.InverseTransform(tapeOutD);
        }
        AssertMatricesClose(tapeOutD, fastOutD, 1e-12);
        AssertMatricesClose(tapeInvD, fastInvD, 1e-12);

        var mF = MakeFloatMatrix(64, 16, 3522, 10.0f, withNaN: true);
        var fastF = new MaxAbsScaler<float>();
        var fastOutF = fastF.FitTransform(mF);
        var fastInvF = fastF.InverseTransform(fastOutF);

        var tapeF = new MaxAbsScaler<float>();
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
    public void Normalizer_L1_L2_Max_Parity()
    {
        var mD = MakeDoubleMatrix(64, 16, 3531, 5.0, withNaN: false);
        // Zero row edge case
        for (int c = 0; c < 16; c++) mD[0, c] = 0.0;

        foreach (var norm in new[] { NormType.L1, NormType.L2, NormType.Max })
        {
            var fastD = new Normalizer<double>(norm, new[] { 0, 1, 2, 3, 4, 5 });
            var fastOutD = fastD.FitTransform(mD);
            var tapeD = new Normalizer<double>(norm, new[] { 0, 1, 2, 3, 4, 5 });
            Matrix<double> tapeOutD;
            using (new GradientTape<double>())
            {
                tapeOutD = tapeD.FitTransform(mD);
            }
            AssertMatricesClose(tapeOutD, fastOutD, 1e-12);
        }

        var mF = MakeFloatMatrix(64, 16, 3532, 5.0f, withNaN: false);
        for (int c = 0; c < 16; c++) mF[0, c] = 0.0f;
        var fastF = new Normalizer<float>(NormType.L2);
        var fastOutF = fastF.FitTransform(mF);
        var tapeF = new Normalizer<float>(NormType.L2);
        Matrix<float> tapeOutF;
        using (new GradientTape<float>())
        {
            tapeOutF = tapeF.FitTransform(mF);
        }
        AssertMatricesClose(tapeOutF, fastOutF, 1e-5f);
    }

    [Fact]
    public void LogScaler_FitTransformInverse_Parity()
    {
        var mD = MakeDoubleMatrix(64, 16, 3541, 10.0, withNaN: true);
        var fastD = new LogScaler<double>();
        var fastOutD = fastD.FitTransform(mD);
        var fastInvD = fastD.InverseTransform(fastOutD);

        var tapeD = new LogScaler<double>();
        Matrix<double> tapeOutD, tapeInvD;
        using (new GradientTape<double>())
        {
            tapeOutD = tapeD.FitTransform(mD);
            tapeInvD = tapeD.InverseTransform(tapeOutD);
        }
        AssertMatricesClose(tapeOutD, fastOutD, 1e-11);
        AssertMatricesClose(tapeInvD, fastInvD, 1e-10);

        var mF = MakeFloatMatrix(64, 16, 3542, 10.0f, withNaN: true);
        var fastF = new LogScaler<float>();
        var fastOutF = fastF.FitTransform(mF);
        var fastInvF = fastF.InverseTransform(fastOutF);

        var tapeF = new LogScaler<float>();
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
    public void RobustScaler_FitTransformInverse_Parity()
    {
        var mD = MakeDoubleMatrix(64, 16, 3551, 10.0, withNaN: true);
        var fastD = new RobustScaler<double>();
        var fastOutD = fastD.FitTransform(mD);
        var fastInvD = fastD.InverseTransform(fastOutD);

        var tapeD = new RobustScaler<double>();
        Matrix<double> tapeOutD, tapeInvD;
        using (new GradientTape<double>())
        {
            tapeOutD = tapeD.FitTransform(mD);
            tapeInvD = tapeD.InverseTransform(tapeOutD);
        }
        AssertMatricesClose(tapeOutD, fastOutD, 1e-12);
        AssertMatricesClose(tapeInvD, fastInvD, 1e-12);

        var mF = MakeFloatMatrix(64, 16, 3552, 10.0f, withNaN: true);
        var fastF = new RobustScaler<float>();
        var fastOutF = fastF.FitTransform(mF);
        var fastInvF = fastF.InverseTransform(fastOutF);

        var tapeF = new RobustScaler<float>();
        Matrix<float> tapeOutF, tapeInvF;
        using (new GradientTape<float>())
        {
            tapeOutF = tapeF.FitTransform(mF);
            tapeInvF = tapeF.InverseTransform(tapeOutF);
        }
        AssertMatricesClose(tapeOutF, fastOutF, 1e-5f);
        AssertMatricesClose(tapeInvF, fastInvF, 1e-5f);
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
        _output.WriteLine($"WAVE35_BENCH|{name}|{times[runs / 2]:F4}|{allocs[runs / 2]}");
    }

    [Fact]
    public void Wave35_Benchmarks_Report()
    {
        var mat = MakeDoubleMatrix(1024, 64, 3590, 10.0, withNaN: false);

        var stdScaler = new StandardScaler<double>();
        stdScaler.Fit(mat);
        var minMax = new MinMaxScaler<double>();
        minMax.Fit(mat);
        var maxAbs = new MaxAbsScaler<double>();
        maxAbs.Fit(mat);
        var normalizer = new Normalizer<double>(NormType.L2);
        normalizer.Fit(mat);
        var logScaler = new LogScaler<double>();
        logScaler.Fit(mat);
        var robust = new RobustScaler<double>();
        robust.Fit(mat);

        Bench("StandardScaler.FitTransform_1024x64_x5", () =>
        {
            for (int i = 0; i < 5; i++) _ = stdScaler.FitTransform(mat);
        });
        Bench("StandardScaler.Transform_1024x64_x10", () =>
        {
            for (int i = 0; i < 10; i++) _ = stdScaler.Transform(mat);
        });
        Bench("MinMaxScaler.FitTransform_1024x64_x5", () =>
        {
            for (int i = 0; i < 5; i++) _ = minMax.FitTransform(mat);
        });
        Bench("MinMaxScaler.Transform_1024x64_x10", () =>
        {
            for (int i = 0; i < 10; i++) _ = minMax.Transform(mat);
        });
        Bench("MaxAbsScaler.FitTransform_1024x64_x5", () =>
        {
            for (int i = 0; i < 5; i++) _ = maxAbs.FitTransform(mat);
        });
        Bench("Normalizer.L2_Transform_1024x64_x10", () =>
        {
            for (int i = 0; i < 10; i++) _ = normalizer.Transform(mat);
        });
        Bench("LogScaler.FitTransform_1024x64_x5", () =>
        {
            for (int i = 0; i < 5; i++) _ = logScaler.FitTransform(mat);
        });
        Bench("LogScaler.Transform_1024x64_x10", () =>
        {
            for (int i = 0; i < 10; i++) _ = logScaler.Transform(mat);
        });
        Bench("RobustScaler.FitTransform_1024x64_x5", () =>
        {
            for (int i = 0; i < 5; i++) _ = robust.FitTransform(mat);
        });
        Bench("RobustScaler.Transform_1024x64_x10", () =>
        {
            for (int i = 0; i < 10; i++) _ = robust.Transform(mat);
        });
    }
}
