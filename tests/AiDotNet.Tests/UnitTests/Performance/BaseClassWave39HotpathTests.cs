using System;
using System.Diagnostics;
using AiDotNet.Tests.Helpers;
using AiDotNet.LinearAlgebra;
using AiDotNet.Preprocessing.Encoders;
using AiDotNet.Tensors.Engines.Autodiff;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNet.Tests.UnitTests.Performance;

public class BaseClassWave39HotpathTests
{
    private readonly ITestOutputHelper _output;

    public BaseClassWave39HotpathTests(ITestOutputHelper output)
    {
        _output = output;
    }

    private static Matrix<double> MakeCategoricalDoubleMatrix(int rows, int cols, int nCats, int seed)
    {
        var rng = new Random(seed);
        var m = new Matrix<double>(rows, cols);
        var span = m.AsWritableSpan();
        for (int i = 0; i < span.Length; i++)
        {
            span[i] = rng.Next(0, nCats);
        }
        return m;
    }

    private static Matrix<float> MakeCategoricalFloatMatrix(int rows, int cols, int nCats, int seed)
    {
        var rng = new Random(seed);
        var m = new Matrix<float>(rows, cols);
        var span = m.AsWritableSpan();
        for (int i = 0; i < span.Length; i++)
        {
            span[i] = rng.Next(0, nCats);
        }
        return m;
    }

    private static Vector<double> MakeDoubleTarget(int rows, int seed, bool binary = false)
    {
        var rng = new Random(seed);
        var v = new Vector<double>(rows);
        var span = v.AsWritableSpan();
        for (int i = 0; i < rows; i++)
        {
            span[i] = binary ? rng.Next(0, 2) : rng.NextDouble() * 10.0;
        }
        if (binary && rows >= 2)
        {
            span[0] = 0.0;
            span[1] = 1.0;
        }
        return v;
    }

    private static Vector<float> MakeFloatTarget(int rows, int seed, bool binary = false)
    {
        var rng = new Random(seed);
        var v = new Vector<float>(rows);
        var span = v.AsWritableSpan();
        for (int i = 0; i < rows; i++)
        {
            span[i] = binary ? rng.Next(0, 2) : (float)(rng.NextDouble() * 10.0);
        }
        if (binary && rows >= 2)
        {
            span[0] = 0f;
            span[1] = 1f;
        }
        return v;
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
    public void BinaryEncoder_FitTransformInverse_Parity()
    {
        var mD = MakeCategoricalDoubleMatrix(64, 6, 7, 3901);
        var fastD = new BinaryEncoder<double>(BinaryEncoderHandleUnknown.AllZeros);
        var fastOutD = fastD.FitTransform(mD);
        var fastInvD = fastD.InverseTransform(fastOutD);

        var tapeD = new BinaryEncoder<double>(BinaryEncoderHandleUnknown.AllZeros);
        Matrix<double> tapeOutD, tapeInvD;
        using (new GradientTape<double>())
        {
            tapeOutD = tapeD.FitTransform(mD);
            tapeInvD = tapeD.InverseTransform(tapeOutD);
        }
        AssertMatricesClose(tapeOutD, fastOutD, 1e-12);
        AssertMatricesClose(tapeInvD, fastInvD, 1e-12);

        var mF = MakeCategoricalFloatMatrix(64, 6, 7, 3902);
        var fastF = new BinaryEncoder<float>(BinaryEncoderHandleUnknown.AllZeros);
        var fastOutF = fastF.FitTransform(mF);
        var fastInvF = fastF.InverseTransform(fastOutF);

        var tapeF = new BinaryEncoder<float>(BinaryEncoderHandleUnknown.AllZeros);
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
    public void HelmertEncoder_Standard_And_Reversed_Parity()
    {
        var mD = MakeCategoricalDoubleMatrix(64, 6, 5, 3911);
        foreach (bool rev in new[] { false, true })
        {
            var fastD = new HelmertEncoder<double>(HelmertHandleUnknown.UseZeros, reversed: rev);
            var fastOutD = fastD.FitTransform(mD);
            var tapeD = new HelmertEncoder<double>(HelmertHandleUnknown.UseZeros, reversed: rev);
            Matrix<double> tapeOutD;
            using (new GradientTape<double>())
            {
                tapeOutD = tapeD.FitTransform(mD);
            }
            AssertMatricesClose(tapeOutD, fastOutD, 1e-12);
        }

        var mF = MakeCategoricalFloatMatrix(64, 6, 5, 3912);
        var fastF = new HelmertEncoder<float>(HelmertHandleUnknown.UseZeros, reversed: false);
        var fastOutF = fastF.FitTransform(mF);
        var tapeF = new HelmertEncoder<float>(HelmertHandleUnknown.UseZeros, reversed: false);
        Matrix<float> tapeOutF;
        using (new GradientTape<float>())
        {
            tapeOutF = tapeF.FitTransform(mF);
        }
        AssertMatricesClose(tapeOutF, fastOutF, 1e-5f);
    }

    [Fact]
    public void CountEncoder_FitTransform_Parity()
    {
        var mD = MakeCategoricalDoubleMatrix(64, 8, 6, 3921);
        foreach (bool norm in new[] { false, true })
        {
            var fastD = new CountEncoder<double>(normalize: norm, logTransform: norm);
            var fastOutD = fastD.FitTransform(mD);
            var tapeD = new CountEncoder<double>(normalize: norm, logTransform: norm);
            Matrix<double> tapeOutD;
            using (new GradientTape<double>())
            {
                tapeOutD = tapeD.FitTransform(mD);
            }
            AssertMatricesClose(tapeOutD, fastOutD, 1e-11);
        }

        var mF = MakeCategoricalFloatMatrix(64, 8, 6, 3922);
        var fastF = new CountEncoder<float>(normalize: true, logTransform: false);
        var fastOutF = fastF.FitTransform(mF);
        var tapeF = new CountEncoder<float>(normalize: true, logTransform: false);
        Matrix<float> tapeOutF;
        using (new GradientTape<float>())
        {
            tapeOutF = tapeF.FitTransform(mF);
        }
        AssertMatricesClose(tapeOutF, fastOutF, 1e-5f);
    }

    [Fact]
    public void TargetEncoder_FitTransform_Parity()
    {
        var mD = MakeCategoricalDoubleMatrix(64, 8, 6, 3931);
        var yD = MakeDoubleTarget(64, 3932, binary: false);
        var fastD = new TargetEncoder<double>(smoothing: 2.0, minSamplesLeaf: 3);
        var fastOutD = fastD.FitTransform(mD, yD);
        var tapeD = new TargetEncoder<double>(smoothing: 2.0, minSamplesLeaf: 3);
        Matrix<double> tapeOutD;
        using (new GradientTape<double>())
        {
            tapeOutD = tapeD.FitTransform(mD, yD);
        }
        AssertMatricesClose(tapeOutD, fastOutD, 1e-11);

        var mF = MakeCategoricalFloatMatrix(64, 8, 6, 3933);
        var yF = MakeFloatTarget(64, 3934, binary: false);
        var fastF = new TargetEncoder<float>(smoothing: 2.0, minSamplesLeaf: 3);
        var fastOutF = fastF.FitTransform(mF, yF);
        var tapeF = new TargetEncoder<float>(smoothing: 2.0, minSamplesLeaf: 3);
        Matrix<float> tapeOutF;
        using (new GradientTape<float>())
        {
            tapeOutF = tapeF.FitTransform(mF, yF);
        }
        AssertMatricesClose(tapeOutF, fastOutF, 1e-4f);
    }

    [Fact]
    public void WOEEncoder_FitTransform_Parity()
    {
        var mD = MakeCategoricalDoubleMatrix(64, 8, 6, 3941);
        var yD = MakeDoubleTarget(64, 3942, binary: true);
        var fastD = new WOEEncoder<double>(regularization: 0.5);
        var fastOutD = fastD.FitTransform(mD, yD);
        var tapeD = new WOEEncoder<double>(regularization: 0.5);
        Matrix<double> tapeOutD;
        using (new GradientTape<double>())
        {
            tapeOutD = tapeD.FitTransform(mD, yD);
        }
        AssertMatricesClose(tapeOutD, fastOutD, 1e-11);

        var mF = MakeCategoricalFloatMatrix(64, 8, 6, 3943);
        var yF = MakeFloatTarget(64, 3944, binary: true);
        var fastF = new WOEEncoder<float>(regularization: 0.5);
        var fastOutF = fastF.FitTransform(mF, yF);
        var tapeF = new WOEEncoder<float>(regularization: 0.5);
        Matrix<float> tapeOutF;
        using (new GradientTape<float>())
        {
            tapeOutF = tapeF.FitTransform(mF, yF);
        }
        AssertMatricesClose(tapeOutF, fastOutF, 1e-4f);
    }

    [Fact]
    public void JamesSteinEncoder_CategoryValueMap_Parity()
    {
        var mD = MakeCategoricalDoubleMatrix(64, 8, 6, 3951);
        var yD = MakeDoubleTarget(64, 3952, binary: false);
        var fastD = new JamesSteinEncoder<double>();
        var fastOutD = fastD.FitTransform(mD, yD);
        var tapeD = new JamesSteinEncoder<double>();
        Matrix<double> tapeOutD;
        using (new GradientTape<double>())
        {
            tapeOutD = tapeD.FitTransform(mD, yD);
        }
        AssertMatricesClose(tapeOutD, fastOutD, 1e-11);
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
        _output.WriteLine($"WAVE39_BENCH|{name}|{times[runs / 2]:F4}|{allocs[runs / 2]}");
    }

    [Fact]
    public void Wave39_Benchmarks_Report()
    {
        var cat = MakeCategoricalDoubleMatrix(1024, 16, 8, 3990);
        var yCont = MakeDoubleTarget(1024, 3991, binary: false);
        var yBin = MakeDoubleTarget(1024, 3992, binary: true);

        var bin = new BinaryEncoder<double>();
        bin.Fit(cat);
        var helmert = new HelmertEncoder<double>();
        helmert.Fit(cat);
        var count = new CountEncoder<double>(normalize: true);
        count.Fit(cat);
        var target = new TargetEncoder<double>(smoothing: 1.0);
        target.Fit(cat, yCont);
        var woe = new WOEEncoder<double>(regularization: 0.5);
        woe.Fit(cat, yBin);
        var js = new JamesSteinEncoder<double>();
        js.Fit(cat, yCont);

        Bench("BinaryEncoder.Transform_1024x16_x5", () =>
        {
            for (int i = 0; i < 5; i++) _ = bin.Transform(cat);
        });
        Bench("HelmertEncoder.Transform_1024x16_x5", () =>
        {
            for (int i = 0; i < 5; i++) _ = helmert.Transform(cat);
        });
        Bench("CountEncoder.FitTransform_1024x16_x5", () =>
        {
            for (int i = 0; i < 5; i++) _ = count.FitTransform(cat);
        });
        Bench("TargetEncoder.FitTransform_1024x16_x5", () =>
        {
            for (int i = 0; i < 5; i++) _ = target.FitTransform(cat, yCont);
        });
        Bench("WOEEncoder.FitTransform_1024x16_x5", () =>
        {
            for (int i = 0; i < 5; i++) _ = woe.FitTransform(cat, yBin);
        });
        Bench("CategoryValueMap.JamesStein_Transform_1024x16_x10", () =>
        {
            for (int i = 0; i < 10; i++) _ = js.Transform(cat);
        });
    }
}
