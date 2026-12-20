using System;
using System.Diagnostics;
using AiDotNet.Tests.Helpers;
using AiDotNet.Preprocessing.Encoders;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNet.Tests.UnitTests.Performance;

public class BaseClassWave40HotpathTests
{
    private readonly ITestOutputHelper _output;

    public BaseClassWave40HotpathTests(ITestOutputHelper output)
    {
        _output = output;
    }

    private static Matrix<double> MakeCategoricalDouble(int rows, int cols, int nCats, int seed, double unknownChance = 0.0)
    {
        var rng = new Random(seed);
        var m = new Matrix<double>(rows, cols);
        for (int i = 0; i < rows; i++)
        {
            for (int j = 0; j < cols; j++)
            {
                if (unknownChance > 0.0 && rng.NextDouble() < unknownChance)
                {
                    m[i, j] = 999.0 + j;
                }
                else
                {
                    m[i, j] = rng.Next(0, nCats) * 2.0 + 1.0;
                }
            }
        }
        return m;
    }

    private static Matrix<float> MakeCategoricalFloat(int rows, int cols, int nCats, int seed, double unknownChance = 0.0)
    {
        var d = MakeCategoricalDouble(rows, cols, nCats, seed, unknownChance);
        var f = new Matrix<float>(rows, cols);
        for (int i = 0; i < rows; i++)
        {
            for (int j = 0; j < cols; j++)
            {
                f[i, j] = (float)d[i, j];
            }
        }
        return f;
    }

    private static Vector<double> MakeTargetDouble(int rows, int seed)
    {
        var rng = new Random(seed);
        var v = new Vector<double>(rows);
        for (int i = 0; i < rows; i++)
        {
            v[i] = rng.NextDouble() * 10.0 - 3.0;
        }
        return v;
    }

    private static Vector<float> MakeTargetFloat(int rows, int seed)
    {
        var d = MakeTargetDouble(rows, seed);
        var f = new Vector<float>(rows);
        for (int i = 0; i < rows; i++)
        {
            f[i] = (float)d[i];
        }
        return f;
    }

    private static void AssertMatrixClose(Matrix<double> expected, Matrix<double> actual, double tol)
    {
        Assert.Equal(expected.Rows, actual.Rows);
        Assert.Equal(expected.Columns, actual.Columns);
        for (int i = 0; i < expected.Rows; i++)
        {
            for (int j = 0; j < expected.Columns; j++)
            {
                double e = expected[i, j];
                double a = actual[i, j];
                if (double.IsNaN(e))
                {
                    Assert.True(double.IsNaN(a), $"Expected NaN at [{i},{j}], got {a}");
                }
                else
                {
                    Assert.True(Math.Abs(e - a) <= tol, $"Mismatch at [{i},{j}]: expected {e}, actual {a}, diff {Math.Abs(e - a)}");
                }
            }
        }
    }

    private static void AssertMatrixClose(Matrix<float> expected, Matrix<float> actual, float tol)
    {
        Assert.Equal(expected.Rows, actual.Rows);
        Assert.Equal(expected.Columns, actual.Columns);
        for (int i = 0; i < expected.Rows; i++)
        {
            for (int j = 0; j < expected.Columns; j++)
            {
                float e = expected[i, j];
                float a = actual[i, j];
                if (float.IsNaN(e))
                {
                    Assert.True(float.IsNaN(a), $"Expected NaN at [{i},{j}], got {a}");
                }
                else
                {
                    Assert.True(Math.Abs(e - a) <= tol, $"Mismatch at [{i},{j}]: expected {e}, actual {a}, diff {Math.Abs(e - a)}");
                }
            }
        }
    }

    [Fact]
    public void BaseNEncoder_Transform_Parity()
    {
        var trainD = MakeCategoricalDouble(96, 6, 8, 4001);
        var testD = MakeCategoricalDouble(48, 6, 8, 4002, unknownChance: 0.15);
        int[] cols = new[] { 0, 2, 4, 5 };

        foreach (int baseVal in new[] { 2, 3 })
        {
            var fast = new BaseNEncoder<double>(baseVal, BaseNHandleUnknown.UseZeros, cols);
            fast.Fit(trainD);
            var outFast = fast.Transform(testD);

            Matrix<double> outRef;
            using (new GradientTape<double>())
            {
                var slow = new BaseNEncoder<double>(baseVal, BaseNHandleUnknown.UseZeros, cols);
                slow.Fit(trainD);
                outRef = slow.Transform(testD);
            }
            AssertMatrixClose(outRef, outFast, 1e-12);
        }

        var trainF = MakeCategoricalFloat(96, 6, 8, 4003);
        var testF = MakeCategoricalFloat(48, 6, 8, 4004, unknownChance: 0.15);
        var fastF = new BaseNEncoder<float>(3, BaseNHandleUnknown.UseZeros, cols);
        fastF.Fit(trainF);
        var outFastF = fastF.Transform(testF);
        Matrix<float> outRefF;
        using (new GradientTape<float>())
        {
            var slowF = new BaseNEncoder<float>(3, BaseNHandleUnknown.UseZeros, cols);
            slowF.Fit(trainF);
            outRefF = slowF.Transform(testF);
        }
        AssertMatrixClose(outRefF, outFastF, 1e-6f);
    }

    [Fact]
    public void BackwardDifferenceEncoder_Transform_Parity()
    {
        var trainD = MakeCategoricalDouble(96, 6, 6, 4011);
        var testD = MakeCategoricalDouble(48, 6, 6, 4012, unknownChance: 0.15);
        int[] cols = new[] { 0, 1, 3, 5 };

        var fast = new BackwardDifferenceEncoder<double>(BackwardDifferenceHandleUnknown.UseZeros, cols);
        fast.Fit(trainD);
        var outFast = fast.Transform(testD);

        Matrix<double> outRef;
        using (new GradientTape<double>())
        {
            var slow = new BackwardDifferenceEncoder<double>(BackwardDifferenceHandleUnknown.UseZeros, cols);
            slow.Fit(trainD);
            outRef = slow.Transform(testD);
        }
        AssertMatrixClose(outRef, outFast, 1e-12);

        var trainF = MakeCategoricalFloat(96, 6, 6, 4013);
        var testF = MakeCategoricalFloat(48, 6, 6, 4014, unknownChance: 0.15);
        var fastF = new BackwardDifferenceEncoder<float>(BackwardDifferenceHandleUnknown.UseZeros, cols);
        fastF.Fit(trainF);
        var outFastF = fastF.Transform(testF);
        Matrix<float> outRefF;
        using (new GradientTape<float>())
        {
            var slowF = new BackwardDifferenceEncoder<float>(BackwardDifferenceHandleUnknown.UseZeros, cols);
            slowF.Fit(trainF);
            outRefF = slowF.Transform(testF);
        }
        AssertMatrixClose(outRefF, outFastF, 1e-6f);
    }

    [Fact]
    public void SumEncoder_Transform_Parity()
    {
        var trainD = MakeCategoricalDouble(96, 6, 6, 4021);
        var testD = MakeCategoricalDouble(48, 6, 6, 4022, unknownChance: 0.15);
        int[] cols = new[] { 1, 2, 4 };

        var fast = new SumEncoder<double>(SumEncoderHandleUnknown.UseZeros, cols);
        fast.Fit(trainD);
        var outFast = fast.Transform(testD);

        Matrix<double> outRef;
        using (new GradientTape<double>())
        {
            var slow = new SumEncoder<double>(SumEncoderHandleUnknown.UseZeros, cols);
            slow.Fit(trainD);
            outRef = slow.Transform(testD);
        }
        AssertMatrixClose(outRef, outFast, 1e-12);

        var trainF = MakeCategoricalFloat(96, 6, 6, 4023);
        var testF = MakeCategoricalFloat(48, 6, 6, 4024, unknownChance: 0.15);
        var fastF = new SumEncoder<float>(SumEncoderHandleUnknown.UseZeros, cols);
        fastF.Fit(trainF);
        var outFastF = fastF.Transform(testF);
        Matrix<float> outRefF;
        using (new GradientTape<float>())
        {
            var slowF = new SumEncoder<float>(SumEncoderHandleUnknown.UseZeros, cols);
            slowF.Fit(trainF);
            outRefF = slowF.Transform(testF);
        }
        AssertMatrixClose(outRefF, outFastF, 1e-6f);
    }

    [Fact]
    public void MEstimateEncoder_FitTransform_Parity()
    {
        var trainD = MakeCategoricalDouble(96, 6, 8, 4031);
        var targetD = MakeTargetDouble(96, 4032);
        var testD = MakeCategoricalDouble(48, 6, 8, 4033, unknownChance: 0.15);
        int[] cols = new[] { 0, 2, 3, 5 };

        var fast = new MEstimateEncoder<double>(2.5, MEstimateHandleUnknown.UseGlobalMean, cols);
        fast.Fit(trainD, targetD);
        var outFast = fast.Transform(testD);

        Matrix<double> outRef;
        using (new GradientTape<double>())
        {
            var slow = new MEstimateEncoder<double>(2.5, MEstimateHandleUnknown.UseGlobalMean, cols);
            slow.Fit(trainD, targetD);
            outRef = slow.Transform(testD);
        }
        AssertMatrixClose(outRef, outFast, 1e-11);

        var trainF = MakeCategoricalFloat(96, 6, 8, 4034);
        var targetF = MakeTargetFloat(96, 4035);
        var testF = MakeCategoricalFloat(48, 6, 8, 4036, unknownChance: 0.15);
        var fastF = new MEstimateEncoder<float>(2.5, MEstimateHandleUnknown.UseGlobalMean, cols);
        fastF.Fit(trainF, targetF);
        var outFastF = fastF.Transform(testF);

        Matrix<float> outRefF;
        using (new GradientTape<float>())
        {
            var slowF = new MEstimateEncoder<float>(2.5, MEstimateHandleUnknown.UseGlobalMean, cols);
            slowF.Fit(trainF, targetF);
            outRefF = slowF.Transform(testF);
        }
        AssertMatrixClose(outRefF, outFastF, 1e-5f);
    }

    [Fact]
    public void LabelEncoder_FitTransformInverse_Parity()
    {
        var trainD = MakeCategoricalDouble(96, 6, 8, 4041);
        var testD = MakeCategoricalDouble(48, 6, 8, 4042, unknownChance: 0.15);
        int[] cols = new[] { 0, 1, 4, 5 };

        var fast = new LabelEncoder<double>(cols);
        fast.Fit(trainD);
        var encFast = fast.Transform(testD);
        var invFast = fast.InverseTransform(encFast);

        Matrix<double> encRef;
        Matrix<double> invRef;
        using (new GradientTape<double>())
        {
            var slow = new LabelEncoder<double>(cols);
            slow.Fit(trainD);
            encRef = slow.Transform(testD);
            invRef = slow.InverseTransform(encRef);
        }
        AssertMatrixClose(encRef, encFast, 1e-12);
        AssertMatrixClose(invRef, invFast, 1e-12);

        var trainF = MakeCategoricalFloat(96, 6, 8, 4043);
        var testF = MakeCategoricalFloat(48, 6, 8, 4044, unknownChance: 0.15);
        var fastF = new LabelEncoder<float>(cols);
        fastF.Fit(trainF);
        var encFastF = fastF.Transform(testF);
        var invFastF = fastF.InverseTransform(encFastF);

        Matrix<float> encRefF;
        Matrix<float> invRefF;
        using (new GradientTape<float>())
        {
            var slowF = new LabelEncoder<float>(cols);
            slowF.Fit(trainF);
            encRefF = slowF.Transform(testF);
            invRefF = slowF.InverseTransform(encRefF);
        }
        AssertMatrixClose(encRefF, encFastF, 1e-6f);
        AssertMatrixClose(invRefF, invFastF, 1e-6f);
    }

    [Fact]
    public void HashingEncoder_Transform_Parity()
    {
        var trainD = MakeCategoricalDouble(96, 6, 12, 4051);
        var testD = MakeCategoricalDouble(48, 6, 12, 4052, unknownChance: 0.2);
        int[] cols = new[] { 0, 2, 3, 5 };

        foreach (bool altSign in new[] { true, false })
        {
            var fast = new HashingEncoder<double>(8, altSign, cols);
            fast.Fit(trainD);
            var outFast = fast.Transform(testD);

            Matrix<double> outRef;
            using (new GradientTape<double>())
            {
                var slow = new HashingEncoder<double>(8, altSign, cols);
                slow.Fit(trainD);
                outRef = slow.Transform(testD);
            }
            AssertMatrixClose(outRef, outFast, 1e-12);
        }

        var trainF = MakeCategoricalFloat(96, 6, 12, 4053);
        var testF = MakeCategoricalFloat(48, 6, 12, 4054, unknownChance: 0.2);
        var fastF = new HashingEncoder<float>(8, true, cols);
        fastF.Fit(trainF);
        var outFastF = fastF.Transform(testF);
        Matrix<float> outRefF;
        using (new GradientTape<float>())
        {
            var slowF = new HashingEncoder<float>(8, true, cols);
            slowF.Fit(trainF);
            outRefF = slowF.Transform(testF);
        }
        AssertMatrixClose(outRefF, outFastF, 1e-6f);
    }

    [Fact]
    public void Wave40_Benchmarks_Report()
    {
        var data = MakeCategoricalDouble(1024, 16, 8, 4099);
        var target = MakeTargetDouble(1024, 4100);

        var baseN = new BaseNEncoder<double>(3);
        baseN.Fit(data);

        var bwd = new BackwardDifferenceEncoder<double>();
        bwd.Fit(data);

        var sum = new SumEncoder<double>();
        sum.Fit(data);

        var mest = new MEstimateEncoder<double>(2.0);
        mest.Fit(data, target);

        var label = new LabelEncoder<double>();
        label.Fit(data);
        var labelEnc = label.Transform(data);

        var hash = new HashingEncoder<double>(8, true);
        hash.Fit(data);

        Bench("BaseNEncoder.Transform", () => baseN.Transform(data));
        Bench("BackwardDifferenceEncoder.Transform", () => bwd.Transform(data));
        Bench("SumEncoder.Transform", () => sum.Transform(data));
        Bench("MEstimateEncoder.FitTransform", () =>
        {
            var e = new MEstimateEncoder<double>(2.0);
            return e.FitTransform(data, target);
        });
        Bench("LabelEncoder.Transform", () => label.Transform(data));
        Bench("LabelEncoder.InverseTransform", () => label.InverseTransform(labelEnc));
        Bench("HashingEncoder.Transform", () => hash.Transform(data));
    }

    private void Bench(string name, Func<Matrix<double>> action)
    {
        for (int i = 0; i < 2; i++)
        {
            _ = action();
        }

        const int runs = 7;
        var times = new double[runs];
        var allocs = new long[runs];
        for (int i = 0; i < runs; i++)
        {
            long allocBefore = AllocationMeter.GetAllocatedBytes();
            long t0 = Stopwatch.GetTimestamp();
            var res = action();
            long t1 = Stopwatch.GetTimestamp();
            long allocAfter = AllocationMeter.GetAllocatedBytes();
            Assert.True(res.Rows > 0);
            times[i] = (t1 - t0) * 1000.0 / Stopwatch.Frequency;
            allocs[i] = allocAfter - allocBefore;
        }

        Array.Sort(times);
        Array.Sort(allocs);
        _output.WriteLine($"WAVE40_BENCH|{name}|{times[runs / 2]:F4}|{allocs[runs / 2]}");
    }
}
