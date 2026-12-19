using System;
using System.Diagnostics;
using AiDotNet.ActivationFunctions;
using AiDotNet.LinearAlgebra;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Helpers;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNet.Tests.UnitTests.Performance;

public class BaseClassWave34HotpathTests
{
    private readonly ITestOutputHelper _output;

    public BaseClassWave34HotpathTests(ITestOutputHelper output)
    {
        _output = output;
    }

    private static Tensor<double> MakeDoubleTensor(int[] shape, int seed, double scale = 3.0)
    {
        var rng = new Random(seed);
        var t = new Tensor<double>(shape);
        var span = t.AsWritableSpan();
        for (int i = 0; i < span.Length; i++)
        {
            span[i] = (rng.NextDouble() * 2.0 - 1.0) * scale;
        }
        return t;
    }

    private static Tensor<float> MakeFloatTensor(int[] shape, int seed, float scale = 3.0f)
    {
        var rng = new Random(seed);
        var t = new Tensor<float>(shape);
        var span = t.AsWritableSpan();
        for (int i = 0; i < span.Length; i++)
        {
            span[i] = (float)(rng.NextDouble() * 2.0 - 1.0) * scale;
        }
        return t;
    }

    private static Vector<double> MakeDoubleVector(int length, int seed, double scale = 3.0)
    {
        var rng = new Random(seed);
        var v = new Vector<double>(length);
        var span = v.AsWritableSpan();
        for (int i = 0; i < length; i++)
        {
            span[i] = (rng.NextDouble() * 2.0 - 1.0) * scale;
        }
        return v;
    }

    private static Vector<float> MakeFloatVector(int length, int seed, float scale = 3.0f)
    {
        var rng = new Random(seed);
        var v = new Vector<float>(length);
        var span = v.AsWritableSpan();
        for (int i = 0; i < length; i++)
        {
            span[i] = (float)(rng.NextDouble() * 2.0 - 1.0) * scale;
        }
        return v;
    }

    private static void AssertTensorsClose(Tensor<double> expected, Tensor<double> actual, double tol = 1e-11)
    {
        Assert.Equal(expected.Shape.ToArray(), actual.Shape.ToArray());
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

    private static void AssertTensorsClose(Tensor<float> expected, Tensor<float> actual, float tol = 1e-4f)
    {
        Assert.Equal(expected.Shape.ToArray(), actual.Shape.ToArray());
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

    private static void AssertVectorsClose(Vector<double> expected, Vector<double> actual, double tol = 1e-11)
    {
        Assert.Equal(expected.Length, actual.Length);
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

    private static void AssertVectorsClose(Vector<float> expected, Vector<float> actual, float tol = 1e-4f)
    {
        Assert.Equal(expected.Length, actual.Length);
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
    public void Softmax_ActivateVec_And_Tensor_Parity()
    {
        var actD = new SoftmaxActivation<double>();
        var vecD = MakeDoubleVector(256, 3401, 4.0);
        var fastVecD = actD.Activate(vecD);
        Vector<double> tapeVecD;
        using (new GradientTape<double>())
        {
            tapeVecD = actD.Activate(vecD);
        }
        AssertVectorsClose(tapeVecD, fastVecD, 1e-12);

        var tD = MakeDoubleTensor(new[] { 8, 32 }, 3402, 4.0);
        var fastTD = actD.Activate(tD);
        Tensor<double> tapeTD;
        using (new GradientTape<double>())
        {
            tapeTD = actD.Activate(tD);
        }
        AssertTensorsClose(tapeTD, fastTD, 1e-12);

        var actF = new SoftmaxActivation<float>();
        var vecF = MakeFloatVector(256, 3403, 4.0f);
        var fastVecF = actF.Activate(vecF);
        Vector<float> tapeVecF;
        using (new GradientTape<float>())
        {
            tapeVecF = actF.Activate(vecF);
        }
        AssertVectorsClose(tapeVecF, fastVecF, 1e-5f);

        var tF = MakeFloatTensor(new[] { 8, 32 }, 3404, 4.0f);
        var fastTF = actF.Activate(tF);
        Tensor<float> tapeTF;
        using (new GradientTape<float>())
        {
            tapeTF = actF.Activate(tF);
        }
        AssertTensorsClose(tapeTF, fastTF, 1e-4f);
    }

    [Fact]
    public void Maxout_ActivateVec_And_Tensor_Parity()
    {
        var actD = new MaxoutActivation<double>(4);
        var vecD = MakeDoubleVector(256, 3411, 6.0);
        var fastVecD = actD.Activate(vecD);
        Vector<double> tapeVecD;
        using (new GradientTape<double>())
        {
            tapeVecD = actD.Activate(vecD);
        }
        AssertVectorsClose(tapeVecD, fastVecD, 1e-12);

        var tD = MakeDoubleTensor(new[] { 16, 64 }, 3412, 6.0);
        var fastTD = actD.Activate(tD);
        Tensor<double> tapeTD;
        using (new GradientTape<double>())
        {
            tapeTD = actD.Activate(tD);
        }
        AssertTensorsClose(tapeTD, fastTD, 1e-12);

        var actF = new MaxoutActivation<float>(4);
        var vecF = MakeFloatVector(256, 3413, 6.0f);
        var fastVecF = actF.Activate(vecF);
        Vector<float> tapeVecF;
        using (new GradientTape<float>())
        {
            tapeVecF = actF.Activate(vecF);
        }
        AssertVectorsClose(tapeVecF, fastVecF, 1e-5f);

        var tF = MakeFloatTensor(new[] { 16, 64 }, 3414, 6.0f);
        var fastTF = actF.Activate(tF);
        Tensor<float> tapeTF;
        using (new GradientTape<float>())
        {
            tapeTF = actF.Activate(tF);
        }
        AssertTensorsClose(tapeTF, fastTF, 1e-4f);
    }

    [Fact]
    public void GumbelSoftmax_Activate_Parity()
    {
        var tD = MakeDoubleTensor(new[] { 16, 64 }, 3421, 3.0);
        var actFastD = new GumbelSoftmaxActivation<double>(0.7, seed: 34210);
        var actTapeD = new GumbelSoftmaxActivation<double>(0.7, seed: 34210);
        var fastActD = actFastD.Activate(tD);
        Tensor<double> tapeActD;
        using (new GradientTape<double>())
        {
            tapeActD = actTapeD.Activate(tD);
        }
        AssertTensorsClose(tapeActD, fastActD, 1e-11);

        var tF = MakeFloatTensor(new[] { 16, 64 }, 3422, 3.0f);
        var actFastF = new GumbelSoftmaxActivation<float>(0.7, seed: 34220);
        var actTapeF = new GumbelSoftmaxActivation<float>(0.7, seed: 34220);
        var fastActF = actFastF.Activate(tF);
        Tensor<float> tapeActF;
        using (new GradientTape<float>())
        {
            tapeActF = actTapeF.Activate(tF);
        }
        AssertTensorsClose(tapeActF, fastActF, 1e-4f);
    }

    [Fact]
    public void ExactGELU_Activate_And_Derivative_Parity()
    {
        var actD = new ExactGELUActivation<double>();
        var tD = MakeDoubleTensor(new[] { 16, 64 }, 3431, 6.0);
        var fastActD = actD.Activate(tD);
        var fastDerD = actD.Derivative(tD);
        Tensor<double> tapeActD, tapeDerD;
        using (new GradientTape<double>())
        {
            tapeActD = actD.Activate(tD);
            tapeDerD = actD.Derivative(tD);
        }
        AssertTensorsClose(tapeActD, fastActD, 1e-10);
        AssertTensorsClose(tapeDerD, fastDerD, 1e-10);

        var actF = new ExactGELUActivation<float>();
        var tF = MakeFloatTensor(new[] { 16, 64 }, 3432, 6.0f);
        var fastActF = actF.Activate(tF);
        var fastDerF = actF.Derivative(tF);
        Tensor<float> tapeActF, tapeDerF;
        using (new GradientTape<float>())
        {
            tapeActF = actF.Activate(tF);
            tapeDerF = actF.Derivative(tF);
        }
        AssertTensorsClose(tapeActF, fastActF, 1e-5f);
        AssertTensorsClose(tapeDerF, fastDerF, 1e-5f);
    }

    [Fact]
    public void Squash_Activate_And_Derivative_Parity()
    {
        var actD = new SquashActivation<double>();
        var tD = MakeDoubleTensor(new[] { 8, 16 }, 3441, 2.0);
        // Zero row edge case
        for (int j = 0; j < 16; j++)
        {
            tD.AsWritableSpan()[j] = 0.0;
        }
        var fastActD = actD.Activate(tD);
        var fastDerD = actD.Derivative(tD);
        Tensor<double> tapeActD, tapeDerD;
        using (new GradientTape<double>())
        {
            tapeActD = actD.Activate(tD);
            tapeDerD = actD.Derivative(tD);
        }
        AssertTensorsClose(tapeActD, fastActD, 1e-10);
        AssertTensorsClose(tapeDerD, fastDerD, 1e-10);

        var actF = new SquashActivation<float>();
        var tF = MakeFloatTensor(new[] { 8, 16 }, 3442, 2.0f);
        for (int j = 0; j < 16; j++)
        {
            tF.AsWritableSpan()[j] = 0.0f;
        }
        var fastActF = actF.Activate(tF);
        var fastDerF = actF.Derivative(tF);
        Tensor<float> tapeActF, tapeDerF;
        using (new GradientTape<float>())
        {
            tapeActF = actF.Activate(tF);
            tapeDerF = actF.Derivative(tF);
        }
        AssertTensorsClose(tapeActF, fastActF, 1e-5f);
        AssertTensorsClose(tapeDerF, fastDerF, 1e-5f);
    }

    [Fact]
    public void Sparsemax_ActivateVec_And_Tensor_Parity()
    {
        var actD = new SparsemaxActivation<double>();
        var vecD = MakeDoubleVector(128, 3451, 3.0);
        var fastVecD = actD.Activate(vecD);
        Vector<double> tapeVecD;
        using (new GradientTape<double>())
        {
            tapeVecD = actD.Activate(vecD);
        }
        AssertVectorsClose(tapeVecD, fastVecD, 1e-12);

        var tD = MakeDoubleTensor(new[] { 8, 32 }, 3452, 3.0);
        var fastTD = actD.Activate(tD);
        Tensor<double> tapeTD;
        using (new GradientTape<double>())
        {
            tapeTD = actD.Activate(tD);
        }
        AssertTensorsClose(tapeTD, fastTD, 1e-12);

        var actF = new SparsemaxActivation<float>();
        var vecF = MakeFloatVector(128, 3453, 3.0f);
        var fastVecF = actF.Activate(vecF);
        Vector<float> tapeVecF;
        using (new GradientTape<float>())
        {
            tapeVecF = actF.Activate(vecF);
        }
        AssertVectorsClose(tapeVecF, fastVecF, 1e-5f);

        var tF = MakeFloatTensor(new[] { 8, 32 }, 3454, 3.0f);
        var fastTF = actF.Activate(tF);
        Tensor<float> tapeTF;
        using (new GradientTape<float>())
        {
            tapeTF = actF.Activate(tF);
        }
        AssertTensorsClose(tapeTF, fastTF, 1e-4f);
    }

    // GC.GetAllocatedBytesForCurrentThread is absent from the net471 reference assembly; there the
    // allocation column reads 0 (unavailable) while timings and the parity tests still run.
    private static long GetThreadAllocatedBytes()
    {
#if NET5_0_OR_GREATER
        return GC.GetAllocatedBytesForCurrentThread();
#else
        return 0;
#endif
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
            long beforeAlloc = GetThreadAllocatedBytes();
            long t0 = Stopwatch.GetTimestamp();
            action();
            long t1 = Stopwatch.GetTimestamp();
            long afterAlloc = GetThreadAllocatedBytes();
            times[i] = (t1 - t0) * 1000.0 / Stopwatch.Frequency;
            allocs[i] = afterAlloc - beforeAlloc;
        }

        Array.Sort(times);
        Array.Sort(allocs);
        _output.WriteLine($"WAVE34_BENCH|{name}|{times[runs / 2]:F4}|{allocs[runs / 2]}");
    }

    [Fact]
    public void Wave34_Benchmarks_Report()
    {
        var vec65k = MakeDoubleVector(65536, 3490, 3.0);
        var vec4k = MakeDoubleVector(4096, 3491, 3.0);
        var mat256 = MakeDoubleTensor(new[] { 256, 256 }, 3492, 3.0);
        var mat64x32 = MakeDoubleTensor(new[] { 64, 32 }, 3493, 2.0);

        var softmax = new SoftmaxActivation<double>();
        var maxout = new MaxoutActivation<double>(4);
        var gumbel = new GumbelSoftmaxActivation<double>(0.7, seed: 3499);
        var exactGelu = new ExactGELUActivation<double>();
        var squash = new SquashActivation<double>();
        var sparsemax = new SparsemaxActivation<double>();

        Bench("Softmax.ActivateVec_65536_double_x10", () =>
        {
            for (int i = 0; i < 10; i++) _ = softmax.Activate(vec65k);
        });
        Bench("Softmax.Activate_256x256_double_x10", () =>
        {
            for (int i = 0; i < 10; i++)
            {
                var r = softmax.Activate(mat256);
                TensorAllocator.Return(r);
            }
        });
        Bench("Maxout.ActivateVec_65536_double_x10", () =>
        {
            for (int i = 0; i < 10; i++) _ = maxout.Activate(vec65k);
        });
        Bench("Maxout.Activate_256x256_double_x10", () =>
        {
            for (int i = 0; i < 10; i++)
            {
                var r = maxout.Activate(mat256);
                TensorAllocator.Return(r);
            }
        });
        Bench("GumbelSoftmax.Activate_256x256_double_x10", () =>
        {
            for (int i = 0; i < 10; i++)
            {
                var r = gumbel.Activate(mat256);
                TensorAllocator.Return(r);
            }
        });
        Bench("ExactGELU.Activate_256x256_double_x10", () =>
        {
            for (int i = 0; i < 10; i++)
            {
                var r = exactGelu.Activate(mat256);
                TensorAllocator.Return(r);
            }
        });
        Bench("ExactGELU.Derivative_256x256_double_x10", () =>
        {
            for (int i = 0; i < 10; i++)
            {
                var r = exactGelu.Derivative(mat256);
                TensorAllocator.Return(r);
            }
        });
        Bench("Squash.Activate_256x256_double_x10", () =>
        {
            for (int i = 0; i < 10; i++)
            {
                var r = squash.Activate(mat256);
                TensorAllocator.Return(r);
            }
        });
        Bench("Squash.Derivative_64x32_double_x10", () =>
        {
            for (int i = 0; i < 10; i++)
            {
                var r = squash.Derivative(mat64x32);
                TensorAllocator.Return(r);
            }
        });
        Bench("Sparsemax.ActivateVec_4096_double_x10", () =>
        {
            for (int i = 0; i < 10; i++) _ = sparsemax.Activate(vec4k);
        });
        Bench("Sparsemax.Activate_256x256_double_x10", () =>
        {
            for (int i = 0; i < 10; i++)
            {
                var r = sparsemax.Activate(mat256);
                TensorAllocator.Return(r);
            }
        });
    }
}
