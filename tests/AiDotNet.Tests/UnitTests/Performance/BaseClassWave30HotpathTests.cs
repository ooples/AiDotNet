using System;
using System.Diagnostics;
using AiDotNet.ActivationFunctions;
using AiDotNet.LinearAlgebra;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNetTests.UnitTests.Performance;

public class BaseClassWave30HotpathTests
{
    private readonly ITestOutputHelper _output;

    public BaseClassWave30HotpathTests(ITestOutputHelper output)
    {
        _output = output;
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

    private static (double MedianMs, long AllocBytes) Measure(Action action, int warmup = 2, int runs = 7)
    {
        for (int i = 0; i < warmup; i++)
        {
            action();
        }

        var times = new double[runs];
        var allocs = new long[runs];
        double tickToMs = 1000.0 / Stopwatch.Frequency;
        for (int i = 0; i < runs; i++)
        {
            long allocBefore = GetThreadAllocatedBytes();
            long start = Stopwatch.GetTimestamp();
            action();
            long elapsed = Stopwatch.GetTimestamp() - start;
            long allocAfter = GetThreadAllocatedBytes();
            times[i] = elapsed * tickToMs;
            allocs[i] = allocAfter - allocBefore;
        }

        Array.Sort(times);
        Array.Sort(allocs);
        return (times[runs / 2], allocs[runs / 2]);
    }

    private static double[] MakeRandomDoubles(int count, int seed, double min = -5.0, double max = 5.0)
    {
        var rng = new Random(seed);
        var arr = new double[count];
        double span = max - min;
        for (int i = 0; i < count; i++)
        {
            arr[i] = min + rng.NextDouble() * span;
        }

        return arr;
    }

    private static float[] MakeRandomFloats(int count, int seed, float min = -5.0f, float max = 5.0f)
    {
        var rng = new Random(seed);
        var arr = new float[count];
        float span = max - min;
        for (int i = 0; i < count; i++)
        {
            arr[i] = min + (float)rng.NextDouble() * span;
        }

        return arr;
    }

    private static void AssertTensorsClose(Tensor<double> expected, Tensor<double> actual, int precision = 12)
    {
        Assert.Equal(expected.Shape.ToArray(), actual.Shape.ToArray());
        var eSpan = expected.AsSpan();
        var aSpan = actual.AsSpan();
        for (int i = 0; i < eSpan.Length; i++)
        {
            Assert.Equal(eSpan[i], aSpan[i], precision);
        }
    }

    private static void AssertTensorsClose(Tensor<float> expected, Tensor<float> actual, int precision = 4)
    {
        Assert.Equal(expected.Shape.ToArray(), actual.Shape.ToArray());
        var eSpan = expected.AsSpan();
        var aSpan = actual.AsSpan();
        for (int i = 0; i < eSpan.Length; i++)
        {
            Assert.Equal(eSpan[i], aSpan[i], precision);
        }
    }

    [Fact]
    public void ELUActivation_DirectCpu_MatchesFallback()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            var act = new ELUActivation<double>(alpha: 1.5);
            var xArr = MakeRandomDoubles(1024, 10101, -5.0, 5.0);
            xArr[0] = 0.0;
            var xV = new Vector<double>(xArr);
            var xT = new Tensor<double>((double[])xArr.Clone(), new[] { 32, 32 });

            Vector<double> refV;
            Tensor<double> refT;
            using (new GradientTape<double>())
            {
                refV = act.Activate(xV);
                refT = act.Derivative(xT);
            }

            var fastV = act.Activate(xV);
            for (int i = 0; i < refV.Length; i++)
            {
                Assert.Equal(refV[i], fastV[i], 12);
            }

            var fastT = act.Derivative(xT);
            AssertTensorsClose(refT, fastT, 12);
            TensorAllocator.Return(fastT);
        }
        finally
        {
            AiDotNetEngine.Current = previous;
        }
    }

    [Fact]
    public void SELUActivation_DirectCpu_MatchesFallback()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            var act = new SELUActivation<double>();
            var xArr = MakeRandomDoubles(1024, 10201, -5.0, 5.0);
            xArr[0] = 0.0;
            var xT = new Tensor<double>(xArr, new[] { 32, 32 });
            Tensor<double> refT;
            using (new GradientTape<double>())
            {
                refT = act.Activate(xT);
            }

            var fastT = act.Activate(xT);
            AssertTensorsClose(refT, fastT, 11);
            TensorAllocator.Return(fastT);
        }
        finally
        {
            AiDotNetEngine.Current = previous;
        }
    }

    [Fact]
    public void HardTanhActivation_DirectCpu_MatchesFallback()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            var act = new HardTanhActivation<double>();
            var xArr = MakeRandomDoubles(1024, 10301, -3.0, 3.0);
            xArr[0] = -1.0;
            xArr[1] = 1.0;
            xArr[2] = 0.0;
            var xT = new Tensor<double>(xArr, new[] { 32, 32 });
            Tensor<double> refT;
            using (new GradientTape<double>())
            {
                refT = act.Activate(xT);
            }

            var fastT = act.Activate(xT);
            AssertTensorsClose(refT, fastT, 12);
            TensorAllocator.Return(fastT);
        }
        finally
        {
            AiDotNetEngine.Current = previous;
        }
    }

    [Fact]
    public void SigmoidActivation_DirectCpu_MatchesFallback()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            var act = new SigmoidActivation<double>();
            var xT = new Tensor<double>(MakeRandomDoubles(1024, 10401, -6.0, 6.0), new[] { 32, 32 });
            var yT = new Tensor<double>(MakeRandomDoubles(1024, 10402, 0.01, 0.99), new[] { 32, 32 });

            Tensor<double> refD;
            Tensor<double> refOutD;
            using (new GradientTape<double>())
            {
                refD = act.Derivative(xT);
                refOutD = act.DerivativeFromOutput(yT);
            }

            var fastD = act.Derivative(xT);
            AssertTensorsClose(refD, fastD, 12);
            TensorAllocator.Return(fastD);

            var fastOutD = act.DerivativeFromOutput(yT);
            AssertTensorsClose(refOutD, fastOutD, 12);
            TensorAllocator.Return(fastOutD);

            // Float parity check
            var actF = new SigmoidActivation<float>();
            var xF = new Tensor<float>(MakeRandomFloats(512, 10403, -6.0f, 6.0f), new[] { 16, 32 });
            Tensor<float> refDF;
            using (new GradientTape<float>())
            {
                refDF = actF.Derivative(xF);
            }

            var fastDF = actF.Derivative(xF);
            AssertTensorsClose(refDF, fastDF, 4);
            TensorAllocator.Return(fastDF);
        }
        finally
        {
            AiDotNetEngine.Current = previous;
        }
    }

    [Fact]
    public void LeakyReLUActivation_DirectCpu_MatchesFallback()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            var act = new LeakyReLUActivation<double>(alpha: 0.2);
            var xArr = MakeRandomDoubles(1024, 10501, -5.0, 5.0);
            xArr[0] = 0.0;
            var xV = new Vector<double>(xArr);
            var xT = new Tensor<double>((double[])xArr.Clone(), new[] { 32, 32 });

            Vector<double> refV;
            Tensor<double> refT;
            using (new GradientTape<double>())
            {
                refV = act.Activate(xV);
                refT = act.Derivative(xT);
            }

            var fastV = act.Activate(xV);
            for (int i = 0; i < refV.Length; i++)
            {
                Assert.Equal(refV[i], fastV[i], 12);
            }

            var fastT = act.Derivative(xT);
            AssertTensorsClose(refT, fastT, 12);
            TensorAllocator.Return(fastT);
        }
        finally
        {
            AiDotNetEngine.Current = previous;
        }
    }

    [Fact]
    public void ScaledTanhActivation_DirectCpu_MatchesFallback()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            var act = new ScaledTanhActivation<double>(beta: 1.5, saturationThreshold: 20.0);
            var xArr = MakeRandomDoubles(1024, 10601, -30.0, 30.0);
            xArr[0] = 0.0;
            var xT = new Tensor<double>(xArr, new[] { 32, 32 });
            Tensor<double> refT;
            using (new GradientTape<double>())
            {
                refT = act.Activate(xT);
            }

            var fastT = act.Activate(xT);
            AssertTensorsClose(refT, fastT, 12);
            TensorAllocator.Return(fastT);
        }
        finally
        {
            AiDotNetEngine.Current = previous;
        }
    }

    [Fact]
    public void Benchmark_Wave30_Hotpaths()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            void Report(string name, (double MedianMs, long AllocBytes) r) =>
                _output.WriteLine($"WAVE30_BENCH | {name,-48} | {r.MedianMs,9:F4} ms | {r.AllocBytes,12:N0} B");

            var xT = new Tensor<double>(MakeRandomDoubles(65536, 10701, -4.0, 4.0), new[] { 256, 256 });
            var yT = new Tensor<double>(MakeRandomDoubles(65536, 10702, 0.01, 0.99), new[] { 256, 256 });
            var xV = new Vector<double>(MakeRandomDoubles(65536, 10703, -4.0, 4.0));

            // 1. ELUActivation
            var elu = new ELUActivation<double>(1.0);
            Report("ELU.ActivateVec_65536_double_x10", Measure(() =>
            {
                for (int i = 0; i < 10; i++) _ = elu.Activate(xV);
            }));
            Report("ELU.Derivative_256x256_double_x10", Measure(() =>
            {
                for (int i = 0; i < 10; i++)
                {
                    var r = elu.Derivative(xT);
                    TensorAllocator.Return(r);
                }
            }));

            // 2. SELUActivation
            var selu = new SELUActivation<double>();
            Report("SELU.Activate_256x256_double_x10", Measure(() =>
            {
                for (int i = 0; i < 10; i++)
                {
                    var r = selu.Activate(xT);
                    TensorAllocator.Return(r);
                }
            }));

            // 3. HardTanhActivation
            var htanh = new HardTanhActivation<double>();
            Report("HardTanh.Activate_256x256_double_x10", Measure(() =>
            {
                for (int i = 0; i < 10; i++)
                {
                    var r = htanh.Activate(xT);
                    TensorAllocator.Return(r);
                }
            }));

            // 4. SigmoidActivation
            var sig = new SigmoidActivation<double>();
            Report("Sigmoid.Derivative_256x256_double_x10", Measure(() =>
            {
                for (int i = 0; i < 10; i++)
                {
                    var r = sig.Derivative(xT);
                    TensorAllocator.Return(r);
                }
            }));
            Report("Sigmoid.DerivativeFromOut_256x256_double_x10", Measure(() =>
            {
                for (int i = 0; i < 10; i++)
                {
                    var r = sig.DerivativeFromOutput(yT);
                    TensorAllocator.Return(r);
                }
            }));

            // 5. LeakyReLUActivation
            var lrelu = new LeakyReLUActivation<double>(0.01);
            Report("LeakyReLU.ActivateVec_65536_double_x10", Measure(() =>
            {
                for (int i = 0; i < 10; i++) _ = lrelu.Activate(xV);
            }));
            Report("LeakyReLU.Derivative_256x256_double_x10", Measure(() =>
            {
                for (int i = 0; i < 10; i++)
                {
                    var r = lrelu.Derivative(xT);
                    TensorAllocator.Return(r);
                }
            }));

            // 6. ScaledTanhActivation
            var stanh = new ScaledTanhActivation<double>(1.5);
            Report("ScaledTanh.Activate_256x256_double_x10", Measure(() =>
            {
                for (int i = 0; i < 10; i++)
                {
                    var r = stanh.Activate(xT);
                    TensorAllocator.Return(r);
                }
            }));
        }
        finally
        {
            AiDotNetEngine.Current = previous;
        }
    }
}
