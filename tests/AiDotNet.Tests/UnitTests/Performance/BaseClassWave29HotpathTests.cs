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

public class BaseClassWave29HotpathTests
{
    private readonly ITestOutputHelper _output;

    public BaseClassWave29HotpathTests(ITestOutputHelper output)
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
    public void GELUActivation_Derivative_DirectCpu_MatchesFallback()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            var act = new GELUActivation<double>();
            var xT = new Tensor<double>(MakeRandomDoubles(1024, 9101, -4.0, 4.0), new[] { 32, 32 });
            Tensor<double> refT;
            using (new GradientTape<double>())
            {
                refT = act.Derivative(xT);
            }

            var fastT = act.Derivative(xT);
            AssertTensorsClose(refT, fastT, 12);
            TensorAllocator.Return(fastT);

            // Float parity check
            var actF = new GELUActivation<float>();
            var xF = new Tensor<float>(MakeRandomFloats(512, 9102, -4.0f, 4.0f), new[] { 16, 32 });
            Tensor<float> refTF;
            using (new GradientTape<float>())
            {
                refTF = actF.Derivative(xF);
            }

            var fastTF = actF.Derivative(xF);
            AssertTensorsClose(refTF, fastTF, 4);
            TensorAllocator.Return(fastTF);
        }
        finally
        {
            AiDotNetEngine.Current = previous;
        }
    }

    [Fact]
    public void MishActivation_DirectCpu_MatchesFallback()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            var act = new MishActivation<double>();
            var xArr = MakeRandomDoubles(1024, 9201, -25.0, 25.0);
            xArr[0] = 0.0;
            xArr[1] = 20.0;
            xArr[2] = -20.0;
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
    public void HardSwishActivation_DirectCpu_MatchesFallback()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            var act = new HardSwishActivation<double>();
            var xArr = MakeRandomDoubles(1024, 9301, -5.0, 5.0);
            xArr[0] = -3.0;
            xArr[1] = 3.0;
            xArr[2] = 0.0;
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
    public void CELUActivation_DirectCpu_MatchesFallback()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            var act = new CELUActivation<double>(alpha: 1.25);
            var xArr = MakeRandomDoubles(1024, 9401, -5.0, 5.0);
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
    public void ReLU6Activation_DirectCpu_MatchesFallback()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            var act = new ReLU6Activation<double>();
            var xArr = MakeRandomDoubles(1024, 9501, -3.0, 9.0);
            xArr[0] = 0.0;
            xArr[1] = 6.0;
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
    public void HardSigmoidActivation_DirectCpu_MatchesFallback()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            var act = new HardSigmoidActivation<double>();
            var xArr = MakeRandomDoubles(1024, 9601, -3.0, 3.0);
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
    public void Benchmark_Wave29_Hotpaths()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            void Report(string name, (double MedianMs, long AllocBytes) r) =>
                _output.WriteLine($"WAVE29_BENCH | {name,-48} | {r.MedianMs,9:F4} ms | {r.AllocBytes,12:N0} B");

            var xT = new Tensor<double>(MakeRandomDoubles(65536, 9701, -4.0, 4.0), new[] { 256, 256 });
            var xV = new Vector<double>(MakeRandomDoubles(65536, 9702, -4.0, 8.0));

            // 1. GELUActivation.Derivative
            var gelu = new GELUActivation<double>();
            Report("GELU.Derivative_256x256_double_x10", Measure(() =>
            {
                for (int i = 0; i < 10; i++)
                {
                    var r = gelu.Derivative(xT);
                    TensorAllocator.Return(r);
                }
            }));

            // 2. MishActivation.Activate
            var mish = new MishActivation<double>();
            Report("Mish.Activate_256x256_double_x10", Measure(() =>
            {
                for (int i = 0; i < 10; i++)
                {
                    var r = mish.Activate(xT);
                    TensorAllocator.Return(r);
                }
            }));

            // 3. HardSwishActivation
            var hswish = new HardSwishActivation<double>();
            Report("HardSwish.ActivateVec_65536_double_x10", Measure(() =>
            {
                for (int i = 0; i < 10; i++) _ = hswish.Activate(xV);
            }));
            Report("HardSwish.Derivative_256x256_double_x10", Measure(() =>
            {
                for (int i = 0; i < 10; i++)
                {
                    var r = hswish.Derivative(xT);
                    TensorAllocator.Return(r);
                }
            }));

            // 4. CELUActivation.Activate
            var celu = new CELUActivation<double>(1.0);
            Report("CELU.Activate_256x256_double_x10", Measure(() =>
            {
                for (int i = 0; i < 10; i++)
                {
                    var r = celu.Activate(xT);
                    TensorAllocator.Return(r);
                }
            }));

            // 5. ReLU6Activation
            var relu6 = new ReLU6Activation<double>();
            Report("ReLU6.ActivateVec_65536_double_x10", Measure(() =>
            {
                for (int i = 0; i < 10; i++) _ = relu6.Activate(xV);
            }));
            Report("ReLU6.Derivative_256x256_double_x10", Measure(() =>
            {
                for (int i = 0; i < 10; i++)
                {
                    var r = relu6.Derivative(xT);
                    TensorAllocator.Return(r);
                }
            }));

            // 6. HardSigmoidActivation.Activate
            var hsig = new HardSigmoidActivation<double>();
            Report("HardSigmoid.Activate_256x256_double_x10", Measure(() =>
            {
                for (int i = 0; i < 10; i++)
                {
                    var r = hsig.Activate(xT);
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
