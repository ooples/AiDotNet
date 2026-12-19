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

public class BaseClassWave32HotpathTests
{
    private readonly ITestOutputHelper _output;

    public BaseClassWave32HotpathTests(ITestOutputHelper output)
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

    private static void AssertTensorsClose(Tensor<double> expected, Tensor<double> actual, int precision = 11)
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
    public void TanhActivation_DirectCpu_MatchesFallback()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            var act = new TanhActivation<double>();
            var xT = new Tensor<double>(MakeRandomDoubles(1024, 12101, -5.0, 5.0), new[] { 32, 32 });
            var yT = new Tensor<double>(MakeRandomDoubles(1024, 12102, -0.99, 0.99), new[] { 32, 32 });

            Tensor<double> refD;
            Tensor<double> refOutD;
            using (new GradientTape<double>())
            {
                refD = act.Derivative(xT);
                refOutD = act.DerivativeFromOutput(yT);
            }

            var fastD = act.Derivative(xT);
            AssertTensorsClose(refD, fastD);
            TensorAllocator.Return(fastD);

            var fastOutD = act.DerivativeFromOutput(yT);
            AssertTensorsClose(refOutD, fastOutD);
            TensorAllocator.Return(fastOutD);
        }
        finally
        {
            AiDotNetEngine.Current = previous;
        }
    }

    [Fact]
    public void SwishActivation_DirectCpu_MatchesFallback()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            var act = new SwishActivation<double>();
            var xArr = MakeRandomDoubles(1024, 12201, -5.0, 5.0);
            var xV = new Vector<double>(xArr);
            var xTArr = (double[])xArr.Clone();
            xTArr[0] = double.PositiveInfinity;
            xTArr[1] = double.NegativeInfinity;
            var xT = new Tensor<double>(xTArr, new[] { 32, 32 });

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
                Assert.Equal(refV[i], fastV[i], 11);
            }

            var fastT = act.Derivative(xT);
            AssertTensorsClose(refT, fastT);
            TensorAllocator.Return(fastT);

            // Float parity check
            var actF = new SwishActivation<float>();
            var xF = new Tensor<float>(MakeRandomFloats(512, 12202, -5.0f, 5.0f), new[] { 16, 32 });
            Tensor<float> refTF;
            using (new GradientTape<float>())
            {
                refTF = actF.Derivative(xF);
            }

            var fastTF = actF.Derivative(xF);
            AssertTensorsClose(refTF, fastTF);
            TensorAllocator.Return(fastTF);
        }
        finally
        {
            AiDotNetEngine.Current = previous;
        }
    }

    [Fact]
    public void SoftSignActivation_DirectCpu_MatchesFallback()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            var act = new SoftSignActivation<double>();
            var xT = new Tensor<double>(MakeRandomDoubles(1024, 12301, -5.0, 5.0), new[] { 32, 32 });
            Tensor<double> refT;
            using (new GradientTape<double>())
            {
                refT = act.Activate(xT);
            }

            var fastT = act.Activate(xT);
            AssertTensorsClose(refT, fastT);
            TensorAllocator.Return(fastT);
        }
        finally
        {
            AiDotNetEngine.Current = previous;
        }
    }

    [Fact]
    public void ThresholdedReLUActivation_DirectCpu_MatchesFallback()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            var act = new ThresholdedReLUActivation<double>(theta: 1.0);
            var xArr = MakeRandomDoubles(1024, 12401, -3.0, 5.0);
            xArr[0] = 1.0; // exact threshold boundary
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
    public void SQRBFActivation_DirectCpu_MatchesFallback()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            var act = new SQRBFActivation<double>(beta: 1.5);
            var xT = new Tensor<double>(MakeRandomDoubles(1024, 12501, -3.0, 3.0), new[] { 32, 32 });
            Tensor<double> refT;
            using (new GradientTape<double>())
            {
                refT = act.Activate(xT);
            }

            var fastT = act.Activate(xT);
            AssertTensorsClose(refT, fastT);
            TensorAllocator.Return(fastT);
        }
        finally
        {
            AiDotNetEngine.Current = previous;
        }
    }

    [Fact]
    public void ReLUActivation_DirectCpu_MatchesFallback()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            var act = new ReLUActivation<double>();
            var xArr = MakeRandomDoubles(1024, 12601, -5.0, 5.0);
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
    public void Benchmark_Wave32_Hotpaths()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            void Report(string name, (double MedianMs, long AllocBytes) r) =>
                _output.WriteLine($"WAVE32_BENCH | {name,-48} | {r.MedianMs,9:F4} ms | {r.AllocBytes,12:N0} B");

            var xT = new Tensor<double>(MakeRandomDoubles(65536, 12701, -4.0, 4.0), new[] { 256, 256 });
            var yT = new Tensor<double>(MakeRandomDoubles(65536, 12702, -0.99, 0.99), new[] { 256, 256 });
            var xV = new Vector<double>(MakeRandomDoubles(65536, 12703, -4.0, 4.0));

            // 1. TanhActivation
            var tanh = new TanhActivation<double>();
            Report("Tanh.Derivative_256x256_double_x10", Measure(() =>
            {
                for (int i = 0; i < 10; i++)
                {
                    var r = tanh.Derivative(xT);
                    TensorAllocator.Return(r);
                }
            }));
            Report("Tanh.DerivativeFromOut_256x256_double_x10", Measure(() =>
            {
                for (int i = 0; i < 10; i++)
                {
                    var r = tanh.DerivativeFromOutput(yT);
                    TensorAllocator.Return(r);
                }
            }));

            // 2. SwishActivation
            var swish = new SwishActivation<double>();
            Report("Swish.ActivateVec_65536_double_x10", Measure(() =>
            {
                for (int i = 0; i < 10; i++) _ = swish.Activate(xV);
            }));
            Report("Swish.Derivative_256x256_double_x10", Measure(() =>
            {
                for (int i = 0; i < 10; i++)
                {
                    var r = swish.Derivative(xT);
                    TensorAllocator.Return(r);
                }
            }));

            // 3. SoftSignActivation
            var softsign = new SoftSignActivation<double>();
            Report("SoftSign.Activate_256x256_double_x10", Measure(() =>
            {
                for (int i = 0; i < 10; i++)
                {
                    var r = softsign.Activate(xT);
                    TensorAllocator.Return(r);
                }
            }));

            // 4. ThresholdedReLUActivation
            var trelu = new ThresholdedReLUActivation<double>(1.0);
            Report("ThresholdedReLU.Activate_256x256_double_x10", Measure(() =>
            {
                for (int i = 0; i < 10; i++)
                {
                    var r = trelu.Activate(xT);
                    TensorAllocator.Return(r);
                }
            }));

            // 5. SQRBFActivation
            var sqrbf = new SQRBFActivation<double>(1.5);
            Report("SQRBF.Activate_256x256_double_x10", Measure(() =>
            {
                for (int i = 0; i < 10; i++)
                {
                    var r = sqrbf.Activate(xT);
                    TensorAllocator.Return(r);
                }
            }));

            // 6. ReLUActivation
            var relu = new ReLUActivation<double>();
            Report("ReLU.ActivateVec_65536_double_x10", Measure(() =>
            {
                for (int i = 0; i < 10; i++) _ = relu.Activate(xV);
            }));
            Report("ReLU.Derivative_256x256_double_x10", Measure(() =>
            {
                for (int i = 0; i < 10; i++)
                {
                    var r = relu.Derivative(xT);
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
