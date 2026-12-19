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

public class BaseClassWave33HotpathTests
{
    private readonly ITestOutputHelper _output;

    public BaseClassWave33HotpathTests(ITestOutputHelper output)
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

    private static void AssertTensorsClose(Tensor<double> expected, Tensor<double> actual, int precision = 10)
    {
        Assert.Equal(expected.Shape.ToArray(), actual.Shape.ToArray());
        var eSpan = expected.AsSpan();
        var aSpan = actual.AsSpan();
        for (int i = 0; i < eSpan.Length; i++)
        {
            Assert.Equal(eSpan[i], aSpan[i], precision);
        }
    }

    private static void AssertTensorsClose(Tensor<float> expected, Tensor<float> actual, float tolerance = 1e-4f)
    {
        Assert.Equal(expected.Shape.ToArray(), actual.Shape.ToArray());
        var eSpan = expected.AsSpan();
        var aSpan = actual.AsSpan();
        for (int i = 0; i < eSpan.Length; i++)
        {
            Assert.True(Math.Abs(eSpan[i] - aSpan[i]) <= tolerance,
                $"Mismatch at index {i}: expected {eSpan[i]}, actual {aSpan[i]}");
        }
    }

    [Fact]
    public void LogSoftmaxActivation_DirectCpu_MatchesFallback()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            var act = new LogSoftmaxActivation<double>();
            var xV = new Vector<double>(MakeRandomDoubles(1024, 13101, -5.0, 5.0));
            Vector<double> refV;
            using (new GradientTape<double>())
            {
                refV = act.Activate(xV);
            }

            var fastV = act.Activate(xV);
            for (int i = 0; i < refV.Length; i++)
            {
                Assert.Equal(refV[i], fastV[i], 10);
            }
        }
        finally
        {
            AiDotNetEngine.Current = previous;
        }
    }

    [Fact]
    public void SoftminActivation_DirectCpu_MatchesFallback()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            var act = new SoftminActivation<double>();
            var xArr = MakeRandomDoubles(1024, 13201, -4.0, 4.0);
            var xV = new Vector<double>(xArr);
            var xT = new Tensor<double>((double[])xArr.Clone(), new[] { 32, 32 });

            Vector<double> refV;
            Tensor<double> refT;
            using (new GradientTape<double>())
            {
                refV = act.Activate(xV);
                refT = act.Activate(xT);
            }

            var fastV = act.Activate(xV);
            for (int i = 0; i < refV.Length; i++)
            {
                Assert.Equal(refV[i], fastV[i], 10);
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
    public void LogSoftminActivation_DirectCpu_MatchesFallback()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            var act = new LogSoftminActivation<double>();
            var xArr = MakeRandomDoubles(1024, 13301, -4.0, 4.0);
            var xV = new Vector<double>(xArr);
            var xT = new Tensor<double>((double[])xArr.Clone(), new[] { 32, 32 });

            Vector<double> refV;
            Tensor<double> refT;
            using (new GradientTape<double>())
            {
                refV = act.Activate(xV);
                refT = act.Activate(xT);
            }

            var fastV = act.Activate(xV);
            for (int i = 0; i < refV.Length; i++)
            {
                Assert.Equal(refV[i], fastV[i], 10);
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
    public void SphericalSoftmaxActivation_DirectCpu_MatchesFallback()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            var act = new SphericalSoftmaxActivation<double>();
            var xArr = MakeRandomDoubles(1024, 13401, -4.0, 4.0);
            var xV = new Vector<double>(xArr);
            var xT = new Tensor<double>((double[])xArr.Clone(), new[] { 32, 32 });

            Vector<double> refV;
            Tensor<double> refT;
            using (new GradientTape<double>())
            {
                refV = act.Activate(xV);
                refT = act.Activate(xT);
            }

            var fastV = act.Activate(xV);
            for (int i = 0; i < refV.Length; i++)
            {
                Assert.Equal(refV[i], fastV[i], 10);
            }

            var fastT = act.Activate(xT);
            AssertTensorsClose(refT, fastT);
            TensorAllocator.Return(fastT);

            // Float parity check
            var actF = new SphericalSoftmaxActivation<float>();
            var xF = new Tensor<float>(MakeRandomFloats(512, 13402, -4.0f, 4.0f), new[] { 16, 32 });
            Tensor<float> refTF;
            using (new GradientTape<float>())
            {
                refTF = actF.Activate(xF);
            }

            var fastTF = actF.Activate(xF);
            AssertTensorsClose(refTF, fastTF, tolerance: 1e-4f);
            TensorAllocator.Return(fastTF);
        }
        finally
        {
            AiDotNetEngine.Current = previous;
        }
    }

    [Fact]
    public void TaylorSoftmaxActivation_DirectCpu_MatchesFallback()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            var act = new TaylorSoftmaxActivation<double>(order: 3);
            var xArr = MakeRandomDoubles(1024, 13501, -2.0, 2.0);
            var xV = new Vector<double>(xArr);
            var xT = new Tensor<double>((double[])xArr.Clone(), new[] { 32, 32 });

            Vector<double> refV;
            Tensor<double> refT;
            using (new GradientTape<double>())
            {
                refV = act.Activate(xV);
                refT = act.Activate(xT);
            }

            var fastV = act.Activate(xV);
            for (int i = 0; i < refV.Length; i++)
            {
                Assert.Equal(refV[i], fastV[i], 10);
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
    public void RReLUActivation_DirectCpu_MatchesFallback()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            var act = new RReLUActivation<double>(0.125, 0.375);
            act.SetTrainingMode(false); // deterministic midpoint alpha = 0.25
            var xArr = MakeRandomDoubles(1024, 13601, -5.0, 5.0);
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
    public void Benchmark_Wave33_Hotpaths()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            void Report(string name, (double MedianMs, long AllocBytes) r) =>
                _output.WriteLine($"WAVE33_BENCH | {name,-48} | {r.MedianMs,9:F4} ms | {r.AllocBytes,12:N0} B");

            var xT = new Tensor<double>(MakeRandomDoubles(65536, 13701, -2.0, 2.0), new[] { 256, 256 });
            var xV = new Vector<double>(MakeRandomDoubles(65536, 13702, -2.0, 2.0));

            // 1. LogSoftmaxActivation
            var logsm = new LogSoftmaxActivation<double>();
            Report("LogSoftmax.ActivateVec_65536_double_x10", Measure(() =>
            {
                for (int i = 0; i < 10; i++) _ = logsm.Activate(xV);
            }));

            // 2. SoftminActivation
            var smin = new SoftminActivation<double>();
            Report("Softmin.ActivateVec_65536_double_x10", Measure(() =>
            {
                for (int i = 0; i < 10; i++) _ = smin.Activate(xV);
            }));
            Report("Softmin.Activate_256x256_double_x10", Measure(() =>
            {
                for (int i = 0; i < 10; i++)
                {
                    var r = smin.Activate(xT);
                    TensorAllocator.Return(r);
                }
            }));

            // 3. LogSoftminActivation
            var lsmin = new LogSoftminActivation<double>();
            Report("LogSoftmin.ActivateVec_65536_double_x10", Measure(() =>
            {
                for (int i = 0; i < 10; i++) _ = lsmin.Activate(xV);
            }));
            Report("LogSoftmin.Activate_256x256_double_x10", Measure(() =>
            {
                for (int i = 0; i < 10; i++)
                {
                    var r = lsmin.Activate(xT);
                    TensorAllocator.Return(r);
                }
            }));

            // 4. SphericalSoftmaxActivation
            var sph = new SphericalSoftmaxActivation<double>();
            Report("SphericalSoftmax.Activate_256x256_double_x10", Measure(() =>
            {
                for (int i = 0; i < 10; i++)
                {
                    var r = sph.Activate(xT);
                    TensorAllocator.Return(r);
                }
            }));

            // 5. TaylorSoftmaxActivation
            var taylor = new TaylorSoftmaxActivation<double>(order: 2);
            Report("TaylorSoftmax.Activate_256x256_double_x10", Measure(() =>
            {
                for (int i = 0; i < 10; i++)
                {
                    var r = taylor.Activate(xT);
                    TensorAllocator.Return(r);
                }
            }));

            // 6. RReLUActivation
            var rrelu = new RReLUActivation<double>(0.125, 0.375);
            rrelu.SetTrainingMode(false);
            Report("RReLU.Activate_256x256_double_x10", Measure(() =>
            {
                for (int i = 0; i < 10; i++)
                {
                    var r = rrelu.Activate(xT);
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
