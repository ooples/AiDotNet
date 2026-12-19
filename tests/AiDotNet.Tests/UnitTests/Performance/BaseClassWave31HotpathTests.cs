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

public class BaseClassWave31HotpathTests
{
    private readonly ITestOutputHelper _output;

    public BaseClassWave31HotpathTests(ITestOutputHelper output)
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
    public void BentIdentityActivation_DirectCpu_MatchesFallback()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            var act = new BentIdentityActivation<double>();
            var xT = new Tensor<double>(MakeRandomDoubles(1024, 11101, -5.0, 5.0), new[] { 32, 32 });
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
    public void GaussianActivation_DirectCpu_MatchesFallback()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            var act = new GaussianActivation<double>();
            var xT = new Tensor<double>(MakeRandomDoubles(1024, 11201, -4.0, 4.0), new[] { 32, 32 });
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
    public void ISRUActivation_DirectCpu_MatchesFallback()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            var act = new ISRUActivation<double>(alpha: 1.5);
            var xT = new Tensor<double>(MakeRandomDoubles(1024, 11301, -5.0, 5.0), new[] { 32, 32 });
            Tensor<double> refT;
            using (new GradientTape<double>())
            {
                refT = act.Activate(xT);
            }

            var fastT = act.Activate(xT);
            AssertTensorsClose(refT, fastT);
            TensorAllocator.Return(fastT);

            // Float parity check
            var actF = new ISRUActivation<float>(alpha: 1.5);
            var xF = new Tensor<float>(MakeRandomFloats(512, 11302, -5.0f, 5.0f), new[] { 16, 32 });
            Tensor<float> refTF;
            using (new GradientTape<float>())
            {
                refTF = actF.Activate(xF);
            }

            var fastTF = actF.Activate(xF);
            AssertTensorsClose(refTF, fastTF);
            TensorAllocator.Return(fastTF);
        }
        finally
        {
            AiDotNetEngine.Current = previous;
        }
    }

    [Fact]
    public void LiSHTActivation_DirectCpu_MatchesFallback()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            var act = new LiSHTActivation<double>();
            var xT = new Tensor<double>(MakeRandomDoubles(1024, 11401, -5.0, 5.0), new[] { 32, 32 });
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
    public void PReLUActivation_DirectCpu_MatchesFallback()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            var act = new PReLUActivation<double>(alpha: 0.25);
            var xArr = MakeRandomDoubles(1024, 11501, -5.0, 5.0);
            xArr[0] = 0.0;
            var xT = new Tensor<double>(xArr, new[] { 32, 32 });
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
    public void SignActivation_DirectCpu_MatchesFallback()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            var act = new SignActivation<double>();
            var xArr = MakeRandomDoubles(1024, 11601, -5.0, 5.0);
            xArr[0] = 0.0;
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
                Assert.Equal(refV[i], fastV[i], 12);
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
    public void Benchmark_Wave31_Hotpaths()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            void Report(string name, (double MedianMs, long AllocBytes) r) =>
                _output.WriteLine($"WAVE31_BENCH | {name,-48} | {r.MedianMs,9:F4} ms | {r.AllocBytes,12:N0} B");

            var xT = new Tensor<double>(MakeRandomDoubles(65536, 11701, -4.0, 4.0), new[] { 256, 256 });
            var xV = new Vector<double>(MakeRandomDoubles(65536, 11702, -4.0, 4.0));

            // 1. BentIdentityActivation
            var bent = new BentIdentityActivation<double>();
            Report("BentIdentity.Activate_256x256_double_x10", Measure(() =>
            {
                for (int i = 0; i < 10; i++)
                {
                    var r = bent.Activate(xT);
                    TensorAllocator.Return(r);
                }
            }));

            // 2. GaussianActivation
            var gauss = new GaussianActivation<double>();
            Report("Gaussian.Activate_256x256_double_x10", Measure(() =>
            {
                for (int i = 0; i < 10; i++)
                {
                    var r = gauss.Activate(xT);
                    TensorAllocator.Return(r);
                }
            }));

            // 3. ISRUActivation
            var isru = new ISRUActivation<double>(1.5);
            Report("ISRU.Activate_256x256_double_x10", Measure(() =>
            {
                for (int i = 0; i < 10; i++)
                {
                    var r = isru.Activate(xT);
                    TensorAllocator.Return(r);
                }
            }));

            // 4. LiSHTActivation
            var lisht = new LiSHTActivation<double>();
            Report("LiSHT.Activate_256x256_double_x10", Measure(() =>
            {
                for (int i = 0; i < 10; i++)
                {
                    var r = lisht.Activate(xT);
                    TensorAllocator.Return(r);
                }
            }));

            // 5. PReLUActivation
            var prelu = new PReLUActivation<double>(0.25);
            Report("PReLU.Activate_256x256_double_x10", Measure(() =>
            {
                for (int i = 0; i < 10; i++)
                {
                    var r = prelu.Activate(xT);
                    TensorAllocator.Return(r);
                }
            }));

            // 6. SignActivation
            var sign = new SignActivation<double>();
            Report("Sign.ActivateVec_65536_double_x10", Measure(() =>
            {
                for (int i = 0; i < 10; i++) _ = sign.Activate(xV);
            }));
            Report("Sign.Activate_256x256_double_x10", Measure(() =>
            {
                for (int i = 0; i < 10; i++)
                {
                    var r = sign.Activate(xT);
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
