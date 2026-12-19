using System;
using System.Diagnostics;
using AiDotNet.LinearAlgebra;
using AiDotNet.LossFunctions;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNetTests.UnitTests.Performance;

public class BaseClassWave24HotpathTests
{
    private readonly ITestOutputHelper _output;

    public BaseClassWave24HotpathTests(ITestOutputHelper output)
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

    private static double[] MakeProbs(int count, int seed)
    {
        var arr = MakeRandomDoubles(count, seed, 1e-4, 1.0);
        double sum = 0.0;
        for (int i = 0; i < count; i++) sum += arr[i];
        for (int i = 0; i < count; i++) arr[i] /= sum;
        return arr;
    }

    [Fact]
    public void CategoricalCrossEntropyLoss_DirectCpu_MatchesFallback()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            var pV = new Vector<double>(MakeProbs(1024, 1001));
            var yV = new Vector<double>(MakeProbs(1024, 1002));
            foreach (double smooth in new[] { 0.0, 0.1 })
            {
                var loss = new CategoricalCrossEntropyLoss<double>(smooth);
                double refS;
                using (new GradientTape<double>())
                {
                    refS = loss.CalculateLoss(pV, yV);
                }

                Assert.Equal(refS, loss.CalculateLoss(pV, yV), 12);
            }

            var lossF = new CategoricalCrossEntropyLoss<float>(0.1);
            var pF = new Vector<float>(MakeRandomFloats(1024, 1003, 1e-3f, 1.0f));
            var yF = new Vector<float>(MakeRandomFloats(1024, 1004, 0.0f, 1.0f));
            float refF;
            using (new GradientTape<float>())
            {
                refF = lossF.CalculateLoss(pF, yF);
            }

            Assert.True(Math.Abs(refF - lossF.CalculateLoss(pF, yF)) <= 1e-2f);
        }
        finally
        {
            AiDotNetEngine.Current = previous;
        }
    }

    [Fact]
    public void KullbackLeiblerDivergence_DirectCpu_MatchesFallback()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            var loss = new KullbackLeiblerDivergence<double>();
            var pArr = MakeProbs(1024, 2001);
            var qArr = MakeProbs(1024, 2002);
            qArr[0] = 0.0;
            var pV = new Vector<double>(pArr);
            var qV = new Vector<double>(qArr);
            var pT = new Tensor<double>((double[])pArr.Clone(), new[] { 32, 32 });
            var qT = new Tensor<double>((double[])qArr.Clone(), new[] { 32, 32 });

            double refS;
            Tensor<double> refT;
            using (new GradientTape<double>())
            {
                refS = loss.CalculateLoss(qV, pV);
                refT = loss.ComputeTapeLoss(qT, pT);
            }

            Assert.Equal(refS, loss.CalculateLoss(qV, pV), 12);
            var fastT = loss.ComputeTapeLoss(qT, pT);
            Assert.Equal(refT.Shape.ToArray(), fastT.Shape.ToArray());
            Assert.Equal(refT.AsSpan()[0], fastT.AsSpan()[0], 12);
            TensorAllocator.Return(fastT);
        }
        finally
        {
            AiDotNetEngine.Current = previous;
        }
    }

    [Fact]
    public void HuberLoss_DirectCpu_MatchesFallback()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            var loss = new HuberLoss<double>(delta: 1.25);
            var pArr = MakeRandomDoubles(1024, 3001, -4.0, 4.0);
            var yArr = MakeRandomDoubles(1024, 3002, -4.0, 4.0);
            pArr[0] = 2.25;
            yArr[0] = 1.0; // exact boundary |d| == delta
            var pV = new Vector<double>(pArr);
            var yV = new Vector<double>(yArr);
            var pT = new Tensor<double>((double[])pArr.Clone(), new[] { 32, 32 });
            var yT = new Tensor<double>((double[])yArr.Clone(), new[] { 32, 32 });

            double refS;
            Tensor<double> refT;
            using (new GradientTape<double>())
            {
                refS = loss.CalculateLoss(pV, yV);
                refT = loss.ComputeTapeLoss(pT, yT);
            }

            Assert.Equal(refS, loss.CalculateLoss(pV, yV), 12);
            var fastT = loss.ComputeTapeLoss(pT, yT);
            Assert.Equal(refT.Shape.ToArray(), fastT.Shape.ToArray());
            Assert.Equal(refT.AsSpan()[0], fastT.AsSpan()[0], 12);
            TensorAllocator.Return(fastT);
        }
        finally
        {
            AiDotNetEngine.Current = previous;
        }
    }

    [Fact]
    public void LogCoshLoss_DirectCpu_MatchesFallback()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            var loss = new LogCoshLoss<double>();
            var pArr = MakeRandomDoubles(1024, 4001, -20.0, 20.0);
            var yArr = MakeRandomDoubles(1024, 4002, -20.0, 20.0);
            var pV = new Vector<double>(pArr);
            var yV = new Vector<double>(yArr);
            var pT = new Tensor<double>((double[])pArr.Clone(), new[] { 32, 32 });
            var yT = new Tensor<double>((double[])yArr.Clone(), new[] { 32, 32 });

            double refS;
            Tensor<double> refT;
            using (new GradientTape<double>())
            {
                refS = loss.CalculateLoss(pV, yV);
                refT = loss.ComputeTapeLoss(pT, yT);
            }

            Assert.Equal(refS, loss.CalculateLoss(pV, yV), 12);
            var fastT = loss.ComputeTapeLoss(pT, yT);
            Assert.Equal(refT.Shape.ToArray(), fastT.Shape.ToArray());
            Assert.Equal(refT.AsSpan()[0], fastT.AsSpan()[0], 12);
            TensorAllocator.Return(fastT);
        }
        finally
        {
            AiDotNetEngine.Current = previous;
        }
    }

    [Fact]
    public void BinaryCrossEntropyWithLogitsLoss_DirectCpu_MatchesFallback()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            var loss = new BinaryCrossEntropyWithLogitsLoss<double>();
            var xArr = MakeRandomDoubles(1024, 5001, -15.0, 15.0);
            var yArr = MakeRandomDoubles(1024, 5002, 0.0, 1.0);
            var xV = new Vector<double>(xArr);
            var yV = new Vector<double>(yArr);
            var xT = new Tensor<double>((double[])xArr.Clone(), new[] { 32, 32 });
            var yT = new Tensor<double>((double[])yArr.Clone(), new[] { 32, 32 });

            double refS;
            Tensor<double> refT;
            using (new GradientTape<double>())
            {
                refS = loss.CalculateLoss(xV, yV);
                refT = loss.ComputeTapeLoss(xT, yT);
            }

            Assert.Equal(refS, loss.CalculateLoss(xV, yV), 12);
            var fastT = loss.ComputeTapeLoss(xT, yT);
            Assert.Equal(refT.Shape.ToArray(), fastT.Shape.ToArray());
            Assert.Equal(refT.AsSpan()[0], fastT.AsSpan()[0], 11);
            TensorAllocator.Return(fastT);
        }
        finally
        {
            AiDotNetEngine.Current = previous;
        }
    }

    [Fact]
    public void CosineSimilarityLoss_DirectCpu_MatchesFallback()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            var loss = new CosineSimilarityLoss<double>();
            var pT = new Tensor<double>(MakeRandomDoubles(1024, 6001, -2.0, 2.0), new[] { 32, 32 });
            var yT = new Tensor<double>(MakeRandomDoubles(1024, 6002, -2.0, 2.0), new[] { 32, 32 });

            Tensor<double> refT;
            using (new GradientTape<double>())
            {
                refT = loss.ComputeTapeLoss(pT, yT);
            }

            var fastT = loss.ComputeTapeLoss(pT, yT);
            Assert.Equal(refT.Shape.ToArray(), fastT.Shape.ToArray());
            Assert.Equal(refT.AsSpan()[0], fastT.AsSpan()[0], 12);
            TensorAllocator.Return(fastT);
        }
        finally
        {
            AiDotNetEngine.Current = previous;
        }
    }

    [Fact]
    public void Benchmark_Wave24_Hotpaths()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            void Report(string name, (double MedianMs, long AllocBytes) r) =>
                _output.WriteLine($"WAVE24_BENCH | {name,-48} | {r.MedianMs,9:F4} ms | {r.AllocBytes,12:N0} B");

            var pProbs = new Vector<double>(MakeProbs(65536, 7001));
            var yProbs = new Vector<double>(MakeProbs(65536, 7002));
            var pT = new Tensor<double>(MakeRandomDoubles(65536, 7003, -5.0, 5.0), new[] { 256, 256 });
            var yT = new Tensor<double>(MakeRandomDoubles(65536, 7004, -5.0, 5.0), new[] { 256, 256 });
            var pV = new Vector<double>(MakeRandomDoubles(65536, 7005, -5.0, 5.0));
            var yV = new Vector<double>(MakeRandomDoubles(65536, 7006, 0.0, 1.0));

            // 1. CategoricalCrossEntropyLoss (with smoothing)
            var cce = new CategoricalCrossEntropyLoss<double>(0.1);
            Report("CCE.CalculateLoss_Smooth_65536_double_x10", Measure(() =>
            {
                for (int i = 0; i < 10; i++) _ = cce.CalculateLoss(pProbs, yProbs);
            }));

            // 2. KullbackLeiblerDivergence
            var kl = new KullbackLeiblerDivergence<double>();
            Report("KL.CalculateLoss_65536_double_x10", Measure(() =>
            {
                for (int i = 0; i < 10; i++) _ = kl.CalculateLoss(pProbs, yProbs);
            }));

            // 3. HuberLoss
            var huber = new HuberLoss<double>(1.0);
            Report("Huber.CalculateLoss_65536_double_x10", Measure(() =>
            {
                for (int i = 0; i < 10; i++) _ = huber.CalculateLoss(pV, yV);
            }));
            Report("Huber.ComputeTapeLoss_256x256_double_x10", Measure(() =>
            {
                for (int i = 0; i < 10; i++)
                {
                    var r = huber.ComputeTapeLoss(pT, yT);
                    TensorAllocator.Return(r);
                }
            }));

            // 4. LogCoshLoss
            var logCosh = new LogCoshLoss<double>();
            Report("LogCosh.CalculateLoss_65536_double_x10", Measure(() =>
            {
                for (int i = 0; i < 10; i++) _ = logCosh.CalculateLoss(pV, yV);
            }));

            // 5. BinaryCrossEntropyWithLogitsLoss
            var bceL = new BinaryCrossEntropyWithLogitsLoss<double>();
            Report("BCEWithLogits.CalculateLoss_65536_double_x10", Measure(() =>
            {
                for (int i = 0; i < 10; i++) _ = bceL.CalculateLoss(pV, yV);
            }));
            Report("BCEWithLogits.TapeLoss_256x256_double_x10", Measure(() =>
            {
                for (int i = 0; i < 10; i++)
                {
                    var r = bceL.ComputeTapeLoss(pT, yT);
                    TensorAllocator.Return(r);
                }
            }));

            // 6. CosineSimilarityLoss
            var cos = new CosineSimilarityLoss<double>();
            Report("CosineSim.ComputeTapeLoss_256x256_double_x10", Measure(() =>
            {
                for (int i = 0; i < 10; i++)
                {
                    var r = cos.ComputeTapeLoss(pT, yT);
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
