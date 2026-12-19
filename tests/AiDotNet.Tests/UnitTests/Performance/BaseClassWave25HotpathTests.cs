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

public class BaseClassWave25HotpathTests
{
    private readonly ITestOutputHelper _output;

    public BaseClassWave25HotpathTests(ITestOutputHelper output)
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

    private static double[] MakeSignedLabels(int count, int seed)
    {
        var rng = new Random(seed);
        var arr = new double[count];
        for (int i = 0; i < count; i++)
        {
            arr[i] = rng.Next(2) == 0 ? -1.0 : 1.0;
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
    public void ModifiedHuberLoss_DirectCpu_MatchesFallback()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            var loss = new ModifiedHuberLoss<double>();
            var pArr = MakeRandomDoubles(1024, 5101, -4.0, 4.0);
            var yArr = MakeSignedLabels(1024, 5102);
            pArr[0] = -1.0;
            yArr[0] = 1.0; // exact boundary z == -1
            pArr[1] = 1.0;
            yArr[1] = 1.0; // exact boundary z == 1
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

            // Float parity check
            var lossF = new ModifiedHuberLoss<float>();
            var pF = new Vector<float>(MakeRandomFloats(512, 5103, -4.0f, 4.0f));
            var yF = new Vector<float>(Array.ConvertAll(MakeSignedLabels(512, 5104), v => (float)v));
            float refF;
            using (new GradientTape<float>())
            {
                refF = lossF.CalculateLoss(pF, yF);
            }

            Assert.Equal(refF, lossF.CalculateLoss(pF, yF), 4);
        }
        finally
        {
            AiDotNetEngine.Current = previous;
        }
    }

    [Fact]
    public void CharbonnierLoss_DirectCpu_MatchesFallback()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            var loss = new CharbonnierLoss<double>(epsilon: 1e-3);
            var pArr = MakeRandomDoubles(1024, 5201, -4.0, 4.0);
            var yArr = MakeRandomDoubles(1024, 5202, -4.0, 4.0);
            pArr[0] = yArr[0]; // exact zero residual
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

            // Float parity check
            var lossF = new CharbonnierLoss<float>(epsilon: 1e-3);
            var pF = new Tensor<float>(MakeRandomFloats(512, 5203, -4.0f, 4.0f), new[] { 16, 32 });
            var yF = new Tensor<float>(MakeRandomFloats(512, 5204, -4.0f, 4.0f), new[] { 16, 32 });
            Tensor<float> refTF;
            using (new GradientTape<float>())
            {
                refTF = lossF.ComputeTapeLoss(pF, yF);
            }

            var fastTF = lossF.ComputeTapeLoss(pF, yF);
            Assert.Equal(refTF.Shape.ToArray(), fastTF.Shape.ToArray());
            Assert.Equal(refTF.AsSpan()[0], fastTF.AsSpan()[0], 4);
            TensorAllocator.Return(fastTF);
        }
        finally
        {
            AiDotNetEngine.Current = previous;
        }
    }

    [Fact]
    public void QuantileLoss_DirectCpu_MatchesFallback()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            var pArr = MakeRandomDoubles(1024, 5301, -4.0, 4.0);
            var yArr = MakeRandomDoubles(1024, 5302, -4.0, 4.0);
            pArr[0] = yArr[0]; // exact tie
            var pV = new Vector<double>(pArr);
            var yV = new Vector<double>(yArr);
            var pT = new Tensor<double>((double[])pArr.Clone(), new[] { 32, 32 });
            var yT = new Tensor<double>((double[])yArr.Clone(), new[] { 32, 32 });

            foreach (double q in new[] { 0.25, 0.5, 0.9 })
            {
                var loss = new QuantileLoss<double>(q);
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
        }
        finally
        {
            AiDotNetEngine.Current = previous;
        }
    }

    [Fact]
    public void PoissonLoss_DirectCpu_MatchesFallback()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            var loss = new PoissonLoss<double>();
            var pArr = MakeRandomDoubles(1024, 5401, 0.0, 10.0);
            var yArr = MakeRandomDoubles(1024, 5402, 0.0, 10.0);
            pArr[0] = 0.0;
            yArr[0] = 2.0; // exercises epsilon guard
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

            Assert.Equal(refS, loss.CalculateLoss(pV, yV), 11);
            var fastT = loss.ComputeTapeLoss(pT, yT);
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
    public void CrossEntropyLoss_DirectCpu_MatchesFallback()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            var loss = new CrossEntropyLoss<double>();
            var pArr = MakeProbs(1024, 5501);
            var yArr = MakeProbs(1024, 5502);
            pArr[0] = 0.0;
            yArr[0] = 0.05; // exercises epsilon guard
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
    public void DiceLoss_DirectCpu_MatchesFallback()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            var loss = new DiceLoss<double>();
            var pT = new Tensor<double>(MakeRandomDoubles(1024, 5601, 0.0, 1.0), new[] { 32, 32 });
            var yT = new Tensor<double>(MakeRandomDoubles(1024, 5602, 0.0, 1.0), new[] { 32, 32 });

            Tensor<double> refT;
            using (new GradientTape<double>())
            {
                refT = loss.ComputeTapeLoss(pT, yT);
            }

            var fastT = loss.ComputeTapeLoss(pT, yT);
            Assert.Empty(fastT.Shape.ToArray());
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
    public void Benchmark_Wave25_Hotpaths()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            void Report(string name, (double MedianMs, long AllocBytes) r) =>
                _output.WriteLine($"WAVE25_BENCH | {name,-48} | {r.MedianMs,9:F4} ms | {r.AllocBytes,12:N0} B");

            var pV = new Vector<double>(MakeRandomDoubles(65536, 8001, -5.0, 5.0));
            var ySignedV = new Vector<double>(MakeSignedLabels(65536, 8002));
            var yV = new Vector<double>(MakeRandomDoubles(65536, 8003, -5.0, 5.0));
            var pPosV = new Vector<double>(MakeRandomDoubles(65536, 8004, 0.01, 10.0));
            var yPosV = new Vector<double>(MakeRandomDoubles(65536, 8005, 0.0, 10.0));
            var pProbs = new Vector<double>(MakeProbs(65536, 8006));
            var yProbs = new Vector<double>(MakeProbs(65536, 8007));

            var pT = new Tensor<double>(MakeRandomDoubles(65536, 8008, -5.0, 5.0), new[] { 256, 256 });
            var ySignedT = new Tensor<double>(MakeSignedLabels(65536, 8009), new[] { 256, 256 });
            var yT = new Tensor<double>(MakeRandomDoubles(65536, 8010, -5.0, 5.0), new[] { 256, 256 });
            var pUnitT = new Tensor<double>(MakeRandomDoubles(65536, 8011, 0.0, 1.0), new[] { 256, 256 });
            var yUnitT = new Tensor<double>(MakeRandomDoubles(65536, 8012, 0.0, 1.0), new[] { 256, 256 });

            // 1. ModifiedHuberLoss
            var modHuber = new ModifiedHuberLoss<double>();
            Report("ModifiedHuber.CalculateLoss_65536_double_x10", Measure(() =>
            {
                for (int i = 0; i < 10; i++) _ = modHuber.CalculateLoss(pV, ySignedV);
            }));
            Report("ModifiedHuber.ComputeTapeLoss_256x256_double_x10", Measure(() =>
            {
                for (int i = 0; i < 10; i++)
                {
                    var r = modHuber.ComputeTapeLoss(pT, ySignedT);
                    TensorAllocator.Return(r);
                }
            }));

            // 2. CharbonnierLoss
            var charb = new CharbonnierLoss<double>(1e-6);
            Report("Charbonnier.CalculateLoss_65536_double_x10", Measure(() =>
            {
                for (int i = 0; i < 10; i++) _ = charb.CalculateLoss(pV, yV);
            }));
            Report("Charbonnier.ComputeTapeLoss_256x256_double_x10", Measure(() =>
            {
                for (int i = 0; i < 10; i++)
                {
                    var r = charb.ComputeTapeLoss(pT, yT);
                    TensorAllocator.Return(r);
                }
            }));

            // 3. QuantileLoss
            var quantile = new QuantileLoss<double>(0.5);
            Report("Quantile.CalculateLoss_65536_double_x10", Measure(() =>
            {
                for (int i = 0; i < 10; i++) _ = quantile.CalculateLoss(pV, yV);
            }));

            // 4. PoissonLoss
            var poisson = new PoissonLoss<double>();
            Report("Poisson.CalculateLoss_65536_double_x10", Measure(() =>
            {
                for (int i = 0; i < 10; i++) _ = poisson.CalculateLoss(pPosV, yPosV);
            }));

            // 5. CrossEntropyLoss
            var ce = new CrossEntropyLoss<double>();
            Report("CrossEntropy.CalculateLoss_65536_double_x10", Measure(() =>
            {
                for (int i = 0; i < 10; i++) _ = ce.CalculateLoss(pProbs, yProbs);
            }));

            // 6. DiceLoss
            var dice = new DiceLoss<double>();
            Report("Dice.ComputeTapeLoss_256x256_double_x10", Measure(() =>
            {
                for (int i = 0; i < 10; i++)
                {
                    var r = dice.ComputeTapeLoss(pUnitT, yUnitT);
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
