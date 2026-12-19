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

public class BaseClassWave28HotpathTests
{
    private readonly ITestOutputHelper _output;

    public BaseClassWave28HotpathTests(ITestOutputHelper output)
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

    private static double[] MakeBinaryLabels(int count, int seed)
    {
        var rng = new Random(seed);
        var arr = new double[count];
        for (int i = 0; i < count; i++)
        {
            arr[i] = rng.Next(2);
        }

        return arr;
    }

    private static double[] MakeIntIndices(int count, int numClasses, int seed)
    {
        var rng = new Random(seed);
        var arr = new double[count];
        for (int i = 0; i < count; i++)
        {
            arr[i] = rng.Next(numClasses);
        }

        return arr;
    }

    [Fact]
    public void WassersteinLoss_DirectCpu_MatchesFallback()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            var loss = new WassersteinLoss<double>();
            var pT = new Tensor<double>(MakeRandomDoubles(1024, 8101, -5.0, 5.0), new[] { 32, 32 });
            var yT = new Tensor<double>(MakeSignedLabels(1024, 8102), new[] { 32, 32 });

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
    public void PSNRLoss_DirectCpu_MatchesFallback()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            var loss = new PSNRLoss<double>(lossWeight: 0.5);
            var pArr = MakeRandomDoubles(1024, 8201, 0.0, 1.0);
            var yArr = MakeRandomDoubles(1024, 8202, 0.0, 1.0);
            var pV = new Vector<double>(pArr);
            var yV = new Vector<double>(yArr);
            var pT = new Tensor<double>((double[])pArr.Clone(), new[] { 16, 64 });
            var yT = new Tensor<double>((double[])yArr.Clone(), new[] { 16, 64 });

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
            Assert.Equal(refT.AsSpan()[0], fastT.AsSpan()[0], 11);
            TensorAllocator.Return(fastT);
        }
        finally
        {
            AiDotNetEngine.Current = previous;
        }
    }

    [Fact]
    public void OrdinalRegressionLoss_DirectCpu_MatchesFallback()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            var loss = new OrdinalRegressionLoss<double>(numClasses: 5);
            var pArr = MakeRandomDoubles(1024, 8301, -3.0, 3.0);
            var yArr = MakeIntIndices(1024, 5, 8302);
            yArr[0] = 2.5; // fractional threshold boundary check
            var pV = new Vector<double>(pArr);
            var yV = new Vector<double>(yArr);
            var pT = new Tensor<double>(MakeRandomDoubles(1024, 8303, 0.0, 1.0), new[] { 32, 32 });
            var yT = new Tensor<double>(MakeBinaryLabels(1024, 8304), new[] { 32, 32 });

            double refS;
            Tensor<double> refT;
            using (new GradientTape<double>())
            {
                refS = loss.CalculateLoss(pV, yV);
                refT = loss.ComputeTapeLoss(pT, yT);
            }

            Assert.Equal(refS, loss.CalculateLoss(pV, yV), 9);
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
    public void NegativeSiSnrLoss_DirectCpu_MatchesFallback()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            var loss = new NegativeSiSnrLoss<double>();
            var pArr = MakeRandomDoubles(1024, 8401, -1.0, 1.0);
            var yArr = MakeRandomDoubles(1024, 8402, -1.0, 1.0);
            var pV = new Vector<double>(pArr);
            var yV = new Vector<double>(yArr);
            var pT = new Tensor<double>((double[])pArr.Clone(), new[] { 8, 128 });
            var yT = new Tensor<double>((double[])yArr.Clone(), new[] { 8, 128 });

            double refS;
            Tensor<double> refT;
            using (new GradientTape<double>())
            {
                refS = loss.CalculateLoss(pV, yV);
                refT = loss.ComputeTapeLoss(pT, yT);
            }

            Assert.Equal(refS, loss.CalculateLoss(pV, yV), 9);
            var fastT = loss.ComputeTapeLoss(pT, yT);
            Assert.Equal(refT.Shape.ToArray(), fastT.Shape.ToArray());
            Assert.Equal(refT.AsSpan()[0], fastT.AsSpan()[0], 10);
            TensorAllocator.Return(fastT);
        }
        finally
        {
            AiDotNetEngine.Current = previous;
        }
    }

    [Fact]
    public void ContrastiveLoss_DirectCpu_MatchesFallback()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            var loss = new ContrastiveLoss<double>(margin: 1.5);
            var pT = new Tensor<double>(MakeRandomDoubles(1024, 8501, 0.0, 3.0), new[] { 32, 32 });
            var yT = new Tensor<double>(MakeBinaryLabels(1024, 8502), new[] { 32, 32 });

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
    public void SparseCategoricalCrossEntropyLoss_DirectCpu_MatchesFallback_AndValidates()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            var loss = new SparseCategoricalCrossEntropyLoss<double>();
            int numClasses = 64;
            var pV = new Vector<double>(MakeRandomDoubles(numClasses, 8601, 1e-4, 1.0));
            var yV = new Vector<double>(MakeIntIndices(256, numClasses, 8602));
            var pT = new Tensor<double>(MakeRandomDoubles(64 * numClasses, 8603, 1e-4, 1.0), new[] { 64, numClasses });
            var yT = new Tensor<double>(MakeIntIndices(64, numClasses, 8604), new[] { 64 });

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

            // Out-of-bounds & non-integer target validation must still throw ArgumentException
            var badIdx = new Vector<double>(new[] { 0.0, (double)numClasses });
            Assert.Throws<ArgumentException>(() => loss.CalculateLoss(pV, badIdx));
            var badFrac = new Tensor<double>(new[] { 1.5 }, new[] { 1 });
            var singleP = new Tensor<double>(MakeRandomDoubles(numClasses, 8605, 1e-4, 1.0), new[] { 1, numClasses });
            Assert.Throws<ArgumentException>(() => loss.ComputeTapeLoss(singleP, badFrac));

            // Float parity check
            var lossF = new SparseCategoricalCrossEntropyLoss<float>();
            var pTF = new Tensor<float>(MakeRandomFloats(32 * 16, 8606, 1e-3f, 1.0f), new[] { 32, 16 });
            var yTF = new Tensor<float>(Array.ConvertAll(MakeIntIndices(32, 16, 8607), v => (float)v), new[] { 32 });
            Tensor<float> refTF;
            using (new GradientTape<float>())
            {
                refTF = lossF.ComputeTapeLoss(pTF, yTF);
            }

            var fastTF = lossF.ComputeTapeLoss(pTF, yTF);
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
    public void Benchmark_Wave28_Hotpaths()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            void Report(string name, (double MedianMs, long AllocBytes) r) =>
                _output.WriteLine($"WAVE28_BENCH | {name,-48} | {r.MedianMs,9:F4} ms | {r.AllocBytes,12:N0} B");

            var pT = new Tensor<double>(MakeRandomDoubles(65536, 9201, -2.0, 2.0), new[] { 256, 256 });
            var ySignedT = new Tensor<double>(MakeSignedLabels(65536, 9202), new[] { 256, 256 });
            var pUnitT = new Tensor<double>(MakeRandomDoubles(65536, 9203, 0.01, 0.99), new[] { 256, 256 });
            var yUnitT = new Tensor<double>(MakeRandomDoubles(65536, 9204, 0.01, 0.99), new[] { 256, 256 });
            var yBinT = new Tensor<double>(MakeBinaryLabels(65536, 9205), new[] { 256, 256 });

            var pV = new Vector<double>(MakeRandomDoubles(65536, 9206, -2.0, 2.0));
            var yV = new Vector<double>(MakeRandomDoubles(65536, 9207, -2.0, 2.0));
            var pOrdV = new Vector<double>(MakeRandomDoubles(16384, 9208, -3.0, 3.0));
            var yOrdV = new Vector<double>(MakeIntIndices(16384, 5, 9209));

            var pSparseT = new Tensor<double>(MakeRandomDoubles(256 * 256, 9210, 1e-4, 1.0), new[] { 256, 256 });
            var ySparseT = new Tensor<double>(MakeIntIndices(256, 256, 9211), new[] { 256 });

            // 1. WassersteinLoss
            var wass = new WassersteinLoss<double>();
            Report("Wasserstein.ComputeTapeLoss_256x256_double_x10", Measure(() =>
            {
                for (int i = 0; i < 10; i++)
                {
                    var r = wass.ComputeTapeLoss(pT, ySignedT);
                    TensorAllocator.Return(r);
                }
            }));

            // 2. PSNRLoss
            var psnr = new PSNRLoss<double>(0.5);
            Report("PSNR.CalculateLoss_65536_double_x10", Measure(() =>
            {
                for (int i = 0; i < 10; i++) _ = psnr.CalculateLoss(pV, yV);
            }));
            Report("PSNR.ComputeTapeLoss_256x256_double_x10", Measure(() =>
            {
                for (int i = 0; i < 10; i++)
                {
                    var r = psnr.ComputeTapeLoss(pUnitT, yUnitT);
                    TensorAllocator.Return(r);
                }
            }));

            // 3. OrdinalRegressionLoss
            var ord = new OrdinalRegressionLoss<double>(5);
            Report("OrdinalReg.CalculateLoss_16384x5_double_x10", Measure(() =>
            {
                for (int i = 0; i < 10; i++) _ = ord.CalculateLoss(pOrdV, yOrdV);
            }));

            // 4. NegativeSiSnrLoss
            var sisnr = new NegativeSiSnrLoss<double>();
            Report("NegSiSnr.CalculateLoss_65536_double_x10", Measure(() =>
            {
                for (int i = 0; i < 10; i++) _ = sisnr.CalculateLoss(pV, yV);
            }));
            Report("NegSiSnr.ComputeTapeLoss_256x256_double_x10", Measure(() =>
            {
                for (int i = 0; i < 10; i++)
                {
                    var r = sisnr.ComputeTapeLoss(pT, yUnitT);
                    TensorAllocator.Return(r);
                }
            }));

            // 5. ContrastiveLoss
            var contr = new ContrastiveLoss<double>(1.5);
            Report("Contrastive.ComputeTapeLoss_256x256_double_x10", Measure(() =>
            {
                for (int i = 0; i < 10; i++)
                {
                    var r = contr.ComputeTapeLoss(pUnitT, yBinT);
                    TensorAllocator.Return(r);
                }
            }));

            // 6. SparseCategoricalCrossEntropyLoss
            var scce = new SparseCategoricalCrossEntropyLoss<double>();
            Report("SparseCCE.ComputeTapeLoss_256x256_double_x10", Measure(() =>
            {
                for (int i = 0; i < 10; i++)
                {
                    var r = scce.ComputeTapeLoss(pSparseT, ySparseT);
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
