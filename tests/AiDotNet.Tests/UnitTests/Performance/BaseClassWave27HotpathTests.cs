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

public class BaseClassWave27HotpathTests
{
    private readonly ITestOutputHelper _output;

    public BaseClassWave27HotpathTests(ITestOutputHelper output)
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

    [Fact]
    public void MeanAbsoluteErrorLoss_DirectCpu_MatchesFallback()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            var loss = new MeanAbsoluteErrorLoss<double>();
            var pArr = MakeRandomDoubles(1024, 7101, -5.0, 5.0);
            var yArr = MakeRandomDoubles(1024, 7102, -5.0, 5.0);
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
    public void RootMeanSquaredErrorLoss_DirectCpu_MatchesFallback()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            var loss = new RootMeanSquaredErrorLoss<double>();
            var pArr = MakeRandomDoubles(1024, 7201, -5.0, 5.0);
            var yArr = MakeRandomDoubles(1024, 7202, -5.0, 5.0);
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

            // Perfect fit (zero residual) parity on ComputeTapeLoss (+1e-12 guard)
            var zeroT = new Tensor<double>(new double[64], new[] { 8, 8 });
            Tensor<double> refZero;
            using (new GradientTape<double>())
            {
                refZero = loss.ComputeTapeLoss(zeroT, zeroT);
            }

            var fastZero = loss.ComputeTapeLoss(zeroT, zeroT);
            Assert.Equal(refZero.AsSpan()[0], fastZero.AsSpan()[0], 12);
            TensorAllocator.Return(fastZero);
        }
        finally
        {
            AiDotNetEngine.Current = previous;
        }
    }

    [Fact]
    public void MeanBiasErrorLoss_DirectCpu_MatchesFallback()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            var loss = new MeanBiasErrorLoss<double>();
            var pArr = MakeRandomDoubles(1024, 7301, -5.0, 5.0);
            var yArr = MakeRandomDoubles(1024, 7302, -5.0, 5.0);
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
    public void MarginLoss_DirectCpu_MatchesFallback_AndValidatesTargets()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            var loss = new MarginLoss<double>(mPlus: 0.9, mMinus: 0.1, lambda: 0.5);
            var pArr = MakeRandomDoubles(1024, 7401, 0.0, 1.0);
            var yArr = MakeRandomDoubles(1024, 7402, 0.0, 1.0);
            yArr[0] = 0.0;
            yArr[1] = 1.0;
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

            // Invalid target outside [0, 1] must still throw ArgumentOutOfRangeException
            var badY = new Vector<double>(new[] { 0.5, 1.2 });
            var smallP = new Vector<double>(new[] { 0.5, 0.5 });
            Assert.Throws<ArgumentOutOfRangeException>(() => loss.CalculateLoss(smallP, badY));
        }
        finally
        {
            AiDotNetEngine.Current = previous;
        }
    }

    /// <summary>The direct path keeps master's log guard, log|x + 1e-7|, for zero and negative values.</summary>
    [Fact]
    public void ScaleInvariantDepthLoss_DirectCpu_MatchesFallback_ForZeroAndNegativeValues()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            var loss = new ScaleInvariantDepthLoss<double>(lambda: 0.5);
            var pArr = MakeRandomDoubles(256, 7511, -3.0, 3.0);
            var yArr = MakeRandomDoubles(256, 7512, -3.0, 3.0);
            pArr[0] = 0.0; yArr[1] = 0.0; pArr[2] = -1e-7;
            var pV = new Vector<double>(pArr);
            var yV = new Vector<double>(yArr);

            double reference;
            using (new GradientTape<double>())
            {
                reference = loss.CalculateLoss(pV, yV);
            }

            double fast = loss.CalculateLoss(pV, yV);
            Assert.True(!double.IsNaN(reference) && !double.IsInfinity(reference));
            Assert.Equal(reference, fast, 9);

            var lossF = new ScaleInvariantDepthLoss<float>(lambda: 0.5);
            var pF = new Vector<float>(pArr.Select(v => (float)v).ToArray());
            var yF = new Vector<float>(yArr.Select(v => (float)v).ToArray());
            float referenceF;
            using (new GradientTape<float>())
            {
                referenceF = lossF.CalculateLoss(pF, yF);
            }

            // A guarded zero hands the whole evaluation to the engine path, so the two agree exactly here, whatever
            // the engine's float log makes of zero.
            Assert.Equal(referenceF, lossF.CalculateLoss(pF, yF));

            // Without a guarded zero the direct path runs and agrees to float precision.
            var pPos = new Vector<float>(pArr.Select(v => (float)Math.Abs(v) + 0.5f).ToArray());
            var yPos = new Vector<float>(yArr.Select(v => (float)Math.Abs(v) + 0.5f).ToArray());
            float referencePos;
            using (new GradientTape<float>())
            {
                referencePos = lossF.CalculateLoss(pPos, yPos);
            }

            float fastPos = lossF.CalculateLoss(pPos, yPos);
            Assert.True(Math.Abs(referencePos - fastPos) <= 1e-4f * Math.Max(1f, Math.Abs(referencePos)), $"reference {referencePos}, fast {fastPos}");
        }
        finally
        {
            AiDotNetEngine.Current = previous;
        }
    }

    [Fact]
    public void ScaleInvariantDepthLoss_DirectCpu_MatchesFallback()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            var loss = new ScaleInvariantDepthLoss<double>(lambda: 0.5);
            var pArr = MakeRandomDoubles(1024, 7501, 0.05, 10.0);
            var yArr = MakeRandomDoubles(1024, 7502, 0.05, 10.0);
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
    public void ElasticNetLoss_DirectCpu_MatchesFallback()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            var loss = new ElasticNetLoss<double>(l1Ratio: 0.4, alpha: 0.02);
            var pArr = MakeRandomDoubles(1024, 7601, -3.0, 3.0);
            var yArr = MakeRandomDoubles(1024, 7602, -3.0, 3.0);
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

            Assert.Equal(refS, loss.CalculateLoss(pV, yV), 10);
            var fastT = loss.ComputeTapeLoss(pT, yT);
            Assert.Equal(refT.Shape.ToArray(), fastT.Shape.ToArray());
            Assert.Equal(refT.AsSpan()[0], fastT.AsSpan()[0], 10);
            TensorAllocator.Return(fastT);

            // Float parity check
            var lossF = new ElasticNetLoss<float>(l1Ratio: 0.5, alpha: 0.01);
            var pF = new Tensor<float>(MakeRandomFloats(512, 7603, -2.0f, 2.0f), new[] { 16, 32 });
            var yF = new Tensor<float>(MakeRandomFloats(512, 7604, -2.0f, 2.0f), new[] { 16, 32 });
            Tensor<float> refTF;
            using (new GradientTape<float>())
            {
                refTF = lossF.ComputeTapeLoss(pF, yF);
            }

            var fastTF = lossF.ComputeTapeLoss(pF, yF);
            Assert.Equal(refTF.Shape.ToArray(), fastTF.Shape.ToArray());
            Assert.Equal(refTF.AsSpan()[0], fastTF.AsSpan()[0], 3);
            TensorAllocator.Return(fastTF);
        }
        finally
        {
            AiDotNetEngine.Current = previous;
        }
    }

    [Fact]
    public void Benchmark_Wave27_Hotpaths()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            void Report(string name, (double MedianMs, long AllocBytes) r) =>
                _output.WriteLine($"WAVE27_BENCH | {name,-48} | {r.MedianMs,9:F4} ms | {r.AllocBytes,12:N0} B");

            var pV = new Vector<double>(MakeRandomDoubles(65536, 9101, -5.0, 5.0));
            var yV = new Vector<double>(MakeRandomDoubles(65536, 9102, -5.0, 5.0));
            var pUnitV = new Vector<double>(MakeRandomDoubles(65536, 9103, 0.0, 1.0));
            var yUnitV = new Vector<double>(MakeRandomDoubles(65536, 9104, 0.0, 1.0));
            var pPosV = new Vector<double>(MakeRandomDoubles(65536, 9105, 0.05, 10.0));
            var yPosV = new Vector<double>(MakeRandomDoubles(65536, 9106, 0.05, 10.0));

            var pT = new Tensor<double>(MakeRandomDoubles(65536, 9107, -5.0, 5.0), new[] { 256, 256 });
            var yT = new Tensor<double>(MakeRandomDoubles(65536, 9108, -5.0, 5.0), new[] { 256, 256 });
            var pUnitT = new Tensor<double>(MakeRandomDoubles(65536, 9109, 0.0, 1.0), new[] { 256, 256 });
            var yUnitT = new Tensor<double>(MakeRandomDoubles(65536, 9110, 0.0, 1.0), new[] { 256, 256 });

            // 1. MeanAbsoluteErrorLoss
            var mae = new MeanAbsoluteErrorLoss<double>();
            Report("MAE.CalculateLoss_65536_double_x10", Measure(() =>
            {
                for (int i = 0; i < 10; i++) _ = mae.CalculateLoss(pV, yV);
            }));

            // 2. RootMeanSquaredErrorLoss
            var rmse = new RootMeanSquaredErrorLoss<double>();
            Report("RMSE.CalculateLoss_65536_double_x10", Measure(() =>
            {
                for (int i = 0; i < 10; i++) _ = rmse.CalculateLoss(pV, yV);
            }));

            // 3. MeanBiasErrorLoss
            var mbe = new MeanBiasErrorLoss<double>();
            Report("MBE.CalculateLoss_65536_double_x10", Measure(() =>
            {
                for (int i = 0; i < 10; i++) _ = mbe.CalculateLoss(pV, yV);
            }));

            // 4. MarginLoss
            var margin = new MarginLoss<double>();
            Report("Margin.CalculateLoss_65536_double_x10", Measure(() =>
            {
                for (int i = 0; i < 10; i++) _ = margin.CalculateLoss(pUnitV, yUnitV);
            }));
            Report("Margin.ComputeTapeLoss_256x256_double_x10", Measure(() =>
            {
                for (int i = 0; i < 10; i++)
                {
                    var r = margin.ComputeTapeLoss(pUnitT, yUnitT);
                    TensorAllocator.Return(r);
                }
            }));

            // 5. ScaleInvariantDepthLoss
            var sid = new ScaleInvariantDepthLoss<double>();
            Report("ScaleInvDepth.CalculateLoss_65536_double_x10", Measure(() =>
            {
                for (int i = 0; i < 10; i++) _ = sid.CalculateLoss(pPosV, yPosV);
            }));

            // 6. ElasticNetLoss
            var enet = new ElasticNetLoss<double>(0.5, 0.01);
            Report("ElasticNet.CalculateLoss_65536_double_x10", Measure(() =>
            {
                for (int i = 0; i < 10; i++) _ = enet.CalculateLoss(pV, yV);
            }));
            Report("ElasticNet.ComputeTapeLoss_256x256_double_x10", Measure(() =>
            {
                for (int i = 0; i < 10; i++)
                {
                    var r = enet.ComputeTapeLoss(pT, yT);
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
