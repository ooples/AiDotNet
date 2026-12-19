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

public class BaseClassWave26HotpathTests
{
    private readonly ITestOutputHelper _output;

    public BaseClassWave26HotpathTests(ITestOutputHelper output)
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

    [Fact]
    public void HingeLoss_DirectCpu_MatchesFallback()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            var loss = new HingeLoss<double>();
            var pArr = MakeRandomDoubles(1024, 6101, -4.0, 4.0);
            var yArr = MakeSignedLabels(1024, 6102);
            pArr[0] = 1.0;
            yArr[0] = 1.0; // exact boundary y * p == 1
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
    public void SquaredHingeLoss_DirectCpu_MatchesFallback()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            var loss = new SquaredHingeLoss<double>();
            var pArr = MakeRandomDoubles(1024, 6201, -4.0, 4.0);
            var yArr = MakeSignedLabels(1024, 6202);
            pArr[0] = 1.0;
            yArr[0] = 1.0;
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
    public void ExponentialLoss_DirectCpu_MatchesFallback()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            var loss = new ExponentialLoss<double>();
            var pArr = MakeRandomDoubles(1024, 6301, -2.0, 2.0);
            var yArr = MakeSignedLabels(1024, 6302);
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
    public void WeightedCrossEntropyLoss_DirectCpu_MatchesFallback()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            var pArr = MakeRandomDoubles(1024, 6401, 0.0, 1.0);
            var yArr = MakeRandomDoubles(1024, 6402, 0.0, 1.0);
            pArr[0] = 0.0;
            pArr[1] = 1.0;
            var wArr = MakeRandomDoubles(1024, 6403, 0.1, 3.0);
            var pV = new Vector<double>(pArr);
            var yV = new Vector<double>(yArr);
            var wV = new Vector<double>(wArr);
            var pT = new Tensor<double>((double[])pArr.Clone(), new[] { 32, 32 });
            var yT = new Tensor<double>((double[])yArr.Clone(), new[] { 32, 32 });
            var pT1 = new Tensor<double>((double[])pArr.Clone(), new[] { 1024 });
            var yT1 = new Tensor<double>((double[])yArr.Clone(), new[] { 1024 });

            // Unweighted
            var unweighted = new WeightedCrossEntropyLoss<double>();
            double refU;
            Tensor<double> refUT;
            using (new GradientTape<double>())
            {
                refU = unweighted.CalculateLoss(pV, yV);
                refUT = unweighted.ComputeTapeLoss(pT, yT);
            }

            Assert.Equal(refU, unweighted.CalculateLoss(pV, yV), 12);
            var fastUT = unweighted.ComputeTapeLoss(pT, yT);
            Assert.Equal(refUT.Shape.ToArray(), fastUT.Shape.ToArray());
            Assert.Equal(refUT.AsSpan()[0], fastUT.AsSpan()[0], 12);
            TensorAllocator.Return(fastUT);

            // Weighted
            var weighted = new WeightedCrossEntropyLoss<double>(wV);
            double refW;
            Tensor<double> refWT;
            using (new GradientTape<double>())
            {
                refW = weighted.CalculateLoss(pV, yV);
                refWT = weighted.ComputeTapeLoss(pT1, yT1);
            }

            Assert.Equal(refW, weighted.CalculateLoss(pV, yV), 12);
            var fastWT = weighted.ComputeTapeLoss(pT1, yT1);
            Assert.Equal(refWT.Shape.ToArray(), fastWT.Shape.ToArray());
            Assert.Equal(refWT.AsSpan()[0], fastWT.AsSpan()[0], 12);
            TensorAllocator.Return(fastWT);
        }
        finally
        {
            AiDotNetEngine.Current = previous;
        }
    }

    [Fact]
    public void JaccardLoss_DirectCpu_MatchesFallback()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            var loss = new JaccardLoss<double>();
            var pT = new Tensor<double>(MakeRandomDoubles(1024, 6501, 0.0, 1.0), new[] { 32, 32 });
            var yT = new Tensor<double>(MakeRandomDoubles(1024, 6502, 0.0, 1.0), new[] { 32, 32 });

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

            // Float parity check
            var lossF = new JaccardLoss<float>();
            var pF = new Tensor<float>(MakeRandomFloats(512, 6503, 0.0f, 1.0f), new[] { 16, 32 });
            var yF = new Tensor<float>(MakeRandomFloats(512, 6504, 0.0f, 1.0f), new[] { 16, 32 });
            Tensor<float> refTF;
            using (new GradientTape<float>())
            {
                refTF = lossF.ComputeTapeLoss(pF, yF);
            }

            var fastTF = lossF.ComputeTapeLoss(pF, yF);
            Assert.Empty(fastTF.Shape.ToArray());
            Assert.Equal(refTF.AsSpan()[0], fastTF.AsSpan()[0], 4);
            TensorAllocator.Return(fastTF);
        }
        finally
        {
            AiDotNetEngine.Current = previous;
        }
    }

    [Fact]
    public void MeanSquaredErrorLoss_DirectCpu_MatchesFallback()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            var loss = new MeanSquaredErrorLoss<double>();
            var pArr = MakeRandomDoubles(1024, 6601, -5.0, 5.0);
            var yArr = MakeRandomDoubles(1024, 6602, -5.0, 5.0);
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

            // Float parity check
            var lossF = new MeanSquaredErrorLoss<float>();
            var pF = new Tensor<float>(MakeRandomFloats(512, 6603, -5.0f, 5.0f), new[] { 16, 32 });
            var yF = new Tensor<float>(MakeRandomFloats(512, 6604, -5.0f, 5.0f), new[] { 16, 32 });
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
    public void Benchmark_Wave26_Hotpaths()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            void Report(string name, (double MedianMs, long AllocBytes) r) =>
                _output.WriteLine($"WAVE26_BENCH | {name,-48} | {r.MedianMs,9:F4} ms | {r.AllocBytes,12:N0} B");

            var pV = new Vector<double>(MakeRandomDoubles(65536, 9001, -2.0, 2.0));
            var ySignedV = new Vector<double>(MakeSignedLabels(65536, 9002));
            var yV = new Vector<double>(MakeRandomDoubles(65536, 9003, -2.0, 2.0));
            var pUnitV = new Vector<double>(MakeRandomDoubles(65536, 9004, 1e-4, 1.0 - 1e-4));
            var yUnitV = new Vector<double>(MakeRandomDoubles(65536, 9005, 0.0, 1.0));
            var wV = new Vector<double>(MakeRandomDoubles(65536, 9006, 0.1, 3.0));

            var pT = new Tensor<double>(MakeRandomDoubles(65536, 9007, -2.0, 2.0), new[] { 256, 256 });
            var yT = new Tensor<double>(MakeRandomDoubles(65536, 9008, -2.0, 2.0), new[] { 256, 256 });
            var pUnitT = new Tensor<double>(MakeRandomDoubles(65536, 9009, 1e-4, 1.0 - 1e-4), new[] { 256, 256 });
            var yUnitT = new Tensor<double>(MakeRandomDoubles(65536, 9010, 0.0, 1.0), new[] { 256, 256 });

            // 1. HingeLoss
            var hinge = new HingeLoss<double>();
            Report("Hinge.CalculateLoss_65536_double_x10", Measure(() =>
            {
                for (int i = 0; i < 10; i++) _ = hinge.CalculateLoss(pV, ySignedV);
            }));

            // 2. SquaredHingeLoss
            var sqHinge = new SquaredHingeLoss<double>();
            Report("SquaredHinge.CalculateLoss_65536_double_x10", Measure(() =>
            {
                for (int i = 0; i < 10; i++) _ = sqHinge.CalculateLoss(pV, ySignedV);
            }));

            // 3. ExponentialLoss
            var expLoss = new ExponentialLoss<double>();
            Report("Exponential.CalculateLoss_65536_double_x10", Measure(() =>
            {
                for (int i = 0; i < 10; i++) _ = expLoss.CalculateLoss(pV, ySignedV);
            }));

            // 4. WeightedCrossEntropyLoss
            var wce = new WeightedCrossEntropyLoss<double>(wV);
            Report("WeightedCE.CalculateLoss_65536_double_x10", Measure(() =>
            {
                for (int i = 0; i < 10; i++) _ = wce.CalculateLoss(pUnitV, yUnitV);
            }));
            var wceUn = new WeightedCrossEntropyLoss<double>();
            Report("WeightedCE.TapeLoss_256x256_double_x10", Measure(() =>
            {
                for (int i = 0; i < 10; i++)
                {
                    var r = wceUn.ComputeTapeLoss(pUnitT, yUnitT);
                    TensorAllocator.Return(r);
                }
            }));

            // 5. JaccardLoss
            var jaccard = new JaccardLoss<double>();
            Report("Jaccard.ComputeTapeLoss_256x256_double_x10", Measure(() =>
            {
                for (int i = 0; i < 10; i++)
                {
                    var r = jaccard.ComputeTapeLoss(pUnitT, yUnitT);
                    TensorAllocator.Return(r);
                }
            }));

            // 6. MeanSquaredErrorLoss
            var mse = new MeanSquaredErrorLoss<double>();
            Report("MSE.CalculateLoss_65536_double_x10", Measure(() =>
            {
                for (int i = 0; i < 10; i++) _ = mse.CalculateLoss(pV, yV);
            }));
            Report("MSE.ComputeTapeLoss_256x256_double_x10", Measure(() =>
            {
                for (int i = 0; i < 10; i++)
                {
                    var r = mse.ComputeTapeLoss(pT, yT);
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
