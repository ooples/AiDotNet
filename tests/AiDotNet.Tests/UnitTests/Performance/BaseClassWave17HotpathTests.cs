// These measure per-call allocations with GC.GetAllocatedBytesForCurrentThread, which .NET Framework 4.7.1 lacks.
#if NETCOREAPP3_0_OR_GREATER
using System;
using System.Collections.Generic;
using System.Diagnostics;
using AiDotNet.Data.Graph;
using AiDotNet.Deployment.Optimization.Quantization;
using AiDotNet.KnowledgeDistillation.Privileged;
using AiDotNet.KnowledgeDistillation.Strategies;
using AiDotNet.LinearAlgebra;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.NeuralNetworks.Layers.SSM;
using AiDotNet.Preprocessing.FeatureSelection;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Video;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNetTests.UnitTests.Performance;

public class BaseClassWave17HotpathTests
{
    private readonly ITestOutputHelper _output;

    public BaseClassWave17HotpathTests(ITestOutputHelper output)
    {
        _output = output;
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
            long allocBefore = GC.GetAllocatedBytesForCurrentThread();
            long start = Stopwatch.GetTimestamp();
            action();
            long elapsed = Stopwatch.GetTimestamp() - start;
            long allocAfter = GC.GetAllocatedBytesForCurrentThread();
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

    private static void AssertClose(ReadOnlySpan<double> expected, ReadOnlySpan<double> actual, double tol)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
        {
            if (expected[i] == actual[i])
            {
                continue; // exact match, including matching infinities
            }

            double diff = Math.Abs(expected[i] - actual[i]);
            // `!(diff <= tol)` so an unexpected NaN (NaN diff) or an infinity mismatch fails.
            if (!(diff <= tol))
            {
                Assert.Fail($"Mismatch at index {i}: expected {expected[i]:G17}, actual {actual[i]:G17}, diff {diff:G17} > tol {tol:G17}");
            }
        }
    }

    private static void AssertClose(ReadOnlySpan<float> expected, ReadOnlySpan<float> actual, float tol)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
        {
            if (expected[i] == actual[i])
            {
                continue; // exact match, including matching infinities
            }

            float diff = Math.Abs(expected[i] - actual[i]);
            // `!(diff <= tol)` so an unexpected NaN (NaN diff) or an infinity mismatch fails.
            if (!(diff <= tol))
            {
                Assert.Fail($"Mismatch at index {i}: expected {expected[i]:G9}, actual {actual[i]:G9}, diff {diff:G9} > tol {tol:G9}");
            }
        }
    }

    [Fact]
    public void RankTestOps_AverageRanksWithTies_MatchesReference()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            // Include exact ties and distinct values across multiple columns
            var dataD = new double[]
            {
                3.0, 1.0, 5.0,
                1.0, 1.0, 2.0,
                3.0, 1.0, 8.0,
                2.0, 4.0, 2.0,
                3.0, 4.0, 2.0,
            };
            var xD = new Tensor<double>(dataD, new[] { 5, 3 });
            var ranksD = RankTestOps.AverageRanksWithTies(xD, out var tiesD);

            // Col 0: [3,1,3,2,3] -> sorted [1,2,3,3,3] -> ranks [4,1,4,2,4], tie: 3^3 - 3 = 24
            // Col 1: [1,1,1,4,4] -> ranks [2,2,2,4.5,4.5], tie: (27-3) + (8-2) = 30
            // Col 2: [5,2,8,2,2] -> ranks [4,2,5,2,2], tie: 24
            var expectedRanks = new double[]
            {
                4.0, 2.0, 4.0,
                1.0, 2.0, 2.0,
                4.0, 2.0, 5.0,
                2.0, 4.5, 2.0,
                4.0, 4.5, 2.0,
            };
            AssertClose(expectedRanks, ranksD.AsSpan(), 1e-12);
            AssertClose(new double[] { 24.0, 30.0, 24.0 }, tiesD.AsSpan(), 1e-12);

            // Float parity against tape fallback
            var dataF = new float[64 * 11];
            var rng = new Random(101);
            for (int i = 0; i < dataF.Length; i++)
            {
                dataF[i] = rng.Next(-10, 11) * 0.5f;
            }

            var xF = new Tensor<float>(dataF, new[] { 64, 11 });
            var fastF = RankTestOps.AverageRanksWithTies(xF, out var fastTiesF);
            Tensor<float> tapeF;
            Tensor<double> tapeTiesF;
            using (new GradientTape<float>())
            {
                tapeF = RankTestOps.AverageRanksWithTies(xF, out tapeTiesF);
            }

            AssertClose(tapeF.AsSpan(), fastF.AsSpan(), 1e-5f);
            AssertClose(tapeTiesF.AsSpan(), fastTiesF.AsSpan(), 1e-12);

            // Empty columns
            var empty = new Tensor<double>(new[] { 4, 0 });
            var emptyRanks = RankTestOps.AverageRanksWithTies(empty, out var emptyTies);
            Assert.Equal(new[] { 4, 0 }, emptyRanks.Shape.ToArray());
            Assert.Equal(new[] { 0 }, emptyTies.Shape.ToArray());
        }
        finally
        {
            AiDotNetEngine.Current = previous;
        }
    }

    [Fact]
    public void DistillationPairOps_MatchesTapeFallback()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            var a = new Tensor<double>(MakeRandomDoubles(17 * 300, 201), new[] { 17, 300 });
            var b = new Tensor<double>(MakeRandomDoubles(13 * 300, 202), new[] { 13, 300 });
            // Force some exact ties for Manhattan sign(0) == 0 check
            b.AsWritableSpan()[0] = a.AsSpan()[0];
            b.AsWritableSpan()[15] = a.AsSpan()[15];
            var w = new Tensor<double>(MakeRandomDoubles(17 * 13, 203, -2.0, 2.0), new[] { 17, 13 });

            foreach (bool manhattan in new[] { false, true })
            {
                var fastDist = DistillationPairOps.DistanceBlock(a, b, manhattan);
                var fastDiff = DistillationPairOps.WeightedDifferences(a, b, w, manhattan);

                Tensor<double> refDist;
                Tensor<double> refDiff;
                using (new GradientTape<double>())
                {
                    refDist = DistillationPairOps.DistanceBlock(a, b, manhattan);
                    refDiff = DistillationPairOps.WeightedDifferences(a, b, w, manhattan);
                }

                AssertClose(refDist.AsSpan(), fastDist.AsSpan(), 1e-10);
                AssertClose(refDiff.AsSpan(), fastDiff.AsSpan(), 1e-10);
            }

            // An infinite difference times a zero weight is NaN on the engine path; the direct path must
            // not skip the pair and report 0. Likewise a Manhattan tie must not hide a NaN weight.
            var hugeA = new Tensor<double>(new[] { -1e308 }, new[] { 1, 1 });
            var hugeB = new Tensor<double>(new[] { 1e308 }, new[] { 1, 1 });
            var zeroW = new Tensor<double>(new[] { 0.0 }, new[] { 1, 1 });
            Assert.True(double.IsNaN(DistillationPairOps.WeightedDifferences(hugeA, hugeB, zeroW, false).AsSpan()[0]));
            var tie = new Tensor<double>(new[] { 1.0 }, new[] { 1, 1 });
            var nanW = new Tensor<double>(new[] { double.NaN }, new[] { 1, 1 });
            Assert.True(double.IsNaN(DistillationPairOps.WeightedDifferences(tie, tie, nanW, true).AsSpan()[0]));
        }
        finally
        {
            AiDotNetEngine.Current = previous;
        }
    }

    [Fact]
    public void PrivilegedDistillationOps_MatchesTapeFallback()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            // Double
            var logitsD = new Tensor<double>(MakeRandomDoubles(19 * 43, 301), new[] { 19, 43 });
            var targetsRaw = MakeRandomDoubles(19 * 43, 302, 0.01, 1.0);
            for (int r = 0; r < 19; r++)
            {
                double s = 0.0;
                for (int c = 0; c < 43; c++) s += targetsRaw[r * 43 + c];
                for (int c = 0; c < 43; c++) targetsRaw[r * 43 + c] /= s;
            }

            var targetsD = new Tensor<double>(targetsRaw, new[] { 19, 43 });
            var qD = new Tensor<double>(MakeRandomDoubles(19 * 43, 303), new[] { 19, 43 });

            var fastCeD = PrivilegedDistillationOps<double>.SoftmaxCrossEntropyPerRow(logitsD, targetsD);
            var fastKlD = PrivilegedDistillationOps<double>.KlPerRow(logitsD, qD, 2.5);
            var fastMeanD = PrivilegedDistillationOps<double>.Mean(fastCeD);

            Tensor<double> refCeD;
            Tensor<double> refKlD;
            Tensor<double> refMeanD;
            using (new GradientTape<double>())
            {
                refCeD = PrivilegedDistillationOps<double>.SoftmaxCrossEntropyPerRow(logitsD, targetsD);
                refKlD = PrivilegedDistillationOps<double>.KlPerRow(logitsD, qD, 2.5);
                refMeanD = PrivilegedDistillationOps<double>.Mean(refCeD);
            }

            _output.WriteLine($"DIAG|MeanShape|[{string.Join(",", refMeanD.Shape.ToArray())}]");
            Assert.Equal(refMeanD.Shape.ToArray(), fastMeanD.Shape.ToArray());
            AssertClose(refCeD.AsSpan(), fastCeD.AsSpan(), 1e-12);
            AssertClose(refKlD.AsSpan(), fastKlD.AsSpan(), 1e-12);
            AssertClose(refMeanD.AsSpan(), fastMeanD.AsSpan(), 1e-12);

            // Float
            var logitsF = new Tensor<float>(MakeRandomFloats(19 * 43, 304), new[] { 19, 43 });
            var targetsFRaw = new float[19 * 43];
            for (int i = 0; i < targetsFRaw.Length; i++) targetsFRaw[i] = (float)targetsRaw[i];
            var targetsF = new Tensor<float>(targetsFRaw, new[] { 19, 43 });
            var qF = new Tensor<float>(MakeRandomFloats(19 * 43, 305), new[] { 19, 43 });

            var fastCeF = PrivilegedDistillationOps<float>.SoftmaxCrossEntropyPerRow(logitsF, targetsF);
            var fastKlF = PrivilegedDistillationOps<float>.KlPerRow(logitsF, qF, 1.7);
            var fastMeanF = PrivilegedDistillationOps<float>.Mean(fastCeF);

            Tensor<float> refCeF;
            Tensor<float> refKlF;
            Tensor<float> refMeanF;
            using (new GradientTape<float>())
            {
                refCeF = PrivilegedDistillationOps<float>.SoftmaxCrossEntropyPerRow(logitsF, targetsF);
                refKlF = PrivilegedDistillationOps<float>.KlPerRow(logitsF, qF, 1.7);
                refMeanF = PrivilegedDistillationOps<float>.Mean(refCeF);
            }

            Assert.Equal(refMeanF.Shape.ToArray(), fastMeanF.Shape.ToArray());
            AssertClose(refCeF.AsSpan(), fastCeF.AsSpan(), 1e-5f);
            AssertClose(refKlF.AsSpan(), fastKlF.AsSpan(), 1e-5f);
            AssertClose(refMeanF.AsSpan(), fastMeanF.AsSpan(), 1e-5f);

            // Large common logit offset: log 2 must survive (max + log 2 rounds back to max).
            var bigLogitsD = new Tensor<double>(new[] { 1e20, 1e20 }, new[] { 1, 2 });
            var oneHotD = new Tensor<double>(new[] { 1.0, 0.0 }, new[] { 1, 2 });
            AssertClose(new[] { Math.Log(2.0) }, PrivilegedDistillationOps<double>.SoftmaxCrossEntropyPerRow(bigLogitsD, oneHotD).AsSpan(), 1e-12);
            var bigLogitsF = new Tensor<float>(new[] { 1e20f, 1e20f }, new[] { 1, 2 });
            var oneHotF = new Tensor<float>(new[] { 1.0f, 0.0f }, new[] { 1, 2 });
            AssertClose(new[] { (float)Math.Log(2.0) }, PrivilegedDistillationOps<float>.SoftmaxCrossEntropyPerRow(bigLogitsF, oneHotF).AsSpan(), 1e-6f);

            // Centering [-1e308, 1e308] overflows before scaling by 1/T; KL vs uniform q is log 2.
            var extremeP = new Tensor<double>(new[] { -1e308, 1e308 }, new[] { 1, 2 });
            var zeroQ = new Tensor<double>(new[] { 0.0, 0.0 }, new[] { 1, 2 });
            AssertClose(new[] { Math.Log(2.0) }, PrivilegedDistillationOps<double>.KlPerRow(extremeP, zeroQ, 4.0).AsSpan(), 1e-12);
        }
        finally
        {
            AiDotNetEngine.Current = previous;
        }
    }

    [Fact]
    public void FlowWarpHelper_Warp_MatchesTapeFallback()
    {
        var previous = AiDotNetEngine.Current;
        var engine = new CpuEngine();
        AiDotNetEngine.Current = engine;
        try
        {
            // Batched double with in-bounds, border, and out-of-bounds flows
            var imgD = new Tensor<double>(MakeRandomDoubles(2 * 3 * 13 * 17, 401), new[] { 2, 3, 13, 17 });
            var flowD = new Tensor<double>(MakeRandomDoubles(2 * 2 * 13 * 17, 402, -4.0, 4.0), new[] { 2, 2, 13, 17 });

            var fastD = FlowWarpHelper.Warp(engine, imgD, flowD);
            Tensor<double> refD;
            using (new GradientTape<double>())
            {
                refD = FlowWarpHelper.Warp(engine, imgD, flowD);
            }

            Assert.Equal(refD.Shape.ToArray(), fastD.Shape.ToArray());
            AssertClose(refD.AsSpan(), fastD.AsSpan(), 1e-12);

            // Unbatched float + extra flow channel
            var imgF = new Tensor<float>(MakeRandomFloats(3 * 11 * 9, 403), new[] { 3, 11, 9 });
            var flowF = new Tensor<float>(MakeRandomFloats(4 * 11 * 9, 404, -3.5f, 3.5f), new[] { 4, 11, 9 });

            var fastF = FlowWarpHelper.Warp(engine, imgF, flowF);
            Tensor<float> refF;
            using (new GradientTape<float>())
            {
                refF = FlowWarpHelper.Warp(engine, imgF, flowF);
            }

            Assert.Equal(refF.Shape.ToArray(), fastF.Shape.ToArray());
            AssertClose(refF.AsSpan(), fastF.AsSpan(), 1e-5f);

            // Degenerate W=1, H=1
            var img1D = new Tensor<double>(MakeRandomDoubles(1 * 2 * 1 * 5, 405), new[] { 1, 2, 1, 5 });
            var flow1D = new Tensor<double>(MakeRandomDoubles(1 * 2 * 1 * 5, 406, -2.0, 2.0), new[] { 1, 2, 1, 5 });
            var fast1D = FlowWarpHelper.Warp(engine, img1D, flow1D);
            Tensor<double> ref1D;
            using (new GradientTape<double>())
            {
                ref1D = FlowWarpHelper.Warp(engine, img1D, flow1D);
            }

            AssertClose(ref1D.AsSpan(), fast1D.AsSpan(), 1e-12);
        }
        finally
        {
            AiDotNetEngine.Current = previous;
        }
    }

    [Fact]
    public void GraphTensorHelper_MatchesTapeFallback()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            var edges = new List<(int Source, int Target)>();
            var rng = new Random(501);
            for (int i = 0; i < 120; i++)
            {
                edges.Add((rng.Next(0, 50), rng.Next(0, 50)));
            }

            var eiFastD = GraphTensorHelper.EdgeIndex<double>(edges);
            var eiFastF = GraphTensorHelper.EdgeIndex<float>(edges);
            Tensor<double> eiRefD;
            Tensor<float> eiRefF;
            using (new GradientTape<double>())
            {
                eiRefD = GraphTensorHelper.EdgeIndex<double>(edges);
            }

            using (new GradientTape<float>())
            {
                eiRefF = GraphTensorHelper.EdgeIndex<float>(edges);
            }

            AssertClose(eiRefD.AsSpan(), eiFastD.AsSpan(), 0.0);
            AssertClose(eiRefF.AsSpan(), eiFastF.AsSpan(), 0.0f);

            var roundedFastD = GraphTensorHelper.EdgeIndexToInt32(eiFastD);
            int[] roundedRefD;
            using (new GradientTape<double>())
            {
                roundedRefD = GraphTensorHelper.EdgeIndexToInt32(eiFastD);
            }

            Assert.Equal(roundedRefD, roundedFastD);

            // OneHot & OneHotPadded (pad and truncate)
            var cls = new int[23];
            for (int i = 0; i < cls.Length; i++) cls[i] = rng.Next(0, 7);

            var ohFast = GraphTensorHelper.OneHot<double>(cls, 7);
            var ohPadFast = GraphTensorHelper.OneHotPadded<double>(cls, 30, 7);
            var ohTruncFast = GraphTensorHelper.OneHotPadded<double>(cls, 15, 7);
            Tensor<double> ohRef;
            Tensor<double> ohPadRef;
            Tensor<double> ohTruncRef;
            using (new GradientTape<double>())
            {
                ohRef = GraphTensorHelper.OneHot<double>(cls, 7);
                ohPadRef = GraphTensorHelper.OneHotPadded<double>(cls, 30, 7);
                ohTruncRef = GraphTensorHelper.OneHotPadded<double>(cls, 15, 7);
            }

            AssertClose(ohRef.AsSpan(), ohFast.AsSpan(), 0.0);
            AssertClose(ohPadRef.AsSpan(), ohPadFast.AsSpan(), 0.0);
            AssertClose(ohTruncRef.AsSpan(), ohTruncFast.AsSpan(), 0.0);

            // IndexPut mutation diagnostic & parity
            var baseT1 = new Tensor<double>(new[] { 8, 8 });
            var baseT2 = new Tensor<double>(new[] { 8, 8 });
            var idx = new[] { new[] { 0, 2, 7, 3 }, new[] { 1, 4, 0, 6 } };
            var putFast = GraphTensorHelper.IndexPut(baseT1, idx, 3.5);
            Tensor<double> putRef;
            using (new GradientTape<double>())
            {
                putRef = GraphTensorHelper.IndexPut(baseT2, idx, 3.5);
            }

            _output.WriteLine($"DIAG|IndexPutSameRef|{ReferenceEquals(putRef, baseT2)}|OrigMutated|{baseT2.AsSpan()[1] != 0.0}");
            AssertClose(putRef.AsSpan(), putFast.AsSpan(), 0.0);
        }
        finally
        {
            AiDotNetEngine.Current = previous;
        }
    }

    [Fact]
    public void SSMQuantizationHelper_MatchesTapeFallback()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            var layerFastD = new MambaBlock<double>(4, 32, 8);
            var layerRefD = new MambaBlock<double>(4, 32, 8);
            var weightsD = new Vector<double>(MakeRandomDoubles((int)layerFastD.ParameterCount, 601, -2.0, 2.0));
            layerFastD.SetParameters(weightsD.Clone());
            layerRefD.SetParameters(weightsD.Clone());

            double errFastD = SSMQuantizationHelper<double>.ComputeQuantizationError(layerFastD, 8);
            double errRefD;
            using (new GradientTape<double>())
            {
                errRefD = SSMQuantizationHelper<double>.ComputeQuantizationError(layerRefD, 8);
            }

            Assert.True(Math.Abs(errRefD - errFastD) < 1e-12, $"errRef={errRefD:G17}, errFast={errFastD:G17}");

            var cfg = new QuantizationConfiguration { TargetBitWidth = 8 };
            SSMQuantizationHelper<double>.QuantizeSSMLayer(layerFastD, cfg, protectDParameter: false);
            using (new GradientTape<double>())
            {
                SSMQuantizationHelper<double>.QuantizeSSMLayer(layerRefD, cfg, protectDParameter: false);
            }

            AssertClose(layerRefD.GetParameters().AsSpan(), layerFastD.GetParameters().AsSpan(), 1e-12);

            // Float
            var layerFastF = new MambaBlock<float>(4, 32, 8);
            var layerRefF = new MambaBlock<float>(4, 32, 8);
            var weightsF = new Vector<float>(MakeRandomFloats((int)layerFastF.ParameterCount, 602, -2.0f, 2.0f));
            layerFastF.SetParameters(weightsF.Clone());
            layerRefF.SetParameters(weightsF.Clone());

            float errFastF = SSMQuantizationHelper<float>.ComputeQuantizationError(layerFastF, 4);
            float errRefF;
            using (new GradientTape<float>())
            {
                errRefF = SSMQuantizationHelper<float>.ComputeQuantizationError(layerRefF, 4);
            }

            Assert.True(Math.Abs(errRefF - errFastF) < 1e-6f, $"errRef={errRefF:G9}, errFast={errFastF:G9}");

            var cfg4 = new QuantizationConfiguration { TargetBitWidth = 4 };
            SSMQuantizationHelper<float>.QuantizeSSMLayer(layerFastF, cfg4, protectDParameter: false);
            using (new GradientTape<float>())
            {
                SSMQuantizationHelper<float>.QuantizeSSMLayer(layerRefF, cfg4, protectDParameter: false);
            }

            AssertClose(layerRefF.GetParameters().AsSpan(), layerFastF.GetParameters().AsSpan(), 1e-6f);
        }
        finally
        {
            AiDotNetEngine.Current = previous;
        }
    }

    [Fact]
    public void Wave17_Benchmark()
    {
        var previous = AiDotNetEngine.Current;
        var engine = new CpuEngine();
        AiDotNetEngine.Current = engine;
        try
        {
            // 1. RankTestOps
            var rtData = new double[256 * 32];
            var rng = new Random(1001);
            for (int i = 0; i < rtData.Length; i++) rtData[i] = rng.Next(-50, 51) * 0.25;
            var rtX = new Tensor<double>(rtData, new[] { 256, 32 });

            // 2. DistillationPairOps
            var dpA = new Tensor<double>(MakeRandomDoubles(32 * 512, 2001), new[] { 32, 512 });
            var dpB = new Tensor<double>(MakeRandomDoubles(32 * 512, 2002), new[] { 32, 512 });
            var dpW = new Tensor<double>(MakeRandomDoubles(32 * 32, 2003, -1.0, 1.0), new[] { 32, 32 });

            // 3. PrivilegedDistillationOps
            var pdLogits = new Tensor<double>(MakeRandomDoubles(128 * 256, 3001), new[] { 128, 256 });
            var pdTargets = new Tensor<double>(MakeRandomDoubles(128 * 256, 3002, 0.0, 1.0), new[] { 128, 256 });
            var pdQ = new Tensor<double>(MakeRandomDoubles(128 * 256, 3003), new[] { 128, 256 });
            var pdPerRow = new Tensor<double>(MakeRandomDoubles(4096, 3004), new[] { 4096 });

            // 4. FlowWarpHelper
            var fwImg = new Tensor<float>(MakeRandomFloats(2 * 16 * 64 * 64, 4001), new[] { 2, 16, 64, 64 });
            var fwFlow = new Tensor<float>(MakeRandomFloats(2 * 2 * 64 * 64, 4002, -5.0f, 5.0f), new[] { 2, 2, 64, 64 });

            // 5. GraphTensorHelper
            var gtEdges = new List<(int Source, int Target)>(8192);
            for (int i = 0; i < 8192; i++) gtEdges.Add((rng.Next(0, 1024), rng.Next(0, 1024)));
            var gtEdgeTensor = GraphTensorHelper.EdgeIndex<double>(gtEdges);
            var gtCls = new int[2048];
            for (int i = 0; i < gtCls.Length; i++) gtCls[i] = rng.Next(0, 64);

            // 6. SSMQuantizationHelper
            var ssmLayerD = new MambaBlock<double>(4, 128, 16);
            int ssmCount = (int)ssmLayerD.ParameterCount;
            ssmLayerD.SetParameters(new Vector<double>(MakeRandomDoubles(ssmCount, 6001, -2.0, 2.0)));
            var ssmLayerF = new MambaBlock<float>(4, 128, 16);
            var ssmWeightsF = new Vector<float>(MakeRandomFloats(ssmCount, 6002, -2.0f, 2.0f));
            ssmLayerF.SetParameters(ssmWeightsF.Clone());
            var ssmCfg = new QuantizationConfiguration { TargetBitWidth = 8 };

            var benchmarks = new (string Name, Action Work)[]
            {
                ("RT.AverageRanksWithTies (256x32, f64)", () => RankTestOps.AverageRanksWithTies(rtX, out _)),
                ("DP.DistanceBlock L2 (32x512)", () => DistillationPairOps.DistanceBlock(dpA, dpB, false)),
                ("DP.DistanceBlock L1 (32x512)", () => DistillationPairOps.DistanceBlock(dpA, dpB, true)),
                ("DP.WeightedDifferences L2 (32x512)", () => DistillationPairOps.WeightedDifferences(dpA, dpB, dpW, false)),
                ("DP.WeightedDifferences L1 (32x512)", () => DistillationPairOps.WeightedDifferences(dpA, dpB, dpW, true)),
                ("PD.SoftmaxCEPerRow (128x256, f64)", () => PrivilegedDistillationOps<double>.SoftmaxCrossEntropyPerRow(pdLogits, pdTargets)),
                ("PD.KlPerRow (128x256, f64)", () => PrivilegedDistillationOps<double>.KlPerRow(pdLogits, pdQ, 2.0)),
                ("PD.Mean (4096, f64)", () => PrivilegedDistillationOps<double>.Mean(pdPerRow)),
                ("FW.Warp (2x16x64x64, f32)", () => FlowWarpHelper.Warp(engine, fwImg, fwFlow)),
                ("GT.EdgeIndex (8192, f64)", () => GraphTensorHelper.EdgeIndex<double>(gtEdges)),
                ("GT.EdgeIndexToInt32 (8192, f64)", () => GraphTensorHelper.EdgeIndexToInt32(gtEdgeTensor)),
                ("GT.OneHot (2048, d=64, f64)", () => GraphTensorHelper.OneHot<double>(gtCls, 64)),
                ("GT.OneHotPadded (2048->4096, d=64)", () => GraphTensorHelper.OneHotPadded<double>(gtCls, 4096, 64)),
                ($"SSM.ComputeQuantError ({ssmCount}, f64)", () => SSMQuantizationHelper<double>.ComputeQuantizationError(ssmLayerD, 8)),
                ($"SSM.ComputeQuantError ({ssmCount}, f32)", () => SSMQuantizationHelper<float>.ComputeQuantizationError(ssmLayerF, 8)),
                ($"SSM.QuantizeSSMLayer ({ssmCount}, f32)", () => SSMQuantizationHelper<float>.QuantizeSSMLayer(ssmLayerF, ssmCfg, false)),
            };

            foreach (var (name, work) in benchmarks)
            {
                var (ms, bytes) = Measure(work);
                _output.WriteLine($"BENCH|{name}|{ms:F4}|{bytes}");
            }
        }
        finally
        {
            AiDotNetEngine.Current = previous;
        }
    }
}
#endif
