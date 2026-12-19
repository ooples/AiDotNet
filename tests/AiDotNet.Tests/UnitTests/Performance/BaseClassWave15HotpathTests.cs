// These measure per-call allocations with GC.GetAllocatedBytesForCurrentThread, which .NET Framework 4.7.1 lacks.
#if NETCOREAPP3_0_OR_GREATER
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Linq;
using AiDotNet.ComputerVision.Segmentation.Common;
using AiDotNet.Interfaces;
using AiDotNet.Preprocessing.FeatureSelection.Helpers;
using AiDotNet.Regression;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNetTests.UnitTests.Performance;

public class BaseClassWave15HotpathTests
{
    private readonly ITestOutputHelper _output;

    public BaseClassWave15HotpathTests(ITestOutputHelper output)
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

    private static int[] MakeRandomInts(int count, int seed, int minInclusive, int maxExclusive)
    {
        var rng = new Random(seed);
        var arr = new int[count];
        for (int i = 0; i < count; i++)
        {
            arr[i] = rng.Next(minInclusive, maxExclusive);
        }

        return arr;
    }

    private static Matrix<double> MakeRandomMatrixDouble(int rows, int cols, int seed, double min = -5.0, double max = 5.0)
    {
        var m = new Matrix<double>(rows, cols);
        MakeRandomDoubles(rows * cols, seed, min, max).AsSpan().CopyTo(m.AsWritableSpan());
        return m;
    }

    private static Matrix<float> MakeRandomMatrixFloat(int rows, int cols, int seed, float min = -5.0f, float max = 5.0f)
    {
        var m = new Matrix<float>(rows, cols);
        MakeRandomFloats(rows * cols, seed, min, max).AsSpan().CopyTo(m.AsWritableSpan());
        return m;
    }

    private static void AssertClose(double[] expected, double[] actual, double tol = 1e-10)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
        {
            if (double.IsInfinity(expected[i]) || double.IsInfinity(actual[i]))
            {
                // Any infinity must match exactly; a finite/infinite or +inf/-inf mismatch fails.
                Assert.Equal(expected[i], actual[i]);
                continue;
            }

            if (double.MaxValue == expected[i] && double.MaxValue == actual[i])
            {
                continue;
            }

            double diff = Math.Abs(expected[i] - actual[i]);
            double scale = Math.Max(1.0, Math.Max(Math.Abs(expected[i]), Math.Abs(actual[i])));
            Assert.True(diff <= tol * scale, $"Index {i}: expected {expected[i]}, actual {actual[i]}, diff {diff}");
        }
    }

    private static void AssertClose(float[] expected, float[] actual, float tol = 1e-4f)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
        {
            if (float.IsInfinity(expected[i]) || float.IsInfinity(actual[i]))
            {
                // Any infinity must match exactly; a finite/infinite or +inf/-inf mismatch fails.
                Assert.Equal(expected[i], actual[i]);
                continue;
            }

            if (float.MaxValue == expected[i] && float.MaxValue == actual[i])
            {
                continue;
            }

            float diff = Math.Abs(expected[i] - actual[i]);
            float scale = Math.Max(1.0f, Math.Max(Math.Abs(expected[i]), Math.Abs(actual[i])));
            Assert.True(diff <= tol * scale, $"Index {i}: expected {expected[i]}, actual {actual[i]}, diff {diff}");
        }
    }

    private static void AssertPanopticEqual(PanopticSegmentationResult<double> expected, PanopticSegmentationResult<double> actual)
    {
        Assert.Equal(expected.SemanticMap.ToArray(), actual.SemanticMap.ToArray());
        Assert.Equal(expected.InstanceMap.ToArray(), actual.InstanceMap.ToArray());
        Assert.Equal(expected.PanopticMap.ToArray(), actual.PanopticMap.ToArray());
        Assert.Equal(expected.Segments.Count, actual.Segments.Count);
        for (int i = 0; i < expected.Segments.Count; i++)
        {
            Assert.Equal(expected.Segments[i].SegmentId, actual.Segments[i].SegmentId);
            Assert.Equal(expected.Segments[i].ClassId, actual.Segments[i].ClassId);
            Assert.Equal(expected.Segments[i].IsThing, actual.Segments[i].IsThing);
            Assert.Equal(expected.Segments[i].Area, actual.Segments[i].Area);
            Assert.True(Math.Abs(expected.Segments[i].Confidence - actual.Segments[i].Confidence) <= 1e-12);
            Assert.Equal(expected.Segments[i].Mask.ToArray(), actual.Segments[i].Mask.ToArray());
        }
    }

    private static void AssertPanopticEqual(PanopticSegmentationResult<float> expected, PanopticSegmentationResult<float> actual)
    {
        Assert.Equal(expected.SemanticMap.ToArray(), actual.SemanticMap.ToArray());
        Assert.Equal(expected.InstanceMap.ToArray(), actual.InstanceMap.ToArray());
        Assert.Equal(expected.PanopticMap.ToArray(), actual.PanopticMap.ToArray());
        Assert.Equal(expected.Segments.Count, actual.Segments.Count);
        for (int i = 0; i < expected.Segments.Count; i++)
        {
            Assert.Equal(expected.Segments[i].SegmentId, actual.Segments[i].SegmentId);
            Assert.Equal(expected.Segments[i].ClassId, actual.Segments[i].ClassId);
            Assert.Equal(expected.Segments[i].IsThing, actual.Segments[i].IsThing);
            Assert.Equal(expected.Segments[i].Area, actual.Segments[i].Area);
            Assert.True(Math.Abs(expected.Segments[i].Confidence - actual.Segments[i].Confidence) <= 1e-6);
            Assert.Equal(expected.Segments[i].Mask.ToArray(), actual.Segments[i].Mask.ToArray());
        }
    }

    [Fact]
    public void MaskClassificationOps_Parity_DoubleAndFloat()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            // SemanticLogScores & NormalizeAxis & MeanOverMask & DescendingOrder & BoolTable
            int b = 2, n = 12, k = 5, h = 6, w = 8, hw = h * w;
            var clsD = new Tensor<double>(MakeRandomDoubles(b * n * k, 11, 0.01, 1.0), new[] { b, n, k });
            var mskD = new Tensor<double>(MakeRandomDoubles(b * n * hw, 12, 0.0, 1.0), new[] { b, n, hw });
            var normInD = new Tensor<double>(MakeRandomDoubles(24 * 16, 13, -3.0, 3.0), new[] { 4, 6, 16 });
            normInD.AsWritableSpan().Slice(0, 16).Clear();
            var valsD = new Tensor<double>(MakeRandomDoubles(n * hw, 14, 0.0, 1.0), new[] { n, hw });
            var binArrD = MakeRandomInts(n * hw, 15, 0, 2).Select(v => (double)v).ToArray();
            for (int j = 0; j < hw; j++) binArrD[j] = 0.0; // empty row
            var binD = new Tensor<double>(binArrD, new[] { n, hw });
            var cntArr = new int[n];
            for (int i = 0; i < n; i++)
                for (int j = 0; j < hw; j++)
                    cntArr[i] += (int)binArrD[i * hw + j];
            var cnt = new Tensor<int>(cntArr, new[] { n });
            var tieScoresD = new Tensor<double>(new[] { 0.5, 0.9, 0.5, 0.1, 0.9, 0.5, -0.2, 0.0 }, new[] { 8 });
            var flags = new[] { false, true, false, true, true };

            Tensor<double> expSem, expNorm0, expNorm1, expNorm2, expMean, expBool;
            int[] expOrder;
            using (new GradientTape<double>())
            {
                expSem = MaskClassificationOps.SemanticLogScores(clsD, mskD, h, w);
                expNorm0 = MaskClassificationOps.NormalizeAxis(normInD, 0);
                expNorm1 = MaskClassificationOps.NormalizeAxis(normInD, 1);
                expNorm2 = MaskClassificationOps.NormalizeAxis(normInD, 2);
                expMean = MaskClassificationOps.MeanOverMask(valsD, binD, cnt);
                expOrder = MaskClassificationOps.DescendingOrder(tieScoresD);
                expBool = MaskClassificationOps.BoolTable<double>(flags);
            }

            AssertClose(expSem.ToArray(), MaskClassificationOps.SemanticLogScores(clsD, mskD, h, w).ToArray(), 1e-10);
            AssertClose(expNorm0.ToArray(), MaskClassificationOps.NormalizeAxis(normInD, 0).ToArray(), 1e-10);
            AssertClose(expNorm1.ToArray(), MaskClassificationOps.NormalizeAxis(normInD, 1).ToArray(), 1e-10);
            AssertClose(expNorm2.ToArray(), MaskClassificationOps.NormalizeAxis(normInD, 2).ToArray(), 1e-10);
            AssertClose(expMean.ToArray(), MaskClassificationOps.MeanOverMask(valsD, binD, cnt).ToArray(), 1e-12);
            Assert.Equal(expOrder, MaskClassificationOps.DescendingOrder(tieScoresD));
            Assert.Equal(expBool.ToArray(), MaskClassificationOps.BoolTable<double>(flags).ToArray());
            Assert.Throws<ArgumentException>(() => MaskClassificationOps.DescendingOrder(new Tensor<double>(new[] { 1.0, double.NaN, 2.0 }, new[] { 3 })));
            Assert.Throws<ArgumentException>(() => MaskClassificationOps.DescendingOrder(new Tensor<float>(new[] { 1.0f, float.NaN, 2.0f }, new[] { 3 })));
            Assert.Empty(MaskClassificationOps.DescendingOrder(new Tensor<double>(Array.Empty<double>(), new[] { 0 })));

            // Panoptic merges (double)
            var kpClsD = new Tensor<double>(MakeRandomDoubles(n * (k + 1), 16, 0.0, 1.0), new[] { n, k + 1 });
            var kpMskD = new Tensor<double>(MakeRandomDoubles(n * h * w, 17, 0.0, 1.0), new[] { n, h, w });
            var kmaxSettings = new KMaXPanopticSettings(0.3, 0.25, 0.4, 0.2, 0.7, 0.3);
            var semLab = new Tensor<int>(MakeRandomInts(hw, 18, 0, k), new[] { hw });
            var semProbD = new Tensor<double>(MakeRandomDoubles(k * hw, 19, 0.05, 1.0), new[] { k, hw });
            int mInst = 8;
            var instMasks = new Tensor<int>(MakeRandomInts(mInst * hw, 20, 0, 2), new[] { mInst, hw });
            var instClasses = new[] { 1, 3, 4, 1, 3, 4, 1, 3 };
            var instScoresD = new Tensor<double>(MakeRandomDoubles(mInst, 21, 0.2, 0.99), new[] { mInst });
            var fpnSettings = new PanopticFpnSettings(0.4, 0.6, 2.0);

            PanopticSegmentationResult<double> expKmaxD, expM2fD, expFpnD;
            using (new GradientTape<double>())
            {
                expKmaxD = MaskClassificationOps.MergeKMaX(kpClsD, kpMskD, flags, kmaxSettings);
                expM2fD = MaskClassificationOps.MergeMask2Former(kpClsD, kpMskD, flags, 0.35, 0.2);
                expFpnD = MaskClassificationOps.MergePanopticFpn(semLab, semProbD, instMasks, instClasses, instScoresD, flags, h, w, fpnSettings, 1.0);
            }

            AssertPanopticEqual(expKmaxD, MaskClassificationOps.MergeKMaX(kpClsD, kpMskD, flags, kmaxSettings));
            AssertPanopticEqual(expM2fD, MaskClassificationOps.MergeMask2Former(kpClsD, kpMskD, flags, 0.35, 0.2));
            AssertPanopticEqual(expFpnD, MaskClassificationOps.MergePanopticFpn(semLab, semProbD, instMasks, instClasses, instScoresD, flags, h, w, fpnSettings, 1.0));

            // Float parity
            var kpClsF = kpClsD.Cast<float>();
            var kpMskF = kpMskD.Cast<float>();
            var semProbF = semProbD.Cast<float>();
            var instScoresF = instScoresD.Cast<float>();
            var normInF = normInD.Cast<float>();
            var clsF = clsD.Cast<float>();
            var mskF = mskD.Cast<float>();

            PanopticSegmentationResult<float> expKmaxF, expM2fF, expFpnF;
            Tensor<float> expNormF, expSemF;
            using (new GradientTape<float>())
            {
                expKmaxF = MaskClassificationOps.MergeKMaX(kpClsF, kpMskF, flags, kmaxSettings);
                expM2fF = MaskClassificationOps.MergeMask2Former(kpClsF, kpMskF, flags, 0.35, 0.2);
                expFpnF = MaskClassificationOps.MergePanopticFpn(semLab, semProbF, instMasks, instClasses, instScoresF, flags, h, w, fpnSettings, 1.0);
                expNormF = MaskClassificationOps.NormalizeAxis(normInF, 2);
                expSemF = MaskClassificationOps.SemanticLogScores(clsF, mskF, h, w);
            }

            AssertPanopticEqual(expKmaxF, MaskClassificationOps.MergeKMaX(kpClsF, kpMskF, flags, kmaxSettings));
            AssertPanopticEqual(expM2fF, MaskClassificationOps.MergeMask2Former(kpClsF, kpMskF, flags, 0.35, 0.2));
            AssertPanopticEqual(expFpnF, MaskClassificationOps.MergePanopticFpn(semLab, semProbF, instMasks, instClasses, instScoresF, flags, h, w, fpnSettings, 1.0));
            AssertClose(expNormF.ToArray(), MaskClassificationOps.NormalizeAxis(normInF, 2).ToArray(), 1e-4f);
            AssertClose(expSemF.ToArray(), MaskClassificationOps.SemanticLogScores(clsF, mskF, h, w).ToArray(), 1e-4f);

            // A NaN mask probability (below-threshold comparison is false for NaN) must be rejected by
            // both the engine path and the direct path, not silently dropped by the direct one.
            var nanMskD = new Tensor<double>(kpMskD.ToArray(), new[] { n, h, w });
            nanMskD.AsWritableSpan()[3 * hw + 5] = double.NaN;
            var nanMskF = nanMskD.Cast<float>();
            using (new GradientTape<double>())
            {
                Assert.Throws<ArgumentException>(() => MaskClassificationOps.MergeKMaX(kpClsD, nanMskD, flags, kmaxSettings));
            }

            Assert.Throws<ArgumentException>(() => MaskClassificationOps.MergeKMaX(kpClsD, nanMskD, flags, kmaxSettings));
            using (new GradientTape<float>())
            {
                Assert.Throws<ArgumentException>(() => MaskClassificationOps.MergeKMaX(kpClsF, nanMskF, flags, kmaxSettings));
            }

            Assert.Throws<ArgumentException>(() => MaskClassificationOps.MergeKMaX(kpClsF, nanMskF, flags, kmaxSettings));
        }
        finally
        {
            AiDotNetEngine.Current = previous;
        }
    }

    [Fact]
    public void SurvivalNetworkOps_Parity_DoubleAndFloat()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            var xD = MakeRandomMatrixDouble(40, 12, 101);
            for (int i = 0; i < 40; i++) xD[i, 3] = 7.0; // constant column
            var indices = new[] { 0, 5, 12, 3, 39, 5 };
            var wD = MakeRandomMatrixDouble(12, 8, 102);
            var bD = new Vector<double>(MakeRandomDoubles(8, 103));
            var inpD = new Tensor<double>(MakeRandomDoubles(10 * 12, 104), new[] { 10, 12 });

            Matrix<double> expU;
            Tensor<double> expDrop, expStdRows, expBRow, expBCol, expLin;
            Vector<double> expMean, expStd, expImp;
            (int C, int D) expConcHi, expConcLo;
            var timesD = new Vector<double>(MakeRandomDoubles(50, 105, 0.0, 20.0).Select(v => Math.Round(v, 0)).ToArray());
            var eventsD = new Vector<double>(MakeRandomInts(50, 106, 0, 2).Select(v => (double)v).ToArray());
            var scoresD = new Vector<double>(MakeRandomDoubles(50, 107, -2.0, 2.0).Select(v => Math.Round(v, 1)).ToArray());

            using (new GradientTape<double>())
            {
                expU = SurvivalNetworkOps.UniformWeights<double>(new Random(77), 16, 10, 0.5);
                expDrop = SurvivalNetworkOps.DropoutMask<double>(new Random(88), 16, 10, 0.3, 1.0 / 0.7);
                (expMean, expStd) = SurvivalNetworkOps.ColumnMeanAndStd(xD);
                expStdRows = SurvivalNetworkOps.StandardizedRows(xD, indices, 10, expMean.GetSubVector(0, 10), expStd.GetSubVector(0, 10));
                expBRow = SurvivalNetworkOps.BroadcastRow(bD, 7);
                expBCol = SurvivalNetworkOps.BroadcastColumn(bD, 5);
                expLin = SurvivalNetworkOps.Linear(inpD, 10, wD, bD);
                expImp = SurvivalNetworkOps.FirstLayerImportances(wD, 10);
                expConcHi = SurvivalNetworkOps.ConcordanceCounts(timesD, eventsD, scoresD, true);
                expConcLo = SurvivalNetworkOps.ConcordanceCounts(timesD, eventsD, scoresD, false);
            }

            AssertClose(expU.AsSpan().ToArray(), SurvivalNetworkOps.UniformWeights<double>(new Random(77), 16, 10, 0.5).AsSpan().ToArray(), 1e-12);
            AssertClose(expDrop.ToArray(), SurvivalNetworkOps.DropoutMask<double>(new Random(88), 16, 10, 0.3, 1.0 / 0.7).ToArray(), 1e-12);
            var (actMean, actStd) = SurvivalNetworkOps.ColumnMeanAndStd(xD);
            AssertClose(expMean.AsSpan().ToArray(), actMean.AsSpan().ToArray(), 1e-10);
            AssertClose(expStd.AsSpan().ToArray(), actStd.AsSpan().ToArray(), 1e-10);
            AssertClose(expStdRows.ToArray(), SurvivalNetworkOps.StandardizedRows(xD, indices, 10, expMean.GetSubVector(0, 10), expStd.GetSubVector(0, 10)).ToArray(), 1e-10);
            AssertClose(expBRow.ToArray(), SurvivalNetworkOps.BroadcastRow(bD, 7).ToArray(), 1e-12);
            AssertClose(expBCol.ToArray(), SurvivalNetworkOps.BroadcastColumn(bD, 5).ToArray(), 1e-12);
            AssertClose(expLin.ToArray(), SurvivalNetworkOps.Linear(inpD, 10, wD, bD).ToArray(), 1e-10);
            AssertClose(expImp.AsSpan().ToArray(), SurvivalNetworkOps.FirstLayerImportances(wD, 10).AsSpan().ToArray(), 1e-10);
            Assert.Equal(expConcHi, SurvivalNetworkOps.ConcordanceCounts(timesD, eventsD, scoresD, true));
            Assert.Equal(expConcLo, SurvivalNetworkOps.ConcordanceCounts(timesD, eventsD, scoresD, false));

            // AdamStep (matrix with L2 & without L2, vector with L2)
            var p1 = MakeRandomMatrixDouble(16, 8, 110);
            var g1 = MakeRandomMatrixDouble(16, 8, 111);
            var m1 = MakeRandomMatrixDouble(16, 8, 112, -0.1, 0.1);
            var v1 = MakeRandomMatrixDouble(16, 8, 113, 0.0, 0.5);
            var p2 = p1.Clone(); var m2 = m1.Clone(); var v2 = v1.Clone();
            var coeffD = new SurvivalNetworkOps.AdamCoefficients<double>(0.001, 0.01, 5);
            using (new GradientTape<double>())
            {
                SurvivalNetworkOps.AdamStep(p1, g1, m1, v1, coeffD, true);
            }
            SurvivalNetworkOps.AdamStep(p2, g1, m2, v2, coeffD, true);
            AssertClose(p1.AsSpan().ToArray(), p2.AsSpan().ToArray(), 1e-12);
            AssertClose(m1.AsSpan().ToArray(), m2.AsSpan().ToArray(), 1e-12);
            AssertClose(v1.AsSpan().ToArray(), v2.AsSpan().ToArray(), 1e-12);

            var bv1 = new Vector<double>(MakeRandomDoubles(16, 114));
            var bg1 = new Vector<double>(MakeRandomDoubles(16, 115));
            var bm1 = new Vector<double>(MakeRandomDoubles(16, 116, -0.1, 0.1));
            var bvv1 = new Vector<double>(MakeRandomDoubles(16, 117, 0.0, 0.5));
            var bv2 = bv1.Clone(); var bm2 = bm1.Clone(); var bvv2 = bvv1.Clone();
            using (new GradientTape<double>())
            {
                SurvivalNetworkOps.AdamStep(bv1, bg1, bm1, bvv1, coeffD, false);
            }
            SurvivalNetworkOps.AdamStep(bv2, bg1, bm2, bvv2, coeffD, false);
            AssertClose(bv1.AsSpan().ToArray(), bv2.AsSpan().ToArray(), 1e-12);

            // Float parity
            var pf1 = MakeRandomMatrixFloat(16, 8, 120);
            var gf1 = MakeRandomMatrixFloat(16, 8, 121);
            var mf1 = MakeRandomMatrixFloat(16, 8, 122, -0.1f, 0.1f);
            var vf1 = MakeRandomMatrixFloat(16, 8, 123, 0.0f, 0.5f);
            var pf2 = pf1.Clone(); var mf2 = mf1.Clone(); var vf2 = vf1.Clone();
            var coeffF = new SurvivalNetworkOps.AdamCoefficients<float>(0.001, 0.01, 5);
            using (new GradientTape<float>())
            {
                SurvivalNetworkOps.AdamStep(pf1, gf1, mf1, vf1, coeffF, true);
            }
            SurvivalNetworkOps.AdamStep(pf2, gf1, mf2, vf2, coeffF, true);
            AssertClose(pf1.AsSpan().ToArray(), pf2.AsSpan().ToArray(), 1e-5f);

            var tf = new Vector<float>(timesD.AsSpan().ToArray().Select(v => (float)v).ToArray());
            var ef = new Vector<float>(eventsD.AsSpan().ToArray().Select(v => (float)v).ToArray());
            var sf = new Vector<float>(scoresD.AsSpan().ToArray().Select(v => (float)v).ToArray());
            (int, int) expConcF;
            using (new GradientTape<float>())
            {
                expConcF = SurvivalNetworkOps.ConcordanceCounts(tf, ef, sf, true);
            }
            Assert.Equal(expConcF, SurvivalNetworkOps.ConcordanceCounts(tf, ef, sf, true));

            // Ten copies of 0.1f: the float sum is off by an ulp, which must not become a tiny deviation
            // that standardizes the constant column to about -1. Both paths store mean 0.1f, std 1.
            var constF = new Matrix<float>(10, 2);
            for (int i = 0; i < 10; i++) { constF[i, 0] = 0.1f; constF[i, 1] = i; }
            Vector<float> cMeanRef, cStdRef;
            using (new GradientTape<float>())
            {
                (cMeanRef, cStdRef) = SurvivalNetworkOps.ColumnMeanAndStd(constF);
            }
            var (cMean, cStd) = SurvivalNetworkOps.ColumnMeanAndStd(constF);
            foreach (var (m, s) in new[] { (cMeanRef, cStdRef), (cMean, cStd) })
            {
                Assert.Equal(0.1f, m[0]);
                Assert.Equal(1.0f, s[0]);
            }
            var standardized = SurvivalNetworkOps.StandardizedRows(constF, new[] { 0, 9 }, 2, cMean, cStd);
            Assert.Equal(0.0f, standardized.AsSpan()[0]);
            Assert.Equal(0.0f, standardized.AsSpan()[2]);
        }
        finally
        {
            AiDotNetEngine.Current = previous;
        }
    }

    [Fact]
    public void ParetoOps_Parity_DoubleAndFloat()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            int m = 32, p = 24;
            var gainD = new Tensor<double>(MakeRandomDoubles(m, 201, 0.0, 1.0).Select(v => Math.Round(v, 2)).ToArray(), new[] { m });
            var costD = new Tensor<double>(MakeRandomDoubles(m, 202, 0.0, 10.0).Select(v => Math.Round(v, 0)).ToArray(), new[] { m });
            var aD = new Tensor<double>(MakeRandomInts(p, 203, 0, 2).Select(v => (double)v).ToArray(), new[] { p });
            var bD = new Tensor<double>(MakeRandomInts(p, 204, 0, 2).Select(v => (double)v).ToArray(), new[] { p });
            var drawsD = new Tensor<double>(MakeRandomDoubles(p, 205, 0.0, 1.0), new[] { p });

            Tensor<double> expDom, expRank, expCrowd, expOnePt, expUnif, expFlip, expMin, expMax;
            List<int[]> expFronts;
            using (new GradientTape<double>())
            {
                expDom = ParetoOps.Dominance(gainD, costD);
                expFronts = ParetoOps.Fronts(expDom, out expRank);
                expCrowd = ParetoOps.CrowdingDistance(expFronts, gainD, costD);
                expOnePt = ParetoOps.OnePointCrossover(aD, bD, 11);
                expUnif = ParetoOps.UniformCrossover(aD, bD, drawsD);
                expFlip = ParetoOps.BitFlip(aD, drawsD, 0.25);
                expMin = ParetoOps.Min(gainD);
                expMax = ParetoOps.Max(gainD);
            }

            var actDom = ParetoOps.Dominance(gainD, costD);
            Assert.Equal(expDom.ToArray(), actDom.ToArray());
            var actFronts = ParetoOps.Fronts(actDom, out var actRank);
            Assert.Equal(expFronts.Count, actFronts.Count);
            for (int i = 0; i < expFronts.Count; i++) Assert.Equal(expFronts[i], actFronts[i]);
            Assert.Equal(expRank.ToArray(), actRank.ToArray());
            AssertClose(expCrowd.ToArray(), ParetoOps.CrowdingDistance(actFronts, gainD, costD).ToArray(), 1e-10);
            Assert.Equal(expOnePt.ToArray(), ParetoOps.OnePointCrossover(aD, bD, 11).ToArray());
            Assert.Equal(expUnif.ToArray(), ParetoOps.UniformCrossover(aD, bD, drawsD).ToArray());
            Assert.Equal(expFlip.ToArray(), ParetoOps.BitFlip(aD, drawsD, 0.25).ToArray());
            AssertClose(expMin.ToArray(), ParetoOps.Min(gainD).ToArray(), 1e-12);
            AssertClose(expMax.ToArray(), ParetoOps.Max(gainD).ToArray(), 1e-12);

            // Float
            var gainF = gainD.Cast<float>();
            var costF = costD.Cast<float>();
            Tensor<float> expDomF, expRankF, expCrowdF;
            List<int[]> expFrontsF;
            using (new GradientTape<float>())
            {
                expDomF = ParetoOps.Dominance(gainF, costF);
                expFrontsF = ParetoOps.Fronts(expDomF, out expRankF);
                expCrowdF = ParetoOps.CrowdingDistance(expFrontsF, gainF, costF);
            }
            var actDomF = ParetoOps.Dominance(gainF, costF);
            Assert.Equal(expDomF.ToArray(), actDomF.ToArray());
            var actFrontsF = ParetoOps.Fronts(actDomF, out var actRankF);
            Assert.Equal(expRankF.ToArray(), actRankF.ToArray());
            AssertClose(expCrowdF.ToArray(), ParetoOps.CrowdingDistance(actFrontsF, gainF, costF).ToArray(), 1e-4f);
        }
        finally
        {
            AiDotNetEngine.Current = previous;
        }
    }

    [Fact]
    public void FastIcaOps_Parity_DoubleAndFloat()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            int n = 64, d = 6, k = 4;
            var centeredD = new Tensor<double>(MakeRandomDoubles(n * d, 301, -2.0, 2.0), new[] { n, d });
            var initD = new Tensor<double>(MakeRandomDoubles(d * k, 302, -1.0, 1.0), new[] { d, k });

            Tensor<double> expZ, expW, expU;
            using (new GradientTape<double>())
            {
                expZ = FastIcaOps.Whiten(centeredD, d, out expW);
                expU = FastIcaOps.Deflation(expZ, initD, 25, 1e-6);
            }

            var actZ = FastIcaOps.Whiten(centeredD, d, out var actW);
            AssertClose(expW.ToArray(), actW.ToArray(), 1e-9);
            AssertClose(expZ.ToArray(), actZ.ToArray(), 1e-9);
            var actU = FastIcaOps.Deflation(expZ, initD, 25, 1e-6);
            AssertClose(expU.ToArray(), actU.ToArray(), 1e-8);

            // Float
            var zF = expZ.Cast<float>();
            var initF = initD.Cast<float>();
            Tensor<float> expUF;
            using (new GradientTape<float>())
            {
                expUF = FastIcaOps.Deflation(zF, initF, 15, 1e-5);
            }
            AssertClose(expUF.ToArray(), FastIcaOps.Deflation(zF, initF, 15, 1e-5).ToArray(), 1e-3f);
        }
        finally
        {
            AiDotNetEngine.Current = previous;
        }
    }

    [Fact]
    public void SubsetRegressionOps_Parity_DoubleAndFloat()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            int n = 64, p = 12;
            var xD = new Tensor<double>(MakeRandomDoubles(n * p, 401), new[] { n, p });
            var yD = new Tensor<double>(MakeRandomDoubles(n, 402), new[] { n });
            var cols = new[] { 0, 4, 7, 11, 2 };
            var rows = new[] { 3, 10, 0, 63, 10, 22 };

            Tensor<double> expCols, expRows2, expRows1, expInt, expRidge, expPred, expFit, expR2;
            bool expValid;
            using (new GradientTape<double>())
            {
                expCols = SubsetRegressionOps.Columns(xD, cols);
                expRows2 = SubsetRegressionOps.Rows(xD, rows);
                expRows1 = SubsetRegressionOps.Rows(yD, rows);
                expInt = SubsetRegressionOps.WithIntercept(expCols);
                expRidge = SubsetRegressionOps.RidgeCoefficients(expInt, yD, 1e-4);
                expPred = SubsetRegressionOps.Predict(expInt, expRidge);
                expFit = SubsetRegressionOps.FitLinear(xD, yD);
                expR2 = SubsetRegressionOps.LinearRSquared(xD, yD, expFit);
                _ = SubsetRegressionOps.RSquared(yD, expPred, new Tensor<double>(new[] { 0.25 }, new[] { 1 }), out expValid);
            }

            Assert.Equal(expCols.ToArray(), SubsetRegressionOps.Columns(xD, cols).ToArray());
            Assert.Equal(expRows2.ToArray(), SubsetRegressionOps.Rows(xD, rows).ToArray());
            Assert.Equal(expRows1.ToArray(), SubsetRegressionOps.Rows(yD, rows).ToArray());
            Assert.Equal(expInt.ToArray(), SubsetRegressionOps.WithIntercept(expCols).ToArray());
            AssertClose(expRidge.ToArray(), SubsetRegressionOps.RidgeCoefficients(expInt, yD, 1e-4).ToArray(), 1e-9);
            AssertClose(expPred.ToArray(), SubsetRegressionOps.Predict(expInt, expRidge).ToArray(), 1e-9);
            AssertClose(expFit.ToArray(), SubsetRegressionOps.FitLinear(xD, yD).ToArray(), 1e-9);
            AssertClose(expR2.ToArray(), SubsetRegressionOps.LinearRSquared(xD, yD, expFit).ToArray(), 1e-9);
            _ = SubsetRegressionOps.RSquared(yD, expPred, new Tensor<double>(new[] { 0.25 }, new[] { 1 }), out bool actValid);
            Assert.Equal(expValid, actValid);

            // Constant target
            var constY = new Tensor<double>(Enumerable.Repeat(3.0, n).ToArray(), new[] { n });
            var constR2 = SubsetRegressionOps.RSquared(constY, constY, new Tensor<double>(new[] { 3.0 }, new[] { 1 }), out bool constValid);
            Assert.False(constValid);
            Assert.Equal(0.0, constR2[0]);

            // Float
            var xF = xD.Cast<float>();
            var yF = yD.Cast<float>();
            Tensor<float> expFitF, expR2F;
            using (new GradientTape<float>())
            {
                expFitF = SubsetRegressionOps.FitLinear(xF, yF);
                expR2F = SubsetRegressionOps.LinearRSquared(xF, yF, expFitF);
            }
            AssertClose(expFitF.ToArray(), SubsetRegressionOps.FitLinear(xF, yF).ToArray(), 1e-3f);
            AssertClose(expR2F.ToArray(), SubsetRegressionOps.LinearRSquared(xF, yF, expFitF).ToArray(), 1e-3f);
        }
        finally
        {
            AiDotNetEngine.Current = previous;
        }
    }

    [Fact]
    public void NeuralSelectorOps_Parity_DoubleAndFloat()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            int n = 48, p = 16, k = 10;
            var xD = new Tensor<double>(MakeRandomDoubles(n * p, 501), new[] { n, p });
            for (int i = 0; i < n; i++) xD[i, 5] = 4.2; // constant column
            var vD = new Tensor<double>(MakeRandomDoubles(p, 502), new[] { p });
            var wD = new Tensor<double>(MakeRandomDoubles(p * k, 503), new[] { p, k });
            var uD = new Tensor<double>(MakeRandomDoubles(k, 504), new[] { k });
            var gD = new Tensor<double>(MakeRandomDoubles(p * k, 505), new[] { p, k });

            Tensor<double> expPop, expSamp, expVM, expMV, expOut, expStep, expSym;
            using (new GradientTape<double>())
            {
                expPop = NeuralSelectorOps.StandardizePopulation(xD);
                expSamp = NeuralSelectorOps.StandardizeSample(xD);
                expVM = NeuralSelectorOps.VecMat(vD, wD);
                expMV = NeuralSelectorOps.MatVec(wD, uD);
                expOut = NeuralSelectorOps.Outer(vD, uD);
                expStep = NeuralSelectorOps.Step(wD, gD, 0.05);
                expSym = NeuralSelectorOps.SymmetricUniform<double>(new Random(99), 0.25, 8, 6);
            }

            AssertClose(expPop.ToArray(), NeuralSelectorOps.StandardizePopulation(xD).ToArray(), 1e-10);
            AssertClose(expSamp.ToArray(), NeuralSelectorOps.StandardizeSample(xD).ToArray(), 1e-10);
            AssertClose(expVM.ToArray(), NeuralSelectorOps.VecMat(vD, wD).ToArray(), 1e-10);
            AssertClose(expMV.ToArray(), NeuralSelectorOps.MatVec(wD, uD).ToArray(), 1e-10);
            AssertClose(expOut.ToArray(), NeuralSelectorOps.Outer(vD, uD).ToArray(), 1e-12);
            AssertClose(expStep.ToArray(), NeuralSelectorOps.Step(wD, gD, 0.05).ToArray(), 1e-12);
            AssertClose(expSym.ToArray(), NeuralSelectorOps.SymmetricUniform<double>(new Random(99), 0.25, 8, 6).ToArray(), 1e-12);

            var rows = NeuralSelectorOps.SplitRows(xD);
            Assert.Equal(n, rows.Length);
            AssertClose(xD.AsSpan().Slice(3 * p, p).ToArray(), rows[3].ToArray(), 1e-12);
            var vals = NeuralSelectorOps.SplitValues(vD);
            Assert.Equal(p, vals.Length);
            Assert.Equal(vD[7], vals[7][0]);

            // Float
            var xF = xD.Cast<float>();
            var vF = vD.Cast<float>();
            var wF = wD.Cast<float>();
            Tensor<float> expPopF, expVMF;
            using (new GradientTape<float>())
            {
                expPopF = NeuralSelectorOps.StandardizePopulation(xF);
                expVMF = NeuralSelectorOps.VecMat(vF, wF);
            }
            AssertClose(expPopF.ToArray(), NeuralSelectorOps.StandardizePopulation(xF).ToArray(), 1e-4f);
            AssertClose(expVMF.ToArray(), NeuralSelectorOps.VecMat(vF, wF).ToArray(), 1e-4f);
        }
        finally
        {
            AiDotNetEngine.Current = previous;
        }
    }

    [Fact]
    public void Wave15_Benchmarks()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            // 1. MaskClassificationOps
            int mcN = 50, mcK = 10, mcH = 32, mcW = 32, mcHW = mcH * mcW;
            var mcFlags = Enumerable.Range(0, mcK).Select(i => i % 2 == 1).ToArray();
            var mcCls = new Tensor<double>(MakeRandomDoubles(mcN * (mcK + 1), 1001, 0.0, 1.0), new[] { mcN, mcK + 1 });
            var mcMsk = new Tensor<double>(MakeRandomDoubles(mcN * mcH * mcW, 1002, 0.0, 1.0), new[] { mcN, mcH, mcW });
            var mcKmax = new KMaXPanopticSettings(0.5, 0.4, 0.5, 0.3, 0.7, 0.3);
            var mcSemLab = new Tensor<int>(MakeRandomInts(mcHW, 1003, 0, mcK), new[] { mcHW });
            var mcSemProb = new Tensor<double>(MakeRandomDoubles(mcK * mcHW, 1004, 0.05, 1.0), new[] { mcK, mcHW });
            var mcInstMasks = new Tensor<int>(MakeRandomInts(30 * mcHW, 1005, 0, 2), new[] { 30, mcHW });
            var mcInstClasses = Enumerable.Range(0, 30).Select(i => 1 + (i % 5) * 2).ToArray();
            var mcInstScores = new Tensor<double>(MakeRandomDoubles(30, 1006, 0.3, 0.99), new[] { 30 });
            var mcFpn = new PanopticFpnSettings(0.5, 0.5, 4.0);
            var mcDescScores = new Tensor<double>(MakeRandomDoubles(256, 1007, 0.0, 1.0), new[] { 256 });
            var mcNorm = new Tensor<double>(MakeRandomDoubles(16 * 32 * 64, 1008), new[] { 16, 32, 64 });
            var mcMeanVals = new Tensor<double>(MakeRandomDoubles(mcN * mcHW, 1009, 0.0, 1.0), new[] { mcN, mcHW });
            var mcMeanMaskArr = MakeRandomInts(mcN * mcHW, 1010, 0, 2).Select(v => (double)v).ToArray();
            var mcMeanMask = new Tensor<double>(mcMeanMaskArr, new[] { mcN, mcHW });
            var mcMeanCntArr = new int[mcN];
            for (int i = 0; i < mcN; i++)
                for (int j = 0; j < mcHW; j++)
                    mcMeanCntArr[i] += (int)mcMeanMaskArr[i * mcHW + j];
            var mcMeanCnt = new Tensor<int>(mcMeanCntArr, new[] { mcN });

            // 2. SurvivalNetworkOps
            var snP = MakeRandomMatrixDouble(256, 256, 2001);
            var snG = MakeRandomMatrixDouble(256, 256, 2002);
            var snM = MakeRandomMatrixDouble(256, 256, 2003, -0.01, 0.01);
            var snV = MakeRandomMatrixDouble(256, 256, 2004, 0.0, 0.01);
            var snCoeff = new SurvivalNetworkOps.AdamCoefficients<double>(0.001, 0.01, 10);
            var snTimes = new Vector<double>(MakeRandomDoubles(512, 2005, 0.0, 100.0));
            var snEvents = new Vector<double>(MakeRandomInts(512, 2006, 0, 2).Select(v => (double)v).ToArray());
            var snScores = new Vector<double>(MakeRandomDoubles(512, 2007, -3.0, 3.0));
            var snX = MakeRandomMatrixDouble(512, 64, 2008);
            var snIdx = MakeRandomInts(256, 2009, 0, 512);
            var (snMean, snStd) = SurvivalNetworkOps.ColumnMeanAndStd(snX);

            // 3. ParetoOps
            int poM = 200;
            var poGain = new Tensor<double>(MakeRandomDoubles(poM, 3001, 0.0, 1.0), new[] { poM });
            var poCost = new Tensor<double>(MakeRandomDoubles(poM, 3002, 0.0, 50.0), new[] { poM });
            var poDom = ParetoOps.Dominance(poGain, poCost);
            var poFronts = ParetoOps.Fronts(poDom, out _);
            var poA = new Tensor<double>(MakeRandomInts(2048, 3003, 0, 2).Select(v => (double)v).ToArray(), new[] { 2048 });
            var poB = new Tensor<double>(MakeRandomInts(2048, 3004, 0, 2).Select(v => (double)v).ToArray(), new[] { 2048 });
            var poDraws = new Tensor<double>(MakeRandomDoubles(2048, 3005, 0.0, 1.0), new[] { 2048 });

            // 4. FastIcaOps
            var fiX = new Tensor<double>(MakeRandomDoubles(256 * 24, 4001, -2.0, 2.0), new[] { 256, 24 });
            var fiZ = FastIcaOps.Whiten(fiX, 16, out _);
            var fiInit = new Tensor<double>(MakeRandomDoubles(16 * 12, 4002, -1.0, 1.0), new[] { 16, 12 });

            // 5. SubsetRegressionOps
            var srX = new Tensor<double>(MakeRandomDoubles(256 * 32, 5001), new[] { 256, 32 });
            var srY = new Tensor<double>(MakeRandomDoubles(256, 5002), new[] { 256 });
            var srCols = Enumerable.Range(0, 16).Select(i => i * 2).ToArray();
            var srFit = SubsetRegressionOps.FitLinear(srX, srY);

            // 6. NeuralSelectorOps
            var nsX = new Tensor<double>(MakeRandomDoubles(512 * 128, 6001), new[] { 512, 128 });
            var nsV = new Tensor<double>(MakeRandomDoubles(256, 6002), new[] { 256 });
            var nsW = new Tensor<double>(MakeRandomDoubles(256 * 128, 6003), new[] { 256, 128 });
            var nsG = new Tensor<double>(MakeRandomDoubles(256 * 128, 6004), new[] { 256, 128 });
            var nsU = new Tensor<double>(MakeRandomDoubles(128, 6005), new[] { 128 });

            var benchmarks = new (string Name, Action Work)[]
            {
                ("MC.DescendingOrder (256)", () => MaskClassificationOps.DescendingOrder(mcDescScores)),
                ("MC.NormalizeAxis (16x32x64, ax=2)", () => MaskClassificationOps.NormalizeAxis(mcNorm, 2)),
                ("MC.MeanOverMask (50x1024)", () => MaskClassificationOps.MeanOverMask(mcMeanVals, mcMeanMask, mcMeanCnt)),
                ("MC.MergeKMaX (50, 10, 32x32)", () => MaskClassificationOps.MergeKMaX(mcCls, mcMsk, mcFlags, mcKmax)),
                ("MC.MergeMask2Former (50, 10, 32x32)", () => MaskClassificationOps.MergeMask2Former(mcCls, mcMsk, mcFlags, 0.5, 0.3)),
                ("MC.MergePanopticFpn (30, 10, 32x32)", () => MaskClassificationOps.MergePanopticFpn(mcSemLab, mcSemProb, mcInstMasks, mcInstClasses, mcInstScores, mcFlags, mcH, mcW, mcFpn, 1.0)),
                ("SN.AdamStep (256x256, L2)", () => SurvivalNetworkOps.AdamStep(snP, snG, snM, snV, snCoeff, true)),
                ("SN.ConcordanceCounts (512)", () => SurvivalNetworkOps.ConcordanceCounts(snTimes, snEvents, snScores, true)),
                ("SN.ColumnMeanAndStd (512x64)", () => SurvivalNetworkOps.ColumnMeanAndStd(snX)),
                ("SN.StandardizedRows (256x64)", () => SurvivalNetworkOps.StandardizedRows(snX, snIdx, 64, snMean, snStd)),
                ("PO.Dominance (200)", () => ParetoOps.Dominance(poGain, poCost)),
                ("PO.Fronts (200)", () => ParetoOps.Fronts(poDom, out _)),
                ("PO.CrowdingDistance (200, 2)", () => ParetoOps.CrowdingDistance(poFronts, poGain, poCost)),
                ("PO.BitFlip (2048)", () => ParetoOps.BitFlip(poA, poDraws, 0.1)),
                ("FI.Whiten (256x24 -> 16)", () => FastIcaOps.Whiten(fiX, 16, out _)),
                ("FI.Deflation (256x16, k=12, 30)", () => FastIcaOps.Deflation(fiZ, fiInit, 30, 0.0)),
                ("SR.FitLinear (256x32)", () => SubsetRegressionOps.FitLinear(srX, srY)),
                ("SR.LinearRSquared (256x32)", () => SubsetRegressionOps.LinearRSquared(srX, srY, srFit)),
                ("SR.Columns (256x16)", () => SubsetRegressionOps.Columns(srX, srCols)),
                ("NS.StandardizePopulation (512x128)", () => NeuralSelectorOps.StandardizePopulation(nsX)),
                ("NS.VecMat (256 x 256x128)", () => NeuralSelectorOps.VecMat(nsV, nsW)),
                ("NS.MatVec (256x128 x 128)", () => NeuralSelectorOps.MatVec(nsW, nsU)),
                ("NS.Outer (256 x 128)", () => NeuralSelectorOps.Outer(nsV, nsU)),
                ("NS.Step (256x128)", () => NeuralSelectorOps.Step(nsW, nsG, 0.01)),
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

    [Fact]
    public void ParetoAndNeuralSelectorOps_SubnormalRangeAndConstantColumn()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            var obj = new Tensor<double>(new[] { 0.0, 1e-310, 2e-310 }, new[] { 3 });
            var crowd = ParetoOps.CrowdingDistance(new List<int[]> { new[] { 0, 1, 2 } }, obj);
            Assert.Equal(1.0, crowd[1]);
            Assert.Equal(double.MaxValue, crowd[0]);

            // Column 0 is ten copies of 0.1f (its rounded float mean differs from 0.1f); column 1 varies.
            var data = new float[20];
            for (int r = 0; r < 10; r++) { data[r * 2] = 0.1f; data[r * 2 + 1] = r; }
            var x = new Tensor<float>(data, new[] { 10, 2 });
            var pop = NeuralSelectorOps.StandardizePopulation(x);
            var samp = NeuralSelectorOps.StandardizeSample(x);
            for (int r = 0; r < 10; r++)
            {
                Assert.Equal(0f, pop[r, 0]);
                Assert.Equal(0f, samp[r, 0]);
            }

            Assert.True(Math.Abs(pop[9, 1]) > 1f);
        }
        finally
        {
            AiDotNetEngine.Current = previous;
        }
    }
}
#endif
