using System;
using System.Collections.Generic;
using System.Diagnostics;
using AiDotNet.Audio.VoiceActivity;
using AiDotNet.Augmentation.Tabular;
using AiDotNet.Evaluation;
using AiDotNet.Finance.Base;
using AiDotNet.KnowledgeDistillation.Strategies;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.WindowFunctions;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNetTests.UnitTests.Performance;

public class BaseClassWave13HotpathTests
{
    private readonly ITestOutputHelper _output;

    public BaseClassWave13HotpathTests(ITestOutputHelper output)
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

    private static long GetThreadAllocatedBytes()
    {
#if NET5_0_OR_GREATER
        return GC.GetAllocatedBytesForCurrentThread();
#else
        return 0;
#endif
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

    private static void AssertClose(ReadOnlySpan<double> expected, ReadOnlySpan<double> actual, double tol, string label)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
        {
            if (double.IsNaN(expected[i]) && double.IsNaN(actual[i])) continue;
            if (double.IsInfinity(expected[i]) || double.IsInfinity(actual[i]))
            {
                // Mismatched or opposite-signed infinities must fail: infinite diff <= infinite tolerance would pass.
                Assert.True(expected[i] == actual[i], $"{label}[{i}]: expected {expected[i]}, actual {actual[i]}");
                continue;
            }

            double diff = Math.Abs(expected[i] - actual[i]);
            double scale = Math.Max(1.0, Math.Max(Math.Abs(expected[i]), Math.Abs(actual[i])));
            Assert.True(diff <= tol * scale, $"{label}[{i}]: expected {expected[i]}, actual {actual[i]}, diff {diff}");
        }
    }

    private static void AssertClose(ReadOnlySpan<float> expected, ReadOnlySpan<float> actual, float tol, string label)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
        {
            if (float.IsNaN(expected[i]) && float.IsNaN(actual[i])) continue;
            if (float.IsInfinity(expected[i]) || float.IsInfinity(actual[i]))
            {
                // Mismatched or opposite-signed infinities must fail: infinite diff <= infinite tolerance would pass.
                Assert.True(expected[i] == actual[i], $"{label}[{i}]: expected {expected[i]}, actual {actual[i]}");
                continue;
            }

            float diff = Math.Abs(expected[i] - actual[i]);
            float scale = Math.Max(1.0f, Math.Max(Math.Abs(expected[i]), Math.Abs(actual[i])));
            Assert.True(diff <= tol * scale, $"{label}[{i}]: expected {expected[i]}, actual {actual[i]}, diff {diff}");
        }
    }

    [Fact]
    public void DistillationHelper_ParityWithTapeFallback()
    {
        var logits = new Vector<double>(MakeRandomDoubles(64, 101));
        var logitsF = new Vector<float>(MakeRandomFloats(64, 102));
        var matS = MakeRandomMatrixDouble(16, 32, 103);
        var matT = MakeRandomMatrixDouble(16, 32, 104);
        var matSF = MakeRandomMatrixFloat(16, 32, 105);
        var matTF = MakeRandomMatrixFloat(16, 32, 106);

        var labels = new Matrix<double>(16, 32);
        var labelsF = new Matrix<float>(16, 32);
        for (int r = 0; r < 16; r++)
        {
            labels[r, r % 32] = 1.0;
            labelsF[r, r % 32] = 1.0f;
        }

        // Softmax & SoftmaxRows
        Vector<double> refSm;
        Matrix<double> refSmR;
        Vector<double> refLosses;
        Matrix<double> refGrads;
        double refKl;
        double refCe;
        using (new GradientTape<double>())
        {
            refSm = DistillationHelper<double>.Softmax(logits, 2.5);
            refSmR = DistillationHelper<double>.SoftmaxRows(matS, 2.5);
            var refSmT = DistillationHelper<double>.SoftmaxRows(matT, 2.5);
            refKl = DistillationHelper<double>.KLDivergence(refSmR.GetRow(0), refSmT.GetRow(0));
            refCe = DistillationHelper<double>.CrossEntropy(labels.GetRow(0), refSmR.GetRow(0));
            refLosses = DistillationHelper<double>.StandardSampleLosses(matS, matT, labels, 2.5, 0.3);
            refGrads = DistillationHelper<double>.StandardSampleGradients(matS, matT, labels, 2.5, 0.3);
        }

        AssertClose(refSm.AsSpan(), DistillationHelper<double>.Softmax(logits, 2.5).AsSpan(), 1e-12, "Softmax.d");
        var actSmR = DistillationHelper<double>.SoftmaxRows(matS, 2.5);
        var actSmT = DistillationHelper<double>.SoftmaxRows(matT, 2.5);
        AssertClose(refSmR.AsSpan(), actSmR.AsSpan(), 1e-12, "SoftmaxRows.d");
        Assert.Equal(refKl, DistillationHelper<double>.KLDivergence(actSmR.GetRow(0), actSmT.GetRow(0)), 10);
        Assert.Equal(refCe, DistillationHelper<double>.CrossEntropy(labels.GetRow(0), actSmR.GetRow(0)), 10);
        AssertClose(refLosses.AsSpan(), DistillationHelper<double>.StandardSampleLosses(matS, matT, labels, 2.5, 0.3).AsSpan(), 1e-11, "StandardSampleLosses.d");
        AssertClose(refGrads.AsSpan(), DistillationHelper<double>.StandardSampleGradients(matS, matT, labels, 2.5, 0.3).AsSpan(), 1e-11, "StandardSampleGradients.d");

        // Soft-only (null labels)
        Vector<double> refLossesNull;
        Matrix<double> refGradsNull;
        using (new GradientTape<double>())
        {
            refLossesNull = DistillationHelper<double>.StandardSampleLosses(matS, matT, null, 2.0, 0.0);
            refGradsNull = DistillationHelper<double>.StandardSampleGradients(matS, matT, null, 2.0, 0.0);
        }

        AssertClose(refLossesNull.AsSpan(), DistillationHelper<double>.StandardSampleLosses(matS, matT, null, 2.0, 0.0).AsSpan(), 1e-11, "StandardSampleLossesNull.d");
        AssertClose(refGradsNull.AsSpan(), DistillationHelper<double>.StandardSampleGradients(matS, matT, null, 2.0, 0.0).AsSpan(), 1e-11, "StandardSampleGradientsNull.d");

        // Float parity
        Vector<float> refSmF;
        Vector<float> refLossesF;
        Matrix<float> refGradsF;
        using (new GradientTape<float>())
        {
            refSmF = DistillationHelper<float>.Softmax(logitsF, 2.5);
            refLossesF = DistillationHelper<float>.StandardSampleLosses(matSF, matTF, labelsF, 2.5, 0.3);
            refGradsF = DistillationHelper<float>.StandardSampleGradients(matSF, matTF, labelsF, 2.5, 0.3);
        }

        // CpuEngine's float Softmax uses a fast SIMD Exp approximation (~2e-5 abs diff vs Math.Exp; ~1e-4 rel in T^2 * KL).
        AssertClose(refSmF.AsSpan(), DistillationHelper<float>.Softmax(logitsF, 2.5).AsSpan(), 5e-5f, "Softmax.f");
        AssertClose(refLossesF.AsSpan(), DistillationHelper<float>.StandardSampleLosses(matSF, matTF, labelsF, 2.5, 0.3).AsSpan(), 5e-4f, "StandardSampleLosses.f");
        AssertClose(refGradsF.AsSpan(), DistillationHelper<float>.StandardSampleGradients(matSF, matTF, labelsF, 2.5, 0.3).AsSpan(), 5e-4f, "StandardSampleGradients.f");

        // ArgMax (including NaN and ties)
        Assert.Equal(1, DistillationHelper<double>.ArgMax(new Vector<double>(new[] { 1.0, 3.0, 3.0, 2.0 })));
        Assert.Equal(0, DistillationHelper<double>.ArgMax(new Vector<double>(new[] { double.NaN, 5.0, 1.0 })));
        Assert.Equal(2, DistillationHelper<double>.ArgMax(new Vector<double>(new[] { 1.0, double.NaN, 4.0, 4.0 })));
        Assert.Equal(1, DistillationHelper<float>.ArgMax(new Vector<float>(new[] { 1.0f, 3.0f, 3.0f, float.NaN })));

        // RowwiseCosineSimilarityWide, RowLogSumExp, PairMask, SoftmaxJacobianProduct, StackRows, RowsOf, RowSums
        var ta = new Tensor<double>(MakeRandomDoubles(12 * 16, 110), new[] { 12, 16 });
        var tb = new Tensor<double>(MakeRandomDoubles(12 * 16, 111), new[] { 12, 16 });
        var probs = Tensor<double>.FromMatrix(actSmR);
        var pGrad = new Tensor<double>(MakeRandomDoubles(16 * 32, 112), new[] { 16, 32 });
        Tensor<double> refCos;
        Tensor<double> refLse;
        Tensor<double> refLseEps;
        Tensor<double> refMaskU;
        Tensor<double> refMaskO;
        Tensor<double> refSjp;
        Vector<double> refRs;
        using (new GradientTape<double>())
        {
            refCos = DistillationHelper<double>.RowwiseCosineSimilarityWide(ta, tb);
            refLse = DistillationHelper<double>.RowLogSumExp(ta, 0.0);
            refLseEps = DistillationHelper<double>.RowLogSumExp(ta, 1e-6);
            refMaskU = DistillationHelper<double>.PairMask(7, true);
            refMaskO = DistillationHelper<double>.OffDiagonalMask(7);
            refSjp = DistillationHelper<double>.SoftmaxJacobianProduct(probs, pGrad, 2.0);
            refRs = DistillationHelper<double>.RowSums(ta);
        }

        AssertClose(refCos.AsSpan(), DistillationHelper<double>.RowwiseCosineSimilarityWide(ta, tb).AsSpan(), 1e-12, "RowwiseCosine.d");
        AssertClose(refLse.AsSpan(), DistillationHelper<double>.RowLogSumExp(ta, 0.0).AsSpan(), 1e-12, "RowLogSumExp.0");
        AssertClose(refLseEps.AsSpan(), DistillationHelper<double>.RowLogSumExp(ta, 1e-6).AsSpan(), 1e-12, "RowLogSumExp.eps");
        AssertClose(refMaskU.AsSpan(), DistillationHelper<double>.PairMask(7, true).AsSpan(), 0.0, "PairMask.upper");
        AssertClose(refMaskO.AsSpan(), DistillationHelper<double>.OffDiagonalMask(7).AsSpan(), 0.0, "PairMask.off");
        AssertClose(refSjp.AsSpan(), DistillationHelper<double>.SoftmaxJacobianProduct(probs, pGrad, 2.0).AsSpan(), 1e-12, "SoftmaxJacobian.d");
        AssertClose(refRs.AsSpan(), DistillationHelper<double>.RowSums(ta).AsSpan(), 1e-12, "RowSums.d");

        var rows = DistillationHelper<double>.RowsOf(matS);
        var stacked = DistillationHelper<double>.StackRows(rows);
        AssertClose(matS.AsSpan(), stacked.AsSpan(), 0.0, "RowsOf+StackRows");
    }

    [Fact]
    public void EvaluationBinOps_ParityAndBoundaries()
    {
        var scoreArr = MakeRandomDoubles(4096, 201, -0.05, 1.05);
        scoreArr[0] = 0.0;
        scoreArr[1] = 1.0;
        scoreArr[2] = 0.1;
        scoreArr[3] = 0.3;
        scoreArr[4] = double.NaN;
        scoreArr[5] = -1e-12;
        scoreArr[6] = 1.0 + 1e-12;
        var labelArr = MakeRandomDoubles(4096, 202, 0.0, 1.0);
        var scores = new Tensor<double>(scoreArr, new[] { scoreArr.Length });
        var labels = new Tensor<double>(labelArr, new[] { labelArr.Length });

        int numBins = 15;
        var (counts, meanScores, meanLabels) = EvaluationBinOps.Averages(scores, labels, numBins);

        // Reference loop matching exact original semantics
        var expCounts = new double[numBins];
        var expScores = new double[numBins];
        var expLabels = new double[numBins];
        for (int b = 0; b < numBins; b++)
        {
            double lo = (double)b / numBins;
            double hi = (double)(b + 1) / numBins;
            int c = 0;
            double ss = 0.0, ls = 0.0;
            for (int i = 0; i < scoreArr.Length; i++)
            {
                double s = scoreArr[i];
                bool inBin = s >= lo && (b == numBins - 1 ? s <= hi : s < hi);
                if (inBin)
                {
                    c++;
                    ss += s;
                    ls += labelArr[i];
                }
            }

            expCounts[b] = c;
            if (c > 0)
            {
                expScores[b] = ss / c;
                expLabels[b] = ls / c;
            }
        }

        AssertClose(expCounts, counts.AsSpan(), 0.0, "Bin.Counts");
        AssertClose(expScores, meanScores.AsSpan(), 1e-12, "Bin.MeanScores");
        AssertClose(expLabels, meanLabels.AsSpan(), 1e-12, "Bin.MeanLabels");

        // Values where the uncorrected (int)(s * numBins) lands one bin off; the boundary corrections must fix them.
        // 6 bins: 0.8333333333333333 is just below 5.0 / 6.0 (= 0.8333333333333334), so it belongs to bin 4
        //   (uncorrected multiplication gives 5).
        // 22 bins: 15.0 / 22.0 is the lower edge of bin 15 (uncorrected multiplication gives 14).
        var boundaryCases = new (int Bins, double Score, int ExpectedBin)[]
        {
            (6, 0.8333333333333333, 4),
            (22, 15.0 / 22.0, 15),
        };
        foreach (var (bins, score, expectedBin) in boundaryCases)
        {
            var bScores = new Tensor<double>(new[] { score }, new[] { 1 });
            var bLabels = new Tensor<double>(new[] { 0.75 }, new[] { 1 });
            var (bCounts, bMeanScores, bMeanLabels) = EvaluationBinOps.Averages(bScores, bLabels, bins);
            Assert.Equal(bins, bCounts.Length);
            for (int b = 0; b < bins; b++)
            {
                double expCount = b == expectedBin ? 1.0 : 0.0;
                Assert.True(expCount == bCounts.GetFlat(b), $"Boundary({bins} bins, {score:R}): count[{b}] = {bCounts.GetFlat(b)}, expected {expCount}");
                Assert.Equal(b == expectedBin ? score : 0.0, bMeanScores.GetFlat(b));
                Assert.Equal(b == expectedBin ? 0.75 : 0.0, bMeanLabels.GetFlat(b));
            }
        }
    }

    [Fact]
    public void ForecastWindowOps_Parity()
    {
        var input = new Tensor<double>(MakeRandomDoubles(4 * 10 * 6, 301), new[] { 4, 10, 6 });
        var pred = new Tensor<double>(MakeRandomDoubles(5 * 4 * 8, 302), new[] { 5, 4, 8 });

        var shifted = ForecastWindowOps.ShiftWindow(input, pred, 10, 3);
        Assert.Equal(new[] { 4, 10, 6 }, shifted.Shape.ToArray());
        for (int b = 0; b < 4; b++)
        {
            for (int t = 0; t < 7; t++)
                for (int f = 0; f < 6; f++)
                    Assert.Equal(input[b, t + 3, f], shifted[b, t, f]);
            for (int t = 0; t < 3; t++)
                for (int f = 0; f < 6; f++)
                    Assert.Equal(pred[b, t, f], shifted[b, t + 7, f]);
        }

        var shiftedZero = ForecastWindowOps.ShiftWindow(input, null, 10, 0);
        AssertClose(input.AsSpan(), shiftedZero.AsSpan(), 0.0, "ShiftWindow.steps0");

        var shiftedFull = ForecastWindowOps.ShiftWindow(input, pred, 4, 4);
        for (int b = 0; b < 4; b++)
            for (int t = 0; t < 4; t++)
                for (int f = 0; f < 6; f++)
                    Assert.Equal(pred[b, t, f], shiftedFull[b, t, f]);

        var c1 = new Tensor<double>(MakeRandomDoubles(2 * 3 * 4, 303), new[] { 2, 3, 4 });
        var c2 = new Tensor<double>(MakeRandomDoubles(3 * 2 * 5, 304), new[] { 3, 2, 5 });
        var cat = ForecastWindowOps.ConcatenateLeadingSteps(new[] { c1, c2 }, 7, 4);
        Assert.Equal(new[] { 2, 7, 4 }, cat.Shape.ToArray());
        for (int b = 0; b < 2; b++)
        {
            for (int f = 0; f < 4; f++)
            {
                for (int t = 0; t < 3; t++) Assert.Equal(c1[b, t, f], cat[b, t, f]);
                for (int t = 0; t < 2; t++) Assert.Equal(c2[b, t, f], cat[b, t + 3, f]);
                for (int t = 5; t < 7; t++) Assert.Equal(0.0, cat[b, t, f]);
            }
        }
    }

    [Fact]
    public void WindowFunctionHelper_ParityWithTapeFallback()
    {
        foreach (int n in new[] { 0, 1, 2, 17, 256 })
        {
            Vector<double> refGc;
            using (new GradientTape<double>())
            {
                refGc = WindowFunctionHelper.GeneralCosine<double>(n, 0.35875, 0.48829, 0.14128, 0.01168, 0.001);
            }

            var actGc = WindowFunctionHelper.GeneralCosine<double>(n, 0.35875, 0.48829, 0.14128, 0.01168, 0.001);
            AssertClose(refGc.AsSpan(), actGc.AsSpan(), 1e-12, $"GeneralCosine.d.{n}");

            Vector<float> refGcF;
            using (new GradientTape<float>())
            {
                refGcF = WindowFunctionHelper.GeneralCosine<float>(n, 0.5, 0.5);
            }

            AssertClose(refGcF.AsSpan(), WindowFunctionHelper.GeneralCosine<float>(n, 0.5, 0.5).AsSpan(), 1e-5f, $"GeneralCosine.f.{n}");
        }

        Tensor<double> refIdx;
        Tensor<double> refPhase;
        Tensor<double> refSym;
        using (new GradientTape<double>())
        {
            refIdx = WindowFunctionHelper.SampleIndices<double>(64);
            refPhase = WindowFunctionHelper.UnitPhase<double>(64);
            refSym = WindowFunctionHelper.SymmetricCoordinate<double>(64);
        }

        AssertClose(refIdx.AsSpan(), WindowFunctionHelper.SampleIndices<double>(64).AsSpan(), 0.0, "SampleIndices");
        AssertClose(refPhase.AsSpan(), WindowFunctionHelper.UnitPhase<double>(64).AsSpan(), 1e-14, "UnitPhase");
        AssertClose(refSym.AsSpan(), WindowFunctionHelper.SymmetricCoordinate<double>(64).AsSpan(), 1e-14, "SymmetricCoordinate");
    }

    [Fact]
    public void TabularResamplingHelper_ParityWithTapeFallback()
    {
        var rng = new Random(401);
        var lblArr = new double[256];
        for (int i = 0; i < lblArr.Length; i++) lblArr[i] = rng.Next(5);
        var labels = new Vector<double>(lblArr);
        var data = MakeRandomMatrixDouble(64, 16, 402);
        var points = Tensor<double>.FromMatrix(data);
        var point = new Tensor<double>(MakeRandomDoubles(16, 403), new[] { 16 });
        var vals = new Tensor<double>(MakeRandomDoubles(128, 404), new[] { 128 });
        var selIdx = new[] { 5, 0, 17, 63, 12, 5 };

        int[] refIdx;
        double[] refOther;
        double refMinMean;
        double refMaxMean;
        Tensor<double> refDist;
        Tensor<double> refRows;
        int[] refNn;
        (Matrix<double> Data, Vector<double> Labels) refSel;
        using (new GradientTape<double>())
        {
            refIdx = TabularResamplingHelper<double>.IndicesOfLabel(labels, 2.0);
            refOther = TabularResamplingHelper<double>.OtherLabels(labels, 2.0);
            refMinMean = TabularResamplingHelper<double>.MeanOfExtremes(vals, 7, false);
            refMaxMean = TabularResamplingHelper<double>.MeanOfExtremes(vals, 7, true);
            refDist = TabularResamplingHelper<double>.DistancesTo(points, point);
            refRows = TabularResamplingHelper<double>.Rows(data, selIdx);
            refNn = TabularResamplingHelper<double>.NearestNeighbors(data);
            var subLabels = new Vector<double>(MakeRandomDoubles(64, 405, 0.0, 3.0));
            refSel = TabularResamplingHelper<double>.Select(data, subLabels, selIdx);
        }

        Assert.Equal(refIdx, TabularResamplingHelper<double>.IndicesOfLabel(labels, 2.0));
        Assert.Equal(refOther, TabularResamplingHelper<double>.OtherLabels(labels, 2.0));
        Assert.Equal(refMinMean, TabularResamplingHelper<double>.MeanOfExtremes(vals, 7, false), 12);
        Assert.Equal(refMaxMean, TabularResamplingHelper<double>.MeanOfExtremes(vals, 7, true), 12);
        AssertClose(refDist.AsSpan(), TabularResamplingHelper<double>.DistancesTo(points, point).AsSpan(), 1e-12, "DistancesTo.d");
        AssertClose(refRows.AsSpan(), TabularResamplingHelper<double>.Rows(data, selIdx).AsSpan(), 0.0, "Rows.d");
        Assert.Equal(refNn, TabularResamplingHelper<double>.NearestNeighbors(data));
        var actSel = TabularResamplingHelper<double>.Select(data, new Vector<double>(MakeRandomDoubles(64, 405, 0.0, 3.0)), selIdx);
        AssertClose(refSel.Data.AsSpan(), actSel.Data.AsSpan(), 0.0, "Select.Data");
        AssertClose(refSel.Labels.AsSpan(), actSel.Labels.AsSpan(), 0.0, "Select.Labels");

        // Tie-breaking & float overflow-safe hypot test
        var tieData = new Matrix<double>(3, 2);
        tieData[0, 0] = 0; tieData[1, 0] = 1; tieData[2, 0] = -1;
        Assert.Equal(new[] { 1, 0, 0 }, TabularResamplingHelper<double>.NearestNeighbors(tieData));
    }

    [Fact]
    public void VadEngineOps_Parity()
    {
        var probsD = new[] { 0.0, 0.199999, 0.2, 0.200001, 1.0, double.NaN };
        Assert.Equal(new[] { 0, 0, 1, 1, 1, 0 }, VadEngineOps.SpeechMask(probsD, 0.2));

        var probsF = new[] { 0.0f, 0.1999f, 0.2f, 0.5f, float.NaN };
        Assert.Equal(new[] { 0, 0, (double)0.2f >= 0.2 ? 1 : 0, 1, 0 }, VadEngineOps.SpeechMask(probsF, 0.2));
        Assert.Empty(VadEngineOps.SpeechMask(Array.Empty<double>(), 0.5));
    }

    [Fact]
    public void Benchmark_Wave13Hotpaths()
    {
        // 1. DistillationHelper
        var kdS = MakeRandomMatrixDouble(64, 1024, 1);
        var kdT = MakeRandomMatrixDouble(64, 1024, 2);
        var kdY = new Matrix<double>(64, 1024);
        for (int r = 0; r < 64; r++) kdY[r, r * 13 % 1024] = 1.0;

        var b1 = Measure(() => { if (DistillationHelper<double>.StandardSampleLosses(kdS, kdT, kdY, 2.0, 0.5).Length == 0) throw new InvalidOperationException(); });
        _output.WriteLine($"BENCH|Distillation.StandardSampleLosses(64x1024)|{b1.MedianMs:F4}|{b1.AllocBytes}");

        var b2 = Measure(() => { if (DistillationHelper<double>.StandardSampleGradients(kdS, kdT, kdY, 2.0, 0.5).Rows == 0) throw new InvalidOperationException(); });
        _output.WriteLine($"BENCH|Distillation.StandardSampleGradients(64x1024)|{b2.MedianMs:F4}|{b2.AllocBytes}");

        var kdLogits = new Tensor<double>(MakeRandomDoubles(256 * 1024, 3), new[] { 256, 1024 });
        var b3 = Measure(() => { if (DistillationHelper<double>.RowLogSumExp(kdLogits, 1e-6).Length == 0) throw new InvalidOperationException(); });
        _output.WriteLine($"BENCH|Distillation.RowLogSumExp(256x1024)|{b3.MedianMs:F4}|{b3.AllocBytes}");

        var kdA = new Tensor<double>(MakeRandomDoubles(512 * 512, 4), new[] { 512, 512 });
        var kdB = new Tensor<double>(MakeRandomDoubles(512 * 512, 5), new[] { 512, 512 });
        var b4 = Measure(() => { if (DistillationHelper<double>.RowwiseCosineSimilarityWide(kdA, kdB).Length == 0) throw new InvalidOperationException(); });
        _output.WriteLine($"BENCH|Distillation.RowwiseCosineWide(512x512)|{b4.MedianMs:F4}|{b4.AllocBytes}");

        var kdVec = new Vector<double>(MakeRandomDoubles(65536, 6));
        var b5 = Measure(() => { if (DistillationHelper<double>.ArgMax(kdVec) < 0) throw new InvalidOperationException(); });
        _output.WriteLine($"BENCH|Distillation.ArgMax(65536)|{b5.MedianMs:F4}|{b5.AllocBytes}");

        var kdProbs = Tensor<double>.FromMatrix(DistillationHelper<double>.SoftmaxRows(kdS, 2.0));
        var kdPGrad = new Tensor<double>(MakeRandomDoubles(64 * 1024, 7), new[] { 64, 1024 });
        var b6 = Measure(() => { if (DistillationHelper<double>.SoftmaxJacobianProduct(kdProbs, kdPGrad, 2.0).Length == 0) throw new InvalidOperationException(); });
        _output.WriteLine($"BENCH|Distillation.SoftmaxJacobianProduct(64x1024)|{b6.MedianMs:F4}|{b6.AllocBytes}");

        var b7 = Measure(() => { if (DistillationHelper<double>.PairMask(512, true).Length == 0) throw new InvalidOperationException(); });
        _output.WriteLine($"BENCH|Distillation.PairMask(512)|{b7.MedianMs:F4}|{b7.AllocBytes}");

        // 2. EvaluationBinOps
        var evScores = new Tensor<double>(MakeRandomDoubles(262144, 10, 0.0, 1.0), new[] { 262144 });
        var evLabels = new Tensor<double>(MakeRandomDoubles(262144, 11, 0.0, 1.0), new[] { 262144 });
        var b8 = Measure(() => { if (EvaluationBinOps.Averages(evScores, evLabels, 20).Counts.Length == 0) throw new InvalidOperationException(); });
        _output.WriteLine($"BENCH|EvaluationBin.Averages(262144,20b)|{b8.MedianMs:F4}|{b8.AllocBytes}");

        // 3. ForecastWindowOps
        var fwIn = new Tensor<double>(MakeRandomDoubles(64 * 128 * 32, 20), new[] { 64, 128, 32 });
        var fwPred = new Tensor<double>(MakeRandomDoubles(64 * 16 * 32, 21), new[] { 64, 16, 32 });
        var b9 = Measure(() => { if (ForecastWindowOps.ShiftWindow(fwIn, fwPred, 128, 16).Length == 0) throw new InvalidOperationException(); });
        _output.WriteLine($"BENCH|ForecastWindow.ShiftWindow(64x128x32,16)|{b9.MedianMs:F4}|{b9.AllocBytes}");

        var fwChunks = new List<Tensor<double>>();
        for (int i = 0; i < 8; i++) fwChunks.Add(new Tensor<double>(MakeRandomDoubles(64 * 16 * 32, 22 + i), new[] { 64, 16, 32 }));
        var b10 = Measure(() => { if (ForecastWindowOps.ConcatenateLeadingSteps(fwChunks, 128, 32).Length == 0) throw new InvalidOperationException(); });
        _output.WriteLine($"BENCH|ForecastWindow.ConcatLeadingSteps(8x64x16x32)|{b10.MedianMs:F4}|{b10.AllocBytes}");

        // 4. WindowFunctionHelper
        var b11 = Measure(() => { if (WindowFunctionHelper.GeneralCosine<double>(65536, 0.35875, 0.48829, 0.14128, 0.01168).Length == 0) throw new InvalidOperationException(); });
        _output.WriteLine($"BENCH|WindowFunc.GeneralCosine(65536)|{b11.MedianMs:F4}|{b11.AllocBytes}");

        var b12 = Measure(() => { if (WindowFunctionHelper.SymmetricCoordinate<double>(65536).Length == 0) throw new InvalidOperationException(); });
        _output.WriteLine($"BENCH|WindowFunc.SymmetricCoordinate(65536)|{b12.MedianMs:F4}|{b12.AllocBytes}");

        // 5. TabularResamplingHelper
        var tabData = MakeRandomMatrixDouble(256, 32, 30);
        var tabPts = Tensor<double>.FromMatrix(tabData);
        var tabPt = new Tensor<double>(MakeRandomDoubles(32, 31), new[] { 32 });
        var b13 = Measure(() => { if (TabularResamplingHelper<double>.DistancesTo(tabPts, tabPt).Length == 0) throw new InvalidOperationException(); });
        _output.WriteLine($"BENCH|TabularResamp.DistancesTo(256x32)|{b13.MedianMs:F4}|{b13.AllocBytes}");

        var b14 = Measure(() => { if (TabularResamplingHelper<double>.NearestNeighbors(tabData).Length == 0) throw new InvalidOperationException(); });
        _output.WriteLine($"BENCH|TabularResamp.NearestNeighbors(256x32)|{b14.MedianMs:F4}|{b14.AllocBytes}");

        var rng = new Random(32);
        var tabLblArr = new double[65536];
        for (int i = 0; i < tabLblArr.Length; i++) tabLblArr[i] = rng.Next(8);
        var tabLbl = new Vector<double>(tabLblArr);
        var b15 = Measure(() => { if (TabularResamplingHelper<double>.IndicesOfLabel(tabLbl, 3.0).Length == 0) throw new InvalidOperationException(); });
        _output.WriteLine($"BENCH|TabularResamp.IndicesOfLabel(65536)|{b15.MedianMs:F4}|{b15.AllocBytes}");

        var b16 = Measure(() => { if (TabularResamplingHelper<double>.OtherLabels(tabLbl, 3.0).Length == 0) throw new InvalidOperationException(); });
        _output.WriteLine($"BENCH|TabularResamp.OtherLabels(65536)|{b16.MedianMs:F4}|{b16.AllocBytes}");

        var tabVals = new Tensor<double>(MakeRandomDoubles(16384, 33), new[] { 16384 });
        var b17 = Measure(() => { if (double.IsNaN(TabularResamplingHelper<double>.MeanOfExtremes(tabVals, 64, false))) throw new InvalidOperationException(); });
        _output.WriteLine($"BENCH|TabularResamp.MeanOfExtremes(16384,k=64)|{b17.MedianMs:F4}|{b17.AllocBytes}");

        var tabSelIdx = new int[2048];
        for (int i = 0; i < tabSelIdx.Length; i++) tabSelIdx[i] = rng.Next(256);
        var tabSmallLbl = new Vector<double>(MakeRandomDoubles(256, 34, 0.0, 2.0));
        var b18 = Measure(() => { if (TabularResamplingHelper<double>.Select(tabData, tabSmallLbl, tabSelIdx).Data.Rows == 0) throw new InvalidOperationException(); });
        _output.WriteLine($"BENCH|TabularResamp.Select(256x32->2048)|{b18.MedianMs:F4}|{b18.AllocBytes}");

        // 6. VadEngineOps
        var vadProbs = MakeRandomDoubles(262144, 40, 0.0, 1.0);
        var b19 = Measure(() => { if (VadEngineOps.SpeechMask(vadProbs, 0.5).Length == 0) throw new InvalidOperationException(); });
        _output.WriteLine($"BENCH|Vad.SpeechMask(262144)|{b19.MedianMs:F4}|{b19.AllocBytes}");

        // Untimed validation of the benchmarked outputs against independent brute-force references.
        // Speech mask: 1 exactly where p >= 0.5.
        var vadMask = VadEngineOps.SpeechMask(vadProbs, 0.5);
        Assert.Equal(vadProbs.Length, vadMask.Length);
        for (int i = 0; i < vadProbs.Length; i++)
        {
            int expBit = vadProbs[i] >= 0.5 ? 1 : 0;
            if (expBit != vadMask[i]) Assert.Fail($"SpeechMask[{i}]: p={vadProbs[i]:R}, expected {expBit}, actual {vadMask[i]}");
        }

        // Per-bin counts and means: every score is assigned to the bin b with b/20 <= s < (b+1)/20 (last bin closed).
        var evScoreArr = evScores.ToArray();
        var evLabelArr = evLabels.ToArray();
        var evOut = EvaluationBinOps.Averages(evScores, evLabels, 20);
        var evCounts = new double[20];
        var evSumS = new double[20];
        var evSumL = new double[20];
        for (int i = 0; i < evScoreArr.Length; i++)
        {
            double s = evScoreArr[i];
            for (int b = 0; b < 20; b++)
            {
                double lo = (double)b / 20;
                double hi = (double)(b + 1) / 20;
                if (s >= lo && (b == 19 ? s <= hi : s < hi))
                {
                    evCounts[b]++;
                    evSumS[b] += s;
                    evSumL[b] += evLabelArr[i];
                    break;
                }
            }
        }

        double evTotal = 0;
        for (int b = 0; b < 20; b++)
        {
            evTotal += evCounts[b];
            if (evCounts[b] > 0)
            {
                evSumS[b] /= evCounts[b];
                evSumL[b] /= evCounts[b];
            }
        }

        Assert.Equal((double)evScoreArr.Length, evTotal);
        AssertClose(evCounts, evOut.Counts.AsSpan(), 0.0, "Bench.Bin.Counts");
        AssertClose(evSumS, evOut.MeanScores.AsSpan(), 1e-10, "Bench.Bin.MeanScores");
        AssertClose(evSumL, evOut.MeanLabels.AsSpan(), 1e-10, "Bench.Bin.MeanLabels");

        // ShiftWindow: steps 16..127 of the input are retained at 0..111, the 16 predicted steps are appended at 112..127.
        var fwShifted = ForecastWindowOps.ShiftWindow(fwIn, fwPred, 128, 16);
        Assert.Equal(new[] { 64, 128, 32 }, fwShifted.Shape.ToArray());
        var fwInArr = fwIn.ToArray();
        var fwPredArr = fwPred.ToArray();
        var fwShiftArr = fwShifted.ToArray();
        for (int b = 0; b < 64; b++)
        {
            for (int t = 0; t < 128; t++)
            {
                for (int f = 0; f < 32; f++)
                {
                    double exp = t < 112
                        ? fwInArr[(b * 128 + t + 16) * 32 + f]
                        : fwPredArr[(b * 16 + t - 112) * 32 + f];
                    double act = fwShiftArr[(b * 128 + t) * 32 + f];
                    if (exp != act) Assert.Fail($"ShiftWindow[{b},{t},{f}]: expected {exp:R}, actual {act:R}");
                }
            }
        }

        // ConcatenateLeadingSteps: chunk c fills steps c*16 .. c*16+15.
        var fwCat = ForecastWindowOps.ConcatenateLeadingSteps(fwChunks, 128, 32);
        Assert.Equal(new[] { 64, 128, 32 }, fwCat.Shape.ToArray());
        var fwCatArr = fwCat.ToArray();
        for (int c = 0; c < 8; c++)
        {
            var chunkArr = fwChunks[c].ToArray();
            for (int b = 0; b < 64; b++)
            {
                for (int t = 0; t < 16; t++)
                {
                    for (int f = 0; f < 32; f++)
                    {
                        double exp = chunkArr[(b * 16 + t) * 32 + f];
                        double act = fwCatArr[(b * 128 + c * 16 + t) * 32 + f];
                        if (exp != act) Assert.Fail($"ConcatLeadingSteps[{b},{c * 16 + t},{f}]: expected {exp:R}, actual {act:R}");
                    }
                }
            }
        }
    }
}
