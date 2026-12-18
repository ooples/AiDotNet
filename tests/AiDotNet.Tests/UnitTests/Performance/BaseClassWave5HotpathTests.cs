using System;
using System.Collections.Generic;
using System.Diagnostics;
using AiDotNet.Helpers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNetTests.UnitTests.Performance;

public class BaseClassWave5HotpathTests
{
    private readonly ITestOutputHelper _output;

    public BaseClassWave5HotpathTests(ITestOutputHelper output)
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

    // net471 lacks GC.GetAllocatedBytesForCurrentThread: the allocation column reads 0 (unavailable) there.
    private static long GetThreadAllocatedBytes()
    {
#if NET5_0_OR_GREATER
        return GC.GetAllocatedBytesForCurrentThread();
#else
        return 0;
#endif
    }

    // -------------------------------------------------------------------------
    // 1. TensorReductionHelper parity tests
    // -------------------------------------------------------------------------

    [Fact]
    public void TensorReductionHelper_Double_ParityAndEdgeCases()
    {
        var engine = new CpuEngine();

        var empty = new Tensor<double>(new[] { 0 });
        Assert.Equal(0.0, TensorReductionHelper.SumAbsoluteAsDouble(engine, empty));
        Assert.Equal(0.0, TensorReductionHelper.SumAsDouble(engine, empty));
        Assert.Equal(0.0, TensorReductionHelper.SumOfSquaresAsDouble(engine, empty));
        Assert.Equal(0.0, TensorReductionHelper.DotAsDouble(engine, empty, empty));
        var emptyMv = TensorReductionHelper.MeanAndPopulationVarianceAsDouble(engine, empty);
        Assert.True(double.IsNaN(emptyMv.Mean));
        Assert.True(double.IsNaN(emptyMv.Variance));
        Assert.True(TensorReductionHelper.AllFinite(engine, empty));

        var data = new Tensor<double>(new[] { -3.0, 4.0, -5.0, 12.0 }, new[] { 4 });
        var other = new Tensor<double>(new[] { 2.0, -1.0, 3.0, 0.5 }, new[] { 4 });
        Assert.Equal(24.0, TensorReductionHelper.SumAbsoluteAsDouble(engine, data), 12);
        Assert.Equal(8.0, TensorReductionHelper.SumAsDouble(engine, data), 12);
        Assert.Equal(194.0, TensorReductionHelper.SumOfSquaresAsDouble(engine, data), 12);
        Assert.Equal(-19.0, TensorReductionHelper.DotAsDouble(engine, data, other), 12);
        var mv = TensorReductionHelper.MeanAndPopulationVarianceAsDouble(engine, data);
        Assert.Equal(2.0, mv.Mean, 12);
        Assert.Equal(44.5, mv.Variance, 12);
        Assert.True(TensorReductionHelper.AllFinite(engine, data));

        var withNan = new Tensor<double>(new[] { 1.0, double.NaN, 3.0 }, new[] { 3 });
        Assert.True(double.IsNaN(TensorReductionHelper.SumAbsoluteAsDouble(engine, withNan)));
        Assert.True(double.IsNaN(TensorReductionHelper.SumAsDouble(engine, withNan)));
        Assert.True(double.IsNaN(TensorReductionHelper.DotAsDouble(engine, withNan, withNan)));
        Assert.False(TensorReductionHelper.AllFinite(engine, withNan));

        var withInf = new Tensor<double>(new[] { 1.0, double.NegativeInfinity, 3.0 }, new[] { 3 });
        Assert.True(double.IsPositiveInfinity(TensorReductionHelper.SumAbsoluteAsDouble(engine, withInf)));
        Assert.True(double.IsNegativeInfinity(TensorReductionHelper.SumAsDouble(engine, withInf)));
        Assert.False(TensorReductionHelper.AllFinite(engine, withInf));

        // Non-contiguous transposed tensor: Tensor.Transpose returns a strided view (engine.TensorTranspose returns a
        // contiguous copy outside graph mode, which would not reach the layout fallback).
        var mat = new Tensor<double>(new[] { 1.0, -2.0, 3.0, -4.0, 5.0, -6.0 }, new[] { 2, 3 });
        var transposed = mat.Transpose(new[] { 1, 0 });
        Assert.False(transposed.IsContiguous);
        Assert.Equal(new[] { 3, 2 }, transposed.Shape.ToArray());
        Assert.Equal(21.0, TensorReductionHelper.SumAbsoluteAsDouble(engine, transposed), 12);
        Assert.Equal(-3.0, TensorReductionHelper.SumAsDouble(engine, transposed), 12);
        Assert.Equal(91.0, TensorReductionHelper.SumOfSquaresAsDouble(engine, transposed), 12);
        var trMv = TensorReductionHelper.MeanAndPopulationVarianceAsDouble(engine, transposed);
        Assert.Equal(-0.5, trMv.Mean, 12);
        Assert.Equal(91.0 / 6.0 - 0.25, trMv.Variance, 12);
        Assert.True(TensorReductionHelper.AllFinite(engine, transposed));

        // Order-sensitive weighted sum: the logical transposed matrix is [[1, -4], [-2, 5], [3, -6]], so with weights
        // [[1, 2], [3, 4], [5, 6]] the dot is 1 - 8 - 6 + 20 + 15 - 36 = -14. Reading the physical storage order instead
        // would give 1 - 4 + 9 - 16 + 25 - 36 = -21.
        var posWeights = new Tensor<double>(new[] { 1.0, 2.0, 3.0, 4.0, 5.0, 6.0 }, new[] { 3, 2 });
        Assert.Equal(-14.0, TensorReductionHelper.DotAsDouble(engine, transposed, posWeights), 12);
        Assert.Equal(-14.0, TensorReductionHelper.DotAsDouble(engine, posWeights, transposed), 12);
    }

    [Fact]
    public void TensorReductionHelper_Float_OverflowWidening()
    {
        var engine = new CpuEngine();
        // Values whose squares overflow float.MaxValue (~3.4e38)
        var huge = new Tensor<float>(new[] { 1e20f, -2e20f }, new[] { 2 });
        double ssq = TensorReductionHelper.SumOfSquaresAsDouble(engine, huge);
        Assert.True(!double.IsNaN(ssq) && !double.IsInfinity(ssq));
        Assert.Equal(5e40, ssq, 1e35);

        double dot = TensorReductionHelper.DotAsDouble(engine, huge, huge);
        Assert.True(!double.IsNaN(dot) && !double.IsInfinity(dot));
        Assert.Equal(5e40, dot, 1e35);

        // Sum of absolutes overflowing float.MaxValue
        var big = new Tensor<float>(new[] { 2e38f, -2e38f, 2e38f }, new[] { 3 });
        double sumAbs = TensorReductionHelper.SumAbsoluteAsDouble(engine, big);
        Assert.True(!double.IsNaN(sumAbs) && !double.IsInfinity(sumAbs));
        Assert.Equal(6e38, sumAbs, 1e33);
    }

    // -------------------------------------------------------------------------
    // 2. NumericalStabilityHelper parity tests
    // -------------------------------------------------------------------------

    [Fact]
    public void NumericalStabilityHelper_DoubleAndFloat_Parity()
    {
        var clean = new Vector<double>(new[] { -1.0, 0.0, 2.5, 100.0 });
        Assert.False(NumericalStabilityHelper.ContainsNaN(clean));
        Assert.False(NumericalStabilityHelper.ContainsInfinity(clean));
        Assert.False(NumericalStabilityHelper.ContainsNonFinite(clean));
        Assert.Equal(0, NumericalStabilityHelper.CountNaN(clean));
        Assert.Equal(0, NumericalStabilityHelper.CountInfinity(clean));
        NumericalStabilityHelper.AssertFinite(clean);

        var mixed = new Vector<double>(new[] { 1.0, double.NaN, double.PositiveInfinity, -2.0, double.NegativeInfinity, double.NaN });
        Assert.True(NumericalStabilityHelper.ContainsNaN(mixed));
        Assert.True(NumericalStabilityHelper.ContainsInfinity(mixed));
        Assert.True(NumericalStabilityHelper.ContainsNonFinite(mixed));
        Assert.Equal(2, NumericalStabilityHelper.CountNaN(mixed));
        Assert.Equal(2, NumericalStabilityHelper.CountInfinity(mixed));
        Assert.Throws<ArgumentException>(() => NumericalStabilityHelper.AssertFinite(mixed));

        var repNan = NumericalStabilityHelper.ReplaceNaN(mixed, -9.0);
        Assert.NotNull(repNan);
        Assert.Equal(6, repNan.Length);
        Assert.Equal(1.0, repNan[0]);
        Assert.Equal(-9.0, repNan[1]);
        Assert.True(double.IsPositiveInfinity(repNan[2]));
        Assert.Equal(-2.0, repNan[3]);
        Assert.True(double.IsNegativeInfinity(repNan[4]));
        Assert.Equal(-9.0, repNan[5]);

        var repInf = NumericalStabilityHelper.ReplaceInfinity(mixed, 7.0);
        Assert.NotNull(repInf);
        Assert.Equal(6, repInf.Length);
        Assert.Equal(1.0, repInf[0]);
        Assert.True(double.IsNaN(repInf[1]));
        Assert.Equal(7.0, repInf[2]);
        Assert.Equal(-2.0, repInf[3]);
        Assert.Equal(7.0, repInf[4]);
        Assert.True(double.IsNaN(repInf[5]));

        var repNonFin = NumericalStabilityHelper.ReplaceNonFinite(mixed, 0.5);
        Assert.NotNull(repNonFin);
        Assert.Equal(new[] { 1.0, 0.5, 0.5, -2.0, 0.5, 0.5 }, repNonFin.ToArray());

        // Tensor checks
        var cleanT = new Tensor<float>(new[] { 1f, 2f, 3f }, new[] { 3 });
        Assert.False(NumericalStabilityHelper.ContainsNonFinite(cleanT));
        NumericalStabilityHelper.AssertFinite(cleanT);

        var nanT = new Tensor<float>(new[] { 1f, float.NaN, float.PositiveInfinity }, new[] { 3 });
        Assert.True(NumericalStabilityHelper.ContainsNaN(nanT));
        Assert.True(NumericalStabilityHelper.ContainsInfinity(nanT));
        Assert.True(NumericalStabilityHelper.ContainsNonFinite(nanT));
        Assert.Throws<ArgumentException>(() => NumericalStabilityHelper.AssertFinite(nanT));

        // Softmax & LogSoftmax
        var logits = new Vector<double>(new[] { 1000.0, 1001.0, 1002.0 });
        var sm = NumericalStabilityHelper.StableSoftmax(logits);
        var lsm = NumericalStabilityHelper.StableLogSoftmax(logits);
        Assert.NotNull(sm);
        Assert.NotNull(lsm);
        double sum = sm[0] + sm[1] + sm[2];
        Assert.Equal(1.0, sum, 12);
        for (int i = 0; i < 3; i++)
        {
            Assert.Equal(Math.Log(sm[i]), lsm[i], 12);
        }

        // Independent values: shifted by the max (1002) the logits are [-2, -1, 0].
        double smDenom = Math.Exp(-2.0) + Math.Exp(-1.0) + 1.0;
        for (int i = 0; i < 3; i++)
        {
            double shifted = logits[i] - 1002.0;
            Assert.Equal(Math.Exp(shifted) / smDenom, sm[i], 1e-12);
            Assert.Equal(shifted - Math.Log(smDenom), lsm[i], 1e-12);
        }

        // Empty
        var empty = new Vector<double>(0);
        Assert.Same(empty, NumericalStabilityHelper.StableSoftmax(empty));
        Assert.Same(empty, NumericalStabilityHelper.StableLogSoftmax(empty));
        Assert.False(NumericalStabilityHelper.ContainsNonFinite(empty));
    }

    // -------------------------------------------------------------------------
    // 3. VectorHelper parity tests
    // -------------------------------------------------------------------------

    [Fact]
    public void VectorHelper_ParityAndEdgeCases()
    {
        var a = new Vector<double>(new[] { 1.0, -2.0, 3.0 });
        var b = new Vector<double>(new[] { -2.0, 2.0, 3.0 });
        Assert.Equal(5.0, VectorHelper.EuclideanDistance(a, b), 12);
        Assert.Equal(7.0, VectorHelper.ManhattanDistance(a, b), 12);

        var af = new Vector<float>(new[] { 1f, -2f, 3f });
        var bf = new Vector<float>(new[] { -2f, 2f, 3f });
        Assert.Equal(5f, VectorHelper.EuclideanDistance(af, bf), 5);
        Assert.Equal(7f, VectorHelper.ManhattanDistance(af, bf), 5);

        var v = new Vector<double>(new[] { 3.0, 4.0 });
        VectorHelper.NormalizeInPlace(v);
        Assert.Equal(0.6, v[0], 12);
        Assert.Equal(0.8, v[1], 12);

        var zero = new Vector<double>(new[] { 0.0, 0.0 });
        VectorHelper.NormalizeInPlace(zero);
        Assert.Equal(0.0, zero[0]);
        Assert.Equal(0.0, zero[1]);

        var nan = new Vector<double>(new[] { 1.0, double.NaN });
        Assert.True(double.IsNaN(VectorHelper.EuclideanDistance(nan, new Vector<double>(new[] { 1.0, 2.0 }))));
        Assert.True(double.IsNaN(VectorHelper.ManhattanDistance(nan, new Vector<double>(new[] { 1.0, 2.0 }))));
    }

    // -------------------------------------------------------------------------
    // 4. InputHelper parity tests
    // -------------------------------------------------------------------------

    [Fact]
    public void InputHelper_BatchAndItem_Parity()
    {
        var mat = new Matrix<double>(4, 3);
        for (int r = 0; r < 4; r++)
        {
            for (int c = 0; c < 3; c++)
            {
                mat[r, c] = r * 10 + c;
            }
        }

        var batchMat = InputHelper<double, Matrix<double>>.GetBatch(mat, new[] { 3, 0, 2, 0 });
        Assert.Equal(4, batchMat.Rows);
        Assert.Equal(3, batchMat.Columns);
        Assert.Equal(32.0, batchMat[0, 2]);
        Assert.Equal(1.0, batchMat[1, 1]);
        Assert.Equal(20.0, batchMat[2, 0]);
        Assert.Equal(2.0, batchMat[3, 2]);

        var itemMat = InputHelper<double, Matrix<double>>.GetItem(mat, 2);
        Assert.Equal(1, itemMat.Rows);
        Assert.Equal(22.0, itemMat[0, 2]);

        var singleMat = InputHelper<double, Matrix<double>>.CreateSingleItemBatch(mat);
        Assert.Equal(1, singleMat.Rows);
        Assert.Equal(2.0, singleMat[0, 2]);

        var vec = new Vector<double>(new[] { 10.0, 20.0, 30.0, 40.0 });
        var batchVec = InputHelper<double, Vector<double>>.GetBatch(vec, new[] { 2, 0, 3 });
        Assert.Equal(new[] { 30.0, 10.0, 40.0 }, batchVec.ToArray());

        var tensor = new Tensor<double>(new[] { 3, 2, 2 });
        var tSpan = tensor.AsWritableSpan();
        for (int i = 0; i < tSpan.Length; i++) tSpan[i] = i + 1;
        Assert.Equal(4, InputHelper<double, Tensor<double>>.GetInputSize(tensor));

        var batchT = InputHelper<double, Tensor<double>>.GetBatch(tensor, new[] { 2, 0 });
        Assert.Equal(new[] { 2, 2, 2 }, batchT._shape);
        Assert.Equal(9.0, batchT[0, 0, 0]);
        Assert.Equal(12.0, batchT[0, 1, 1]);
        Assert.Equal(1.0, batchT[1, 0, 0]);

        var singleT = InputHelper<double, Tensor<double>>.CreateSingleItemBatch(tensor);
        Assert.Equal(new[] { 1, 3, 2, 2 }, singleT._shape);
        Assert.Equal(12.0, singleT[0, 2, 1, 1]);

        Assert.Equal(2.0, InputHelper<double, Tensor<double>>.GetFeatureValue(tensor, 1));
        Assert.Throws<ArgumentOutOfRangeException>(() => InputHelper<double, Matrix<double>>.GetBatch(mat, new[] { 5 }));
    }

    // -------------------------------------------------------------------------
    // 5. TieBreakArgMax parity tests
    // -------------------------------------------------------------------------

    [Fact]
    public void TieBreakArgMax_AllModes_NaNAndTies_Parity()
    {
        var scores = new Tensor<double>(new[]
        {
            double.NaN, 1.0, 1.0, 0.5,             // NaN first, tie at 1 & 2
            1.0, 3.0, 3.0, double.NaN,             // tie at 1 & 2, NaN last
            double.NaN, double.NaN, double.NaN, double.NaN, // all NaN
            double.NegativeInfinity, double.MinValue, double.MinValue, double.NegativeInfinity,
            -5.0, -5.0, -2.0, -2.0                 // negative tie at 2 & 3
        }, new[] { 5, 4 });

        var cmp = TieBreakArgMax.FirstMaxIndexPerRow(scores, ArgMaxScan.CompareFromFirst);
        Assert.Equal(new[] { 1, 1, 0, 1, 2 }, cmp.ToArray());

        var gtFirst = TieBreakArgMax.FirstMaxIndexPerRow(scores, ArgMaxScan.GreaterThanFromFirst);
        Assert.Equal(new[] { 0, 1, 0, 1, 2 }, gtFirst.ToArray());

        var gtMin = TieBreakArgMax.FirstMaxIndexPerRow(scores, ArgMaxScan.GreaterThanFromMinValue);
        Assert.Equal(new[] { 1, 1, 0, 0, 2 }, gtMin.ToArray());

        var row0 = new Tensor<double>(new[] { 2.0, 5.0, 5.0, 1.0 }, new[] { 4 });
        Assert.Equal(1, TieBreakArgMax.FirstMaxIndex(row0, ArgMaxScan.CompareFromFirst));

        // StableOrder (ascending: NaN first, then smallest, ties in column order)
        var orderData = new Tensor<double>(new[]
        {
            2.0, double.NaN, 1.0, 2.0, double.NaN, double.NegativeInfinity
        }, new[] { 1, 6 });

        var asc = TieBreakArgMax.StableOrder(orderData, descending: false);
        Assert.Equal(new[] { 1, 4, 5, 2, 0, 3 }, asc.ToArray());

        var desc = TieBreakArgMax.StableOrder(orderData, descending: true);
        Assert.Equal(new[] { 0, 3, 2, 5, 1, 4 }, desc.ToArray());

        var small3 = TieBreakArgMax.StableSmallestK(orderData, 3);
        Assert.Equal(new[] { 1, 4, 5 }, small3.ToArray());

        var desc1d = TieBreakArgMax.StableDescendingOrder1D(orderData);
        Assert.Equal(new[] { 0, 3, 2, 5, 1, 4 }, desc1d.ToArray());

        var top3 = TieBreakArgMax.StableTopKDescending(new[] { 2.0, double.NaN, 1.0, 2.0, 5.0 }, 3);
        Assert.Equal(new[] { 4, 0, 3 }, top3);

        // Float check
        var fScores = new Tensor<float>(new[] { float.NaN, 2f, 2f, 1f }, new[] { 1, 4 });
        Assert.Equal(1, TieBreakArgMax.FirstMaxIndexPerRow(fScores, ArgMaxScan.CompareFromFirst).GetFlat(0));
        Assert.Equal(0, TieBreakArgMax.FirstMaxIndexPerRow(fScores, ArgMaxScan.GreaterThanFromFirst).GetFlat(0));
        Assert.Equal(new[] { 1, 2, 3, 0 }, TieBreakArgMax.StableOrder(fScores, descending: true).ToArray());

        // Empty
        var emptyRows = new Tensor<double>(new[] { 0, 4 });
        Assert.Empty(TieBreakArgMax.FirstMaxIndexPerRow(emptyRows).ToArray());
        Assert.Empty(TieBreakArgMax.StableOrder(emptyRows, true).ToArray());
        Assert.Empty(TieBreakArgMax.StableSmallestK(emptyRows, 2).ToArray());
        Assert.Empty(TieBreakArgMax.StableTopKDescending(Array.Empty<double>(), 3));
    }

    // -------------------------------------------------------------------------
    // 6. GradientClippingHelper parity tests
    // -------------------------------------------------------------------------

    [Fact]
    public void GradientClippingHelper_ParityAndEdgeCases()
    {
        var g = new Vector<double>(new[] { 3.0, -4.0 });
        Assert.Equal(5.0, GradientClippingHelper.ComputeNorm(g), 12);

        // Huge/tiny scaling without overflow/underflow
        var huge = new Vector<double>(new[] { 3e200, 4e200 });
        Assert.Equal(5e200, GradientClippingHelper.ComputeNorm(huge), 1e188);

        var tiny = new Vector<double>(new[] { 3e-200, 4e-200 });
        Assert.Equal(5e-200, GradientClippingHelper.ComputeNorm(tiny), 1e-212);

        // NaN and Inf
        var nanVec = new Vector<double>(new[] { 1.0, double.NaN });
        Assert.True(double.IsNaN(GradientClippingHelper.ComputeNorm(nanVec)));
        Assert.False(GradientClippingHelper.ClipByNormInPlace(nanVec.Clone(), 1.0));
        Assert.True(GradientClippingHelper.AreGradientsExploding(nanVec));

        var infVec = new Vector<double>(new[] { 1.0, double.PositiveInfinity });
        Assert.True(double.IsPositiveInfinity(GradientClippingHelper.ComputeNorm(infVec)));
        Assert.False(GradientClippingHelper.ClipByNormInPlace(infVec.Clone(), 1.0));

        // ClipByNormInPlace
        var clipG = new Vector<double>(new[] { 3.0, -4.0 });
        Assert.True(GradientClippingHelper.ClipByNormInPlace(clipG, 2.5));
        Assert.Equal(1.5, clipG[0], 12);
        Assert.Equal(-2.0, clipG[1], 12);
        Assert.False(GradientClippingHelper.ClipByNormInPlace(clipG, 5.0));

        // ClipByValue & ClipByValueInPlace preserving NaN
        var valG = new Vector<double>(new[] { -5.0, 0.5, 5.0, double.NaN });
        var clippedV = GradientClippingHelper.ClipByValue(valG, 1.5);
        Assert.NotNull(clippedV);
        Assert.Equal(-1.5, clippedV[0]);
        Assert.Equal(0.5, clippedV[1]);
        Assert.Equal(1.5, clippedV[2]);
        Assert.True(double.IsNaN(clippedV[3]));

        GradientClippingHelper.ClipByValueInPlace(valG, 1.5);
        Assert.Equal(-1.5, valG[0]);
        Assert.Equal(0.5, valG[1]);
        Assert.Equal(1.5, valG[2]);
        Assert.True(double.IsNaN(valG[3]));

        // ClipByGlobalNorm
        var list = new List<Vector<double>> { new(new[] { 3.0, 0.0 }), new(new[] { 0.0, 4.0 }) };
        var globalClipped = GradientClippingHelper.ClipByGlobalNorm(list, 2.5);
        Assert.NotNull(globalClipped);
        Assert.Equal(1.5, globalClipped[0][0], 12);
        Assert.Equal(2.0, globalClipped[1][1], 12);

        // Float
        var fg = new Vector<float>(new[] { 3f, -4f });
        Assert.True(GradientClippingHelper.ClipByNormInPlace(fg, 2.5));
        Assert.Equal(1.5f, fg[0], 5);
        Assert.Equal(-2.0f, fg[1], 5);
    }

    // -------------------------------------------------------------------------
    // Benchmark harness (median of 7 runs after 2 warmups)
    // -------------------------------------------------------------------------

    [Fact]
    public void Wave5_Benchmarks()
    {
        var rng = new Random(42);
        var engine = new CpuEngine();

        // 1. TensorReductionHelper
        var trA = new Tensor<double>(new[] { 65536 });
        var trB = new Tensor<double>(new[] { 65536 });
        var trASpan = trA.AsWritableSpan();
        var trBSpan = trB.AsWritableSpan();
        for (int i = 0; i < trASpan.Length; i++)
        {
            trASpan[i] = rng.NextDouble() * 2.0 - 1.0;
            trBSpan[i] = rng.NextDouble() * 2.0 - 1.0;
        }

        var bTrAbs = Measure(() => { for (int i = 0; i < 100; i++) _ = TensorReductionHelper.SumAbsoluteAsDouble(engine, trA); });
        var bTrMv = Measure(() => { for (int i = 0; i < 100; i++) _ = TensorReductionHelper.MeanAndPopulationVarianceAsDouble(engine, trA); });
        var bTrDot = Measure(() => { for (int i = 0; i < 100; i++) _ = TensorReductionHelper.DotAsDouble(engine, trA, trB); });
        var bTrFin = Measure(() => { for (int i = 0; i < 200; i++) _ = TensorReductionHelper.AllFinite(engine, trA); });

        // 2. NumericalStabilityHelper
        var nsVec = new Vector<double>(65536);
        var nsSpan = nsVec.AsWritableSpan();
        for (int i = 0; i < nsSpan.Length; i++) nsSpan[i] = rng.NextDouble() * 2.0 - 1.0;
        var nsLogits = new Vector<double>(16384);
        var nsLSpan = nsLogits.AsWritableSpan();
        for (int i = 0; i < nsLSpan.Length; i++) nsLSpan[i] = rng.NextDouble() * 4.0 - 2.0;

        var bNsNonFin = Measure(() => { for (int i = 0; i < 100; i++) _ = NumericalStabilityHelper.ContainsNonFinite(nsVec); });
        var bNsCountNan = Measure(() => { for (int i = 0; i < 100; i++) _ = NumericalStabilityHelper.CountNaN(nsVec); });
        var bNsRepNonFin = Measure(() => { for (int i = 0; i < 50; i++) _ = NumericalStabilityHelper.ReplaceNonFinite(nsVec, 0.0); });
        var bNsSoftmax = Measure(() => { for (int i = 0; i < 50; i++) _ = NumericalStabilityHelper.StableSoftmax(nsLogits); });
        var bNsLogSoftmax = Measure(() => { for (int i = 0; i < 50; i++) _ = NumericalStabilityHelper.StableLogSoftmax(nsLogits); });

        // 3. VectorHelper
        var vhA = new Vector<double>(4096);
        var vhB = new Vector<double>(4096);
        for (int i = 0; i < 4096; i++)
        {
            vhA[i] = rng.NextDouble() * 2.0 - 1.0;
            vhB[i] = rng.NextDouble() * 2.0 - 1.0;
        }
        var vhNorm = vhA.Clone();

        var bVhNorm = Measure(() => { for (int i = 0; i < 500; i++) VectorHelper.NormalizeInPlace(vhNorm); });
        var bVhEuc = Measure(() => { for (int i = 0; i < 1000; i++) _ = VectorHelper.EuclideanDistance(vhA, vhB); });
        var bVhMan = Measure(() => { for (int i = 0; i < 1000; i++) _ = VectorHelper.ManhattanDistance(vhA, vhB); });

        // 4. InputHelper
        var ihMat = new Matrix<double>(1024, 64);
        var ihMSpan = ihMat.AsWritableSpan();
        for (int i = 0; i < ihMSpan.Length; i++) ihMSpan[i] = rng.NextDouble();
        var ihIdx = new int[128];
        for (int i = 0; i < 128; i++) ihIdx[i] = (i * 7) % 1024;
        var ihTensor = new Tensor<double>(new[] { 256, 16, 16 });
        var ihTIdx = new int[64];
        for (int i = 0; i < 64; i++) ihTIdx[i] = (i * 3) % 256;
        var ihSingle = new Tensor<double>(new[] { 64, 64 });

        var bIhMat = Measure(() => { for (int i = 0; i < 200; i++) _ = InputHelper<double, Matrix<double>>.GetBatch(ihMat, ihIdx); });
        var bIhTen = Measure(() => { for (int i = 0; i < 100; i++) _ = InputHelper<double, Tensor<double>>.GetBatch(ihTensor, ihTIdx); });
        var bIhSingle = Measure(() => { for (int i = 0; i < 200; i++) _ = InputHelper<double, Tensor<double>>.CreateSingleItemBatch(ihSingle); });

        // 5. TieBreakArgMax
        var tbScores = new Tensor<double>(new[] { 256, 64 });
        var tbSSpan = tbScores.AsWritableSpan();
        for (int i = 0; i < tbSSpan.Length; i++) tbSSpan[i] = rng.Next(0, 16) * 0.25;
        var tb1D = new Tensor<double>(new[] { 4096 });
        var tb1Span = tb1D.AsWritableSpan();
        for (int i = 0; i < tb1Span.Length; i++) tb1Span[i] = rng.NextDouble();
        var tbSmall = new Tensor<double>(new[] { 32, 64 });
        var tbSmSpan = tbSmall.AsWritableSpan();
        for (int i = 0; i < tbSmSpan.Length; i++) tbSmSpan[i] = rng.Next(0, 16) * 0.25;
        var tbTopKArr = new double[4096];
        for (int i = 0; i < 4096; i++) tbTopKArr[i] = rng.NextDouble();

        var bTbArgMax = Measure(() => { for (int i = 0; i < 100; i++) _ = TieBreakArgMax.FirstMaxIndexPerRow(tbScores, ArgMaxScan.CompareFromFirst); });
        var bTbArgMax1D = Measure(() => { for (int i = 0; i < 200; i++) _ = TieBreakArgMax.FirstMaxIndex(tb1D, ArgMaxScan.CompareFromFirst); });
        var bTbOrder = Measure(() => { for (int i = 0; i < 10; i++) _ = TieBreakArgMax.StableOrder(tbSmall, descending: true); });
        var bTbSmallK = Measure(() => { for (int i = 0; i < 50; i++) _ = TieBreakArgMax.StableSmallestK(tbScores, 8); });
        var bTbTopK = Measure(() => { for (int i = 0; i < 50; i++) _ = TieBreakArgMax.StableTopKDescending(tbTopKArr, 16); });

        // 6. GradientClippingHelper
        var gcVec = nsVec.Clone();
        var gcList = new List<Vector<double>>(8);
        for (int k = 0; k < 8; k++)
        {
            var v = new Vector<double>(16384);
            var vs = v.AsWritableSpan();
            for (int i = 0; i < vs.Length; i++) vs[i] = rng.NextDouble() * 2.0 - 1.0;
            gcList.Add(v);
        }

        var bGcNorm = Measure(() => { for (int i = 0; i < 100; i++) _ = GradientClippingHelper.ComputeNorm(nsVec); });
        var bGcClipNorm = Measure(() =>
        {
            for (int i = 0; i < 100; i++)
            {
                gcVec[0] = 1000.0;
                _ = GradientClippingHelper.ClipByNormInPlace(gcVec, 100.0);
            }
        });
        var bGcClipVal = Measure(() => { for (int i = 0; i < 100; i++) GradientClippingHelper.ClipByValueInPlace(gcVec, 0.5); });
        var bGcGlobal = Measure(() => { for (int i = 0; i < 50; i++) _ = GradientClippingHelper.ClipByGlobalNorm(gcList, 1.0); });

        _output.WriteLine($"BENCH_RESULT|TensorRed.SumAbs(100x,64K)|{bTrAbs.MedianMs:F3} ms|{bTrAbs.AllocBytes:N0} B");
        _output.WriteLine($"BENCH_RESULT|TensorRed.MeanVar(100x,64K)|{bTrMv.MedianMs:F3} ms|{bTrMv.AllocBytes:N0} B");
        _output.WriteLine($"BENCH_RESULT|TensorRed.Dot(100x,64K)|{bTrDot.MedianMs:F3} ms|{bTrDot.AllocBytes:N0} B");
        _output.WriteLine($"BENCH_RESULT|TensorRed.AllFinite(200x,64K)|{bTrFin.MedianMs:F3} ms|{bTrFin.AllocBytes:N0} B");
        _output.WriteLine($"BENCH_RESULT|NumStab.ContainsNonFinite(100x,64K)|{bNsNonFin.MedianMs:F3} ms|{bNsNonFin.AllocBytes:N0} B");
        _output.WriteLine($"BENCH_RESULT|NumStab.CountNaN(100x,64K)|{bNsCountNan.MedianMs:F3} ms|{bNsCountNan.AllocBytes:N0} B");
        _output.WriteLine($"BENCH_RESULT|NumStab.ReplaceNonFinite(50x,64K)|{bNsRepNonFin.MedianMs:F3} ms|{bNsRepNonFin.AllocBytes:N0} B");
        _output.WriteLine($"BENCH_RESULT|NumStab.StableSoftmax(50x,16K)|{bNsSoftmax.MedianMs:F3} ms|{bNsSoftmax.AllocBytes:N0} B");
        _output.WriteLine($"BENCH_RESULT|NumStab.StableLogSoftmax(50x,16K)|{bNsLogSoftmax.MedianMs:F3} ms|{bNsLogSoftmax.AllocBytes:N0} B");
        _output.WriteLine($"BENCH_RESULT|VecHelper.NormalizeInPlace(500x,4K)|{bVhNorm.MedianMs:F3} ms|{bVhNorm.AllocBytes:N0} B");
        _output.WriteLine($"BENCH_RESULT|VecHelper.EuclideanDist(1000x,4K)|{bVhEuc.MedianMs:F3} ms|{bVhEuc.AllocBytes:N0} B");
        _output.WriteLine($"BENCH_RESULT|VecHelper.ManhattanDist(1000x,4K)|{bVhMan.MedianMs:F3} ms|{bVhMan.AllocBytes:N0} B");
        _output.WriteLine($"BENCH_RESULT|InputHelper.GetMatrixBatch(200x,1Kx64->128)|{bIhMat.MedianMs:F3} ms|{bIhMat.AllocBytes:N0} B");
        _output.WriteLine($"BENCH_RESULT|InputHelper.GetTensorBatch(100x,256x16x16->64)|{bIhTen.MedianMs:F3} ms|{bIhTen.AllocBytes:N0} B");
        _output.WriteLine($"BENCH_RESULT|InputHelper.CreateSingleItemTensor(200x,64x64)|{bIhSingle.MedianMs:F3} ms|{bIhSingle.AllocBytes:N0} B");
        _output.WriteLine($"BENCH_RESULT|TieBreak.FirstMaxPerRow(100x,256x64)|{bTbArgMax.MedianMs:F3} ms|{bTbArgMax.AllocBytes:N0} B");
        _output.WriteLine($"BENCH_RESULT|TieBreak.FirstMax1D(200x,4K)|{bTbArgMax1D.MedianMs:F3} ms|{bTbArgMax1D.AllocBytes:N0} B");
        _output.WriteLine($"BENCH_RESULT|TieBreak.StableOrder(10x,32x64)|{bTbOrder.MedianMs:F3} ms|{bTbOrder.AllocBytes:N0} B");
        _output.WriteLine($"BENCH_RESULT|TieBreak.StableSmallestK(50x,256x64,k=8)|{bTbSmallK.MedianMs:F3} ms|{bTbSmallK.AllocBytes:N0} B");
        _output.WriteLine($"BENCH_RESULT|TieBreak.StableTopKDesc(50x,4K,k=16)|{bTbTopK.MedianMs:F3} ms|{bTbTopK.AllocBytes:N0} B");
        _output.WriteLine($"BENCH_RESULT|GradClip.ComputeNorm(100x,64K)|{bGcNorm.MedianMs:F3} ms|{bGcNorm.AllocBytes:N0} B");
        _output.WriteLine($"BENCH_RESULT|GradClip.ClipByNormInPlace(100x,64K)|{bGcClipNorm.MedianMs:F3} ms|{bGcClipNorm.AllocBytes:N0} B");
        _output.WriteLine($"BENCH_RESULT|GradClip.ClipByValueInPlace(100x,64K)|{bGcClipVal.MedianMs:F3} ms|{bGcClipVal.AllocBytes:N0} B");
        _output.WriteLine($"BENCH_RESULT|GradClip.ClipByGlobalNorm(50x,8x16K)|{bGcGlobal.MedianMs:F3} ms|{bGcGlobal.AllocBytes:N0} B");
    }
}
