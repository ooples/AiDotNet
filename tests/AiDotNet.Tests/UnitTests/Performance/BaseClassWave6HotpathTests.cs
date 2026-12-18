using System;
using System.Collections.Generic;
using System.Diagnostics;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Kernels;
using AiDotNet.LinearAlgebra;
using AiDotNet.ReinforcementLearning;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNetTests.UnitTests.Performance;

public class BaseClassWave6HotpathTests
{
    private readonly ITestOutputHelper _output;

    public BaseClassWave6HotpathTests(ITestOutputHelper output)
    {
        _output = output;
    }

    // GC.GetAllocatedBytesForCurrentThread is absent from the net471 reference assembly; there the
    // allocation column reads 0 (unavailable) while timings and the parity Facts still run.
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

    private sealed class CountingDotKernel : IKernelFunction<double>
    {
        public int Calls { get; private set; }

        public double Calculate(Vector<double> x1, Vector<double> x2)
        {
            Calls++;
            double sum = 0.0;
            for (int i = 0; i < x1.Length; i++)
            {
                sum += x1[i] * x2[i];
            }

            return sum;
        }
    }

    // -------------------------------------------------------------------------
    // 1. TensorFiniteness parity tests
    // -------------------------------------------------------------------------

    [Fact]
    public void TensorFiniteness_DoubleAndFloat_ParityAndEdgeCases()
    {
        var engine = new CpuEngine();

        var dEmpty = new Tensor<double>(new[] { 0 });
        Assert.Equal(0, TensorFiniteness.FiniteMask(engine, dEmpty).Length);
        Assert.Equal(0, TensorFiniteness.NonFiniteMask(engine, dEmpty).Length);

        var dVals = new Tensor<double>(new[] { -3.5, 0.0, double.NaN, double.PositiveInfinity, double.NegativeInfinity, 42.0 }, new[] { 2, 3 });
        var dFin = TensorFiniteness.FiniteMask(engine, dVals);
        var dNon = TensorFiniteness.NonFiniteMask(engine, dVals);
        Assert.Equal(new[] { 2, 3 }, dFin.Shape.ToArray());
        double[] expectedFin = { 1, 1, 0, 0, 0, 1 };
        double[] expectedNon = { 0, 0, 1, 1, 1, 0 };
        for (int i = 0; i < 6; i++)
        {
            Assert.Equal(expectedFin[i], dFin.AsSpan()[i]);
            Assert.Equal(expectedNon[i], dNon.AsSpan()[i]);
        }

        var fVals = new Tensor<float>(new[] { 1.0f, float.NaN, float.PositiveInfinity, float.NegativeInfinity, -0.0f }, new[] { 5 });
        var fFin = TensorFiniteness.FiniteMask(engine, fVals);
        var fNon = TensorFiniteness.NonFiniteMask(engine, fVals);
        Assert.Equal(new float[] { 1, 0, 0, 0, 1 }, fFin.ToArray());
        Assert.Equal(new float[] { 0, 1, 1, 1, 0 }, fNon.ToArray());

        // Non-contiguous transposed tensor: Tensor.Transpose returns a strided view (engine.TensorTranspose returns a
        // contiguous copy outside graph mode, which would not reach the layout fallback).
        var transposed = dVals.Transpose(new[] { 1, 0 });
        Assert.False(transposed.IsContiguous);
        var tFin = TensorFiniteness.FiniteMask(engine, transposed);
        Assert.Equal(new[] { 3, 2 }, tFin.Shape.ToArray());
        Assert.Equal(1.0, tFin[0, 0]);
        Assert.Equal(0.0, tFin[0, 1]);
        Assert.Equal(1.0, tFin[1, 0]);
        Assert.Equal(0.0, tFin[1, 1]);
        Assert.Equal(0.0, tFin[2, 0]);
        Assert.Equal(1.0, tFin[2, 1]);
    }

    // -------------------------------------------------------------------------
    // 2. KernelVectorOps parity tests
    // -------------------------------------------------------------------------

    [Fact]
    public void KernelVectorOps_ParityAndEdgeCases()
    {
        var x1 = new Vector<double>(new[] { 0.0, 2.0, 4.0, 1.0, 0.0 });
        var x2 = new Vector<double>(new[] { 0.0, 2.0, 0.0, 3.0, 5.0 });
        // 0/0 skipped, (2-2)^2/4=0, (4-0)^2/4=4, (1-3)^2/4=1, (0-5)^2/5=5 -> 10
        Assert.Equal(10.0, KernelVectorOps<double>.SafeChiSquaredSum(x1, x2), 12);

        var fx1 = new Vector<float>(new[] { 0.0f, 1.0f, 3.0f });
        var fx2 = new Vector<float>(new[] { 0.0f, 3.0f, 1.0f });
        Assert.Equal(2.0f, KernelVectorOps<float>.SafeChiSquaredSum(fx1, fx2), 5);

        // SymmetricGram: empty & call-once-per-pair
        var kernel = new CountingDotKernel();
        Assert.Equal(0, KernelVectorOps<double>.SymmetricGram(kernel, Array.Empty<Vector<double>>()).Rows);

        var pts = new[]
        {
            new Vector<double>(new[] { 1.0, 2.0 }),
            new Vector<double>(new[] { 3.0, 4.0 }),
            new Vector<double>(new[] { -1.0, 5.0 }),
        };
        var gram = KernelVectorOps<double>.SymmetricGram(kernel, pts);
        Assert.Equal(6, kernel.Calls); // 3 diag + 3 upper
        Assert.Equal(3, gram.Rows);
        Assert.Equal(3, gram.Columns);
        Assert.Equal(5.0, gram[0, 0], 12);
        Assert.Equal(11.0, gram[0, 1], 12);
        Assert.Equal(11.0, gram[1, 0], 12);
        Assert.Equal(9.0, gram[0, 2], 12);
        Assert.Equal(9.0, gram[2, 0], 12);
        Assert.Equal(25.0, gram[1, 1], 12);
        Assert.Equal(17.0, gram[1, 2], 12);
        Assert.Equal(17.0, gram[2, 1], 12);
        Assert.Equal(26.0, gram[2, 2], 12);

        // TryCholeskyLogDeterminant: SPD [[4, 2], [2, 3]] -> det = 8 -> log|K| = ln(8)
        var spd = new Matrix<double>(2, 2);
        spd[0, 0] = 4.0; spd[0, 1] = 2.0; spd[1, 0] = 2.0; spd[1, 1] = 3.0;
        Assert.True(KernelVectorOps<double>.TryCholeskyLogDeterminant(spd, 0.5, out double halfLogDet));
        Assert.Equal(0.5 * Math.Log(8.0), halfLogDet, 10);

        var notSpd = new Matrix<double>(2, 2);
        notSpd[0, 0] = 1.0; notSpd[0, 1] = 2.0; notSpd[1, 0] = 2.0; notSpd[1, 1] = 1.0;
        Assert.False(KernelVectorOps<double>.TryCholeskyLogDeterminant(notSpd, 1.0, out _));
    }

    // -------------------------------------------------------------------------
    // 3. BatchCosineSimilarity parity tests
    // -------------------------------------------------------------------------

    private static IEnumerable<Vector<double>> ReusingIterator(double[][] rows)
    {
        var buffer = new Vector<double>(rows[0].Length);
        foreach (var r in rows)
        {
            for (int i = 0; i < r.Length; i++) buffer[i] = r[i];
            yield return buffer;
        }
    }

    [Fact]
    public void BatchCosineSimilarity_ParityAndEdgeCases()
    {
        var q = new Vector<double>(new[] { 1.0, 2.0, 3.0 });
        var cands = new List<Vector<double>>
        {
            new(new[] { 1.0, 2.0, 3.0 }),
            new(new[] { -2.0, -4.0, -6.0 }),
            new(new[] { 0.0, 0.0, 0.0 }),
            new(new[] { 3.0, -1.5, 0.0 }),
            new(new[] { double.NaN, 1.0, 2.0 }),
        };

        var sList = BatchCosineSimilarity.Scores(q, cands);
        Assert.Equal(5, sList.Length);
        Assert.Equal(1.0, sList[0], 12);
        Assert.Equal(-1.0, sList[1], 12);
        Assert.Equal(0.0, sList[2], 12);
        Assert.Equal(0.0, sList[3], 12);
        Assert.Equal(0.0, sList[4], 12);

        // Reusing iterator buffer
        double[][] rawRows = { new[] { 1.0, 2.0, 3.0 }, new[] { -1.0, -2.0, -3.0 } };
        var sReuse = BatchCosineSimilarity.Scores(q, ReusingIterator(rawRows));
        Assert.Equal(1.0, sReuse[0], 12);
        Assert.Equal(-1.0, sReuse[1], 12);

        // RowScores
        var mat = new Tensor<double>(new[] { 1.0, 2.0, 3.0, 0.0, 0.0, 0.0, 3.0, -1.5, 0.0 }, new[] { 3, 3 });
        var rs = BatchCosineSimilarity.RowScores(q, mat);
        Assert.Equal(1.0, rs[0], 12);
        Assert.Equal(0.0, rs[1], 12);
        Assert.Equal(0.0, rs[2], 12);

        // Float overflow widening (1e25^2 overflows float)
        var fq = new Vector<float>(new[] { 1e25f, 0.0f });
        var fc = new[] { new Vector<float>(new[] { 1e25f, 0.0f }), new Vector<float>(new[] { -1e25f, 0.0f }) };
        var fs = BatchCosineSimilarity.Scores(fq, fc);
        Assert.Equal(1.0f, fs[0], 5);
        Assert.Equal(-1.0f, fs[1], 5);

        // Exceptions
        var withNull = new Vector<double>[2];
        withNull[0] = cands[0];
        Assert.Throws<ArgumentNullException>(() => BatchCosineSimilarity.Scores(q, withNull));
        Assert.Throws<ArgumentException>(() => BatchCosineSimilarity.Scores(q, new[] { new Vector<double>(2) }));
    }

    // -------------------------------------------------------------------------
    // 4. OrderedTopKSelection parity tests
    // -------------------------------------------------------------------------

    [Fact]
    public void OrderedTopKSelection_ParityAndTies()
    {
        var engine = new CpuEngine();
        // Ties keep earlier index:
        // row 0: [2, 5, 5, 1, 5] -> ranks: idx1 (5), idx2 (5), idx4 (5), idx0 (2), idx3 (1)
        // row 1: [-inf, 0, +inf, +inf, -inf] -> idx2, idx3, idx1, idx0, idx4
        var scores = new Tensor<double>(new[]
        {
            2.0, 5.0, 5.0, 1.0, 5.0,
            double.NegativeInfinity, 0.0, double.PositiveInfinity, double.PositiveInfinity, double.NegativeInfinity
        }, new[] { 2, 5 });

        var sel = OrderedTopKSelection<double>.Select(engine, scores, 3);
        Assert.Equal(new[] { 2, 3, 5 }, sel.Shape.ToArray());

        int[] expectedR0 = { 1, 2, 4 };
        int[] expectedR1 = { 2, 3, 1 };
        for (int u = 0; u < 3; u++)
        {
            for (int c = 0; c < 5; c++)
            {
                Assert.Equal(c == expectedR0[u] ? 1.0 : 0.0, sel[0, u, c]);
                Assert.Equal(c == expectedR1[u] ? 1.0 : 0.0, sel[1, u, c]);
            }
        }

        // k = n (full ordering)
        var selFull = OrderedTopKSelection<double>.Select(engine, scores, 5);
        Assert.Equal(1.0, selFull[0, 3, 0]);
        Assert.Equal(1.0, selFull[0, 4, 3]);
        Assert.Equal(1.0, selFull[1, 3, 0]);
        Assert.Equal(1.0, selFull[1, 4, 4]);

        // Float parity
        var fScores = new Tensor<float>(new[] { 1.0f, 3.0f, 3.0f, 2.0f }, new[] { 1, 4 });
        var fSel = OrderedTopKSelection<float>.Select(engine, fScores, 2);
        Assert.Equal(1.0f, fSel[0, 0, 1]);
        Assert.Equal(1.0f, fSel[0, 1, 2]);
    }

    // -------------------------------------------------------------------------
    // 5. LinearRecurrence parity tests
    // -------------------------------------------------------------------------

    [Fact]
    public void LinearRecurrence_ParityAcrossBlocks()
    {
        var empty = new Tensor<double>(new[] { 0 });
        Assert.Equal(0, LinearRecurrence<double>.Solve(empty, 0.9, 1.0).Length);
        Assert.Equal(0, LinearRecurrence<double>.DiscountedReturns(empty, 0.9).Length);

        var rng = new Random(123);
        int n = 600; // > 256 block size
        var data = new double[n];
        for (int i = 0; i < n; i++) data[i] = rng.NextDouble() * 2.0 - 1.0;

        double decay = 0.85;
        double initial = 1.75;
        var solved = LinearRecurrence<double>.Solve(new Tensor<double>(data, new[] { n }), decay, initial);
        double expected = initial;
        for (int i = 0; i < n; i++)
        {
            expected = data[i] + decay * expected;
            Assert.Equal(expected, solved[i], 10);
        }

        double gamma = 0.95;
        var returns = LinearRecurrence<double>.DiscountedReturns(new Tensor<double>(data, new[] { n }), gamma);
        double[] expRet = new double[n];
        double g = 0.0;
        for (int i = n - 1; i >= 0; i--)
        {
            g = data[i] + gamma * g;
            expRet[i] = g;
        }
        for (int i = 0; i < n; i++)
        {
            Assert.Equal(expRet[i], returns[i], 10);
        }

        // An active tape disables the direct scalar loop, so these calls run the 256-element blocked engine
        // evaluation: indices 255/256 and 511/512 straddle the block edges where the decayed carry is applied.
        Tensor<double> blockedSolve;
        Tensor<double> blockedReturns;
        using (new GradientTape<double>())
        {
            blockedSolve = LinearRecurrence<double>.Solve(new Tensor<double>(data, new[] { n }), decay, initial);
            blockedReturns = LinearRecurrence<double>.DiscountedReturns(new Tensor<double>(data, new[] { n }), gamma);
        }

        Assert.Equal(new[] { n }, blockedSolve.Shape.ToArray());
        Assert.Equal(new[] { n }, blockedReturns.Shape.ToArray());
        var expSolve = new double[n];
        double s = initial;
        for (int i = 0; i < n; i++)
        {
            s = data[i] + decay * s;
            expSolve[i] = s;
        }

        foreach (int idx in new[] { 0, 255, 256, 511, 512, n - 1 })
        {
            Assert.Equal(expSolve[idx], blockedSolve[idx], 9);
            Assert.Equal(expRet[idx], blockedReturns[idx], 9);
        }

        for (int i = 0; i < n; i++)
        {
            Assert.Equal(expSolve[i], blockedSolve[i], 9);
            Assert.Equal(expRet[i], blockedReturns[i], 9);
        }

        // Float parity
        var fData = new float[] { 1.0f, 2.0f, 3.0f, 4.0f };
        var fRet = LinearRecurrence<float>.DiscountedReturns(new Tensor<float>(fData, new[] { 4 }), 0.5f);
        Assert.Equal(1.0f + 0.5f * (2.0f + 0.5f * (3.0f + 0.5f * 4.0f)), fRet[0], 5);
    }

    // -------------------------------------------------------------------------
    // 6. RLTensorOps parity tests
    // -------------------------------------------------------------------------

    [Fact]
    public void RLTensorOps_ParityAndEdgeCases()
    {
        // ReverseLinearRecurrence
        var inp = new Vector<double>(new[] { 1.0, 2.0, 3.0, 4.0 });
        var coeff = new Vector<double>(new[] { 0.5, 0.0, 0.5, 0.9 });
        var rev = RLTensorOps.ReverseLinearRecurrence(inp, coeff);
        Assert.Equal(2.0, rev[0], 12); // 1 + 0.5 * 2
        Assert.Equal(2.0, rev[1], 12); // 2 + 0.0 * 5
        Assert.Equal(5.0, rev[2], 12); // 3 + 0.5 * 4
        Assert.Equal(4.0, rev[3], 12); // 4

        // GAE
        var rewards = new Vector<double>(new[] { 1.0, 2.0, 3.0, 4.0 });
        var values = new Vector<double>(new[] { 0.5, 1.0, 1.5, 2.0 });
        var nextValues = new Vector<double>(new[] { 1.0, 0.0, 2.0, 0.5 });
        var cuts = new[] { false, true, false, true };
        var (adv, ret) = RLTensorOps.Gae(rewards, values, nextValues, cuts, 0.9, 0.8);
        // step 3: delta = 4 + 0.9*0.5 - 2 = 2.45, adv = 2.45, ret = 4.45
        // step 2: delta = 3 + 0.9*2.0 - 1.5 = 3.3, adv = 3.3 + 0.72*2.45 = 5.064, ret = 6.564
        // step 1: delta = 2 + 0 - 1 = 1.0, cut -> adv = 1.0, ret = 2.0
        // step 0: delta = 1 + 0.9*1.0 - 0.5 = 1.4, adv = 1.4 + 0.72*1.0 = 2.12, ret = 2.62
        Assert.Equal(2.12, adv[0], 10);
        Assert.Equal(1.0, adv[1], 10);
        Assert.Equal(5.064, adv[2], 10);
        Assert.Equal(2.45, adv[3], 10);
        Assert.Equal(2.62, ret[0], 10);
        Assert.Equal(6.564, ret[2], 10);

        // DiscountedReturns
        var dr = RLTensorOps.DiscountedReturns(rewards, nextValues, cuts, 0.9);
        Assert.Equal(4.45, dr[3], 10);
        Assert.Equal(3.0 + 0.9 * 4.45, dr[2], 10);
        Assert.Equal(2.0, dr[1], 10);
        Assert.Equal(1.0 + 0.9 * 2.0, dr[0], 10);

        // ArgMax (strict > from index 0, NaN at 0 stays 0)
        Assert.Equal(1, RLTensorOps.ArgMax(new Vector<double>(new[] { 1.0, 5.0, 5.0, 2.0 })));
        Assert.Equal(0, RLTensorOps.ArgMax(new Vector<double>(new[] { double.NaN, 10.0 })));

        // FirstPositiveIndex
        Assert.Equal(2, RLTensorOps.FirstPositiveIndex(new Vector<double>(new[] { -1.0, 0.0, 0.5, 2.0 }), 0.0, out bool found));
        Assert.True(found);
        Assert.Equal(0, RLTensorOps.FirstPositiveIndex(new Vector<double>(new[] { -1.0, double.NaN, 0.0 }), 0.0, out found));
        Assert.False(found);

        // AllEqual & SameValues
        var ops = MathHelper.GetNumericOperations<double>();
        Assert.True(RLTensorOps.AllEqual(new Vector<double>(new[] { 3.0, 3.0, 3.0 }), ops));
        Assert.False(RLTensorOps.AllEqual(new Vector<double>(new[] { 3.0, double.NaN, 3.0 }), ops));
        Assert.True(RLTensorOps.SameValues(new Vector<double>(new[] { 1.0, 2.0 }), new Vector<double>(new[] { 1.0, 2.0 })));
        Assert.False(RLTensorOps.SameValues(new Vector<double>(new[] { 1.0, double.NaN }), new Vector<double>(new[] { 1.0, double.NaN })));

        // SampleFromCdf
        var probs = new Vector<double>(new[] { 0.2, 0.3, 0.5 });
        Assert.Equal(0, RLTensorOps.SampleFromCdf(probs, 0.2, 99, strict: false));
        Assert.Equal(1, RLTensorOps.SampleFromCdf(probs, 0.2, 99, strict: true));
        Assert.Equal(99, RLTensorOps.SampleFromCdf(probs, 1.1, 99, strict: false));

        // StableSoftmax & LogSoftmaxAt
        var logits = new Vector<double>(new[] { 1.0, 2.0, 3.0 });
        var sm = RLTensorOps.StableSoftmax(logits);
        Assert.Equal(1.0, sm[0] + sm[1] + sm[2], 12);
        Assert.Equal(Math.Log(sm[1]), RLTensorOps.LogSoftmaxAt(logits, 1), 12);
        double zSm = Math.Exp(-2.0) + Math.Exp(-1.0) + 1.0;
        Assert.Equal(3, sm.Length);
        Assert.Equal(Math.Exp(-2.0) / zSm, sm[0], 12);
        Assert.Equal(Math.Exp(-1.0) / zSm, sm[1], 12);
        Assert.Equal(1.0 / zSm, sm[2], 12);
        Assert.Equal(-1.0 - Math.Log(zSm), RLTensorOps.LogSoftmaxAt(logits, 1), 12);

        // GaussianLogProb & SquashedGaussianLogProb
        var mean = new Vector<double>(new[] { 0.0, 1.0 });
        var logStd = new Vector<double>(new[] { 0.0, Math.Log(2.0) });
        var act = new Vector<double>(new[] { 0.0, 1.0 });
        double expGlp = -0.5 * Math.Log(2.0 * Math.PI) * 2 - Math.Log(2.0);
        Assert.Equal(expGlp, RLTensorOps.GaussianLogProb(mean, logStd, act), 12);
        // One standard deviation from the mean in each component adds -0.5 * z^2 = -0.5 twice.
        var actOff = new Vector<double>(new[] { 1.0, 3.0 });
        Assert.Equal(expGlp - 1.0, RLTensorOps.GaussianLogProb(mean, logStd, actOff), 12);

        // TdTargets & SoftUpdate
        var td = RLTensorOps.TdTargets(
            new Vector<double>(new[] { 1.0, 2.0 }),
            new Vector<double>(new[] { 10.0, 20.0 }),
            new[] { true, false },
            0.5);
        Assert.Equal(1.0, td[0], 12);
        Assert.Equal(12.0, td[1], 12);

        var su = RLTensorOps.SoftUpdate(new Vector<double>(new[] { 10.0, 20.0 }), new Vector<double>(new[] { 0.0, 4.0 }), 0.25);
        Assert.Equal(2.5, su[0], 12);
        Assert.Equal(8.0, su[1], 12);

        // PickPerRow, FirstColumn, FirstValue
        var q = new Tensor<double>(new[] { 1.0, 2.0, 3.0, 4.0, 5.0, 6.0 }, new[] { 2, 3 });
        Assert.Equal(1.0, RLTensorOps.FirstValue(q));
        var picked = RLTensorOps.PickPerRow(q, 2, 3, new[] { 2, 0 });
        Assert.Equal(3.0, picked[0]);
        Assert.Equal(4.0, picked[1]);
        var fc = RLTensorOps.FirstColumn(q, 2);
        Assert.Equal(1.0, fc[0]);
        Assert.Equal(4.0, fc[1]);

        // DiscountPowers & DiscountedSum
        var dp = RLTensorOps.DiscountPowers(0.5, 4);
        Assert.Equal(new[] { 1.0, 0.5, 0.25, 0.125 }, dp.ToArray());
        double ds = RLTensorOps.DiscountedSum(new Vector<double>(new[] { 2.0, 4.0, 8.0 }), 0.5, out double nextD);
        Assert.Equal(6.0, ds, 12);
        Assert.Equal(0.125, nextD, 12);

        // ArgMaxAbove & AnyGreaterThan
        Assert.True(RLTensorOps.AnyGreaterThan(new Vector<double>(new[] { double.NaN, 1.5, 0.5 }), 1.0));
        Assert.False(RLTensorOps.AnyGreaterThan(new Vector<double>(new[] { double.NaN, 1.0 }), 1.0));
        Assert.Equal(2, RLTensorOps.ArgMaxAbove(new Vector<double>(new[] { double.NaN, 1.0, 3.0, 3.0 }), 1.0, out double best));
        Assert.Equal(3.0, best);
        Assert.Equal(0, RLTensorOps.ArgMaxAbove(new Vector<double>(new[] { double.NaN, 0.5 }), 1.0, out best));
        Assert.Equal(1.0, best);

        // Concat & StackRows & AddScaledToRow & LinearQValue & FrobeniusNorm
        var cat = RLTensorOps.Concat(new Vector<double>(new[] { 1.0, 2.0 }), new Vector<double>(new[] { 3.0 }));
        Assert.Equal(new[] { 1.0, 2.0, 3.0 }, cat.ToArray());
        var stacked = RLTensorOps.StackRows(new[] { new Vector<double>(new[] { 1.0, 2.0 }), new Vector<double>(new[] { 3.0, 4.0 }) });
        Assert.Equal(new[] { 2, 2 }, stacked.Shape.ToArray());
        Assert.Equal(new[] { 1.0, 2.0, 3.0, 4.0 }, stacked.ToArray());

        var w = new Matrix<double>(2, 2);
        w[0, 0] = 3.0; w[0, 1] = 4.0;
        Assert.Equal(5.0, RLTensorOps.FrobeniusNorm(w), 12);
        Assert.Equal(11.0, RLTensorOps.LinearQValue(w, 0, new Vector<double>(new[] { 1.0, 2.0, 99.0 })), 12);
        RLTensorOps.AddScaledToRow(w, 1, new Vector<double>(new[] { 2.0, 3.0, 99.0 }), 0.5);
        Assert.Equal(1.0, w[1, 0], 12);
        Assert.Equal(1.5, w[1, 1], 12);
    }

    // -------------------------------------------------------------------------
    // Benchmark harness (median of 7 runs after 2 warmups)
    // -------------------------------------------------------------------------

    [Fact]
    public void Wave6_Benchmarks()
    {
        var engine = new CpuEngine();
        var rng = new Random(42);

        // 1. TensorFiniteness
        var tfData = new Tensor<double>(new[] { 256, 256 });
        var tfSpan = tfData.AsWritableSpan();
        for (int i = 0; i < tfSpan.Length; i++) tfSpan[i] = i % 97 == 0 ? double.NaN : rng.NextDouble();
        var bTfFin = Measure(() => { for (int i = 0; i < 50; i++) _ = TensorFiniteness.FiniteMask(engine, tfData); });
        var bTfNon = Measure(() => { for (int i = 0; i < 50; i++) _ = TensorFiniteness.NonFiniteMask(engine, tfData); });

        // 2. KernelVectorOps
        var kv1 = new Vector<double>(4096);
        var kv2 = new Vector<double>(4096);
        for (int i = 0; i < 4096; i++) { kv1[i] = rng.NextDouble(); kv2[i] = rng.NextDouble(); }
        var bKvChi = Measure(() => { for (int i = 0; i < 100; i++) _ = KernelVectorOps<double>.SafeChiSquaredSum(kv1, kv2); });

        var gramPts = new Vector<double>[64];
        for (int i = 0; i < 64; i++)
        {
            gramPts[i] = new Vector<double>(16);
            for (int j = 0; j < 16; j++) gramPts[i][j] = rng.NextDouble();
        }
        var dotKernel = new CountingDotKernel();
        var bKvGram = Measure(() => { for (int i = 0; i < 10; i++) _ = KernelVectorOps<double>.SymmetricGram(dotKernel, gramPts); });

        // 3. BatchCosineSimilarity
        var bcQuery = new Vector<double>(128);
        for (int i = 0; i < 128; i++) bcQuery[i] = rng.NextDouble() - 0.5;
        var bcCands = new List<Vector<double>>(256);
        var bcMat = new Tensor<double>(new[] { 256, 128 });
        var bcMatSpan = bcMat.AsWritableSpan();
        for (int r = 0; r < 256; r++)
        {
            var v = new Vector<double>(128);
            for (int c = 0; c < 128; c++)
            {
                double val = rng.NextDouble() - 0.5;
                v[c] = val;
                bcMatSpan[r * 128 + c] = val;
            }
            bcCands.Add(v);
        }
        var bBcScores = Measure(() => { for (int i = 0; i < 20; i++) _ = BatchCosineSimilarity.Scores(bcQuery, bcCands); });
        var bBcRows = Measure(() => { for (int i = 0; i < 20; i++) _ = BatchCosineSimilarity.RowScores(bcQuery, bcMat); });

        // 4. OrderedTopKSelection
        var otkScores = new Tensor<double>(new[] { 16, 64 });
        var otkSpan = otkScores.AsWritableSpan();
        for (int i = 0; i < otkSpan.Length; i++) otkSpan[i] = rng.NextDouble();
        var bOtk = Measure(() => { for (int i = 0; i < 10; i++) _ = OrderedTopKSelection<double>.Select(engine, otkScores, 8); });

        // 5. LinearRecurrence
        var lrDrive = new Tensor<double>(new[] { 2048 });
        var lrSpan = lrDrive.AsWritableSpan();
        for (int i = 0; i < lrSpan.Length; i++) lrSpan[i] = rng.NextDouble() - 0.5;
        var bLrSolve = Measure(() => { for (int i = 0; i < 20; i++) _ = LinearRecurrence<double>.Solve(lrDrive, 0.99, 0.0); });
        var bLrDisc = Measure(() => { for (int i = 0; i < 20; i++) _ = LinearRecurrence<double>.DiscountedReturns(lrDrive, 0.99); });

        // 6. RLTensorOps
        int rlN = 256;
        var rlRew = new Vector<double>(rlN);
        var rlVal = new Vector<double>(rlN);
        var rlNext = new Vector<double>(rlN);
        var rlCuts = new bool[rlN];
        for (int i = 0; i < rlN; i++)
        {
            rlRew[i] = rng.NextDouble();
            rlVal[i] = rng.NextDouble();
            rlNext[i] = rng.NextDouble();
            rlCuts[i] = (i % 64) == 63;
        }
        var bRlGae = Measure(() => { for (int i = 0; i < 20; i++) _ = RLTensorOps.Gae(rlRew, rlVal, rlNext, rlCuts, 0.99, 0.95); });
        var bRlDisc = Measure(() => { for (int i = 0; i < 20; i++) _ = RLTensorOps.DiscountedReturns(rlRew, rlNext, rlCuts, 0.99); });

        var rlLogits = new Vector<double>(256);
        var rlProbs = new Vector<double>(256);
        for (int i = 0; i < 256; i++) { rlLogits[i] = rng.NextDouble(); rlProbs[i] = 1.0 / 256.0; }
        var bRlArgMax = Measure(() => { for (int i = 0; i < 1000; i++) _ = RLTensorOps.ArgMax(rlLogits); });
        var bRlCdf = Measure(() => { for (int i = 0; i < 500; i++) _ = RLTensorOps.SampleFromCdf(rlProbs, 0.73, 255); });
        var bRlLogSm = Measure(() => { for (int i = 0; i < 500; i++) _ = RLTensorOps.LogSoftmaxAt(rlLogits, 12); });
        var bRlSoft = Measure(() => { for (int i = 0; i < 500; i++) _ = RLTensorOps.StableSoftmax(rlLogits); });

        var rlSrc = new Vector<double>(16384);
        var rlDst = new Vector<double>(16384);
        var bRlPolyak = Measure(() => { for (int i = 0; i < 200; i++) _ = RLTensorOps.SoftUpdate(rlSrc, rlDst, 0.005); });

        _output.WriteLine($"BENCH_RESULT|TensorFiniteness.FiniteMask(50x,64K)|{bTfFin.MedianMs:F3} ms|{bTfFin.AllocBytes:N0} B");
        _output.WriteLine($"BENCH_RESULT|TensorFiniteness.NonFiniteMask(50x,64K)|{bTfNon.MedianMs:F3} ms|{bTfNon.AllocBytes:N0} B");
        _output.WriteLine($"BENCH_RESULT|KernelVectorOps.SafeChiSq(100x,4K)|{bKvChi.MedianMs:F3} ms|{bKvChi.AllocBytes:N0} B");
        _output.WriteLine($"BENCH_RESULT|KernelVectorOps.SymmetricGram(10x,64x16)|{bKvGram.MedianMs:F3} ms|{bKvGram.AllocBytes:N0} B");
        _output.WriteLine($"BENCH_RESULT|BatchCosine.Scores(20x,256x128)|{bBcScores.MedianMs:F3} ms|{bBcScores.AllocBytes:N0} B");
        _output.WriteLine($"BENCH_RESULT|BatchCosine.RowScores(20x,256x128)|{bBcRows.MedianMs:F3} ms|{bBcRows.AllocBytes:N0} B");
        _output.WriteLine($"BENCH_RESULT|OrderedTopK.Select(10x,16x64,k=8)|{bOtk.MedianMs:F3} ms|{bOtk.AllocBytes:N0} B");
        _output.WriteLine($"BENCH_RESULT|LinearRecurrence.Solve(20x,2048)|{bLrSolve.MedianMs:F3} ms|{bLrSolve.AllocBytes:N0} B");
        _output.WriteLine($"BENCH_RESULT|LinearRecurrence.DiscReturns(20x,2048)|{bLrDisc.MedianMs:F3} ms|{bLrDisc.AllocBytes:N0} B");
        _output.WriteLine($"BENCH_RESULT|RLTensorOps.Gae(20x,256)|{bRlGae.MedianMs:F3} ms|{bRlGae.AllocBytes:N0} B");
        _output.WriteLine($"BENCH_RESULT|RLTensorOps.DiscReturns(20x,256)|{bRlDisc.MedianMs:F3} ms|{bRlDisc.AllocBytes:N0} B");
        _output.WriteLine($"BENCH_RESULT|RLTensorOps.ArgMax(1000x,256)|{bRlArgMax.MedianMs:F3} ms|{bRlArgMax.AllocBytes:N0} B");
        _output.WriteLine($"BENCH_RESULT|RLTensorOps.SampleFromCdf(500x,256)|{bRlCdf.MedianMs:F3} ms|{bRlCdf.AllocBytes:N0} B");
        _output.WriteLine($"BENCH_RESULT|RLTensorOps.LogSoftmaxAt(500x,256)|{bRlLogSm.MedianMs:F3} ms|{bRlLogSm.AllocBytes:N0} B");
        _output.WriteLine($"BENCH_RESULT|RLTensorOps.StableSoftmax(500x,256)|{bRlSoft.MedianMs:F3} ms|{bRlSoft.AllocBytes:N0} B");
        _output.WriteLine($"BENCH_RESULT|RLTensorOps.SoftUpdate(200x,16K)|{bRlPolyak.MedianMs:F3} ms|{bRlPolyak.AllocBytes:N0} B");
    }
}
