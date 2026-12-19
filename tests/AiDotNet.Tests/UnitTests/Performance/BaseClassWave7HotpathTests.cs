using System;
using System.Collections.Generic;
using System.Diagnostics;
using AiDotNet.Helpers;
using AiDotNet.LinearAlgebra;
using AiDotNet.Solvers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNetTests.UnitTests.Performance;

public class BaseClassWave7HotpathTests
{
    private readonly ITestOutputHelper _output;

    public BaseClassWave7HotpathTests(ITestOutputHelper output)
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

    // -------------------------------------------------------------------------
    // 1. EpisodicRecurrence parity tests
    // -------------------------------------------------------------------------

    [Fact]
    public void EpisodicRecurrence_DoubleAndFloat_ParityAndEdgeCases()
    {
        var empty = new Tensor<double>(new[] { 0 });
        var term0 = new Tensor<double>(new[] { 0.0 }, new[] { 1 });
        Assert.Equal(0, EpisodicRecurrence<double>.SolveBackward(empty, empty, 0.99, term0).Length);

        var rng = new Random(17);
        int n = 600; // Spans multiple 256-step blocks
        var driveArr = new double[n];
        var doneArr = new double[n];
        var expected = new double[n];
        for (int i = 0; i < n; i++)
        {
            driveArr[i] = rng.NextDouble() * 4.0 - 2.0;
            doneArr[i] = rng.NextDouble() < 0.08 ? 1.0 : 0.0;
        }

        double decay = 0.95;
        double carry = 1.25;
        for (int t = n - 1; t >= 0; t--)
        {
            carry = doneArr[t] != 0.0 ? driveArr[t] : driveArr[t] + decay * carry;
            expected[t] = carry;
        }

        var actualD = EpisodicRecurrence<double>.SolveBackward(
            new Tensor<double>(driveArr, new[] { n }),
            new Tensor<double>(doneArr, new[] { n }),
            decay,
            new Tensor<double>(new[] { 1.25 }, new[] { 1 }));

        Assert.Equal(new[] { n }, actualD.Shape.ToArray());
        var spanD = actualD.AsSpan();
        for (int i = 0; i < n; i++)
        {
            Assert.Equal(expected[i], spanD[i], 10);
        }

        // An active tape disables the direct scalar loop, so this call runs the 256-step blocked engine
        // evaluation (blocks [344,600), [88,344), [0,88)); the carry crosses the edges at 343/344 and 87/88.
        Tensor<double> blockedD;
        using (new GradientTape<double>())
        {
            blockedD = EpisodicRecurrence<double>.SolveBackward(
                new Tensor<double>(driveArr, new[] { n }),
                new Tensor<double>(doneArr, new[] { n }),
                decay,
                new Tensor<double>(new[] { 1.25 }, new[] { 1 }));
        }

        Assert.Equal(new[] { n }, blockedD.Shape.ToArray());
        foreach (int idx in new[] { 0, 87, 88, 343, 344, n - 1 })
        {
            Assert.Equal(expected[idx], blockedD.GetFlat(idx), 9);
        }

        for (int i = 0; i < n; i++)
        {
            Assert.Equal(expected[i], blockedD.GetFlat(i), 9);
        }

        // Float parity
        var driveF = new float[n];
        var doneF = new float[n];
        for (int i = 0; i < n; i++)
        {
            driveF[i] = (float)driveArr[i];
            doneF[i] = (float)doneArr[i];
        }

        var actualF = EpisodicRecurrence<float>.SolveBackward(
            new Tensor<float>(driveF, new[] { n }),
            new Tensor<float>(doneF, new[] { n }),
            (float)decay,
            new Tensor<float>(new[] { 1.25f }, new[] { 1 }));

        var spanF = actualF.AsSpan();
        for (int i = 0; i < n; i++)
        {
            Assert.Equal((float)expected[i], spanF[i], 3);
        }

        // Last step done ignores terminal carry
        var lastDone = EpisodicRecurrence<double>.SolveBackward(
            new Tensor<double>(new[] { 1.0, 2.0, 3.0 }, new[] { 3 }),
            new Tensor<double>(new[] { 0.0, 0.0, 1.0 }, new[] { 3 }),
            0.5,
            new Tensor<double>(new[] { 100.0 }, new[] { 1 }));
        Assert.Equal(2.75, lastDone.GetFlat(0), 12);
        Assert.Equal(3.5, lastDone.GetFlat(1), 12);
        Assert.Equal(3.0, lastDone.GetFlat(2), 12);
    }

    // -------------------------------------------------------------------------
    // 2. SamplingHelper parity tests
    // -------------------------------------------------------------------------

    [Fact]
    public void SamplingHelper_ParityAndEdgeCases()
    {
        try
        {
            SamplingHelper.SetSeed(12345);
            Assert.Empty(SamplingHelper.SampleWithoutReplacement(10, 0));
            Assert.Empty(SamplingHelper.SampleWithReplacement(10, 0));

            Assert.Throws<ArgumentException>(() => SamplingHelper.SampleWithoutReplacement(5, 6));

            var full = SamplingHelper.SampleWithoutReplacement(100, 100);
            Assert.Equal(100, full.Length);
            var seen = new HashSet<int>(full);
            Assert.Equal(100, seen.Count);
            foreach (int v in full)
            {
                Assert.InRange(v, 0, 99);
            }

            // The full-population branch is a seeded Fisher-Yates shuffle of 0..n-1: replay it independently.
            var fullRng = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(12345);
            var expectedFull = new int[100];
            for (int i = 0; i < 100; i++) expectedFull[i] = i;
            for (int i = 99; i > 0; i--)
            {
                int j = fullRng.Next(i + 1);
                int tmp = expectedFull[i];
                expectedFull[i] = expectedFull[j];
                expectedFull[j] = tmp;
            }

            Assert.Equal(expectedFull, full);
            bool isIdentity = true;
            for (int i = 0; i < 100; i++) isIdentity &= full[i] == i;
            Assert.False(isIdentity, "seeded shuffle returned the identity permutation");

            SamplingHelper.SetSeed(99);
            var sub1 = SamplingHelper.SampleWithoutReplacement(500, 120);
            SamplingHelper.SetSeed(99);
            var sub2 = SamplingHelper.SampleWithoutReplacement(500, 120);
            Assert.Equal(sub1, sub2);
            Assert.Equal(120, new HashSet<int>(sub1).Count);
            foreach (int v in sub1)
            {
                Assert.InRange(v, 0, 499);
            }

            // The partial branch draws from the shrinking pool (swap-with-last): replay it independently.
            var subRng = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(99);
            var pool = new int[500];
            for (int i = 0; i < 500; i++) pool[i] = i;
            var expectedSub = new int[120];
            for (int i = 0; i < 120; i++)
            {
                int remaining = 500 - i;
                int index = subRng.Next(remaining);
                expectedSub[i] = pool[index];
                pool[index] = pool[remaining - 1];
            }

            Assert.Equal(expectedSub, sub1);

            var data = new int[50];
            for (int i = 0; i < data.Length; i++) data[i] = i * 3 + 1;

            SamplingHelper.SetSeed(77);
            var b1 = SamplingHelper.CreateBootstrapSamples(data, 5, 20);
            SamplingHelper.SetSeed(77);
            var b2 = SamplingHelper.CreateBootstrapSamples(data, 5, 20);
            Assert.Equal(5, b1.Count);
            var bootRng = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(77);
            for (int i = 0; i < 5; i++)
            {
                Assert.Equal(b1[i], b2[i]);
                Assert.Equal(20, b1[i].Length);
                var expectedSample = new int[20];
                for (int j = 0; j < 20; j++) expectedSample[j] = data[bootRng.Next(data.Length)];
                Assert.Equal(expectedSample, b1[i]);
            }

            // With replacement: a population of one can only repeat index 0, and seeded draws follow Next(n).
            Assert.Equal(new[] { 0, 0, 0 }, SamplingHelper.SampleWithReplacement(1, 3));
            SamplingHelper.SetSeed(5);
            var withRep = SamplingHelper.SampleWithReplacement(10, 8);
            var repRng = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(5);
            var expectedRep = new int[8];
            for (int i = 0; i < 8; i++) expectedRep[i] = repRng.Next(10);
            Assert.Equal(expectedRep, withRep);

            // Empty bootstrap
            Assert.Empty(SamplingHelper.CreateBootstrapSamples(data, 0, 10));
        }
        finally
        {
            SamplingHelper.ClearSeed();
        }
    }

    // -------------------------------------------------------------------------
    // 3. DataAggregationHelper parity tests
    // -------------------------------------------------------------------------

    [Fact]
    public void DataAggregationHelper_MatrixVectorTensor_Parity()
    {
        // Matrices
        var m1 = new Matrix<double>(2, 3);
        var m2 = new Matrix<double>(3, 3);
        int val = 1;
        for (int r = 0; r < 2; r++)
            for (int c = 0; c < 3; c++)
                m1[r, c] = val++;
        for (int r = 0; r < 3; r++)
            for (int c = 0; c < 3; c++)
                m2[r, c] = val++;

        var aggM = DataAggregationHelper.Aggregate<double, Matrix<double>>(new List<Matrix<double>> { m1, m2 }, "m");
        Assert.Equal(5, aggM.Rows);
        Assert.Equal(3, aggM.Columns);
        val = 1;
        for (int r = 0; r < 5; r++)
            for (int c = 0; c < 3; c++)
                Assert.Equal(val++, aggM[r, c]);

        // Vectors
        var v1 = new Vector<float>(new[] { 1f, 2f });
        var v2 = new Vector<float>(new[] { 3f, 4f, 5f });
        var aggV = DataAggregationHelper.Aggregate<float, Vector<float>>(new List<Vector<float>> { v1, v2 }, "v");
        Assert.Equal(new[] { 1f, 2f, 3f, 4f, 5f }, aggV.ToArray());

        // Tensors
        var t1 = new Tensor<double>(new[] { 1.0, 2.0, 3.0, 4.0 }, new[] { 2, 2 });
        var t2 = new Tensor<double>(new[] { 5.0, 6.0 }, new[] { 1, 2 });
        var aggT = DataAggregationHelper.Aggregate<double, Tensor<double>>(new List<Tensor<double>> { t1, t2 }, "t");
        Assert.Equal(new[] { 3, 2 }, aggT.Shape.ToArray());
        Assert.Equal(new[] { 1.0, 2.0, 3.0, 4.0, 5.0, 6.0 }, aggT.ToArray());

        // Mismatch throws
        Assert.Throws<ArgumentException>(() =>
            DataAggregationHelper.Aggregate<double, Matrix<double>>(new List<Matrix<double>> { m1, new Matrix<double>(1, 4) }, "m"));
        Assert.Throws<InvalidOperationException>(() =>
            DataAggregationHelper.Aggregate<double, Matrix<double>>(new List<Matrix<double>>(), "m"));
    }

    // -------------------------------------------------------------------------
    // 4. DiffusionNoiseHelper parity tests
    // -------------------------------------------------------------------------

    [Fact]
    public void DiffusionNoiseHelper_DoubleAndFloat_Parity()
    {
        var sig = new Tensor<double>(new[] { 1.0, -2.0, 3.0, 4.0 }, new[] { 2, 2 });
        var noi = new Tensor<double>(new[] { 0.5, 1.5, -1.0, 2.0 }, new[] { 4 });

        var added = DiffusionNoiseHelper<double>.AddNoise(sig, noi, 0.8, 0.6);
        Assert.Equal(new[] { 2, 2 }, added.Shape.ToArray());
        Assert.Equal(1.1, added.GetFlat(0), 12);
        Assert.Equal(-0.7, added.GetFlat(1), 12);
        Assert.Equal(1.8, added.GetFlat(2), 12);
        Assert.Equal(4.4, added.GetFlat(3), 12);

        var lerped = DiffusionNoiseHelper<double>.LerpNoise(sig, noi, 0.25);
        Assert.Equal(0.875, lerped.GetFlat(0), 12);
        Assert.Equal(-1.125, lerped.GetFlat(1), 12);

        // Orthogonal vectors slerp at t=0.5 -> (1/sqrt(2), 1/sqrt(2))
        var u = new Tensor<double>(new[] { 1.0, 0.0 }, new[] { 2 });
        var v = new Tensor<double>(new[] { 0.0, 1.0 }, new[] { 2 });
        var slerp = DiffusionNoiseHelper<double>.SlerpNoise(u, v, 0.5);
        Assert.Equal(Math.Sqrt(0.5), slerp.GetFlat(0), 6);
        Assert.Equal(Math.Sqrt(0.5), slerp.GetFlat(1), 6);

        // Nearly parallel slerp falls back to lerp
        var vNear = new Tensor<double>(new[] { 1.0, 1e-12 }, new[] { 2 });
        var slerpNear = DiffusionNoiseHelper<double>.SlerpNoise(u, vNear, 0.5);
        Assert.Equal(1.0, slerpNear.GetFlat(0), 6);

        // Timestep embeddings
        var emb = DiffusionNoiseHelper<double>.ComputeTimestepEmbeddings(new[] { 0, 100 }, 4);
        Assert.Equal(new[] { 2, 4 }, emb.Shape.ToArray());
        Assert.Equal(0.0, emb[0, 0], 12);
        Assert.Equal(0.0, emb[0, 1], 12);
        Assert.Equal(1.0, emb[0, 2], 12);
        Assert.Equal(1.0, emb[0, 3], 12);
        double f0 = 1.0;
        double f1 = Math.Exp(-Math.Log(10000.0));
        Assert.Equal(Math.Sin(100.0 * f0), emb[1, 0], 12);
        Assert.Equal(Math.Sin(100.0 * f1), emb[1, 1], 12);
        Assert.Equal(Math.Cos(100.0 * f0), emb[1, 2], 12);
        Assert.Equal(Math.Cos(100.0 * f1), emb[1, 3], 12);

        var embSingle = DiffusionNoiseHelper<float>.ComputeTimestepEmbedding(100, 4);
        Assert.Equal((float)Math.Sin(100.0 * f0), embSingle[0], 5);
        Assert.Equal((float)Math.Cos(100.0 * f1), embSingle[3], 5);
    }

    // -------------------------------------------------------------------------
    // 5. PolicyDistributionHelper parity tests
    // -------------------------------------------------------------------------

    [Fact]
    public void PolicyDistributionHelper_DiscreteAndGaussian_Parity()
    {
        var engine = new CpuEngine();
        var logits = new Tensor<double>(new[] { 1.0, 2.0, 3.0, -1.0, 0.0, double.NegativeInfinity }, new[] { 2, 3 });
        var lp = PolicyDistributionHelper<double>.ComputeDiscreteLogProb(engine, logits, new[] { 2, 1 });
        Assert.Equal(new[] { 2 }, lp.Shape.ToArray());

        double lse0 = 3.0 + Math.Log(Math.Exp(-2.0) + Math.Exp(-1.0) + 1.0);
        double lse1 = 0.0 + Math.Log(Math.Exp(-1.0) + 1.0);
        Assert.Equal(3.0 - lse0, lp.GetFlat(0), 10);
        Assert.Equal(0.0 - lse1, lp.GetFlat(1), 10);

        var ent = PolicyDistributionHelper<double>.ComputeDiscreteEntropy(engine, logits);
        Assert.Equal(new[] { 2 }, ent.Shape.ToArray());
        double p00 = Math.Exp(1.0 - lse0), p01 = Math.Exp(2.0 - lse0), p02 = Math.Exp(3.0 - lse0);
        double expectedEnt0 = -(p00 * (1.0 - lse0) + p01 * (2.0 - lse0) + p02 * (3.0 - lse0));
        double p10 = Math.Exp(-1.0 - lse1), p11 = Math.Exp(0.0 - lse1);
        double expectedEnt1 = -(p10 * (-1.0 - lse1) + p11 * (0.0 - lse1));
        Assert.Equal(expectedEnt0, ent.GetFlat(0), 10);
        Assert.Equal(expectedEnt1, ent.GetFlat(1), 10);

        // Gaussian & squashed Gaussian
        var means = new Tensor<double>(new[] { 0.5, -0.5, 1.0, 0.0 }, new[] { 2, 2 });
        var logStds = new Tensor<double>(new[] { 0.0, -0.5, 0.2, -1.0 }, new[] { 2, 2 });
        var actions = new Tensor<double>(new[] { 0.25, 0.1, 0.8, -0.3 }, new[] { 2, 2 });

        var gLp = PolicyDistributionHelper<double>.ComputeGaussianLogProb(engine, means, logStds, actions);
        Assert.Equal(new[] { 2 }, gLp.Shape.ToArray());
        double c = -0.5 * Math.Log(2.0 * Math.PI);
        var expG = new double[2];
        for (int row = 0; row < 2; row++)
        {
            for (int j = 0; j < 2; j++)
            {
                double std = Math.Exp(logStds[row, j]) + 1e-8;
                double z = (actions[row, j] - means[row, j]) / std;
                expG[row] += -0.5 * z * z - logStds[row, j] + c;
            }

            Assert.Equal(expG[row], gLp.GetFlat(row), 10);
        }

        var gEnt = PolicyDistributionHelper<double>.ComputeGaussianEntropy(engine, logStds);
        Assert.Equal(new[] { 2 }, gEnt.Shape.ToArray());
        double ec = 0.5 * (1.0 + Math.Log(2.0 * Math.PI));
        for (int row = 0; row < 2; row++)
        {
            Assert.Equal(2 * ec + logStds[row, 0] + logStds[row, 1], gEnt.GetFlat(row), 10);
        }

        var sqLp = PolicyDistributionHelper<double>.ComputeSquashedGaussianLogProb(engine, means, logStds, actions, 2.0);
        Assert.Equal(new[] { 2 }, sqLp.Shape.ToArray());
        for (int row = 0; row < 2; row++)
        {
            double th0 = Math.Tanh(actions[row, 0]), th1 = Math.Tanh(actions[row, 1]);
            double expSq = expG[row] - Math.Log(1.0 - th0 * th0 + 1e-6) - Math.Log(1.0 - th1 * th1 + 1e-6) - 2.0 * Math.Log(2.0);
            Assert.Equal(expSq, sqLp.GetFlat(row), 10);
        }

        // Out-of-range action index still throws
        Assert.Throws<ArgumentOutOfRangeException>(() =>
            PolicyDistributionHelper<double>.ComputeDiscreteLogProb(engine, logits, new[] { 3, 0 }));
    }

    // -------------------------------------------------------------------------
    // 6. SolverTensorOps parity tests
    // -------------------------------------------------------------------------

    [Fact]
    public void SolverTensorOps_ParityAndEdgeCases()
    {
        var vals = new Tensor<double>(new[] { -1.0, double.NaN, 3.0, 5.0, 5.0, 2.0 }, new[] { 6 });
        Assert.Equal(3, SolverTensorOps<double>.FirstStrictMaxIndex(vals, 0.0));
        Assert.Equal(-1, SolverTensorOps<double>.FirstStrictMaxIndex(vals, 5.0));

        var elig = new Tensor<double>(new[] { 0.0, 1.0, 1.0, 0.0, 1.0, 1.0 }, new[] { 6 });
        Assert.Equal(5, SolverTensorOps<double>.FirstMinIndex(vals, elig));
        Assert.Equal(1, SolverTensorOps<double>.ScanArgMin(vals, elig)); // first eligible is NaN

        var elig2 = new Tensor<double>(new[] { 0.0, 0.0, 1.0, 0.0, 1.0, 1.0 }, new[] { 6 });
        Assert.Equal(5, SolverTensorOps<double>.ScanArgMin(vals, elig2));

        Assert.Equal(5.0, SolverTensorOps<double>.FoldMax(10.0, vals)); // NaN at index 1 resets acc
        Assert.Equal(10.0, SolverTensorOps<double>.FoldMaxSkippingNaN(10.0, vals));

        var pos = SolverTensorOps<double>.PositivePart(vals);
        Assert.Equal(new[] { 0.0, 0.0, 3.0, 5.0, 5.0, 2.0 }, pos.ToArray());

        var nan = SolverTensorOps<double>.NaN(vals);
        Assert.Equal(new[] { 0.0, 1.0, 0.0, 0.0, 0.0, 0.0 }, nan.ToArray());

        var nf = SolverTensorOps<double>.NonFinite(new Tensor<double>(new[] { 1.0, double.PositiveInfinity, double.NaN, double.NegativeInfinity }, new[] { 4 }));
        Assert.Equal(new[] { 0.0, 1.0, 1.0, 1.0 }, nf.ToArray());

        var atMost = SolverTensorOps<double>.AtMost(vals, 3.0);
        Assert.Equal(new[] { 1.0, 0.0, 1.0, 0.0, 0.0, 1.0 }, atMost.ToArray());

        var mask2D = new Tensor<double>(new[] { 0.0, 0.0, 0.0, 0.0, 2.0, 0.0 }, new[] { 2, 3 });
        Assert.Equal(new[] { 1, 1 }, SolverTensorOps<double>.First(mask2D));
        Assert.Null(SolverTensorOps<double>.First(new Tensor<double>(new[] { 2, 3 })));

        var bMask = SolverTensorOps<float>.Mask(new[] { true, false, true });
        Assert.Equal(new[] { 1f, 0f, 1f }, bMask.ToArray());
    }

    // -------------------------------------------------------------------------
    // Benchmark harness (raw Stopwatch + GC.GetAllocatedBytesForCurrentThread)
    // -------------------------------------------------------------------------

    [Fact]
    public void Benchmark_Wave7_Hotpaths()
    {
        var engine = new CpuEngine();
        var rng = new Random(42);

        // 1. EpisodicRecurrence
        int recN = 2048;
        var driveD = new double[recN];
        var doneD = new double[recN];
        var driveF = new float[recN];
        var doneF = new float[recN];
        for (int i = 0; i < recN; i++)
        {
            double v = rng.NextDouble() * 2.0 - 1.0;
            double d = rng.NextDouble() < 0.05 ? 1.0 : 0.0;
            driveD[i] = v; doneD[i] = d;
            driveF[i] = (float)v; doneF[i] = (float)d;
        }
        var tDriveD = new Tensor<double>(driveD, new[] { recN });
        var tDoneD = new Tensor<double>(doneD, new[] { recN });
        var tTermD = new Tensor<double>(new[] { 0.5 }, new[] { 1 });
        var tDriveF = new Tensor<float>(driveF, new[] { recN });
        var tDoneF = new Tensor<float>(doneF, new[] { recN });
        var tTermF = new Tensor<float>(new[] { 0.5f }, new[] { 1 });

        Report("EpisodicRecurrence.SolveBackward(double,2048)", () => _ = EpisodicRecurrence<double>.SolveBackward(tDriveD, tDoneD, 0.99, tTermD));
        Report("EpisodicRecurrence.SolveBackward(float,2048)", () => _ = EpisodicRecurrence<float>.SolveBackward(tDriveF, tDoneF, 0.99f, tTermF));

        // 2. SamplingHelper
        var bootData = new int[1024];
        for (int i = 0; i < bootData.Length; i++) bootData[i] = i;
        try
        {
            SamplingHelper.SetSeed(42);
            Report("SamplingHelper.SampleWithoutReplacement(10000,2000)", () => _ = SamplingHelper.SampleWithoutReplacement(10000, 2000));
            Report("SamplingHelper.CreateBootstrapSamples(1024,200)", () => _ = SamplingHelper.CreateBootstrapSamples(bootData, 200, 1024));
        }
        finally
        {
            SamplingHelper.ClearSeed();
        }

        // 3. DataAggregationHelper
        var matrices = new List<Matrix<double>>(16);
        for (int i = 0; i < 16; i++) matrices.Add(new Matrix<double>(128, 64));
        var tensors = new List<Tensor<float>>(16);
        for (int i = 0; i < 16; i++) tensors.Add(new Tensor<float>(new[] { 32, 64, 4 }));

        Report("DataAggregationHelper.Aggregate(Matrix,16x128x64)", () => _ = DataAggregationHelper.Aggregate<double, Matrix<double>>(matrices, "m"));
        Report("DataAggregationHelper.Aggregate(Tensor,16x32x64x4)", () => _ = DataAggregationHelper.Aggregate<float, Tensor<float>>(tensors, "t"));

        // 4. DiffusionNoiseHelper
        var sigF = new Tensor<float>(new[] { 64, 64, 32 });
        var noiF = new Tensor<float>(new[] { 64, 64, 32 });
        var sigSpan = sigF.AsWritableSpan();
        var noiSpan = noiF.AsWritableSpan();
        for (int i = 0; i < sigSpan.Length; i++)
        {
            sigSpan[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
            noiSpan[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
        }
        var timesteps = new int[256];
        for (int i = 0; i < timesteps.Length; i++) timesteps[i] = i * 4;

        Report("DiffusionNoiseHelper.AddNoise(float,131072)", () => _ = DiffusionNoiseHelper<float>.AddNoise(sigF, noiF, 0.7f, 0.714f));
        Report("DiffusionNoiseHelper.SlerpNoise(float,131072)", () => _ = DiffusionNoiseHelper<float>.SlerpNoise(sigF, noiF, 0.5));
        Report("DiffusionNoiseHelper.ComputeTimestepEmbeddings(256,256)", () => _ = DiffusionNoiseHelper<float>.ComputeTimestepEmbeddings(timesteps, 256));

        // 5. PolicyDistributionHelper
        var logitsF = new Tensor<float>(new[] { 512, 128 });
        var logSpan = logitsF.AsWritableSpan();
        for (int i = 0; i < logSpan.Length; i++) logSpan[i] = (float)(rng.NextDouble() * 4.0 - 2.0);
        var actIdx = new int[512];
        for (int i = 0; i < actIdx.Length; i++) actIdx[i] = rng.Next(128);

        var meansF = new Tensor<float>(new[] { 512, 64 });
        var logStdsF = new Tensor<float>(new[] { 512, 64 });
        var actsF = new Tensor<float>(new[] { 512, 64 });
        var ms = meansF.AsWritableSpan();
        var ls = logStdsF.AsWritableSpan();
        var acs = actsF.AsWritableSpan();
        for (int i = 0; i < ms.Length; i++)
        {
            ms[i] = (float)(rng.NextDouble() - 0.5);
            ls[i] = (float)(rng.NextDouble() - 1.0);
            acs[i] = (float)(rng.NextDouble() - 0.5);
        }

        Report("PolicyDistributionHelper.DiscreteLogProb(512x128)", () => _ = PolicyDistributionHelper<float>.ComputeDiscreteLogProb(engine, logitsF, actIdx));
        Report("PolicyDistributionHelper.DiscreteEntropy(512x128)", () => _ = PolicyDistributionHelper<float>.ComputeDiscreteEntropy(engine, logitsF));
        Report("PolicyDistributionHelper.SquashedGaussianLogProb(512x64)", () => _ = PolicyDistributionHelper<float>.ComputeSquashedGaussianLogProb(engine, meansF, logStdsF, actsF, 2.0));

        // 6. SolverTensorOps
        var sVals = new Tensor<double>(new[] { 65536 });
        var sSpan = sVals.AsWritableSpan();
        for (int i = 0; i < sSpan.Length; i++) sSpan[i] = rng.NextDouble() * 100.0;
        var sMask = new Tensor<double>(new[] { 256, 256 });
        sMask[255, 255] = 1.0;

        Report("SolverTensorOps.FirstStrictMaxIndex(double,65536)", () => _ = SolverTensorOps<double>.FirstStrictMaxIndex(sVals, 50.0));
        Report("SolverTensorOps.FoldMax(double,65536)", () => _ = SolverTensorOps<double>.FoldMax(0.0, sVals));
        Report("SolverTensorOps.First(double,256x256)", () => _ = SolverTensorOps<double>.First(sMask));
    }

    private void Report(string name, Action action)
    {
        var (ms, bytes) = Measure(action);
        _output.WriteLine($"BENCH | {name} | {ms:F4} ms | {bytes:N0} B");
    }
}
