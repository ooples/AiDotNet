// These measure per-call allocations with GC.GetAllocatedBytesForCurrentThread, which .NET Framework 4.7.1 lacks.
#if NETCOREAPP3_0_OR_GREATER
using System;
using System.Collections.Generic;
using System.Diagnostics;
using AiDotNet.AutoML.NAS;
using AiDotNet.ComputerVision.Segmentation.Common;
using AiDotNet.Helpers;
using AiDotNet.Interpretability;
using AiDotNet.LinearAlgebra;
using AiDotNet.Metrics;
using AiDotNet.Preprocessing.FeatureSelection.Filter.Univariate;
using AiDotNet.Preprocessing.FeatureSelection.Helpers;
using AiDotNet.SelfSupervisedLearning.Losses;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNetTests.UnitTests.Performance;

public class BaseClassWave16HotpathTests
{
    private readonly ITestOutputHelper _output;

    public BaseClassWave16HotpathTests(ITestOutputHelper output)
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

    private static Matrix<double> MakeSpdMatrixDouble(int dim, int seed)
    {
        var raw = MakeRandomDoubles(dim * dim, seed, -1.0, 1.0);
        var m = new Matrix<double>(dim, dim);
        var span = m.AsWritableSpan();
        double inv = 1.0 / dim;
        for (int i = 0; i < dim; i++)
        {
            for (int j = 0; j < dim; j++)
            {
                double sum = 0.0;
                for (int k = 0; k < dim; k++)
                {
                    sum += raw[i * dim + k] * raw[j * dim + k];
                }

                span[i * dim + j] = sum * inv + (i == j ? 0.5 : 0.0);
            }
        }

        return m;
    }

    private static Matrix<float> MakeSpdMatrixFloat(int dim, int seed)
    {
        var raw = MakeRandomDoubles(dim * dim, seed, -1.0, 1.0);
        var m = new Matrix<float>(dim, dim);
        var span = m.AsWritableSpan();
        double inv = 1.0 / dim;
        for (int i = 0; i < dim; i++)
        {
            for (int j = 0; j < dim; j++)
            {
                double sum = 0.0;
                for (int k = 0; k < dim; k++)
                {
                    sum += raw[i * dim + k] * raw[j * dim + k];
                }

                span[i * dim + j] = (float)(sum * inv + (i == j ? 0.5 : 0.0));
            }
        }

        return m;
    }

    private static void AssertClose(ReadOnlySpan<double> expected, ReadOnlySpan<double> actual, double atol = 1e-10, double rtol = 1e-9, string label = "")
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
        {
            double e = expected[i];
            double a = actual[i];
            if (double.IsNaN(e) && double.IsNaN(a)) continue;
            if (double.IsInfinity(e) || double.IsInfinity(a))
            {
                // Infinities must match exactly (same sign); finite-vs-infinite fails rather than
                // slipping through an infinite tolerance.
                Assert.Equal(e, a);
                continue;
            }

            double diff = Math.Abs(e - a);
            double tol = atol + rtol * Math.Max(Math.Abs(e), Math.Abs(a));
            Assert.True(diff <= tol, $"{label}[{i}]: expected={e:R}, actual={a:R}, diff={diff:E3}, tol={tol:E3}");
        }
    }

    private static void AssertClose(ReadOnlySpan<float> expected, ReadOnlySpan<float> actual, float atol = 1e-4f, float rtol = 1e-4f, string label = "")
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
        {
            float e = expected[i];
            float a = actual[i];
            if (float.IsNaN(e) && float.IsNaN(a)) continue;
            if (float.IsInfinity(e) || float.IsInfinity(a))
            {
                // Infinities must match exactly (same sign); finite-vs-infinite fails rather than
                // slipping through an infinite tolerance.
                Assert.Equal(e, a);
                continue;
            }

            float diff = Math.Abs(e - a);
            float tol = atol + rtol * Math.Max(Math.Abs(e), Math.Abs(a));
            Assert.True(diff <= tol, $"{label}[{i}]: expected={e:R}, actual={a:R}, diff={diff:E3}, tol={tol:E3}");
        }
    }

    private static TResult WithTape<T, TResult>(Func<TResult> func)
    {
        using var tape = new GradientTape<T>();
        return func();
    }

    [Fact]
    public void ObjectiveOps_DirectCpuMatchesTapeReference()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            var xd = new Tensor<double>(MakeRandomDoubles(32 * 48, 101), new[] { 32, 48 });
            var gd = new Tensor<double>(MakeRandomDoubles(32 * 48, 102), new[] { 32, 48 });
            var ad = new Tensor<double>(MakeRandomDoubles(24 * 32, 103), new[] { 24, 32 });
            var bd = new Tensor<double>(MakeRandomDoubles(20 * 32, 104), new[] { 20, 32 });
            var sqd = new Tensor<double>(MakeRandomDoubles(16 * 16, 105), new[] { 16, 16 });
            var ld3 = new Tensor<double>(MakeRandomDoubles(4 * 8 * 12, 106, -10.0, 10.0), new[] { 4, 8, 12 });

            AssertClose(WithTape<double, Tensor<double>>(() => ObjectiveOps.L2NormalizeRows(xd)).AsSpan(), ObjectiveOps.L2NormalizeRows(xd).AsSpan(), label: "L2Norm.d");
            AssertClose(WithTape<double, Tensor<double>>(() => ObjectiveOps.L2NormalizeRowsBackward(xd, gd, 1e-12)).AsSpan(), ObjectiveOps.L2NormalizeRowsBackward(xd, gd, 1e-12).AsSpan(), label: "L2NormBwd.d");
            AssertClose(WithTape<double, Tensor<double>>(() => ObjectiveOps.BatchStandardizeBackward(xd, gd, 1e-5)).AsSpan(), ObjectiveOps.BatchStandardizeBackward(xd, gd, 1e-5).AsSpan(), label: "BatchStdBwd.d");
            AssertClose(WithTape<double, Tensor<double>>(() => ObjectiveOps.LogSoftmax(xd, 1)).AsSpan(), ObjectiveOps.LogSoftmax(xd, 1).AsSpan(), label: "LogSoftmax1.d");
            AssertClose(WithTape<double, Tensor<double>>(() => ObjectiveOps.LogSoftmax(xd, 0)).AsSpan(), ObjectiveOps.LogSoftmax(xd, 0).AsSpan(), label: "LogSoftmax0.d");
            AssertClose(WithTape<double, Tensor<double>>(() => ObjectiveOps.LogSoftmax(ld3, 1)).AsSpan(), ObjectiveOps.LogSoftmax(ld3, 1).AsSpan(), label: "LogSoftmax3d.d");
            AssertClose(WithTape<double, Tensor<double>>(() => ObjectiveOps.MeanDiagonal(sqd)).AsSpan(), ObjectiveOps.MeanDiagonal(sqd).AsSpan(), label: "MeanDiag.d");
            AssertClose(WithTape<double, Tensor<double>>(() => ObjectiveOps.SimilarityMatrix(ad, bd, 0.07, true)).AsSpan(), ObjectiveOps.SimilarityMatrix(ad, bd, 0.07, true).AsSpan(), 1e-8, 1e-8, "SimMatNorm.d");
            AssertClose(WithTape<double, Tensor<double>>(() => ObjectiveOps.SimilarityMatrix(ad, bd, 0.5, false)).AsSpan(), ObjectiveOps.SimilarityMatrix(ad, bd, 0.5, false).AsSpan(), 1e-8, 1e-8, "SimMatRaw.d");

            var xf = new Tensor<float>(MakeRandomFloats(32 * 48, 201), new[] { 32, 48 });
            var gf = new Tensor<float>(MakeRandomFloats(32 * 48, 202), new[] { 32, 48 });
            var af = new Tensor<float>(MakeRandomFloats(24 * 32, 203), new[] { 24, 32 });
            var bf = new Tensor<float>(MakeRandomFloats(20 * 32, 204), new[] { 20, 32 });
            var sqf = new Tensor<float>(MakeRandomFloats(16 * 16, 205), new[] { 16, 16 });
            var lf3 = new Tensor<float>(MakeRandomFloats(4 * 8 * 12, 206, -10.0f, 10.0f), new[] { 4, 8, 12 });

            AssertClose(WithTape<float, Tensor<float>>(() => ObjectiveOps.L2NormalizeRows(xf, 1e-6)).AsSpan(), ObjectiveOps.L2NormalizeRows(xf, 1e-6).AsSpan(), label: "L2Norm.f");
            AssertClose(WithTape<float, Tensor<float>>(() => ObjectiveOps.L2NormalizeRowsBackward(xf, gf, 1e-6)).AsSpan(), ObjectiveOps.L2NormalizeRowsBackward(xf, gf, 1e-6).AsSpan(), label: "L2NormBwd.f");
            AssertClose(WithTape<float, Tensor<float>>(() => ObjectiveOps.BatchStandardizeBackward(xf, gf, 1e-5)).AsSpan(), ObjectiveOps.BatchStandardizeBackward(xf, gf, 1e-5).AsSpan(), label: "BatchStdBwd.f");
            AssertClose(WithTape<float, Tensor<float>>(() => ObjectiveOps.LogSoftmax(xf, 1)).AsSpan(), ObjectiveOps.LogSoftmax(xf, 1).AsSpan(), 1e-3f, 1e-4f, "LogSoftmax1.f");
            AssertClose(WithTape<float, Tensor<float>>(() => ObjectiveOps.LogSoftmax(lf3, 1)).AsSpan(), ObjectiveOps.LogSoftmax(lf3, 1).AsSpan(), 1e-3f, 1e-4f, "LogSoftmax3d.f");
            AssertClose(WithTape<float, Tensor<float>>(() => ObjectiveOps.MeanDiagonal(sqf)).AsSpan(), ObjectiveOps.MeanDiagonal(sqf).AsSpan(), label: "MeanDiag.f");
            AssertClose(WithTape<float, Tensor<float>>(() => ObjectiveOps.SimilarityMatrix(af, bf, 0.07, true)).AsSpan(), ObjectiveOps.SimilarityMatrix(af, bf, 0.07, true).AsSpan(), 1e-3f, 1e-4f, "SimMatNorm.f");

            // Float components are widened before squaring: 1e20f^2 overflows float and zeroed the row.
            var bigRow = new Tensor<float>(new[] { 1e20f, 0f }, new[] { 1, 2 });
            AssertClose(new[] { 1f, 0f }, ObjectiveOps.L2NormalizeRows(bigRow, 1e-6).AsSpan(), 1e-6f, 1e-6f, "L2Norm.big.f");

            // Large common logit offset: the log correction must survive ([1e20, 1e20] -> -log 2), both for
            // the contiguous (inner == 1) and strided (inner > 1) layouts.
            double negLog2 = -Math.Log(2.0);
            var bigLogitsD = new Tensor<double>(new[] { 1e20, 1e20 }, new[] { 1, 2 });
            AssertClose(new[] { negLog2, negLog2 }, ObjectiveOps.LogSoftmax(bigLogitsD, 1).AsSpan(), label: "LogSoftmax.big.d");
            var bigLogits3D = new Tensor<double>(new[] { 1e20, 1e20, 1e20, 1e20 }, new[] { 1, 2, 2 });
            AssertClose(new[] { negLog2, negLog2, negLog2, negLog2 }, ObjectiveOps.LogSoftmax(bigLogits3D, 1).AsSpan(), label: "LogSoftmax3d.big.d");
            var bigLogitsF = new Tensor<float>(new[] { 1e20f, 1e20f }, new[] { 1, 2 });
            AssertClose(new[] { (float)negLog2, (float)negLog2 }, ObjectiveOps.LogSoftmax(bigLogitsF, 1).AsSpan(), label: "LogSoftmax.big.f");
            var bigLogits3F = new Tensor<float>(new[] { 1e20f, 1e20f, 1e20f, 1e20f }, new[] { 1, 2, 2 });
            AssertClose(new[] { (float)negLog2, (float)negLog2, (float)negLog2, (float)negLog2 }, ObjectiveOps.LogSoftmax(bigLogits3F, 1).AsSpan(), label: "LogSoftmax3d.big.f");

            // Temperature is applied after the matmul: scaling an operand first overflowed float.
            var hugeA = new Tensor<float>(new[] { 1e38f }, new[] { 1, 1 });
            var tinyB = new Tensor<float>(new[] { 2e-38f }, new[] { 1, 1 });
            var rawSim = ObjectiveOps.SimilarityMatrix(hugeA, tinyB, 0.1, false);
            Assert.True(!float.IsNaN(rawSim.AsSpan()[0]) && !float.IsInfinity(rawSim.AsSpan()[0]), "SimMatRaw.overflow.f");
            AssertClose(WithTape<float, Tensor<float>>(() => ObjectiveOps.SimilarityMatrix(hugeA, tinyB, 0.1, false)).AsSpan(), rawSim.AsSpan(), 1e-3f, 1e-4f, "SimMatRaw.overflow.f");
            var smallA = new Tensor<float>(new[] { 1e-6f }, new[] { 1, 1 });
            var smallB = new Tensor<float>(new[] { 1e-20f }, new[] { 1, 1 });
            var normSim = ObjectiveOps.SimilarityMatrix(smallA, smallB, 1e-34, true);
            Assert.True(!float.IsNaN(normSim.AsSpan()[0]) && !float.IsInfinity(normSim.AsSpan()[0]), "SimMatNorm.overflow.f");
            AssertClose(WithTape<float, Tensor<float>>(() => ObjectiveOps.SimilarityMatrix(smallA, smallB, 1e-34, true)).AsSpan(), normSim.AsSpan(), 1e-3f, 1e-4f, "SimMatNorm.overflow.f");
        }
        finally
        {
            AiDotNetEngine.Current = previous;
        }
    }

    [Fact]
    public void StatisticalTestHelper_DirectCpuMatchesTapeReference()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            int n = 80;
            int p = 24;
            var xd = MakeRandomMatrixDouble(n, p, 301, 0.0, 10.0);
            // Make one column constant
            for (int r = 0; r < n; r++) xd[r, 3] = 4.0;
            var yClsArr = new double[n];
            var rng = new Random(302);
            for (int r = 0; r < n; r++) yClsArr[r] = rng.Next(0, 4);
            var yCls = new Vector<double>(yClsArr);
            var yReg = new Vector<double>(MakeRandomDoubles(n, 303, -3.0, 3.0));
            var pVals = new Vector<double>(MakeRandomDoubles(p, 304, 0.0, 1.0));
            pVals[2] = pVals[1]; // tie

            var ohRef = WithTape<double, (Tensor<double> T, int K)>(() =>
            {
                var t = StatisticalTestHelper.ClassOneHot(yCls, out int k);
                return (t, k);
            });
            var ohAct = StatisticalTestHelper.ClassOneHot(yCls, out int kAct);
            Assert.Equal(ohRef.K, kAct);
            AssertClose(ohRef.T.AsSpan(), ohAct.AsSpan(), label: "ClassOneHot.d");

            foreach (var func in new[] { SelectKBestScoreFunc.FClassif, SelectKBestScoreFunc.Chi2 })
            {
                var expected = WithTape<double, (Vector<double> Scores, Vector<double>? PValues)>(() => StatisticalTestHelper.ComputeScores(xd, yCls, func));
                var actual = StatisticalTestHelper.ComputeScores(xd, yCls, func);
                AssertClose(expected.Scores.AsSpan(), actual.Scores.AsSpan(), 1e-8, 1e-8, $"Stat.{func}.S");
                if (expected.PValues is not null && actual.PValues is not null)
                {
                    AssertClose(expected.PValues.AsSpan(), actual.PValues.AsSpan(), 1e-8, 1e-8, $"Stat.{func}.P");
                }
            }

            var fRegExp = WithTape<double, (Vector<double> Scores, Vector<double>? PValues)>(() => StatisticalTestHelper.ComputeScores(xd, yReg, SelectKBestScoreFunc.FRegression));
            var fRegAct = StatisticalTestHelper.ComputeScores(xd, yReg, SelectKBestScoreFunc.FRegression);
            AssertClose(fRegExp.Scores.AsSpan(), fRegAct.Scores.AsSpan(), 1e-8, 1e-8, "Stat.FReg.S");
            if (fRegExp.PValues is not null && fRegAct.PValues is not null)
            {
                AssertClose(fRegExp.PValues.AsSpan(), fRegAct.PValues.AsSpan(), 1e-8, 1e-8, "Stat.FReg.P");
            }

            // MutualInfoRegression (deterministic, no noise)
            var miX = MakeRandomMatrixDouble(60, 8, 305, -2.0, 2.0);
            var miY = new Vector<double>(MakeRandomDoubles(60, 306, -2.0, 2.0));
            var miExp = WithTape<double, Vector<double>>(() => StatisticalTestHelper.MutualInfoRegression(miX, miY, 3, null));
            var miAct = StatisticalTestHelper.MutualInfoRegression(miX, miY, 3, null);
            AssertClose(miExp.AsSpan(), miAct.AsSpan(), 1e-10, 1e-9, "Stat.MI.d");

            AssertClose(WithTape<double, Tensor<double>>(() => StatisticalTestHelper.DigammaTable<double>(64)).AsSpan(), StatisticalTestHelper.DigammaTable<double>(64).AsSpan(), label: "Digamma.d");
            AssertClose(WithTape<double, Vector<double>>(() => StatisticalTestHelper.BenjaminiHochbergCorrection(pVals)).AsSpan(), StatisticalTestHelper.BenjaminiHochbergCorrection(pVals).AsSpan(), label: "BH.d");
            AssertClose(WithTape<double, Vector<double>>(() => StatisticalTestHelper.BonferroniCorrection(pVals)).AsSpan(), StatisticalTestHelper.BonferroniCorrection(pVals).AsSpan(), label: "Bonf.d");

            // Float parity
            var xf = MakeRandomMatrixFloat(n, p, 311, 0.0f, 10.0f);
            for (int r = 0; r < n; r++) xf[r, 3] = 4.0f;
            var yClsF = new Vector<float>(Array.ConvertAll(yClsArr, v => (float)v));
            var yRegF = new Vector<float>(MakeRandomFloats(n, 313, -3.0f, 3.0f));
            var pValsF = new Vector<float>(MakeRandomFloats(p, 314, 0.0f, 1.0f));
            var fcFExp = WithTape<float, (Vector<float> Scores, Vector<float>? PValues)>(() => StatisticalTestHelper.ComputeScores(xf, yClsF, SelectKBestScoreFunc.FClassif));
            var fcFAct = StatisticalTestHelper.ComputeScores(xf, yClsF, SelectKBestScoreFunc.FClassif);
            AssertClose(fcFExp.Scores.AsSpan(), fcFAct.Scores.AsSpan(), 1e-3f, 1e-4f, "Stat.FClassif.f");
            var frFExp = WithTape<float, (Vector<float> Scores, Vector<float>? PValues)>(() => StatisticalTestHelper.ComputeScores(xf, yRegF, SelectKBestScoreFunc.FRegression));
            var frFAct = StatisticalTestHelper.ComputeScores(xf, yRegF, SelectKBestScoreFunc.FRegression);
            AssertClose(frFExp.Scores.AsSpan(), frFAct.Scores.AsSpan(), 1e-3f, 1e-4f, "Stat.FReg.f");
            var chFExp = WithTape<float, (Vector<float> Scores, Vector<float>? PValues)>(() => StatisticalTestHelper.ComputeScores(xf, yClsF, SelectKBestScoreFunc.Chi2));
            var chFAct = StatisticalTestHelper.ComputeScores(xf, yClsF, SelectKBestScoreFunc.Chi2);
            AssertClose(chFExp.Scores.AsSpan(), chFAct.Scores.AsSpan(), 1e-2f, 1e-4f, "Stat.Chi2.f");
            AssertClose(WithTape<float, Vector<float>>(() => StatisticalTestHelper.BenjaminiHochbergCorrection(pValsF)).AsSpan(), StatisticalTestHelper.BenjaminiHochbergCorrection(pValsF).AsSpan(), 1e-5f, 1e-5f, "BH.f");
            AssertClose(WithTape<float, Vector<float>>(() => StatisticalTestHelper.BonferroniCorrection(pValsF)).AsSpan(), StatisticalTestHelper.BonferroniCorrection(pValsF).AsSpan(), 1e-5f, 1e-5f, "Bonf.f");
        }
        finally
        {
            AiDotNetEngine.Current = previous;
        }
    }

    [Fact]
    public void NasSamplingHelper_DirectCpuMatchesTapeReference()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            var opsD = MathHelper.GetNumericOperations<double>();
            var vd = new Vector<double>(MakeRandomDoubles(64, 401));
            var md = MakeRandomMatrixDouble(32, 48, 402);
            md[0, 5] = md[0, 2]; // tie
            var td = new Tensor<double>(md.AsSpan().ToArray(), new[] { 32, 48 });

            AssertClose(WithTape<double, Vector<double>>(() => NasSamplingHelper.Softmax(vd, opsD)).AsSpan(), NasSamplingHelper.Softmax(vd, opsD).AsSpan(), label: "Nas.Sm.d");
            AssertClose(WithTape<double, Vector<double>>(() => NasSamplingHelper.SoftmaxWithTemperature(vd, 0.25, opsD)).AsSpan(), NasSamplingHelper.SoftmaxWithTemperature(vd, 0.25, opsD).AsSpan(), label: "Nas.SmT.d");
            AssertClose(WithTape<double, Matrix<double>>(() => NasSamplingHelper.SoftmaxRows(md, opsD)).AsSpan(), NasSamplingHelper.SoftmaxRows(md, opsD).AsSpan(), label: "Nas.SmR.d");
            AssertClose(WithTape<double, Matrix<double>>(() => NasSamplingHelper.SoftmaxRowsWithTemperature(md, 0.25, opsD)).AsSpan(), NasSamplingHelper.SoftmaxRowsWithTemperature(md, 0.25, opsD).AsSpan(), label: "Nas.SmRT.d");

            var amRef = WithTape<double, (int[] Idx, double[] Max)>(() =>
            {
                var idx = NasSamplingHelper.ArgMaxRows(td, out double[] rm);
                return (idx, rm);
            });
            var amAct = NasSamplingHelper.ArgMaxRows(td, out double[] rmAct);
            Assert.Equal(amRef.Idx, amAct);
            AssertClose(amRef.Max, rmAct, label: "Nas.ArgMaxRows.Max.d");
            Assert.Equal(WithTape<double, int>(() => NasSamplingHelper.ArgMax(vd)), NasSamplingHelper.ArgMax(vd));

            AssertClose(
                WithTape<double, Vector<double>>(() => NasSamplingHelper.GumbelSoftmax(vd, 0.5, opsD, new Random(77), false)).AsSpan(),
                NasSamplingHelper.GumbelSoftmax(vd, 0.5, opsD, new Random(77), false).AsSpan(), label: "Nas.GumbelSoft.d");
            AssertClose(
                WithTape<double, Vector<double>>(() => NasSamplingHelper.GumbelSoftmax(vd, 0.5, opsD, new Random(77), true)).AsSpan(),
                NasSamplingHelper.GumbelSoftmax(vd, 0.5, opsD, new Random(77), true).AsSpan(), label: "Nas.GumbelHard.d");
            AssertClose(
                WithTape<double, Matrix<double>>(() => NasSamplingHelper.GumbelSoftmaxRows(md, 0.5, opsD, new Random(78), false)).AsSpan(),
                NasSamplingHelper.GumbelSoftmaxRows(md, 0.5, opsD, new Random(78), false).AsSpan(), label: "Nas.GumbelRows.d");

            var opsF = MathHelper.GetNumericOperations<float>();
            var vf = new Vector<float>(MakeRandomFloats(64, 411));
            var mf = MakeRandomMatrixFloat(32, 48, 412);
            var tf = new Tensor<float>(mf.AsSpan().ToArray(), new[] { 32, 48 });
            AssertClose(WithTape<float, Matrix<float>>(() => NasSamplingHelper.SoftmaxRowsWithTemperature(mf, 0.25f, opsF)).AsSpan(), NasSamplingHelper.SoftmaxRowsWithTemperature(mf, 0.25f, opsF).AsSpan(), 1e-4f, 5e-4f, "Nas.SmRT.f");
            Assert.Equal(WithTape<float, int[]>(() => NasSamplingHelper.ArgMaxRows(tf, out _)), NasSamplingHelper.ArgMaxRows(tf, out _));
            AssertClose(
                WithTape<float, Matrix<float>>(() => NasSamplingHelper.GumbelSoftmaxRows(mf, 0.5f, opsF, new Random(79), false)).AsSpan(),
                NasSamplingHelper.GumbelSoftmaxRows(mf, 0.5f, opsF, new Random(79), false).AsSpan(), 1e-4f, 1e-4f, "Nas.GumbelRows.f");
        }
        finally
        {
            AiDotNetEngine.Current = previous;
        }
    }

    [Fact]
    public void InterpretabilityMetricsHelper_DirectCpuMatchesTapeReference()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            var rng = new Random(501);
            int n = 512;
            var sensArr = new double[n];
            var predArr = new double[n];
            var labArr = new double[n];
            for (int i = 0; i < n; i++)
            {
                sensArr[i] = rng.Next(0, 4);
                predArr[i] = rng.NextDouble();
                labArr[i] = rng.NextDouble();
            }

            sensArr[10] = double.NaN;
            predArr[11] = double.NaN;
            labArr[12] = double.NaN;
            var sens = new Vector<double>(sensArr);
            var pred = new Vector<double>(predArr);
            var lab = new Vector<double>(labArr);
            var indices = new List<int> { 0, 5, 17, 42, 100, 255, 511 };

            Assert.Equal(WithTape<double, List<int>>(() => InterpretabilityMetricsHelper<double>.GetGroupIndices(sens, 2.0)), InterpretabilityMetricsHelper<double>.GetGroupIndices(sens, 2.0));
            AssertClose(WithTape<double, Vector<double>>(() => InterpretabilityMetricsHelper<double>.GetSubset(pred, indices)).AsSpan(), InterpretabilityMetricsHelper<double>.GetSubset(pred, indices).AsSpan(), label: "Interp.Subset.d");
            Assert.Equal(WithTape<double, double>(() => InterpretabilityMetricsHelper<double>.ComputePositiveRate(pred)), InterpretabilityMetricsHelper<double>.ComputePositiveRate(pred));
            Assert.Equal(WithTape<double, double>(() => InterpretabilityMetricsHelper<double>.ComputeTruePositiveRate(pred, lab)), InterpretabilityMetricsHelper<double>.ComputeTruePositiveRate(pred, lab));
            Assert.Equal(WithTape<double, double>(() => InterpretabilityMetricsHelper<double>.ComputeFalsePositiveRate(pred, lab)), InterpretabilityMetricsHelper<double>.ComputeFalsePositiveRate(pred, lab));
            Assert.Equal(WithTape<double, double>(() => InterpretabilityMetricsHelper<double>.ComputePrecision(pred, lab)), InterpretabilityMetricsHelper<double>.ComputePrecision(pred, lab));

            var sensF = new Vector<float>(Array.ConvertAll(sensArr, v => (float)v));
            var predF = new Vector<float>(Array.ConvertAll(predArr, v => (float)v));
            var labF = new Vector<float>(Array.ConvertAll(labArr, v => (float)v));
            Assert.Equal(WithTape<float, List<int>>(() => InterpretabilityMetricsHelper<float>.GetGroupIndices(sensF, 2.0f)), InterpretabilityMetricsHelper<float>.GetGroupIndices(sensF, 2.0f));
            Assert.Equal(WithTape<float, float>(() => InterpretabilityMetricsHelper<float>.ComputeTruePositiveRate(predF, labF)), InterpretabilityMetricsHelper<float>.ComputeTruePositiveRate(predF, labF));
            Assert.Equal(WithTape<float, float>(() => InterpretabilityMetricsHelper<float>.ComputeFalsePositiveRate(predF, labF)), InterpretabilityMetricsHelper<float>.ComputeFalsePositiveRate(predF, labF));
            Assert.Equal(WithTape<float, float>(() => InterpretabilityMetricsHelper<float>.ComputePrecision(predF, labF)), InterpretabilityMetricsHelper<float>.ComputePrecision(predF, labF));
        }
        finally
        {
            AiDotNetEngine.Current = previous;
        }
    }

    [Fact]
    public void FrechetDistanceHelper_DirectCpuMatchesTapeReference()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            var featD = MakeRandomMatrixDouble(64, 16, 601);
            var statExp = WithTape<double, (Vector<double> Mean, Matrix<double> Covariance)>(() => FrechetDistanceHelper<double>.ComputeStatistics(featD));
            var statAct = FrechetDistanceHelper<double>.ComputeStatistics(featD);
            AssertClose(statExp.Mean.AsSpan(), statAct.Mean.AsSpan(), 1e-10, 1e-9, "Fid.Mean.d");
            AssertClose(statExp.Covariance.AsSpan(), statAct.Covariance.AsSpan(), 1e-8, 1e-8, "Fid.Cov.d");

            var m1 = new Vector<double>(MakeRandomDoubles(16, 602));
            var m2 = new Vector<double>(MakeRandomDoubles(16, 603));
            var c1 = MakeSpdMatrixDouble(16, 604);
            var c2 = MakeSpdMatrixDouble(16, 605);
            double fidExp = WithTape<double, double>(() => FrechetDistanceHelper<double>.FrechetDistance(m1, c1, m2, c2));
            double fidAct = FrechetDistanceHelper<double>.FrechetDistance(m1, c1, m2, c2);
            Assert.True(Math.Abs(fidExp - fidAct) <= 1e-8 + 1e-8 * Math.Abs(fidExp), $"Fid.d: exp={fidExp}, act={fidAct}");

            var outT = new Tensor<double>(MakeRandomDoubles(10, 606), new[] { 2, 5 });
            AssertClose(WithTape<double, Vector<double>>(() => FrechetDistanceHelper<double>.FeatureRow(outT, 16)).AsSpan(), FrechetDistanceHelper<double>.FeatureRow(outT, 16).AsSpan(), label: "Fid.RowPad.d");
            AssertClose(WithTape<double, Vector<double>>(() => FrechetDistanceHelper<double>.FeatureRow(outT, 6)).AsSpan(), FrechetDistanceHelper<double>.FeatureRow(outT, 6).AsSpan(), label: "Fid.RowTrunc.d");

            var featF = MakeRandomMatrixFloat(64, 16, 611);
            var statFExp = WithTape<float, (Vector<float> Mean, Matrix<float> Covariance)>(() => FrechetDistanceHelper<float>.ComputeStatistics(featF));
            var statFAct = FrechetDistanceHelper<float>.ComputeStatistics(featF);
            AssertClose(statFExp.Mean.AsSpan(), statFAct.Mean.AsSpan(), 1e-4f, 1e-4f, "Fid.Mean.f");
            AssertClose(statFExp.Covariance.AsSpan(), statFAct.Covariance.AsSpan(), 1e-3f, 1e-4f, "Fid.Cov.f");

            var m1f = new Vector<float>(MakeRandomFloats(12, 612));
            var m2f = new Vector<float>(MakeRandomFloats(12, 613));
            var c1f = MakeSpdMatrixFloat(12, 614);
            var c2f = MakeSpdMatrixFloat(12, 615);
            float fidFExp = WithTape<float, float>(() => FrechetDistanceHelper<float>.FrechetDistance(m1f, c1f, m2f, c2f));
            float fidFAct = FrechetDistanceHelper<float>.FrechetDistance(m1f, c1f, m2f, c2f);
            Assert.True(Math.Abs(fidFExp - fidFAct) <= 1e-3f + 1e-3f * Math.Abs(fidFExp), $"Fid.f: exp={fidFExp}, act={fidFAct}");
        }
        finally
        {
            AiDotNetEngine.Current = previous;
        }
    }

    [Fact]
    public void VideoTrackingOps_DirectCpuMatchesTapeReference()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            var probsD = new Tensor<double>(MakeRandomDoubles(8 * 16 * 16, 701, 0.0, 1.0), new[] { 8, 16, 16 });
            var stExp = WithTape<double, (double[] Confidences, bool[] Visible)>(() => VideoTrackingOps.Statistics(probsD));
            var stAct = VideoTrackingOps.Statistics(probsD);
            AssertClose(stExp.Confidences, stAct.Confidences, 1e-10, 1e-9, "VT.Stats.C.d");
            Assert.Equal(stExp.Visible, stAct.Visible);

            var mkD = new Tensor<double>(MakeRandomDoubles(16 * 64, 702, -1.0, 1.0), new[] { 16, 64 });
            var mvD = new Tensor<double>(MakeRandomDoubles(12 * 64, 703, -1.0, 1.0), new[] { 12, 64 });
            var qkD = new Tensor<double>(MakeRandomDoubles(16 * 48, 704, -1.0, 1.0), new[] { 16, 48 });
            var rmExp = WithTape<double, Tensor<double>>(() => VideoTrackingOps.ReadMemory(mkD, mvD, qkD, 8));
            var rmAct = VideoTrackingOps.ReadMemory(mkD, mvD, qkD, 8);
            AssertClose(rmExp.AsSpan(), rmAct.AsSpan(), 1e-9, 1e-9, "VT.ReadMem.d");

            var probsF = new Tensor<float>(MakeRandomFloats(8 * 16 * 16, 711, 0.0f, 1.0f), new[] { 8, 16, 16 });
            var stFExp = WithTape<float, (double[] Confidences, bool[] Visible)>(() => VideoTrackingOps.Statistics(probsF));
            var stFAct = VideoTrackingOps.Statistics(probsF);
            AssertClose(stFExp.Confidences, stFAct.Confidences, 1e-5, 1e-5, "VT.Stats.C.f");
            Assert.Equal(stFExp.Visible, stFAct.Visible);

            var mkF = new Tensor<float>(MakeRandomFloats(16 * 64, 712, -1.0f, 1.0f), new[] { 16, 64 });
            var mvF = new Tensor<float>(MakeRandomFloats(12 * 64, 713, -1.0f, 1.0f), new[] { 12, 64 });
            var qkF = new Tensor<float>(MakeRandomFloats(16 * 48, 714, -1.0f, 1.0f), new[] { 16, 48 });
            var rmFExp = WithTape<float, Tensor<float>>(() => VideoTrackingOps.ReadMemory(mkF, mvF, qkF, 8));
            var rmFAct = VideoTrackingOps.ReadMemory(mkF, mvF, qkF, 8);
            AssertClose(rmFExp.AsSpan(), rmFAct.AsSpan(), 1e-4f, 1e-4f, "VT.ReadMem.f");

            // Exact query/key match against a near-tied key: float rounding of the dot product but not
            // of the norm used to rank key 1 first, so top-1 read the wrong value.
            float onePlus = 1.0f + (float)Math.Pow(2.0, -23);
            var exactKeys = new Tensor<float>(new[] { onePlus, 1.0f }, new[] { 1, 2 });
            var exactValues = new Tensor<float>(new[] { 1.0f, 0.0f }, new[] { 1, 2 });
            var exactQuery = new Tensor<float>(new[] { onePlus }, new[] { 1, 1 });
            Assert.Equal(1.0f, VideoTrackingOps.ReadMemory(exactKeys, exactValues, exactQuery, 1).AsSpan()[0]);
        }
        finally
        {
            AiDotNetEngine.Current = previous;
        }
    }

    [Fact]
    public void Wave16_Benchmarks()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            // 1. ObjectiveOps
            var objX = new Tensor<double>(MakeRandomDoubles(256 * 256, 1001), new[] { 256, 256 });
            var objG = new Tensor<double>(MakeRandomDoubles(256 * 256, 1002), new[] { 256, 256 });
            var objA = new Tensor<double>(MakeRandomDoubles(128 * 128, 1003), new[] { 128, 128 });
            var objB = new Tensor<double>(MakeRandomDoubles(128 * 128, 1004), new[] { 128, 128 });
            var objSq = new Tensor<double>(MakeRandomDoubles(256 * 256, 1005), new[] { 256, 256 });

            // 2. StatisticalTestHelper
            int stN = 512;
            int stP = 64;
            var stX = MakeRandomMatrixDouble(stN, stP, 2001, 0.0, 10.0);
            var stRng = new Random(2002);
            var stYClsArr = new double[stN];
            for (int i = 0; i < stN; i++) stYClsArr[i] = stRng.Next(0, 6);
            var stYCls = new Vector<double>(stYClsArr);
            var stYReg = new Vector<double>(MakeRandomDoubles(stN, 2003));
            var stMiX = MakeRandomMatrixDouble(160, 16, 2004, -2.0, 2.0);
            var stMiY = new Vector<double>(MakeRandomDoubles(160, 2005, -2.0, 2.0));
            var stPVals = new Vector<double>(MakeRandomDoubles(2048, 2006, 0.0, 1.0));

            // 3. NasSamplingHelper
            var opsD = MathHelper.GetNumericOperations<double>();
            var nasV = new Vector<double>(MakeRandomDoubles(2048, 3001));
            var nasM = MakeRandomMatrixDouble(256, 256, 3002);
            var nasT = new Tensor<double>(nasM.AsSpan().ToArray(), new[] { 256, 256 });

            // 4. InterpretabilityMetricsHelper
            int inN = 16384;
            var inRng = new Random(4001);
            var inSensArr = new double[inN];
            for (int i = 0; i < inN; i++) inSensArr[i] = inRng.Next(0, 8);
            var inSens = new Vector<double>(inSensArr);
            var inPred = new Vector<double>(MakeRandomDoubles(inN, 4002, 0.0, 1.0));
            var inLab = new Vector<double>(MakeRandomDoubles(inN, 4003, 0.0, 1.0));
            var inIdx = new List<int>(4096);
            for (int i = 0; i < 4096; i++) inIdx.Add(i * 4);

            // 5. FrechetDistanceHelper
            var fidFeat = MakeRandomMatrixDouble(512, 64, 5001);
            var fidM1 = new Vector<double>(MakeRandomDoubles(32, 5002));
            var fidM2 = new Vector<double>(MakeRandomDoubles(32, 5003));
            var fidC1 = MakeSpdMatrixDouble(32, 5004);
            var fidC2 = MakeSpdMatrixDouble(32, 5005);
            var fidOut = new Tensor<double>(MakeRandomDoubles(2048, 5006), new[] { 1, 2048 });

            // 6. VideoTrackingOps
            var vtProbs = new Tensor<double>(MakeRandomDoubles(16 * 64 * 64, 6001, 0.0, 1.0), new[] { 16, 64, 64 });
            var vtMk = new Tensor<double>(MakeRandomDoubles(32 * 256, 6002, -1.0, 1.0), new[] { 32, 256 });
            var vtMv = new Tensor<double>(MakeRandomDoubles(32 * 256, 6003, -1.0, 1.0), new[] { 32, 256 });
            var vtQk = new Tensor<double>(MakeRandomDoubles(32 * 256, 6004, -1.0, 1.0), new[] { 32, 256 });

            var benchmarks = new (string Name, Action Work)[]
            {
                ("OBJ.L2NormalizeRows (256x256)", () => ObjectiveOps.L2NormalizeRows(objX)),
                ("OBJ.L2NormalizeRowsBwd (256x256)", () => ObjectiveOps.L2NormalizeRowsBackward(objX, objG, 1e-12)),
                ("OBJ.BatchStdBwd (256x256)", () => ObjectiveOps.BatchStandardizeBackward(objX, objG, 1e-5)),
                ("OBJ.LogSoftmax (256x256, ax=1)", () => ObjectiveOps.LogSoftmax(objX, 1)),
                ("OBJ.MeanDiagonal (256x256)", () => ObjectiveOps.MeanDiagonal(objSq)),
                ("OBJ.SimilarityMatrix (128x128)", () => ObjectiveOps.SimilarityMatrix(objA, objB, 0.07, true)),
                ("ST.ClassOneHot (512, k=6)", () => StatisticalTestHelper.ClassOneHot(stYCls, out _)),
                ("ST.FClassif (512x64, k=6)", () => StatisticalTestHelper.ComputeScores(stX, stYCls, SelectKBestScoreFunc.FClassif)),
                ("ST.FRegression (512x64)", () => StatisticalTestHelper.ComputeScores(stX, stYReg, SelectKBestScoreFunc.FRegression)),
                ("ST.Chi2 (512x64, k=6)", () => StatisticalTestHelper.ComputeScores(stX, stYCls, SelectKBestScoreFunc.Chi2)),
                ("ST.MutualInfoReg (160x16)", () => StatisticalTestHelper.MutualInfoRegression(stMiX, stMiY, 3, null)),
                ("ST.DigammaTable (2048)", () => StatisticalTestHelper.DigammaTable<double>(2048)),
                ("ST.BenjaminiHochberg (2048)", () => StatisticalTestHelper.BenjaminiHochbergCorrection(stPVals)),
                ("ST.Bonferroni (2048)", () => StatisticalTestHelper.BonferroniCorrection(stPVals)),
                ("NAS.SoftmaxWithTemp (2048)", () => NasSamplingHelper.SoftmaxWithTemperature(nasV, 0.25, opsD)),
                ("NAS.SoftmaxRowsWithTemp (256x256)", () => NasSamplingHelper.SoftmaxRowsWithTemperature(nasM, 0.25, opsD)),
                ("NAS.ArgMaxRows (256x256)", () => NasSamplingHelper.ArgMaxRows(nasT, out _)),
                ("NAS.GumbelSoftmaxRows (256x256)", () => NasSamplingHelper.GumbelSoftmaxRows(nasM, 0.5, opsD, new Random(99), false)),
                ("IM.GetGroupIndices (16384)", () => InterpretabilityMetricsHelper<double>.GetGroupIndices(inSens, 3.0)),
                ("IM.GetSubset (16384 -> 4096)", () => InterpretabilityMetricsHelper<double>.GetSubset(inPred, inIdx)),
                ("IM.ComputePositiveRate (16384)", () => InterpretabilityMetricsHelper<double>.ComputePositiveRate(inPred)),
                ("IM.ComputeTPR (16384)", () => InterpretabilityMetricsHelper<double>.ComputeTruePositiveRate(inPred, inLab)),
                ("IM.ComputeFPR (16384)", () => InterpretabilityMetricsHelper<double>.ComputeFalsePositiveRate(inPred, inLab)),
                ("IM.ComputePrecision (16384)", () => InterpretabilityMetricsHelper<double>.ComputePrecision(inPred, inLab)),
                ("FID.ComputeStatistics (512x64)", () => FrechetDistanceHelper<double>.ComputeStatistics(fidFeat)),
                ("FID.FrechetDistance (32x32)", () => FrechetDistanceHelper<double>.FrechetDistance(fidM1, fidC1, fidM2, fidC2)),
                ("FID.FeatureRow (2048 -> 1024)", () => FrechetDistanceHelper<double>.FeatureRow(fidOut, 1024)),
                ("VT.Statistics (16x64x64)", () => VideoTrackingOps.Statistics(vtProbs)),
                ("VT.ReadMemory (32x256, q=256, k=16)", () => VideoTrackingOps.ReadMemory(vtMk, vtMv, vtQk, 16)),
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
    public void StatisticalTestHelper_DirectCpu_EdgeCases()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            // ANOVA is scale-free: a subnormal feature scores the same as its unit-scale copy.
            var labels = new Vector<double>(new[] { 0.0, 0.0, 1.0, 1.0 });
            var anova = new Matrix<double>(4, 2);
            double a = 1e-310;
            anova[0, 0] = -a; anova[2, 0] = a;
            anova[0, 1] = -1; anova[2, 1] = 1;
            var fc = StatisticalTestHelper.ComputeScores(anova, labels, SelectKBestScoreFunc.FClassif);
            Assert.True(fc.Scores[1] > 0.0);
            Assert.True(Math.Abs(fc.Scores[0] - fc.Scores[1]) <= 1e-9 * fc.Scores[1], $"{fc.Scores[0]} vs {fc.Scores[1]}");

            // Float FRegression: an exact fit is forced to float.MaxValue with p = 0, a near fit keeps a regular score.
            var xf = new Matrix<float>(3, 2);
            xf[0, 0] = -1f; xf[1, 0] = 0f; xf[2, 0] = 1f;
            xf[0, 1] = -1f; xf[1, 1] = 0f; xf[2, 1] = 1.1f;
            var yf = new Vector<float>(new[] { -1f, 0f, 1f });
            var fr = StatisticalTestHelper.ComputeScores(xf, yf, SelectKBestScoreFunc.FRegression);
            var frRef = WithTape<float, (Vector<float> Scores, Vector<float>? PValues)>(() => StatisticalTestHelper.ComputeScores(xf, yf, SelectKBestScoreFunc.FRegression));
            Assert.Equal(float.MaxValue, fr.Scores[0]);
            Assert.Equal(frRef.Scores[0], fr.Scores[0]);
            Assert.NotNull(fr.PValues);
            Assert.Equal(0f, fr.PValues![0]);
            Assert.True(fr.Scores[1] > 0f && fr.Scores[1] < float.MaxValue, $"near-fit F = {fr.Scores[1]}");

            // Mutual information with a large neighbour count matches the tape reference.
            int n = 60;
            var miX = MakeRandomMatrixDouble(n, 3, 401, -2.0, 2.0);
            for (int r = 0; r < 20; r++) miX[r, 0] = -2.0;
            var miYArr = new double[n];
            for (int r = 0; r < n; r++) miYArr[r] = r < 20 ? -1.0 : n - r;
            var miY = new Vector<double>(miYArr);
            var miExp = WithTape<double, Vector<double>>(() => StatisticalTestHelper.MutualInfoRegression(miX, miY, 25, null));
            var miAct = StatisticalTestHelper.MutualInfoRegression(miX, miY, 25, null);
            AssertClose(miExp.AsSpan(), miAct.AsSpan(), 1e-10, 1e-9, "Stat.MI.k25");

            // A missing p-value is never significant and does not inherit a valid feature's adjusted value.
            var bhD = StatisticalTestHelper.BenjaminiHochbergCorrection(new Vector<double>(new[] { double.NaN, 0.01 }));
            Assert.False(bhD[0] <= 0.05);
            Assert.True(Math.Abs(bhD[1] - 0.02) < 1e-15);
            var bhF = StatisticalTestHelper.BenjaminiHochbergCorrection(new Vector<float>(new[] { float.NaN, 0.01f }));
            Assert.False(bhF[0] <= 0.05f);
            Assert.True(Math.Abs(bhF[1] - 0.02f) < 1e-7f);
        }
        finally
        {
            AiDotNetEngine.Current = previous;
        }
    }
}
#endif
