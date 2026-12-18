using System;
using System.Collections.Generic;
using System.Diagnostics;
using AiDotNet.ActiveLearning;
using AiDotNet.Audio.SpeechRecognition;
using AiDotNet.Augmentation.Tabular;
using AiDotNet.FederatedLearning.Unlearning;
using AiDotNet.FederatedLearning.Vertical;
using AiDotNet.LinearAlgebra;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.WaveletFunctions;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNetTests.UnitTests.Performance;

public class BaseClassWave12HotpathTests
{
    private readonly ITestOutputHelper _output;

    public BaseClassWave12HotpathTests(ITestOutputHelper output)
    {
        _output = output;
    }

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

    private static byte[] MakeRandomBytes(int count, int seed)
    {
        var rng = new Random(seed);
        var arr = new byte[count];
        rng.NextBytes(arr);
        return arr;
    }

    private static TResult RunFallback<T, TResult>(Func<TResult> func)
    {
        using var tape = new GradientTape<T>();
        if (typeof(T) != typeof(double))
        {
            using var doubleTape = new GradientTape<double>();
            return func();
        }

        return func();
    }

    private static void AssertClose(double expected, double actual, double tol = 1e-10)
    {
        if (double.IsNaN(expected))
        {
            Assert.True(double.IsNaN(actual), $"Expected NaN, got {actual}");
        }
        else if (double.IsInfinity(expected))
        {
            Assert.Equal(expected, actual);
        }
        else
        {
            double diff = Math.Abs(expected - actual);
            double scale = Math.Max(1.0, Math.Abs(expected));
            Assert.True(diff <= tol * scale, $"Expected {expected}, got {actual}, diff={diff}");
        }
    }

    private static void AssertClose(float expected, float actual, float tol = 1e-4f)
    {
        if (float.IsNaN(expected))
        {
            Assert.True(float.IsNaN(actual), $"Expected NaN, got {actual}");
        }
        else if (float.IsInfinity(expected))
        {
            Assert.Equal(expected, actual);
        }
        else
        {
            float diff = Math.Abs(expected - actual);
            float scale = Math.Max(1.0f, Math.Abs(expected));
            Assert.True(diff <= tol * scale, $"Expected {expected}, got {actual}, diff={diff}");
        }
    }

    private static void AssertClose(Tensor<double> expected, Tensor<double> actual, double tol = 1e-10)
    {
        Assert.Equal(expected.Shape.ToArray(), actual.Shape.ToArray());
        var e = expected.AsSpan();
        var a = actual.AsSpan();
        for (int i = 0; i < e.Length; i++)
        {
            AssertClose(e[i], a[i], tol);
        }
    }

    private static void AssertClose(Tensor<float> expected, Tensor<float> actual, float tol = 1e-4f)
    {
        Assert.Equal(expected.Shape.ToArray(), actual.Shape.ToArray());
        var e = expected.AsSpan();
        var a = actual.AsSpan();
        for (int i = 0; i < e.Length; i++)
        {
            AssertClose(e[i], a[i], tol);
        }
    }

    private static void AssertClose(Vector<double> expected, Vector<double> actual, double tol = 1e-10)
    {
        Assert.Equal(expected.Length, actual.Length);
        var e = expected.AsSpan();
        var a = actual.AsSpan();
        for (int i = 0; i < e.Length; i++)
        {
            AssertClose(e[i], a[i], tol);
        }
    }

    private static void AssertClose(Vector<float> expected, Vector<float> actual, float tol = 1e-4f)
    {
        Assert.Equal(expected.Length, actual.Length);
        var e = expected.AsSpan();
        var a = actual.AsSpan();
        for (int i = 0; i < e.Length; i++)
        {
            AssertClose(e[i], a[i], tol);
        }
    }

    private static void AssertClose(Matrix<double> expected, Matrix<double> actual, double tol = 1e-10)
    {
        Assert.Equal(expected.Rows, actual.Rows);
        Assert.Equal(expected.Columns, actual.Columns);
        var e = expected.AsSpan();
        var a = actual.AsSpan();
        for (int i = 0; i < e.Length; i++)
        {
            AssertClose(e[i], a[i], tol);
        }
    }

    private static void AssertClose(Matrix<float> expected, Matrix<float> actual, float tol = 1e-4f)
    {
        Assert.Equal(expected.Rows, actual.Rows);
        Assert.Equal(expected.Columns, actual.Columns);
        var e = expected.AsSpan();
        var a = actual.AsSpan();
        for (int i = 0; i < e.Length; i++)
        {
            AssertClose(e[i], a[i], tol);
        }
    }

    private static void AssertClose(Vector<Complex<double>> expected, Vector<Complex<double>> actual, double tol = 1e-10)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
        {
            AssertClose(expected[i].Real, actual[i].Real, tol);
            AssertClose(expected[i].Imaginary, actual[i].Imaginary, tol);
        }
    }

    private static void AssertClose(Vector<Complex<float>> expected, Vector<Complex<float>> actual, float tol = 1e-4f)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
        {
            AssertClose(expected[i].Real, actual[i].Real, tol);
            AssertClose(expected[i].Imaginary, actual[i].Imaginary, tol);
        }
    }

    [Fact]
    public void ActiveLearningEngineOps_Parity()
    {
        // double
        var counts = new Tensor<int>(new[] { 0, 3, 7, 10, 5 }, new[] { 5 });
        AssertClose(RunFallback<double, Tensor<double>>(() => ActiveLearningEngineOps.CountFractions<double>(counts, 25)),
            ActiveLearningEngineOps.CountFractions<double>(counts, 25));

        var raw = new Tensor<double>(MakeRandomDoubles(20 * 8, 101), new[] { 20, 8 });
        AssertClose(RunFallback<double, Tensor<double>>(() => ActiveLearningEngineOps.AsRows(raw, 12, 8)),
            ActiveLearningEngineOps.AsRows(raw, 12, 8));
        AssertClose(RunFallback<double, Tensor<double>>(() => ActiveLearningEngineOps.SoftmaxRows(raw, 12, 8)),
            ActiveLearningEngineOps.SoftmaxRows(raw, 12, 8), 1e-12);

        // Independent: AsRows(raw, 12, 8) is exactly the first 12 rows of the [20, 8] input, and SoftmaxRows
        // is the row-wise softmax of those rows (random logits, so every row is non-uniform).
        var rawArr = raw.ToArray();
        var asRows = ActiveLearningEngineOps.AsRows(raw, 12, 8);
        Assert.Equal(new[] { 12, 8 }, asRows.Shape.ToArray());
        var asRowsArr = asRows.ToArray();
        for (int i = 0; i < 12 * 8; i++) Assert.Equal(rawArr[i], asRowsArr[i]);

        var softArr = ActiveLearningEngineOps.SoftmaxRows(raw, 12, 8).ToArray();
        Assert.Equal(12 * 8, softArr.Length);
        for (int r = 0; r < 12; r++)
        {
            double rowMax = double.NegativeInfinity;
            for (int c = 0; c < 8; c++) rowMax = Math.Max(rowMax, rawArr[r * 8 + c]);
            double denom = 0.0;
            for (int c = 0; c < 8; c++) denom += Math.Exp(rawArr[r * 8 + c] - rowMax);
            for (int c = 0; c < 8; c++)
                AssertClose(Math.Exp(rawArr[r * 8 + c] - rowMax) / denom, softArr[r * 8 + c], 1e-9);
        }

        // Row 0 is non-uniform, so a uniform 1/8 answer would fail the check above.
        Assert.True(Math.Abs(softArr[0] - 0.125) > 1e-3 || Math.Abs(softArr[1] - 0.125) > 1e-3);

        var probsArr = MakeRandomDoubles(16 * 10, 102, 0.0, 1.0);
        probsArr[0] = -0.5;
        probsArr[1] = -0.1;
        probsArr[10] = 0.7;
        probsArr[11] = 0.7;
        var probs = new Tensor<double>(probsArr, new[] { 16, 10 });
        var posProbs = new Tensor<double>(MakeRandomDoubles(16 * 10, 103, 0.01, 1.0), new[] { 16, 10 });
        AssertClose(RunFallback<double, Tensor<double>>(() => ActiveLearningEngineOps.EntropyRows(posProbs, 1e-10)),
            ActiveLearningEngineOps.EntropyRows(posProbs, 1e-10), 1e-11);
        AssertClose(RunFallback<double, Tensor<double>>(() => ActiveLearningEngineOps.MaxRows(probs)),
            ActiveLearningEngineOps.MaxRows(probs));

        var (ef, es) = RunFallback<double, (Tensor<double>, Tensor<double>)>(() => ActiveLearningEngineOps.TopTwoRows(probs));
        var (af, as2) = ActiveLearningEngineOps.TopTwoRows(probs);
        AssertClose(ef, af);
        AssertClose(es, as2);

        var rows = new Tensor<double>(MakeRandomDoubles(24 * 12, 104), new[] { 24, 12 });
        var rowsZero = new Tensor<double>(new double[3 * 4], new[] { 3, 4 });
        var rowsHuge = new Tensor<double>(new[] { 1e200, 1e200, 0.0, 0.0 }, new[] { 2, 2 });
        var rowsTiny = new Tensor<double>(new[] { 1e-200, 1e-200, 0.0, 0.0 }, new[] { 2, 2 });
        AssertClose(RunFallback<double, Tensor<double>>(() => ActiveLearningEngineOps.DistancesToRow(rows, 5)),
            ActiveLearningEngineOps.DistancesToRow(rows, 5), 1e-11);
        AssertClose(RunFallback<double, Tensor<double>>(() => ActiveLearningEngineOps.ScaledNorms(rowsZero, 1)),
            ActiveLearningEngineOps.ScaledNorms(rowsZero, 1));
        AssertClose(RunFallback<double, Tensor<double>>(() => ActiveLearningEngineOps.ScaledNorms(rowsHuge, 1)),
            ActiveLearningEngineOps.ScaledNorms(rowsHuge, 1), 1e-12);
        AssertClose(RunFallback<double, Tensor<double>>(() => ActiveLearningEngineOps.ScaledNorms(rowsTiny, 1)),
            ActiveLearningEngineOps.ScaledNorms(rowsTiny, 1), 1e-12);

        // Independent: the tiny row [1e-200, 1e-200] has norm sqrt(2) * 1e-200 (its squares underflow, so an
        // unscaled norm would give 0), and the zero row has norm exactly 0. The huge row likewise has sqrt(2) * 1e200.
        var tinyNorms = ActiveLearningEngineOps.ScaledNorms(rowsTiny, 1).ToArray();
        Assert.Equal(2, tinyNorms.Length);
        Assert.True(tinyNorms[0] > 0.0, $"Tiny-row norm underflowed to {tinyNorms[0]}");
        AssertClose(Math.Sqrt(2.0), tinyNorms[0] / 1e-200, 1e-12);
        Assert.Equal(0.0, tinyNorms[1]);
        var hugeNorms = ActiveLearningEngineOps.ScaledNorms(rowsHuge, 1).ToArray();
        Assert.False(double.IsInfinity(hugeNorms[0]), "Huge-row norm overflowed");
        AssertClose(Math.Sqrt(2.0), hugeNorms[0] / 1e200, 1e-12);
        Assert.Equal(0.0, hugeNorms[1]);
        foreach (var zn in ActiveLearningEngineOps.ScaledNorms(rowsZero, 1).ToArray()) Assert.Equal(0.0, zn);

        var norms = ActiveLearningEngineOps.RowNorms(rows);
        AssertClose(RunFallback<double, Tensor<double>>(() => ActiveLearningEngineOps.UnitRows(rows, norms)),
            ActiveLearningEngineOps.UnitRows(rows, norms), 1e-12);
        AssertClose(RunFallback<double, Tensor<double>>(() => ActiveLearningEngineOps.MeanRow(rows)),
            ActiveLearningEngineOps.MeanRow(rows), 1e-12);
        AssertClose(RunFallback<double, Tensor<double>>(() => ActiveLearningEngineOps.UnitScale(rows)),
            ActiveLearningEngineOps.UnitScale(rows), 1e-12);
        AssertClose(RunFallback<double, Tensor<double>>(() => ActiveLearningEngineOps.DistanceBlock(rows, 4, 8)),
            ActiveLearningEngineOps.DistanceBlock(rows, 4, 8), 1e-11);

        var rowsB = new Tensor<double>(MakeRandomDoubles(15 * 12, 105), new[] { 15, 12 });
        AssertClose(RunFallback<double, Tensor<double>>(() => ActiveLearningEngineOps.Distances(rows, rowsB)),
            ActiveLearningEngineOps.Distances(rows, rowsB), 1e-11);
        AssertClose(RunFallback<double, Tensor<double>>(() => ActiveLearningEngineOps.SquaredDistances(rows, rowsB)),
            ActiveLearningEngineOps.SquaredDistances(rows, rowsB), 1e-10);

        var vecs = new List<Vector<double>> { new(MakeRandomDoubles(6, 106)), new(MakeRandomDoubles(6, 107)), new(MakeRandomDoubles(6, 108)) };
        AssertClose(RunFallback<double, Tensor<double>>(() => ActiveLearningEngineOps.StackVectors(vecs)),
            ActiveLearningEngineOps.StackVectors(vecs));

        var scoreVec = new Vector<double>(MakeRandomDoubles(24, 109, 0.0, 10.0));
        var (eMin, eMax, eMean) = RunFallback<double, (double, double, double)>(() => ActiveLearningEngineOps.Statistics(scoreVec));
        var (aMin, aMax, aMean) = ActiveLearningEngineOps.Statistics(scoreVec);
        AssertClose(eMin, aMin);
        AssertClose(eMax, aMax);
        AssertClose(eMean, aMean, 1e-12);

        var candArr = new[] { 1.0, double.NaN, 3.0, 3.0, -5.0, 2.0 };
        var cand = new Tensor<double>(candArr, new[] { 1, 6 });
        var excl = new[] { false, false, true, false, false, false };
        Assert.Equal(
            RunFallback<double, int>(() => ActiveLearningEngineOps.ArgMaxAbove(cand, excl, 0.0)),
            ActiveLearningEngineOps.ArgMaxAbove(cand, excl, 0.0));

        Assert.Equal(
            RunFallback<double, int[]>(() => ActiveLearningEngineOps.SelectWithDiversity(scoreVec, rows, 6)),
            ActiveLearningEngineOps.SelectWithDiversity(scoreVec, rows, 6));

        var mc = new List<Tensor<double>>
        {
            ActiveLearningEngineOps.SoftmaxRows(new Tensor<double>(MakeRandomDoubles(16 * 8, 110), new[] { 16, 8 }), 16, 8),
            ActiveLearningEngineOps.SoftmaxRows(new Tensor<double>(MakeRandomDoubles(16 * 8, 111), new[] { 16, 8 }), 16, 8),
            ActiveLearningEngineOps.SoftmaxRows(new Tensor<double>(MakeRandomDoubles(16 * 8, 112), new[] { 16, 8 }), 16, 8),
        };
        AssertClose(RunFallback<double, Tensor<double>>(() => ActiveLearningEngineOps.BaldScores(mc, 16)),
            ActiveLearningEngineOps.BaldScores(mc, 16), 1e-11);

        var tieArr = new[] { 3.0, 1.0, 2.0, 1.0, 3.0, 0.0, 2.0 };
        var ties = new Tensor<double>(tieArr, new[] { 7 });
        Assert.Equal(
            RunFallback<double, int[]>(() => ActiveLearningEngineOps.StableOrder(ties, false)),
            ActiveLearningEngineOps.StableOrder(ties, false));
        Assert.Equal(
            RunFallback<double, int[]>(() => ActiveLearningEngineOps.StableOrder(ties, true)),
            ActiveLearningEngineOps.StableOrder(ties, true));

        // float
        var rowsF = new Tensor<float>(MakeRandomFloats(16 * 8, 120), new[] { 16, 8 });
        var posProbsF = new Tensor<float>(MakeRandomFloats(16 * 8, 121, 0.01f, 1.0f), new[] { 16, 8 });
        AssertClose(RunFallback<float, Tensor<float>>(() => ActiveLearningEngineOps.EntropyRows(posProbsF, 1e-7f)),
            ActiveLearningEngineOps.EntropyRows(posProbsF, 1e-7f), 1e-4f);
        AssertClose(RunFallback<float, Tensor<float>>(() => ActiveLearningEngineOps.Distances(rowsF, rowsF)),
            ActiveLearningEngineOps.Distances(rowsF, rowsF), 1e-4f);
        AssertClose(RunFallback<float, Tensor<float>>(() => ActiveLearningEngineOps.UnitRows(rowsF, ActiveLearningEngineOps.RowNorms(rowsF))),
            ActiveLearningEngineOps.UnitRows(rowsF, ActiveLearningEngineOps.RowNorms(rowsF)), 1e-4f);
        var scoresF = new Vector<float>(MakeRandomFloats(16, 122, 0.0f, 10.0f));
        Assert.Equal(
            RunFallback<float, int[]>(() => ActiveLearningEngineOps.SelectWithDiversity(scoresF, rowsF, 5)),
            ActiveLearningEngineOps.SelectWithDiversity(scoresF, rowsF, 5));
    }

    [Fact]
    public void WaveletEngineOps_Parity()
    {
        var sig = new Vector<double>(MakeRandomDoubles(128, 201));
        var flt = new Vector<double>(MakeRandomDoubles(8, 202));
        var fltH = new Vector<double>(MakeRandomDoubles(8, 203));
        var sig2 = new Vector<double>(MakeRandomDoubles(100, 204));

        AssertClose(RunFallback<double, Vector<double>>(() => WaveletEngineOps<double>.FullConvolve(sig, flt)),
            WaveletEngineOps<double>.FullConvolve(sig, flt), 1e-11);
        AssertClose(RunFallback<double, Vector<double>>(() => WaveletEngineOps<double>.CenteredConvolve(sig, flt)),
            WaveletEngineOps<double>.CenteredConvolve(sig, flt), 1e-11);
        AssertClose(RunFallback<double, Vector<double>>(() => WaveletEngineOps<double>.Reverse(sig)),
            WaveletEngineOps<double>.Reverse(sig));
        AssertClose(RunFallback<double, Vector<double>>(() => WaveletEngineOps<double>.Decimate(sig, 2, 64)),
            WaveletEngineOps<double>.Decimate(sig, 2, 64));
        AssertClose(RunFallback<double, Vector<double>>(() => WaveletEngineOps<double>.Upsample(sig2, 3)),
            WaveletEngineOps<double>.Upsample(sig2, 3));
        AssertClose(RunFallback<double, Vector<double>>(() => WaveletEngineOps<double>.PeriodicCorrelate(sig, flt, 2, 64, -3, 2)),
            WaveletEngineOps<double>.PeriodicCorrelate(sig, flt, 2, 64, -3, 2), 1e-11);
        AssertClose(RunFallback<double, Vector<double>>(() => WaveletEngineOps<double>.PeriodicCorrelate(sig, flt, 1, 128, 0, 1)),
            WaveletEngineOps<double>.PeriodicCorrelate(sig, flt, 1, 128, 0, 1), 1e-11);
        AssertClose(RunFallback<double, Vector<double>>(() => WaveletEngineOps<double>.PeriodicSynthesis(sig, sig, flt, fltH)),
            WaveletEngineOps<double>.PeriodicSynthesis(sig, sig, flt, fltH), 1e-11);
        AssertClose(RunFallback<double, Vector<double>>(() => WaveletEngineOps<double>.AlternatingSigns(33)),
            WaveletEngineOps<double>.AlternatingSigns(33));
        AssertClose(RunFallback<double, Vector<double>>(() => WaveletEngineOps<double>.QuadratureMirror(flt)),
            WaveletEngineOps<double>.QuadratureMirror(flt));
        AssertClose(RunFallback<double, Tensor<double>>(() => WaveletEngineOps<double>.CenteredGrid(17)),
            WaveletEngineOps<double>.CenteredGrid(17));
        AssertClose(RunFallback<double, Vector<double>>(() => WaveletEngineOps<double>.AddTruncated(sig, sig2)),
            WaveletEngineOps<double>.AddTruncated(sig, sig2));

        var wArr = MakeRandomDoubles(128, 205);
        var dwArr = MakeRandomDoubles(128, 206);
        wArr[5] = 0.0;
        dwArr[5] = 1e-12;
        var w = new Tensor<double>(wArr, new[] { 128 });
        var dw = new Tensor<double>(dwArr, new[] { 128 });
        var (ea, ed) = RunFallback<double, (Vector<double>, Vector<double>)>(() => WaveletEngineOps<double>.PointwiseDecompose(sig, w, dw));
        var (aa, ad) = WaveletEngineOps<double>.PointwiseDecompose(sig, w, dw);
        AssertClose(ea, aa);
        AssertClose(ed, ad);
        AssertClose(RunFallback<double, Vector<double>>(() => WaveletEngineOps<double>.PointwiseReconstruct(ea, ed, w, dw)),
            WaveletEngineOps<double>.PointwiseReconstruct(ea, ed, w, dw), 1e-11);

        // float
        var sigF = new Vector<float>(MakeRandomFloats(64, 210));
        var fltF = new Vector<float>(MakeRandomFloats(6, 211));
        AssertClose(RunFallback<float, Vector<float>>(() => WaveletEngineOps<float>.FullConvolve(sigF, fltF)),
            WaveletEngineOps<float>.FullConvolve(sigF, fltF), 1e-4f);
        AssertClose(RunFallback<float, Vector<float>>(() => WaveletEngineOps<float>.PeriodicSynthesis(sigF, sigF, fltF, fltF)),
            WaveletEngineOps<float>.PeriodicSynthesis(sigF, sigF, fltF, fltF), 1e-4f);

        // complex double & float
        var cSig = new Vector<Complex<double>>(64);
        var cFlt = new Vector<Complex<double>>(6);
        var cSig2 = new Vector<Complex<double>>(50);
        var cr1 = MakeRandomDoubles(64, 220);
        var ci1 = MakeRandomDoubles(64, 221);
        var cr2 = MakeRandomDoubles(6, 222);
        var ci2 = MakeRandomDoubles(6, 223);
        for (int i = 0; i < 64; i++) cSig[i] = new Complex<double>(cr1[i], ci1[i]);
        for (int i = 0; i < 6; i++) cFlt[i] = new Complex<double>(cr2[i], ci2[i]);
        for (int i = 0; i < 50; i++) cSig2[i] = new Complex<double>(ci1[i], cr1[i]);

        AssertClose(RunFallback<Complex<double>, Vector<Complex<double>>>(() => ComplexWaveletEngineOps<double>.FullConvolve(cSig, cFlt)),
            ComplexWaveletEngineOps<double>.FullConvolve(cSig, cFlt), 1e-11);
        AssertClose(RunFallback<Complex<double>, Vector<Complex<double>>>(() => ComplexWaveletEngineOps<double>.CenteredConvolve(cSig, cFlt)),
            ComplexWaveletEngineOps<double>.CenteredConvolve(cSig, cFlt), 1e-11);
        AssertClose(RunFallback<Complex<double>, Vector<Complex<double>>>(() => ComplexWaveletEngineOps<double>.Reverse(cSig)),
            ComplexWaveletEngineOps<double>.Reverse(cSig));
        AssertClose(RunFallback<Complex<double>, Vector<Complex<double>>>(() => ComplexWaveletEngineOps<double>.Decimate(cSig, 2, 32)),
            ComplexWaveletEngineOps<double>.Decimate(cSig, 2, 32));
        AssertClose(RunFallback<Complex<double>, Vector<Complex<double>>>(() => ComplexWaveletEngineOps<double>.Upsample(cSig2, 2)),
            ComplexWaveletEngineOps<double>.Upsample(cSig2, 2));
        AssertClose(RunFallback<Complex<double>, Vector<Complex<double>>>(() => ComplexWaveletEngineOps<double>.AddTruncated(cSig, cSig2)),
            ComplexWaveletEngineOps<double>.AddTruncated(cSig, cSig2));

        var cSigF = new Vector<Complex<float>>(32);
        var cFltF = new Vector<Complex<float>>(4);
        for (int i = 0; i < 32; i++) cSigF[i] = new Complex<float>((float)cr1[i], (float)ci1[i]);
        for (int i = 0; i < 4; i++) cFltF[i] = new Complex<float>((float)cr2[i], (float)ci2[i]);
        AssertClose(RunFallback<Complex<float>, Vector<Complex<float>>>(() => ComplexWaveletEngineOps<float>.FullConvolve(cSigF, cFltF)),
            ComplexWaveletEngineOps<float>.FullConvolve(cSigF, cFltF), 1e-4f);
    }

    [Fact]
    public void SpeechRecognitionEngineOps_Parity()
    {
        var logitsArr = MakeRandomDoubles(24 * 12, 301, -4.0, 4.0);
        logitsArr[0] = double.NaN;
        logitsArr[1] = 2.0;
        logitsArr[2] = 2.0;
        for (int v = 0; v < 12; v++) logitsArr[12 + v] = double.NaN;
        var logits = new Tensor<double>(logitsArr, new[] { 24, 12 });

        Assert.Equal(
            RunFallback<double, int[]>(() => SpeechRecognitionEngineOps.FrameArgMax(logits)),
            SpeechRecognitionEngineOps.FrameArgMax(logits));

        var chunks = new List<Tensor<double>>
        {
            new(MakeRandomDoubles(10, 302), new[] { 2, 5 }),
            new(MakeRandomDoubles(7, 303), new[] { 7 }),
            new(MakeRandomDoubles(12, 304), new[] { 3, 4 }),
        };
        AssertClose(RunFallback<double, Tensor<double>>(() => SpeechRecognitionEngineOps.ConcatFlat(chunks)),
            SpeechRecognitionEngineOps.ConcatFlat(chunks));

        var beamLogits = new Tensor<double>(MakeRandomDoubles(20 * 10, 305, -3.0, 3.0), new[] { 20, 10 });
        Assert.Equal(
            RunFallback<double, List<int>>(() => SpeechRecognitionEngineOps.CtcPrefixBeamSearch(beamLogits, 4, 0)),
            SpeechRecognitionEngineOps.CtcPrefixBeamSearch(beamLogits, 4, 0));
        Assert.Equal(
            RunFallback<double, List<int>>(() => SpeechRecognitionEngineOps.CtcPrefixBeamSearch(beamLogits, 1, 9)),
            SpeechRecognitionEngineOps.CtcPrefixBeamSearch(beamLogits, 1, 9));

        var beamLogitsF = new Tensor<float>(MakeRandomFloats(16 * 8, 306, -3.0f, 3.0f), new[] { 16, 8 });
        Assert.Equal(
            RunFallback<float, int[]>(() => SpeechRecognitionEngineOps.FrameArgMax(beamLogitsF)),
            SpeechRecognitionEngineOps.FrameArgMax(beamLogitsF));
        Assert.Equal(
            RunFallback<float, List<int>>(() => SpeechRecognitionEngineOps.CtcPrefixBeamSearch(beamLogitsF, 4, 0)),
            SpeechRecognitionEngineOps.CtcPrefixBeamSearch(beamLogitsF, 4, 0));
    }

    [Fact]
    public void TabularEngineOps_Parity()
    {
        var data = new Matrix<double>(20, 8);
        MakeRandomDoubles(20 * 8, 401).AsSpan().CopyTo(data.AsWritableSpan());
        var data2 = new Matrix<double>(6, 8);
        MakeRandomDoubles(6 * 8, 402).AsSpan().CopyTo(data2.AsWritableSpan());

        var eDist = RunFallback<double, Tensor<double>>(() => TabularEngineOps<double>.PairwiseDistances(data));
        var aDist = TabularEngineOps<double>.PairwiseDistances(data);
        AssertClose(eDist, aDist, 1e-11);

        var from = new[] { 0, 3, 5, 19, 2 };
        var to = new[] { 1, 10, 4, 0, 2 };
        var gaps = new Vector<double>(new[] { 0.25, 0.5, 0.75, 0.1, 0.9 });
        AssertClose(RunFallback<double, Matrix<double>>(() => TabularEngineOps<double>.InterpolateRows(data, from, to, gaps, 8)),
            TabularEngineOps<double>.InterpolateRows(data, from, to, gaps, 8), 1e-12);

        Assert.Equal(
            RunFallback<double, int[]>(() => TabularEngineOps<double>.NearestNeighbors(eDist, 3, 5)),
            TabularEngineOps<double>.NearestNeighbors(eDist, 3, 5));

        AssertClose(RunFallback<double, Matrix<double>>(() => TabularEngineOps<double>.ConcatenateRows(data, data2)),
            TabularEngineOps<double>.ConcatenateRows(data, data2));

        var labels = new Vector<double>(new double[] { 2, 0, 2, 1, 0, 3, 1, 2, 0, 0, 1, 3, 2, 2, 1, 0, 3, 1, 0, 2 });
        var labels2 = new Vector<double>(new double[] { 1, 2, 3, 0, 1, 2 });
        AssertClose(RunFallback<double, Vector<double>>(() => TabularEngineOps<double>.ConcatenateLabels(labels, 7, labels2, 4)),
            TabularEngineOps<double>.ConcatenateLabels(labels, 7, labels2, 4));
        AssertClose(RunFallback<double, Vector<double>>(() => TabularEngineOps<double>.Filled(11, 3.5)),
            TabularEngineOps<double>.Filled(11, 3.5));

        var (eSelD, eSelL) = RunFallback<double, (Matrix<double>, Vector<double>)>(() => TabularEngineOps<double>.SelectRows(data, labels, from));
        var (aSelD, aSelL) = TabularEngineOps<double>.SelectRows(data, labels, from);
        AssertClose(eSelD, aSelD);
        AssertClose(eSelL, aSelL);

        Assert.Equal(
            RunFallback<double, int[]>(() => TabularEngineOps<double>.IndicesEqualTo(labels, 2.0)),
            TabularEngineOps<double>.IndicesEqualTo(labels, 2.0));

        List<double> eCls = new(), aCls = new();
        int[] eCnt = Array.Empty<int>(), aCnt = Array.Empty<int>();
        var eIdx = RunFallback<double, int[]>(() => TabularEngineOps<double>.ClassIndices(labels, out eCls, out eCnt));
        var aIdx = TabularEngineOps<double>.ClassIndices(labels, out aCls, out aCnt);
        Assert.Equal(eCls, aCls);
        Assert.Equal(eCnt, aCnt);
        Assert.Equal(eIdx, aIdx);

        Assert.Equal(
            RunFallback<double, int>(() => TabularEngineOps<double>.IndexOf(eCls, 3.0)),
            TabularEngineOps<double>.IndexOf(eCls, 3.0));
        Assert.Equal(-1, TabularEngineOps<double>.IndexOf(eCls, 99.0));

        // float
        var dataF = new Matrix<float>(12, 6);
        MakeRandomFloats(12 * 6, 410).AsSpan().CopyTo(dataF.AsWritableSpan());
        AssertClose(RunFallback<float, Tensor<float>>(() => TabularEngineOps<float>.PairwiseDistances(dataF)),
            TabularEngineOps<float>.PairwiseDistances(dataF), 1e-4f);
    }

    [Fact]
    public void UnlearningEngineOps_Parity()
    {
        var updates = new List<Tensor<double>>
        {
            new(MakeRandomDoubles(64, 501), new[] { 64 }),
            new(MakeRandomDoubles(40, 502), new[] { 40 }),
            new(MakeRandomDoubles(80, 503), new[] { 80 }),
        };

        AssertClose(RunFallback<double, Tensor<double>>(() => UnlearningEngineOps.SumFitted(updates, 64)),
            UnlearningEngineOps.SumFitted(updates, 64), 1e-11);
        AssertClose(RunFallback<double, Tensor<double>>(() => UnlearningEngineOps.SumFittedWide(updates, 64)),
            UnlearningEngineOps.SumFittedWide(updates, 64), 1e-11);
        AssertClose(RunFallback<double, Tensor<double>>(() => UnlearningEngineOps.MeanFitted(updates, 64)),
            UnlearningEngineOps.MeanFitted(updates, 64), 1e-11);
        AssertClose(RunFallback<double, double>(() => UnlearningEngineOps.L2Distance(updates[0], updates[1])),
            UnlearningEngineOps.L2Distance(updates[0], updates[1]), 1e-11);
        AssertClose(RunFallback<double, double>(() => UnlearningEngineOps.Dot(updates[0], updates[0])),
            UnlearningEngineOps.Dot(updates[0], updates[0]), 1e-11);
        AssertClose(RunFallback<double, double>(() => UnlearningEngineOps.Sum(updates[0])),
            UnlearningEngineOps.Sum(updates[0]), 1e-11);

        var bytes = MakeRandomBytes(128 * UnlearningEngineOps.RandomBytesPerNormal, 504);
        AssertClose(RunFallback<double, Tensor<double>>(() => UnlearningEngineOps.StandardNormalsFromBytes<double>(bytes, 128)),
            UnlearningEngineOps.StandardNormalsFromBytes<double>(bytes, 128), 1e-12);
        AssertClose(RunFallback<float, Tensor<float>>(() => UnlearningEngineOps.StandardNormalsFromBytes<float>(bytes, 128)),
            UnlearningEngineOps.StandardNormalsFromBytes<float>(bytes, 128), 1e-5f);

        AssertClose(RunFallback<double, Tensor<double>>(() => UnlearningEngineOps.InfluenceScores(updates, 64)),
            UnlearningEngineOps.InfluenceScores(updates, 64), 1e-11);

        // NaN propagation in InfluenceScores
        var nanArr = MakeRandomDoubles(16, 505);
        nanArr[3] = double.NaN;
        var nanUpdates = new List<Tensor<double>> { new(nanArr, new[] { 16 }), new(MakeRandomDoubles(16, 506), new[] { 16 }) };
        AssertClose(RunFallback<double, Tensor<double>>(() => UnlearningEngineOps.InfluenceScores(nanUpdates, 16)),
            UnlearningEngineOps.InfluenceScores(nanUpdates, 16), 1e-11);

        // float
        var updatesF = new List<Tensor<float>>
        {
            new(MakeRandomFloats(32, 510), new[] { 32 }),
            new(MakeRandomFloats(20, 511), new[] { 20 }),
        };
        AssertClose(RunFallback<float, Tensor<float>>(() => UnlearningEngineOps.MeanFitted(updatesF, 32)),
            UnlearningEngineOps.MeanFitted(updatesF, 32), 1e-5f);
        AssertClose(RunFallback<float, Tensor<float>>(() => UnlearningEngineOps.InfluenceScores(updatesF, 32)),
            UnlearningEngineOps.InfluenceScores(updatesF, 32), 1e-4f);
    }

    [Fact]
    public void VerticalEngineOps_Parity()
    {
        var xArr = MakeRandomDoubles(16 * 32, 601);
        xArr[0] = double.NaN;
        xArr[1] = 0.0;
        xArr[2] = -2.0;
        xArr[3] = 3.0;
        var x = new Tensor<double>(xArr, new[] { 16, 32 });
        var bias = new Tensor<double>(MakeRandomDoubles(32, 602), new[] { 32 });
        var grad = new Tensor<double>(MakeRandomDoubles(16 * 32, 603), new[] { 16, 32 });

        AssertClose(RunFallback<double, Tensor<double>>(() => VerticalEngineOps.AddBias(x, bias, 16, 32)),
            VerticalEngineOps.AddBias(x, bias, 16, 32));
        AssertClose(RunFallback<double, Tensor<double>>(() => VerticalEngineOps.Relu(x)),
            VerticalEngineOps.Relu(x));
        AssertClose(RunFallback<double, Tensor<double>>(() => VerticalEngineOps.ReluGradient(grad, x, true)),
            VerticalEngineOps.ReluGradient(grad, x, true));
        AssertClose(RunFallback<double, Tensor<double>>(() => VerticalEngineOps.ReluGradient(grad, x, false)),
            VerticalEngineOps.ReluGradient(grad, x, false));

        var xClean = new Tensor<double>(MakeRandomDoubles(16 * 32, 604), new[] { 16, 32 });
        AssertClose(RunFallback<double, Tensor<double>>(() => VerticalEngineOps.SumOverBatch(xClean, 16, 32)),
            VerticalEngineOps.SumOverBatch(xClean, 16, 32), 1e-11);

        var p1 = new Tensor<double>(MakeRandomDoubles(256, 605), new[] { 256 });
        var p2 = new Tensor<double>(p1.ToArray(), new[] { 256 });
        var g = new Tensor<double>(MakeRandomDoubles(300, 606), new[] { 300 });
        RunFallback<double, int>(() => { VerticalEngineOps.UpdateInPlace(p1, g, 0.05); return 0; });
        VerticalEngineOps.UpdateInPlace(p2, g, 0.05);
        AssertClose(p1, p2, 1e-12);

        // float
        var xF = new Tensor<float>(MakeRandomFloats(16 * 32, 610), new[] { 16, 32 });
        var gF = new Tensor<float>(MakeRandomFloats(16 * 32, 611), new[] { 16, 32 });
        AssertClose(RunFallback<float, Tensor<float>>(() => VerticalEngineOps.ReluGradient(gF, xF, true)),
            VerticalEngineOps.ReluGradient(gF, xF, true));
        var p1F = new Tensor<float>(MakeRandomFloats(256, 612), new[] { 256 });
        var p2F = new Tensor<float>(p1F.ToArray(), new[] { 256 });
        RunFallback<float, int>(() => { VerticalEngineOps.UpdateInPlace(p1F, gF, 0.01); return 0; });
        VerticalEngineOps.UpdateInPlace(p2F, gF, 0.01);
        AssertClose(p1F, p2F, 1e-5f);
    }

    [Fact]
    public void Benchmark_Wave12_Hotpaths()
    {
        // 1. ActiveLearningEngineOps
        var alProbs = new Tensor<double>(MakeRandomDoubles(4096 * 64, 1, 0.001, 1.0), new[] { 4096, 64 });
        var b01 = Measure(() => { if (ActiveLearningEngineOps.EntropyRows(alProbs, 1e-10).Length == 0) throw new InvalidOperationException(); });
        _output.WriteLine($"BENCH|ActiveLearning.EntropyRows(4096x64)|{b01.MedianMs:F4}|{b01.AllocBytes}");

        var b02 = Measure(() => { var (f, s) = ActiveLearningEngineOps.TopTwoRows(alProbs); if (f.Length + s.Length == 0) throw new InvalidOperationException(); });
        _output.WriteLine($"BENCH|ActiveLearning.TopTwoRows(4096x64)|{b02.MedianMs:F4}|{b02.AllocBytes}");

        var alRows = new Tensor<double>(MakeRandomDoubles(4096 * 64, 2), new[] { 4096, 64 });
        var b03 = Measure(() => { if (ActiveLearningEngineOps.DistancesToRow(alRows, 7).Length == 0) throw new InvalidOperationException(); });
        _output.WriteLine($"BENCH|ActiveLearning.DistancesToRow(4096x64)|{b03.MedianMs:F4}|{b03.AllocBytes}");

        var b04 = Measure(() => { if (ActiveLearningEngineOps.ScaledNorms(alRows, 1).Length == 0) throw new InvalidOperationException(); });
        _output.WriteLine($"BENCH|ActiveLearning.ScaledNorms(4096x64)|{b04.MedianMs:F4}|{b04.AllocBytes}");

        var alSmall = new Tensor<double>(MakeRandomDoubles(256 * 64, 3), new[] { 256, 64 });
        var b05 = Measure(() => { if (ActiveLearningEngineOps.Distances(alSmall, alSmall).Length == 0) throw new InvalidOperationException(); });
        _output.WriteLine($"BENCH|ActiveLearning.Distances(256x256,d=64)|{b05.MedianMs:F4}|{b05.AllocBytes}");

        var alPool = new Tensor<double>(MakeRandomDoubles(1024 * 32, 4), new[] { 1024, 32 });
        var alScores = new Vector<double>(MakeRandomDoubles(1024, 5, 0.0, 10.0));
        var b06 = Measure(() => { if (ActiveLearningEngineOps.SelectWithDiversity(alScores, alPool, 16).Length == 0) throw new InvalidOperationException(); });
        _output.WriteLine($"BENCH|ActiveLearning.SelectWithDiversity(1024x32,k=16)|{b06.MedianMs:F4}|{b06.AllocBytes}");

        var alMc = new List<Tensor<double>>();
        for (int m = 0; m < 8; m++) alMc.Add(new Tensor<double>(MakeRandomDoubles(1024 * 32, 10 + m, 0.001, 1.0), new[] { 1024, 32 }));
        var b07 = Measure(() => { if (ActiveLearningEngineOps.BaldScores(alMc, 1024).Length == 0) throw new InvalidOperationException(); });
        _output.WriteLine($"BENCH|ActiveLearning.BaldScores(8x1024x32)|{b07.MedianMs:F4}|{b07.AllocBytes}");

        var alSort = new Tensor<double>(MakeRandomDoubles(8192, 6), new[] { 8192 });
        var b08 = Measure(() => { if (ActiveLearningEngineOps.StableOrder(alSort, true).Length == 0) throw new InvalidOperationException(); });
        _output.WriteLine($"BENCH|ActiveLearning.StableOrder(8192)|{b08.MedianMs:F4}|{b08.AllocBytes}");

        // 2. WaveletEngineOps
        var wSig = new Vector<double>(MakeRandomDoubles(4096, 20));
        var wFlt = new Vector<double>(MakeRandomDoubles(16, 21));
        var wFltH = new Vector<double>(MakeRandomDoubles(16, 22));
        var b09 = Measure(() => { if (WaveletEngineOps<double>.FullConvolve(wSig, wFlt).Length == 0) throw new InvalidOperationException(); });
        _output.WriteLine($"BENCH|Wavelet.FullConvolve(4096,16)|{b09.MedianMs:F4}|{b09.AllocBytes}");

        var b10 = Measure(() => { if (WaveletEngineOps<double>.PeriodicCorrelate(wSig, wFlt, 2, 2048, -3, 1).Length == 0) throw new InvalidOperationException(); });
        _output.WriteLine($"BENCH|Wavelet.PeriodicCorrelate(4096,16,s=2)|{b10.MedianMs:F4}|{b10.AllocBytes}");

        var wHalf = new Vector<double>(MakeRandomDoubles(2048, 23));
        var b11 = Measure(() => { if (WaveletEngineOps<double>.PeriodicSynthesis(wHalf, wHalf, wFlt, wFltH).Length == 0) throw new InvalidOperationException(); });
        _output.WriteLine($"BENCH|Wavelet.PeriodicSynthesis(2048,16)|{b11.MedianMs:F4}|{b11.AllocBytes}");

        var wBig = new Vector<double>(MakeRandomDoubles(16384, 24));
        var wVal = new Tensor<double>(MakeRandomDoubles(16384, 25), new[] { 16384 });
        var wDer = new Tensor<double>(MakeRandomDoubles(16384, 26), new[] { 16384 });
        var b12 = Measure(() => { if (WaveletEngineOps<double>.PointwiseReconstruct(wBig, wBig, wVal, wDer).Length == 0) throw new InvalidOperationException(); });
        _output.WriteLine($"BENCH|Wavelet.PointwiseReconstruct(16384)|{b12.MedianMs:F4}|{b12.AllocBytes}");

        var b13 = Measure(() => { if (WaveletEngineOps<double>.AlternatingSigns(16384).Length == 0) throw new InvalidOperationException(); });
        _output.WriteLine($"BENCH|Wavelet.AlternatingSigns(16384)|{b13.MedianMs:F4}|{b13.AllocBytes}");

        var cwSig = new Vector<Complex<double>>(1024);
        var cwFlt = new Vector<Complex<double>>(16);
        for (int i = 0; i < 1024; i++) cwSig[i] = new Complex<double>(wSig[i], wSig[i + 1]);
        for (int i = 0; i < 16; i++) cwFlt[i] = new Complex<double>(wFlt[i], wFltH[i]);
        var b14 = Measure(() => { if (ComplexWaveletEngineOps<double>.FullConvolve(cwSig, cwFlt).Length == 0) throw new InvalidOperationException(); });
        _output.WriteLine($"BENCH|ComplexWavelet.FullConvolve(1024,16)|{b14.MedianMs:F4}|{b14.AllocBytes}");

        // 3. SpeechRecognitionEngineOps
        var srLogits = new Tensor<double>(MakeRandomDoubles(512 * 128, 30), new[] { 512, 128 });
        var b15 = Measure(() => { if (SpeechRecognitionEngineOps.FrameArgMax(srLogits).Length == 0) throw new InvalidOperationException(); });
        _output.WriteLine($"BENCH|SpeechRec.FrameArgMax(512x128)|{b15.MedianMs:F4}|{b15.AllocBytes}");

        var srBeam = new Tensor<double>(MakeRandomDoubles(100 * 64, 31, -3.0, 3.0), new[] { 100, 64 });
        var b16 = Measure(() => { if (SpeechRecognitionEngineOps.CtcPrefixBeamSearch(srBeam, 8, 0) is null) throw new InvalidOperationException(); });
        _output.WriteLine($"BENCH|SpeechRec.CtcPrefixBeamSearch(100x64,B=8)|{b16.MedianMs:F4}|{b16.AllocBytes}");

        // 4. TabularEngineOps
        var tabData = new Matrix<double>(256, 32);
        MakeRandomDoubles(256 * 32, 40).AsSpan().CopyTo(tabData.AsWritableSpan());
        var b17 = Measure(() => { if (TabularEngineOps<double>.PairwiseDistances(tabData).Length == 0) throw new InvalidOperationException(); });
        _output.WriteLine($"BENCH|Tabular.PairwiseDistances(256x32)|{b17.MedianMs:F4}|{b17.AllocBytes}");

        var rng = new Random(41);
        var tabFrom = new int[2048];
        var tabTo = new int[2048];
        for (int i = 0; i < 2048; i++) { tabFrom[i] = rng.Next(256); tabTo[i] = rng.Next(256); }
        var tabGaps = new Vector<double>(MakeRandomDoubles(2048, 42, 0.0, 1.0));
        var b18 = Measure(() => { if (TabularEngineOps<double>.InterpolateRows(tabData, tabFrom, tabTo, tabGaps, 2048).Rows == 0) throw new InvalidOperationException(); });
        _output.WriteLine($"BENCH|Tabular.InterpolateRows(2048x32)|{b18.MedianMs:F4}|{b18.AllocBytes}");

        var tabDist = new Tensor<double>(MakeRandomDoubles(512 * 512, 43, 0.0, 10.0), new[] { 512, 512 });
        var b19 = Measure(() => { if (TabularEngineOps<double>.NearestNeighbors(tabDist, 10, 10).Length == 0) throw new InvalidOperationException(); });
        _output.WriteLine($"BENCH|Tabular.NearestNeighbors(512,k=10)|{b19.MedianMs:F4}|{b19.AllocBytes}");

        var tabLblArr = new double[16384];
        for (int i = 0; i < tabLblArr.Length; i++) tabLblArr[i] = rng.Next(16);
        var tabLbl = new Vector<double>(tabLblArr);
        var b20 = Measure(() => { if (TabularEngineOps<double>.ClassIndices(tabLbl, out _, out _).Length == 0) throw new InvalidOperationException(); });
        _output.WriteLine($"BENCH|Tabular.ClassIndices(16384,16c)|{b20.MedianMs:F4}|{b20.AllocBytes}");

        // 5. UnlearningEngineOps
        var ulUpdates = new List<Tensor<double>>();
        for (int u = 0; u < 16; u++) ulUpdates.Add(new Tensor<double>(MakeRandomDoubles(16384, 50 + u), new[] { 16384 }));
        var b21 = Measure(() => { if (UnlearningEngineOps.SumFitted(ulUpdates, 16384).Length == 0) throw new InvalidOperationException(); });
        _output.WriteLine($"BENCH|Unlearning.SumFitted(16x16384)|{b21.MedianMs:F4}|{b21.AllocBytes}");

        var ulBytes = MakeRandomBytes(16384 * UnlearningEngineOps.RandomBytesPerNormal, 70);
        var b22 = Measure(() => { if (UnlearningEngineOps.StandardNormalsFromBytes<double>(ulBytes, 16384).Length == 0) throw new InvalidOperationException(); });
        _output.WriteLine($"BENCH|Unlearning.StandardNormalsFromBytes(16384)|{b22.MedianMs:F4}|{b22.AllocBytes}");

        var ulInf = new List<Tensor<double>>();
        for (int u = 0; u < 16; u++) ulInf.Add(new Tensor<double>(MakeRandomDoubles(8192, 80 + u), new[] { 8192 }));
        var b23 = Measure(() => { if (UnlearningEngineOps.InfluenceScores(ulInf, 8192).Length == 0) throw new InvalidOperationException(); });
        _output.WriteLine($"BENCH|Unlearning.InfluenceScores(16x8192)|{b23.MedianMs:F4}|{b23.AllocBytes}");

        // 6. VerticalEngineOps
        var vX = new Tensor<double>(MakeRandomDoubles(256 * 1024, 90), new[] { 256, 1024 });
        var vBias = new Tensor<double>(MakeRandomDoubles(1024, 91), new[] { 1024 });
        var vGrad = new Tensor<double>(MakeRandomDoubles(256 * 1024, 92), new[] { 256, 1024 });
        var b24 = Measure(() => { if (VerticalEngineOps.AddBias(vX, vBias, 256, 1024).Length == 0) throw new InvalidOperationException(); });
        _output.WriteLine($"BENCH|Vertical.AddBias(256x1024)|{b24.MedianMs:F4}|{b24.AllocBytes}");

        var b25 = Measure(() => { if (VerticalEngineOps.Relu(vX).Length == 0) throw new InvalidOperationException(); });
        _output.WriteLine($"BENCH|Vertical.Relu(256x1024)|{b25.MedianMs:F4}|{b25.AllocBytes}");

        var b26 = Measure(() => { if (VerticalEngineOps.ReluGradient(vGrad, vX, true).Length == 0) throw new InvalidOperationException(); });
        _output.WriteLine($"BENCH|Vertical.ReluGradient(256x1024)|{b26.MedianMs:F4}|{b26.AllocBytes}");

        var vParam = new Tensor<double>(MakeRandomDoubles(262144, 93), new[] { 262144 });
        var vPGrad = new Tensor<double>(MakeRandomDoubles(262144, 94), new[] { 262144 });
        var b27 = Measure(() => { VerticalEngineOps.UpdateInPlace(vParam, vPGrad, 0.001); });
        _output.WriteLine($"BENCH|Vertical.UpdateInPlace(262144)|{b27.MedianMs:F4}|{b27.AllocBytes}");

        // ---------------------------------------------------------------------
        // Untimed validation of every benchmarked workload (outside Measure).
        // Independent brute-force references where practical; the rest are compared
        // with the tape-forced fallback (an active GradientTape routes each helper
        // through its separate engine-composed implementation).
        // ---------------------------------------------------------------------

        // ActiveLearning: entropy, top two, distances and norms against brute force.
        var probArr = alProbs.ToArray();
        var vEnt = ActiveLearningEngineOps.EntropyRows(alProbs, 1e-10).ToArray();
        var (vFirst, vSecond) = ActiveLearningEngineOps.TopTwoRows(alProbs);
        var vFirstArr = vFirst.ToArray();
        var vSecondArr = vSecond.ToArray();
        Assert.Equal(4096, vEnt.Length);
        for (int i = 0; i < 4096; i++)
        {
            double h = 0.0, top1 = 0.0, top2 = 0.0;
            for (int c = 0; c < 64; c++)
            {
                double p = probArr[i * 64 + c];
                h -= (p + 1e-10) * Math.Log(p + 1e-10);
                if (p > top1) { top2 = top1; top1 = p; }
                else if (p > top2) top2 = p;
            }

            AssertClose(h, vEnt[i], 1e-9);
            Assert.Equal(top1, vFirstArr[i]);
            Assert.Equal(top2, vSecondArr[i]);
        }

        var rowArr = alRows.ToArray();
        var vToRow = ActiveLearningEngineOps.DistancesToRow(alRows, 7).ToArray();
        var vNorms = ActiveLearningEngineOps.ScaledNorms(alRows, 1).ToArray();
        Assert.Equal(4096, vToRow.Length);
        Assert.Equal(4096, vNorms.Length);
        for (int i = 0; i < 4096; i++)
        {
            double dd = 0.0, nn = 0.0;
            for (int c = 0; c < 64; c++)
            {
                double diff = rowArr[i * 64 + c] - rowArr[7 * 64 + c];
                dd += diff * diff;
                nn += rowArr[i * 64 + c] * rowArr[i * 64 + c];
            }

            AssertClose(Math.Sqrt(dd), vToRow[i], 1e-12);
            AssertClose(Math.Sqrt(nn), vNorms[i], 1e-12);
        }

        Assert.Equal(0.0, vToRow[7]);

        var smallArr = alSmall.ToArray();
        var vDist = ActiveLearningEngineOps.Distances(alSmall, alSmall);
        Assert.Equal(new[] { 256, 256 }, vDist.Shape.ToArray());
        var vDistArr = vDist.ToArray();
        for (int i = 0; i < 256; i++)
            for (int j = 0; j < 256; j++)
            {
                double dd = 0.0;
                for (int c = 0; c < 64; c++)
                {
                    double diff = smallArr[i * 64 + c] - smallArr[j * 64 + c];
                    dd += diff * diff;
                }

                AssertClose(Math.Sqrt(dd), vDistArr[i * 256 + j], 1e-10);
            }

        Assert.Equal(RunFallback<double, int[]>(() => ActiveLearningEngineOps.SelectWithDiversity(alScores, alPool, 16)),
            ActiveLearningEngineOps.SelectWithDiversity(alScores, alPool, 16));
        AssertClose(RunFallback<double, Tensor<double>>(() => ActiveLearningEngineOps.BaldScores(alMc, 1024)),
            ActiveLearningEngineOps.BaldScores(alMc, 1024), 1e-9);

        var sortArr = alSort.ToArray();
        var refOrder = Enumerable.Range(0, sortArr.Length).OrderByDescending(k => sortArr[k]).ToArray();
        Assert.Equal(refOrder, ActiveLearningEngineOps.StableOrder(alSort, true));

        // Wavelet: full convolution, pointwise reconstruction and the sign pattern against brute force.
        var vConv = WaveletEngineOps<double>.FullConvolve(wSig, wFlt);
        Assert.Equal(4096 + 16 - 1, vConv.Length);
        for (int i = 0; i < vConv.Length; i++)
        {
            double acc = 0.0;
            for (int j = 0; j < 16; j++)
                if (i - j >= 0 && i - j < 4096) acc += wSig[i - j] * wFlt[j];
            AssertClose(acc, vConv[i], 1e-10);
        }

        AssertClose(RunFallback<double, Vector<double>>(() => WaveletEngineOps<double>.PeriodicCorrelate(wSig, wFlt, 2, 2048, -3, 1)),
            WaveletEngineOps<double>.PeriodicCorrelate(wSig, wFlt, 2, 2048, -3, 1), 1e-10);
        AssertClose(RunFallback<double, Vector<double>>(() => WaveletEngineOps<double>.PeriodicSynthesis(wHalf, wHalf, wFlt, wFltH)),
            WaveletEngineOps<double>.PeriodicSynthesis(wHalf, wHalf, wFlt, wFltH), 1e-10);

        var vRec = WaveletEngineOps<double>.PointwiseReconstruct(wBig, wBig, wVal, wDer);
        Assert.Equal(16384, vRec.Length);
        for (int i = 0; i < 16384; i++)
        {
            double w0 = wVal[i], w1 = wDer[i];
            double den = w0 * w0 + w1 * w1;
            double expected = Math.Abs(den) <= 1e-10 ? wBig[i] + wBig[i] : (wBig[i] * w0 + wBig[i] * w1) / den;
            AssertClose(expected, vRec[i], 1e-10);
        }

        var vSigns = WaveletEngineOps<double>.AlternatingSigns(16384);
        Assert.Equal(16384, vSigns.Length);
        for (int i = 0; i < 16384; i++) Assert.Equal(i % 2 == 0 ? 1.0 : -1.0, vSigns[i]);

        AssertClose(RunFallback<double, Vector<Complex<double>>>(() => ComplexWaveletEngineOps<double>.FullConvolve(cwSig, cwFlt)),
            ComplexWaveletEngineOps<double>.FullConvolve(cwSig, cwFlt), 1e-10);

        // SpeechRecognition: first-argmax frames and a CTC transcript known by construction.
        var srArr = srLogits.ToArray();
        var refFrames = new int[512];
        for (int i = 0; i < 512; i++)
            for (int c = 1; c < 128; c++)
                if (srArr[i * 128 + c] > srArr[i * 128 + refFrames[i]]) refFrames[i] = c;
        Assert.Equal(refFrames, SpeechRecognitionEngineOps.FrameArgMax(srLogits));

        // Frames dominated (logit 20 vs 0) by 1 1 _ 2 2 _ 2 1 (blank 0) collapse to the transcript 1 2 2 1:
        // the repeated 2 survives only because a blank separates it.
        var ctcPath = new[] { 1, 1, 0, 2, 2, 0, 2, 1 };
        var ctcArr = new double[ctcPath.Length * 4];
        for (int t = 0; t < ctcPath.Length; t++) ctcArr[t * 4 + ctcPath[t]] = 20.0;
        var ctcLogits = new Tensor<double>(ctcArr, new[] { ctcPath.Length, 4 });
        Assert.Equal(new List<int> { 1, 2, 2, 1 }, SpeechRecognitionEngineOps.CtcPrefixBeamSearch(ctcLogits, 8, 0));
        Assert.Equal(new List<int> { 1, 2, 2, 1 }, SpeechRecognitionEngineOps.CtcPrefixBeamSearch(ctcLogits, 1, 0));
        var beamTranscript = SpeechRecognitionEngineOps.CtcPrefixBeamSearch(srBeam, 8, 0);
        Assert.Equal(RunFallback<double, List<int>>(() => SpeechRecognitionEngineOps.CtcPrefixBeamSearch(srBeam, 8, 0)), beamTranscript);
        Assert.NotEmpty(beamTranscript);
        Assert.DoesNotContain(0, beamTranscript);

        // Tabular: pairwise distances, interpolation, neighbours and class indices against brute force.
        var vPair = TabularEngineOps<double>.PairwiseDistances(tabData);
        Assert.Equal(new[] { 256, 256 }, vPair.Shape.ToArray());
        var vPairArr = vPair.ToArray();
        for (int i = 0; i < 256; i++)
            for (int j = 0; j < 256; j++)
            {
                double dd = 0.0;
                for (int c = 0; c < 32; c++)
                {
                    double diff = tabData[i, c] - tabData[j, c];
                    dd += diff * diff;
                }

                AssertClose(Math.Sqrt(dd), vPairArr[i * 256 + j], 1e-10);
            }

        var vInterp = TabularEngineOps<double>.InterpolateRows(tabData, tabFrom, tabTo, tabGaps, 2048);
        Assert.Equal(2048, vInterp.Rows);
        Assert.Equal(32, vInterp.Columns);
        for (int i = 0; i < 2048; i++)
            for (int c = 0; c < 32; c++)
            {
                double lo = tabData[tabFrom[i], c];
                AssertClose(lo + tabGaps[i] * (tabData[tabTo[i], c] - lo), vInterp[i, c], 1e-12);
            }

        var distArr = tabDist.ToArray();
        var refNeighbors = Enumerable.Range(0, 512).Where(k => k != 10).OrderBy(k => distArr[10 * 512 + k]).Take(10).ToArray();
        Assert.Equal(refNeighbors, TabularEngineOps<double>.NearestNeighbors(tabDist, 10, 10));

        var refLabels = new List<double>();
        var refCounts = new List<int>();
        var refClassIdx = new int[tabLblArr.Length];
        for (int i = 0; i < tabLblArr.Length; i++)
        {
            int pos = refLabels.IndexOf(tabLblArr[i]);
            if (pos < 0) { pos = refLabels.Count; refLabels.Add(tabLblArr[i]); refCounts.Add(0); }
            refCounts[pos]++;
            refClassIdx[i] = pos;
        }

        var vClassIdx = TabularEngineOps<double>.ClassIndices(tabLbl, out var vClassLabels, out var vClassCounts);
        Assert.Equal(refClassIdx, vClassIdx);
        Assert.Equal(refLabels, vClassLabels);
        Assert.Equal(refCounts.ToArray(), vClassCounts);

        // Unlearning: summed updates against brute force; normals and influence against the fallback.
        var vSumFit = UnlearningEngineOps.SumFitted(ulUpdates, 16384).ToArray();
        Assert.Equal(16384, vSumFit.Length);
        var ulArrs = ulUpdates.Select(t => t.ToArray()).ToList();
        for (int i = 0; i < 16384; i++)
        {
            double acc = 0.0;
            for (int u = 0; u < ulArrs.Count; u++) acc += ulArrs[u][i];
            AssertClose(acc, vSumFit[i], 1e-10);
        }

        var vNormals = UnlearningEngineOps.StandardNormalsFromBytes<double>(ulBytes, 16384);
        AssertClose(RunFallback<double, Tensor<double>>(() => UnlearningEngineOps.StandardNormalsFromBytes<double>(ulBytes, 16384)), vNormals, 1e-12);
        double nMean = vNormals.ToArray().Average();
        double nVar = vNormals.ToArray().Select(z => (z - nMean) * (z - nMean)).Average();
        Assert.True(Math.Abs(nMean) < 0.05, $"Standard normal mean {nMean}");
        Assert.True(Math.Abs(nVar - 1.0) < 0.05, $"Standard normal variance {nVar}");
        AssertClose(RunFallback<double, Tensor<double>>(() => UnlearningEngineOps.InfluenceScores(ulInf, 8192)),
            UnlearningEngineOps.InfluenceScores(ulInf, 8192), 1e-10);

        // Vertical: bias, ReLU, ReLU gradient and the in-place SGD update against brute force.
        var xArr = vX.ToArray();
        var biasArr = vBias.ToArray();
        var gradArr = vGrad.ToArray();
        var vBiased = VerticalEngineOps.AddBias(vX, vBias, 256, 1024).ToArray();
        var vRelu = VerticalEngineOps.Relu(vX).ToArray();
        var vReluGrad = VerticalEngineOps.ReluGradient(vGrad, vX, true).ToArray();
        Assert.Equal(xArr.Length, vBiased.Length);
        for (int i = 0; i < xArr.Length; i++)
        {
            Assert.Equal(xArr[i] + biasArr[i % 1024], vBiased[i]);
            Assert.Equal(xArr[i] < 0.0 ? 0.0 : xArr[i], vRelu[i]);
            Assert.Equal(xArr[i] > 0.0 ? gradArr[i] : 0.0, vReluGrad[i]);
        }

        var paramBefore = vParam.ToArray();
        var pGradArr = vPGrad.ToArray();
        VerticalEngineOps.UpdateInPlace(vParam, vPGrad, 0.001);
        var paramAfter = vParam.ToArray();
        int changed = 0;
        for (int i = 0; i < paramBefore.Length; i++)
        {
            AssertClose(paramBefore[i] - 0.001 * pGradArr[i], paramAfter[i], 1e-14);
            if (paramAfter[i] != paramBefore[i]) changed++;
        }

        Assert.True(changed > paramBefore.Length / 2, $"UpdateInPlace changed only {changed} parameters");
    }
}
