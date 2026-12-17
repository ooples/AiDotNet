using System;
using System.Collections.Generic;
using System.Diagnostics;
using AiDotNet.ComputerVision;
using AiDotNet.Diffusion;
using AiDotNet.Document;
using AiDotNet.LinearAlgebra;
using AiDotNet.Preprocessing.FeatureSelection;
using AiDotNet.Preprocessing.FeatureSelection.Helpers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNetTests.UnitTests.Performance;

public class BaseClassWave10HotpathTests
{
    private readonly ITestOutputHelper _output;

    public BaseClassWave10HotpathTests(ITestOutputHelper output)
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

    private static void AssertClose(Tensor<double> expected, Tensor<double> actual, double tol = 1e-10)
    {
        Assert.Equal(expected.Shape.ToArray(), actual.Shape.ToArray());
        var e = expected.ToArray();
        var a = actual.ToArray();
        for (int i = 0; i < e.Length; i++)
        {
            if (double.IsNaN(e[i]))
            {
                Assert.True(double.IsNaN(a[i]), $"Index {i}: expected NaN, got {a[i]}");
            }
            else if (double.IsInfinity(e[i]))
            {
                Assert.Equal(e[i], a[i]);
            }
            else
            {
                double diff = Math.Abs(e[i] - a[i]);
                double scale = Math.Max(1.0, Math.Abs(e[i]));
                Assert.True(diff <= tol * scale, $"Index {i}: expected {e[i]}, got {a[i]}, diff={diff}");
            }
        }
    }

    private static void AssertClose(Tensor<float> expected, Tensor<float> actual, float tol = 1e-4f)
    {
        Assert.Equal(expected.Shape.ToArray(), actual.Shape.ToArray());
        var e = expected.ToArray();
        var a = actual.ToArray();
        for (int i = 0; i < e.Length; i++)
        {
            if (float.IsNaN(e[i]))
            {
                Assert.True(float.IsNaN(a[i]), $"Index {i}: expected NaN, got {a[i]}");
            }
            else if (float.IsInfinity(e[i]))
            {
                Assert.Equal(e[i], a[i]);
            }
            else
            {
                float diff = Math.Abs(e[i] - a[i]);
                float scale = Math.Max(1.0f, Math.Abs(e[i]));
                Assert.True(diff <= tol * scale, $"Index {i}: expected {e[i]}, got {a[i]}, diff={diff}");
            }
        }
    }

    // -------------------------------------------------------------------------
    // 1. FilterStatisticTensorOps parity tests
    // -------------------------------------------------------------------------

    [Fact]
    public void FilterStatisticTensorOps_Parity_DoubleAndFloat()
    {
        // FSurvival & RegularizedIncompleteBeta (includes 0, inf, NaN, small, large)
        var fData = new double[] { 0.0, 0.25, 1.0, 2.5, 10.0, 100.0, double.PositiveInfinity, double.NaN };
        var fTensor = new Tensor<double>(fData, new[] { fData.Length });
        AssertClose(RunFallback<double, Tensor<double>>(() => FilterStatisticTensorOps.FSurvival(fTensor, 4.0, 50.0)),
            FilterStatisticTensorOps.FSurvival(fTensor, 4.0, 50.0), 1e-9);

        var tData = new float[] { 0.0f, -1.5f, 2.3f, 8.0f, float.PositiveInfinity, float.NaN };
        var tTensor = new Tensor<float>(tData, new[] { tData.Length });
        AssertClose(RunFallback<float, Tensor<float>>(() => FilterStatisticTensorOps.StudentTTwoSided(tTensor, 30.0)),
            FilterStatisticTensorOps.StudentTTwoSided(tTensor, 30.0), 1e-4f);

        // FirstArgMax / FirstArgMin with ties and NaN
        var tieData = new double[] { double.NaN, 3.0, 5.0, 5.0, -2.0, double.NaN, -2.0 };
        var tieTensor = new Tensor<double>(tieData, new[] { tieData.Length });
        Assert.Equal(RunFallback<double, int>(() => FilterStatisticTensorOps.FirstArgMax(tieTensor)),
            FilterStatisticTensorOps.FirstArgMax(tieTensor));
        Assert.Equal(RunFallback<double, int>(() => FilterStatisticTensorOps.FirstArgMin(tieTensor)),
            FilterStatisticTensorOps.FirstArgMin(tieTensor));

        var tieFloat = new Tensor<float>(new[] { float.NaN, 1.0f, 4.0f, 4.0f, -3.0f, -3.0f }, new[] { 6 });
        Assert.Equal(RunFallback<float, int>(() => FilterStatisticTensorOps.FirstArgMax(tieFloat)),
            FilterStatisticTensorOps.FirstArgMax(tieFloat));
        Assert.Equal(RunFallback<float, int>(() => FilterStatisticTensorOps.FirstArgMin(tieFloat)),
            FilterStatisticTensorOps.FirstArgMin(tieFloat));

        // SelectColumns, ColumnMeans, CenterColumns, ColumnPopulationVariance, CenteredCrossSums
        var xD = new Tensor<double>(MakeRandomDoubles(48 * 12, 101), new[] { 48, 12 });
        var yD = new Tensor<double>(MakeRandomDoubles(48, 102), new[] { 48 });
        AssertClose(RunFallback<double, Tensor<double>>(() => FilterStatisticTensorOps.ColumnMeans(xD)),
            FilterStatisticTensorOps.ColumnMeans(xD));
        AssertClose(RunFallback<double, Tensor<double>>(() => FilterStatisticTensorOps.CenterColumns(xD)),
            FilterStatisticTensorOps.CenterColumns(xD));
        AssertClose(RunFallback<double, Tensor<double>>(() => FilterStatisticTensorOps.ColumnPopulationVariance(xD)),
            FilterStatisticTensorOps.ColumnPopulationVariance(xD));

        var (eSxx, eSxy, eSyy) = RunFallback<double, (Tensor<double>, Tensor<double>, double)>(() => FilterStatisticTensorOps.CenteredCrossSums(xD, yD));
        var (aSxx, aSxy, aSyy) = FilterStatisticTensorOps.CenteredCrossSums(xD, yD);
        AssertClose(eSxx, aSxx);
        AssertClose(eSxy, aSxy);
        Assert.Equal(eSyy, aSyy, 1e-9);

        var xF = new Tensor<float>(MakeRandomFloats(32 * 8, 103), new[] { 32, 8 });
        var yF = new Tensor<float>(MakeRandomFloats(32, 104), new[] { 32 });
        var (eSxxF, eSxyF, eSyyF) = RunFallback<float, (Tensor<float>, Tensor<float>, float)>(() => FilterStatisticTensorOps.CenteredCrossSums(xF, yF));
        var (aSxxF, aSxyF, aSyyF) = FilterStatisticTensorOps.CenteredCrossSums(xF, yF);
        AssertClose(eSxxF, aSxxF, 1e-3f);
        AssertClose(eSxyF, aSxyF, 1e-3f);
        Assert.True(Math.Abs(eSyyF - aSyyF) <= 1e-3f * Math.Max(1.0f, Math.Abs(eSyyF)));

        // AnovaSums & MaskedColumnMoments
        var oneHotData = new double[48 * 4];
        var rng = new Random(105);
        for (int i = 0; i < 48; i++) oneHotData[i * 4 + rng.Next(4)] = 1.0;
        var oneHot = new Tensor<double>(oneHotData, new[] { 48, 4 });
        var (eSsb, eSsw) = RunFallback<double, (Tensor<double>, Tensor<double>)>(() => FilterStatisticTensorOps.AnovaSums(xD, oneHot));
        var (aSsb, aSsw) = FilterStatisticTensorOps.AnovaSums(xD, oneHot);
        AssertClose(eSsb, aSsb, 1e-9);
        AssertClose(eSsw, aSsw, 1e-9);

        var maskData = new double[48];
        int maskCount = 0;
        for (int i = 0; i < 48; i++)
        {
            if (rng.NextDouble() > 0.4) { maskData[i] = 1.0; maskCount++; }
        }

        var rowMask = new Tensor<double>(maskData, new[] { 48 });
        var (eMm, eMs) = RunFallback<double, (Tensor<double>, Tensor<double>)>(() => FilterStatisticTensorOps.MaskedColumnMoments(xD, rowMask, maskCount));
        var (aMm, aMs) = FilterStatisticTensorOps.MaskedColumnMoments(xD, rowMask, maskCount);
        AssertClose(eMm, aMm, 1e-9);
        AssertClose(eMs, aMs, 1e-9);

        // GuardedDivide & SeparationAwareRatio
        var num = new Tensor<double>(new[] { 1.0, 2.0, 0.0, -3.0, 1e-12 }, new[] { 5 });
        var den = new Tensor<double>(new[] { 2.0, 0.0, 0.0, 0.0, 0.0 }, new[] { 5 });
        AssertClose(RunFallback<double, Tensor<double>>(() => FilterStatisticTensorOps.GuardedDivide(num, den, 1e-10, -1.0)),
            FilterStatisticTensorOps.GuardedDivide(num, den, 1e-10, -1.0));
        AssertClose(RunFallback<double, Tensor<double>>(() => FilterStatisticTensorOps.SeparationAwareRatio(num, den, 1e-10)),
            FilterStatisticTensorOps.SeparationAwareRatio(num, den, 1e-10));
        AssertClose(RunFallback<double, Tensor<double>>(() => FilterStatisticTensorOps.SignedSeparationAwareRatio(num, den, 1e-10)),
            FilterStatisticTensorOps.SignedSeparationAwareRatio(num, den, 1e-10));

        // ClassIndex
        var target = new Vector<double>(new[] { 2.1, 0.2, 2.0, 1.0, 0.0, 1.1 });
        var eCi = RunFallback<double, int[]>(() => FilterStatisticTensorOps.ClassIndex(target, out _));
        var aCi = FilterStatisticTensorOps.ClassIndex(target, out int cc);
        Assert.Equal(3, cc);
        Assert.Equal(eCi, aCi);
    }

    // -------------------------------------------------------------------------
    // 2. SelectorTensorOps parity tests
    // -------------------------------------------------------------------------

    [Fact]
    public void SelectorTensorOps_Parity_DoubleAndFloat()
    {
        var wD = new Tensor<double>(MakeRandomDoubles(16 * 10, 201, 0.0, 5.0), new[] { 16, 10 });
        AssertClose(RunFallback<double, Tensor<double>>(() => SelectorTensorOps.ColumnEntropyBits(wD, 1e-10, 1e-10)),
            SelectorTensorOps.ColumnEntropyBits(wD, 1e-10, 1e-10), 1e-9);

        var xD = new Tensor<double>(MakeRandomDoubles(40 * 10, 202), new[] { 40, 10 });
        var yD = new Tensor<double>(MakeRandomDoubles(40, 203), new[] { 40 });
        AssertClose(RunFallback<double, Tensor<double>>(() => SelectorTensorOps.ColumnSumOfSquares(xD)),
            SelectorTensorOps.ColumnSumOfSquares(xD));
        AssertClose(RunFallback<double, Tensor<double>>(() => SelectorTensorOps.LagProducts(xD, 3)),
            SelectorTensorOps.LagProducts(xD, 3));
        AssertClose(RunFallback<double, Tensor<double>>(() => SelectorTensorOps.StrictUpperMask<double>(8)),
            SelectorTensorOps.StrictUpperMask<double>(8));
        AssertClose(RunFallback<double, Tensor<double>>(() => SelectorTensorOps.StandardizeColumns(xD, sample: true)),
            SelectorTensorOps.StandardizeColumns(xD, sample: true), 1e-9);

        var (eApprox, eDetail) = RunFallback<double, (Tensor<double>, Tensor<double>)>(() => SelectorTensorOps.HaarStep(xD));
        var (aApprox, aDetail) = SelectorTensorOps.HaarStep(xD);
        AssertClose(eApprox, aApprox);
        AssertClose(eDetail, aDetail);

        // AverageRanks with ties
        var rankData = new double[] { 1.0, 3.0, 2.0, 3.0, 1.0, 1.0, 4.0, 2.0, 2.0, 5.0, 3.0, 1.0 };
        var rankT = new Tensor<double>(rankData, new[] { 6, 2 });
        AssertClose(RunFallback<double, Tensor<double>>(() => SelectorTensorOps.AverageRanks(rankT)),
            SelectorTensorOps.AverageRanks(rankT));

        // KendallTau with ties
        var ktX = new Tensor<double>(new[] { 1.0, 2.0, 2.0, 3.0, 4.0, 5.0, 5.0, 6.0, 1.0, 1.0, 2.0, 3.0 }, new[] { 6, 2 });
        var ktY = new Tensor<double>(new[] { 1.0, 2.0, 3.0, 3.0, 5.0, 4.0 }, new[] { 6 });
        AssertClose(RunFallback<double, Tensor<double>>(() => SelectorTensorOps.KendallTau(ktX, ktY, true)),
            SelectorTensorOps.KendallTau(ktX, ktY, true), 1e-9);
        AssertClose(RunFallback<double, Tensor<double>>(() => SelectorTensorOps.KendallTau(ktX, ktY, false)),
            SelectorTensorOps.KendallTau(ktX, ktY, false), 1e-9);

        // ClassScatter
        var rng = new Random(204);
        var clsArr = new int[40];
        for (int i = 0; i < 40; i++) clsArr[i] = rng.Next(4);
        var clsT = new Tensor<int>(clsArr, new[] { 40 });
        Tensor<double> eWithin = new Tensor<double>(new[] { 1 });
        var eBetween = RunFallback<double, Tensor<double>>(() => SelectorTensorOps.ClassScatter(xD, clsT, 4, out eWithin));
        var aBetween = SelectorTensorOps.ClassScatter(xD, clsT, 4, out var aWithin);
        AssertClose(eBetween, aBetween, 1e-9);
        AssertClose(eWithin, aWithin, 1e-9);

        // KeepFirstOfRedundantPairs
        var redData = new double[36];
        redData[0 * 6 + 2] = 1.0;
        redData[2 * 6 + 4] = 1.0;
        redData[1 * 6 + 3] = 1.0;
        var redT = new Tensor<double>(redData, new[] { 6, 6 });
        Assert.Equal(RunFallback<double, int[]>(() => SelectorTensorOps.KeepFirstOfRedundantPairs(redT)),
            SelectorTensorOps.KeepFirstOfRedundantPairs(redT));

        // Float parity
        var xF = new Tensor<float>(MakeRandomFloats(32 * 6, 205), new[] { 32, 6 });
        AssertClose(RunFallback<float, Tensor<float>>(() => SelectorTensorOps.StandardizeColumns(xF, false)),
            SelectorTensorOps.StandardizeColumns(xF, false), 1e-3f);
        AssertClose(RunFallback<float, Tensor<float>>(() => SelectorTensorOps.AverageRanks(xF)),
            SelectorTensorOps.AverageRanks(xF));
    }

    // -------------------------------------------------------------------------
    // 3. FeatureSelectionTensorOps parity tests
    // -------------------------------------------------------------------------

    [Fact]
    public void FeatureSelectionTensorOps_Parity_DoubleAndFloat()
    {
        // ShortestPaths (Floyd-Warshall) with disconnected nodes
        int n = 16;
        var rng = new Random(301);
        var lenData = new double[n * n];
        var edgeData = new double[n * n];
        for (int i = 0; i < n; i++)
        {
            for (int j = 0; j < n; j++)
            {
                if (i != j && rng.NextDouble() > 0.7)
                {
                    edgeData[i * n + j] = 1.0;
                    lenData[i * n + j] = 1.0 + rng.NextDouble() * 5.0;
                }
            }
        }

        var lengths = new Tensor<double>(lenData, new[] { n, n });
        var edges = new Tensor<double>(edgeData, new[] { n, n });
        Tensor<double> eReach = new Tensor<double>(new[] { 1 });
        var eDist = RunFallback<double, Tensor<double>>(() => FeatureSelectionTensorOps.ShortestPaths(lengths, edges, out eReach));
        var aDist = FeatureSelectionTensorOps.ShortestPaths(lengths, edges, out var aReach);
        AssertClose(eDist, aDist, 1e-10);
        AssertClose(eReach, aReach);

        // SlidingMax & SlidingMin
        var seqD = new Tensor<double>(MakeRandomDoubles(4 * 37, 302), new[] { 4, 37 });
        AssertClose(RunFallback<double, Tensor<double>>(() => FeatureSelectionTensorOps.SlidingMax(seqD, 4)),
            FeatureSelectionTensorOps.SlidingMax(seqD, 4));
        AssertClose(RunFallback<double, Tensor<double>>(() => FeatureSelectionTensorOps.SlidingMin(seqD, 4)),
            FeatureSelectionTensorOps.SlidingMin(seqD, 4));

        var seqF = new Tensor<float>(MakeRandomFloats(3 * 25, 303), new[] { 3, 25 });
        AssertClose(RunFallback<float, Tensor<float>>(() => FeatureSelectionTensorOps.SlidingMax(seqF, 3)),
            FeatureSelectionTensorOps.SlidingMax(seqF, 3));

        // AbsDifferenceSums
        var xD = new Tensor<double>(MakeRandomDoubles(20 * 6, 304), new[] { 20, 6 });
        var w1 = new Tensor<double>(MakeRandomDoubles(20 * 20, 305, 0.0, 2.0), new[] { 20, 20 });
        var w2 = new Tensor<double>(MakeRandomDoubles(20 * 20, 306, 0.0, 2.0), new[] { 20, 20 });
        AssertClose(RunFallback<double, Tensor<double>>(() => FeatureSelectionTensorOps.AbsDifferenceSums(xD, w1, w2)),
            FeatureSelectionTensorOps.AbsDifferenceSums(xD, w1, w2), 1e-9);

        // DoubleCenteredDistances
        var col = new Tensor<double>(MakeRandomDoubles(20, 307), new[] { 20, 1 });
        AssertClose(RunFallback<double, Tensor<double>>(() => FeatureSelectionTensorOps.DoubleCenteredDistances(col)),
            FeatureSelectionTensorOps.DoubleCenteredDistances(col), 1e-9);

        // StableOrder with ties & NaNs
        var ordData = new double[] { double.NaN, 2.0, 5.0, 2.0, double.NaN, -1.0, 5.0, 0.0 };
        var ordT = new Tensor<double>(ordData, new[] { ordData.Length });
        Assert.Equal(RunFallback<double, int[]>(() => FeatureSelectionTensorOps.StableOrder(ordT, true)),
            FeatureSelectionTensorOps.StableOrder(ordT, true));
        Assert.Equal(RunFallback<double, int[]>(() => FeatureSelectionTensorOps.StableOrder(ordT, false)),
            FeatureSelectionTensorOps.StableOrder(ordT, false));

        // ColumnMin, ColumnMax, OneMinus, IntegerPower
        AssertClose(RunFallback<double, Tensor<double>>(() => FeatureSelectionTensorOps.ColumnMin(xD)),
            FeatureSelectionTensorOps.ColumnMin(xD));
        AssertClose(RunFallback<double, Tensor<double>>(() => FeatureSelectionTensorOps.ColumnMax(xD)),
            FeatureSelectionTensorOps.ColumnMax(xD));
        AssertClose(RunFallback<double, Tensor<double>>(() => FeatureSelectionTensorOps.OneMinus(xD)),
            FeatureSelectionTensorOps.OneMinus(xD));
        AssertClose(RunFallback<double, Tensor<double>>(() => FeatureSelectionTensorOps.IntegerPower(xD, 3)),
            FeatureSelectionTensorOps.IntegerPower(xD, 3), 1e-9);

        // RbfColumnKernel
        AssertClose(RunFallback<double, Tensor<double>>(() => FeatureSelectionTensorOps.RbfColumnKernel(col, -0.5)),
            FeatureSelectionTensorOps.RbfColumnKernel(col, -0.5), 1e-10);
    }

    // -------------------------------------------------------------------------
    // 4. CvTensorOps parity tests
    // -------------------------------------------------------------------------

    [Fact]
    public void CvTensorOps_Parity_DoubleAndFloat()
    {
        var imgD = new Tensor<double>(MakeRandomDoubles(2 * 4 * 9 * 11, 401), new[] { 2, 4, 9, 11 });
        AssertClose(RunFallback<double, Tensor<double>>(() => CvTensorOps<double>.ResizeBilinearAsymmetric(imgD, 15, 17)),
            CvTensorOps<double>.ResizeBilinearAsymmetric(imgD, 15, 17), 1e-10);
        AssertClose(RunFallback<double, Tensor<double>>(() => CvTensorOps<double>.BatchStatisticsNorm(imgD, 1e-5)),
            CvTensorOps<double>.BatchStatisticsNorm(imgD, 1e-5), 1e-9);
        AssertClose(RunFallback<double, Tensor<double>>(() => CvTensorOps<double>.MaxPool2x2Ceil(imgD)),
            CvTensorOps<double>.MaxPool2x2Ceil(imgD));
        AssertClose(RunFallback<double, Tensor<double>>(() => CvTensorOps<double>.FlattenSpatial(imgD)),
            CvTensorOps<double>.FlattenSpatial(imgD));
        AssertClose(RunFallback<double, Tensor<double>>(() => CvTensorOps<double>.CausalMask(12, 16)),
            CvTensorOps<double>.CausalMask(12, 16));

        var flat = CvTensorOps<double>.FlattenSpatial(imgD);
        AssertClose(RunFallback<double, Tensor<double>>(() => CvTensorOps<double>.UnflattenSpatial(flat, 9, 11)),
            CvTensorOps<double>.UnflattenSpatial(flat, 9, 11));

        var nhwc = new Tensor<double>(MakeRandomDoubles(2 * 10 * 13 * 4, 402), new[] { 2, 10, 13, 4 });
        var (eWin, eWh, eWw) = RunFallback<double, (Tensor<double>, int, int)>(() => CvTensorOps<double>.WindowPartition(nhwc, 4));
        var (aWin, aWh, aWw) = CvTensorOps<double>.WindowPartition(nhwc, 4);
        Assert.Equal(eWh, aWh);
        Assert.Equal(eWw, aWw);
        AssertClose(eWin, aWin);

        AssertClose(RunFallback<double, Tensor<double>>(() => CvTensorOps<double>.WindowReverse(aWin, aWh, aWw, 2, 10, 13, 4)),
            CvTensorOps<double>.WindowReverse(aWin, aWh, aWw, 2, 10, 13, 4));

        var imgF = new Tensor<float>(MakeRandomFloats(2 * 3 * 7 * 9, 403), new[] { 2, 3, 7, 9 });
        AssertClose(RunFallback<float, Tensor<float>>(() => CvTensorOps<float>.ResizeBilinearAsymmetric(imgF, 12, 14)),
            CvTensorOps<float>.ResizeBilinearAsymmetric(imgF, 12, 14), 1e-4f);
        AssertClose(RunFallback<float, Tensor<float>>(() => CvTensorOps<float>.BatchStatisticsNorm(imgF, 1e-5)),
            CvTensorOps<float>.BatchStatisticsNorm(imgF, 1e-5), 1e-4f);
        AssertClose(RunFallback<float, Tensor<float>>(() => CvTensorOps<float>.MaxPool2x2Ceil(imgF)),
            CvTensorOps<float>.MaxPool2x2Ceil(imgF));
    }

    // -------------------------------------------------------------------------
    // 5. DocumentTensorOps parity tests
    // -------------------------------------------------------------------------

    [Fact]
    public void DocumentTensorOps_Parity_DoubleAndFloat()
    {
        var engine = AiDotNetEngine.Current;
        var imgD = new Tensor<double>(MakeRandomDoubles(2 * 3 * 12 * 12, 501, 0.0, 1.0), new[] { 2, 3, 12, 12 });
        AssertClose(RunFallback<double, Tensor<double>>(() => DocumentTensorOps.NormalizeChannels(engine, imgD, DocumentTensorOps.ImageNetMean, DocumentTensorOps.ImageNetStd)),
            DocumentTensorOps.NormalizeChannels(engine, imgD, DocumentTensorOps.ImageNetMean, DocumentTensorOps.ImageNetStd), 1e-10);
        AssertClose(RunFallback<double, Tensor<double>>(() => DocumentTensorOps.StandardizePerImage(engine, imgD)),
            DocumentTensorOps.StandardizePerImage(engine, imgD), 1e-10);

        var logitsD = new Tensor<double>(MakeRandomDoubles(8 * 32, 502), new[] { 8, 32 });
        var (eTok, eProb) = RunFallback<double, (int[], Tensor<double>)>(() => DocumentTensorOps.GreedyWithProbabilities(engine, logitsD));
        var (aTok, aProb) = DocumentTensorOps.GreedyWithProbabilities(engine, logitsD);
        Assert.Equal(eTok, aTok);
        AssertClose(eProb, aProb, 1e-10);

        // NaN & tie handling in RowArgMax
        var nanLogits = new Tensor<double>(new[] { double.NaN, 2.0, 2.0, 1.0, double.NaN, double.NaN, double.NaN, double.NaN }, new[] { 2, 4 });
        Assert.Equal(RunFallback<double, int[]>(() => DocumentTensorOps.RowArgMax(engine, nanLogits)),
            DocumentTensorOps.RowArgMax(engine, nanLogits));

        // SpanAnswer
        var spanOut = new Tensor<double>(MakeRandomDoubles(24 * 16, 503), new[] { 24, 16 });
        var (eSpanTok, eSpanConf) = RunFallback<double, (List<int>, double)>(() => DocumentTensorOps.SpanAnswer(engine, spanOut, 16, 16, 8));
        var (aSpanTok, aSpanConf) = DocumentTensorOps.SpanAnswer(engine, spanOut, 16, 16, 8);
        Assert.Equal(eSpanTok, aSpanTok);
        Assert.Equal(eSpanConf, aSpanConf, 1e-10);

        // PickedSum & MeanOfPositivePrefix
        var labels = new[] { 1, 0, 5, 3, 2, 4, 7, 6 };
        Assert.Equal(RunFallback<double, double>(() => DocumentTensorOps.PickedSum(engine, logitsD, labels)),
            DocumentTensorOps.PickedSum(engine, logitsD, labels), 1e-10);
        var vals = new Tensor<double>(MakeRandomDoubles(50, 504), new[] { 50 });
        Assert.Equal(RunFallback<double, double>(() => DocumentTensorOps.MeanOfPositivePrefix(engine, vals, 35)),
            DocumentTensorOps.MeanOfPositivePrefix(engine, vals, 35), 1e-10);

        // Float parity
        var imgF = new Tensor<float>(MakeRandomFloats(2 * 3 * 8 * 8, 505, 0.0f, 1.0f), new[] { 2, 3, 8, 8 });
        AssertClose(RunFallback<float, Tensor<float>>(() => DocumentTensorOps.NormalizeChannels(engine, imgF, DocumentTensorOps.ClipMean, DocumentTensorOps.ClipStd)),
            DocumentTensorOps.NormalizeChannels(engine, imgF, DocumentTensorOps.ClipMean, DocumentTensorOps.ClipStd), 1e-4f);
        AssertClose(RunFallback<float, Tensor<float>>(() => DocumentTensorOps.StandardizePerImage(engine, imgF)),
            DocumentTensorOps.StandardizePerImage(engine, imgF), 1e-4f);
    }

    // -------------------------------------------------------------------------
    // 6. DiffusionVectorOps parity tests
    // -------------------------------------------------------------------------

    [Fact]
    public void DiffusionVectorOps_Parity_DoubleAndFloat()
    {
        var aD = new Vector<double>(MakeRandomDoubles(128, 601));
        var bD = new Vector<double>(MakeRandomDoubles(100, 602));
        Assert.Equal(RunFallback<double, double>(() => DiffusionVectorOps.PseudoHuberSum(aD, bD, 0.5)),
            DiffusionVectorOps.PseudoHuberSum(aD, bD, 0.5), 1e-9);
        Assert.Equal(RunFallback<double, double>(() => DiffusionVectorOps.SquaredDistance(aD, bD)),
            DiffusionVectorOps.SquaredDistance(aD, bD), 1e-9);

        var tA = new Tensor<double>(MakeRandomDoubles(256, 603), new[] { 256 });
        var tB = new Tensor<double>(MakeRandomDoubles(256, 604), new[] { 256 });
        Assert.Equal(RunFallback<double, double>(() => DiffusionVectorOps.RelativeSquaredError(tA, tB)),
            DiffusionVectorOps.RelativeSquaredError(tA, tB), 1e-10);

        AssertClose(RunFallback<double, Tensor<double>>(() => DiffusionVectorOps.SinusoidalTimestepEmbedding<double>(42, 64)),
            DiffusionVectorOps.SinusoidalTimestepEmbedding<double>(42, 64), 1e-12);
        AssertClose(RunFallback<double, Tensor<double>>(() => DiffusionVectorOps.SinusoidalTimestepEmbedding<double>(42, 65)),
            DiffusionVectorOps.SinusoidalTimestepEmbedding<double>(42, 65), 1e-12);
        AssertClose(RunFallback<double, Tensor<double>>(() => DiffusionVectorOps.InterleavedPositionEmbedding<double>(16, 33)),
            DiffusionVectorOps.InterleavedPositionEmbedding<double>(16, 33), 1e-12);

        var stdIn = new Tensor<double>(MakeRandomDoubles(4 * 32, 605), new[] { 4, 32 });
        AssertClose(RunFallback<double, Tensor<double>>(() => DiffusionVectorOps.Std(stdIn, new[] { 1 })),
            DiffusionVectorOps.Std(stdIn, new[] { 1 }), 1e-10);

        // Float parity
        var aF = new Vector<float>(MakeRandomFloats(96, 606));
        var bF = new Vector<float>(MakeRandomFloats(80, 607));
        Assert.True(Math.Abs(RunFallback<float, float>(() => DiffusionVectorOps.PseudoHuberSum(aF, bF, 0.25f))
            - DiffusionVectorOps.PseudoHuberSum(aF, bF, 0.25f)) <= 1e-3f);
        AssertClose(RunFallback<float, Tensor<float>>(() => DiffusionVectorOps.SinusoidalTimestepEmbedding<float>(17, 32)),
            DiffusionVectorOps.SinusoidalTimestepEmbedding<float>(17, 32), 1e-5f);
        AssertClose(RunFallback<float, Tensor<float>>(() => DiffusionVectorOps.InterleavedPositionEmbedding<float>(10, 20)),
            DiffusionVectorOps.InterleavedPositionEmbedding<float>(10, 20), 1e-5f);
    }

    // -------------------------------------------------------------------------
    // Benchmark suite (median of 7 runs after 2 warmups)
    // -------------------------------------------------------------------------

    [Fact]
    public void Wave10_Benchmarks()
    {
        var engine = AiDotNetEngine.Current;
        var rng = new Random(999);

        // 1. FilterStatisticTensorOps
        var fVals = new Tensor<double>(MakeRandomDoubles(256, 1, 0.05, 25.0), new[] { 256 });
        var r1 = Measure(() => { if (FilterStatisticTensorOps.FSurvival(fVals, 4.0, 100.0).Length == 0) throw new InvalidOperationException(); });
        _output.WriteLine($"BENCH|FilterStatisticTensorOps.FSurvival(256)|{r1.MedianMs:F4}|{r1.AllocBytes}");

        var argVals = new Tensor<double>(MakeRandomDoubles(8192, 2), new[] { 8192 });
        var r2 = Measure(() => { if (FilterStatisticTensorOps.FirstArgMax(argVals) < 0) throw new InvalidOperationException(); });
        _output.WriteLine($"BENCH|FilterStatisticTensorOps.FirstArgMax(8192)|{r2.MedianMs:F4}|{r2.AllocBytes}");

        var fsX = new Tensor<double>(MakeRandomDoubles(1024 * 64, 3), new[] { 1024, 64 });
        var fsY = new Tensor<double>(MakeRandomDoubles(1024, 4), new[] { 1024 });
        var r3 = Measure(() => { var (sxx, _, _) = FilterStatisticTensorOps.CenteredCrossSums(fsX, fsY); if (sxx.Length == 0) throw new InvalidOperationException(); });
        _output.WriteLine($"BENCH|FilterStatisticTensorOps.CenteredCrossSums(1024x64)|{r3.MedianMs:F4}|{r3.AllocBytes}");

        var ohData = new double[1024 * 8];
        for (int i = 0; i < 1024; i++) ohData[i * 8 + rng.Next(8)] = 1.0;
        var fsOh = new Tensor<double>(ohData, new[] { 1024, 8 });
        var r4 = Measure(() => { var (b, _) = FilterStatisticTensorOps.AnovaSums(fsX, fsOh); if (b.Length == 0) throw new InvalidOperationException(); });
        _output.WriteLine($"BENCH|FilterStatisticTensorOps.AnovaSums(1024x64,k=8)|{r4.MedianMs:F4}|{r4.AllocBytes}");

        // 2. SelectorTensorOps
        var entW = new Tensor<double>(MakeRandomDoubles(64 * 256, 5, 0.0, 5.0), new[] { 64, 256 });
        var r5 = Measure(() => { if (SelectorTensorOps.ColumnEntropyBits(entW, 1e-10, 1e-10).Length == 0) throw new InvalidOperationException(); });
        _output.WriteLine($"BENCH|SelectorTensorOps.ColumnEntropyBits(64x256)|{r5.MedianMs:F4}|{r5.AllocBytes}");

        var ktX = new Tensor<double>(MakeRandomDoubles(128 * 16, 6), new[] { 128, 16 });
        var ktY = new Tensor<double>(MakeRandomDoubles(128, 7), new[] { 128 });
        var r6 = Measure(() => { if (SelectorTensorOps.KendallTau(ktX, ktY, true).Length == 0) throw new InvalidOperationException(); });
        _output.WriteLine($"BENCH|SelectorTensorOps.KendallTau(128x16,tauB)|{r6.MedianMs:F4}|{r6.AllocBytes}");

        var rkX = new Tensor<double>(MakeRandomDoubles(512 * 32, 8), new[] { 512, 32 });
        var r7 = Measure(() => { if (SelectorTensorOps.AverageRanks(rkX).Length == 0) throw new InvalidOperationException(); });
        _output.WriteLine($"BENCH|SelectorTensorOps.AverageRanks(512x32)|{r7.MedianMs:F4}|{r7.AllocBytes}");

        var clsIdxArr = new int[1024];
        for (int i = 0; i < 1024; i++) clsIdxArr[i] = rng.Next(8);
        var clsIdxT = new Tensor<int>(clsIdxArr, new[] { 1024 });
        var r8 = Measure(() => { if (SelectorTensorOps.ClassScatter(fsX, clsIdxT, 8, out _).Length == 0) throw new InvalidOperationException(); });
        _output.WriteLine($"BENCH|SelectorTensorOps.ClassScatter(1024x64,k=8)|{r8.MedianMs:F4}|{r8.AllocBytes}");

        var r9 = Measure(() => { if (SelectorTensorOps.StandardizeColumns(fsX, true).Length == 0) throw new InvalidOperationException(); });
        _output.WriteLine($"BENCH|SelectorTensorOps.StandardizeColumns(1024x64)|{r9.MedianMs:F4}|{r9.AllocBytes}");

        // 3. FeatureSelectionTensorOps
        int gn = 64;
        var gLen = new double[gn * gn];
        var gEdge = new double[gn * gn];
        for (int i = 0; i < gn; i++)
            for (int j = 0; j < gn; j++)
                if (i != j && rng.NextDouble() > 0.75) { gEdge[i * gn + j] = 1.0; gLen[i * gn + j] = 1.0 + rng.NextDouble() * 10.0; }
        var gLenT = new Tensor<double>(gLen, new[] { gn, gn });
        var gEdgeT = new Tensor<double>(gEdge, new[] { gn, gn });
        var r10 = Measure(() => { if (FeatureSelectionTensorOps.ShortestPaths(gLenT, gEdgeT, out _).Length == 0) throw new InvalidOperationException(); });
        _output.WriteLine($"BENCH|FeatureSelectionTensorOps.ShortestPaths(64x64)|{r10.MedianMs:F4}|{r10.AllocBytes}");

        var smX = new Tensor<double>(MakeRandomDoubles(16 * 512, 9), new[] { 16, 512 });
        var r11 = Measure(() => { if (FeatureSelectionTensorOps.SlidingMax(smX, 8).Length == 0) throw new InvalidOperationException(); });
        _output.WriteLine($"BENCH|FeatureSelectionTensorOps.SlidingMax(16x512,hw=8)|{r11.MedianMs:F4}|{r11.AllocBytes}");

        var adsX = new Tensor<double>(MakeRandomDoubles(128 * 16, 10), new[] { 128, 16 });
        var adsW1 = new Tensor<double>(MakeRandomDoubles(128 * 128, 11, 0.0, 1.0), new[] { 128, 128 });
        var adsW2 = new Tensor<double>(MakeRandomDoubles(128 * 128, 12, 0.0, 1.0), new[] { 128, 128 });
        var r12 = Measure(() => { if (FeatureSelectionTensorOps.AbsDifferenceSums(adsX, adsW1, adsW2).Length == 0) throw new InvalidOperationException(); });
        _output.WriteLine($"BENCH|FeatureSelectionTensorOps.AbsDifferenceSums(128x16,2w)|{r12.MedianMs:F4}|{r12.AllocBytes}");

        var soX = new Tensor<double>(MakeRandomDoubles(4096, 13), new[] { 4096 });
        var r13 = Measure(() => { if (FeatureSelectionTensorOps.StableOrder(soX, true).Length == 0) throw new InvalidOperationException(); });
        _output.WriteLine($"BENCH|FeatureSelectionTensorOps.StableOrder(4096)|{r13.MedianMs:F4}|{r13.AllocBytes}");

        // 4. CvTensorOps
        var cvImg = new Tensor<double>(MakeRandomDoubles(2 * 16 * 32 * 32, 14), new[] { 2, 16, 32, 32 });
        var r14 = Measure(() => { if (CvTensorOps<double>.ResizeBilinearAsymmetric(cvImg, 64, 64).Length == 0) throw new InvalidOperationException(); });
        _output.WriteLine($"BENCH|CvTensorOps.ResizeBilinearAsymmetric(2x16x32x32->64x64)|{r14.MedianMs:F4}|{r14.AllocBytes}");

        var r15 = Measure(() => { if (CvTensorOps<double>.BatchStatisticsNorm(cvImg, 1e-5).Length == 0) throw new InvalidOperationException(); });
        _output.WriteLine($"BENCH|CvTensorOps.BatchStatisticsNorm(2x16x32x32)|{r15.MedianMs:F4}|{r15.AllocBytes}");

        var cvOdd = new Tensor<double>(MakeRandomDoubles(2 * 16 * 33 * 33, 15), new[] { 2, 16, 33, 33 });
        var r16 = Measure(() => { if (CvTensorOps<double>.MaxPool2x2Ceil(cvOdd).Length == 0) throw new InvalidOperationException(); });
        _output.WriteLine($"BENCH|CvTensorOps.MaxPool2x2Ceil(2x16x33x33)|{r16.MedianMs:F4}|{r16.AllocBytes}");

        var cvNhwc = new Tensor<double>(MakeRandomDoubles(2 * 32 * 32 * 16, 16), new[] { 2, 32, 32, 16 });
        var r17 = Measure(() => { var (w, _, _) = CvTensorOps<double>.WindowPartition(cvNhwc, 8); if (w.Length == 0) throw new InvalidOperationException(); });
        _output.WriteLine($"BENCH|CvTensorOps.WindowPartition(2x32x32x16,ws=8)|{r17.MedianMs:F4}|{r17.AllocBytes}");

        // 5. DocumentTensorOps
        var docImg = new Tensor<double>(MakeRandomDoubles(4 * 3 * 64 * 64, 17, 0.0, 1.0), new[] { 4, 3, 64, 64 });
        var r18 = Measure(() => { if (DocumentTensorOps.NormalizeChannels(engine, docImg, DocumentTensorOps.ImageNetMean, DocumentTensorOps.ImageNetStd).Length == 0) throw new InvalidOperationException(); });
        _output.WriteLine($"BENCH|DocumentTensorOps.NormalizeChannels(4x3x64x64)|{r18.MedianMs:F4}|{r18.AllocBytes}");

        var docLogits = new Tensor<double>(MakeRandomDoubles(64 * 512, 18), new[] { 64, 512 });
        var r19 = Measure(() => { var (t, _) = DocumentTensorOps.GreedyWithProbabilities(engine, docLogits); if (t.Length == 0) throw new InvalidOperationException(); });
        _output.WriteLine($"BENCH|DocumentTensorOps.GreedyWithProbabilities(64x512)|{r19.MedianMs:F4}|{r19.AllocBytes}");

        var docSpan = new Tensor<double>(MakeRandomDoubles(128 * 64, 19), new[] { 128, 64 });
        var r20 = Measure(() => { var (t, _) = DocumentTensorOps.SpanAnswer(engine, docSpan, 64, 64, 30); if (t.Count < 0) throw new InvalidOperationException(); });
        _output.WriteLine($"BENCH|DocumentTensorOps.SpanAnswer(128x64,win=30)|{r20.MedianMs:F4}|{r20.AllocBytes}");

        var r21 = Measure(() => { if (DocumentTensorOps.StandardizePerImage(engine, docImg).Length == 0) throw new InvalidOperationException(); });
        _output.WriteLine($"BENCH|DocumentTensorOps.StandardizePerImage(4x3x64x64)|{r21.MedianMs:F4}|{r21.AllocBytes}");

        // 6. DiffusionVectorOps
        var difA = new Vector<double>(MakeRandomDoubles(16384, 20));
        var difB = new Vector<double>(MakeRandomDoubles(16384, 21));
        var r22 = Measure(() => { if (double.IsNaN(DiffusionVectorOps.PseudoHuberSum(difA, difB, 0.5))) throw new InvalidOperationException(); });
        _output.WriteLine($"BENCH|DiffusionVectorOps.PseudoHuberSum(16384)|{r22.MedianMs:F4}|{r22.AllocBytes}");

        var difTA = new Tensor<double>(MakeRandomDoubles(16384, 22), new[] { 16384 });
        var difTB = new Tensor<double>(MakeRandomDoubles(16384, 23), new[] { 16384 });
        var r23 = Measure(() => { if (double.IsNaN(DiffusionVectorOps.RelativeSquaredError(difTA, difTB))) throw new InvalidOperationException(); });
        _output.WriteLine($"BENCH|DiffusionVectorOps.RelativeSquaredError(16384)|{r23.MedianMs:F4}|{r23.AllocBytes}");

        var r24 = Measure(() => { if (DiffusionVectorOps.InterleavedPositionEmbedding<double>(256, 128).Length == 0) throw new InvalidOperationException(); });
        _output.WriteLine($"BENCH|DiffusionVectorOps.InterleavedPositionEmbedding(256x128)|{r24.MedianMs:F4}|{r24.AllocBytes}");

        var difStd = new Tensor<double>(MakeRandomDoubles(8 * 1024, 24), new[] { 8, 1024 });
        var r25 = Measure(() => { if (DiffusionVectorOps.Std(difStd, new[] { 1 }).Length == 0) throw new InvalidOperationException(); });
        _output.WriteLine($"BENCH|DiffusionVectorOps.Std(8x1024)|{r25.MedianMs:F4}|{r25.AllocBytes}");
    }
}
