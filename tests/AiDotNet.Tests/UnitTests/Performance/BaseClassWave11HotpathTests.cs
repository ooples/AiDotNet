using System;
using System.Collections.Generic;
using System.Diagnostics;
using AiDotNet.Audio;
using AiDotNet.Diffusion.MaskUtilities;
using AiDotNet.GaussianProcesses;
using AiDotNet.Geometry;
using AiDotNet.LinearAlgebra;
using AiDotNet.Regression;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.TimeSeries;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNetTests.UnitTests.Performance;

public class BaseClassWave11HotpathTests
{
    private readonly ITestOutputHelper _output;

    public BaseClassWave11HotpathTests(ITestOutputHelper output)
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
        var e = expected.ToArray();
        var a = actual.ToArray();
        for (int i = 0; i < e.Length; i++)
        {
            AssertClose(e[i], a[i], tol);
        }
    }

    private static void AssertClose(Tensor<float> expected, Tensor<float> actual, float tol = 1e-4f)
    {
        Assert.Equal(expected.Shape.ToArray(), actual.Shape.ToArray());
        var e = expected.ToArray();
        var a = actual.ToArray();
        for (int i = 0; i < e.Length; i++)
        {
            AssertClose(e[i], a[i], tol);
        }
    }

    private static void AssertClose(Vector<double> expected, Vector<double> actual, double tol = 1e-10)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
        {
            AssertClose(expected[i], actual[i], tol);
        }
    }

    private static void AssertClose(Vector<float> expected, Vector<float> actual, float tol = 1e-4f)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
        {
            AssertClose(expected[i], actual[i], tol);
        }
    }

    private static void AssertClose(Matrix<double> expected, Matrix<double> actual, double tol = 1e-10)
    {
        Assert.Equal(expected.Rows, actual.Rows);
        Assert.Equal(expected.Columns, actual.Columns);
        for (int r = 0; r < expected.Rows; r++)
        {
            for (int c = 0; c < expected.Columns; c++)
            {
                AssertClose(expected[r, c], actual[r, c], tol);
            }
        }
    }

    private static void AssertClose(Matrix<float> expected, Matrix<float> actual, float tol = 1e-4f)
    {
        Assert.Equal(expected.Rows, actual.Rows);
        Assert.Equal(expected.Columns, actual.Columns);
        for (int r = 0; r < expected.Rows; r++)
        {
            for (int c = 0; c < expected.Columns; c++)
            {
                AssertClose(expected[r, c], actual[r, c], tol);
            }
        }
    }

    private static void AssertClose(double[] expected, double[] actual, double tol = 1e-10)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
        {
            AssertClose(expected[i], actual[i], tol);
        }
    }

    private static void AssertClose(float[] expected, float[] actual, float tol = 1e-4f)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
        {
            AssertClose(expected[i], actual[i], tol);
        }
    }

    private static Matrix<double> MakeMatrixD(int rows, int cols, int seed, double min = -5.0, double max = 5.0)
    {
        var arr = MakeRandomDoubles(rows * cols, seed, min, max);
        var m = new Matrix<double>(rows, cols);
        arr.AsSpan().CopyTo(m.AsWritableSpan());
        return m;
    }

    private static Matrix<float> MakeMatrixF(int rows, int cols, int seed, float min = -5.0f, float max = 5.0f)
    {
        var arr = MakeRandomFloats(rows * cols, seed, min, max);
        var m = new Matrix<float>(rows, cols);
        arr.AsSpan().CopyTo(m.AsWritableSpan());
        return m;
    }

    [Fact]
    public void MaskVectorOps_Parity_DoubleAndFloat()
    {
        var vD = new Vector<double>(MakeRandomDoubles(32, 1));
        AssertClose(RunFallback<double, Vector<double>>(() => MaskVectorOps.Fit(vD, 48, 2.5)), MaskVectorOps.Fit(vD, 48, 2.5));
        AssertClose(RunFallback<double, Vector<double>>(() => MaskVectorOps.Fit(vD, 16, 2.5)), MaskVectorOps.Fit(vD, 16, 2.5));

        var maskD = new Tensor<double>(MakeRandomDoubles(23 * 29, 2, 0.0, 1.0), new[] { 23, 29 });
        var kernelD = new Tensor<double>(MakeRandomDoubles(25, 3, -0.2, 0.5), new[] { 5, 5 });
        AssertClose(RunFallback<double, Tensor<double>>(() => MaskVectorOps.ReplicateFilter2D(maskD, kernelD)), MaskVectorOps.ReplicateFilter2D(maskD, kernelD));
        AssertClose(RunFallback<double, Tensor<double>>(() => MaskVectorOps.ReplicateMaxFilter2D(maskD, 5)), MaskVectorOps.ReplicateMaxFilter2D(maskD, 5));
        AssertClose(RunFallback<double, Tensor<double>>(() => MaskVectorOps.Rectangle<double>(20, 25, -2, 3, 15, 30)), MaskVectorOps.Rectangle<double>(20, 25, -2, 3, 15, 30));
        AssertClose(RunFallback<double, Tensor<double>>(() => MaskVectorOps.Disk<double>(25, 27, 10, 12, 49)), MaskVectorOps.Disk<double>(25, 27, 10, 12, 49));
        AssertClose(RunFallback<double, Tensor<double>>(() => MaskVectorOps.UnionRectangle(maskD, 3, 4, 15, 20)), MaskVectorOps.UnionRectangle(maskD, 3, 4, 15, 20));
        AssertClose(RunFallback<double, Tensor<double>>(() => MaskVectorOps.UnionDisk(maskD, 11, 14, 6)), MaskVectorOps.UnionDisk(maskD, 11, 14, 6));

        var aD = new Vector<double>(MakeRandomDoubles(64, 4));
        var bD = new Vector<double>(MakeRandomDoubles(64, 5));
        var wD = new Vector<double>(MakeRandomDoubles(64, 6, 0.0, 1.0));
        AssertClose(RunFallback<double, Vector<double>>(() => MaskVectorOps.Lerp(aD, bD, wD)), MaskVectorOps.Lerp(aD, bD, wD));

        var maskF = new Tensor<float>(MakeRandomFloats(17 * 19, 7, 0.0f, 1.0f), new[] { 17, 19 });
        var kernelF = new Tensor<float>(MakeRandomFloats(9, 8, -0.2f, 0.5f), new[] { 3, 3 });
        AssertClose(RunFallback<float, Tensor<float>>(() => MaskVectorOps.ReplicateFilter2D(maskF, kernelF)), MaskVectorOps.ReplicateFilter2D(maskF, kernelF));
        AssertClose(RunFallback<float, Tensor<float>>(() => MaskVectorOps.ReplicateMaxFilter2D(maskF, 3)), MaskVectorOps.ReplicateMaxFilter2D(maskF, 3));
        AssertClose(RunFallback<float, Tensor<float>>(() => MaskVectorOps.Disk<float>(17, 19, 8, 9, 25)), MaskVectorOps.Disk<float>(17, 19, 8, 9, 25));
        AssertClose(RunFallback<float, Tensor<float>>(() => MaskVectorOps.UnionDisk(maskF, 8, 9, 5)), MaskVectorOps.UnionDisk(maskF, 8, 9, 5));
    }

    [Fact]
    public void GaussianProcessEngineOps_Parity_DoubleAndFloat()
    {
        var mD = MakeMatrixD(16, 16, 10);
        var dD = new Vector<double>(MakeRandomDoubles(16, 11));
        AssertClose(RunFallback<double, Matrix<double>>(() => GaussianProcessEngineOps.AddToDiagonal(mD, 1.5)), GaussianProcessEngineOps.AddToDiagonal(mD, 1.5));
        AssertClose(RunFallback<double, Matrix<double>>(() => GaussianProcessEngineOps.AddToDiagonal(mD, dD)), GaussianProcessEngineOps.AddToDiagonal(mD, dD));
        AssertClose(RunFallback<double, Vector<double>>(() => GaussianProcessEngineOps.Diagonal(mD)), GaussianProcessEngineOps.Diagonal(mD));

        var mD1 = mD.Clone();
        var mD2 = mD.Clone();
        RunFallback<double, int>(() => { GaussianProcessEngineOps.AddToDiagonalInPlace(mD1, 0.25); return 0; });
        GaussianProcessEngineOps.AddToDiagonalInPlace(mD2, 0.25);
        AssertClose(mD1, mD2);

        var mD3 = mD.Clone();
        var mD4 = mD.Clone();
        RunFallback<double, int>(() => { GaussianProcessEngineOps.AddToDiagonalInPlace(mD3, dD); return 0; });
        GaussianProcessEngineOps.AddToDiagonalInPlace(mD4, dD);
        AssertClose(mD3, mD4);

        var mRect = MakeMatrixD(12, 18, 12);
        AssertClose(RunFallback<double, Matrix<double>>(() => GaussianProcessEngineOps.AddToDiagonal(mRect, 0.5)), GaussianProcessEngineOps.AddToDiagonal(mRect, 0.5));

        Assert.True(GaussianProcessEngineOps.AllFinite(mD));
        var mNan = mD.Clone();
        mNan[5, 7] = double.NaN;
        Assert.False(GaussianProcessEngineOps.AllFinite(mNan));
        mNan[5, 7] = double.PositiveInfinity;
        Assert.False(GaussianProcessEngineOps.AllFinite(mNan));

        var rows = new[] { 3, 0, 15, 7, 3 };
        AssertClose(RunFallback<double, Matrix<double>>(() => GaussianProcessEngineOps.SelectRows(mD, rows)), GaussianProcessEngineOps.SelectRows(mD, rows));
        AssertClose(RunFallback<double, Vector<double>>(() => GaussianProcessEngineOps.Select(dD, rows)), GaussianProcessEngineOps.Select(dD, rows));

        var mF = MakeMatrixF(12, 12, 13);
        var dF = new Vector<float>(MakeRandomFloats(12, 14));
        AssertClose(RunFallback<float, Matrix<float>>(() => GaussianProcessEngineOps.AddToDiagonal(mF, 0.75f)), GaussianProcessEngineOps.AddToDiagonal(mF, 0.75f));
        AssertClose(RunFallback<float, Matrix<float>>(() => GaussianProcessEngineOps.AddToDiagonal(mF, dF)), GaussianProcessEngineOps.AddToDiagonal(mF, dF));
        Assert.True(GaussianProcessEngineOps.AllFinite(dF));
        dF[4] = float.NegativeInfinity;
        Assert.False(GaussianProcessEngineOps.AllFinite(dF));
    }

    [Fact]
    public void RegressionEngineOps_Parity_DoubleAndFloat()
    {
        var arrD = MakeRandomDoubles(128, 20);
        arrD[10] = double.NaN;
        arrD[20] = 0.0;
        var vD = new Vector<double>(arrD);
        var maskD = new Tensor<double>(MakeRandomDoubles(128, 21), new[] { 128 });
        maskD[5] = 0.0;
        maskD[6] = 0.0;
        var allowed = new bool[128];
        for (int i = 0; i < 128; i++) allowed[i] = i % 3 != 0;

        Assert.Equal(RunFallback<double, int[]>(() => RegressionEngineOps.NonzeroIndices(maskD)), RegressionEngineOps.NonzeroIndices(maskD));
        AssertClose(RunFallback<double, Tensor<double>>(() => RegressionEngineOps.LessOrEqualMask(vD, 0.5)), RegressionEngineOps.LessOrEqualMask(vD, 0.5));
        var pExp = RunFallback<double, (int[], int[])>(() => RegressionEngineOps.PartitionByThreshold(vD, 0.5));
        var pAct = RegressionEngineOps.PartitionByThreshold(vD, 0.5);
        Assert.Equal(pExp.Item1, pAct.Item1);
        Assert.Equal(pExp.Item2, pAct.Item2);

        var amExp = RunFallback<double, (int, double)>(() => RegressionEngineOps.MaskedArgMaxFirst(vD, maskD, allowed));
        var amAct = RegressionEngineOps.MaskedArgMaxFirst(vD, maskD, allowed);
        Assert.Equal(amExp.Item1, amAct.Item1);
        AssertClose(amExp.Item2, amAct.Item2);

        var sumW = new Vector<double>(MakeRandomDoubles(128, 22, -1.0, 5.0));
        sumW[0] = 0.0;
        var sumWy = new Vector<double>(MakeRandomDoubles(128, 23));
        var sumWy2 = new Vector<double>(MakeRandomDoubles(128, 24, 0.0, 20.0));
        AssertClose(RunFallback<double, Vector<double>>(() => RegressionEngineOps.WeightedSseFromMoments(sumW, sumWy, sumWy2)), RegressionEngineOps.WeightedSseFromMoments(sumW, sumWy, sumWy2));
        AssertClose(RunFallback<double, Vector<double>>(() => RegressionEngineOps.DivideWherePositive(sumWy, sumW)), RegressionEngineOps.DivideWherePositive(sumWy, sumW));

        var sortedArr = MakeRandomDoubles(64, 25);
        Array.Sort(sortedArr);
        sortedArr[10] = sortedArr[9];
        var sortedV = new Vector<double>(sortedArr);
        AssertClose(RunFallback<double, Vector<double>>(() => RegressionEngineOps.SplitPrefixSums(sortedV)), RegressionEngineOps.SplitPrefixSums(sortedV));
        AssertClose(RunFallback<double, Vector<double>>(() => RegressionEngineOps.AdjacentMidpoints(sortedV)), RegressionEngineOps.AdjacentMidpoints(sortedV));
        AssertClose(RunFallback<double, Tensor<double>>(() => RegressionEngineOps.AdjacentIncreaseMask(sortedV)), RegressionEngineOps.AdjacentIncreaseMask(sortedV));

        var left = MakeMatrixD(24, 10, 26);
        var right = MakeMatrixD(19, 10, 27);
        var query = new Vector<double>(MakeRandomDoubles(10, 28));
        AssertClose(RunFallback<double, Vector<double>>(() => RegressionEngineOps.RowSquaredDistances(left, query)), RegressionEngineOps.RowSquaredDistances(left, query));
        AssertClose(RunFallback<double, Matrix<double>>(() => RegressionEngineOps.PairwiseDistanceSums(left, right, false)), RegressionEngineOps.PairwiseDistanceSums(left, right, false));
        AssertClose(RunFallback<double, Matrix<double>>(() => RegressionEngineOps.PairwiseDistanceSums(left, right, true)), RegressionEngineOps.PairwiseDistanceSums(left, right, true));
        AssertClose(RunFallback<double, Vector<double>>(() => RegressionEngineOps.ContiguousBucketMeans(sortedV, 7)), RegressionEngineOps.ContiguousBucketMeans(sortedV, 7));

        var leftF = MakeMatrixF(16, 8, 29);
        var rightF = MakeMatrixF(12, 8, 30);
        AssertClose(RunFallback<float, Matrix<float>>(() => RegressionEngineOps.PairwiseDistanceSums(leftF, rightF, false)), RegressionEngineOps.PairwiseDistanceSums(leftF, rightF, false));
        AssertClose(RunFallback<float, Matrix<float>>(() => RegressionEngineOps.PairwiseDistanceSums(leftF, rightF, true)), RegressionEngineOps.PairwiseDistanceSums(leftF, rightF, true));
    }

    [Fact]
    public void GeometryEngineOps_Parity_DoubleAndFloat()
    {
        var verts = new Tensor<double>(MakeRandomDoubles(40 * 3, 31), new[] { 40, 3 });
        var rng = new Random(32);
        var faceIdx = new int[30 * 3];
        for (int i = 0; i < faceIdx.Length; i++) faceIdx[i] = rng.Next(40);
        var faces = new Tensor<int>(faceIdx, new[] { 30, 3 });

        AssertClose(RunFallback<double, Tensor<double>>(() => GeometryEngineOps<double>.FaceCrossProducts(verts, faces)), GeometryEngineOps<double>.FaceCrossProducts(verts, faces));
        AssertClose(RunFallback<double, Tensor<double>>(() => GeometryEngineOps<double>.RowSquaredNorms(verts)), GeometryEngineOps<double>.RowSquaredNorms(verts));
        var factors = new Tensor<double>(MakeRandomDoubles(40, 33), new[] { 40, 1 });
        AssertClose(RunFallback<double, Tensor<double>>(() => GeometryEngineOps<double>.ScaleRows(verts, factors)), GeometryEngineOps<double>.ScaleRows(verts, factors));

        var normsIn = verts.Clone();
        normsIn[2, 0] = 0; normsIn[2, 1] = 0; normsIn[2, 2] = 0;
        normsIn[3, 1] = double.NaN;
        AssertClose(RunFallback<double, Tensor<double>>(() => GeometryEngineOps<double>.NormalizeRowsOrZero(normsIn)), GeometryEngineOps<double>.NormalizeRowsOrZero(normsIn));
        AssertClose(RunFallback<double, Tensor<double>>(() => GeometryEngineOps<double>.NormalizeRowsAbove(normsIn, 2.0)), GeometryEngineOps<double>.NormalizeRowsAbove(normsIn, 2.0));

        var faceVals = new Tensor<double>(MakeRandomDoubles(30 * 3, 34), new[] { 30, 3 });
        AssertClose(RunFallback<double, Tensor<double>>(() => GeometryEngineOps<double>.AccumulateToVertices(faceVals, faces, 40)), GeometryEngineOps<double>.AccumulateToVertices(faceVals, faces, 40));

        var (cbMinE, cbMaxE) = RunFallback<double, (Tensor<double>, Tensor<double>)>(() => GeometryEngineOps<double>.ColumnBounds(normsIn));
        var (cbMinA, cbMaxA) = GeometryEngineOps<double>.ColumnBounds(normsIn);
        AssertClose(cbMinE, cbMinA);
        AssertClose(cbMaxE, cbMaxA);
        AssertClose(RunFallback<double, Tensor<double>>(() => GeometryEngineOps<double>.ColumnHasNan(normsIn)), GeometryEngineOps<double>.ColumnHasNan(normsIn));
        Assert.Equal(RunFallback<double, bool>(() => GeometryEngineOps<double>.AnyNan(normsIn)), GeometryEngineOps<double>.AnyNan(normsIn));
        Assert.Equal(RunFallback<double, bool>(() => GeometryEngineOps<double>.AnyNan(verts)), GeometryEngineOps<double>.AnyNan(verts));

        var from = new Tensor<double>(MakeRandomDoubles(25 * 5, 35), new[] { 25, 5 });
        var to = new Tensor<double>(MakeRandomDoubles(31 * 4, 36), new[] { 31, 4 });
        AssertClose(RunFallback<double, Tensor<double>>(() => GeometryEngineOps<double>.PairwiseSquaredDistances(from, to)), GeometryEngineOps<double>.PairwiseSquaredDistances(from, to));
        var (fMinE, tMinE) = RunFallback<double, (Tensor<double>, Tensor<double>)>(() => GeometryEngineOps<double>.NearestSquaredDistances(from, to));
        var (fMinA, tMinA) = GeometryEngineOps<double>.NearestSquaredDistances(from, to);
        AssertClose(fMinE, fMinA);
        AssertClose(tMinE, tMinA);
        AssertClose(RunFallback<double, Tensor<double>>(() => GeometryEngineOps<double>.RowMinSkippingNan(normsIn)), GeometryEngineOps<double>.RowMinSkippingNan(normsIn));

        var fromF = new Tensor<float>(MakeRandomFloats(19 * 3, 37), new[] { 19, 3 });
        var toF = new Tensor<float>(MakeRandomFloats(23 * 3, 38), new[] { 23, 3 });
        AssertClose(RunFallback<float, Tensor<float>>(() => GeometryEngineOps<float>.PairwiseSquaredDistances(fromF, toF)), GeometryEngineOps<float>.PairwiseSquaredDistances(fromF, toF));
        AssertClose(RunFallback<float, Tensor<float>>(() => GeometryEngineOps<float>.NormalizeRowsOrZero(fromF)), GeometryEngineOps<float>.NormalizeRowsOrZero(fromF));
    }

    [Fact]
    public void TimeSeriesEngineOps_Parity_DoubleAndFloat()
    {
        var yD = new Vector<double>(MakeRandomDoubles(200, 40));
        var zD = new Vector<double>(MakeRandomDoubles(200, 41));
        AssertClose(RunFallback<double, Vector<double>>(() => TimeSeriesEngineOps<double>.Reverse(yD)), TimeSeriesEngineOps<double>.Reverse(yD));
        AssertClose(RunFallback<double, Matrix<double>>(() => TimeSeriesEngineOps<double>.LagMatrix(yD, 6, 20, 50, 2)), TimeSeriesEngineOps<double>.LagMatrix(yD, 6, 20, 50, 2));
        AssertClose(RunFallback<double, double>(() => TimeSeriesEngineOps<double>.DotPrefix(yD, zD, 123)), TimeSeriesEngineOps<double>.DotPrefix(yD, zD, 123));
        AssertClose(RunFallback<double, Vector<double>>(() => TimeSeriesEngineOps<double>.NewestFirst(yD, 15)), TimeSeriesEngineOps<double>.NewestFirst(yD, 15));
        AssertClose(RunFallback<double, Vector<double>>(() => TimeSeriesEngineOps<double>.Difference(yD, 4)), TimeSeriesEngineOps<double>.Difference(yD, 4));
        AssertClose(RunFallback<double, Vector<double>>(() => TimeSeriesEngineOps<double>.CumulativeSum(yD)), TimeSeriesEngineOps<double>.CumulativeSum(yD));
        AssertClose(RunFallback<double, Vector<double>>(() => TimeSeriesEngineOps<double>.Integrate(yD, 3.5)), TimeSeriesEngineOps<double>.Integrate(yD, 3.5));
        AssertClose(RunFallback<double, Vector<double>>(() => TimeSeriesEngineOps<double>.IntegrateSeasonal(yD, zD, 7)), TimeSeriesEngineOps<double>.IntegrateSeasonal(yD, zD, 7));
        AssertClose(RunFallback<double, Vector<double>>(() => TimeSeriesEngineOps<double>.LagProductSums(yD, 15)), TimeSeriesEngineOps<double>.LagProductSums(yD, 15));
        Assert.Equal(RunFallback<double, bool[]>(() => TimeSeriesEngineOps<double>.GreaterThan(yD, 0.25)), TimeSeriesEngineOps<double>.GreaterThan(yD, 0.25));
        Assert.Equal(RunFallback<double, int>(() => TimeSeriesEngineOps<double>.FirstStrictMinimumBelow(yD, 0.0)), TimeSeriesEngineOps<double>.FirstStrictMinimumBelow(yD, 0.0));
        Assert.Equal(RunFallback<double, int>(() => TimeSeriesEngineOps<double>.FirstStrictMaximumAbove(yD, 0.0)), TimeSeriesEngineOps<double>.FirstStrictMaximumAbove(yD, 0.0));
        AssertClose(RunFallback<double, Vector<double>>(() => TimeSeriesEngineOps<double>.RepeatPeriodic(yD.GetSubVector(0, 7), 25)), TimeSeriesEngineOps<double>.RepeatPeriodic(yD.GetSubVector(0, 7), 25));
        AssertClose(RunFallback<double, Matrix<double>>(() => TimeSeriesEngineOps<double>.Toeplitz(yD, 12)), TimeSeriesEngineOps<double>.Toeplitz(yD, 12));
        AssertClose(RunFallback<double, Vector<double>>(() => TimeSeriesEngineOps<double>.WindowSums(yD, 11)), TimeSeriesEngineOps<double>.WindowSums(yD, 11));
        AssertClose(RunFallback<double, Vector<double>>(() => TimeSeriesEngineOps<double>.WindowSums(yD, 64)), TimeSeriesEngineOps<double>.WindowSums(yD, 64));

        var (psE, pcE) = RunFallback<double, (Vector<double>, Vector<double>)>(() => TimeSeriesEngineOps<double>.PhaseSums(yD, 7));
        var (psA, pcA) = TimeSeriesEngineOps<double>.PhaseSums(yD, 7);
        AssertClose(psE, psA);
        AssertClose(pcE, pcA);

        var (mE, sE) = RunFallback<double, (double, double)>(() => TimeSeriesEngineOps<double>.PopulationMeanStd(yD));
        var (mA, sA) = TimeSeriesEngineOps<double>.PopulationMeanStd(yD);
        AssertClose(mE, mA);
        AssertClose(sE, sA);

        AssertClose(RunFallback<double, Vector<double>>(() => TimeSeriesEngineOps<double>.Standardize(yD, 1.0, 2.0)), TimeSeriesEngineOps<double>.Standardize(yD, 1.0, 2.0));
        AssertClose(RunFallback<double, Vector<double>>(() => TimeSeriesEngineOps<double>.Destandardize(yD, 2.0, 1.0)), TimeSeriesEngineOps<double>.Destandardize(yD, 2.0, 1.0));
        AssertClose(RunFallback<double, Vector<double>>(() => TimeSeriesEngineOps<double>.PrecedingWindow(yD, 5, 12)), TimeSeriesEngineOps<double>.PrecedingWindow(yD, 5, 12));

        var c1 = yD.Clone();
        var c2 = yD.Clone();
        RunFallback<double, int>(() => { TimeSeriesEngineOps<double>.ShrinkAbsSum(c1, 1.0, 0.5); return 0; });
        TimeSeriesEngineOps<double>.ShrinkAbsSum(c2, 1.0, 0.5);
        AssertClose(c1, c2);

        var yF = new Vector<float>(MakeRandomFloats(120, 42));
        AssertClose(RunFallback<float, Vector<float>>(() => TimeSeriesEngineOps<float>.LagProductSums(yF, 12)), TimeSeriesEngineOps<float>.LagProductSums(yF, 12));
        AssertClose(RunFallback<float, Vector<float>>(() => TimeSeriesEngineOps<float>.CumulativeSum(yF)), TimeSeriesEngineOps<float>.CumulativeSum(yF));
    }

    [Fact]
    public void AudioEngineOps_Parity_DoubleAndFloat()
    {
        var engine = AiDotNetEngine.Current;
        var audioArr = MakeRandomDoubles(256, 50);
        audioArr[0] = 0.0;
        audioArr[17] = double.NaN;
        audioArr[50] = 0.0;
        var audio = new Tensor<double>(audioArr, new[] { 256 });

        Assert.Equal(RunFallback<double, int>(() => AudioEngineOps.ZeroCrossingCount(engine, audio)), AudioEngineOps.ZeroCrossingCount(engine, audio));
        Assert.Equal(RunFallback<double, int>(() => AudioEngineOps.StrictSignChangeCount(engine, audio)), AudioEngineOps.StrictSignChangeCount(engine, audio));
        Assert.Equal(RunFallback<double, int>(() => AudioEngineOps.FirstArgMaxSequential(engine, audio)), AudioEngineOps.FirstArgMaxSequential(engine, audio));

        var cleanAudio = new Tensor<double>(MakeRandomDoubles(256, 51), new[] { 256 });
        AssertClose(RunFallback<double, double>(() => AudioEngineOps.SumOfSquares(engine, cleanAudio)), AudioEngineOps.SumOfSquares(engine, cleanAudio));

        var spec = new Tensor<double>(MakeRandomDoubles(16 * 32, 52, 0.0, 5.0), new[] { 16, 32 });
        AssertClose(RunFallback<double, double>(() => AudioEngineOps.SpectralCentroidBins(engine, spec)), AudioEngineOps.SpectralCentroidBins(engine, spec));
        AssertClose(RunFallback<double, double>(() => AudioEngineOps.SpectralFlatness(engine, spec)), AudioEngineOps.SpectralFlatness(engine, spec));
        var (cmE, csE) = RunFallback<double, (Tensor<double>, Tensor<double>)>(() => AudioEngineOps.ColumnMeanStd(engine, spec));
        var (cmA, csA) = AudioEngineOps.ColumnMeanStd(engine, spec);
        AssertClose(cmE, cmA);
        AssertClose(csE, csA);
        AssertClose(RunFallback<double, Tensor<double>>(() => AudioEngineOps.ColumnAbsDiffSum(engine, spec)), AudioEngineOps.ColumnAbsDiffSum(engine, spec));
        AssertClose(RunFallback<double, double[]>(() => AudioEngineOps.SoftmaxOrUniform(engine, cleanAudio, 40)), AudioEngineOps.SoftmaxOrUniform(engine, cleanAudio, 40));

        var frames = new List<Tensor<double>>
        {
            new Tensor<double>(MakeRandomDoubles(64, 53), new[] { 64 }),
            new Tensor<double>(MakeRandomDoubles(64, 54), new[] { 64 }),
            new Tensor<double>(MakeRandomDoubles(64, 55), new[] { 64 })
        };
        var starts = new[] { 0, 32, 96 };
        AssertClose(RunFallback<double, Tensor<double>>(() => AudioEngineOps.OverlapAdd(engine, frames, starts, 140)), AudioEngineOps.OverlapAdd(engine, frames, starts, 140));
        AssertClose(RunFallback<double, Tensor<double>>(() => AudioEngineOps.SymmetricHannWindow<double>(engine, 64)), AudioEngineOps.SymmetricHannWindow<double>(engine, 64));

        var noise = new Tensor<double>(MakeRandomDoubles(200, 56, 0.0, 2.0), new[] { 200 });
        AssertClose(RunFallback<double, Tensor<double>>(() => AudioEngineOps.SubtractNoiseClampPrefix(engine, cleanAudio, noise)), AudioEngineOps.SubtractNoiseClampPrefix(engine, cleanAudio, noise));
        AssertClose(RunFallback<double, Tensor<double>>(() => AudioEngineOps.SubtractScaledNoiseFloorPrefix(engine, cleanAudio, noise, 0.5)), AudioEngineOps.SubtractScaledNoiseFloorPrefix(engine, cleanAudio, noise, 0.5));
        AssertClose(RunFallback<double, Tensor<double>>(() => AudioEngineOps.BlendPrefix(engine, cleanAudio, noise, 0.7, 0.3)), AudioEngineOps.BlendPrefix(engine, cleanAudio, noise, 0.7, 0.3));
        AssertClose(RunFallback<double, Tensor<double>>(() => AudioEngineOps.MultiplyPrefix(engine, cleanAudio, noise)), AudioEngineOps.MultiplyPrefix(engine, cleanAudio, noise));
        AssertClose(RunFallback<double, Tensor<double>>(() => AudioEngineOps.SignedPower(engine, cleanAudio, 0.3)), AudioEngineOps.SignedPower(engine, cleanAudio, 0.3));
        AssertClose(RunFallback<double, double[]>(() => AudioEngineOps.L2NormalizedData(engine, cleanAudio)), AudioEngineOps.L2NormalizedData(engine, cleanAudio));
        AssertClose(RunFallback<double, Tensor<double>>(() => AudioEngineOps.Standardize(engine, cleanAudio, 1e-6)), AudioEngineOps.Standardize(engine, cleanAudio, 1e-6));
        AssertClose(RunFallback<double, double[]>(() => AudioEngineOps.Softmax(engine, MakeRandomDoubles(64, 57))), AudioEngineOps.Softmax(engine, MakeRandomDoubles(64, 57)));
        Assert.Equal(RunFallback<double, int[]>(() => AudioEngineOps.IndicesBothAtLeast(engine, cleanAudio, 0.0, noise, 0.5, 180)), AudioEngineOps.IndicesBothAtLeast(engine, cleanAudio, 0.0, noise, 0.5, 180));
        Assert.Equal(RunFallback<double, int[]>(() => AudioEngineOps.RowFirstArgMax(engine, spec)), AudioEngineOps.RowFirstArgMax(engine, spec));

        var q = MakeRandomDoubles(8 * 16, 58);
        var r = MakeRandomDoubles(24 * 16, 59);
        AssertClose(RunFallback<double, double[]>(() => AudioEngineOps.SlidingCosineScores(engine, q, r, 16, 4)), AudioEngineOps.SlidingCosineScores(engine, q, r, 16, 4));

        var mag = new Tensor<double>(MakeRandomDoubles(8 * 16, 60, 0.0, 2.0), new[] { 8, 16 });
        var masks = new Tensor<double>(MakeRandomDoubles(8 * 3 * 16, 61, -0.5, 1.5), new[] { 8 * 3 * 16 });
        AssertClose(RunFallback<double, Tensor<double>>(() => AudioEngineOps.MaskedMagnitude(engine, mag, masks, 3, 1, true)), AudioEngineOps.MaskedMagnitude(engine, mag, masks, 3, 1, true));

        var specF = new Tensor<float>(MakeRandomFloats(16 * 32, 62, 0.0f, 5.0f), new[] { 16, 32 });
        AssertClose(RunFallback<float, double>(() => AudioEngineOps.SpectralFlatness(engine, specF)), AudioEngineOps.SpectralFlatness(engine, specF), 1e-4);
        AssertClose(RunFallback<float, Tensor<float>>(() => AudioEngineOps.Standardize(engine, specF, 1e-6)), AudioEngineOps.Standardize(engine, specF, 1e-6), 1e-3f);
    }

    [Fact]
    public void Benchmark_Wave11_Hotpaths()
    {
        var engine = AiDotNetEngine.Current;

        // 1. MaskVectorOps
        var mask = new Tensor<double>(MakeRandomDoubles(256 * 256, 1, 0.0, 1.0), new[] { 256, 256 });
        var kernel = new Tensor<double>(MakeRandomDoubles(25, 2, 0.0, 0.1), new[] { 5, 5 });
        var r01 = Measure(() => { if (MaskVectorOps.ReplicateFilter2D(mask, kernel).Length == 0) throw new InvalidOperationException(); });
        _output.WriteLine($"BENCH|MaskVectorOps.ReplicateFilter2D(256x256,5x5)|{r01.MedianMs:F4}|{r01.AllocBytes}");

        var r02 = Measure(() => { if (MaskVectorOps.ReplicateMaxFilter2D(mask, 5).Length == 0) throw new InvalidOperationException(); });
        _output.WriteLine($"BENCH|MaskVectorOps.ReplicateMaxFilter2D(256x256,5x5)|{r02.MedianMs:F4}|{r02.AllocBytes}");

        var r03 = Measure(() => { if (MaskVectorOps.Disk<double>(512, 512, 256, 256, 200 * 200).Length == 0) throw new InvalidOperationException(); });
        _output.WriteLine($"BENCH|MaskVectorOps.Disk(512x512)|{r03.MedianMs:F4}|{r03.AllocBytes}");

        var mA = new Vector<double>(MakeRandomDoubles(65536, 3));
        var mB = new Vector<double>(MakeRandomDoubles(65536, 4));
        var mW = new Vector<double>(MakeRandomDoubles(65536, 5, 0.0, 1.0));
        var r04 = Measure(() => { if (MaskVectorOps.Lerp(mA, mB, mW).Length == 0) throw new InvalidOperationException(); });
        _output.WriteLine($"BENCH|MaskVectorOps.Lerp(65536)|{r04.MedianMs:F4}|{r04.AllocBytes}");

        // 2. GaussianProcessEngineOps
        var gpK = MakeMatrixD(512, 512, 6);
        var gpD = new Vector<double>(MakeRandomDoubles(512, 7));
        var r05 = Measure(() => { GaussianProcessEngineOps.AddToDiagonalInPlace(gpK, 1e-4); });
        _output.WriteLine($"BENCH|GaussianProcessEngineOps.AddToDiagonalInPlace(512x512)|{r05.MedianMs:F4}|{r05.AllocBytes}");

        var r06 = Measure(() => { if (GaussianProcessEngineOps.AddToDiagonal(gpK, gpD).Rows == 0) throw new InvalidOperationException(); });
        _output.WriteLine($"BENCH|GaussianProcessEngineOps.AddToDiagonal(512x512,vec)|{r06.MedianMs:F4}|{r06.AllocBytes}");

        var r07 = Measure(() => { if (!GaussianProcessEngineOps.AllFinite(gpK)) throw new InvalidOperationException(); });
        _output.WriteLine($"BENCH|GaussianProcessEngineOps.AllFinite(512x512)|{r07.MedianMs:F4}|{r07.AllocBytes}");

        var gpIdx = new int[256];
        for (int i = 0; i < 256; i++) gpIdx[i] = (i * 17) % 512;
        var r08 = Measure(() => { if (GaussianProcessEngineOps.SelectRows(gpK, gpIdx).Rows == 0) throw new InvalidOperationException(); });
        _output.WriteLine($"BENCH|GaussianProcessEngineOps.SelectRows(512x512->256)|{r08.MedianMs:F4}|{r08.AllocBytes}");

        // 3. RegressionEngineOps
        var regV = new Vector<double>(MakeRandomDoubles(65536, 8));
        var r09 = Measure(() => { var (l, r) = RegressionEngineOps.PartitionByThreshold(regV, 0.0); if (l.Length + r.Length == 0) throw new InvalidOperationException(); });
        _output.WriteLine($"BENCH|RegressionEngineOps.PartitionByThreshold(65536)|{r09.MedianMs:F4}|{r09.AllocBytes}");

        var regW = new Vector<double>(MakeRandomDoubles(65536, 9, -0.5, 5.0));
        var regWy = new Vector<double>(MakeRandomDoubles(65536, 10));
        var regWy2 = new Vector<double>(MakeRandomDoubles(65536, 11, 0.0, 20.0));
        var r10 = Measure(() => { if (RegressionEngineOps.WeightedSseFromMoments(regW, regWy, regWy2).Length == 0) throw new InvalidOperationException(); });
        _output.WriteLine($"BENCH|RegressionEngineOps.WeightedSseFromMoments(65536)|{r10.MedianMs:F4}|{r10.AllocBytes}");

        var regL = MakeMatrixD(256, 32, 12);
        var regR = MakeMatrixD(256, 32, 13);
        var r11 = Measure(() => { if (RegressionEngineOps.PairwiseDistanceSums(regL, regR, false).Rows == 0) throw new InvalidOperationException(); });
        _output.WriteLine($"BENCH|RegressionEngineOps.PairwiseDistanceSums(256x32,L2)|{r11.MedianMs:F4}|{r11.AllocBytes}");

        var regQ = new Vector<double>(MakeRandomDoubles(32, 14));
        var regX = MakeMatrixD(4096, 32, 15);
        var r12 = Measure(() => { if (RegressionEngineOps.RowSquaredDistances(regX, regQ).Length == 0) throw new InvalidOperationException(); });
        _output.WriteLine($"BENCH|RegressionEngineOps.RowSquaredDistances(4096x32)|{r12.MedianMs:F4}|{r12.AllocBytes}");

        // 4. GeometryEngineOps
        var gPts = new Tensor<double>(MakeRandomDoubles(16384 * 3, 16), new[] { 16384, 3 });
        var rng = new Random(17);
        var gFaceArr = new int[16384 * 3];
        for (int i = 0; i < gFaceArr.Length; i++) gFaceArr[i] = rng.Next(16384);
        var gFaces = new Tensor<int>(gFaceArr, new[] { 16384, 3 });
        var r13 = Measure(() => { if (GeometryEngineOps<double>.FaceCrossProducts(gPts, gFaces).Length == 0) throw new InvalidOperationException(); });
        _output.WriteLine($"BENCH|GeometryEngineOps.FaceCrossProducts(16384f)|{r13.MedianMs:F4}|{r13.AllocBytes}");

        var r14 = Measure(() => { if (GeometryEngineOps<double>.NormalizeRowsOrZero(gPts).Length == 0) throw new InvalidOperationException(); });
        _output.WriteLine($"BENCH|GeometryEngineOps.NormalizeRowsOrZero(16384x3)|{r14.MedianMs:F4}|{r14.AllocBytes}");

        var gFrom = new Tensor<double>(MakeRandomDoubles(512 * 3, 18), new[] { 512, 3 });
        var gTo = new Tensor<double>(MakeRandomDoubles(512 * 3, 19), new[] { 512, 3 });
        var r15 = Measure(() => { var (a, b) = GeometryEngineOps<double>.NearestSquaredDistances(gFrom, gTo); if (a.Length + b.Length == 0) throw new InvalidOperationException(); });
        _output.WriteLine($"BENCH|GeometryEngineOps.NearestSquaredDistances(512x512)|{r15.MedianMs:F4}|{r15.AllocBytes}");

        var r16 = Measure(() => { var (a, b) = GeometryEngineOps<double>.ColumnBounds(gPts); if (a.Length + b.Length == 0) throw new InvalidOperationException(); });
        _output.WriteLine($"BENCH|GeometryEngineOps.ColumnBounds(16384x3)|{r16.MedianMs:F4}|{r16.AllocBytes}");

        // 5. TimeSeriesEngineOps
        var tsY = new Vector<double>(MakeRandomDoubles(16384, 20));
        var r17 = Measure(() => { if (TimeSeriesEngineOps<double>.LagProductSums(tsY, 64).Length == 0) throw new InvalidOperationException(); });
        _output.WriteLine($"BENCH|TimeSeriesEngineOps.LagProductSums(16384,64)|{r17.MedianMs:F4}|{r17.AllocBytes}");

        var r18 = Measure(() => { if (TimeSeriesEngineOps<double>.WindowSums(tsY, 64).Length == 0) throw new InvalidOperationException(); });
        _output.WriteLine($"BENCH|TimeSeriesEngineOps.WindowSums(16384,64)|{r18.MedianMs:F4}|{r18.AllocBytes}");

        var r19 = Measure(() => { if (TimeSeriesEngineOps<double>.Toeplitz(tsY, 512).Rows == 0) throw new InvalidOperationException(); });
        _output.WriteLine($"BENCH|TimeSeriesEngineOps.Toeplitz(512x512)|{r19.MedianMs:F4}|{r19.AllocBytes}");

        var r20 = Measure(() => { var (m, s) = TimeSeriesEngineOps<double>.PopulationMeanStd(tsY); if (double.IsNaN(m + s)) throw new InvalidOperationException(); });
        _output.WriteLine($"BENCH|TimeSeriesEngineOps.PopulationMeanStd(16384)|{r20.MedianMs:F4}|{r20.AllocBytes}");

        // 6. AudioEngineOps
        var auSig = new Tensor<double>(MakeRandomDoubles(65536, 21), new[] { 65536 });
        var r21 = Measure(() => { if (AudioEngineOps.ZeroCrossingCount(engine, auSig) < 0) throw new InvalidOperationException(); });
        _output.WriteLine($"BENCH|AudioEngineOps.ZeroCrossingCount(65536)|{r21.MedianMs:F4}|{r21.AllocBytes}");

        var auSpec = new Tensor<double>(MakeRandomDoubles(256 * 256, 22, 0.0, 5.0), new[] { 256, 256 });
        var r22 = Measure(() => { if (AudioEngineOps.SpectralFlatness(engine, auSpec) < 0) throw new InvalidOperationException(); });
        _output.WriteLine($"BENCH|AudioEngineOps.SpectralFlatness(256x256)|{r22.MedianMs:F4}|{r22.AllocBytes}");

        var r23 = Measure(() => { if (AudioEngineOps.Standardize(engine, auSig, 1e-6).Length == 0) throw new InvalidOperationException(); });
        _output.WriteLine($"BENCH|AudioEngineOps.Standardize(65536)|{r23.MedianMs:F4}|{r23.AllocBytes}");

        var auQ = MakeRandomDoubles(16 * 64, 23);
        var auR = MakeRandomDoubles(256 * 64, 24);
        var r24 = Measure(() => { if (AudioEngineOps.SlidingCosineScores(engine, auQ, auR, 64, 8).Length == 0) throw new InvalidOperationException(); });
        _output.WriteLine($"BENCH|AudioEngineOps.SlidingCosineScores(16->256,d=64)|{r24.MedianMs:F4}|{r24.AllocBytes}");

        var r25 = Measure(() => { if (AudioEngineOps.RowFirstArgMax(engine, auSpec).Length == 0) throw new InvalidOperationException(); });
        _output.WriteLine($"BENCH|AudioEngineOps.RowFirstArgMax(256x256)|{r25.MedianMs:F4}|{r25.AllocBytes}");

        // ---------------------------------------------------------------------
        // Untimed validation of every benchmarked workload (outside Measure).
        // Independent brute-force references where practical; the rest are compared
        // with the tape-forced fallback (an active GradientTape routes each helper
        // through its separate engine-composed implementation).
        // ---------------------------------------------------------------------

        // AddToDiagonalInPlace: the diagonal must move by exactly the added value, off-diagonals untouched.
        int gpN = 512;
        var gpSnap = new double[gpN, gpN];
        for (int i = 0; i < gpN; i++)
            for (int j = 0; j < gpN; j++)
                gpSnap[i, j] = gpK[i, j];
        GaussianProcessEngineOps.AddToDiagonalInPlace(gpK, 0.25);
        for (int i = 0; i < gpN; i++)
            for (int j = 0; j < gpN; j++)
                Assert.Equal(i == j ? gpSnap[i, j] + 0.25 : gpSnap[i, j], gpK[i, j]);

        // AddToDiagonal (vector): brute-force K + diag(d), input left unchanged.
        var gpSum = GaussianProcessEngineOps.AddToDiagonal(gpK, gpD);
        Assert.Equal(gpN, gpSum.Rows);
        Assert.Equal(gpN, gpSum.Columns);
        for (int i = 0; i < gpN; i++)
            for (int j = 0; j < gpN; j++)
            {
                Assert.Equal(i == j ? gpK[i, j] + gpD[i] : gpK[i, j], gpSum[i, j]);
                Assert.Equal(i == j ? gpSnap[i, j] + 0.25 : gpSnap[i, j], gpK[i, j]);
            }

        // AllFinite: true on the finite kernel, false once a single entry is NaN or infinite.
        Assert.True(GaussianProcessEngineOps.AllFinite(gpK));
        var gpBad = new Matrix<double>(gpN, gpN);
        for (int i = 0; i < gpN; i++)
            for (int j = 0; j < gpN; j++)
                gpBad[i, j] = gpK[i, j];
        gpBad[300, 17] = double.NaN;
        Assert.False(GaussianProcessEngineOps.AllFinite(gpBad));
        gpBad[300, 17] = double.PositiveInfinity;
        Assert.False(GaussianProcessEngineOps.AllFinite(gpBad));

        // SelectRows: rows in the given order.
        var gpSel = GaussianProcessEngineOps.SelectRows(gpK, gpIdx);
        Assert.Equal(gpIdx.Length, gpSel.Rows);
        Assert.Equal(gpN, gpSel.Columns);
        for (int i = 0; i < gpIdx.Length; i++)
            for (int j = 0; j < gpN; j++)
                Assert.Equal(gpK[gpIdx[i], j], gpSel[i, j]);

        // PartitionByThreshold: ascending positions with values <= 0 on the left, the rest on the right.
        var refLeft = new List<int>();
        var refRight = new List<int>();
        for (int i = 0; i < regV.Length; i++)
        {
            if (regV[i] <= 0.0) refLeft.Add(i);
            else refRight.Add(i);
        }

        var (vLeft, vRight) = RegressionEngineOps.PartitionByThreshold(regV, 0.0);
        Assert.Equal(refLeft.ToArray(), vLeft);
        Assert.Equal(refRight.ToArray(), vRight);

        AssertClose(RunFallback<double, Vector<double>>(() => RegressionEngineOps.WeightedSseFromMoments(regW, regWy, regWy2)),
            RegressionEngineOps.WeightedSseFromMoments(regW, regWy, regWy2), 1e-9);

        // PairwiseDistanceSums (squared, feature order) and RowSquaredDistances: brute force.
        var vPair = RegressionEngineOps.PairwiseDistanceSums(regL, regR, false);
        Assert.Equal(256, vPair.Rows);
        Assert.Equal(256, vPair.Columns);
        for (int i = 0; i < 256; i++)
            for (int j = 0; j < 256; j++)
            {
                double acc = 0.0;
                for (int f = 0; f < 32; f++)
                {
                    double d = regL[i, f] - regR[j, f];
                    acc += d * d;
                }

                AssertClose(acc, vPair[i, j], 1e-12);
            }

        var vRowDist = RegressionEngineOps.RowSquaredDistances(regX, regQ);
        Assert.Equal(4096, vRowDist.Length);
        for (int i = 0; i < 4096; i++)
        {
            double acc = 0.0;
            for (int f = 0; f < 32; f++)
            {
                double d = regX[i, f] - regQ[f];
                acc += d * d;
            }

            AssertClose(acc, vRowDist[i], 1e-12);
        }

        // GeometryEngineOps
        AssertClose(RunFallback<double, Tensor<double>>(() => GeometryEngineOps<double>.FaceCrossProducts(gPts, gFaces)),
            GeometryEngineOps<double>.FaceCrossProducts(gPts, gFaces), 1e-10);

        var ptsArr = gPts.ToArray();
        var refUnit = new double[ptsArr.Length];
        for (int i = 0; i < 16384; i++)
        {
            double x0 = ptsArr[i * 3], x1 = ptsArr[i * 3 + 1], x2 = ptsArr[i * 3 + 2];
            double len = Math.Sqrt(x0 * x0 + x1 * x1 + x2 * x2);
            refUnit[i * 3] = x0 / len;
            refUnit[i * 3 + 1] = x1 / len;
            refUnit[i * 3 + 2] = x2 / len;
        }

        AssertClose(new Tensor<double>(refUnit, new[] { 16384, 3 }), GeometryEngineOps<double>.NormalizeRowsOrZero(gPts), 1e-12);

        var fromArr = gFrom.ToArray();
        var toArr = gTo.ToArray();
        var refFromMin = new double[512];
        var refToMin = new double[512];
        for (int i = 0; i < 512; i++) { refFromMin[i] = double.MaxValue; refToMin[i] = double.MaxValue; }
        for (int i = 0; i < 512; i++)
            for (int j = 0; j < 512; j++)
            {
                double acc = 0.0;
                for (int c = 0; c < 3; c++)
                {
                    double d = fromArr[i * 3 + c] - toArr[j * 3 + c];
                    acc += d * d;
                }

                if (acc < refFromMin[i]) refFromMin[i] = acc;
                if (acc < refToMin[j]) refToMin[j] = acc;
            }

        var (vFromMin, vToMin) = GeometryEngineOps<double>.NearestSquaredDistances(gFrom, gTo);
        AssertClose(refFromMin, vFromMin.ToArray(), 1e-10);
        AssertClose(refToMin, vToMin.ToArray(), 1e-10);

        var refMin = new[] { double.MaxValue, double.MaxValue, double.MaxValue };
        var refMax = new[] { double.MinValue, double.MinValue, double.MinValue };
        for (int i = 0; i < 16384; i++)
            for (int c = 0; c < 3; c++)
            {
                refMin[c] = Math.Min(refMin[c], ptsArr[i * 3 + c]);
                refMax[c] = Math.Max(refMax[c], ptsArr[i * 3 + c]);
            }

        var (vMin, vMax) = GeometryEngineOps<double>.ColumnBounds(gPts);
        Assert.Equal(refMin, vMin.ToArray());
        Assert.Equal(refMax, vMax.ToArray());

        // TimeSeriesEngineOps: brute-force lag products, window sums, Toeplitz and population moments.
        int tsN = tsY.Length;
        var vLag = TimeSeriesEngineOps<double>.LagProductSums(tsY, 64);
        Assert.Equal(65, vLag.Length);
        for (int lag = 0; lag <= 64; lag++)
        {
            double acc = 0.0;
            for (int i = 0; i + lag < tsN; i++) acc += tsY[i + lag] * tsY[i];
            AssertClose(acc, vLag[lag], 1e-10);
        }

        var vWin = TimeSeriesEngineOps<double>.WindowSums(tsY, 64);
        Assert.Equal(tsN - 64 + 1, vWin.Length);
        for (int k = 0; k < vWin.Length; k++)
        {
            double acc = 0.0;
            for (int i = k; i < k + 64; i++) acc += tsY[i];
            AssertClose(acc, vWin[k], 1e-10);
        }

        var vToep = TimeSeriesEngineOps<double>.Toeplitz(tsY, 512);
        Assert.Equal(512, vToep.Rows);
        Assert.Equal(512, vToep.Columns);
        for (int i = 0; i < 512; i++)
            for (int j = 0; j < 512; j++)
                Assert.Equal(tsY[Math.Abs(i - j)], vToep[i, j]);

        double refMean = 0.0;
        for (int i = 0; i < tsN; i++) refMean += tsY[i];
        refMean /= tsN;
        double refVar = 0.0;
        for (int i = 0; i < tsN; i++) refVar += (tsY[i] - refMean) * (tsY[i] - refMean);
        var (vMean, vStd) = TimeSeriesEngineOps<double>.PopulationMeanStd(tsY);
        AssertClose(refMean, vMean, 1e-10);
        AssertClose(Math.Sqrt(refVar / tsN), vStd, 1e-10);

        // AudioEngineOps
        var sigArr = auSig.ToArray();
        int refCross = 0;
        for (int i = 1; i < sigArr.Length; i++)
            if ((sigArr[i - 1] >= 0.0) != (sigArr[i] >= 0.0)) refCross++;
        Assert.True(refCross > 0);
        Assert.Equal(refCross, AudioEngineOps.ZeroCrossingCount(engine, auSig));

        AssertClose(RunFallback<double, double>(() => AudioEngineOps.SpectralFlatness(engine, auSpec)),
            AudioEngineOps.SpectralFlatness(engine, auSpec), 1e-9);
        AssertClose(RunFallback<double, Tensor<double>>(() => AudioEngineOps.Standardize(engine, auSig, 1e-6)),
            AudioEngineOps.Standardize(engine, auSig, 1e-6), 1e-9);
        AssertClose(RunFallback<double, double[]>(() => AudioEngineOps.SlidingCosineScores(engine, auQ, auR, 64, 8)),
            AudioEngineOps.SlidingCosineScores(engine, auQ, auR, 64, 8), 1e-9);

        var specArr = auSpec.ToArray();
        var refArg = new int[256];
        for (int i = 0; i < 256; i++)
        {
            double best = double.NegativeInfinity;
            for (int c = 0; c < 256; c++)
            {
                double v = specArr[i * 256 + c];
                if (v > best) { best = v; refArg[i] = c; }
            }
        }

        Assert.Equal(refArg, AudioEngineOps.RowFirstArgMax(engine, auSpec));

        // MaskVectorOps
        AssertClose(RunFallback<double, Tensor<double>>(() => MaskVectorOps.ReplicateFilter2D(mask, kernel)),
            MaskVectorOps.ReplicateFilter2D(mask, kernel), 1e-10);
        AssertClose(RunFallback<double, Tensor<double>>(() => MaskVectorOps.ReplicateMaxFilter2D(mask, 5)),
            MaskVectorOps.ReplicateMaxFilter2D(mask, 5));
        AssertClose(RunFallback<double, Tensor<double>>(() => MaskVectorOps.Disk<double>(512, 512, 256, 256, 200 * 200)),
            MaskVectorOps.Disk<double>(512, 512, 256, 256, 200 * 200));
        var vLerp = MaskVectorOps.Lerp(mA, mB, mW);
        Assert.Equal(mA.Length, vLerp.Length);
        for (int i = 0; i < mA.Length; i++)
            AssertClose((1.0 - mW[i]) * mA[i] + mW[i] * mB[i], vLerp[i], 1e-12);
    }
}
