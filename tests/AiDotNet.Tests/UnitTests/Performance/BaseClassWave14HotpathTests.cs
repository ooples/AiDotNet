using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Linq;
using AiDotNet.Audio.Classification;
using AiDotNet.Interfaces;
using AiDotNet.Preprocessing.DimensionalityReduction;
using AiDotNet.Preprocessing.FeatureSelection;
using AiDotNet.Preprocessing.FeatureSelection.Helpers;
using AiDotNet.Preprocessing.FeatureSelection.Wrapper;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNetTests.UnitTests.Performance;

public class BaseClassWave14HotpathTests
{
    private readonly ITestOutputHelper _output;

    public BaseClassWave14HotpathTests(ITestOutputHelper output)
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
        var data = MakeRandomDoubles(rows * cols, seed, min, max);
        var m = new Matrix<double>(rows, cols);
        data.CopyTo(m.AsWritableSpan());
        return m;
    }

    private static Matrix<float> MakeRandomMatrixFloat(int rows, int cols, int seed, float min = -5.0f, float max = 5.0f)
    {
        var data = MakeRandomFloats(rows * cols, seed, min, max);
        var m = new Matrix<float>(rows, cols);
        data.CopyTo(m.AsWritableSpan());
        return m;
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
                Assert.True(Math.Abs(e[i] - a[i]) <= tol, $"Index {i}: expected {e[i]}, got {a[i]} (diff={Math.Abs(e[i] - a[i])})");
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
                Assert.True(Math.Abs(e[i] - a[i]) <= tol, $"Index {i}: expected {e[i]}, got {a[i]} (diff={Math.Abs(e[i] - a[i])})");
            }
        }
    }

    private static void AssertEqualInt(Tensor<int> expected, Tensor<int> actual)
    {
        Assert.Equal(expected.Shape.ToArray(), actual.Shape.ToArray());
        Assert.Equal(expected.ToArray(), actual.ToArray());
    }

    [Fact]
    public void PopulationSearchOps_Parity_DoubleAndFloat()
    {
        // Double
        int n = 40, p = 12, m = 10;
        var matD = MakeRandomMatrixDouble(n, p, 11);
        for (int i = 0; i < n; i++) matD[i, 3] = 2.5; // constant column
        var targetD = new Vector<double>(MakeRandomDoubles(n, 12));

        var corrD = PopulationSearchOps.AbsTargetCorrelations(matD, targetD, -1.0);
        Assert.Equal(-1.0, corrD.GetFlat(3));
        Assert.InRange(corrD.GetFlat(0), 0.0, 1.0);

        var constTarget = new Vector<double>(Enumerable.Repeat(3.0, n).ToArray());
        var corrConst = PopulationSearchOps.AbsTargetCorrelations(matD, constTarget, -2.0);
        for (int j = 0; j < p; j++) Assert.Equal(-2.0, corrConst.GetFlat(j));

        var rng = new Random(13);
        var maskArr = new double[m * p];
        for (int i = 0; i < m; i++)
        {
            for (int j = 0; j < p; j++)
            {
                maskArr[i * p + j] = i == 2 ? 0.0 : (rng.NextDouble() > 0.5 ? 1.0 : 0.0);
            }
        }

        var maskD = new Tensor<double>(maskArr, new[] { m, p });
        var scoresD = new Tensor<double>(MakeRandomDoubles(p, 14, 0.0, 1.0), new[] { p });
        var fitD = PopulationSearchOps.SubsetFitness(maskD, scoresD, 4.0, 0.1, -9.0);
        Assert.Equal(-9.0, fitD.GetFlat(2));

        var posD = new Tensor<double>(MakeRandomDoubles(m * p, 15, 0.0, 1.0), new[] { m, p });
        var tFitD = PopulationSearchOps.ThresholdFitness(posD, scoresD, 4.0, 0.1);
        Assert.Equal(m, tFitD.Length);
        for (int i = 0; i < m; i++)
        {
            double tSum = 0.0;
            int tCnt = 0;
            for (int j = 0; j < p; j++)
            {
                if (posD.GetFlat(i * p + j) > 0.5)
                {
                    tSum += scoresD.GetFlat(j);
                    tCnt++;
                }
            }

            double tExp = tCnt > 0 ? tSum / tCnt - Math.Abs(tCnt - 4.0) * 0.1 : 0.0;
            Assert.Equal(tExp, tFitD.GetFlat(i), 12);
        }

        // Hand-computed: row 0 selects features 0 and 2 (mean 2, count 2) -> 2 - |2 - 4| * 0.1 = 1.8; row 1 selects nothing -> 0.
        var tPosSmall = new Tensor<double>(new[] { 0.6, 0.4, 0.9, 0.1, 0.5, 0.2 }, new[] { 2, 3 });
        var tScoresSmall = new Tensor<double>(new[] { 1.0, 2.0, 3.0 }, new[] { 3 });
        var tFitSmall = PopulationSearchOps.ThresholdFitness(tPosSmall, tScoresSmall, 4.0, 0.1);
        Assert.Equal(new[] { 2 }, tFitSmall.Shape.ToArray());
        Assert.Equal(1.8, tFitSmall.GetFlat(0), 12);
        Assert.Equal(0.0, tFitSmall.GetFlat(1));

        var affD = PopulationSearchOps.Affine(scoresD, 2.5, -1.0);
        for (int j = 0; j < p; j++) Assert.Equal(scoresD.GetFlat(j) * 2.5 - 1.0, affD.GetFlat(j), 12);

        var clampedD = PopulationSearchOps.Clamp01(affD);
        for (int j = 0; j < p; j++) Assert.InRange(clampedD.GetFlat(j), 0.0, 1.0);
        for (int j = 0; j < p; j++) Assert.Equal(Math.Min(1.0, Math.Max(0.0, affD.GetFlat(j))), clampedD.GetFlat(j));
        var clampSmall = PopulationSearchOps.Clamp01(new Tensor<double>(new[] { -0.5, 0.25, 1.5 }, new[] { 3 }));
        Assert.Equal(new[] { 0.0, 0.25, 1.0 }, clampSmall.ToArray());

        var xD = new Tensor<double>(MakeRandomDoubles(m * p, 16), new[] { m, p });
        var rowD = PopulationSearchOps.Row(xD, 4);
        for (int j = 0; j < p; j++) Assert.Equal(xD.GetFlat(4 * p + j), rowD.GetFlat(j));

        var rowsIdx = new[] { 7, 1, 1, 4 };
        var rowsD = PopulationSearchOps.Rows(xD, rowsIdx);
        for (int r = 0; r < rowsIdx.Length; r++)
            for (int j = 0; j < p; j++)
                Assert.Equal(xD.GetFlat(rowsIdx[r] * p + j), rowsD.GetFlat(r * p + j));

        var atD = PopulationSearchOps.At(scoresD, 5);
        Assert.Equal(scoresD.GetFlat(5), atD.GetFlat(0));

        var rMask = new Tensor<double>(new double[] { 0, 1, 0, 1, 0, 0, 1, 0, 0, 0 }, new[] { m });
        var valsD = new Tensor<double>(MakeRandomDoubles(m * p, 17), new[] { m, p });
        var repD = PopulationSearchOps.ReplaceRows(xD, rMask, valsD);
        Assert.Equal(xD.GetFlat(0), repD.GetFlat(0));
        Assert.Equal(valsD.GetFlat(1 * p + 2), repD.GetFlat(1 * p + 2));
        Assert.Equal(new[] { m, p }, repD.Shape.ToArray());
        for (int i = 0; i < m; i++)
        {
            var srcRows = rMask.GetFlat(i) != 0.0 ? valsD : xD;
            for (int j = 0; j < p; j++)
                Assert.Equal(srcRows.GetFlat(i * p + j), repD.GetFlat(i * p + j));
        }

        var scatterIdx = new[] { 8, 2, 5 };
        var scatterVals = new Tensor<double>(MakeRandomDoubles(3 * p, 18), new[] { 3, p });
        var scatD = PopulationSearchOps.ScatterRows(xD, scatterIdx, scatterVals);
        for (int j = 0; j < p; j++)
        {
            Assert.Equal(scatterVals.GetFlat(0 * p + j), scatD.GetFlat(8 * p + j));
            Assert.Equal(scatterVals.GetFlat(1 * p + j), scatD.GetFlat(2 * p + j));
            Assert.Equal(scatterVals.GetFlat(2 * p + j), scatD.GetFlat(5 * p + j));
            Assert.Equal(xD.GetFlat(0 * p + j), scatD.GetFlat(0 * p + j));
        }

        var scatAtVals = new Tensor<double>(new[] { 10.0, 20.0, 30.0 }, new[] { 3 });
        var scatAtD = PopulationSearchOps.ScatterAt(scoresD, new[] { 9, 0, 4 }, scatAtVals);
        Assert.Equal(10.0, scatAtD.GetFlat(9));
        Assert.Equal(20.0, scatAtD.GetFlat(0));
        Assert.Equal(30.0, scatAtD.GetFlat(4));
        Assert.Equal(scoresD.GetFlat(1), scatAtD.GetFlat(1));

        var scaleD = new Tensor<double>(MakeRandomDoubles(m, 19), new[] { m });
        var scaledRows = PopulationSearchOps.ScaleRows(xD, scaleD);
        Assert.Equal(xD.GetFlat(3 * p + 2) * scaleD.GetFlat(3), scaledRows.GetFlat(3 * p + 2), 12);

        var tieVec = new Tensor<double>(new[] { 1.0, 5.0, 3.0, 5.0, 1.0 }, new[] { 5 });
        Assert.Equal(1, PopulationSearchOps.ArgMax(tieVec));
        Assert.Equal(0, PopulationSearchOps.ArgMin(tieVec));

        Assert.True(PopulationSearchOps.Any(new Tensor<double>(new[] { 0.0, 1.0 }, new[] { 2 })));
        Assert.False(PopulationSearchOps.Any(new Tensor<double>(new[] { 0.0, 0.0 }, new[] { 2 })));
        Assert.True(PopulationSearchOps.Greater(new Tensor<double>(new[] { 2.0 }, new[] { 1 }), new Tensor<double>(new[] { 1.0 }, new[] { 1 })));

        var counts = new Tensor<int>(new[] { 2, 0, 8 }, new[] { 3 });
        var freq = PopulationSearchOps.Frequency<double>(counts, 10.0);
        Assert.Equal(0.2, freq.GetFlat(0), 12);
        Assert.Equal(0.0, freq.GetFlat(1), 12);
        Assert.Equal(0.8, freq.GetFlat(2), 12);

        var imask = PopulationSearchOps.IndexMask<double>(new[] { 3, 1, 3, 0 }, 5);
        Assert.Equal(new[] { 1.0, 1.0, 0.0, 1.0, 0.0 }, imask.ToArray());

        var gRows = new int[p];
        for (int j = 0; j < p; j++) gRows[j] = (j * 3) % m;
        var gathered = PopulationSearchOps.GatherPerColumn(xD, gRows);
        for (int j = 0; j < p; j++) Assert.Equal(xD.GetFlat(gRows[j] * p + j), gathered.GetFlat(j));

        // Compare against GradientTape (engine fallback) for float
        var matF = MakeRandomMatrixFloat(n, p, 21);
        var targetF = new Vector<float>(MakeRandomFloats(n, 22));
        var maskF = new Tensor<float>(maskArr.Select(v => (float)v).ToArray(), new[] { m, p });
        var scoresF = new Tensor<float>(MakeRandomFloats(p, 23, 0f, 1f), new[] { p });
        var xF = new Tensor<float>(MakeRandomFloats(m * p, 24), new[] { m, p });

        var fastCorrF = PopulationSearchOps.AbsTargetCorrelations(matF, targetF, -1f);
        var fastFitF = PopulationSearchOps.SubsetFitness(maskF, scoresF, 4.0, 0.1f, -9f);
        var fastGathF = PopulationSearchOps.GatherPerColumn(xF, gRows);
        Tensor<float> refCorrF, refFitF, refGathF;
        using (new GradientTape<float>())
        {
            refCorrF = PopulationSearchOps.AbsTargetCorrelations(matF, targetF, -1f);
            refFitF = PopulationSearchOps.SubsetFitness(maskF, scoresF, 4.0, 0.1f, -9f);
            refGathF = PopulationSearchOps.GatherPerColumn(xF, gRows);
        }

        AssertClose(refCorrF, fastCorrF, 1e-4f);
        AssertClose(refFitF, fastFitF, 1e-4f);
        AssertClose(refGathF, fastGathF, 0f);
        Assert.Equal(new[] { p }, fastGathF.Shape.ToArray());
        for (int j = 0; j < p; j++) Assert.Equal(xF.GetFlat(gRows[j] * p + j), fastGathF.GetFlat(j));

        // Cross-check fast path vs tape fallback
        Tensor<double> fastCorr, refCorr;
        Tensor<double> fastFit, refFit;
        Tensor<double> fastScat, refScat;
        Tensor<double> fastGath, refGath;
        fastCorr = PopulationSearchOps.AbsTargetCorrelations(matD, targetD, -1.0);
        fastFit = PopulationSearchOps.SubsetFitness(maskD, scoresD, 4.0, 0.1, -9.0);
        fastScat = PopulationSearchOps.ScatterRows(xD, scatterIdx, scatterVals);
        fastGath = PopulationSearchOps.GatherPerColumn(xD, gRows);
        using (new GradientTape<double>())
        {
            refCorr = PopulationSearchOps.AbsTargetCorrelations(matD, targetD, -1.0);
            refFit = PopulationSearchOps.SubsetFitness(maskD, scoresD, 4.0, 0.1, -9.0);
            refScat = PopulationSearchOps.ScatterRows(xD, scatterIdx, scatterVals);
            refGath = PopulationSearchOps.GatherPerColumn(xD, gRows);
        }

        AssertClose(refCorr, fastCorr, 1e-10);
        AssertClose(refFit, fastFit, 1e-10);
        AssertClose(refScat, fastScat, 1e-12);
        AssertClose(refGath, fastGath, 1e-12);
    }

    [Fact]
    public void DimensionalityReductionOps_Parity_DoubleAndFloat()
    {
        int n = 16, p = 8, k = 4;
        var aD = new Tensor<double>(MakeRandomDoubles(n * p, 31), new[] { n, p });
        var bD = new Tensor<double>(MakeRandomDoubles(n * p, 32), new[] { n, p });
        var sqD = new Tensor<double>(MakeRandomDoubles(n * n, 33, 0.0, 10.0), new[] { n, n });
        var symD = DimensionalityReductionOps.Symmetrize(sqD);
        var dcD = DimensionalityReductionOps.DoubleCenter(symD);
        var orthoD = DimensionalityReductionOps.OrthonormalizeColumns(aD);
        var normRowsD = DimensionalityReductionOps.NormalizeRows(aD);
        var normColsD = DimensionalityReductionOps.NormalizeColumns(aD);
        var softD = DimensionalityReductionOps.SoftThreshold(aD, 0.5);
        var alignD = DimensionalityReductionOps.AlignColumnSigns(aD);
        var startsD = new Tensor<double>(MakeRandomDoubles(4 * n, 34), new[] { 4, n });
        var matchD = DimensionalityReductionOps.MatchStartSigns(aD, startsD);
        var rowVal = new Tensor<double>(MakeRandomDoubles(p, 35), new[] { p });
        var withRowD = DimensionalityReductionOps.WithRow(aD, 5, rowVal);
        var colVal = new Tensor<double>(MakeRandomDoubles(n, 36), new[] { n });
        var withColD = DimensionalityReductionOps.WithColumn(aD, 3, colVal);
        var maskD = new Tensor<double>(new double[n], new[] { n });
        var markedD = DimensionalityReductionOps.MarkIndex(maskD, 7);
        double normVal = DimensionalityReductionOps.Norm(aD);
        double maxDiff = DimensionalityReductionOps.MaxAbsDifference(aD, bD);

        var nnD = DimensionalityReductionOps.NearestNeighbors(symD, k);
        var nbDiffD = DimensionalityReductionOps.NeighborhoodDifferences(aD, nnD);
        var nbRowsD = DimensionalityReductionOps.NeighborhoodRows(aD, nnD);
        var batchD = new Tensor<double>(MakeRandomDoubles(n * k * k, 37), new[] { n, k, k });
        var traceD = DimensionalityReductionOps.BatchTrace(batchD);
        var scatBlkD = DimensionalityReductionOps.ScatterAddBlocks(nnD, batchD, n);
        var scatVals = new Tensor<double>(MakeRandomDoubles(n * k, 38), new[] { n, k });
        var scatRowsD = DimensionalityReductionOps.ScatterRows(nnD, scatVals, n, -1.0);

        var snFast = DimensionalityReductionOps.StandardNormal<double>(new Random(42), 5, 6);
        var unifFast = DimensionalityReductionOps.Uniform<double>(new Random(42), 5, 6);
        var piFast = DimensionalityReductionOps.PowerIterationStarts<double>(new Random(42), 3, 7, 0.5);
        var spiFast = DimensionalityReductionOps.SeededPowerIterationStarts<double>(42, 3, 7, 0.5);

        using (new GradientTape<double>())
        {
            AssertClose(DimensionalityReductionOps.Symmetrize(sqD), symD, 1e-12);
            AssertClose(DimensionalityReductionOps.DoubleCenter(symD), dcD, 1e-10);
            AssertClose(DimensionalityReductionOps.OrthonormalizeColumns(aD), orthoD, 1e-10);
            AssertClose(DimensionalityReductionOps.NormalizeRows(aD), normRowsD, 1e-12);
            AssertClose(DimensionalityReductionOps.NormalizeColumns(aD), normColsD, 1e-12);
            AssertClose(DimensionalityReductionOps.SoftThreshold(aD, 0.5), softD, 1e-12);
            AssertClose(DimensionalityReductionOps.AlignColumnSigns(aD), alignD, 1e-12);
            AssertClose(DimensionalityReductionOps.MatchStartSigns(aD, startsD), matchD, 1e-12);
            AssertClose(DimensionalityReductionOps.WithRow(aD, 5, rowVal), withRowD, 1e-12);
            AssertClose(DimensionalityReductionOps.WithColumn(aD, 3, colVal), withColD, 1e-12);
            AssertClose(DimensionalityReductionOps.MarkIndex(maskD, 7), markedD, 1e-12);
            Assert.Equal(DimensionalityReductionOps.Norm(aD), normVal, 10);
            Assert.Equal(DimensionalityReductionOps.MaxAbsDifference(aD, bD), maxDiff, 12);
            AssertEqualInt(DimensionalityReductionOps.NearestNeighbors(symD, k), nnD);
            AssertClose(DimensionalityReductionOps.NeighborhoodDifferences(aD, nnD), nbDiffD, 1e-12);
            AssertClose(DimensionalityReductionOps.NeighborhoodRows(aD, nnD), nbRowsD, 1e-12);
            AssertClose(DimensionalityReductionOps.BatchTrace(batchD), traceD, 1e-12);
            AssertClose(DimensionalityReductionOps.ScatterAddBlocks(nnD, batchD, n), scatBlkD, 1e-11);
            AssertClose(DimensionalityReductionOps.ScatterRows(nnD, scatVals, n, -1.0), scatRowsD, 1e-12);
            AssertClose(DimensionalityReductionOps.StandardNormal<double>(new Random(42), 5, 6), snFast, 1e-12);
            AssertClose(DimensionalityReductionOps.Uniform<double>(new Random(42), 5, 6), unifFast, 1e-12);
            AssertClose(DimensionalityReductionOps.PowerIterationStarts<double>(new Random(42), 3, 7, 0.5), piFast, 1e-12);
            AssertClose(DimensionalityReductionOps.SeededPowerIterationStarts<double>(42, 3, 7, 0.5), spiFast, 1e-12);
        }

        // Batch orthonormalize with rank-deficient column (unitFallback true/false)
        var b3 = new Tensor<double>(MakeRandomDoubles(4 * 5 * 3, 39), new[] { 4, 5, 3 });
        var orthoEachF = DimensionalityReductionOps.OrthonormalizeColumnsEach(b3, false);
        var orthoEachT = DimensionalityReductionOps.OrthonormalizeColumnsEach(b3, true);
        using (new GradientTape<double>())
        {
            AssertClose(DimensionalityReductionOps.OrthonormalizeColumnsEach(b3, false), orthoEachF, 1e-10);
            AssertClose(DimensionalityReductionOps.OrthonormalizeColumnsEach(b3, true), orthoEachT, 1e-10);
        }

        // Rank-deficient fixture [1, 3, 2]: columns [1, 0, 0] and [2, 0, 0]. The second column has no residual after
        // projecting out the first, so unitFallback=false keeps the zero residual and unitFallback=true substitutes the
        // unit vector with the largest residual diagonal (e_1, the first of the tied e_1/e_2).
        var rankDef = new Tensor<double>(new[] { 1.0, 2.0, 0.0, 0.0, 0.0, 0.0 }, new[] { 1, 3, 2 });
        var rdF = DimensionalityReductionOps.OrthonormalizeColumnsEach(rankDef, false);
        var rdT = DimensionalityReductionOps.OrthonormalizeColumnsEach(rankDef, true);
        AssertClose(new Tensor<double>(new[] { 1.0, 0.0, 0.0, 0.0, 0.0, 0.0 }, new[] { 1, 3, 2 }), rdF, 1e-12);
        AssertClose(new Tensor<double>(new[] { 1.0, 0.0, 0.0, 1.0, 0.0, 0.0 }, new[] { 1, 3, 2 }), rdT, 1e-12);
        using (new GradientTape<double>())
        {
            AssertClose(DimensionalityReductionOps.OrthonormalizeColumnsEach(rankDef, false), rdF, 1e-12);
            AssertClose(DimensionalityReductionOps.OrthonormalizeColumnsEach(rankDef, true), rdT, 1e-12);
        }
    }

    [Fact]
    public void FeatureSelectionInformationOps_Parity_DoubleAndFloat()
    {
        int n = 60, p = 10, bins = 5;
        var xD = new Tensor<double>(MakeRandomDoubles(n * p, 51), new[] { n, p });
        for (int i = 0; i < n; i++) xD.SetFlat(i * p + 2, 1.5); // constant column

        var ew1 = FeatureSelectionInformationOps.EqualWidthBins(xD, bins);
        var ew2 = FeatureSelectionInformationOps.EqualWidthBinsExactRange(xD, bins);
        var ew3 = FeatureSelectionInformationOps.EqualWidthBinsPaddedWidth(xD, bins);
        var vD = new Tensor<double>(MakeRandomDoubles(n, 52), new[] { n });
        vD.SetFlat(5, vD.GetFlat(1)); // tie
        var rb = FeatureSelectionInformationOps.RankBins(vD, bins);

        var rng = new Random(53);
        var aArr = new int[n * p];
        var bArr = new int[n];
        for (int i = 0; i < aArr.Length; i++) aArr[i] = rng.Next(0, bins);
        for (int i = 0; i < bArr.Length; i++) bArr[i] = rng.Next(0, 3);
        var aInt = new Tensor<int>(aArr, new[] { n, p });
        var bInt = new Tensor<int>(bArr, new[] { n });
        var jc = FeatureSelectionInformationOps.JointCounts<double>(aInt, bins, bInt, 3);
        var mi = FeatureSelectionInformationOps.MutualInformation(jc, n);
        var miBits = FeatureSelectionInformationOps.MutualInformationBits<double>(aInt, bins, bInt, 3);
        var ce = FeatureSelectionInformationOps.ConditionalEntropy(jc, n);
        var cnt2d = new Tensor<double>(new[] { 10.0, 20.0, 0.0, 30.0, 15.0, 15.0, 15.0, 15.0 }, new[] { 2, 4 });
        var ent = FeatureSelectionInformationOps.Entropy(cnt2d, 60);
        var comb = FeatureSelectionInformationOps.Combine(bInt, aInt, bins);
        var yD = new Tensor<double>(MakeRandomDoubles(n, 54), new[] { n, 1 });
        var absCorr = FeatureSelectionInformationOps.AbsCorrelationWithTarget(xD, yD, -1.0);
        var labels = new Tensor<double>(new[] { 3.0, 1.0, 2.0, 1.0, 3.0, 3.0 }, new[] { 6 });
        var ci = FeatureSelectionInformationOps.ClassIndices(labels, out int cc);
        var bits = FeatureSelectionInformationOps.ToBits(mi);

        using (new GradientTape<double>())
        {
            AssertEqualInt(FeatureSelectionInformationOps.EqualWidthBins(xD, bins), ew1);
            AssertEqualInt(FeatureSelectionInformationOps.EqualWidthBinsExactRange(xD, bins), ew2);
            AssertEqualInt(FeatureSelectionInformationOps.EqualWidthBinsPaddedWidth(xD, bins), ew3);
            AssertEqualInt(FeatureSelectionInformationOps.RankBins(vD, bins), rb);
            AssertClose(FeatureSelectionInformationOps.JointCounts<double>(aInt, bins, bInt, 3), jc, 1e-12);
            AssertClose(FeatureSelectionInformationOps.MutualInformation(jc, n), mi, 1e-12);
            AssertClose(FeatureSelectionInformationOps.MutualInformationBits<double>(aInt, bins, bInt, 3), miBits, 1e-12);
            AssertClose(FeatureSelectionInformationOps.ConditionalEntropy(jc, n), ce, 1e-12);
            AssertClose(FeatureSelectionInformationOps.Entropy(cnt2d, 60), ent, 1e-12);
            AssertEqualInt(FeatureSelectionInformationOps.Combine(bInt, aInt, bins), comb);
            AssertClose(FeatureSelectionInformationOps.AbsCorrelationWithTarget(xD, yD, -1.0), absCorr, 1e-10);
            var refCi = FeatureSelectionInformationOps.ClassIndices(labels, out int refCc);
            Assert.Equal(refCc, cc);
            AssertEqualInt(refCi, ci);
            AssertClose(FeatureSelectionInformationOps.ToBits(mi), bits, 1e-12);
        }
    }

    [Fact]
    public void WrapperScoringOps_Parity_DoubleAndFloat()
    {
        int n = 50, p = 15;
        var matD = MakeRandomMatrixDouble(n, p, 61);
        for (int i = 0; i < n; i++) matD[i, 4] = 7.0; // constant column
        var targetD = new Vector<double>(MakeRandomDoubles(n, 62));
        var feats = new[] { 0, 2, 4, 7, 11 };

        var cols = WrapperScoringOps.Columns(matD, feats);
        var mpc = WrapperScoringOps.MeanAbsPairCorrelation(matD, feats);
        var mpcG = WrapperScoringOps.MeanAbsPairCorrelationWithDenominatorGuard(matD, feats);
        var yT = Tensor<double>.FromVector(targetD);
        var slopes = WrapperScoringOps.LeastSquaresSlopes(cols, yT, out var xMean, out double yMean);
        var pred = WrapperScoringOps.Predict(cols, slopes, xMean, yMean);
        var r2 = WrapperScoringOps.RSquared(yT, pred);
        var excl = WrapperScoringOps.ExcludeRows(cols, 10, 20);
        var rb = WrapperScoringOps.RowBlock(cols, 10, 10);
        var draws = MakeRandomDoubles(30, 63, 0.0, 1.0);
        var fromDraws = WrapperScoringOps.FromDraws<double>(draws);
        var strided = WrapperScoringOps.Strided(fromDraws, 3, 1);
        var aff = WrapperScoringOps.Affine(fromDraws, 2.0, -0.5);
        var dict = new Dictionary<int, double> { [1] = 0.5, [4] = 1.5, [9] = -0.2 };
        var sv1 = WrapperScoringOps.ScoresVector(12, -1.0, dict);
        var sv2 = WrapperScoringOps.ScoresVector(12, -1.0, new[] { 1, 4, 9 }, new Tensor<double>(new[] { 0.5, 1.5, -0.2 }, new[] { 3 }));
        var gath = WrapperScoringOps.Gather(fromDraws, new[] { 5, 2, 9, 2 });
        var mem = WrapperScoringOps.Membership<double>(new[] { 1, 3, 1, 5 }, 8);
        var subsets = new List<int[]> { new[] { 0, 2 }, new[] { 1, 2, 4 }, Array.Empty<int>(), new[] { 2, 5 } };
        var memRows = WrapperScoringOps.MembershipRows<double>(subsets, 6);
        var subScores = new Tensor<double>(new[] { 0.4, 0.8, 1.0, 0.2 }, new[] { 4 });
        var scoreSums = WrapperScoringOps.ScoreSums(subsets, subScores, 6);
        var pos = WrapperScoringOps.Positions(new[] { false, true, false, true, true, false });

        using (new GradientTape<double>())
        {
            AssertClose(WrapperScoringOps.Columns(matD, feats), cols, 1e-12);
            Assert.Equal(WrapperScoringOps.MeanAbsPairCorrelation(matD, feats), mpc, 10);
            Assert.Equal(WrapperScoringOps.MeanAbsPairCorrelationWithDenominatorGuard(matD, feats), mpcG, 10);
            AssertClose(WrapperScoringOps.Predict(cols, slopes, xMean, yMean), pred, 1e-10);
            Assert.Equal(WrapperScoringOps.RSquared(yT, pred), r2, 10);
            AssertClose(WrapperScoringOps.ExcludeRows(cols, 10, 20), excl, 1e-12);
            AssertClose(WrapperScoringOps.RowBlock(cols, 10, 10), rb, 1e-12);
            AssertClose(WrapperScoringOps.FromDraws<double>(draws), fromDraws, 1e-12);
            AssertClose(WrapperScoringOps.Strided(fromDraws, 3, 1), strided, 1e-12);
            AssertClose(WrapperScoringOps.Affine(fromDraws, 2.0, -0.5), aff, 1e-12);
            Assert.Equal(WrapperScoringOps.ScoresVector(12, -1.0, dict).ToArray(), sv1.ToArray());
            Assert.Equal(WrapperScoringOps.ScoresVector(12, -1.0, new[] { 1, 4, 9 }, new Tensor<double>(new[] { 0.5, 1.5, -0.2 }, new[] { 3 })).ToArray(), sv2.ToArray());
            AssertClose(WrapperScoringOps.Gather(fromDraws, new[] { 5, 2, 9, 2 }), gath, 1e-12);
            AssertClose(WrapperScoringOps.Membership<double>(new[] { 1, 3, 1, 5 }, 8), mem, 1e-12);
            AssertClose(WrapperScoringOps.MembershipRows<double>(subsets, 6), memRows, 1e-12);
            AssertClose(WrapperScoringOps.ScoreSums(subsets, subScores, 6), scoreSums, 1e-12);
            Assert.Equal(new[] { 1, 3, 4 }, pos);
        }
    }

    [Fact]
    public void AudioEventDetectionOps_Parity_DoubleAndFloat()
    {
        var engine = new CpuEngine();
        var logitsD = new Tensor<double>(MakeRandomDoubles(20, 71), new[] { 4, 5 });
        var sigScores = AudioEventDetectionOps.SigmoidScores(engine, logitsD, 25);
        Assert.Equal(25, sigScores.Length);
        for (int i = 0; i < 20; i++)
        {
            double expected = 1.0 / (1.0 + Math.Exp(-logitsD.GetFlat(i)));
            Assert.Equal(expected, sigScores[i], 12);
        }
        for (int i = 20; i < 25; i++) Assert.Equal(0.0, sigScores[i]);

        var head = AudioEventDetectionOps.HeadScores(engine, logitsD, 25);
        Assert.Equal(25, head.Length);
        for (int i = 0; i < 20; i++) Assert.Equal(logitsD.GetFlat(i), head[i]);
        for (int i = 20; i < 25; i++) Assert.Equal(0.0, head[i]);

        var audio = new Tensor<double>(MakeRandomDoubles(105, 72), new[] { 105 });
        var wins = AudioEventDetectionOps.SplitIntoWindows(engine, audio, 32, 20, 5.0);
        Assert.Equal(5, wins.Count);
        // Windows start at 0, 20, 40, 60; the 25-sample tail from 80 (> 5) becomes a fifth window padded with 7 zeros.
        for (int w = 0; w < 5; w++)
        {
            Assert.Equal(new[] { 32 }, wins[w].Shape.ToArray());
            int start = w * 20;
            for (int i = 0; i < 32; i++)
            {
                double exp = start + i < 105 ? audio.GetFlat(start + i) : 0.0;
                Assert.Equal(exp, wins[w].GetFlat(i));
            }
        }

        var arr = new[] { 0.1, 0.5, double.NaN, 0.8, 0.5, 0.2 };
        var idx1 = AudioEventDetectionOps.IndicesAtOrAbove(engine, arr, 6, 0.5);
        Assert.Equal(new[] { 1, 3, 4 }, idx1);
        var idx2 = AudioEventDetectionOps.IndicesAtOrAbove(engine, new Tensor<double>(arr, new[] { 6 }), 5, 0.5);
        Assert.Equal(new[] { 1, 3, 4 }, idx2);

        var values = new[] { 0.2, 0.9, 0.9, 0.1, 0.5, 0.5 };
        var segs = new[] { 0, 0, 0, 1, 1, 1 };
        Assert.Equal(new[] { 2, 5 }, AudioEventDetectionOps.ArgMaxPerSegment(engine, values, segs, 2, last: true));
        Assert.Equal(new[] { 1, 4 }, AudioEventDetectionOps.ArgMaxPerSegment(engine, values, segs, 2, last: false));

        var events = new List<AudioEvent<double>>
        {
            new() { EventType = "dog", StartTime = 0.0, EndTime = 1.0, Confidence = 0.7, PeakTime = 0.5 },
            new() { EventType = "dog", StartTime = 1.1, EndTime = 2.0, Confidence = 0.9, PeakTime = 1.5 },
            new() { EventType = "cat", StartTime = 0.5, EndTime = 1.5, Confidence = 0.8, PeakTime = 1.0 },
            new() { EventType = "dog", StartTime = 5.0, EndTime = 6.0, Confidence = 0.6, PeakTime = 5.5 },
        };
        var merged = AudioEventDetectionOps.MergeEvents(engine, events, 0.2, latestWinsTies: true);
        Assert.Equal(3, merged.Count);
        Assert.Equal("dog", merged[0].EventType);
        Assert.Equal(0.0, merged[0].StartTime);
        Assert.Equal(2.0, merged[0].EndTime);
        Assert.Equal(0.9, merged[0].Confidence);
        Assert.Equal(1.5, merged[0].PeakTime);
        Assert.Equal("cat", merged[1].EventType);
        Assert.Equal(0.5, merged[1].StartTime);
        Assert.Equal(1.0, merged[1].PeakTime);
        Assert.Equal("dog", merged[2].EventType);
        Assert.Equal(5.0, merged[2].StartTime);
        Assert.Equal(6.0, merged[2].EndTime);
        Assert.Equal(0.6, merged[2].Confidence);
        Assert.Equal(5.5, merged[2].PeakTime);

        var stats = AudioEventDetectionOps.ComputeEventStatistics(engine, events);
        Assert.Equal(3, stats["dog"].Count);
        Assert.Equal((0.7 + 0.9 + 0.6) / 3.0, stats["dog"].AverageConfidence, 12);
        Assert.Equal(0.9, stats["dog"].MaxConfidence);
        Assert.Equal(1, stats["cat"].Count);
    }

    [Fact]
    public void SparseRegressionOps_Parity_DoubleAndFloat()
    {
        int n = 40, p = 12;
        var xD = new Tensor<double>(MakeRandomDoubles(n * p, 81), new[] { n, p });
        var yD = new Tensor<double>(MakeRandomDoubles(n, 82), new[] { n, 1 });
        var groups = new[] { 0, 0, 0, 1, 1, 2, 2, 2, 2, 3, 3, 3 };

        var fast = SparseRegressionOps.SparseGroupElasticNet(xD, yD, groups, 0.05, 0.01, 0.02, 200, 1e-6);
        Tensor<double> expected;
        using (new GradientTape<double>())
        {
            expected = SparseRegressionOps.SparseGroupElasticNet(xD, yD, groups, 0.05, 0.01, 0.02, 200, 1e-6);
        }

        AssertClose(expected, fast, 1e-6);

        var xF = new Tensor<float>(MakeRandomFloats(n * p, 83), new[] { n, p });
        var yF = new Tensor<float>(MakeRandomFloats(n, 84), new[] { n, 1 });
        var fastF = SparseRegressionOps.SparseGroupElasticNet(xF, yF, groups, 0.05, 0.01, 0.02, 100, 1e-5);
        Tensor<float> expectedF;
        using (new GradientTape<float>())
        {
            expectedF = SparseRegressionOps.SparseGroupElasticNet(xF, yF, groups, 0.05, 0.01, 0.02, 100, 1e-5);
        }

        AssertClose(expectedF, fastF, 1e-3f);
    }

    [Fact]
    public void Benchmark_Wave14Hotpaths()
    {
        var engine = new CpuEngine();
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = engine;
        try
        {

        // 1. PopulationSearchOps
        var popMat = MakeRandomMatrixDouble(256, 128, 101);
        var popTarget = new Vector<double>(MakeRandomDoubles(256, 102));
        var popMask = new Tensor<double>(MakeRandomDoubles(64 * 128, 103, 0.0, 1.0).Select(v => v > 0.5 ? 1.0 : 0.0).ToArray(), new[] { 64, 128 });
        var popScores = new Tensor<double>(MakeRandomDoubles(128, 104, 0.0, 1.0), new[] { 128 });
        var popX = new Tensor<double>(MakeRandomDoubles(64 * 128, 105), new[] { 64, 128 });
        var popRows = Enumerable.Range(0, 32).Select(i => i * 2).ToArray();
        var popVals = new Tensor<double>(MakeRandomDoubles(32 * 128, 106), new[] { 32, 128 });
        var popGatherRows = Enumerable.Range(0, 128).Select(i => (i * 7) % 64).ToArray();

        // 2. DimensionalityReductionOps
        var drSq = new Tensor<double>(MakeRandomDoubles(128 * 128, 201, 0.0, 10.0), new[] { 128, 128 });
        var drMat = new Tensor<double>(MakeRandomDoubles(128 * 32, 202), new[] { 128, 32 });
        var drNb = new Tensor<int>(Enumerable.Range(0, 128 * 16).Select(i => (i * 13) % 128).ToArray(), new[] { 128, 16 });
        var drBatch = new Tensor<double>(MakeRandomDoubles(128 * 16 * 16, 203), new[] { 128, 16, 16 });

        // 3. FeatureSelectionInformationOps
        var fsX = new Tensor<double>(MakeRandomDoubles(512 * 64, 301), new[] { 512, 64 });
        var fsA = new Tensor<int>(MakeRandomDoubles(512 * 64, 302, 0.0, 8.0).Select(v => Math.Min(7, (int)v)).ToArray(), new[] { 512, 64 });
        var fsB = new Tensor<int>(MakeRandomDoubles(512, 303, 0.0, 4.0).Select(v => Math.Min(3, (int)v)).ToArray(), new[] { 512 });

        // 4. WrapperScoringOps
        var wsMat = MakeRandomMatrixDouble(256, 64, 401);
        var wsFeats = Enumerable.Range(0, 32).ToArray();
        var wsSubsets = Enumerable.Range(0, 64).Select(s => Enumerable.Range(0, 10).Select(j => (s * 3 + j * 5) % 64).ToArray()).ToList();
        var wsSubScores = new Tensor<double>(MakeRandomDoubles(64, 402, 0.0, 1.0), new[] { 64 });

        // 5. AudioEventDetectionOps
        var audAudio = new Tensor<double>(MakeRandomDoubles(160000, 501), new[] { 160000 });
        var audScores = MakeRandomDoubles(20000, 502, 0.0, 1.0);
        var audSegs = Enumerable.Range(0, 20000).Select(i => i / 50).ToArray();

        // 6. SparseRegressionOps
        var srX = new Tensor<double>(MakeRandomDoubles(128 * 48, 601), new[] { 128, 48 });
        var srY = new Tensor<double>(MakeRandomDoubles(128, 602), new[] { 128, 1 });
        var srGroups = Enumerable.Range(0, 48).Select(i => i / 6).ToArray();

        var benchmarks = new (string Name, Action Work)[]
        {
            ("Pop.AbsTargetCorrelations (256x128)", () => PopulationSearchOps.AbsTargetCorrelations(popMat, popTarget, 0.0)),
            ("Pop.SubsetFitness (64x128)", () => PopulationSearchOps.SubsetFitness(popMask, popScores, 20.0, 0.05, 0.0)),
            ("Pop.ScatterRows (32 into 64x128)", () => PopulationSearchOps.ScatterRows(popX, popRows, popVals)),
            ("Pop.GatherPerColumn (64x128)", () => PopulationSearchOps.GatherPerColumn(popX, popGatherRows)),
            ("DR.DoubleCenter (128x128)", () => DimensionalityReductionOps.DoubleCenter(drSq)),
            ("DR.OrthonormalizeColumns (128x32)", () => DimensionalityReductionOps.OrthonormalizeColumns(drMat)),
            ("DR.StandardNormal (128x32)", () => DimensionalityReductionOps.StandardNormal<double>(new Random(42), 128, 32)),
            ("DR.NearestNeighbors (128x128, k=16)", () => DimensionalityReductionOps.NearestNeighbors(drSq, 16)),
            ("DR.BatchTrace (128x16x16)", () => DimensionalityReductionOps.BatchTrace(drBatch)),
            ("DR.ScatterAddBlocks (128x16x16)", () => DimensionalityReductionOps.ScatterAddBlocks(drNb, drBatch, 128)),
            ("FSI.EqualWidthBins (512x64, b=10)", () => FeatureSelectionInformationOps.EqualWidthBins(fsX, 10)),
            ("FSI.JointCounts (512x64, 8x4)", () => FeatureSelectionInformationOps.JointCounts<double>(fsA, 8, fsB, 4)),
            ("FSI.MutualInformationBits (512x64)", () => FeatureSelectionInformationOps.MutualInformationBits<double>(fsA, 8, fsB, 4)),
            ("WS.MeanAbsPairCorrelation (256x32)", () => WrapperScoringOps.MeanAbsPairCorrelation(wsMat, wsFeats)),
            ("WS.ScoreSums (64 subsets, p=64)", () => WrapperScoringOps.ScoreSums(wsSubsets, wsSubScores, 64)),
            ("WS.MembershipRows (64 subsets, p=64)", () => WrapperScoringOps.MembershipRows<double>(wsSubsets, 64)),
            ("Aud.SplitIntoWindows (160k, 4000/1600)", () => AudioEventDetectionOps.SplitIntoWindows(engine, audAudio, 4000, 1600, 400)),
            ("Aud.ArgMaxPerSegment (20k, 400 segs)", () => AudioEventDetectionOps.ArgMaxPerSegment(engine, audScores, audSegs, 400, true)),
            ("Aud.IndicesAtOrAbove (20k)", () => AudioEventDetectionOps.IndicesAtOrAbove(engine, audScores, 20000, 0.5)),
            ("SR.SparseGroupElasticNet (128x48, 200)", () => SparseRegressionOps.SparseGroupElasticNet(srX, srY, srGroups, 0.05, 0.01, 0.02, 200, 1e-6)),
        };

        foreach (var (name, work) in benchmarks)
        {
            var (ms, bytes) = Measure(work);
            _output.WriteLine($"BENCH|{name}|{ms:F4}|{bytes}");
        }

        // Untimed validation of the benchmarked outputs.
        // ScatterRows: rows 0, 2, ..., 62 take popVals rows 0..31; odd rows keep popX.
        var popScat = PopulationSearchOps.ScatterRows(popX, popRows, popVals);
        Assert.Equal(new[] { 64, 128 }, popScat.Shape.ToArray());
        for (int r = 0; r < 64; r++)
        {
            for (int j = 0; j < 128; j++)
            {
                double exp = r % 2 == 0 ? popVals.GetFlat((r / 2) * 128 + j) : popX.GetFlat(r * 128 + j);
                Assert.Equal(exp, popScat.GetFlat(r * 128 + j));
            }
        }

        // GatherPerColumn: column j reads row popGatherRows[j].
        var popGath = PopulationSearchOps.GatherPerColumn(popX, popGatherRows);
        Assert.Equal(128, popGath.Length);
        for (int j = 0; j < 128; j++) Assert.Equal(popX.GetFlat(popGatherRows[j] * 128 + j), popGath.GetFlat(j));

        // SparseGroupElasticNet: no closed-form reference, so compare with the tape-forced engine-composed fallback.
        var srFast = SparseRegressionOps.SparseGroupElasticNet(srX, srY, srGroups, 0.05, 0.01, 0.02, 200, 1e-6);
        Tensor<double> srRef;
        using (new GradientTape<double>())
        {
            srRef = SparseRegressionOps.SparseGroupElasticNet(srX, srY, srGroups, 0.05, 0.01, 0.02, 200, 1e-6);
        }

        Assert.Equal(48, srFast.Length);
        for (int j = 0; j < 48; j++) Assert.False(double.IsNaN(srFast.GetFlat(j)) || double.IsInfinity(srFast.GetFlat(j)), $"SGEN coefficient {j} is not finite");
        AssertClose(srRef, srFast, 1e-6);
        }
        finally
        {
            AiDotNetEngine.Current = previous;
        }
    }
}
