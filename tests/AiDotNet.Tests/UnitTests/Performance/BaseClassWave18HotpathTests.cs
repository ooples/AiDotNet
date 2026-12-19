// These measure per-call allocations with GC.GetAllocatedBytesForCurrentThread, which .NET Framework 4.7.1 lacks.
#if NETCOREAPP3_0_OR_GREATER
using System;
using System.Collections.Generic;
using System.Diagnostics;
using AiDotNet.ActivationFunctions;
using AiDotNet.ComputerVision.Segmentation.Common;
using AiDotNet.Deployment.Optimization.Quantization.Strategies;
using AiDotNet.Helpers;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Preprocessing.FeatureSelection;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNetTests.UnitTests.Performance;

public class BaseClassWave18HotpathTests
{
    private readonly ITestOutputHelper _output;

    public BaseClassWave18HotpathTests(ITestOutputHelper output)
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

    private static Matrix<double> MakeMatrixD(int rows, int cols, int seed, double min = -5.0, double max = 5.0)
    {
        var m = new Matrix<double>(rows, cols);
        MakeRandomDoubles(rows * cols, seed, min, max).AsSpan().CopyTo(m.AsWritableSpan());
        return m;
    }

    private static Matrix<float> MakeMatrixF(int rows, int cols, int seed, float min = -5.0f, float max = 5.0f)
    {
        var m = new Matrix<float>(rows, cols);
        MakeRandomFloats(rows * cols, seed, min, max).AsSpan().CopyTo(m.AsWritableSpan());
        return m;
    }

    private static Matrix<double> MakeSkewD(int n, int seed, double scale = 0.25)
    {
        var rng = new Random(seed);
        var m = new Matrix<double>(n, n);
        for (int i = 0; i < n; i++)
        {
            for (int j = i + 1; j < n; j++)
            {
                double v = (rng.NextDouble() * 2.0 - 1.0) * scale;
                m[i, j] = v;
                m[j, i] = -v;
            }
        }

        return m;
    }

    private static void AssertClose(ReadOnlySpan<double> expected, ReadOnlySpan<double> actual, double tol)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
        {
            double diff = Math.Abs(expected[i] - actual[i]);
            if (double.IsNaN(expected[i]) && double.IsNaN(actual[i]))
            {
                continue;
            }

            if (double.IsNaN(diff) || diff > tol)
            {
                Assert.Fail($"Mismatch at index {i}: expected {expected[i]:G17}, actual {actual[i]:G17}, diff {diff:G17} > tol {tol:G17}");
            }
        }
    }

    private static void AssertClose(ReadOnlySpan<float> expected, ReadOnlySpan<float> actual, float tol)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
        {
            float diff = Math.Abs(expected[i] - actual[i]);
            if (float.IsNaN(expected[i]) && float.IsNaN(actual[i]))
            {
                continue;
            }

            if (float.IsNaN(diff) || diff > tol)
            {
                Assert.Fail($"Mismatch at index {i}: expected {expected[i]:G9}, actual {actual[i]:G9}, diff {diff:G9} > tol {tol:G9}");
            }
        }
    }

    private static void AssertEqualInt(ReadOnlySpan<int> expected, ReadOnlySpan<int> actual)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
        {
            if (expected[i] != actual[i])
            {
                Assert.Fail($"Int mismatch at index {i}: expected {expected[i]}, actual {actual[i]}");
            }
        }
    }

    [Fact]
    public void MatrixHelper_DirectCpu_MatchesFallback()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            var mD = MakeMatrixD(18, 22, 101);
            Vector<double> diagRef;
            using (new GradientTape<double>())
            {
                diagRef = MatrixHelper<double>.ExtractDiagonal(mD);
            }
            AssertClose(diagRef.AsSpan(), MatrixHelper<double>.ExtractDiagonal(mD).AsSpan(), 0.0);

            var v1D = new Vector<double>(MakeRandomDoubles(16, 102));
            var v2D = new Vector<double>(MakeRandomDoubles(20, 103));
            Matrix<double> outerRef;
            using (new GradientTape<double>())
            {
                outerRef = MatrixHelper<double>.OuterProduct(v1D, v2D);
            }
            AssertClose(outerRef.AsSpan(), MatrixHelper<double>.OuterProduct(v1D, v2D).AsSpan(), 1e-14);

            var valsD = MakeRandomDoubles(32, 104);
            double hypRef;
            using (new GradientTape<double>())
            {
                hypRef = MatrixHelper<double>.Hypotenuse(valsD);
            }
            Assert.True(Math.Abs(hypRef - MatrixHelper<double>.Hypotenuse(valsD)) <= 1e-12);

            var hess = MakeMatrixD(12, 12, 105);
            for (int r = 2; r < 12; r++)
            {
                for (int c = 0; c < r - 1; c++)
                {
                    hess[r, c] = 0.0;
                }
            }
            Assert.True(MatrixHelper<double>.IsUpperHessenberg(hess, 1e-12));
            hess[10, 3] = 1e-6;
            Assert.False(MatrixHelper<double>.IsUpperHessenberg(hess, 1e-12));

            var sqD = MakeMatrixD(14, 14, 106);
            Matrix<double> qRef;
            using (new GradientTape<double>())
            {
                qRef = MatrixHelper<double>.OrthogonalizeColumns(sqD);
            }
            AssertClose(qRef.AsSpan(), MatrixHelper<double>.OrthogonalizeColumns(sqD).AsSpan(), 1e-11);

            var gRef = sqD.Clone();
            var gFast = sqD.Clone();
            using (new GradientTape<double>())
            {
                MatrixHelper<double>.ApplyGivensRotation(gRef, 0.6, 0.8, 2, 7, 1, 13);
            }
            MatrixHelper<double>.ApplyGivensRotation(gFast, 0.6, 0.8, 2, 7, 1, 13);
            AssertClose(gRef.AsSpan(), gFast.AsSpan(), 1e-14);

            var xVec = new Vector<double>(MakeRandomDoubles(11, 107));
            Vector<double> hRef;
            using (new GradientTape<double>())
            {
                hRef = MatrixHelper<double>.CreateHouseholderVector(xVec);
            }
            var hFast = MatrixHelper<double>.CreateHouseholderVector(xVec);
            AssertClose(hRef.AsSpan(), hFast.AsSpan(), 1e-13);

            var hhRef = sqD.Clone();
            var hhFast = sqD.Clone();
            using (new GradientTape<double>())
            {
                MatrixHelper<double>.ApplyHouseholderTransformation(hhRef, hRef, 2);
            }
            MatrixHelper<double>.ApplyHouseholderTransformation(hhFast, hFast, 2);
            AssertClose(hhRef.AsSpan(), hhFast.AsSpan(), 1e-12);

            var redRef = sqD.Clone();
            var redFast = sqD.Clone();
            using (new GradientTape<double>())
            {
                redRef = MatrixHelper<double>.ReduceToHessenbergFormat(redRef);
            }
            redFast = MatrixHelper<double>.ReduceToHessenbergFormat(redFast);
            AssertClose(redRef.AsSpan(), redFast.AsSpan(), 1e-11);
            Assert.True(MatrixHelper<double>.IsUpperHessenberg(redFast, 1e-11));

            // Symmetric positive-definite matrix for deterministic PowerIteration
            var spd = new Matrix<double>(10, 10);
            for (int i = 0; i < 10; i++)
            {
                for (int j = 0; j < 10; j++)
                {
                    spd[i, j] = (i == j ? 15.0 : 0.0) + 0.1 * (i + j + 1);
                }
            }
            (double evRef, Vector<double> vecRef) pRef;
            using (new GradientTape<double>())
            {
                pRef = MatrixHelper<double>.PowerIteration(spd, 50, 1e-10);
            }
            var pFast = MatrixHelper<double>.PowerIteration(spd, 50, 1e-10);
            Assert.True(Math.Abs(pRef.evRef - pFast.Item1) <= 1e-9);
            AssertClose(pRef.vecRef.AsSpan(), pFast.Item2.AsSpan(), 1e-9);

            double sn = MatrixHelper<double>.SpectralNorm(spd);
            Assert.True(Math.Abs(sn - pRef.evRef) <= 1e-5, $"SpectralNorm {sn} vs {pRef.evRef}");

            // TridiagonalSolve
            int tn = 24;
            var sub = new Vector<double>(MakeRandomDoubles(tn, 108, -0.5, 0.5));
            var diag = new Vector<double>(MakeRandomDoubles(tn, 109, 4.0, 8.0));
            var sup = new Vector<double>(MakeRandomDoubles(tn, 110, -0.5, 0.5));
            var rhs = new Vector<double>(MakeRandomDoubles(tn, 111));
            var solRef = new Vector<double>(tn);
            var solFast = new Vector<double>(tn);
            using (new GradientTape<double>())
            {
                MatrixHelper<double>.TridiagonalSolve(sub, diag, sup, solRef, rhs);
            }
            MatrixHelper<double>.TridiagonalSolve(sub, diag, sup, solFast, rhs);
            AssertClose(solRef.AsSpan(), solFast.AsSpan(), 1e-13);

            // BandDiagonalMultiply
            var band = MakeMatrixD(tn, 5, 112);
            var bRef = new Vector<double>(tn);
            var bFast = new Vector<double>(tn);
            using (new GradientTape<double>())
            {
                MatrixHelper<double>.BandDiagonalMultiply(2, 2, band, bRef, rhs);
            }
            MatrixHelper<double>.BandDiagonalMultiply(2, 2, band, bFast, rhs);
            AssertClose(bRef.AsSpan(), bFast.AsSpan(), 1e-13);

            // Float parity check
            var mF = MakeMatrixF(12, 12, 113);
            Vector<float> dFRef;
            using (new GradientTape<float>())
            {
                dFRef = MatrixHelper<float>.ExtractDiagonal(mF);
            }
            AssertClose(dFRef.AsSpan(), MatrixHelper<float>.ExtractDiagonal(mF).AsSpan(), 0f);

            var bandF = MakeMatrixF(16, 5, 114);
            var rhsF = new Vector<float>(MakeRandomFloats(16, 115));
            var bfRef = new Vector<float>(16);
            var bfFast = new Vector<float>(16);
            using (new GradientTape<float>())
            {
                MatrixHelper<float>.BandDiagonalMultiply(1, 3, bandF, bfRef, rhsF);
            }
            MatrixHelper<float>.BandDiagonalMultiply(1, 3, bandF, bfFast, rhsF);
            AssertClose(bfRef.AsSpan(), bfFast.AsSpan(), 1e-4f);

            // Small determinant
            var detMat = MakeMatrixD(6, 6, 116);
            double detRef;
            using (new GradientTape<double>())
            {
                detRef = MatrixHelper<double>.CalculateDeterminantRecursive(detMat);
            }
            double detFast = MatrixHelper<double>.CalculateDeterminantRecursive(detMat);
            Assert.True(Math.Abs(detRef - detFast) <= 1e-9, $"detRef={detRef}, detFast={detFast}");
        }
        finally
        {
            AiDotNetEngine.Current = previous;
        }
    }

    [Fact]
    public void TransformQuantizationHelper_DirectCpu_MatchesFallback()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            int n = 12;
            var mat = MakeMatrixD(n, n, 201, -0.5, 0.5);
            for (int i = 0; i < n; i++) mat[i, i] += 3.0;

            Matrix<double>? invRef;
            using (new GradientTape<double>())
            {
                invRef = TransformQuantizationHelper.InvertMatrix(mat);
            }
            var invFast = TransformQuantizationHelper.InvertMatrix(mat);
            Assert.NotNull(invRef);
            Assert.NotNull(invFast);
            AssertClose(invRef.AsSpan(), invFast.AsSpan(), 1e-12);

            var skew = MakeSkewD(n, 202, 0.3);
            Matrix<double>? rotRef;
            using (new GradientTape<double>())
            {
                rotRef = TransformQuantizationHelper.CayleyToRotation(skew);
            }
            var rotFast = TransformQuantizationHelper.CayleyToRotation(skew);
            Assert.NotNull(rotRef);
            Assert.NotNull(rotFast);
            AssertClose(rotRef.AsSpan(), rotFast.AsSpan(), 1e-12);

            double[] skewFlat = skew.AsSpan().ToArray();
            double[]? cayRef;
            using (new GradientTape<double>())
            {
                cayRef = TransformQuantizationHelper.Cayley(skewFlat, n);
            }
            var cayFast = TransformQuantizationHelper.Cayley(skewFlat, n);
            Assert.NotNull(cayRef);
            Assert.NotNull(cayFast);
            AssertClose(cayRef, cayFast, 1e-12);

            // ToDoubles / ToPaddedRows / FromPadded
            var vf = new Vector<float>(MakeRandomFloats(37, 203));
            double[] tdRef;
            double[] padRef;
            Vector<float> fpRef;
            int rcRef;
            using (new GradientTape<double>())
            using (new GradientTape<float>())
            {
                tdRef = TransformQuantizationHelper.ToDoubles(vf);
                padRef = TransformQuantizationHelper.ToPaddedRows(vf, 16, out rcRef);
                fpRef = TransformQuantizationHelper.FromPadded<float>(padRef, 37);
            }
            AssertClose(tdRef, TransformQuantizationHelper.ToDoubles(vf), 0.0);
            var padFast = TransformQuantizationHelper.ToPaddedRows(vf, 16, out int rcFast);
            Assert.Equal(rcRef, rcFast);
            AssertClose(padRef, padFast, 0.0);
            AssertClose(fpRef.AsSpan(), TransformQuantizationHelper.FromPadded<float>(padFast, 37).AsSpan(), 0f);

            // TransformQuantize / TransformQuantizeError / FlatnessSurrogate
            int rowCount = 40;
            int blk = 16;
            var rows = MakeRandomDoubles(rowCount * blk, 204);
            var h = TransformQuantizationHelper.OrthonormalHadamardMatrix(blk);
            var transform = new BlockTransform(h, h, blk);
            var clipGrid = new[] { 0.7, 0.85, 1.0 };

            double[] qOutRef;
            double msRef;
            double qErrRef;
            var gradRef = new double[blk * blk];
            double surRef;
            using (new GradientTape<double>())
            {
                qOutRef = TransformQuantizationHelper.TransformQuantize(rows, rowCount, blk, transform, 4, clipGrid, out msRef);
                qErrRef = TransformQuantizationHelper.TransformQuantizeError(rows, rowCount, blk, transform, 4, clipGrid);
                surRef = TransformQuantizationHelper.FlatnessSurrogate(rows, rowCount, blk, transform, gradRef);
            }
            var qOutFast = TransformQuantizationHelper.TransformQuantize(rows, rowCount, blk, transform, 4, clipGrid, out double msFast);
            var qErrFast = TransformQuantizationHelper.TransformQuantizeError(rows, rowCount, blk, transform, 4, clipGrid);
            var gradFast = new double[blk * blk];
            var surFast = TransformQuantizationHelper.FlatnessSurrogate(rows, rowCount, blk, transform, gradFast);

            AssertClose(qOutRef, qOutFast, 1e-11);
            Assert.True(Math.Abs(msRef - msFast) <= 1e-12);
            Assert.True(Math.Abs(qErrRef - qErrFast) <= 1e-10);
            Assert.True(Math.Abs(surRef - surFast) <= 1e-9, $"surRef={surRef}, surFast={surFast}");
            AssertClose(gradRef, gradFast, 1e-9);

            // KlTop (including exact ties)
            var tLogits = MakeRandomDoubles(256, 205);
            var sLogits = MakeRandomDoubles(256, 206);
            tLogits[10] = 4.5;
            tLogits[50] = 4.5;
            tLogits[100] = 4.5;
            double klRef;
            using (new GradientTape<double>())
            {
                klRef = TransformQuantizationHelper.KlTop(tLogits, sLogits, 16);
            }
            double klFast = TransformQuantizationHelper.KlTop(tLogits, sLogits, 16);
            Assert.True(Math.Abs(klRef - klFast) <= 1e-12, $"klRef={klRef}, klFast={klFast}");
        }
        finally
        {
            AiDotNetEngine.Current = previous;
        }
    }

    [Fact]
    public void TransformQuantizationHelper_NonFiniteAndSubnormal_MatchFallback()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            // NaN input is rejected (null) on both inversion paths, and by Cayley which inverts I + A.
            var nanMatrix = new[] { 1.0, double.NaN, 0.0, 1.0 };
            double[]? invRef;
            double[]? cayRef;
            using (new GradientTape<double>())
            {
                invRef = TransformQuantizationHelper.Invert(nanMatrix, 2);
                cayRef = TransformQuantizationHelper.Cayley(new[] { 0.0, double.NaN, 0.0, 0.0 }, 2);
            }

            Assert.Null(invRef);
            Assert.Null(TransformQuantizationHelper.Invert(nanMatrix, 2));
            Assert.Null(cayRef);
            Assert.Null(TransformQuantizationHelper.Cayley(new[] { 0.0, double.NaN, 0.0, 0.0 }, 2));

            // A subnormal row: its reciprocal magnitude overflows, so only division keeps the zero lane finite.
            var identity = TransformQuantizationHelper.IdentityFlat(2);
            var transform = new BlockTransform(identity, identity, 2);
            var rows = new[] { 1e-310, 0.0, 0.5, -0.25 };
            var clipGrid = new[] { 0.85, 1.0 };
            double[] qRef;
            double msRef;
            double errRef;
            var gradRef = new double[4];
            double surRef;
            using (new GradientTape<double>())
            {
                qRef = TransformQuantizationHelper.TransformQuantize(rows, 2, 2, transform, 4, clipGrid, out msRef);
                errRef = TransformQuantizationHelper.TransformQuantizeError(rows, 2, 2, transform, 4, clipGrid);
                surRef = TransformQuantizationHelper.FlatnessSurrogate(rows, 2, 2, transform, gradRef);
            }

            var qFast = TransformQuantizationHelper.TransformQuantize(rows, 2, 2, transform, 4, clipGrid, out double msFast);
            double errFast = TransformQuantizationHelper.TransformQuantizeError(rows, 2, 2, transform, 4, clipGrid);
            var gradFast = new double[4];
            double surFast = TransformQuantizationHelper.FlatnessSurrogate(rows, 2, 2, transform, gradFast);
            foreach (double v in qFast) Assert.False(double.IsNaN(v) || double.IsInfinity(v), $"non-finite {v}");
            foreach (double v in gradFast) Assert.False(double.IsNaN(v) || double.IsInfinity(v), $"non-finite {v}");
            Assert.False(double.IsNaN(surFast));
            AssertClose(qRef, qFast, 0.0);
            AssertClose(new[] { msRef, errRef }, new[] { msFast, errFast }, 0.0);
            AssertClose(new[] { surRef }, new[] { surFast }, 1e-9);
            AssertClose(gradRef, gradFast, 1e-9);

            // NaN teacher logits sort last (CompareTo order) on both top-k paths.
            double klRef;
            using (new GradientTape<double>())
            {
                klRef = TransformQuantizationHelper.KlTop(new[] { double.NaN, 2.0, 1.0 }, new[] { 0.0, 2.0, 1.0 }, 2);
            }

            double klFast = TransformQuantizationHelper.KlTop(new[] { double.NaN, 2.0, 1.0 }, new[] { 0.0, 2.0, 1.0 }, 2);
            Assert.Equal(0.0, klRef);
            Assert.Equal(klRef, klFast);
        }
        finally
        {
            AiDotNetEngine.Current = previous;
        }
    }

    [Fact]
    public void FeatureScoringTensorOps_DirectCpu_MatchesFallback()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            int n = 48, p = 14, m = 20;
            var xD = new Tensor<double>(MakeRandomDoubles(n * p, 301), new[] { n, p });
            var yD = new Tensor<double>(MakeRandomDoubles(n, 302), new[] { n });
            var aD = new Tensor<double>(MakeRandomDoubles(m * p, 303), new[] { m, p });
            var pwD = new Tensor<double>(MakeRandomDoubles(m * n, 304, -1.0, 1.0), new[] { m, n });
            var wD = new Tensor<double>(MakeRandomDoubles(n, 305), new[] { n });
            var nbr = MakeRandomInts(m, 306, 0, n);
            var codes = new Tensor<int>(MakeRandomInts(n * p, 307, 0, 5), new[] { n, p });
            var counts = new Tensor<double>(MakeRandomDoubles(p * 6, 308, 0.0, 20.0), new[] { p, 6 });
            var joint = new Tensor<double>(MakeRandomDoubles(p * 4 * 3, 309, 0.0, 10.0), new[] { p, 4, 3 });
            var zD = new Tensor<double>(MakeRandomDoubles(120, 310), new[] { 120 });

            // Include a constant column in xD
            for (int r = 0; r < n; r++) xD[r, 3] = 2.5;

            Tensor<double> rsRef, pwdRef, sdRef, sdbRef, sd2Ref, ndRef, wrsRef, ohRef, entRef, miRef, corRef, cssdRef, cstdRef, stRef, stdRef, stdsRef, cenRef, mcpRef, scadRef, dcdRef, dcovRef, xvarRef;
            Tensor<int> ewbRef;
            double ssdRef, yvarRef;
            using (new GradientTape<double>())
            {
                rsRef = FeatureScoringTensorOps.RangeScaled(xD);
                pwdRef = FeatureScoringTensorOps.PairWeightedDifference(aD, xD, pwD);
                sdRef = FeatureScoringTensorOps.SquaredDistances(aD);
                sdbRef = FeatureScoringTensorOps.SquaredDistancesBetween(aD, xD);
                sd2Ref = FeatureScoringTensorOps.SquaredDistances(aD, xD);
                ndRef = FeatureScoringTensorOps.NeighbourDifference(aD, xD, nbr);
                wrsRef = FeatureScoringTensorOps.WeightedRowSum(wD, xD);
                ewbRef = FeatureScoringTensorOps.EqualWidthBins(xD, 5);
                ohRef = FeatureScoringTensorOps.OneHot<double>(codes, 5);
                entRef = FeatureScoringTensorOps.Entropy(counts, 50.0, 1);
                miRef = FeatureScoringTensorOps.MutualInformation(joint, 60.0);
                corRef = FeatureScoringTensorOps.Correlation(xD, yD);
                cssdRef = FeatureScoringTensorOps.ColumnSumSquaredDeviations(xD);
                cstdRef = FeatureScoringTensorOps.ColumnStd(xD);
                stRef = FeatureScoringTensorOps.SoftThreshold(zD, 1.2);
                stdRef = FeatureScoringTensorOps.Standardize(xD, out stdsRef);
                cenRef = FeatureScoringTensorOps.Center(yD);
                mcpRef = FeatureScoringTensorOps.McpThreshold(zD, 0.8, 3.0);
                scadRef = FeatureScoringTensorOps.ScadThreshold(zD, 0.8, 3.7);
                ssdRef = FeatureScoringTensorOps.SumSquaredDeviations(yD);
                dcdRef = FeatureScoringTensorOps.DoubleCentredDistances(yD);
                dcovRef = FeatureScoringTensorOps.SquaredDistanceCovariances(xD, yD, out xvarRef, out yvarRef);
            }

            AssertClose(rsRef.AsSpan(), FeatureScoringTensorOps.RangeScaled(xD).AsSpan(), 1e-13);
            AssertClose(pwdRef.AsSpan(), FeatureScoringTensorOps.PairWeightedDifference(aD, xD, pwD).AsSpan(), 1e-11);
            AssertClose(sdRef.AsSpan(), FeatureScoringTensorOps.SquaredDistances(aD).AsSpan(), 1e-11);
            AssertClose(sdbRef.AsSpan(), FeatureScoringTensorOps.SquaredDistancesBetween(aD, xD).AsSpan(), 1e-11);
            AssertClose(sd2Ref.AsSpan(), FeatureScoringTensorOps.SquaredDistances(aD, xD).AsSpan(), 1e-11);
            AssertClose(ndRef.AsSpan(), FeatureScoringTensorOps.NeighbourDifference(aD, xD, nbr).AsSpan(), 1e-14);
            AssertClose(wrsRef.AsSpan(), FeatureScoringTensorOps.WeightedRowSum(wD, xD).AsSpan(), 1e-11);
            AssertEqualInt(ewbRef.AsSpan(), FeatureScoringTensorOps.EqualWidthBins(xD, 5).AsSpan());
            AssertClose(ohRef.AsSpan(), FeatureScoringTensorOps.OneHot<double>(codes, 5).AsSpan(), 0.0);
            AssertClose(entRef.AsSpan(), FeatureScoringTensorOps.Entropy(counts, 50.0, 1).AsSpan(), 1e-12);
            AssertClose(miRef.AsSpan(), FeatureScoringTensorOps.MutualInformation(joint, 60.0).AsSpan(), 1e-12);
            AssertClose(corRef.AsSpan(), FeatureScoringTensorOps.Correlation(xD, yD).AsSpan(), 1e-12);
            AssertClose(cssdRef.AsSpan(), FeatureScoringTensorOps.ColumnSumSquaredDeviations(xD).AsSpan(), 1e-11);
            AssertClose(cstdRef.AsSpan(), FeatureScoringTensorOps.ColumnStd(xD).AsSpan(), 1e-12);
            AssertClose(stRef.AsSpan(), FeatureScoringTensorOps.SoftThreshold(zD, 1.2).AsSpan(), 1e-14);
            var stdFast = FeatureScoringTensorOps.Standardize(xD, out var stdsFast);
            AssertClose(stdRef.AsSpan(), stdFast.AsSpan(), 1e-12);
            AssertClose(stdsRef.AsSpan(), stdsFast.AsSpan(), 1e-12);
            AssertClose(cenRef.AsSpan(), FeatureScoringTensorOps.Center(yD).AsSpan(), 1e-13);
            AssertClose(mcpRef.AsSpan(), FeatureScoringTensorOps.McpThreshold(zD, 0.8, 3.0).AsSpan(), 1e-13);
            AssertClose(scadRef.AsSpan(), FeatureScoringTensorOps.ScadThreshold(zD, 0.8, 3.7).AsSpan(), 1e-13);
            Assert.True(Math.Abs(ssdRef - FeatureScoringTensorOps.SumSquaredDeviations(yD)) <= 1e-11);
            AssertClose(dcdRef.AsSpan(), FeatureScoringTensorOps.DoubleCentredDistances(yD).AsSpan(), 1e-12);
            var dcovFast = FeatureScoringTensorOps.SquaredDistanceCovariances(xD, yD, out var xvarFast, out var yvarFast);
            AssertClose(dcovRef.AsSpan(), dcovFast.AsSpan(), 1e-11);
            AssertClose(xvarRef.AsSpan(), xvarFast.AsSpan(), 1e-11);
            Assert.True(Math.Abs(yvarRef - yvarFast) <= 1e-11);

            // Float parity check on key ops
            var xF = new Tensor<float>(MakeRandomFloats(n * p, 311), new[] { n, p });
            var yF = new Tensor<float>(MakeRandomFloats(n, 312), new[] { n });
            var aF = new Tensor<float>(MakeRandomFloats(m * p, 313), new[] { m, p });
            Tensor<float> sdFRef, corFRef, stdFRef, stdsFRef;
            using (new GradientTape<float>())
            {
                sdFRef = FeatureScoringTensorOps.SquaredDistances(aF, xF);
                corFRef = FeatureScoringTensorOps.Correlation(xF, yF);
                stdFRef = FeatureScoringTensorOps.Standardize(xF, out stdsFRef);
            }
            AssertClose(sdFRef.AsSpan(), FeatureScoringTensorOps.SquaredDistances(aF, xF).AsSpan(), 1e-3f);
            AssertClose(corFRef.AsSpan(), FeatureScoringTensorOps.Correlation(xF, yF).AsSpan(), 1e-4f);
            var stdFFast = FeatureScoringTensorOps.Standardize(xF, out var stdsFFast);
            AssertClose(stdFRef.AsSpan(), stdFFast.AsSpan(), 1e-4f);
            AssertClose(stdsFRef.AsSpan(), stdsFFast.AsSpan(), 1e-4f);
        }
        finally
        {
            AiDotNetEngine.Current = previous;
        }
    }

    [Fact]
    public void FeaturePyramidOps_TopDown_MatchesFallback()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            var s0 = new Tensor<double>(MakeRandomDoubles(2 * 8 * 16 * 20, 401), new[] { 2, 8, 16, 20 });
            var s1 = new Tensor<double>(MakeRandomDoubles(2 * 8 * 8 * 10, 402), new[] { 2, 8, 8, 10 });
            var s2 = new Tensor<double>(MakeRandomDoubles(2 * 8 * 4 * 5, 403), new[] { 2, 8, 4, 5 });
            var stages = new[] { s0, s1, s2 };
            Func<Tensor<double>, Tensor<double>> id = t => t;
            var lats = new[] { id, id, id };
            var outs = new[] { id, id, id };

            List<Tensor<double>> refLevels;
            using (new GradientTape<double>())
            {
                refLevels = FeaturePyramidOps.TopDown(stages, lats, outs);
            }
            var fastLevels = FeaturePyramidOps.TopDown(stages, lats, outs);
            Assert.Equal(refLevels.Count, fastLevels.Count);
            for (int i = 0; i < refLevels.Count; i++)
            {
                AssertClose(refLevels[i].AsSpan(), fastLevels[i].AsSpan(), 1e-14);
            }

            // Odd dimensions float test
            var sf0 = new Tensor<float>(MakeRandomFloats(1 * 4 * 13 * 17, 404), new[] { 1, 4, 13, 17 });
            var sf1 = new Tensor<float>(MakeRandomFloats(1 * 4 * 7 * 9, 405), new[] { 1, 4, 7, 9 });
            Func<Tensor<float>, Tensor<float>> idf = t => t;
            List<Tensor<float>> refF;
            using (new GradientTape<float>())
            {
                refF = FeaturePyramidOps.TopDown(new[] { sf0, sf1 }, new[] { idf, idf }, new[] { idf, idf });
            }
            var fastF = FeaturePyramidOps.TopDown(new[] { sf0, sf1 }, new[] { idf, idf }, new[] { idf, idf });
            for (int i = 0; i < refF.Count; i++)
            {
                AssertClose(refF[i].AsSpan(), fastF[i].AsSpan(), 1e-6f);
            }

            // 30 -> 44 on both axes: y * (30.0 / 44) rounds to 14.999... at y = 22, so the direct
            // path must use exact integer floor(y * in / out) to pick the same source pixel (15).
            var b0 = new Tensor<double>(MakeRandomDoubles(1 * 2 * 44 * 44, 406), new[] { 1, 2, 44, 44 });
            var b1 = new Tensor<double>(MakeRandomDoubles(1 * 2 * 30 * 30, 407), new[] { 1, 2, 30, 30 });
            List<Tensor<double>> refB;
            using (new GradientTape<double>())
            {
                refB = FeaturePyramidOps.TopDown(new[] { b0, b1 }, new[] { id, id }, new[] { id, id });
            }
            var fastB = FeaturePyramidOps.TopDown(new[] { b0, b1 }, new[] { id, id }, new[] { id, id });
            for (int i = 0; i < refB.Count; i++)
            {
                AssertClose(refB[i].AsSpan(), fastB[i].AsSpan(), 1e-14);
            }

            var bf0 = new Tensor<float>(MakeRandomFloats(1 * 2 * 44 * 44, 408), new[] { 1, 2, 44, 44 });
            var bf1 = new Tensor<float>(MakeRandomFloats(1 * 2 * 30 * 30, 409), new[] { 1, 2, 30, 30 });
            List<Tensor<float>> refBf;
            using (new GradientTape<float>())
            {
                refBf = FeaturePyramidOps.TopDown(new[] { bf0, bf1 }, new[] { idf, idf }, new[] { idf, idf });
            }
            var fastBf = FeaturePyramidOps.TopDown(new[] { bf0, bf1 }, new[] { idf, idf }, new[] { idf, idf });
            for (int i = 0; i < refBf.Count; i++)
            {
                AssertClose(refBf[i].AsSpan(), fastBf[i].AsSpan(), 1e-6f);
            }
        }
        finally
        {
            AiDotNetEngine.Current = previous;
        }
    }

    [Fact]
    public void PatchEmbedHelper_RejectsPatchEmbeddingOutputOfUnsupportedRank()
    {
        // A rank-5 patch output passed the direct-copy guard, which read only its first four dims and returned a
        // wrong [B, H*W, C] tensor; the reshape path it bypassed threw for the size mismatch.
        var previous = AiDotNetEngine.Current;
        var engine = new CpuEngine();
        AiDotNetEngine.Current = engine;
        try
        {
            ConvolutionalLayer<float>? conv = new RankFivePatchEmbed();
            var img = new Tensor<float>(MakeRandomFloats(3 * 32 * 32, 504), new[] { 3, 32, 32 });
            Assert.Throws<InvalidOperationException>(
                () => PatchEmbedHelper.TokenizeImageNCHWToBSC(img, 16, 32, ref conv, engine));
        }
        finally
        {
            AiDotNetEngine.Current = previous;
        }
    }

    private sealed class RankFivePatchEmbed : ConvolutionalLayer<float>
    {
        public RankFivePatchEmbed() : base(outputDepth: 2, kernelSize: 2, stride: 2)
        {
        }

        protected override Tensor<float> ForwardTraced(Tensor<float> input)
            => new Tensor<float>(new float[12], new[] { 1, 2, 1, 2, 3 });
    }

    [Fact]
    public void PatchEmbedHelper_And_OverflowSafeReductions_MatchFallback()
    {
        var previous = AiDotNetEngine.Current;
        var engine = new CpuEngine();
        AiDotNetEngine.Current = engine;
        try
        {
            ConvolutionalLayer<float>? conv = null;
            var img = new Tensor<float>(MakeRandomFloats(2 * 3 * 32 * 32, 501), new[] { 2, 3, 32, 32 });
            Tensor<float> refTok;
            using (new GradientTape<float>())
            {
                refTok = PatchEmbedHelper.TokenizeImageNCHWToBSC(img, 16, 32, ref conv, engine);
            }
            var fastTok = PatchEmbedHelper.TokenizeImageNCHWToBSC(img, 16, 32, ref conv, engine);
            AssertClose(refTok.AsSpan(), fastTok.AsSpan(), 1e-6f);

            var img3 = new Tensor<float>(MakeRandomFloats(3 * 32 * 32, 502), new[] { 3, 32, 32 });
            Tensor<float> refTok3;
            using (new GradientTape<float>())
            {
                refTok3 = PatchEmbedHelper.TokenizeImageNCHWToBSC(img3, 16, 32, ref conv, engine);
            }
            var fastTok3 = PatchEmbedHelper.TokenizeImageNCHWToBSC(img3, 16, 32, ref conv, engine);
            AssertClose(refTok3.AsSpan(), fastTok3.AsSpan(), 1e-6f);

            // OverflowSafeReductions.Mean
            var td = new Tensor<double>(MakeRandomDoubles(4096, 503), new[] { 64, 64 });
            double mdRef;
            using (new GradientTape<double>())
            {
                mdRef = OverflowSafeReductions.Mean(td);
            }
            Assert.True(Math.Abs(mdRef - OverflowSafeReductions.Mean(td)) <= 1e-13);

            var tf = new Tensor<float>(MakeRandomFloats(4096, 504), new[] { 64, 64 });
            float mfRef;
            using (new GradientTape<float>())
            {
                mfRef = OverflowSafeReductions.Mean(tf);
            }
            Assert.True(Math.Abs(mfRef - OverflowSafeReductions.Mean(tf)) <= 1e-6f);
        }
        finally
        {
            AiDotNetEngine.Current = previous;
        }
    }

    [Fact]
    public void Wave18_Benchmarks()
    {
        var previous = AiDotNetEngine.Current;
        var engine = new CpuEngine();
        AiDotNetEngine.Current = engine;
        try
        {
            void Report(string name, (double MedianMs, long AllocBytes) r)
                => _output.WriteLine($"WAVE18_BENCH|{name}|{r.MedianMs:F4}|{r.AllocBytes}");

            // 1. MatrixHelper
            var mSq = MakeMatrixD(128, 128, 601);
            Report("MatrixHelper.ExtractDiagonal_128", Measure(() =>
            {
                for (int i = 0; i < 50; i++) _ = MatrixHelper<double>.ExtractDiagonal(mSq);
            }));

            var v1 = new Vector<double>(MakeRandomDoubles(128, 602));
            var v2 = new Vector<double>(MakeRandomDoubles(128, 603));
            Report("MatrixHelper.OuterProduct_128", Measure(() =>
            {
                for (int i = 0; i < 20; i++) _ = MatrixHelper<double>.OuterProduct(v1, v2);
            }));

            var hess = MakeMatrixD(128, 128, 604);
            for (int r = 2; r < 128; r++) for (int c = 0; c < r - 1; c++) hess[r, c] = 0.0;
            Report("MatrixHelper.IsUpperHessenberg_128", Measure(() =>
            {
                for (int i = 0; i < 50; i++) _ = MatrixHelper<double>.IsUpperHessenberg(hess, 1e-12);
            }));

            var mOrth = MakeMatrixD(64, 64, 605);
            Report("MatrixHelper.OrthogonalizeColumns_64", Measure(() => _ = MatrixHelper<double>.OrthogonalizeColumns(mOrth)));

            var mGiv = MakeMatrixD(128, 128, 606);
            Report("MatrixHelper.ApplyGivensRotation_128x200", Measure(() =>
            {
                for (int i = 0; i < 200; i++) MatrixHelper<double>.ApplyGivensRotation(mGiv, 0.6, 0.8, i % 127, (i % 127) + 1, 0, 128);
            }));

            var mHessIn = MakeMatrixD(48, 48, 607);
            var mHessBuf = new Matrix<double>(48, 48);
            Report("MatrixHelper.ReduceToHessenberg_48", Measure(() =>
            {
                mHessIn.AsSpan().CopyTo(mHessBuf.AsWritableSpan());
                _ = MatrixHelper<double>.ReduceToHessenbergFormat(mHessBuf);
            }));

            var spd = MakeMatrixD(64, 64, 608, -0.1, 0.1);
            for (int i = 0; i < 64; i++) spd[i, i] += 10.0;
            Report("MatrixHelper.SpectralNorm_64", Measure(() => _ = MatrixHelper<double>.SpectralNorm(spd)));

            int tn = 2048;
            var sub = new Vector<double>(MakeRandomDoubles(tn, 609, -0.2, 0.2));
            var diag = new Vector<double>(MakeRandomDoubles(tn, 610, 4.0, 6.0));
            var sup = new Vector<double>(MakeRandomDoubles(tn, 611, -0.2, 0.2));
            var rhs = new Vector<double>(MakeRandomDoubles(tn, 612));
            var sol = new Vector<double>(tn);
            Report("MatrixHelper.TridiagonalSolve_2048x50", Measure(() =>
            {
                for (int i = 0; i < 50; i++) MatrixHelper<double>.TridiagonalSolve(sub, diag, sup, sol, rhs);
            }));

            var band = MakeMatrixD(1024, 9, 613);
            var bRhs = new Vector<double>(MakeRandomDoubles(1024, 614));
            var bSol = new Vector<double>(1024);
            Report("MatrixHelper.BandDiagonalMultiply_1024x9x20", Measure(() =>
            {
                for (int i = 0; i < 20; i++) MatrixHelper<double>.BandDiagonalMultiply(4, 4, band, bSol, bRhs);
            }));

            // 2. TransformQuantizationHelper
            var skew = MakeSkewD(32, 701, 0.2);
            var skewFlat = skew.AsSpan().ToArray();
            Report("TransformQuant.CayleyToRotation_32", Measure(() =>
            {
                for (int i = 0; i < 10; i++) _ = TransformQuantizationHelper.CayleyToRotation(skew);
            }));
            Report("TransformQuant.Cayley_32", Measure(() =>
            {
                for (int i = 0; i < 20; i++) _ = TransformQuantizationHelper.Cayley(skewFlat, 32);
            }));

            var rows = MakeRandomDoubles(256 * 32, 702);
            var h = TransformQuantizationHelper.OrthonormalHadamardMatrix(32);
            var tr = new BlockTransform(h, h, 32);
            var clips = new[] { 0.7, 0.8, 0.9, 1.0 };
            var grad = new double[32 * 32];
            Report("TransformQuant.TransformQuantizeError_256x32", Measure(() =>
                _ = TransformQuantizationHelper.TransformQuantizeError(rows, 256, 32, tr, 4, clips)));
            Report("TransformQuant.FlatnessSurrogate_256x32", Measure(() =>
            {
                for (int i = 0; i < 10; i++) _ = TransformQuantizationHelper.FlatnessSurrogate(rows, 256, 32, tr, grad);
            }));

            var tLog = MakeRandomDoubles(16384, 703);
            var sLog = MakeRandomDoubles(16384, 704);
            Report("TransformQuant.KlTop_16384_k32", Measure(() =>
            {
                for (int i = 0; i < 5; i++) _ = TransformQuantizationHelper.KlTop(tLog, sLog, 32);
            }));

            // 3. FeatureScoringTensorOps
            var xFs = new Tensor<double>(MakeRandomDoubles(256 * 64, 801), new[] { 256, 64 });
            var yFs = new Tensor<double>(MakeRandomDoubles(256, 802), new[] { 256 });
            var aFs = new Tensor<double>(MakeRandomDoubles(64 * 64, 803), new[] { 64, 64 });
            var pwFs = new Tensor<double>(MakeRandomDoubles(64 * 256, 804, -1.0, 1.0), new[] { 64, 256 });
            Report("FeatureScoring.PairWeightedDifference_64x256x64", Measure(() =>
                _ = FeatureScoringTensorOps.PairWeightedDifference(aFs, xFs, pwFs)));
            Report("FeatureScoring.SquaredDistances_64x256x64", Measure(() =>
                _ = FeatureScoringTensorOps.SquaredDistances(aFs, xFs)));
            Report("FeatureScoring.Correlation_256x64", Measure(() =>
            {
                for (int i = 0; i < 20; i++) _ = FeatureScoringTensorOps.Correlation(xFs, yFs);
            }));
            Report("FeatureScoring.Standardize_256x64", Measure(() =>
            {
                for (int i = 0; i < 20; i++) _ = FeatureScoringTensorOps.Standardize(xFs, out _);
            }));
            var xDc = new Tensor<double>(MakeRandomDoubles(128 * 16, 805), new[] { 128, 16 });
            var yDc = new Tensor<double>(MakeRandomDoubles(128, 806), new[] { 128 });
            Report("FeatureScoring.SquaredDistanceCovariances_128x16", Measure(() =>
                _ = FeatureScoringTensorOps.SquaredDistanceCovariances(xDc, yDc, out _, out _)));
            var zFs = new Tensor<double>(MakeRandomDoubles(65536, 807), new[] { 65536 });
            Report("FeatureScoring.ScadThreshold_65536", Measure(() =>
            {
                for (int i = 0; i < 10; i++) _ = FeatureScoringTensorOps.ScadThreshold(zFs, 0.8, 3.7);
            }));

            // 4. FeaturePyramidOps
            var fp0 = new Tensor<float>(MakeRandomFloats(2 * 32 * 64 * 64, 901), new[] { 2, 32, 64, 64 });
            var fp1 = new Tensor<float>(MakeRandomFloats(2 * 32 * 32 * 32, 902), new[] { 2, 32, 32, 32 });
            var fp2 = new Tensor<float>(MakeRandomFloats(2 * 32 * 16 * 16, 903), new[] { 2, 32, 16, 16 });
            Func<Tensor<float>, Tensor<float>> idf = t => t;
            Report("FeaturePyramidOps.TopDown_3lvl", Measure(() =>
            {
                for (int i = 0; i < 10; i++) _ = FeaturePyramidOps.TopDown(new[] { fp0, fp1, fp2 }, new[] { idf, idf, idf }, new[] { idf, idf, idf });
            }));

            // 5. PatchEmbedHelper
            ConvolutionalLayer<float>? conv = null;
            var pImg = new Tensor<float>(MakeRandomFloats(4 * 3 * 64 * 64, 904), new[] { 4, 3, 64, 64 });
            Report("PatchEmbedHelper.TokenizeImage_4x3x64x64", Measure(() =>
            {
                for (int i = 0; i < 5; i++) _ = PatchEmbedHelper.TokenizeImageNCHWToBSC(pImg, 64, 64, ref conv, engine);
            }));

            // 6. OverflowSafeReductions
            var osr = new Tensor<float>(MakeRandomFloats(1 << 20, 905), new[] { 1024, 1024 });
            Report("OverflowSafeReductions.Mean_1M_float", Measure(() =>
            {
                for (int i = 0; i < 5; i++) _ = OverflowSafeReductions.Mean(osr);
            }));
        }
        finally
        {
            AiDotNetEngine.Current = previous;
        }
    }

    [Fact]
    public void MatrixHelper_DirectCpu_EdgeCases_MatchFallbackSemantics()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            // In-place band multiply: the output must be computed from the original input.
            var band = new Matrix<double>(2, 3);
            band[0, 0] = 0; band[0, 1] = 1; band[0, 2] = 1;
            band[1, 0] = 1; band[1, 1] = 1; band[1, 2] = 0;
            var x = new Vector<double>(new[] { 1.0, 2.0 });
            MatrixHelper<double>.BandDiagonalMultiply(1, 1, band, x, x);
            Assert.Equal(3.0, x[0]);
            Assert.Equal(3.0, x[1]);

            // Determinant whose partial pivot products overflow / whose pivot reciprocal overflows.
            var big = new Matrix<double>(3, 3);
            big[0, 0] = 1e200; big[1, 1] = 1e200; big[2, 2] = 1e-200;
            double detBig = MatrixHelper<double>.CalculateDeterminantRecursive(big);
            Assert.True(Math.Abs(detBig / 1e200 - 1.0) < 1e-12, $"det = {detBig}");

            var tiny = new Matrix<double>(2, 2);
            tiny[0, 0] = 1e-310; tiny[1, 1] = 1e308;
            double detTiny = MatrixHelper<double>.CalculateDeterminantRecursive(tiny);
            Assert.True(Math.Abs(detTiny / 0.01 - 1.0) < 1e-6, $"det = {detTiny}");

            // Householder right-side update: doubling the dot product first overflows.
            var hm = new Matrix<double>(3, 3);
            hm[0, 1] = 1e308; hm[0, 2] = 4e307;
            double h = Math.Sqrt(0.5);
            var hv = new Vector<double>(new[] { h, h });
            var hmRef = new Matrix<double>(3, 3);
            hmRef[0, 1] = 1e308; hmRef[0, 2] = 4e307;
            using (new GradientTape<double>())
            {
                MatrixHelper<double>.ApplyHouseholderTransformation(hmRef, hv, 0);
            }

            MatrixHelper<double>.ApplyHouseholderTransformation(hm, hv, 0);
            for (int j = 0; j < 3; j++)
            {
                Assert.True(double.IsFinite(hm[0, j]), $"hm[0,{j}] = {hm[0, j]}");
                Assert.True(Math.Abs(hm[0, j] - hmRef[0, j]) <= 1e-12 * Math.Abs(hmRef[0, j]), $"hm[0,{j}] = {hm[0, j]} vs {hmRef[0, j]}");
            }
        }
        finally
        {
            AiDotNetEngine.Current = previous;
        }
    }

    [Fact]
    public void OverflowSafeReductions_DoubleMean_DoesNotOverflowIntermediateSum()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            var t = new Tensor<double>(new[] { double.MaxValue, double.MaxValue }, new[] { 2 });
            Assert.Equal(double.MaxValue, OverflowSafeReductions.Mean(t));
            var withInf = new Tensor<double>(new[] { double.MaxValue, double.PositiveInfinity }, new[] { 2 });
            Assert.Equal(double.PositiveInfinity, OverflowSafeReductions.Mean(withInf));
        }
        finally
        {
            AiDotNetEngine.Current = previous;
        }
    }

    [Fact]
    public void FeatureScoringTensorOps_DirectCpu_TinyTargetAndOversizedDistanceMatrix()
    {
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = new CpuEngine();
        try
        {
            var feature = new Tensor<double>(new[] { -1.0, 1.0 }, new[] { 2, 1 });
            var target = new Tensor<double>(new[] { -1e-310, 1e-310 }, new[] { 2 });
            double r = FeatureScoringTensorOps.Correlation(feature, target).GetFlat(0);
            Assert.True(Math.Abs(r - 1.0) < 1e-12, $"r = {r}");

            // 65536^2 wraps to 0 in int: the size must be rejected before any scratch is rented or written.
            const int s = 65536;
            var bigX = new Tensor<double>(new double[s], new[] { s, 1 });
            var bigY = new Tensor<double>(new double[s], new[] { s });
            Assert.Throws<ArgumentException>(() => FeatureScoringTensorOps.SquaredDistanceCovariances(bigX, bigY, out _, out _));
            Assert.Throws<ArgumentException>(() => FeatureScoringTensorOps.DoubleCentredDistances(bigY));
        }
        finally
        {
            AiDotNetEngine.Current = previous;
        }
    }
}
#endif
