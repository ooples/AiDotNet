using System;
using System.Collections.Generic;
using System.Diagnostics;
using AiDotNet.AnomalyDetection;
using AiDotNet.ComputerVision.Segmentation.Common;
using AiDotNet.Distributions;
using AiDotNet.Interpretability.Helpers;
using AiDotNet.LinearAlgebra;
using AiDotNet.NeuralNetworks.SyntheticData;
using AiDotNet.Safety;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNetTests.UnitTests.Performance;

public class BaseClassWave9HotpathTests
{
    private readonly ITestOutputHelper _output;

    public BaseClassWave9HotpathTests(ITestOutputHelper output)
    {
        _output = output;
    }

    private sealed class DistributionProbe : DistributionBase<double>
    {
        public override int NumParameters => 0;
        public override Vector<double> Parameters { get => new Vector<double>(0); set { } }
        public override string[] ParameterNames => Array.Empty<string>();
        public override double Mean => 0.0;
        public override double Variance => 1.0;
        public override double Pdf(double x) => 0.0;
        public override double LogPdf(double x) => 0.0;
        public override double Cdf(double x) => StandardNormalCdf(x);
        public override double InverseCdf(double p) => StandardNormalInverseCdf(p);
        public override Vector<double> GradLogPdf(double x) => new Vector<double>(0);
        public override Matrix<double> FisherInformation() => new Matrix<double>(0, 0);
        public override double Sample(Random random) => BoxMullerNormal(random);

        public static double EvalLogGamma(double x) => LogGamma(x);
        public static double EvalErf(double x) => Erf(x);
        public static double EvalNormalCdf(double x) => StandardNormalCdf(x);
        public static double EvalBetaInc(double a, double b, double x) => BetaIncomplete(a, b, x);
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

    // -------------------------------------------------------------------------
    // 1. DistributionBase parity tests
    // -------------------------------------------------------------------------

    [Fact]
    public void DistributionBase_SpecialFunctions_Parity()
    {
        Assert.Equal(0.0, DistributionProbe.EvalLogGamma(1.0), 12);
        Assert.Equal(0.0, DistributionProbe.EvalLogGamma(2.0), 12);
        Assert.Equal(Math.Log(6.0), DistributionProbe.EvalLogGamma(4.0), 10);
        Assert.Equal(Math.Log(Math.Sqrt(Math.PI)), DistributionProbe.EvalLogGamma(0.5), 10);
        Assert.Equal(0.0, DistributionProbe.EvalErf(0.0), 8);
        Assert.Equal(-DistributionProbe.EvalErf(1.25), DistributionProbe.EvalErf(-1.25), 12);
        Assert.Equal(0.5, DistributionProbe.EvalNormalCdf(0.0), 8);
        Assert.Equal(0.5, DistributionProbe.EvalBetaInc(2.0, 2.0, 0.5), 6);
        Assert.Throws<ArgumentOutOfRangeException>(() => DistributionProbe.EvalLogGamma(0.0));
    }

    // -------------------------------------------------------------------------
    // 2. ExplainerTensorOps parity tests
    // -------------------------------------------------------------------------

    [Fact]
    public void ExplainerTensorOps_DoubleAndFloat_Parity()
    {
        // StableDescendingOrder with ties
        var vals = new Tensor<double>(new[] { 1.0, 3.0, 2.0, 3.0, 1.0 }, new[] { 5 });
        var order = ExplainerTensorOps<double>.StableDescendingOrder(vals);
        Assert.Equal(new[] { 1, 3, 2, 0, 4 }, order);

        var valsF = new Tensor<float>(new[] { 1.0f, 3.0f, 2.0f, 3.0f, 1.0f }, new[] { 5 });
        Assert.Equal(new[] { 1, 3, 2, 0, 4 }, ExplainerTensorOps<float>.StableDescendingOrder(valsF));

        // FirstArgMaxAbove with ties and NaN
        var vec = new Vector<double>(new[] { double.NaN, 1.0, 4.0, 4.0, 2.0 });
        Assert.Equal(2, ExplainerTensorOps<double>.FirstArgMaxAbove(vec, 0.5));
        Assert.Equal(-1, ExplainerTensorOps<double>.FirstArgMaxAbove(vec, 4.0));
        Assert.Equal(-1, ExplainerTensorOps<double>.FirstArgMaxAbove(new Vector<double>(new[] { double.NaN }), -100.0));

        // ScaledSumsOfSquares
        var num = new Tensor<double>(new[] { 3.0, 4.0 }, new[] { 2 });
        var den = new Tensor<double>(new[] { 6.0, 8.0 }, new[] { 2 });
        var (sn, sd, neg) = ExplainerTensorOps<double>.ScaledSumsOfSquares(num, den, 1e-10);
        Assert.False(neg);
        Assert.Equal(0.25, sn / sd, 12);

        var zero = new Tensor<double>(new[] { 0.0, 0.0 }, new[] { 2 });
        var (zn, zd, zneg) = ExplainerTensorOps<double>.ScaledSumsOfSquares(zero, zero, 1e-10);
        Assert.True(zneg);
        Assert.Equal(0.0, zn, 12);
        Assert.Equal(0.0, zd, 12);

        // ColumnRootMeanSquares
        var rows = new Tensor<double>(new[] { 3.0, 0.0, 4.0, 0.0 }, new[] { 2, 2 });
        var rms = ExplainerTensorOps<double>.ColumnRootMeanSquares(rows, 2);
        Assert.Equal(Math.Sqrt(12.5), rms.GetFlat(0), 12);
        Assert.Equal(0.0, rms.GetFlat(1), 12);

        // InterpolationPath
        var b = new Vector<double>(new[] { 1.0, 2.0 });
        var inp = new Vector<double>(new[] { 5.0, 6.0 });
        var alphas = ExplainerTensorOps<double>.UniformAlphasWithEndpoints(2);
        var path = ExplainerTensorOps<double>.InterpolationPath(b, inp, alphas);
        Assert.Equal(new[] { 3, 2 }, path.Shape.ToArray());
        Assert.Equal(1.0, path[0, 0], 12);
        Assert.Equal(3.0, path[1, 0], 12);
        Assert.Equal(5.0, path[2, 0], 12);
        Assert.Equal(4.0, path[1, 1], 12);

        // TrapezoidAverage & Mean
        var grads = new List<Vector<double>>
        {
            new Vector<double>(new[] { 0.0, 2.0 }),
            new Vector<double>(new[] { 2.0, 4.0 }),
            new Vector<double>(new[] { 4.0, 6.0 })
        };
        var trap = ExplainerTensorOps<double>.TrapezoidAverage(grads);
        Assert.Equal(2.0, trap[0], 12);
        Assert.Equal(4.0, trap[1], 12);

        var mean = ExplainerTensorOps<double>.Mean(grads);
        Assert.Equal(2.0, mean[0], 12);
        Assert.Equal(4.0, mean[1], 12);

        // DenseRanks
        var dr = ExplainerTensorOps<double>.DenseRanks(new Tensor<double>(new[] { 5.0, 1.0, 3.0, 1.0, 5.0 }, new[] { 5 }));
        Assert.Equal(new[] { 2, 0, 1, 0, 2 }, dr);

        // PadOrTruncate & RangeIndicator
        var padded = ExplainerTensorOps<double>.PadOrTruncate(new Vector<double>(new[] { 1.0, 2.0 }), 4);
        Assert.Equal(new[] { 1.0, 2.0, 0.0, 0.0 }, padded.ToArray());
        var trunc = ExplainerTensorOps<double>.PadOrTruncate(new Vector<double>(new[] { 1.0, 2.0, 3.0 }), 2);
        Assert.Equal(new[] { 1.0, 2.0 }, trunc.ToArray());
        var ind = ExplainerTensorOps<double>.RangeIndicator(5, 1, 4);
        Assert.Equal(new[] { 0.0, 1.0, 1.0, 1.0, 0.0 }, ind.ToArray());

        // MinMaxNormalize
        var mm = ExplainerTensorOps<double>.MinMaxNormalize(new Tensor<double>(new[] { 2.0, 4.0, 6.0 }, new[] { 3 }), 1e-8);
        Assert.Equal(0.0, mm.GetFlat(0), 12);
        Assert.Equal(0.5, mm.GetFlat(1), 12);
        Assert.Equal(1.0, mm.GetFlat(2), 12);
        var flatMm = ExplainerTensorOps<double>.MinMaxNormalize(new Tensor<double>(new[] { 3.0, 3.0 }, new[] { 2 }), 1e-8);
        Assert.Equal(0.0, flatMm.GetFlat(0), 12);

        // BilinearResize
        var map = new Tensor<double>(new[] { 0.0, 2.0, 4.0, 6.0 }, new[] { 2, 2 });
        var resized = ExplainerTensorOps<double>.BilinearResize(map, 4, 4);
        Assert.Equal(new[] { 4, 4 }, resized.Shape.ToArray());
        Assert.Equal(0.0, resized[0, 0], 12);
        Assert.Equal(1.0, resized[0, 1], 12);
        Assert.Equal(2.0, resized[0, 2], 12);
        Assert.Equal(2.0, resized[0, 3], 12);
        Assert.Equal(2.0, resized[1, 0], 12);
        Assert.Equal(3.0, resized[1, 1], 12);
        Assert.Equal(6.0, resized[3, 3], 12);

        var mapF = new Tensor<float>(new[] { 0.0f, 2.0f, 4.0f, 6.0f }, new[] { 2, 2 });
        var resizedF = ExplainerTensorOps<float>.BilinearResize(mapF, 4, 4);
        Assert.Equal(3.0f, resizedF[1, 1], 5);
    }

    // -------------------------------------------------------------------------
    // 3. SegmentationTensorOps parity tests
    // -------------------------------------------------------------------------

    [Fact]
    public void SegmentationTensorOps_DoubleAndFloat_Parity()
    {
        // ArgmaxAlongClassDim
        var logits = new Tensor<double>(new[]
        {
            1.0, 2.0, 3.0, 4.0,
            2.0, 2.0, 1.0, 5.0
        }, new[] { 2, 2, 2 });
        var cls = SegmentationTensorOps.ArgmaxAlongClassDim(logits);
        Assert.Equal(new[] { 2, 2 }, cls.Shape.ToArray());
        Assert.Equal(1.0, cls[0, 0], 12);
        Assert.Equal(0.0, cls[0, 1], 12); // tie -> first wins
        Assert.Equal(0.0, cls[1, 0], 12);
        Assert.Equal(1.0, cls[1, 1], 12);

        // LabelConnectedComponents (4-connected)
        var classMap = new Tensor<double>(new[]
        {
            1.0, 1.0, 0.0, 1.0,
            1.0, 0.0, 0.0, 1.0,
            0.0, 0.0, 1.0, 1.0
        }, new[] { 3, 4 });
        var (labels, count) = SegmentationTensorOps.LabelConnectedComponents(classMap, 1);
        Assert.Equal(2, count);
        Assert.Equal(1.0, labels[0, 0], 12);
        Assert.Equal(1.0, labels[1, 0], 12);
        Assert.Equal(2.0, labels[0, 3], 12);
        Assert.Equal(2.0, labels[2, 2], 12);
        Assert.Equal(0.0, labels[1, 1], 12);

        // GaussianMask
        var gm = SegmentationTensorOps.GaussianMask<double>(5, 5, 2.0, 2.0, 1.5);
        Assert.Equal(1.0, gm[2, 2], 12);
        Assert.Equal(Math.Exp(-1.0 / (2.0 * 2.25)), gm[2, 3], 12);
        var gmF = SegmentationTensorOps.GaussianMask<float>(5, 5, 2.0, 2.0, 1.5);
        Assert.Equal(1.0f, gmF[2, 2], 5);

        // WeightedChannelSum
        var feat = new Tensor<double>(new[]
        {
            1.0, 2.0, 3.0, 4.0,
            5.0, 6.0, 7.0, 8.0
        }, new[] { 2, 2, 2 });
        var wcs = SegmentationTensorOps.WeightedChannelSum(feat, new[] { 0.5, 2.0 });
        Assert.Equal(10.5, wcs[0, 0], 12);
        Assert.Equal(13.0, wcs[0, 1], 12);

        // PixelAffinity
        var aff = SegmentationTensorOps.PixelAffinity(feat, feat);
        Assert.Equal(1.0, aff[0, 0], 12);
        Assert.Equal(1.0, aff[1, 1], 12);
        // Orthogonal single-pixel channel vectors [1, 0] and [0, 1] have cosine similarity 0.
        var featA = new Tensor<double>(new[] { 1.0, 0.0 }, new[] { 2, 1, 1 });
        var featB = new Tensor<double>(new[] { 0.0, 1.0 }, new[] { 2, 1, 1 });
        var affOrth = SegmentationTensorOps.PixelAffinity(featA, featB);
        Assert.Equal(new[] { 1, 1 }, affOrth.Shape.ToArray());
        Assert.Equal(0.0, affOrth[0, 0], 12);

        // BoxMask
        var box = SegmentationTensorOps.BoxMask<double>(4, 4, 1, 1, 3, 3);
        Assert.Equal(0.0, box[0, 0], 12);
        Assert.Equal(1.0, box[1, 1], 12);
        Assert.Equal(1.0, box[2, 2], 12);
        Assert.Equal(0.0, box[3, 3], 12);

        // ChannelMean & ModulateBySpatialMask
        var cm = SegmentationTensorOps.ChannelMean(feat);
        Assert.Equal(3.0, cm[0, 0], 12);
        Assert.Equal(6.0, cm[1, 1], 12);

        var mod = SegmentationTensorOps.ModulateBySpatialMask(feat, new Tensor<double>(new[] { 2.0, 0.0, 1.0, -1.0 }, new[] { 2, 2 }), 2, 2);
        Assert.Equal(2.0, mod[0, 0, 0], 12);
        Assert.Equal(0.0, mod[0, 0, 1], 12);
        Assert.Equal(-8.0, mod[1, 1, 1], 12);

        // TextToWeights deterministic & unit length
        var tw = SegmentationTensorOps.TextToWeights("hello", 16);
        double norm2 = 0.0;
        for (int i = 0; i < tw.Length; i++) norm2 += tw[i] * tw[i];
        Assert.Equal(1.0, norm2, 10);
        var tw2 = SegmentationTensorOps.TextToWeights("hello", 16);
        Assert.Equal(16, tw.Length);
        Assert.Equal(16, tw2.Length);
        for (int i = 0; i < 16; i++) Assert.Equal(tw[i], tw2[i]);
    }

    // -------------------------------------------------------------------------
    // 4. SafetyTensorOps parity tests
    // -------------------------------------------------------------------------

    [Fact]
    public void SafetyTensorOps_DoubleAndFloat_Parity()
    {
        // ZeroCrossings
        var rows = new Tensor<double>(new[]
        {
            1.0, -1.0, 2.0, 0.0, -0.5,
            1.0, double.NaN, -1.0, 1.0, -1.0
        }, new[] { 2, 5 });
        var zcNanNeg = SafetyTensorOps<double>.ZeroCrossings(rows, true);
        Assert.Equal(3.0, zcNanNeg.GetFlat(0), 12);
        Assert.Equal(3.0, zcNanNeg.GetFlat(1), 12); // 1->NaN(neg), NaN(neg)->1, 1->-1

        var zcNanSkip = SafetyTensorOps<double>.ZeroCrossings(rows, false);
        Assert.Equal(3.0, zcNanSkip.GetFlat(0), 12);
        Assert.Equal(2.0, zcNanSkip.GetFlat(1), 12); // -1->1, 1->-1

        // FirstStrictMax
        var vals = new Tensor<double>(new[] { double.NaN, 1.0, 3.0, 3.0, -2.0, -1.0, double.NaN, -3.0 }, new[] { 2, 4 });
        var (best, idx) = SafetyTensorOps<double>.FirstStrictMax(vals, 0.0);
        Assert.Equal(3.0, best.GetFlat(0), 12);
        Assert.Equal(2.0, idx.GetFlat(0), 12);
        Assert.Equal(0.0, best.GetFlat(1), 12);
        Assert.Equal(-1.0, idx.GetFlat(1), 12);

        // AutocorrelationPitch on a pure 200 Hz sine at 8000 Hz (period = 40)
        int sr = 8000;
        int n = 160;
        var sine = new double[n];
        for (int i = 0; i < n; i++) sine[i] = Math.Sin(2.0 * Math.PI * 200.0 * i / sr);
        var pitch = SafetyTensorOps<double>.AutocorrelationPitch(new Tensor<double>(sine, new[] { 1, n }), sr, 60);
        Assert.Equal(200.0, pitch.GetFlat(0), 1);

        // ClampUnit / MinOne / MaxZero / Affine / SymmetricHann
        var x = new Tensor<double>(new[] { -1.0, 0.5, 2.0, double.NaN }, new[] { 4 });
        var cu = SafetyTensorOps<double>.ClampUnit(x);
        Assert.Equal(0.0, cu.GetFlat(0), 12);
        Assert.Equal(0.5, cu.GetFlat(1), 12);
        Assert.Equal(1.0, cu.GetFlat(2), 12);
        Assert.True(double.IsNaN(cu.GetFlat(3)));

        var hann = SafetyTensorOps<double>.SymmetricHann(5);
        Assert.Equal(0.0, hann.GetFlat(0), 12);
        Assert.Equal(0.5, hann.GetFlat(1), 12);
        Assert.Equal(1.0, hann.GetFlat(2), 12);

        // DecodeCharCodes
        var codes = new Vector<double>(new[] { 65.0, 66.2, -1.0, 70000.0, double.PositiveInfinity });
        Assert.Equal("AB???", SafetyTensorOps<double>.DecodeCharCodes(codes));
        // 66.7 rounds to 67 ('C'); truncation would give 66 ('B').
        Assert.Equal("C", SafetyTensorOps<double>.DecodeCharCodes(new Vector<double>(new[] { 66.7 })));

        // HashedCounts
        var hc = SafetyTensorOps<double>.HashedCounts(4, new[] { 1, 5, -3 }, false);
        Assert.Equal(3.0, hc.GetFlat(1), 12);

        // MeanVariance / ScanMax / ScanMin
        var mvTensor = new Tensor<double>(new[] { 2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0 }, new[] { 8 });
        var (mean, varVal) = SafetyTensorOps<double>.MeanVariance(mvTensor);
        Assert.Equal(5.0, mean, 12);
        Assert.Equal(4.0, varVal, 12);
        Assert.Equal(9.0, SafetyTensorOps<double>.ScanMax(mvTensor), 12);
        Assert.Equal(2.0, SafetyTensorOps<double>.ScanMin(mvTensor), 12);
        Assert.True(double.IsNaN(SafetyTensorOps<double>.ScanMax(new Tensor<double>(new[] { double.NaN, 1.0 }, new[] { 2 }))));
        Assert.Equal(3.0, SafetyTensorOps<double>.ScanMax(new Tensor<double>(new[] { 1.0, double.NaN, 3.0 }, new[] { 3 })), 12);

        // HashInt
        var hi = SafetyTensorOps<double>.HashInt(new Tensor<int>(new[] { 0, 1, 42 }, new[] { 3 }));
        Assert.Equal(0, hi.GetFlat(0));
        Assert.True(hi.GetFlat(1) >= 0);
        Assert.True(hi.GetFlat(2) >= 0);
        // Exact values of the wrapping int32 finalizer, computed independently.
        Assert.Equal(new[] { 0, 824515495, 1953478230 }, hi.ToArray());
    }

    // -------------------------------------------------------------------------
    // 5. AnomalyTensorOps parity tests
    // -------------------------------------------------------------------------

    [Fact]
    public void AnomalyTensorOps_DoubleAndFloat_Parity()
    {
        // KMeansUpdate
        var pts = new Tensor<double>(new[]
        {
            0.0, 0.0,
            2.0, 4.0,
            10.0, 20.0,
            14.0, 24.0
        }, new[] { 4, 2 });
        var assign = new[] { 0, 0, 1, 1 };
        var centroids = AnomalyTensorOps.KMeansUpdate(pts, assign, 2, new Random(7));
        Assert.Equal(1.0, centroids[0, 0], 12);
        Assert.Equal(2.0, centroids[0, 1], 12);
        Assert.Equal(12.0, centroids[1, 0], 12);
        Assert.Equal(22.0, centroids[1, 1], 12);

        // Empty cluster determinism
        var cEmpty = AnomalyTensorOps.KMeansUpdate(pts, new[] { 0, 0, 0, 0 }, 2, new Random(7));
        int expectedIdx = new Random(7).Next(4);
        Assert.Equal(pts[expectedIdx, 0], cEmpty[1, 0], 12);
        Assert.Equal(pts[expectedIdx, 1], cEmpty[1, 1], 12);

        // PairwiseSquaredDistances
        var d2 = AnomalyTensorOps.PairwiseSquaredDistances(pts, pts);
        Assert.Equal(0.0, d2[0, 0], 12);
        Assert.Equal(20.0, d2[0, 1], 12);
        Assert.Equal(20.0, d2[1, 0], 12);

        // Row/Col broadcast arithmetic
        var row = new Tensor<double>(new[] { 1.0, 2.0 }, new[] { 2 });
        var subR = AnomalyTensorOps.SubtractRow(pts, row);
        Assert.Equal(-1.0, subR[0, 0], 12);
        Assert.Equal(2.0, subR[1, 1], 12);

        var col = new Tensor<double>(new[] { 1.0, 2.0, 5.0, 2.0 }, new[] { 4 });
        var divC = AnomalyTensorOps.DivideColumn(pts, col);
        Assert.Equal(1.0, divC[1, 0], 12);
        Assert.Equal(2.0, divC[1, 1], 12);
        Assert.Equal(4.0, divC[2, 1], 12);

        // FirstArgMaxRows / FirstArgMinRows / LastArgMaxRows
        var m = new Tensor<double>(new[] { 1.0, 3.0, 3.0, 2.0, 5.0, 5.0, 5.0, 1.0 }, new[] { 2, 4 });
        var fam = AnomalyTensorOps.FirstArgMaxRows(m);
        Assert.Equal(new[] { 1, 0 }, fam.ToArray());
        var lam = AnomalyTensorOps.LastArgMaxRows(m);
        Assert.Equal(new[] { 2, 2 }, lam.ToArray());
        var fmin = AnomalyTensorOps.FirstArgMinRows(m);
        Assert.Equal(new[] { 0, 3 }, fmin.ToArray());

        // MinMaxIgnoringNaN
        var (mn, mx) = AnomalyTensorOps.MinMaxIgnoringNaN(new Vector<double>(new[] { double.NaN, 2.0, -3.0, double.NaN, 5.0 }));
        Assert.Equal(-3.0, mn, 12);
        Assert.Equal(5.0, mx, 12);

        // NormalizeToTrainingRange
        var norm = AnomalyTensorOps.NormalizeToTrainingRange(new Vector<double>(new[] { -1.0, 0.5, 2.0 }), 0.0, 1.0);
        Assert.Equal(new[] { 0.0, 0.5, 1.0 }, norm.ToArray());

        // ElementwiseMean
        var em = AnomalyTensorOps.ElementwiseMean(new List<Vector<double>>
        {
            new Vector<double>(new[] { 1.0, 2.0 }),
            new Vector<double>(new[] { 3.0, 6.0 })
        });
        Assert.Equal(new[] { 2.0, 4.0 }, em.ToArray());
    }

    // -------------------------------------------------------------------------
    // 6. SyntheticTensorOps parity tests
    // -------------------------------------------------------------------------

    [Fact]
    public void SyntheticTensorOps_DoubleAndFloat_Parity()
    {
        var x = new Tensor<double>(new[] { -2.0, 0.0, 3.0, double.NaN }, new[] { 4 });
        var relu = SyntheticTensorOps<double>.ReLU(x);
        Assert.Equal(new[] { 0.0, 0.0, 3.0, 0.0 }, relu.ToArray());

        var lrelu = SyntheticTensorOps<double>.LeakyReLU(new Tensor<double>(new[] { -2.0, 3.0 }, new[] { 2 }), 0.2);
        Assert.Equal(-0.4, lrelu.GetFlat(0), 12);
        Assert.Equal(3.0, lrelu.GetFlat(1), 12);

        var c1d = SyntheticTensorOps<double>.Concat1D(
            new Tensor<double>(new[] { 1.0, 2.0 }, new[] { 2 }),
            new Tensor<double>(new[] { 3.0 }, new[] { 1 }));
        Assert.Equal(new[] { 1.0, 2.0, 3.0 }, c1d.ToArray());

        var fitPad = SyntheticTensorOps<double>.FitLength(c1d, 5);
        Assert.Equal(new[] { 1.0, 2.0, 3.0, 0.0, 0.0 }, fitPad.ToArray());
        var fitTrunc = SyntheticTensorOps<double>.FitLength(c1d, 2);
        Assert.Equal(new[] { 1.0, 2.0 }, fitTrunc.ToArray());

        var truncInt = SyntheticTensorOps<double>.TruncateToInt(new Vector<double>(new[] { -1.9, 0.1, 2.8 }));
        Assert.Equal(new[] { -1, 0, 2 }, truncInt);

        var interleaved = SyntheticTensorOps<double>.InterleaveNormalPairs(
            new Tensor<double>(new[] { 1.0, 3.0 }, new[] { 2 }),
            new Tensor<double>(new[] { 2.0, 4.0 }, new[] { 2 }), 1, 3);
        Assert.Equal(new[] { 1, 3 }, interleaved.Shape.ToArray());
        Assert.Equal(new[] { 1.0, 2.0, 3.0 }, interleaved.ToArray());

        // GaussianCopula round-trip
        var col = new Tensor<double>(new[] { 30.0, 10.0, 50.0, 20.0, 40.0 }, new[] { 5 });
        var (z, sorted) = SyntheticTensorOps<double>.GaussianCopulaForward(col);
        Assert.Equal(new[] { 10.0, 20.0, 30.0, 40.0, 50.0 }, sorted.ToArray());
        // z = Phi^-1((rank + 1) / 6) at u = [3/6, 1/6, 5/6, 2/6, 4/6] (reference quantiles).
        double[] expectedZ = { 0.0, -0.9674215661017014, 0.9674215661017014, -0.43072729929545744, 0.43072729929545733 };
        for (int i = 0; i < 5; i++)
        {
            Assert.Equal(expectedZ[i], z.GetFlat(i), 9);
        }
        var inv = SyntheticTensorOps<double>.GaussianCopulaInverse(z, sorted);
        for (int i = 0; i < 5; i++)
        {
            Assert.Equal(col.GetFlat(i), inv.GetFlat(i), 5);
        }

        // GatherRows
        var data = new Tensor<double>(new[] { 1.0, 2.0, 3.0, 4.0, 5.0, 6.0 }, new[] { 3, 2 });
        var gathered = SyntheticTensorOps<double>.GatherRows(data, new[] { 2, 0 }, 3);
        Assert.Equal(new[] { 2, 3 }, gathered.Shape.ToArray());
        Assert.Equal(new[] { 5.0, 6.0, 0.0, 1.0, 2.0, 0.0 }, gathered.ToArray());
    }

    // -------------------------------------------------------------------------
    // 7. Micro-benchmark harness (median of 7 runs after 2 warmups)
    // -------------------------------------------------------------------------

    [Fact]
    public void Wave9_Benchmarks()
    {
        // 1. DistributionBase.LogGamma
        var lgRes = Measure(() =>
        {
            double acc = 0.0;
            for (int i = 1; i <= 50000; i++)
            {
                acc += DistributionProbe.EvalLogGamma(0.5 + (i & 255) * 0.1);
            }
            if (double.IsNaN(acc)) throw new InvalidOperationException();
        });
        _output.WriteLine($"BENCH|DistributionBase.LogGamma(50k)|{lgRes.MedianMs:F4}|{lgRes.AllocBytes}");

        // 2. ExplainerTensorOps.BilinearResize
        var map64 = new Tensor<double>(MakeRandomDoubles(64 * 64, 1), new[] { 64, 64 });
        var brRes = Measure(() =>
        {
            var r = ExplainerTensorOps<double>.BilinearResize(map64, 128, 128);
            if (r.Length == 0) throw new InvalidOperationException();
        });
        _output.WriteLine($"BENCH|ExplainerTensorOps.BilinearResize(64->128)|{brRes.MedianMs:F4}|{brRes.AllocBytes}");

        // 3. ExplainerTensorOps.StableDescendingOrder
        var sdoTensor = new Tensor<double>(MakeRandomDoubles(4096, 2), new[] { 4096 });
        var sdoRes = Measure(() =>
        {
            var o = ExplainerTensorOps<double>.StableDescendingOrder(sdoTensor);
            if (o.Length == 0) throw new InvalidOperationException();
        });
        _output.WriteLine($"BENCH|ExplainerTensorOps.StableDescendingOrder(4096)|{sdoRes.MedianMs:F4}|{sdoRes.AllocBytes}");

        // 4. ExplainerTensorOps.FirstArgMaxAbove
        var famVec = new Vector<double>(MakeRandomDoubles(8192, 3));
        var famRes = Measure(() =>
        {
            int idx = ExplainerTensorOps<double>.FirstArgMaxAbove(famVec, -10.0);
            if (idx < -1) throw new InvalidOperationException();
        });
        _output.WriteLine($"BENCH|ExplainerTensorOps.FirstArgMaxAbove(8192)|{famRes.MedianMs:F4}|{famRes.AllocBytes}");

        // 5. SegmentationTensorOps.WeightedChannelSum
        var segFeat = new Tensor<double>(MakeRandomDoubles(32 * 64 * 64, 4), new[] { 32, 64, 64 });
        var segW = MakeRandomDoubles(32, 5);
        var wcsRes = Measure(() =>
        {
            var r = SegmentationTensorOps.WeightedChannelSum(segFeat, segW);
            if (r.Length == 0) throw new InvalidOperationException();
        });
        _output.WriteLine($"BENCH|SegmentationTensorOps.WeightedChannelSum(32x64x64)|{wcsRes.MedianMs:F4}|{wcsRes.AllocBytes}");

        // 6. SegmentationTensorOps.LabelConnectedComponents
        var ccRng = new Random(6);
        var ccData = new double[128 * 128];
        for (int i = 0; i < ccData.Length; i++) ccData[i] = ccRng.NextDouble() > 0.55 ? 1.0 : 0.0;
        var ccMap = new Tensor<double>(ccData, new[] { 128, 128 });
        var lccRes = Measure(() =>
        {
            var (_, cnt) = SegmentationTensorOps.LabelConnectedComponents(ccMap, 1);
            if (cnt < 0) throw new InvalidOperationException();
        });
        _output.WriteLine($"BENCH|SegmentationTensorOps.LabelConnectedComponents(128x128)|{lccRes.MedianMs:F4}|{lccRes.AllocBytes}");

        // 7. SegmentationTensorOps.GaussianMask
        var gmRes = Measure(() =>
        {
            var g = SegmentationTensorOps.GaussianMask<double>(128, 128, 64.0, 64.0, 15.0);
            if (g.Length == 0) throw new InvalidOperationException();
        });
        _output.WriteLine($"BENCH|SegmentationTensorOps.GaussianMask(128x128)|{gmRes.MedianMs:F4}|{gmRes.AllocBytes}");

        // 8. SegmentationTensorOps.PixelAffinity
        var segFeat2 = new Tensor<double>(MakeRandomDoubles(32 * 64 * 64, 7), new[] { 32, 64, 64 });
        var paRes = Measure(() =>
        {
            var a = SegmentationTensorOps.PixelAffinity(segFeat, segFeat2);
            if (a.Length == 0) throw new InvalidOperationException();
        });
        _output.WriteLine($"BENCH|SegmentationTensorOps.PixelAffinity(32x64x64)|{paRes.MedianMs:F4}|{paRes.AllocBytes}");

        // 9. SafetyTensorOps.AutocorrelationPitch
        var audioFrames = new Tensor<double>(MakeRandomDoubles(8 * 256, 8), new[] { 8, 256 });
        var apRes = Measure(() =>
        {
            var p = SafetyTensorOps<double>.AutocorrelationPitch(audioFrames, 16000, 128);
            if (p.Length == 0) throw new InvalidOperationException();
        });
        _output.WriteLine($"BENCH|SafetyTensorOps.AutocorrelationPitch(8x256)|{apRes.MedianMs:F4}|{apRes.AllocBytes}");

        // 10. SafetyTensorOps.ZeroCrossings
        var zcFrames = new Tensor<double>(MakeRandomDoubles(32 * 512, 9), new[] { 32, 512 });
        var zcRes = Measure(() =>
        {
            var z = SafetyTensorOps<double>.ZeroCrossings(zcFrames, false);
            if (z.Length == 0) throw new InvalidOperationException();
        });
        _output.WriteLine($"BENCH|SafetyTensorOps.ZeroCrossings(32x512)|{zcRes.MedianMs:F4}|{zcRes.AllocBytes}");

        // 11. SafetyTensorOps.DecodeCharCodes
        var charVec = new Vector<double>(MakeRandomDoubles(4096, 10, 32.0, 126.0));
        var dccRes = Measure(() =>
        {
            var s = SafetyTensorOps<double>.DecodeCharCodes(charVec);
            if (s.Length == 0) throw new InvalidOperationException();
        });
        _output.WriteLine($"BENCH|SafetyTensorOps.DecodeCharCodes(4096)|{dccRes.MedianMs:F4}|{dccRes.AllocBytes}");

        // 12. AnomalyTensorOps.KMeansUpdate
        var kmPts = new Tensor<double>(MakeRandomDoubles(1024 * 32, 11), new[] { 1024, 32 });
        var kmRng = new Random(12);
        var kmAssign = new int[1024];
        for (int i = 0; i < 1024; i++) kmAssign[i] = kmRng.Next(16);
        var kmRes = Measure(() =>
        {
            var c = AnomalyTensorOps.KMeansUpdate(kmPts, kmAssign, 16, new Random(13));
            if (c.Length == 0) throw new InvalidOperationException();
        });
        _output.WriteLine($"BENCH|AnomalyTensorOps.KMeansUpdate(1024x32,k=16)|{kmRes.MedianMs:F4}|{kmRes.AllocBytes}");

        // 13. AnomalyTensorOps.PairwiseSquaredDistances
        var pwX = new Tensor<double>(MakeRandomDoubles(128 * 32, 14), new[] { 128, 32 });
        var pwY = new Tensor<double>(MakeRandomDoubles(128 * 32, 15), new[] { 128, 32 });
        var pwRes = Measure(() =>
        {
            var d = AnomalyTensorOps.PairwiseSquaredDistances(pwX, pwY);
            if (d.Length == 0) throw new InvalidOperationException();
        });
        _output.WriteLine($"BENCH|AnomalyTensorOps.PairwiseSquaredDistances(128x32)|{pwRes.MedianMs:F4}|{pwRes.AllocBytes}");

        // 14. AnomalyTensorOps.FirstArgMaxRows
        var amMat = new Tensor<double>(MakeRandomDoubles(128 * 256, 16), new[] { 128, 256 });
        var amRes = Measure(() =>
        {
            var idx = AnomalyTensorOps.FirstArgMaxRows(amMat);
            if (idx.Length == 0) throw new InvalidOperationException();
        });
        _output.WriteLine($"BENCH|AnomalyTensorOps.FirstArgMaxRows(128x256)|{amRes.MedianMs:F4}|{amRes.AllocBytes}");

        // 15. SyntheticTensorOps.ReLU & GaussianCopulaForward
        var synX = new Tensor<double>(MakeRandomDoubles(16384, 17), new[] { 16384 });
        var reluRes = Measure(() =>
        {
            var r = SyntheticTensorOps<double>.ReLU(synX);
            if (r.Length == 0) throw new InvalidOperationException();
        });
        _output.WriteLine($"BENCH|SyntheticTensorOps.ReLU(16384)|{reluRes.MedianMs:F4}|{reluRes.AllocBytes}");

        var copX = new Tensor<double>(MakeRandomDoubles(4096, 18), new[] { 4096 });
        var copRes = Measure(() =>
        {
            var (z, s) = SyntheticTensorOps<double>.GaussianCopulaForward(copX);
            if (z.Length == 0 || s.Length == 0) throw new InvalidOperationException();
        });
        _output.WriteLine($"BENCH|SyntheticTensorOps.GaussianCopulaForward(4096)|{copRes.MedianMs:F4}|{copRes.AllocBytes}");
    }
}
