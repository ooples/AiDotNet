using System;
using System.Collections.Generic;
using System.Diagnostics;
using AiDotNet.Augmentation;
using AiDotNet.Augmentation.Image;
using AiDotNet.Clustering.Base;
using AiDotNet.Clustering.DistanceMetrics;
using AiDotNet.KnowledgeDistillation;
using AiDotNet.LinearAlgebra;
using AiDotNet.Preprocessing;
using AiDotNet.Preprocessing.Scalers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNetTests.UnitTests.Performance;

public class BaseClassWave4HotpathTests
{
    private readonly ITestOutputHelper _output;

    public BaseClassWave4HotpathTests(ITestOutputHelper output)
    {
        _output = output;
    }

    private sealed class CustomL1Metric : DistanceMetricBase<double>
    {
        public override string Name => "CustomL1";

        public override double Compute(Vector<double> a, Vector<double> b)
        {
            double sum = 0.0;
            for (int i = 0; i < a.Length; i++)
            {
                sum += Math.Abs(a[i] - b[i]);
            }
            return sum;
        }
    }

    private sealed class AsymmetricTestMetric : DistanceMetricBase<double>
    {
        public override string Name => "Asym";

        public override double Compute(Vector<double> a, Vector<double> b)
            => a[0] * 10.0 + b[0];
    }

    private sealed class SimpleMatrixDistillationStrategy : DistillationStrategyBase<double>
    {
        public SimpleMatrixDistillationStrategy() : base(temperature: 2.0, alpha: 0.5)
        {
        }

        public override double ComputeLoss(Matrix<double> student, Matrix<double> teacher, Matrix<double>? labels = null)
        {
            double sum = 0.0;
            for (int r = 0; r < student.Rows; r++)
            {
                for (int c = 0; c < student.Columns; c++)
                {
                    double d = student[r, c] - teacher[r, c];
                    sum += d * d;
                    if (labels is not null)
                    {
                        sum += labels[r, c] * student[r, c];
                    }
                }
            }
            return sum / Math.Max(1, student.Rows);
        }

        public override Matrix<double> ComputeGradient(Matrix<double> student, Matrix<double> teacher, Matrix<double>? labels = null)
        {
            var g = new Matrix<double>(student.Rows, student.Columns);
            double invR = 1.0 / Math.Max(1, student.Rows);
            for (int r = 0; r < student.Rows; r++)
            {
                for (int c = 0; c < student.Columns; c++)
                {
                    double v = 2.0 * (student[r, c] - teacher[r, c]);
                    if (labels is not null)
                    {
                        v += labels[r, c];
                    }
                    g[r, c] = v * invR;
                }
            }
            return g;
        }
    }

    private sealed class IdentityAugmentation : AugmentationBase<double, double[]>
    {
        public IdentityAugmentation(double probability = 1.0) : base(probability)
        {
        }

        protected override double[] ApplyAugmentation(double[] data, AugmentationContext<double> context) => data;
    }

    private sealed class IdentitySpatialAugmentation : SpatialAugmentationBase<double, double[]>
    {
        private static readonly IDictionary<string, object> EmptyParams = new Dictionary<string, object>();

        protected override (double[] data, IDictionary<string, object> parameters) ApplyWithTransformParams(double[] data, AugmentationContext<double> context)
            => (data, EmptyParams);

        protected override BoundingBox<double> TransformBoundingBox(BoundingBox<double> box, IDictionary<string, object> transformParams, AugmentationContext<double> context)
            => box;

        protected override Keypoint<double> TransformKeypoint(Keypoint<double> keypoint, IDictionary<string, object> transformParams, AugmentationContext<double> context)
            => keypoint;

        protected override SegmentationMask<double> TransformMask(SegmentationMask<double> mask, IDictionary<string, object> transformParams, AugmentationContext<double> context)
            => mask;
    }

    private static (double MedianMs, long AllocBytes) Measure(Action action, int warmup = 2, int runs = 7)
    {
        for (int i = 0; i < warmup; i++)
        {
            action();
        }

        var times = new double[runs];
        var allocs = new long[runs];
        for (int r = 0; r < runs; r++)
        {
            long a0 = GetThreadAllocatedBytes();
            long t0 = Stopwatch.GetTimestamp();
            action();
            long t1 = Stopwatch.GetTimestamp();
            long a1 = GetThreadAllocatedBytes();
            times[r] = (t1 - t0) * 1000.0 / Stopwatch.Frequency;
            allocs[r] = a1 - a0;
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

    [Fact]
    public void ScalerTensorOps_Parity_AffineMomentsMinMaxClipAndHelpers()
    {
        // Double ShiftThenScale / ScaleThenShift with NaN
        var data = new Matrix<double>(new double[,]
        {
            { 1.0, double.NaN, 10.0 },
            { 3.0, 4.0, 20.0 },
            { 5.0, 8.0, 30.0 }
        });
        var shift = new Vector<double>(new[] { 1.0, 2.0, 10.0 });
        var scale = new Vector<double>(new[] { 2.0, 4.0, 5.0 });

        var scaled = ScalerTensorOps.ShiftThenScale(data, shift, scale);
        Assert.Equal(0.0, scaled[0, 0], 12);
        Assert.True(double.IsNaN(scaled[0, 1]));
        Assert.Equal(0.0, scaled[0, 2], 12);
        Assert.Equal(1.0, scaled[1, 0], 12);
        Assert.Equal(0.5, scaled[1, 1], 12);
        Assert.Equal(2.0, scaled[1, 2], 12);
        Assert.Equal(2.0, scaled[2, 0], 12);
        Assert.Equal(1.5, scaled[2, 1], 12);
        Assert.Equal(4.0, scaled[2, 2], 12);

        var restored = ScalerTensorOps.ScaleThenShift(scaled, scale, shift);
        Assert.Equal(1.0, restored[0, 0], 12);
        Assert.True(double.IsNaN(restored[0, 1]));
        Assert.Equal(30.0, restored[2, 2], 12);

        // Float ShiftThenScale / ScaleThenShift
        var fData = new Matrix<float>(new float[,] { { 2f, 4f }, { 6f, float.NaN } });
        var fShift = new Vector<float>(new[] { 1f, 2f });
        var fScale = new Vector<float>(new[] { 2f, 2f });
        var fScaled = ScalerTensorOps.ShiftThenScale(fData, fShift, fScale);
        Assert.Equal(0.5f, fScaled[0, 0], 6);
        Assert.Equal(1.0f, fScaled[0, 1], 6);
        Assert.Equal(2.5f, fScaled[1, 0], 6);
        Assert.True(float.IsNaN(fScaled[1, 1]));
        var fRestored = ScalerTensorOps.ScaleThenShift(fScaled, fScale, fShift);
        Assert.Equal(2f, fRestored[0, 0], 6);
        Assert.True(float.IsNaN(fRestored[1, 1]));

        // Empty & column mismatch
        var empty = new Matrix<double>(0, 3);
        Assert.Equal(0, ScalerTensorOps.ShiftThenScale(empty, shift, scale).Rows);
        Assert.Equal(0, ScalerTensorOps.ScaleThenShift(empty, scale, shift).Rows);
        Assert.Throws<ArgumentException>(() => ScalerTensorOps.ShiftThenScale(new Matrix<double>(2, 2), shift, scale));

        // NanColumnMoments: col0 normal, col1 with NaN, col2 constant, col3 all-NaN
        var momData = new Tensor<double>(new double[]
        {
            1.0, double.NaN, 7.0, double.NaN,
            3.0, 2.0,        7.0, double.NaN,
            5.0, 6.0,        7.0, double.NaN,
            7.0, double.NaN, 7.0, double.NaN
        }, new[] { 4, 4 });

        var (mean, std, constant) = ScalerTensorOps.NanColumnMoments(momData);
        Assert.Equal(4.0, mean[0], 12);
        Assert.Equal(Math.Sqrt(5.0), std[0], 12);
        Assert.Equal(0.0, constant[0]);

        Assert.Equal(4.0, mean[1], 12);
        Assert.Equal(2.0, std[1], 12);
        Assert.Equal(0.0, constant[1]);

        Assert.Equal(7.0, mean[2], 12);
        Assert.Equal(0.0, std[2], 12);
        Assert.Equal(1.0, constant[2]);

        Assert.True(double.IsNaN(mean[3]));
        Assert.Equal(0.0, std[3]);

        // Float constant column (must accumulate in double)
        var fConst = new Tensor<float>(new float[] { 0.1f, 0.1f, 0.1f, 0.1f, 0.1f, 0.1f, 0.1f, 0.1f }, new[] { 8, 1 });
        var (fm, fs, fc) = ScalerTensorOps.NanColumnMoments(fConst);
        Assert.Equal(0.1f, fm[0], 6);
        Assert.Equal(0.0f, fs[0], 6);
        Assert.Equal(1.0f, fc[0]);

        // NanColumnCount, NanColumnMin, NanColumnMax
        var cnt = ScalerTensorOps.NanColumnCount(momData);
        Assert.Equal(4.0, cnt[0]);
        Assert.Equal(2.0, cnt[1]);
        Assert.Equal(4.0, cnt[2]);
        Assert.Equal(0.0, cnt[3]);

        var mins = ScalerTensorOps.NanColumnMin(momData);
        var maxs = ScalerTensorOps.NanColumnMax(momData);
        Assert.Equal(1.0, mins[0]);
        Assert.Equal(7.0, maxs[0]);
        Assert.Equal(2.0, mins[1]);
        Assert.Equal(6.0, maxs[1]);
        Assert.Equal(double.MaxValue, mins[3]);
        Assert.Equal(double.MinValue, maxs[3]);

        // ClipColumns with NaN passthrough
        var clipIn = new Tensor<double>(new double[] { -5.0, 2.0, 10.0, double.NaN }, new[] { 2, 2 });
        var clipped = ScalerTensorOps.ClipColumns(
            clipIn,
            new Vector<double>(new[] { 0.0, 1.0 }),
            new Vector<double>(new[] { 3.0, 5.0 }));
        Assert.Equal(0.0, clipped[0, 0]);
        Assert.Equal(2.0, clipped[0, 1]);
        Assert.Equal(3.0, clipped[1, 0]);
        Assert.True(double.IsNaN(clipped[1, 1]));

        // FilledVector, ColumnMask, CountPerColumn
        var fv = ScalerTensorOps.FilledVector(4, 3.5);
        Assert.Equal(new[] { 3.5, 3.5, 3.5, 3.5 }, fv.ToArray());
        var cm = ScalerTensorOps.ColumnMask<double>(4, new[] { 1, 3 });
        Assert.Equal(new[] { 0.0, 1.0, 0.0, 1.0 }, cm.ToArray());
        var cpc = ScalerTensorOps.CountPerColumn(new Tensor<double>(new double[] { 1, 0, 1, 1, 0, 0 }, new[] { 3, 2 }));
        Assert.Equal(new[] { 2, 1 }, cpc);
    }

    [Fact]
    public void PreprocessingTensorOps_Parity_StableOrderArgMaxSelectAndHelpers()
    {
        // StableOrder with ties and NaN (NaN always last)
        var vals = new Tensor<double>(new double[] { 3.0, double.NaN, 1.0, 3.0, -2.0, 1.0 }, new[] { 6 });
        Assert.Equal(new[] { 4, 2, 5, 0, 3, 1 }, PreprocessingTensorOps.StableOrder(vals, descending: false, lastAmongTies: false));
        Assert.Equal(new[] { 4, 5, 2, 3, 0, 1 }, PreprocessingTensorOps.StableOrder(vals, descending: false, lastAmongTies: true));
        Assert.Equal(new[] { 0, 3, 2, 5, 4, 1 }, PreprocessingTensorOps.StableOrder(vals, descending: true, lastAmongTies: false));
        Assert.Equal(new[] { 3, 0, 5, 2, 4, 1 }, PreprocessingTensorOps.StableOrder(vals, descending: true, lastAmongTies: true));
        Assert.Empty(PreprocessingTensorOps.StableOrder(new Tensor<double>(new[] { 0 }), descending: false));

        // FirstArgMax
        Assert.Equal(0, PreprocessingTensorOps.FirstArgMax(vals));
        Assert.Equal(2, PreprocessingTensorOps.FirstArgMax(new Tensor<double>(new double[] { double.NaN, -5.0, -1.0, -1.0 }, new[] { 4 })));
        Assert.Equal(0, PreprocessingTensorOps.FirstArgMax(new Tensor<double>(new double[] { double.NaN, double.NaN }, new[] { 2 })));
        Assert.Equal(1, PreprocessingTensorOps.FirstArgMax(new Tensor<float>(new float[] { float.NaN, 4f, 4f }, new[] { 3 })));

        // SelectColumns / SelectRows / SelectElements
        var mat = new Matrix<double>(new double[,] { { 1, 2, 3 }, { 4, 5, 6 } });
        var cols = PreprocessingTensorOps.SelectColumns(mat, new[] { 2, 0 });
        Assert.Equal(3.0, cols[0, 0]);
        Assert.Equal(1.0, cols[0, 1]);
        Assert.Equal(6.0, cols[1, 0]);
        Assert.Equal(4.0, cols[1, 1]);

        var rows = PreprocessingTensorOps.SelectRows(mat, new[] { 1, 1, 0 });
        Assert.Equal(3, rows.Rows);
        Assert.Equal(4.0, rows[0, 0]);
        Assert.Equal(1.0, rows[2, 0]);

        var elems = PreprocessingTensorOps.SelectElements(new Vector<double>(new[] { 10.0, 20.0, 30.0 }), new[] { 2, 0 });
        Assert.Equal(new[] { 30.0, 10.0 }, elems.ToArray());

        // FirstNonZeroPerRow
        var mask = new Tensor<double>(new double[]
        {
            0, 0, 1, 1,
            0, 0, 0, 0,
            1, 0, 0, 0
        }, new[] { 3, 4 });
        Assert.Equal(new[] { 2, 4, 0 }, PreprocessingTensorOps.FirstNonZeroPerRow(mask));

        // ClassLabels (ties to even)
        var target = new Vector<double>(new[] { 2.5, 1.5, -1.2, 2.0, 0.4, -0.9 });
        var labels = PreprocessingTensorOps.ClassLabels(target, out var classes, out var classIndex);
        Assert.Equal(new[] { 2, 2, -1, 2, 0, -1 }, labels);
        Assert.Equal(new[] { -1, 0, 2 }, classes);
        Assert.Equal(new[] { 2, 2, 0, 2, 1, 0 }, classIndex);

        // RowNorms (incl. zero row and overflow-safe 1e200)
        var rnIn = new Tensor<double>(new double[]
        {
            3.0, 4.0,
            0.0, 0.0,
            3e200, 4e200
        }, new[] { 3, 2 });
        var rn = PreprocessingTensorOps.RowNorms(rnIn);
        Assert.Equal(5.0, rn[0], 12);
        Assert.Equal(0.0, rn[1], 12);
        Assert.Equal(5e200, rn[2], 1e186);
    }

    [Fact]
    public void ClusteringTensorOps_Parity_DistancesArgMinSamplingAndConversions()
    {
        // ContainsNonFinite
        Assert.False(ClusteringTensorOps.ContainsNonFinite(new Matrix<double>(new double[,] { { 1, 2 }, { 3, 4 } })));
        Assert.True(ClusteringTensorOps.ContainsNonFinite(new Matrix<double>(new double[,] { { 1, double.NaN } })));
        Assert.True(ClusteringTensorOps.ContainsNonFinite(new Matrix<double>(new double[,] { { double.PositiveInfinity, 0 } })));
        Assert.False(ClusteringTensorOps.ContainsNonFinite(new Matrix<double>(0, 0)));

        // Row distances
        var a = new Tensor<double>(new double[] { 0, 0, 1, 2 }, new[] { 2, 2 });
        var b = new Tensor<double>(new double[] { 3, 4, 4, -2 }, new[] { 2, 2 });
        Assert.Equal(new[] { 25.0, 25.0 }, ClusteringTensorOps.RowSquaredEuclidean(a, b).ToArray());
        Assert.Equal(new[] { 5.0, 5.0 }, ClusteringTensorOps.RowEuclidean(a, b).ToArray());
        Assert.Equal(new[] { 7.0, 7.0 }, ClusteringTensorOps.RowManhattan(a, b).ToArray());
        Assert.Equal(new[] { 4.0, 4.0 }, ClusteringTensorOps.RowChebyshev(a, b).ToArray());

        // Overflow-safe RowEuclidean
        var bigA = new Tensor<double>(new double[] { 0, 0 }, new[] { 1, 2 });
        var bigB = new Tensor<double>(new double[] { 3e200, 4e200 }, new[] { 1, 2 });
        Assert.Equal(5e200, ClusteringTensorOps.RowEuclidean(bigA, bigB)[0], 1e186);

        // NearestRowIndices (ties -> first, NaN skipped)
        var pts = new Matrix<double>(new double[,] { { 0, 0 }, { 10, 10 }, { 5, 5 } });
        var centers = new Matrix<double>(new double[,] { { double.NaN, 0 }, { 0, 0 }, { 10, 10 }, { 0, 0 } });
        Assert.Equal(new[] { 1, 2, 1 }, ClusteringTensorOps.NearestRowIndices(pts, centers));
        Assert.Empty(ClusteringTensorOps.NearestRowIndices(new Matrix<double>(0, 2), centers));

        // ArgMinRows, ArgMin, ArgMax (NaN never chosen for ArgMin)
        var amMat = new Matrix<double>(new double[,]
        {
            { double.NaN, 5.0, 2.0, 2.0 },
            { 1.0, 0.0, 3.0, double.NaN }
        });
        Assert.Equal(new[] { 2, 1 }, ClusteringTensorOps.ArgMinRows(amMat));
        Assert.Equal(2, ClusteringTensorOps.ArgMin(new Vector<double>(new[] { double.NaN, 3.0, 1.0, 1.0 })));
        Assert.Equal(1, ClusteringTensorOps.ArgMax(new Vector<double>(new[] { 1.0, 5.0, 5.0, 2.0 })));

        // SampleProportionalOrNone / Many determinism
        var weights = new Vector<double>(new[] { 0.0, 2.0, 3.0, 5.0 });
        var r1 = new Random(123);
        var r2 = new Random(123);
        var draws = ClusteringTensorOps.SampleProportionalMany(weights, r1, 5);
        for (int i = 0; i < 5; i++)
        {
            Assert.Equal(ClusteringTensorOps.SampleProportional(weights, r2), draws[i]);
        }
        Assert.Equal(-1, ClusteringTensorOps.SampleProportionalOrNone(new Vector<double>(0), new Random(1)));

        // ToIntArray / FromIntArray
        var ints = ClusteringTensorOps.ToIntArray(new Vector<double>(new[] { 1.9, -0.1, 0.0, 3.0 }));
        Assert.Equal(new[] { 1, -1, 0, 3 }, ints);
        Assert.Equal(new[] { 1.0, -1.0, 0.0, 3.0 }, ClusteringTensorOps.FromIntArray<double>(ints).ToArray());
    }

    [Fact]
    public void DistanceMetricBase_DistillationStrategyBase_And_AugmentationBase_Parity()
    {
        // DistanceMetricBase
        var l1 = new CustomL1Metric();
        var pts = new Matrix<double>(new double[,] { { 0, 0 }, { 1, 2 }, { 4, 6 } });
        var pw = l1.ComputePairwise(pts);
        Assert.Equal(0.0, pw[0, 0], 12);
        Assert.Equal(3.0, pw[0, 1], 12);
        Assert.Equal(3.0, pw[1, 0], 12);
        Assert.Equal(7.0, pw[1, 2], 12);
        Assert.Equal(7.0, pw[2, 1], 12);

        // Asymmetric metric mirrors upper triangle and zeros diagonal
        var asym = new AsymmetricTestMetric();
        var pwa = asym.ComputePairwise(new Matrix<double>(new double[,] { { 1 }, { 2 }, { 5 } }));
        Assert.Equal(0.0, pwa[0, 0]);
        Assert.Equal(0.0, pwa[1, 1]);
        Assert.Equal(12.0, pwa[0, 1]);
        Assert.Equal(12.0, pwa[1, 0]);
        Assert.Equal(25.0, pwa[1, 2]);
        Assert.Equal(25.0, pwa[2, 1]);

        // DistillationStrategyBase
        var strat = new SimpleMatrixDistillationStrategy();
        var stu = new Tensor<double>(new double[] { 1, 2, 3, 4 }, new[] { 2, 2 });
        var tea = new Tensor<double>(new double[] { 1, 1, 2, 4 }, new[] { 2, 2 });
        var idx = new Tensor<int>(new[] { 1, 0 }, new[] { 2 });
        var loss = strat.ComputeLossTensor(stu, tea, trueLabelIndices: idx);
        // row0: (0 + 1) + 2 = 3; row1: (1 + 0) + 3 = 4; mean = 3.5
        Assert.Equal(3.5, loss.GetFlat(0), 12);
        Assert.Throws<ArgumentOutOfRangeException>(() =>
            strat.ComputeLossTensor(stu, tea, trueLabelIndices: new Tensor<int>(new[] { 0, 5 }, new[] { 2 })));

        // AugmentationBase disabled with null context & event subscription
        var aug = new IdentityAugmentation { IsEnabled = false };
        var arr = new double[] { 1.0, 2.0 };
        Assert.Same(arr, aug.Apply(arr, null));
        int events = 0;
        aug.OnAugmentationApplied += (_, e) => { events++; Assert.False(e.WasApplied); };
        Assert.Same(arr, aug.Apply(arr, null));
        Assert.Equal(1, events);

        // SpatialAugmentationBase bounding box compaction
        var spatial = new IdentitySpatialAugmentation();
        var sample = new AugmentedSample<double, double[]>(arr)
        {
            BoundingBoxes = new List<BoundingBox<double>>
            {
                new(0, 0, 10, 10),
                new(5, 5, 5, 5),
                new(1, 2, 8, 9)
            }
        };
        var outSample = spatial.ApplyWithTargets(sample, new AugmentationContext<double>(isTraining: true));
        Assert.NotNull(outSample.BoundingBoxes);
        Assert.Equal(2, outSample.BoundingBoxes.Count);
        Assert.Equal(10.0, outSample.BoundingBoxes[0].X2);
        Assert.Equal(8.0, outSample.BoundingBoxes[1].X2);
    }

    [Fact]
    public void Benchmark_Wave4BaseClassHotpaths()
    {
        var rng = new Random(42);

        // 1. ScalerTensorOps (1024 x 64 double matrix = 65,536 elements)
        int rows = 1024;
        int cols = 64;
        var sData = new Matrix<double>(rows, cols);
        var sSpan = sData.AsWritableSpan();
        for (int i = 0; i < sSpan.Length; i++) sSpan[i] = (i % 97 == 0) ? double.NaN : rng.NextDouble() * 100.0 - 50.0;
        var sShift = new Vector<double>(cols);
        var sScale = new Vector<double>(cols);
        var sLow = new Vector<double>(cols);
        var sHigh = new Vector<double>(cols);
        for (int j = 0; j < cols; j++)
        {
            sShift[j] = rng.NextDouble();
            sScale[j] = rng.NextDouble() + 0.5;
            sLow[j] = -20.0;
            sHigh[j] = 20.0;
        }
        var sTensor = Tensor<double>.FromMatrix(sData);

        var scShift = Measure(() => { for (int i = 0; i < 20; i++) _ = ScalerTensorOps.ShiftThenScale(sData, sShift, sScale); });
        var scMom = Measure(() => { for (int i = 0; i < 10; i++) _ = ScalerTensorOps.NanColumnMoments(sTensor); });
        var scMin = Measure(() => { for (int i = 0; i < 20; i++) _ = ScalerTensorOps.NanColumnMin(sTensor); });
        var scClip = Measure(() => { for (int i = 0; i < 20; i++) _ = ScalerTensorOps.ClipColumns(sTensor, sLow, sHigh); });

        // 2. PreprocessingTensorOps
        var pVec = new Tensor<double>(new[] { 16384 });
        var pSpan = pVec.AsWritableSpan();
        for (int i = 0; i < pSpan.Length; i++) pSpan[i] = rng.NextDouble();
        var ppArgMax = Measure(() => { for (int i = 0; i < 50; i++) _ = PreprocessingTensorOps.FirstArgMax(pVec); });
        var ppOrder = Measure(() => { for (int i = 0; i < 10; i++) _ = PreprocessingTensorOps.StableOrder(pVec, descending: true); });

        var selCols = new int[32];
        for (int j = 0; j < 32; j++) selCols[j] = j * 2;
        var ppSelCols = Measure(() => { for (int i = 0; i < 20; i++) _ = PreprocessingTensorOps.SelectColumns(sData, selCols); });

        var maskTensor = new Tensor<double>(new[] { 2048, 32 });
        var mSpan = maskTensor.AsWritableSpan();
        for (int r = 0; r < 2048; r++) mSpan[r * 32 + (r % 32)] = 1.0;
        var ppFirstNz = Measure(() => { for (int i = 0; i < 20; i++) _ = PreprocessingTensorOps.FirstNonZeroPerRow(maskTensor); });

        var lblVec = new Vector<double>(16384);
        for (int i = 0; i < 16384; i++) lblVec[i] = rng.Next(0, 10) + 0.1;
        var ppLabels = Measure(() => { for (int i = 0; i < 20; i++) _ = PreprocessingTensorOps.ClassLabels(lblVec, out _, out _); });

        var ppNorms = Measure(() => { for (int i = 0; i < 20; i++) _ = PreprocessingTensorOps.RowNorms(sTensor); });

        // 3. ClusteringTensorOps
        var cPts = new Matrix<double>(256, 32);
        var cCenters = new Matrix<double>(16, 32);
        var cpSpan = cPts.AsWritableSpan();
        for (int i = 0; i < cpSpan.Length; i++) cpSpan[i] = rng.NextDouble();
        var ccSpan = cCenters.AsWritableSpan();
        for (int i = 0; i < ccSpan.Length; i++) ccSpan[i] = rng.NextDouble();
        var clNearest = Measure(() => { for (int i = 0; i < 20; i++) _ = ClusteringTensorOps.NearestRowIndices(cPts, cCenters); });
        var clFinite = Measure(() => { for (int i = 0; i < 200; i++) _ = ClusteringTensorOps.ContainsNonFinite(cPts); });
        var clArgMin = Measure(() => { for (int i = 0; i < 20; i++) _ = ClusteringTensorOps.ArgMinRows(sData); });

        var wVec = new Vector<double>(4096);
        for (int i = 0; i < 4096; i++) wVec[i] = rng.NextDouble() + 0.01;
        var clSample = Measure(() => { for (int i = 0; i < 20; i++) _ = ClusteringTensorOps.SampleProportionalMany(wVec, new Random(7), 64); });

        var cTensorA = Tensor<double>.FromMatrix(cPts);
        var cTensorB = Tensor<double>.FromMatrix(cPts);
        var clRowEuc = Measure(() => { for (int i = 0; i < 50; i++) _ = ClusteringTensorOps.RowEuclidean(cTensorA, cTensorB); });

        // 4. DistanceMetricBase
        var dmPts = new Matrix<double>(64, 16);
        var dmSpan = dmPts.AsWritableSpan();
        for (int i = 0; i < dmSpan.Length; i++) dmSpan[i] = rng.NextDouble();
        var l1 = new CustomL1Metric();
        var dmPw = Measure(() => { for (int i = 0; i < 5; i++) _ = l1.ComputePairwise(dmPts); });

        // 5. DistillationStrategyBase
        var strat = new SimpleMatrixDistillationStrategy();
        var dStu = new Tensor<double>(new[] { 128, 256 });
        var dTea = new Tensor<double>(new[] { 128, 256 });
        var dIdx = new Tensor<int>(new[] { 128 });
        var dsSpan = dStu.AsWritableSpan();
        var dtSpan = dTea.AsWritableSpan();
        var diSpan = dIdx.AsWritableSpan();
        for (int i = 0; i < dsSpan.Length; i++) { dsSpan[i] = rng.NextDouble(); dtSpan[i] = rng.NextDouble(); }
        for (int i = 0; i < 128; i++) diSpan[i] = i % 256;
        var kdLoss = Measure(() => { for (int i = 0; i < 20; i++) _ = strat.ComputeLossTensor(dStu, dTea, trueLabelIndices: dIdx); });

        // 6. AugmentationBase
        var aug = new IdentityAugmentation { IsEnabled = false };
        var dummyArr = new double[] { 1.0 };
        var augDisabled = Measure(() => { for (int i = 0; i < 10000; i++) _ = aug.Apply(dummyArr, null); });

        _output.WriteLine($"BENCH_RESULT|ScalerShiftThenScale(20x,1024x64)|{scShift.MedianMs:F3} ms|{scShift.AllocBytes:N0} B");
        _output.WriteLine($"BENCH_RESULT|ScalerNanColumnMoments(10x,1024x64)|{scMom.MedianMs:F3} ms|{scMom.AllocBytes:N0} B");
        _output.WriteLine($"BENCH_RESULT|ScalerNanColumnMin(20x,1024x64)|{scMin.MedianMs:F3} ms|{scMin.AllocBytes:N0} B");
        _output.WriteLine($"BENCH_RESULT|ScalerClipColumns(20x,1024x64)|{scClip.MedianMs:F3} ms|{scClip.AllocBytes:N0} B");
        _output.WriteLine($"BENCH_RESULT|PreprocFirstArgMax(50x,16K)|{ppArgMax.MedianMs:F3} ms|{ppArgMax.AllocBytes:N0} B");
        _output.WriteLine($"BENCH_RESULT|PreprocStableOrder(10x,16K)|{ppOrder.MedianMs:F3} ms|{ppOrder.AllocBytes:N0} B");
        _output.WriteLine($"BENCH_RESULT|PreprocSelectColumns(20x,1024x32)|{ppSelCols.MedianMs:F3} ms|{ppSelCols.AllocBytes:N0} B");
        _output.WriteLine($"BENCH_RESULT|PreprocFirstNonZeroPerRow(20x,2048x32)|{ppFirstNz.MedianMs:F3} ms|{ppFirstNz.AllocBytes:N0} B");
        _output.WriteLine($"BENCH_RESULT|PreprocClassLabels(20x,16K)|{ppLabels.MedianMs:F3} ms|{ppLabels.AllocBytes:N0} B");
        _output.WriteLine($"BENCH_RESULT|PreprocRowNorms(20x,1024x64)|{ppNorms.MedianMs:F3} ms|{ppNorms.AllocBytes:N0} B");
        _output.WriteLine($"BENCH_RESULT|ClusterNearestRowIndices(20x,256x16x32)|{clNearest.MedianMs:F3} ms|{clNearest.AllocBytes:N0} B");
        _output.WriteLine($"BENCH_RESULT|ClusterContainsNonFinite(200x,256x32)|{clFinite.MedianMs:F3} ms|{clFinite.AllocBytes:N0} B");
        _output.WriteLine($"BENCH_RESULT|ClusterArgMinRows(20x,1024x64)|{clArgMin.MedianMs:F3} ms|{clArgMin.AllocBytes:N0} B");
        _output.WriteLine($"BENCH_RESULT|ClusterSamplePropMany(20x,4K,64)|{clSample.MedianMs:F3} ms|{clSample.AllocBytes:N0} B");
        _output.WriteLine($"BENCH_RESULT|ClusterRowEuclidean(50x,256x32)|{clRowEuc.MedianMs:F3} ms|{clRowEuc.AllocBytes:N0} B");
        _output.WriteLine($"BENCH_RESULT|DistMetricPairwise(5x,64x16)|{dmPw.MedianMs:F3} ms|{dmPw.AllocBytes:N0} B");
        _output.WriteLine($"BENCH_RESULT|DistillComputeLossTensor(20x,128x256)|{kdLoss.MedianMs:F3} ms|{kdLoss.AllocBytes:N0} B");
        _output.WriteLine($"BENCH_RESULT|AugmentationDisabled(10000x)|{augDisabled.MedianMs:F3} ms|{augDisabled.AllocBytes:N0} B");
    }
}
