using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using AiDotNet.ActiveLearning;
using AiDotNet.AnomalyDetection;
using AiDotNet.Audio;
using AiDotNet.Audio.SpeechRecognition;
using AiDotNet.Augmentation.Tabular;
using AiDotNet.Clustering.Base;
using AiDotNet.Clustering.DistanceMetrics;
using AiDotNet.ComputerVision;
using AiDotNet.ComputerVision.Segmentation.Common;
using AiDotNet.Data.Loaders;
using AiDotNet.Data.Sampling;
using AiDotNet.Diffusion.MaskUtilities;
using AiDotNet.Diffusion.Schedulers;
using AiDotNet.LinearAlgebra;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNetTests.UnitTests.Performance;

/// <summary>
/// Regression tests for the direct (allocation-free) CPU paths reviewed on PR #3108: each test pins a case where
/// the direct path disagreed with the engine path or with its own contract.
/// </summary>
public class PR3108ReviewGroupATests
{
    /// <summary>Runs <paramref name="func"/> with a gradient tape active, which sends the helpers down their engine path.</summary>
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

    [Fact]
    public void ActiveLearning_SubnormalNormsAndDistances_StayFinite()
    {
        float eps = float.Epsilon;
        var rows = new Tensor<float>(new[] { eps, 0f }, new[] { 1, 2 });
        var unit = ActiveLearningEngineOps.UnitRows(rows, new Tensor<float>(new[] { eps }, new[] { 1 })).ToArray();
        Assert.Equal(new[] { 1f, 0f }, unit);

        var scaled = ActiveLearningEngineOps.UnitScale(new Tensor<float>(new[] { eps, 0f }, new[] { 2 })).ToArray();
        Assert.Equal(new[] { 1f, 0f }, scaled);

        var pool = new Tensor<float>(new[] { 0f, 0f, eps, 0f }, new[] { 2, 2 });
        var block = ActiveLearningEngineOps.DistanceBlock(pool, 0, 2).ToArray();
        Assert.Equal(eps, block[1]);
        Assert.Equal(eps, block[2]);
        Assert.Equal(eps, ActiveLearningEngineOps.ScaledNorms(rows, 1).ToArray()[0]);

        double epsD = double.Epsilon;
        var unitD = ActiveLearningEngineOps.UnitRows(
            new Tensor<double>(new[] { epsD, 0.0 }, new[] { 1, 2 }), new Tensor<double>(new[] { epsD }, new[] { 1 })).ToArray();
        Assert.Equal(new[] { 1.0, 0.0 }, unitD);
    }

    [Fact]
    public void AnomalyPairwiseDistances_RejectsMismatchedFeatureCounts()
    {
        var x = new Tensor<double>(new[] { 1.0, 2.0 }, new[] { 1, 2 });
        var centroids = new Tensor<double>(new[] { 1.0, 2.0, 3.0, 4.0, 5.0, 6.0 }, new[] { 2, 3 });
        Assert.Throws<ArgumentException>(() => AnomalyTensorOps.PairwiseSquaredDistances(x, centroids));
        Assert.Throws<ArgumentException>(() => AnomalyTensorOps.PairwiseSquaredDistances(centroids, x));
    }

    [Fact]
    public void AudioSumOfSquares_Float_DoesNotDriftOverLongClips()
    {
        var samples = Enumerable.Repeat(0.1f, 1_000_000).ToArray();
        float sum = AudioEngineOps.SumOfSquares(AiDotNetEngine.Current, new Tensor<float>(samples, new[] { samples.Length }));
        double expected = 1_000_000.0 * ((double)0.1f * 0.1f);
        Assert.True(Math.Abs(sum - expected) / expected < 1e-6, $"sum {sum} vs {expected}");
    }

    [Fact]
    public void AudioSlidingCosine_Float_UsesTheEnginePathCutoff()
    {
        var query = new[] { 9.999272879e-05f };
        var reference = new[] { 1.000072734e-04f };
        var direct = AudioEngineOps.SlidingCosineScores(AiDotNetEngine.Current, query, reference, 1, 1);
        var fallback = RunFallback<float, double[]>(
            () => AudioEngineOps.SlidingCosineScores(AiDotNetEngine.Current, query, reference, 1, 1));
        Assert.Equal(fallback.Length, direct.Length);
        for (int i = 0; i < direct.Length; i++)
            Assert.Equal(fallback[i], direct[i], 5);
    }

    [Fact]
    public void CtcBeamSearch_WideBeamOnOneFrame_DoesNotOverflowScratchSizing()
    {
        // beamWidth * (charCount + 1) + 1 overflows int; the first frame only needs charCount + 1 groups.
        var logits = new Tensor<float>(new float[50_001], new[] { 50_001 });
        var decoded = SpeechRecognitionEngineOps.CtcPrefixBeamSearch(logits, 50_000, 0);
        Assert.True(decoded.Count <= 1);
    }

    [Fact]
    public void CtcBeamSearch_LongDecode_MatchesEnginePathAfterTrieCompaction()
    {
        var rng = new Random(11);
        int frames = 400, vocab = 12;
        var data = new double[frames * vocab];
        for (int i = 0; i < data.Length; i++) data[i] = rng.NextDouble() * 4.0 - 2.0;
        var logits = new Tensor<double>(data, new[] { frames, vocab });

        var direct = SpeechRecognitionEngineOps.CtcPrefixBeamSearch(logits, 8, 0);
        var fallback = RunFallback<double, List<int>>(() => SpeechRecognitionEngineOps.CtcPrefixBeamSearch(logits, 8, 0));
        Assert.Equal(fallback, direct);
    }

    [Fact]
    public void TabularNearestNeighbors_NaNDistance_DoesNotHideCloserRows()
    {
        var distances = new Tensor<double>(new double[]
        {
            0, 2, double.NaN, 1,
            2, 0, 1, 1,
            double.NaN, 1, 0, 1,
            1, 1, 1, 0,
        }, new[] { 4, 4 });
        var nearest = TabularEngineOps<double>.NearestNeighbors(distances, 0, 2);
        Assert.Contains(3, nearest);
        // CompareTo order (NaN first, then ascending), the order StableOrder uses.
        Assert.Equal(new[] { 2, 3 }, nearest);

        var distancesF = new Tensor<float>(distances.ToArray().Select(v => (float)v).ToArray(), new[] { 4, 4 });
        Assert.Equal(new[] { 2, 3 }, TabularEngineOps<float>.NearestNeighbors(distancesF, 0, 2));
    }

    [Fact]
    public void TabularResampling_SubnormalDistances_FindTheTrueNeighbors()
    {
        float e = float.Epsilon;
        var data = new Matrix<float>(3, 1);
        data[0, 0] = 0f;
        data[1, 0] = 4 * e;
        data[2, 0] = 5 * e;
        Assert.Equal(new[] { 1, 2, 1 }, TabularResamplingHelper<float>.NearestNeighbors(data));

        var points = new Tensor<float>(new[] { 0f, 4 * e, 5 * e }, new[] { 3, 1 });
        var toPoint = TabularResamplingHelper<float>.DistancesTo(points, new Tensor<float>(new[] { 0f }, new[] { 1 })).ToArray();
        Assert.Equal(new[] { 0f, 4 * e, 5 * e }, toPoint);
    }

    [Fact]
    public void ClusteringRowKernels_MismatchedOperands_AreRejected()
    {
        var a = new Tensor<double>(new[] { 1.0, 2.0, 3.0, 4.0 }, new[] { 2, 2 });
        var b = new Tensor<double>(new[] { 1.0, 2.0 }, new[] { 1, 2 });
        Assert.ThrowsAny<Exception>(() => ClusteringTensorOps.RowEuclidean(a, b));
        Assert.ThrowsAny<Exception>(() => ClusteringTensorOps.RowSquaredEuclidean(a, b));
        Assert.ThrowsAny<Exception>(() => ClusteringTensorOps.RowManhattan(a, b));
        Assert.ThrowsAny<Exception>(() => ClusteringTensorOps.RowChebyshev(a, b));
    }

    [Fact]
    public void ClusteringRowKernels_UnderTape_MatchDirectValues()
    {
        var a = new Tensor<double>(new[] { 1.0, 2.0, 3.0, 4.0, -1.0, 0.5 }, new[] { 3, 2 });
        var b = new Tensor<double>(new[] { 0.0, 2.5, 1.0, 1.0, 2.0, -2.0 }, new[] { 3, 2 });
        var direct = ClusteringTensorOps.RowEuclidean(a, b).ToArray();
        var taped = RunFallback<double, double[]>(() => ClusteringTensorOps.RowEuclidean(a, b).ToArray());
        for (int i = 0; i < direct.Length; i++)
            Assert.Equal(taped[i], direct[i], 12);
    }

    private sealed class CachingMetric : DistanceMetricBase<double>
    {
        private Matrix<double>? _cache;

        public override string Name => "Caching";

        public override double Compute(Vector<double> a, Vector<double> b) => Math.Abs(a[0] - b[0]);

        public override Matrix<double> ComputePairwise(Matrix<double> x, Matrix<double> y)
            => _cache ??= base.ComputePairwise(x, y);
    }

    private sealed class RetainingMetric : DistanceMetricBase<double>
    {
        public List<Vector<double>> SeenPoints { get; } = new();

        public List<Vector<double>> SeenRows { get; } = new();

        public override string Name => "Retaining";

        public override double Compute(Vector<double> a, Vector<double> b)
        {
            SeenPoints.Add(a);
            SeenRows.Add(b);
            return Math.Abs(a[0] - b[0]);
        }
    }

    [Fact]
    public void DistanceMetricPairwise_DoesNotMutateAnOverridesMatrix()
    {
        var data = new Matrix<double>(3, 1);
        data[0, 0] = 0;
        data[1, 0] = 1;
        data[2, 0] = 3;
        var metric = new CachingMetric();
        var cached = metric.ComputePairwise(data, data);
        var before = cached.AsSpan().ToArray();
        var symmetric = metric.ComputePairwise(data);
        Assert.NotSame(cached, symmetric);
        Assert.Equal(before, metric.ComputePairwise(data, data).AsSpan().ToArray());
    }

    [Fact]
    public void DistanceMetricRowPairs_GivesEveryComputeCallItsOwnVectors()
    {
        var data = new Matrix<double>(3, 1);
        data[0, 0] = 10;
        data[1, 0] = 20;
        data[2, 0] = 30;
        var metric = new RetainingMetric();
        var point = new Vector<double>(new[] { 0.0 });
        Assert.Equal(new[] { 10.0, 20.0, 30.0 }, metric.ComputeToAll(point, data).ToArray());
        // ComputeToAll calls Compute(point, row): the rows retained after the call still hold their own values,
        // and the point copies are all still the point.
        Assert.Equal(new[] { 10.0, 20.0, 30.0 }, metric.SeenRows.Select(v => v[0]).ToArray());
        Assert.Equal(new[] { 0.0, 0.0, 0.0 }, metric.SeenPoints.Select(v => v[0]).ToArray());
    }

    [Fact]
    public void CvBatchStatisticsNorm_Float_CentresBothPassesOnTheSameMean()
    {
        float a = 1.0f;
        // The next float above 1.0 (one ulp, 2^-23); net471 lacks BitConverter.Int32BitsToSingle.
        float b = 1.0f + 1.0f / (1 << 23);
        var x = new Tensor<float>(new[] { a, b }, new[] { 1, 1, 1, 2 });
        var y = CvTensorOps<float>.BatchStatisticsNorm(x, 0.0).ToArray();
        Assert.True(y[0] < 0f, $"first output {y[0]} should be negative");
        Assert.Equal(-y[0], y[1], 5);
    }

    [Fact]
    public void CvMaxPool2x2Ceil_NaN_MatchesEnginePath()
    {
        var data = new double[] { 1.0, double.NaN, 0.5, 2.0, double.NaN, 3.0, -1.0, double.NaN, 4.0 };
        var x = new Tensor<double>(data, new[] { 1, 1, 3, 3 });
        var direct = CvTensorOps<double>.MaxPool2x2Ceil(x).ToArray();
        var engine = RunFallback<double, double[]>(() => CvTensorOps<double>.MaxPool2x2Ceil(x).ToArray());
        Assert.Equal(engine, direct);

        var xf = new Tensor<float>(data.Select(v => (float)v).ToArray(), new[] { 1, 1, 3, 3 });
        var directF = CvTensorOps<float>.MaxPool2x2Ceil(xf).ToArray();
        var engineF = RunFallback<float, float[]>(() => CvTensorOps<float>.MaxPool2x2Ceil(xf).ToArray());
        Assert.Equal(engineF, directF);

        // Leading NaN in a full and an edge window, and an all -inf window: the engine keeps the first cell.
        var lead = new double[] { double.NaN, 1.0, double.NaN, 2.0, 3.0, 4.0, double.NegativeInfinity, double.NegativeInfinity, 5.0 };
        var xl = new Tensor<double>(lead, new[] { 1, 1, 3, 3 });
        var directL = CvTensorOps<double>.MaxPool2x2Ceil(xl).ToArray();
        Assert.Equal(RunFallback<double, double[]>(() => CvTensorOps<double>.MaxPool2x2Ceil(xl).ToArray()), directL);
        Assert.Equal(new[] { double.NaN, double.NaN, double.NegativeInfinity, 5.0 }, directL);
        var xlf = new Tensor<float>(lead.Select(v => (float)v).ToArray(), new[] { 1, 1, 3, 3 });
        Assert.Equal(RunFallback<float, float[]>(() => CvTensorOps<float>.MaxPool2x2Ceil(xlf).ToArray()), CvTensorOps<float>.MaxPool2x2Ceil(xlf).ToArray());
    }

    [Fact]
    public void Segmentation_ZeroBatchAndInfiniteFeatures_AreHandled()
    {
        var empty = new Tensor<float>(new[] { 0, 2, 2, 2 });
        var ex = Record.Exception(() => SegmentationTensorOps.WeightedChannelSum(empty, new[] { 1.0, 1.0 }));
        Assert.False(ex is NullReferenceException, ex?.ToString());
        ex = Record.Exception(() => SegmentationTensorOps.PixelAffinity(empty, empty));
        Assert.False(ex is NullReferenceException, ex?.ToString());

        var f1 = new Tensor<float>(new[] { float.PositiveInfinity, 1f }, new[] { 2, 1, 1 });
        var f2 = new Tensor<float>(new[] { 1f, 1f }, new[] { 2, 1, 1 });
        var affinity = SegmentationTensorOps.PixelAffinity(f1, f2).ToArray();
        Assert.False(float.IsNaN(affinity[0]));
        Assert.Equal(0f, affinity[0]);
    }

    private sealed class NegativeCountLoader : StreamingDataLoaderBase<float, int, int>
    {
        public NegativeCountLoader() : base(4)
        {
        }

        public override string Name => "NegativeCount";

        public override int SampleCount => -1;

        protected override Task<(int Input, int Output)> ReadSampleAsync(int index, CancellationToken cancellationToken = default)
            => Task.FromResult((index, index));
    }

    [Fact]
    public async Task StreamingLoader_IndexRentalFailure_PropagatesInsteadOfHanging()
    {
        var loader = new NegativeCountLoader();
        await loader.LoadAsync();
        async Task Drain()
        {
            await foreach (var _ in loader.GetBatchesAsync(shuffle: true, seed: 1))
            {
            }
        }

        var drain = Drain();
        var finished = await Task.WhenAny(drain, Task.Delay(TimeSpan.FromSeconds(30)));
        Assert.Same(drain, finished);
        await Assert.ThrowsAnyAsync<ArgumentException>(() => drain);
    }

    [Fact]
    public void WeightedSampler_RejectedWeights_KeepThePreviousDistribution()
    {
        var sampler = new WeightedSampler<double>(new[] { 0.0, 0.0, 1.0 }, seed: 3);
        Assert.Throws<ArgumentException>(() => sampler.Weights = new[] { 0.0 });
        Assert.Equal(3, sampler.Weights.Count);
        Assert.Equal(3, sampler.Length);
        Assert.All(sampler.GetIndices(), i => Assert.Equal(2, i));
    }

    [Fact]
    public void MaskFilters_RejectMasksWhoseExtentIsNotHeightTimesWidth()
    {
        var mask = new Tensor<double>(new[] { 1.0, 1.0 }, new[] { 1, 1, 2 });
        var kernel = new Tensor<double>(Enumerable.Repeat(1.0 / 9, 9).ToArray(), new[] { 3, 3 });
        Assert.ThrowsAny<Exception>(() => MaskVectorOps.ReplicateFilter2D(mask, kernel));
        Assert.ThrowsAny<Exception>(() => MaskVectorOps.ReplicateMaxFilter2D(mask, 3));
    }

    [Fact]
    public void MaskMaxFilter_NaN_MatchesEnginePath()
    {
        var mask = new Tensor<double>(new[] { double.NaN, 0.25 }, new[] { 1, 2 });
        var direct = MaskVectorOps.ReplicateMaxFilter2D(mask, 3).ToArray();
        var engine = RunFallback<double, double[]>(() => MaskVectorOps.ReplicateMaxFilter2D(mask, 3).ToArray());
        Assert.Equal(engine, direct);
        // The engine seeds each window with its first cell and replaces only on strictly greater, so a NaN there sticks.
        Assert.Equal(new[] { double.NaN, double.NaN }, direct);

        // A NaN after the first cell never wins a strictly-greater comparison.
        var trailing = new Tensor<double>(new[] { 0.25, double.NaN }, new[] { 1, 2 });
        var directTrailing = MaskVectorOps.ReplicateMaxFilter2D(trailing, 3).ToArray();
        Assert.Equal(RunFallback<double, double[]>(() => MaskVectorOps.ReplicateMaxFilter2D(trailing, 3).ToArray()), directTrailing);
        Assert.Equal(new[] { 0.25, 0.25 }, directTrailing);

        var maskF = new Tensor<float>(new[] { float.NaN, 0.25f }, new[] { 1, 2 });
        var directF = MaskVectorOps.ReplicateMaxFilter2D(maskF, 3).ToArray();
        Assert.Equal(RunFallback<float, float[]>(() => MaskVectorOps.ReplicateMaxFilter2D(maskF, 3).ToArray()), directF);
    }

    [Fact]
    public void ExponentialAdamsCoefficients_RepeatedNodes_Throw()
    {
        var offsets = new Vector<double>(new[] { -0.5, -0.5 });
        Assert.Throws<InvalidOperationException>(() => SchedulerTensorOps.ExponentialAdamsCoefficients(offsets, 0.5, 1.0));
        var offsetsF = new Vector<float>(new[] { -0.5f, -0.5f });
        Assert.Throws<InvalidOperationException>(() => SchedulerTensorOps.ExponentialAdamsCoefficients(offsetsF, 0.5f, 1.0f));
    }

    [Fact]
    public void AddWeightedSum_ReducesTermsBeforeAddingSampleAndChecksLengths()
    {
        var sample = new Vector<double>(new[] { 1.0 });
        var coefficients = new Vector<double>(new[] { 1.0, 1.0 });
        var terms = new List<Vector<double>> { new(new[] { 1e16 }), new(new[] { -1e16 }) };
        Assert.Equal(1.0, SchedulerTensorOps.AddWeightedSum(sample, coefficients, terms)[0]);

        var mismatched = new List<Vector<double>> { new(new[] { 1.0 }), new(new[] { 1.0, 2.0 }) };
        var wide = new Vector<double>(new[] { 1.0, 2.0 });
        Assert.ThrowsAny<Exception>(() => SchedulerTensorOps.AddWeightedSum(wide, coefficients, mismatched));
    }
}
