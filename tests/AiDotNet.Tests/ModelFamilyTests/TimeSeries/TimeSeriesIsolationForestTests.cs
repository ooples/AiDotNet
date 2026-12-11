using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.TimeSeries.AnomalyDetection;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;
using AiDotNet.Tests.ModelFamilyTests.Base.Reference;
using Xunit;

namespace AiDotNet.Tests.ModelFamilyTests.TimeSeries;

public class TimeSeriesIsolationForestTests : TimeSeriesModelTestBase
{
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new TimeSeriesIsolationForest<double>();

    // TimeSeriesIsolationForest is an anomaly detector, not a forecaster
    protected override bool IsForecastingModel => false;
    protected override bool CanCaptureTrend => false;

    // sklearn's IsolationForest on the same features (value, 10 lags, the 20-value window's mean, population sd,
    // min and max, first and second differences), 100 trees on subsamples of 256. Both draw subsamples, features and
    // split points at random, so the reference is a distribution over seeds 1..50; the exact-answer tests
    // (TimeSeriesIsolationForestExactAnswerTests) check the c(n) normalisation and the score by hand as well.
    public override string? Reference =>
        "sklearn.ensemble.IsolationForest(n_estimators=100, max_samples=256) on TimeSeriesIsolationForest features";

    /// <summary>
    /// The randomized reference check: for seeds 0..9 the forest is trained on the series and measured by the mean
    /// absolute difference of its anomaly scores from a fixed anchor, the expected score (sklearn with 20000 trees,
    /// where the seed no longer matters). The median of the ten values must lie within the 5th..95th percentile of
    /// sklearn's values for seeds 1..50 (linear interpolation, numpy's default).
    /// A forest that normalised path lengths differently, split differently or built its features differently moves
    /// every score and leaves that range; one built like sklearn's differs from the expected score only by its
    /// 100-tree sampling noise. No forecast is compared (the fixture's forecast is empty).
    /// </summary>
    protected override IReadOnlyDictionary<string, double[]> ReferenceOutputs(
        IFullModel<double, Matrix<double>, Vector<double>> model, TimeSeriesReferenceFixture.ReferenceCase reference)
    {
        var alternative = reference.Alternatives.Single();
        double[] expected = alternative.Output("expected_scores")!;
        double[] referencePerSeed = alternative.Output("per_seed")!;
        double[] series = reference.Train;
        int start = Math.Max(reference.Int("lags"), reference.Int("window"));

        double MeanAbsoluteDeviation(int seed)
        {
            var forest = new TimeSeriesIsolationForest<double>(new TimeSeriesIsolationForestOptions<double>
            {
                NumTrees = reference.Int("trees"),
                SampleSize = reference.Int("samples"),
                LagFeatures = reference.Int("lags"),
                RollingWindowSize = reference.Int("window"),
                UseTrendFeatures = true,
                UseSeasonalDecomposition = false,
                Seed = seed,
            });

            // The model reads its series from the first column of the training matrix.
            var x = new Matrix<double>(series.Length, 1);
            for (int i = 0; i < series.Length; i++) x[i, 0] = series[i];
            forest.Train(x, new Vector<double>(series));
            double[] scores = forest.DetectAnomalies(new Vector<double>(series)).ToArray();
            Assert.Equal(expected.Length, scores.Length - start);
            return Enumerable.Range(0, expected.Length).Average(i => Math.Abs(scores[start + i] - expected[i]));
        }

        double[] perSeed = SeedDistribution.Measure(MeanAbsoluteDeviation);
        AssertMedianWithinReferencePercentiles(
            $"{reference.Reference}: mean |score - expected score|", perSeed, referencePerSeed);
        return new Dictionary<string, double[]> { ["forecast"] = Array.Empty<double>() };
    }

    // The coordinator's rule for randomized references: the median of AiDotNet's per-seed values must lie within the
    // 5th..95th percentile of the reference's per-seed values, each percentile linearly interpolated as numpy's
    // default does (position p * (n - 1) in the sorted values). The shared SeedDistribution helper still holds the
    // older min..max form, so the check is written here with the agreed semantics.
    private static void AssertMedianWithinReferencePercentiles(
        string subject, IReadOnlyList<double> aiDotNetPerSeed, IReadOnlyList<double> referencePerSeed)
    {
        double median = SeedDistribution.Median(aiDotNetPerSeed);
        double low = Percentile(referencePerSeed, 0.05), high = Percentile(referencePerSeed, 0.95);
        Assert.True(median >= low && median <= high,
            $"{subject}: the AiDotNet median over seeds is {median:G6}, outside the reference's 5th..95th percentile " +
            $"{low:G6}..{high:G6}. AiDotNet per seed: {string.Join(", ", aiDotNetPerSeed.Select(v => v.ToString("G6")))}.");
    }

    private static double Percentile(IReadOnlyList<double> values, double fraction)
    {
        var sorted = values.OrderBy(v => v).ToArray();
        double position = fraction * (sorted.Length - 1);
        int below = (int)Math.Floor(position);
        int above = Math.Min(below + 1, sorted.Length - 1);
        return sorted[below] + (position - below) * (sorted[above] - sorted[below]);
    }
}
