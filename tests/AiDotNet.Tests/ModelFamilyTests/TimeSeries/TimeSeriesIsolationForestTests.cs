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

            // The model reads its series from y; x is the time index, as in the family harness.
            var x = new Matrix<double>(series.Length, 1);
            for (int i = 0; i < series.Length; i++) x[i, 0] = i;
            forest.Train(x, new Vector<double>(series));
            double[] scores = forest.DetectAnomalies(new Vector<double>(series)).ToArray();
            Assert.Equal(expected.Length, scores.Length - start);
            return Enumerable.Range(0, expected.Length).Average(i => Math.Abs(scores[start + i] - expected[i]));
        }

        double[] perSeed = SeedDistribution.Measure(MeanAbsoluteDeviation);
        SeedDistribution.AssertMedianWithinReferenceInterval(
            $"{reference.Reference}: mean |score - expected score|", perSeed, referencePerSeed);
        return new Dictionary<string, double[]> { ["forecast"] = Array.Empty<double>() };
    }
}
