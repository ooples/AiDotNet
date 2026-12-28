using System;
using System.IO;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.CausalInference;
using AiDotNet.Tensors.LinearAlgebra;
using Newtonsoft.Json.Linq;
using Xunit;

namespace AiDotNet.Tests.UnitTests.CausalInference;

/// <summary>
/// Issue #2842 on its own data (n = 2000, numpy default_rng(5), 953 treated): every causal estimator's point estimate
/// and bootstrap standard error against ReferenceData/causal_standard_errors.json
/// (scripts/reference-fixtures/causal.py). The reference standard error refits the whole estimator, propensity model
/// included, on each of 100 resamples, as econml's and DoWhy's bootstrap inference do; it records that standard
/// error for reference seeds 1..50. The median of AiDotNet's standard error over ten runs, seeded 0..9, must lie within
/// the 5th..95th percentile of those 50 values. Before the fix the S-learner reported 0, the T- and X-learners sd(CATE)/sqrt(n)
/// (about 0.044 against a reference near 0.065) and IPW about 0.20 against a reference near 0.085.
/// </summary>
public class CausalStandardErrorReferenceTests
{
    private const int Runs = 10;

    private static readonly Lazy<JObject> Fixture = new(() => JObject.Parse(File.ReadAllText(Path.Combine(
        AppContext.BaseDirectory, "UnitTests", "CausalInference", "ReferenceData", "causal_standard_errors.json"))));

    [Theory(Timeout = 1800000)]
    [InlineData("SLearner", 1e-9)]
    [InlineData("TLearner", 1e-9)]
    [InlineData("XLearner", 5e-4)]
    [InlineData("InverseProbabilityWeighting", 5e-4)]
    [InlineData("DoublyRobustEstimator", 5e-4)]
    [InlineData("PropensityScoreMatching", 5e-4)]
    public async Task StandardErrors_MatchTheRefittingBootstrap(string name, double pointTolerance)
    {
        await Task.Yield();
        var (x, t, y) = Data();
        var reference = (JObject)Fixture.Value["cases"]![name]!;

        var ateErrors = new double[Runs];
        var attErrors = new double[Runs];
        for (int run = 0; run < Runs; run++)
        {
            var model = Create(name, run);
            model.Fit(x, new Vector<double>(t.Select(v => (double)v).ToArray()), y);
            var (ate, ateSe) = model.EstimateATE(x, t, y);
            var (att, attSe) = model.EstimateATT(x, t, y);
            Assert.True(Math.Abs(ate - (double)reference["ate"]!) <= pointTolerance,
                $"{name}: ATE {ate:R}, reference {(double)reference["ate"]!:R}.");
            Assert.True(Math.Abs(att - (double)reference["att"]!) <= pointTolerance,
                $"{name}: ATT {att:R}, reference {(double)reference["att"]!:R}.");
            ateErrors[run] = ateSe;
            attErrors[run] = attSe;
        }

        AssertWithinReference($"{name} ATE standard error", ateErrors, (JArray)reference["ateStandardErrors"]!);
        AssertWithinReference($"{name} ATT standard error", attErrors, (JArray)reference["attStandardErrors"]!);
    }

    /// <summary>
    /// #2842: the causal forest's standard error regrows the forest on every resample, so a seeded forest reports the
    /// same positive standard error twice, and it is not the spread of one fitted forest's CATE.
    /// </summary>
    [Fact(Timeout = 1800000)]
    public async Task CausalForest_StandardError_RefitsTheForest()
    {
        await Task.Yield();
        var (x, t, y) = Data();
        var forest = new CausalForest<double>(numTrees: 20, seed: 3);
        forest.Fit(x, t, y);
        var (ate, se) = forest.EstimateATE(x, t, y);
        var (_, again) = forest.EstimateATE(x, t, y);

        Assert.Equal(se, again);
        Assert.True(se > 0, $"Standard error {se:R}.");
        var cate = forest.EstimateCATEPerIndividual(x, t, y);
        double mean = Enumerable.Range(0, cate.Length).Average(i => cate[i]);
        Assert.Equal(mean, ate, 12);
    }

    /// <summary>
    /// #2842: the causal forest at its defaults against the independent locally-centered reference forest
    /// (scripts/reference-fixtures/causal.py documents both CausalForestExact and econml's raw-outcome forest).
    /// Compare ATE, ATT, and their refit-bootstrap standard errors with the independent NumPy forest using clipped
    /// propensity residuals, partition-specific ridge outcome centering, and subject-level honest partitioning on
    /// bootstrap resamples (matching FitResample). The locally centered forest has lower median
    /// bootstrap standard errors on this fixture than the raw-outcome econml forest. The forests draw from different generators, so each check is the
    /// approved band: the median over five AiDotNet seeds must lie within the 5th..95th percentile of the
    /// reference's 50 seeds. Before the fix the standard error resampled one fitted forest's CATE and left out the
    /// forest's own estimation error.
    /// </summary>
    [Fact(Timeout = 3600000)]
    public async Task CausalForest_EstimatesAndStandardErrors_MatchTheReferenceForests()
    {
        await Task.Yield();
        var (x, t, y) = Data();
        var exact = (JObject)Fixture.Value["cases"]!["CausalForestExact"]!;
        const int forests = 5;
        var ates = new double[forests];
        var atts = new double[forests];
        var ateErrors = new double[forests];
        var attErrors = new double[forests];
        for (int seed = 0; seed < forests; seed++)
        {
            var forest = new CausalForest<double>(seed: seed);
            forest.Fit(x, t, y);
            (ates[seed], ateErrors[seed]) = forest.EstimateATE(x, t, y);
            (atts[seed], attErrors[seed]) = forest.EstimateATT(x, t, y);
        }

        AssertWithinReference("CausalForest ATE", ates, (JArray)exact["ates"]!);
        AssertWithinReference("CausalForest ATT", atts, (JArray)exact["atts"]!);
        AssertWithinReference("CausalForest ATE standard error", ateErrors, (JArray)exact["ateStandardErrors"]!);
        AssertWithinReference("CausalForest ATT standard error", attErrors, (JArray)exact["attStandardErrors"]!);
    }

    /// <summary>
    /// One tree on every row with all three features as candidates has no randomness left, so it must reproduce the
    /// exact-criterion reference tree row for row. It caught the split search scoring every candidate feature but
    /// the first in the first feature's sort order (TensorGather where take_along_dim was meant): the tree's effects
    /// were off by up to 11.
    /// </summary>
    [Fact(Timeout = 600000)]
    public async Task CausalForest_SingleTree_MatchesTheExactCriterion()
    {
        await Task.Yield();
        var (x, t, y) = Data();
        var expected = ((JArray)Fixture.Value["cases"]!["CausalForestExact"]!["fullTreeEffects"]!)
            .Select(v => (double)v).ToArray();
        var tree = new CausalForest<double>(numTrees: 1, maxFeatures: 3, honest: false, sampleFraction: 1.0, seed: 0);
        tree.Fit(x, t, y);
        var effects = tree.PredictTreatmentEffect(x);

        for (int i = 0; i < expected.Length; i++)
        {
            Assert.True(Math.Abs(effects[i] - expected[i]) <= 1e-9,
                $"Row {i}: effect {effects[i]:R}, reference {expected[i]:R}.");
        }
    }

    /// <summary>
    /// Seed 7 must produce the same bootstrap standard errors in two independent fits and in
    /// an explicit replay of all 100 refits. Keep the comparisons bit-exact on each host.
    /// Ridge solves can round differently across SIMD widths and Tensors versions, so replay
    /// the specified samples here instead of storing the last bits of one host's solves.
    /// </summary>
    [Theory(Timeout = 1800000)]
    [InlineData("SLearner")]
    [InlineData("TLearner")]
    [InlineData("XLearner")]
    public async Task MetaLearner_Seeded_StandardErrorIsExact(string name)
    {
        await Task.Yield();
        var (x, t, y) = Data();
        var treatment = new Vector<double>(t.Select(v => (double)v).ToArray());
        var first = Create(name, 7);
        first.Fit(x, treatment, y);
        var second = Create(name, 7);
        second.Fit(x, treatment, y);

        var (_, ateSe) = first.EstimateATE(x, t, y);
        var (_, attSe) = first.EstimateATT(x, t, y);
        Assert.Equal(ateSe, second.EstimateATE(x, t, y).standardError);
        Assert.Equal(attSe, second.EstimateATT(x, t, y).standardError);

        // A different seed changes the resamples on this fixture. A constant result must fail.
        var different = Create(name, 8);
        different.Fit(x, treatment, y);
        Assert.NotEqual(ateSe, different.EstimateATE(x, t, y).standardError);
        Assert.NotEqual(attSe, different.EstimateATT(x, t, y).standardError);

        // Draw indices directly, fit a fresh learner per resample and evaluate each effect
        // from predictions. No model bootstrap, copy or standard-error routine is used here.
        const int draws = 100;
        var random = new Random(7);
        var ate = new double[draws];
        var att = new double[draws];
        var engine = AiDotNet.Tensors.Engines.AiDotNetEngine.Current;
        for (int b = 0; b < draws; b++)
        {
            var sample = Enumerable.Range(0, x.Rows).Select(_ => random.Next(x.Rows)).ToArray();
            var rows = x.GetRows(sample);
            var treated = sample.Where(i => t[i] == 1).ToArray();
            var model = Create(name, 7);
            model.Fit(rows, treatment.GetElements(sample), y.GetElements(sample));
            ate[b] = engine.Mean(model.EstimateTreatmentEffect(rows));
            att[b] = engine.Mean(model.EstimateTreatmentEffect(x.GetRows(treated)));
        }

        // Preserve the engine's summation order when accumulating scaled squared deviations.
        double SampleDeviation(double[] estimates)
        {
            var values = new Vector<double>(estimates);
            double mean = engine.Mean(values);
            var centered = engine.TensorSubtractScalar(values.AsTensor(), mean);
            double scale = engine.TensorMaxValue(engine.TensorAbs(centered));
            Assert.True(scale > 0);
            double sum = engine.TensorSum(engine.TensorSquare(engine.TensorDivideScalar(centered, scale)));
            return scale * Math.Sqrt(sum / (draws - 1));
        }

        Assert.Equal(BitConverter.DoubleToInt64Bits(SampleDeviation(ate)), BitConverter.DoubleToInt64Bits(ateSe));
        Assert.Equal(BitConverter.DoubleToInt64Bits(SampleDeviation(att)), BitConverter.DoubleToInt64Bits(attSe));
    }

    private static CausalModelBase<double> Create(string name, int run) => name switch
    {
        "SLearner" => new SLearner<double>(randomSeed: run),
        "TLearner" => new TLearner<double>(randomSeed: run),
        "XLearner" => new XLearner<double>(randomSeed: run),
        "InverseProbabilityWeighting" => new InverseProbabilityWeighting<double>(randomSeed: run),
        "DoublyRobustEstimator" => new DoublyRobustEstimator<double>(randomSeed: run),
        "PropensityScoreMatching" => new PropensityScoreMatching<double>(seed: run),
        _ => throw new ArgumentOutOfRangeException(nameof(name)),
    };

    private static void AssertWithinReference(string subject, double[] values, JArray referenceValues)
    {
        var reference = referenceValues.Select(v => (double)v).OrderBy(v => v).ToArray();
        double median = Percentile(values.OrderBy(v => v).ToArray(), 50);
        double low = Percentile(reference, 5), high = Percentile(reference, 95);
        Assert.True(median >= low && median <= high,
            $"{subject}: the median over {values.Length} runs is {median:G6}, outside the reference's 5th..95th " +
            $"percentile {low:G6}..{high:G6}. Runs: {string.Join(", ", values.Select(v => v.ToString("G6")))}.");
    }

    /// <summary>Linear-interpolation percentile of sorted values (numpy's default).</summary>
    private static double Percentile(double[] sorted, double percent)
    {
        double position = (sorted.Length - 1) * percent / 100.0;
        int lower = (int)Math.Floor(position);
        int upper = Math.Min(lower + 1, sorted.Length - 1);
        return sorted[lower] + (sorted[upper] - sorted[lower]) * (position - lower);
    }

    private static (Matrix<double> X, Vector<int> T, Vector<double> Y) Data()
    {
        var rows = (JArray)Fixture.Value["x"]!;
        var x = new Matrix<double>(rows.Count, 3);
        for (int i = 0; i < rows.Count; i++)
        {
            for (int j = 0; j < 3; j++) x[i, j] = (double)rows[i][j]!;
        }

        var t = new Vector<int>(((JArray)Fixture.Value["t"]!).Select(v => (int)v).ToArray());
        var y = new Vector<double>(((JArray)Fixture.Value["y"]!).Select(v => (double)v).ToArray());
        return (x, t, y);
    }
}
