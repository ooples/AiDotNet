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
/// error for reference seeds 1..50. The median of AiDotNet's standard error over ten runs must lie within the 5th..95th
/// percentile of those 50 values. Before the fix the S-learner reported 0, the T- and X-learners sd(CATE)/sqrt(n)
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

    private static CausalModelBase<double> Create(string name, int run) => name switch
    {
        "SLearner" => new SLearner<double>(),
        "TLearner" => new TLearner<double>(),
        "XLearner" => new XLearner<double>(),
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
