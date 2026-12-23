using System;
using System.IO;
using System.Linq;
using AiDotNet.CausalInference;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Regression;
using AiDotNet.Tensors.LinearAlgebra;
using Newtonsoft.Json.Linq;
using Xunit;

namespace AiDotNet.Tests.UnitTests.CausalInference;

/// <summary>
/// Compares the causal inference models with EconML 0.17.1 and DoWhy 0.14, on the same data and with the same outcome, treatment
/// and propensity models. scripts/reference-fixtures/causal_effects.py writes the reference values.
/// </summary>
public class CausalEffectsReferenceTests
{
    private static readonly Lazy<JObject> Reference = new(() => JObject.Parse(File.ReadAllText(Path.Combine(
        AppContext.BaseDirectory, "UnitTests", "CausalInference", "ReferenceData", "causal_effects_reference.json"))));

    private static JToken Get(string path) => Reference.Value.SelectToken(path, true) ?? throw new InvalidOperationException(path);
    private static double[] Numbers(string path) => Get(path).Select(v => v.Value<double>()).ToArray();
    private static int[] Integers(string path) => Get(path).Select(v => v.Value<int>()).ToArray();

    private static Matrix<double> Rows(string path)
    {
        var rows = Get(path);
        var matrix = new Matrix<double>(rows.Count(), rows.First().Count());
        for (int i = 0; i < matrix.Rows; i++)
            for (int j = 0; j < matrix.Columns; j++)
                matrix[i, j] = Get($"{path}[{i}][{j}]").Value<double>();
        return matrix;
    }

    private static readonly Lazy<(Matrix<double> X, Vector<int> T, Vector<double> Y, Matrix<double> New)> Data = new(() =>
        (Rows("x"), new Vector<int>(Integers("treatment")), new Vector<double>(Numbers("outcome")), Rows("new")));

    private static Vector<double> AsDouble(Vector<int> treatment) => new(treatment.ToArray().Select(t => (double)t).ToArray());

    /// <summary>The models of the reference: null picks the built-in linear and logistic regression.</summary>
    private static IFullModel<double, Matrix<double>, Vector<double>>? Nearest(string models, int k)
        => models == "linear" ? null : new KNearestNeighborsRegression<double>(new KNearestNeighborsOptions { K = k });

    private static void Equal(double[] expected, Vector<double> actual, double tolerance = 1e-6)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
            Assert.True(Math.Abs(expected[i] - actual[i]) <= tolerance, $"[{i}] expected {expected[i]}, got {actual[i]}");
    }

    [Theory]
    [InlineData("linear")]
    [InlineData("nearest")]
    public void MetaLearners_MatchEconML(string models)
    {
        var (x, t, y, unseen) = Data.Value;
        var s = new SLearner<double>(outcomeModel: Nearest(models, 7));
        var tLearner = new TLearner<double>(outcomeModel: Nearest(models, 7));
        var xLearner = new XLearner<double>(Nearest(models, 7), Nearest(models, 7), Nearest(models, 25));
        s.Fit(x, AsDouble(t), y);
        tLearner.Fit(x, AsDouble(t), y);
        xLearner.Fit(x, AsDouble(t), y);

        Equal(Numbers($"{models}.s"), s.EstimateTreatmentEffect(unseen));
        Equal(Numbers($"{models}.t"), tLearner.EstimateTreatmentEffect(unseen));
        Equal(Numbers($"{models}.x"), xLearner.EstimateTreatmentEffect(unseen));
    }

    [Theory]
    [InlineData("linear")]
    [InlineData("nearest")]
    public void DoublyRobust_MatchesEconML(string models)
    {
        var (x, t, y, unseen) = Data.Value;
        var plain = new DoublyRobustEstimator<double>(
            useCrossFitting: false, outcomeModel: Nearest(models, 7), propensityModel: Nearest(models, 25));
        plain.Fit(x, AsDouble(t), y);
        Equal(Numbers($"{models}.dr"), plain.EstimateTreatmentEffect(unseen));
        Assert.Equal(Get($"{models}.dr_ate").Value<double>(), plain.EstimateATE(x, t, y).estimate, 6);

        var folded = new DoublyRobustEstimator<double>(
            randomSeed: 1, outcomeModel: Nearest(models, 7), propensityModel: Nearest(models, 25));
        folded.FitWithFolds(x, t, y, Integers("folds"));
        Equal(Numbers($"{models}.dr_folds"), folded.EstimateTreatmentEffect(unseen));
    }

    [Theory]
    [InlineData("linear", "forest")]
    [InlineData("linear", "forest_options")]
    [InlineData("linear", "forest_dishonest")]
    [InlineData("nearest", "forest")]
    [InlineData("nearest", "forest_options")]
    [InlineData("nearest", "forest_dishonest")]
    public void CausalForest_WithEconMLsRandomDraws_MatchesEconML(string models, string kind)
    {
        var (x, t, y, unseen) = Data.Value;
        var outcomeModel = Nearest(models, 7);
        var treatmentModel = Nearest(models, 25);
        var forest = kind switch
        {
            "forest" => new CausalForest<double>(numTrees: 40, seed: 1, outcomeModel: outcomeModel, treatmentModel: treatmentModel),
            "forest_options" => new CausalForest<double>(numTrees: 24, maxDepth: 2, minSamplesLeaf: 3, seed: 1, sampleFraction: 0.3,
                minSamplesSplit: 20, maxSplitImbalance: 0.2, outcomeModel: outcomeModel, treatmentModel: treatmentModel),
            _ => new CausalForest<double>(numTrees: 12, minSamplesLeaf: 8, honest: false, seed: 1, sampleFraction: 0.5,
                outcomeModel: outcomeModel, treatmentModel: treatmentModel),
        };
        string path = $"{models}.{kind}";
        int trees = Get(path + ".structure").Count();
        forest.FitForest(x, t, y, Integers("folds"),
            Enumerable.Range(0, trees).Select(k => (Integers($"{path}.structure[{k}]"), Integers($"{path}.estimation[{k}]"))).ToArray(),
            new int[trees]);

        Equal(Numbers(path + ".effects"), forest.EstimateTreatmentEffect(unseen));
        var (lower, upper) = forest.PredictTreatmentEffectInterval(unseen, 0.9);
        Equal(Numbers(path + ".lower"), lower);
        Equal(Numbers(path + ".upper"), upper);
        var (ate, ateError) = forest.EstimateATE(x, t, y);
        var (att, attError) = forest.EstimateATT(x, t, y);
        Equal(new[] { "ate", "ate_error", "att", "att_error" }.Select(name => Get($"{path}.{name}").Value<double>()).ToArray(),
            new Vector<double>(new[] { ate, ateError, att, attError }));
    }

    [Fact]
    public void Matching_And_Weighting_MatchDoWhy()
    {
        var (x, t, y, _) = Data.Value;
        var matching = new PropensityScoreMatching<double>();
        matching.Fit(x, t);
        Equal(Numbers("scores"), matching.EstimatePropensityScores(x));
        Assert.Equal(Get("dowhy.matching_ate").Value<double>(), matching.EstimateATE(x, t, y).estimate, 6);
        Assert.Equal(Get("dowhy.matching_att").Value<double>(), matching.EstimateATT(x, t, y).estimate, 6);

        foreach (var (scheme, stabilized) in new[] { ("ips_normalized_weight", false), ("ips_stabilized_weight", true) })
        {
            // DoWhy limits the scores to 0.05 and 0.95 too.
            var weighting = new InverseProbabilityWeighting<double>(stabilizedWeights: stabilized);
            weighting.Fit(x, t);
            Assert.Equal(Get("dowhy.weighting_" + scheme).Value<double>(), weighting.EstimateATE(x, t, y).estimate, 6);
            Assert.Equal(Get("dowhy.weighting_att").Value<double>(), weighting.EstimateATT(x, t, y).estimate, 6);
        }
    }

    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    [InlineData(2)]
    [InlineData(3)]
    public void Matching_NeighboursCaliperAndBalance_FollowTheirDefinitions(int index)
    {
        var (x, t, y, _) = Data.Value;
        string path = $"matching[{index}]";
        var matching = new PropensityScoreMatching<double>(
            matchRatio: Get(path + ".neighbours").Value<int>(), caliper: Get(path + ".caliper").Value<double?>());
        matching.Fit(x, t);
        Assert.Equal(Get(path + ".ate").Value<double>(), matching.EstimateATE(x, t, y).estimate, 6);
        Assert.Equal(Get(path + ".att").Value<double>(), matching.EstimateATT(x, t, y).estimate, 6);
        var (before, after) = matching.GetMatchQuality(x, t);
        Equal(Numbers(path + ".before").Select(Math.Abs).ToArray(), new Vector<double>(before.ToArray().Select(Math.Abs).ToArray()));
        Equal(Numbers(path + ".after").Select(Math.Abs).ToArray(), new Vector<double>(after.ToArray().Select(Math.Abs).ToArray()));
    }

    /// <summary>
    /// Ninety percent intervals hold about ninety percent of the true effects: averaged over 20 simulated studies whose effect
    /// changes smoothly with the first covariate.
    /// </summary>
    [Fact]
    public void CausalForest_Intervals_CoverTheTrueEffect()
    {
        int covered = 0, total = 0;
        for (int study = 0; study < 20; study++)
        {
            var random = new Random(100 + study);
            double Normal() => Math.Sqrt(-2 * Math.Log(1 - random.NextDouble())) * Math.Cos(2 * Math.PI * random.NextDouble());
            var x = new Matrix<double>(1000, 3);
            var t = new Vector<int>(1000);
            var y = new Vector<double>(1000);
            for (int i = 0; i < 1000; i++)
            {
                for (int j = 0; j < 3; j++) x[i, j] = random.NextDouble();
                t[i] = random.NextDouble() < 0.3 + (0.4 * x[i, 1]) ? 1 : 0;
                y[i] = 5 + x[i, 1] + (t[i] * (1 + x[i, 0])) + Normal();
            }

            var forest = new CausalForest<double>(numTrees: 200, minSamplesLeaf: 10, seed: study);
            forest.Fit(x, t, y);
            var unseen = new Matrix<double>(100, 3);
            for (int i = 0; i < 100; i++)
                for (int j = 0; j < 3; j++) unseen[i, j] = 0.1 + (0.8 * random.NextDouble());
            var (lower, upper) = forest.PredictTreatmentEffectInterval(unseen, 0.9);
            for (int i = 0; i < 100; i++, total++)
                if (lower[i] <= 1 + unseen[i, 0] && 1 + unseen[i, 0] <= upper[i]) covered++;
        }

        Assert.InRange((double)covered / total, 0.85, 0.97);
    }

    [Fact]
    public void CausalForest_IntervalWithoutGroupsOfTrees_SaysWhy()
    {
        var (x, t, y, unseen) = Data.Value;
        var odd = new CausalForest<double>(numTrees: 10, seed: 1);
        odd.Fit(x, AsDouble(t), y);
        Assert.Contains("multiple of 4", Assert.Throws<InvalidOperationException>(() => odd.PredictTreatmentEffectInterval(unseen)).Message);
        var large = new CausalForest<double>(numTrees: 8, seed: 1, sampleFraction: 0.8);
        large.Fit(x, AsDouble(t), y);
        Assert.Contains("sampleFraction", Assert.Throws<InvalidOperationException>(() => large.PredictTreatmentEffectInterval(unseen)).Message);
        Assert.Throws<ArgumentOutOfRangeException>(() => odd.PredictTreatmentEffectInterval(unseen, 1));
    }

    private static CausalModelBase<double> Create(string name, bool supplied)
    {
        string models = supplied ? "nearest" : "linear";
        return name switch
        {
            "S" => new SLearner<double>(outcomeModel: Nearest(models, 7), randomSeed: 5),
            "T" => new TLearner<double>(outcomeModel: Nearest(models, 7), randomSeed: 5),
            "X" => new XLearner<double>(Nearest(models, 7), Nearest(models, 7), Nearest(models, 25), randomSeed: 5),
            "DR" => new DoublyRobustEstimator<double>(
                numFolds: 3, randomSeed: 5, outcomeModel: Nearest(models, 7), propensityModel: Nearest(models, 25)),
            "PSM" => new PropensityScoreMatching<double>(matchRatio: 2, caliper: 2, seed: 5),
            "IPW" => new InverseProbabilityWeighting<double>(trimMin: 0.1, trimMax: 0.9, randomSeed: 5),
            _ => new CausalForest<double>(numTrees: 12, maxFeatures: 2, seed: 5, residualFolds: 3,
                outcomeModel: Nearest(models, 7), treatmentModel: Nearest(models, 25)),
        };
    }

    [Theory]
    [InlineData("S", false)]
    [InlineData("S", true)]
    [InlineData("T", false)]
    [InlineData("T", true)]
    [InlineData("X", false)]
    [InlineData("X", true)]
    [InlineData("DR", false)]
    [InlineData("DR", true)]
    [InlineData("PSM", false)]
    [InlineData("IPW", false)]
    [InlineData("Forest", false)]
    [InlineData("Forest", true)]
    public void SavedAndCopiedModels_PredictTheSame(string name, bool supplied)
    {
        var (x, t, y, unseen) = Data.Value;
        var model = Create(name, supplied);
        model.Fit(x, AsDouble(t), y);
        var effects = model.EstimateTreatmentEffect(unseen).ToArray();
        var treated = model.PredictTreated(unseen).ToArray();
        var estimate = model.EstimateATE(x, t, y);

        var loaded = Create(name, supplied);
        loaded.Deserialize(model.Serialize());
        var copy = Assert.IsAssignableFrom<CausalModelBase<double>>(model.DeepCopy());
        var same = Assert.IsAssignableFrom<CausalModelBase<double>>(model.WithParameters(model.GetParameters()));
        foreach (var other in new[] { loaded, copy, same })
        {
            Equal(effects, other.EstimateTreatmentEffect(unseen), 1e-12);
            Equal(treated, other.PredictTreated(unseen), 1e-12);
            var again = other.EstimateATE(x, t, y);
            Assert.Equal(estimate.estimate, again.estimate, 10);
            Assert.Equal(estimate.standardError, again.standardError, 10);
        }

        // Fitting the copy on other data leaves the original alone, and a copy fits like the original.
        copy.Fit(x, AsDouble(t), y);
        Equal(effects, copy.EstimateTreatmentEffect(unseen), 1e-12);
        copy.Fit(x, AsDouble(t), new Vector<double>(y.ToArray().Select(v => -v).ToArray()));
        Equal(effects, model.EstimateTreatmentEffect(unseen), 0);
    }

    [Theory]
    [InlineData("S")]
    [InlineData("T")]
    [InlineData("X")]
    [InlineData("DR")]
    [InlineData("PSM")]
    [InlineData("IPW")]
    [InlineData("Forest")]
    public void HardInputs_GiveAnAnswerOrAClearError(string name)
    {
        var (x, t, y, _) = Data.Value;

        // A constant column says nothing about anyone, so it changes no effect.
        var wide = new Matrix<double>(x.Rows, 4);
        for (int i = 0; i < x.Rows; i++)
        {
            for (int j = 0; j < 3; j++) wide[i, j] = x[i, j];
            wide[i, 3] = 1000;
        }

        var plain = Create(name == "Forest" ? "AllFeatures" : name, false);
        if (name == "Forest") plain = new CausalForest<double>(numTrees: 12, seed: 5);
        plain.Fit(x, AsDouble(t), y);
        var withConstant = name == "Forest" ? new CausalForest<double>(numTrees: 12, seed: 5) : Create(name, false);
        withConstant.Fit(wide, AsDouble(t), y);
        Equal(plain.EstimateTreatmentEffect(x).ToArray(), withConstant.EstimateTreatmentEffect(wide), 1e-5);

        var missing = x.Clone();
        missing[4, 1] = double.NaN;
        var error = Assert.Throws<ArgumentException>(() => Create(name, false).Fit(missing, AsDouble(t), y));
        Assert.Contains("covariate 1 of row 4", error.Message);
        Assert.Throws<ArgumentException>(() => Create(name, false).Fit(x, new Vector<double>(x.Rows), y));
    }

    [Fact]
    public void CausalForest_InvalidSettings_Throw()
    {
        Assert.Throws<ArgumentOutOfRangeException>(() => new CausalForest<double>(numTrees: 0));
        Assert.Throws<ArgumentOutOfRangeException>(() => new CausalForest<double>(maxDepth: -1));
        Assert.Throws<ArgumentOutOfRangeException>(() => new CausalForest<double>(minSamplesLeaf: 0));
        Assert.Throws<ArgumentOutOfRangeException>(() => new CausalForest<double>(maxFeatures: 0));
        Assert.Throws<ArgumentOutOfRangeException>(() => new CausalForest<double>(honestFraction: 1));
        Assert.Throws<ArgumentOutOfRangeException>(() => new CausalForest<double>(sampleFraction: 0));
        Assert.Throws<ArgumentOutOfRangeException>(() => new CausalForest<double>(minSamplesSplit: 1));
        Assert.Throws<ArgumentOutOfRangeException>(() => new CausalForest<double>(maxSplitImbalance: 0.6));
        Assert.Throws<ArgumentOutOfRangeException>(() => new CausalForest<double>(residualFolds: 1));
    }
}
