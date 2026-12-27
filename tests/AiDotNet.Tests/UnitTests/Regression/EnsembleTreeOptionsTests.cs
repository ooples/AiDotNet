using System;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.Classification.Ensemble;
using AiDotNet.Data.Loaders;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Onnx;
using AiDotNet.Regression;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Regression;

/// <summary>
/// Issue #2970 bug 7: ensembles copied only some DecisionTreeOptions fields into their member trees, so AdaBoostR2
/// dropped MinSamplesLeaf, MinImpurityDecrease and UseSoftTree, QuantileRegressionForests dropped MinImpurityDecrease,
/// and ExtremelyRandomizedTrees dropped SplitCriterion (each gave predictions identical to the defaults). As in
/// scikit-learn, a leaf minimum above half the rows, or an impurity-decrease floor above the total variance, leaves every
/// member tree a single leaf, so the ensemble predicts one constant.
/// </summary>
public class EnsembleTreeOptionsTests
{
    private static (Matrix<double> X, Vector<double> Y) Data()
    {
        var rng = new ReferenceLcg(7);
        var x = new Matrix<double>(120, 2);
        var y = new Vector<double>(120);
        for (int i = 0; i < 120; i++)
        {
            x[i, 0] = rng.Normal();
            x[i, 1] = rng.Normal();
            y[i] = 50 + 20 * x[i, 0] - 10 * x[i, 1] + 5 * rng.Normal();
        }

        return (x, y);
    }

    private static double Spread(Vector<double> predictions) => predictions.ToArray().Max() - predictions.ToArray().Min();

    [Fact]
    [Trait("category", "unit")]
    public void AdaBoostR2_HonorsMinSamplesLeaf()
    {
        var (x, y) = Data();
        var model = new AdaBoostR2Regression<double>(new AdaBoostR2RegressionOptions { MinSamplesLeaf = 61, NumberOfEstimators = 10, Seed = 7 });
        model.Train(x, y);
        var predictions = model.Predict(x);
        Assert.Equal(0.0, Spread(predictions), 9);

        // A constant first learner is too weak to boost on, but it is kept (as scikit-learn keeps it): the model
        // predicts its bootstrap mean, not the zeros of an empty ensemble.
        Assert.InRange(predictions[0], y.ToArray().Min(), y.ToArray().Max());
    }

    /// <summary>
    /// Four rows with MinSamplesLeaf = 3 (no split is possible): the fit keeps the constant learner.
    /// </summary>
    [Fact]
    [Trait("category", "unit")]
    public void AdaBoostR2_UnsplittableFirstLearner_IsKept()
    {
        var x = new Matrix<double>(new double[,] { { 0 }, { 0 }, { 1 }, { 1 } });
        var y = new Vector<double>(new double[] { 10, 10, 11, 11 });
        var model = new AdaBoostR2Regression<double>(new AdaBoostR2RegressionOptions { MinSamplesLeaf = 3, NumberOfEstimators = 5, Seed = 7 });
        model.Train(x, y);
        foreach (double p in model.Predict(x).ToArray())
        {
            Assert.InRange(p, 10.0, 11.0);
        }
    }

    /// <summary>
    /// MinImpurityDecrease is measured in the split criterion's own impurity (scikit-learn): for targets -0.1 / +0.1
    /// split by one binary feature the mean-absolute-error impurity drops by 0.1, the variance by only 0.01, so a 0.05
    /// floor keeps the split under MeanAbsoluteError.
    /// </summary>
    [Fact]
    [Trait("category", "unit")]
    public void MinImpurityDecrease_IsInTheCriterionsUnits()
    {
        var x = new Matrix<double>(100, 1);
        var y = new Vector<double>(100);
        for (int i = 0; i < 100; i++)
        {
            x[i, 0] = i % 2;
            y[i] = i % 2 == 0 ? -0.1 : 0.1;
        }

        var tree = new DecisionTreeRegression<double>(new DecisionTreeOptions
        {
            SplitCriterion = SplitCriterion.MeanAbsoluteError,
            MinImpurityDecrease = 0.05,
            Seed = 7
        });
        tree.Train(x, y);
        var predicted = tree.Predict(x);
        for (int i = 0; i < 100; i++) Assert.Equal(y[i], predicted[i], 12);

        var forest = new RandomForestRegression<double>(new RandomForestRegressionOptions
        {
            SplitCriterion = SplitCriterion.MeanAbsoluteError,
            MinImpurityDecrease = 0.05,
            NumberOfTrees = 10,
            Seed = 7
        });
        forest.Train(x, y);
        var forestPredicted = forest.Predict(x);
        for (int i = 0; i < 100; i++) Assert.Equal(y[i], forestPredicted[i], 9);
    }

    /// <summary>
    /// A missing value must not become a random-threshold bound: with one NaN row the observed values still give
    /// splits, and the forest is not constant.
    /// </summary>
    [Fact]
    [Trait("category", "unit")]
    public void ExtremelyRandomizedTrees_IgnoreNaNWhenDrawingThresholds()
    {
        var x = new Matrix<double>(new double[,] { { double.NaN }, { 0 }, { 1 }, { 2 }, { 3 }, { 0.5 }, { 1.5 }, { 2.5 } });
        var y = new Vector<double>(new double[] { 5, 0, 1, 2, 3, 0.5, 1.5, 2.5 });
        var model = new ExtremelyRandomizedTreesRegression<double>(new ExtremelyRandomizedTreesRegressionOptions
        {
            NumberOfTrees = 10,
            Seed = 7,
            SplitCriterion = SplitCriterion.MeanAbsoluteError
        });
        model.Train(x, y);
        var probe = model.Predict(new Matrix<double>(new double[,] { { 0 }, { 3 } }));
        Assert.True(probe[1] - probe[0] > 1.0, $"predictions at 0 and 3: {probe[0]:F4}, {probe[1]:F4}");
    }

    [Fact]
    [Trait("category", "unit")]
    public void AdaBoostR2_HonorsMinImpurityDecrease()
    {
        var (x, y) = Data();
        var model = new AdaBoostR2Regression<double>(new AdaBoostR2RegressionOptions { MinImpurityDecrease = 1e6, NumberOfEstimators = 10, Seed = 7 });
        model.Train(x, y);
        Assert.Equal(0.0, Spread(model.Predict(x)), 9);
    }

    [Fact]
    [Trait("category", "unit")]
    public void QuantileRegressionForests_HonorsMinImpurityDecrease()
    {
        var (x, y) = Data();
        var model = new QuantileRegressionForests<double>(new QuantileRegressionForestsOptions { MinImpurityDecrease = 1e6, NumberOfTrees = 10, Seed = 7 });
        model.Train(x, y);
        var unconstrained = new QuantileRegressionForests<double>(new QuantileRegressionForestsOptions { NumberOfTrees = 10, Seed = 7 });
        unconstrained.Train(x, y);

        // Single-leaf trees send every row to the same leaf, so every row gets the same prediction.
        Assert.Equal(0.0, Spread(model.Predict(x)), 9);
        Assert.True(Spread(unconstrained.Predict(x)) > 10);
    }

    [Fact]
    [Trait("category", "unit")]
    public void ExtremelyRandomizedTrees_HonorsSplitCriterion()
    {
        var (x, y) = Data();
        var defaults = new ExtremelyRandomizedTreesRegression<double>(new ExtremelyRandomizedTreesRegressionOptions { NumberOfTrees = 10, Seed = 7 });
        defaults.Train(x, y);
        var absolute = new ExtremelyRandomizedTreesRegression<double>(new ExtremelyRandomizedTreesRegressionOptions
        {
            NumberOfTrees = 10,
            Seed = 7,
            SplitCriterion = SplitCriterion.MeanAbsoluteError
        });
        absolute.Train(x, y);

        var a = defaults.Predict(x);
        var b = absolute.Predict(x);
        Assert.True(Enumerable.Range(0, a.Length).Any(i => Math.Abs(a[i] - b[i]) > 1e-9),
            "MeanAbsoluteError gave the same forest as the default variance-reduction criterion");

        double r2 = ReferenceLcg.RSquared(y.ToArray(), b.ToArray());
        Assert.True(r2 > 0.7, $"MeanAbsoluteError forest training R^2 {r2:F4}");
    }

    /// <summary>
    /// UseSoftTree reached AdaBoost.R2's member trees, but no tree read it, so soft and hard trees predicted the same.
    /// A one-split tree on x = 0..9 with y = 0 below 4.5 and 10 above has leaves 0 and 10; as documented, the soft tree
    /// predicts sigma((t - x) / T) * left + (1 - sigma) * right. Reference values: numpy,
    /// 10 * (1 - 1 / (1 + exp(-(4.5 - x) / 2))) for x = 4, 4.5, 7 (T = 2) = 4.3782, 5.0, 7.7730.
    /// </summary>
    [Fact]
    [Trait("category", "unit")]
    public void SoftTree_BlendsTheLeavesBySigmoidGates()
    {
        var x = new Matrix<double>(10, 1);
        var y = new Vector<double>(10);
        for (int i = 0; i < 10; i++)
        {
            x[i, 0] = i;
            y[i] = i < 5 ? 0 : 10;
        }

        var soft = new DecisionTreeRegression<double>(new DecisionTreeOptions { MaxDepth = 1, UseSoftTree = true, SoftTreeTemperature = 2.0, Seed = 1 });
        soft.Train(x, y);
        var hard = new DecisionTreeRegression<double>(new DecisionTreeOptions { MaxDepth = 1, Seed = 1 });
        hard.Train(x, y);

        var query = new Matrix<double>(new double[,] { { 4 }, { 4.5 }, { 7 } });
        var softPrediction = soft.Predict(query);
        Assert.Equal(4.3782, softPrediction[0], 4);
        Assert.Equal(5.0, softPrediction[1], 4);
        Assert.Equal(7.7730, softPrediction[2], 4);
        var hardPrediction = hard.Predict(query);
        Assert.Equal(0.0, hardPrediction[0]);
        Assert.Equal(10.0, hardPrediction[2]);
        Assert.True(soft.UseSoftTree);
    }

    /// <summary>
    /// Two trees built from one options object keep their own soft-prediction settings: switching one tree to soft
    /// mode changes neither the other tree's predictions nor the options, and a clone predicts as its source.
    /// </summary>
    [Fact]
    [Trait("category", "unit")]
    public void Soft_settings_belong_to_the_tree_not_to_a_shared_options_object()
    {
        var x = new Matrix<double>(10, 1);
        var y = new Vector<double>(10);
        for (int i = 0; i < 10; i++)
        {
            x[i, 0] = i;
            y[i] = i < 5 ? 0 : 10;
        }

        var shared = new DecisionTreeOptions { MaxDepth = 1, Seed = 1 };
        var first = new DecisionTreeRegression<double>(shared);
        var second = new DecisionTreeRegression<double>(shared);
        first.Train(x, y);
        second.Train(x, y);
        var query = new Matrix<double>(new double[,] { { 4 } });

        first.UseSoftTree = true;
        first.SoftTreeTemperature = 2.0;

        Assert.False(shared.UseSoftTree);
        Assert.Equal(1.0, shared.SoftTreeTemperature);
        Assert.False(second.UseSoftTree);
        Assert.Equal(0.0, second.Predict(query)[0]);
        Assert.Equal(4.3782, first.Predict(query)[0], 4);
        Assert.Equal(4.3782, ((DecisionTreeRegression<double>)first.Clone()).Predict(query)[0], 4);
    }

    /// <summary>AdaBoost.R2 with UseSoftTree predicts with soft member trees, so its predictions differ from the hard ensemble's.</summary>
    [Fact]
    [Trait("category", "unit")]
    public void AdaBoostR2_UseSoftTree_ChangesThePredictions()
    {
        var (x, y) = Data();
        var hard = new AdaBoostR2Regression<double>(new AdaBoostR2RegressionOptions { NumberOfEstimators = 5, MaxDepth = 3, Seed = 7 });
        hard.Train(x, y);
        var soft = new AdaBoostR2Regression<double>(new AdaBoostR2RegressionOptions
        {
            NumberOfEstimators = 5,
            MaxDepth = 3,
            Seed = 7,
            UseSoftTree = true,
            SoftTreeTemperature = 0.5
        });
        soft.Train(x, y);

        var a = hard.Predict(x);
        var b = soft.Predict(x);
        Assert.True(Enumerable.Range(0, a.Length).Any(i => Math.Abs(a[i] - b[i]) > 1e-6),
            "UseSoftTree gave the same AdaBoost.R2 predictions as hard trees");
        double r2 = ReferenceLcg.RSquared(y.ToArray(), b.ToArray());
        Assert.True(r2 > 0.5, $"Soft-tree AdaBoost.R2 training R^2 {r2:F4}");
    }

    /// <summary>
    /// The conditional inference tree honors UseSoftTree as documented: on a one-split tree with leaves 0 and 10 the
    /// soft prediction is 10 * (1 - sigma((t - x) / T)). The threshold t is solved from the prediction at x = 0 and must
    /// lie between the classes (4 to 5); the prediction at x = 7 must then match the same closed form.
    /// </summary>
    [Fact]
    [Trait("category", "unit")]
    public void ConditionalInferenceTree_SoftTree_BlendsTheLeavesBySigmoidGates()
    {
        var x = new Matrix<double>(10, 1);
        var y = new Vector<double>(10);
        for (int i = 0; i < 10; i++)
        {
            x[i, 0] = i;
            y[i] = i < 5 ? 0 : 10;
        }

        const double temperature = 2.0;
        var soft = new ConditionalInferenceTreeRegression<double>(new ConditionalInferenceTreeOptions { MaxDepth = 1, MinSamplesSplit = 2, MinSamplesLeaf = 5, UseSoftTree = true, SoftTreeTemperature = temperature, Seed = 1 });
        soft.Train(x, y);
        var hard = new ConditionalInferenceTreeRegression<double>(new ConditionalInferenceTreeOptions { MaxDepth = 1, MinSamplesSplit = 2, MinSamplesLeaf = 5, Seed = 1 });
        hard.Train(x, y);

        var query = new Matrix<double>(new double[,] { { 0 }, { 7 } });
        var p = soft.Predict(query);
        double gate0 = 1 - p[0] / 10;
        double threshold = temperature * Math.Log(gate0 / (1 - gate0));
        Assert.InRange(threshold, 4.0 - 1e-9, 5.0 + 1e-9);
        Assert.Equal(10 * (1 - 1 / (1 + Math.Exp(-(threshold - 7) / temperature))), p[1], 9);
        Assert.Equal(new[] { 0.0, 10.0 }, hard.Predict(query).ToArray());
    }

    public static TheoryData<string> SoftTreeEnsembles() => new() { "RandomForest", "GradientBoosting", "ExtremelyRandomizedTrees", "NGBoost" };

    private static AsyncDecisionTreeRegressionBase<double> Ensemble(string name, bool soft) => name switch
    {
        "RandomForest" => new RandomForestRegression<double>(new RandomForestRegressionOptions { NumberOfTrees = 5, MaxDepth = 3, Seed = 7, UseSoftTree = soft, SoftTreeTemperature = 0.5 }),
        "GradientBoosting" => new GradientBoostingRegression<double>(new GradientBoostingRegressionOptions { NumberOfTrees = 5, MaxDepth = 3, Seed = 7, UseSoftTree = soft, SoftTreeTemperature = 0.5 }),
        "ExtremelyRandomizedTrees" => new ExtremelyRandomizedTreesRegression<double>(new ExtremelyRandomizedTreesRegressionOptions { NumberOfTrees = 5, MaxDepth = 3, Seed = 7, UseSoftTree = soft, SoftTreeTemperature = 0.5 }),
        "NGBoost" => new NGBoostRegression<double>(new NGBoostRegressionOptions<double> { NumberOfIterations = 5, MaxDepth = 3, Seed = 7, UseSoftTree = soft, SoftTreeTemperature = 0.5 }),
        _ => throw new ArgumentException(name)
    };

    /// <summary>Ensembles of DecisionTreeRegression members predict with soft members when UseSoftTree is set.</summary>
    [Theory]
    [Trait("category", "unit")]
    [MemberData(nameof(SoftTreeEnsembles))]
    public void Ensemble_UseSoftTree_ChangesThePredictions(string name)
    {
        var (x, y) = Data();
        var hard = Ensemble(name, soft: false);
        hard.Train(x, y);
        var soft = Ensemble(name, soft: true);
        soft.Train(x, y);

        var a = hard.Predict(x);
        var b = soft.Predict(x);
        Assert.True(Enumerable.Range(0, a.Length).Any(i => Math.Abs(a[i] - b[i]) > 1e-6), $"{name}: UseSoftTree gave the hard-tree predictions");
        Assert.All(b.ToArray(), v => Assert.False(double.IsNaN(v) || double.IsInfinity(v)));
    }

    /// <summary>
    /// Models with no splits to soften (the GLM-style GAMLSS, Beta and zero-inflated regressions, and the DeepHit and
    /// DeepSurv neural networks) refuse UseSoftTree instead of ignoring it.
    /// </summary>
    [Theory]
    [Trait("category", "unit")]
    [InlineData("GAMLSS")]
    [InlineData("Beta")]
    [InlineData("ZeroInflated")]
    [InlineData("DeepHit")]
    [InlineData("DeepSurv")]
    public void Models_without_trees_refuse_UseSoftTree(string name)
    {
        AsyncDecisionTreeRegressionBase<double> model = name switch
        {
            "GAMLSS" => new GAMLSSRegression<double>(),
            "Beta" => new BetaRegression<double>(),
            "ZeroInflated" => new ZeroInflatedRegression<double>(),
            "DeepHit" => new DeepHit<double>(),
            _ => new DeepSurv<double>(),
        };
        Assert.Throws<NotSupportedException>(() => model.UseSoftTree = true);
        Assert.False(model.UseSoftTree);
    }

    /// <summary>A model without splits whose options already ask for soft trees is refused before any training runs.</summary>
    [Fact]
    [Trait("category", "unit")]
    public void Train_refuses_a_preset_UseSoftTree_before_training()
    {
        var (x, y) = Data();
        var model = new NoSoftTreeModel(new DecisionTreeOptions { UseSoftTree = true });
        Assert.Throws<NotSupportedException>(() => model.Train(x, y));
        Assert.False(model.Trained);

        var plain = new NoSoftTreeModel(new DecisionTreeOptions());
        plain.Train(x, y);
        Assert.True(plain.Trained);
    }

    private sealed class PresetBeta : BetaRegression<double> { public PresetBeta() => Options.UseSoftTree = true; }

    private sealed class PresetGamlss : GAMLSSRegression<double> { public PresetGamlss() => Options.UseSoftTree = true; }

    private sealed class PresetZeroInflated : ZeroInflatedRegression<double> { public PresetZeroInflated() => Options.UseSoftTree = true; }

    private sealed class PresetDeepHit : DeepHit<double> { public PresetDeepHit() => Options.UseSoftTree = true; }

    private sealed class PresetDeepSurv : DeepSurv<double> { public PresetDeepSurv() => Options.UseSoftTree = true; }

    /// <summary>The models without splits also refuse the option when <c>TrainAsync</c> is called directly.</summary>
    [Theory]
    [Trait("category", "unit")]
    [InlineData("Beta")]
    [InlineData("GAMLSS")]
    [InlineData("ZeroInflated")]
    [InlineData("DeepHit")]
    [InlineData("DeepSurv")]
    public async System.Threading.Tasks.Task TrainAsync_refuses_a_preset_UseSoftTree_before_training(string name)
    {
        var (x, y) = Data();
        AsyncDecisionTreeRegressionBase<double> model = name switch
        {
            "Beta" => new PresetBeta(),
            "GAMLSS" => new PresetGamlss(),
            "ZeroInflated" => new PresetZeroInflated(),
            "DeepHit" => new PresetDeepHit(),
            _ => new PresetDeepSurv(),
        };
        await Assert.ThrowsAsync<NotSupportedException>(() => model.TrainAsync(x, y));
    }

    private sealed class NoSoftTreeModel : AsyncDecisionTreeRegressionBase<double>
    {
        public NoSoftTreeModel(DecisionTreeOptions options) : base(options) { }

        public bool Trained { get; private set; }

        public override System.Threading.Tasks.Task TrainAsync(Matrix<double> x, Vector<double> y)
        {
            Trained = true;
            return System.Threading.Tasks.Task.CompletedTask;
        }

        public override System.Threading.Tasks.Task<Vector<double>> PredictAsync(Matrix<double> input)
            => System.Threading.Tasks.Task.FromResult(new Vector<double>(input.Rows));

        public override AiDotNet.Models.ModelMetadata<double> GetModelMetadata() => new();

        protected override System.Threading.Tasks.Task CalculateFeatureImportancesAsync(int featureCount)
            => System.Threading.Tasks.Task.CompletedTask;
    }

    public static TheoryData<string> SoftSplitModels() => new() { "QuantileForests", "M5", "DART", "EBM" };

    // One feature on [0, 20) with a step of 10 at x = 10, so every model splits there.
    private static (Matrix<double> X, Vector<double> Y) StepData()
    {
        var x = new Matrix<double>(200, 1);
        var y = new Vector<double>(200);
        for (int i = 0; i < 200; i++)
        {
            x[i, 0] = i / 10.0;
            y[i] = x[i, 0] < 10 ? 0.0 : 10.0;
        }

        return (x, y);
    }

    private static AsyncDecisionTreeRegressionBase<double> SoftSplitModel(string name) => name switch
    {
        "QuantileForests" => new QuantileRegressionForests<double>(new QuantileRegressionForestsOptions { NumberOfTrees = 5, MaxDepth = 1, Seed = 7 }),
        "M5" => new M5ModelTree<double>(new M5ModelTreeOptions { MaxDepth = 1 }),
        "DART" => new DARTRegression<double>(new DARTOptions { NumberOfIterations = 20, MaxDepth = 1, MinSamplesLeaf = 5, DropoutRate = 0.0, Seed = 7 }),
        _ => new ExplainableBoostingMachineRegression<double>(new ExplainableBoostingMachineOptions { Seed = 7 }),
    };

    /// <summary>
    /// The model's output at each row. A quantile forest's quantiles are training targets, so its conditional
    /// distribution is read through the mean of its quantiles over a fine grid of levels (the distribution's mean): that
    /// is what the soft gates make smooth.
    /// </summary>
    private static double[] Output(AsyncDecisionTreeRegressionBase<double> model, Matrix<double> rows)
    {
        if (model is QuantileRegressionForests<double> forest)
        {
            var total = new double[rows.Rows];
            for (int level = 1; level < 100; level++)
            {
                var quantiles = forest.PredictQuantileAsync(rows, level / 100.0).GetAwaiter().GetResult();
                for (int i = 0; i < total.Length; i++) total[i] += quantiles[i] / 99.0;
            }

            return total;
        }

        return model.Predict(rows).ToArray();
    }

    private static Matrix<double> Grid(double from, double to, double step)
    {
        int n = (int)Math.Round((to - from) / step) + 1;
        var grid = new Matrix<double>(n, 1);
        for (int i = 0; i < n; i++) grid[i, 0] = from + i * step;
        return grid;
    }

    /// <summary>
    /// Sigmoid-gated soft splits: near the split the soft output moves in small steps (at most a few percent of the
    /// step height between grid points 0.05 apart, at temperature 1), passing through values strictly between the two
    /// sides, where the hard output jumps by the whole step.
    /// </summary>
    [Theory]
    [Trait("category", "unit")]
    [MemberData(nameof(SoftSplitModels))]
    public void Soft_split_output_varies_smoothly_near_the_split(string name)
    {
        var (x, y) = StepData();
        var model = SoftSplitModel(name);
        model.Train(x, y);
        var grid = Grid(8.0123, 12.0123, 0.05);
        var hard = Output(model, grid);
        double hardJump = Enumerable.Range(1, hard.Length - 1).Max(i => Math.Abs(hard[i] - hard[i - 1]));
        Assert.True(hardJump > 3.0, $"{name}: the hard model should jump at the split (largest step {hardJump}).");

        model.SoftTreeTemperature = 1.0;
        model.UseSoftTree = true;
        var soft = Output(model, grid);
        double softJump = Enumerable.Range(1, soft.Length - 1).Max(i => Math.Abs(soft[i] - soft[i - 1]));
        Assert.True(softJump < 0.5, $"{name}: the soft output should move smoothly (largest step {softJump}).");
        Assert.Contains(soft, v => v > 2.0 && v < 8.0);
        Assert.True(soft[soft.Length - 1] - soft[0] > 5.0, $"{name}: the soft output should still rise across the split.");
    }

    /// <summary>As the temperature goes to 0 every gate becomes the hard split's step, so the hard model is recovered.</summary>
    [Theory]
    [Trait("category", "unit")]
    [MemberData(nameof(SoftSplitModels))]
    public void Soft_split_output_recovers_the_hard_model_as_the_temperature_goes_to_zero(string name)
    {
        var (x, y) = StepData();
        var model = SoftSplitModel(name);
        model.Train(x, y);
        var grid = Grid(0.0123, 19.9123, 0.1);
        var hard = Output(model, grid);

        model.SoftTreeTemperature = 1e-7;
        model.UseSoftTree = true;
        var cold = Output(model, grid);
        for (int i = 0; i < hard.Length; i++) Assert.Equal(hard[i], cold[i], 9);

        model.SoftTreeTemperature = 1.0;
        var warm = Output(model, grid);
        Assert.True(Enumerable.Range(0, hard.Length).Max(i => Math.Abs(warm[i] - hard[i])) > 1.0,
            $"{name}: a warm soft model should differ from the hard one near the split.");
    }

    public static TheoryData<string> AllSoftTreeEnsembles() => new() { "RandomForest", "GradientBoosting", "ExtremelyRandomizedTrees", "NGBoost", "AdaBoostR2" };

    private static AsyncDecisionTreeRegressionBase<double> AnyEnsemble(string name, bool soft) => name == "AdaBoostR2"
        ? new AdaBoostR2Regression<double>(new AdaBoostR2RegressionOptions { NumberOfEstimators = 5, MaxDepth = 3, Seed = 7, UseSoftTree = soft, SoftTreeTemperature = 0.5 })
        : Ensemble(name, soft);

    /// <summary>
    /// The fitted member trees predict from their own copies of UseSoftTree and SoftTreeTemperature. Turning soft mode
    /// off on a fitted soft ensemble must give the hard ensemble's predictions, and changing the temperature must change
    /// the soft predictions.
    /// </summary>
    [Theory]
    [Trait("category", "unit")]
    [MemberData(nameof(AllSoftTreeEnsembles))]
    public void Ensemble_soft_settings_changed_after_fitting_reach_the_member_trees(string name)
    {
        var (x, y) = Data();
        var hard = AnyEnsemble(name, soft: false);
        hard.Train(x, y);
        var model = AnyEnsemble(name, soft: true);
        model.Train(x, y);
        var atHalf = model.Predict(x).ToArray();

        model.SoftTreeTemperature = 5.0;
        var atFive = model.Predict(x).ToArray();
        Assert.True(Enumerable.Range(0, atHalf.Length).Any(i => Math.Abs(atHalf[i] - atFive[i]) > 1e-6),
            $"{name}: a new SoftTreeTemperature did not change the fitted members' predictions");

        model.UseSoftTree = false;
        var off = model.Predict(x).ToArray();
        Assert.True(Enumerable.Range(0, off.Length).Any(i => Math.Abs(off[i] - atFive[i]) > 1e-6),
            $"{name}: turning UseSoftTree off did not change the fitted members' predictions");
        if (name is "RandomForest" or "ExtremelyRandomizedTrees")
        {
            // Bagged members are grown without reading their own predictions, so off is exactly the hard ensemble.
            Assert.Equal(hard.Predict(x).ToArray(), off);
        }

        model.SoftTreeTemperature = 0.5;
        model.UseSoftTree = true;
        Assert.Equal(atHalf, model.Predict(x).ToArray());
    }

    /// <summary>
    /// A missing split feature goes right, as in the hard tree, instead of turning the gate and the prediction into NaN.
    /// </summary>
    [Fact]
    [Trait("category", "unit")]
    public void SoftTree_routes_a_missing_feature_right_like_the_hard_tree()
    {
        var x = new Matrix<double>(10, 1);
        var y = new Vector<double>(10);
        for (int i = 0; i < 10; i++)
        {
            x[i, 0] = i;
            y[i] = i < 5 ? 0 : 10;
        }

        var query = new Matrix<double>(new double[,] { { double.NaN } });
        var tree = new DecisionTreeRegression<double>(new DecisionTreeOptions { MaxDepth = 1, UseSoftTree = true, SoftTreeTemperature = 2.0, Seed = 1 });
        tree.Train(x, y);
        var hardTree = new DecisionTreeRegression<double>(new DecisionTreeOptions { MaxDepth = 1, Seed = 1 });
        hardTree.Train(x, y);
        Assert.Equal(hardTree.Predict(query)[0], tree.Predict(query)[0]);

        var ctree = new ConditionalInferenceTreeRegression<double>(new ConditionalInferenceTreeOptions { MaxDepth = 1, MinSamplesSplit = 2, MinSamplesLeaf = 5, UseSoftTree = true, SoftTreeTemperature = 2.0, Seed = 1 });
        ctree.Train(x, y);
        var hardCtree = new ConditionalInferenceTreeRegression<double>(new ConditionalInferenceTreeOptions { MaxDepth = 1, MinSamplesSplit = 2, MinSamplesLeaf = 5, Seed = 1 });
        hardCtree.Train(x, y);
        Assert.Equal(hardCtree.Predict(query)[0], ctree.Predict(query)[0]);
    }

    /// <summary>
    /// The ONNX tree ensemble takes hard splits, so a soft tree, or an ensemble with soft member trees, refuses the
    /// export instead of writing a file that predicts something else; the same models export once soft mode is off.
    /// </summary>
    [Fact]
    [Trait("category", "unit")]
    public void Soft_trees_refuse_ONNX_export()
    {
        var (x, y) = Data();
        var tree = new DecisionTreeRegression<double>(new DecisionTreeOptions { MaxDepth = 2, UseSoftTree = true, Seed = 1 });
        tree.Train(x, y);
        Assert.Throws<OnnxExportUnsupportedException>(() => tree.ConvertToOnnx(new OnnxGraphBuilder(new OnnxExportOptions { OpsetVersion = 17 }), new OnnxLayerInputs("input")));

        foreach (var name in new[] { "RandomForest", "GradientBoosting", "ExtremelyRandomizedTrees" })
        {
            var model = Ensemble(name, soft: true);
            model.Train(x, y);
            var exportable = (IOnnxExportableModel)model;
            Assert.Throws<OnnxExportUnsupportedException>(() => exportable.ConvertToOnnx(new OnnxGraphBuilder(new OnnxExportOptions { OpsetVersion = 17 }), new OnnxLayerInputs("input")));
            model.UseSoftTree = false;
            exportable.ConvertToOnnx(new OnnxGraphBuilder(new OnnxExportOptions { OpsetVersion = 17 }), new OnnxLayerInputs("input"));
        }
    }

    /// <summary>A missing value goes whole to the side the split learned for it, soft or hard.</summary>
    [Theory]
    [Trait("category", "unit")]
    [InlineData(0.0)]
    [InlineData(10.0)]
    public void Soft_tree_sends_a_missing_value_where_the_split_learned(double missingTarget)
    {
        var x = new Matrix<double>(12, 1);
        var y = new Vector<double>(12);
        for (int i = 0; i < 12; i++)
        {
            x[i, 0] = i < 10 ? i : double.NaN;
            y[i] = i < 5 ? 0 : i < 10 ? 10 : missingTarget;
        }

        var tree = new DecisionTreeRegression<double>(new DecisionTreeOptions { MaxDepth = 1, UseSoftTree = true, SoftTreeTemperature = 2.0, Seed = 1 });
        tree.Train(x, y);
        var p = tree.Predict(new Matrix<double>(new double[,] { { double.NaN }, { 4 }, { double.PositiveInfinity }, { double.NegativeInfinity } }));
        Assert.Equal(missingTarget, p[0]);
        Assert.Equal(4.3782, p[1], 4);
        Assert.Equal(10.0, p[2]);
        Assert.Equal(0.0, p[3]);
    }

    public static TheoryData<string> AllSoftModels() => new()
    {
        "RandomForest", "GradientBoosting", "ExtremelyRandomizedTrees", "NGBoost", "AdaBoostR2", "ConditionalInference",
        "QuantileForests", "M5", "DART", "EBM",
    };

    private static AsyncDecisionTreeRegressionBase<double> AnySoftModel(string name, bool soft)
    {
        AsyncDecisionTreeRegressionBase<double> model = name switch
        {
            "QuantileForests" or "DART" or "EBM" => SoftSplitModel(name),

            // Pruning rightly reduces the linear target of Data() to one linear model, without a split to soften.
            "M5" => new M5ModelTree<double>(new M5ModelTreeOptions { MaxDepth = 3, UsePruning = false }),
            "AdaBoostR2" => new AdaBoostR2Regression<double>(new AdaBoostR2RegressionOptions { NumberOfEstimators = 5, MaxDepth = 3, Seed = 7 }),
            "ConditionalInference" => new ConditionalInferenceTreeRegression<double>(new ConditionalInferenceTreeOptions { MaxDepth = 3, Seed = 7 }),
            _ => Ensemble(name, soft: false),
        };
        model.SoftTreeTemperature = 0.5;
        model.UseSoftTree = soft;
        return model;
    }

    /// <summary>
    /// Training uses hard splits whatever UseSoftTree says, so a model trained with it on, and one trained with it off
    /// and switched on afterwards, are the same model.
    /// </summary>
    [Theory]
    [Trait("category", "unit")]
    [MemberData(nameof(AllSoftModels))]
    public void UseSoftTree_changes_prediction_only_not_the_fit(string name)
    {
        var (x, y) = Data();
        var before = AnySoftModel(name, soft: true);
        before.Train(x, y);
        var after = AnySoftModel(name, soft: false);
        after.Train(x, y);
        var hard = after.Predict(x).ToArray();
        after.UseSoftTree = true;

        Assert.Equal(before.Predict(x).ToArray(), after.Predict(x).ToArray());
        before.UseSoftTree = false;
        Assert.Equal(hard, before.Predict(x).ToArray());
    }

    /// <summary>Saving, loading and cloning keep both soft settings, for the model and for its member trees.</summary>
    [Theory]
    [Trait("category", "unit")]
    [MemberData(nameof(AllSoftModels))]
    public void Soft_settings_survive_save_load_and_clone(string name)
    {
        var (x, y) = Data();
        var model = AnySoftModel(name, soft: true);
        model.Train(x, y);
        var expected = model.Predict(x).ToArray();

        var loaded = AnySoftModel(name, soft: false);
        loaded.SoftTreeTemperature = 3.0;
        loaded.Deserialize(model.Serialize());
        Assert.True(loaded.UseSoftTree);
        Assert.Equal(0.5, loaded.SoftTreeTemperature);
        Assert.Equal(expected, loaded.Predict(x).ToArray());

        // Both column spreads were saved, so a relative temperature needs no retraining, whichever spread it uses.
        foreach (var spread in new[] { SoftTreeSpread.InterquartileRange, SoftTreeSpread.StandardDeviation })
        {
            model.ScaleSoftTreeTemperature = loaded.ScaleSoftTreeTemperature = true;
            model.SoftTreeSpread = loaded.SoftTreeSpread = spread;
            var relative = model.Predict(x).ToArray();
            Assert.NotEqual(expected, relative);
            Assert.Equal(relative, loaded.Predict(x).ToArray());
            Assert.Equal(relative, model.Clone().Predict(x).ToArray());
        }

        model.ScaleSoftTreeTemperature = false;

        var clone = (AsyncDecisionTreeRegressionBase<double>)model.Clone();
        Assert.Equal(expected, clone.Predict(x).ToArray());
        clone.UseSoftTree = false;
        Assert.Equal(expected, model.Predict(x).ToArray());
    }

    /// <summary>With a relative temperature the units of the columns do not matter; with a plain one they do.</summary>
    [Theory]
    [Trait("category", "unit")]
    [MemberData(nameof(AllSoftModels))]
    public void A_relative_temperature_does_not_depend_on_the_units(string name)
    {
        var (x, y) = Data();
        var larger = new Matrix<double>(x.Rows, x.Columns);
        for (int i = 0; i < x.Rows; i++)
        {
            for (int j = 0; j < x.Columns; j++) larger[i, j] = 1024 * x[i, j];
        }

        double[] Predictions(Matrix<double> data, bool relative, SoftTreeSpread spread)
        {
            var model = AnySoftModel(name, soft: true);
            model.ScaleSoftTreeTemperature = relative;
            model.SoftTreeSpread = spread;
            model.Train(data, y);
            return model.Predict(data).ToArray();
        }

        foreach (var spread in new[] { SoftTreeSpread.StandardDeviation, SoftTreeSpread.InterquartileRange })
        {
            var small = Predictions(x, true, spread);
            var large = Predictions(larger, true, spread);
            for (int i = 0; i < small.Length; i++) Assert.Equal(small[i], large[i], 6);
        }

        var plain = Predictions(x, false, SoftTreeSpread.StandardDeviation);
        var plainLarger = Predictions(larger, false, SoftTreeSpread.StandardDeviation);
        Assert.Contains(Enumerable.Range(0, plain.Length), i => Math.Abs(plain[i] - plainLarger[i]) > 1e-3);
    }

    [Fact]
    [Trait("category", "unit")]
    public void Single_tree_soft_settings_survive_save_and_load()
    {
        var (x, y) = Data();
        var tree = new DecisionTreeRegression<double>(new DecisionTreeOptions { MaxDepth = 3, Seed = 1 });
        tree.Train(x, y);
        tree.UseSoftTree = true;
        tree.SoftTreeTemperature = 0.5;

        var loaded = new DecisionTreeRegression<double>(new DecisionTreeOptions());
        loaded.Deserialize(tree.Serialize());
        Assert.Equal(tree.Predict(x).ToArray(), loaded.Predict(x).ToArray());
        Assert.True(loaded.UseSoftTree);
    }

    [Theory]
    [Trait("category", "unit")]
    [InlineData(0.0)]
    [InlineData(-1.0)]
    [InlineData(double.NaN)]
    [InlineData(double.PositiveInfinity)]
    public void An_unusable_temperature_is_refused(double temperature)
    {
        Assert.Throws<ArgumentOutOfRangeException>(() => new DecisionTreeOptions { SoftTreeTemperature = temperature });
        var tree = new DecisionTreeRegression<double>(new DecisionTreeOptions());
        Assert.Throws<ArgumentOutOfRangeException>(() => tree.SoftTreeTemperature = temperature);
        var forest = new RandomForestRegression<double>(new RandomForestRegressionOptions());
        Assert.Throws<ArgumentOutOfRangeException>(() => forest.SoftTreeTemperature = temperature);
    }

    /// <summary>The ensembles that train their member trees on shared columns, with their default options and a seed.</summary>
    private static IFullModel<double, Matrix<double>, Vector<double>> ColumnTrainedEnsemble(string name, int? seed) => name switch
    {
        "RandomForestRegression" => new RandomForestRegression<double>(new RandomForestRegressionOptions { Seed = seed }),
        "GradientBoostingRegression" => new GradientBoostingRegression<double>(new GradientBoostingRegressionOptions { Seed = seed }),
        "QuantileRegressionForests" => new QuantileRegressionForests<double>(new QuantileRegressionForestsOptions { Seed = seed }),
        "GradientBoostingClassifier" => new GradientBoostingClassifier<double>(new GradientBoostingClassifierOptions<double> { Seed = seed }),
        _ => throw new ArgumentOutOfRangeException(nameof(name), name, "Unknown model.")
    };

    /// <summary>
    /// A member tree drew its features from a random generator that only the matrix path created, so these models failed
    /// with a NullReferenceException on every dataset.
    /// </summary>
    [Theory(Timeout = 120000)]
    [InlineData("RandomForestRegression", null)]
    [InlineData("RandomForestRegression", 7)]
    [InlineData("GradientBoostingRegression", null)]
    [InlineData("GradientBoostingRegression", 7)]
    [InlineData("QuantileRegressionForests", null)]
    [InlineData("QuantileRegressionForests", 7)]
    [InlineData("GradientBoostingClassifier", null)]
    [InlineData("GradientBoostingClassifier", 7)]
    public async Task Ensembles_TrainThroughTheBuilder_AndRepeatWithASeed(string name, int? seed)
    {
        var (x, y) = Data();
        if (name.EndsWith("Classifier", StringComparison.Ordinal)) y = new Vector<double>(y.Select(value => value > 50 ? 1.0 : 0.0));

        async Task<double[]> Predictions()
        {
            var result = await new AiModelBuilder<double, Matrix<double>, Vector<double>>()
                .ConfigureModel(ColumnTrainedEnsemble(name, seed))
                .ConfigureDataLoader(new InMemoryDataLoader<double, Matrix<double>, Vector<double>>(x, y))
                .BuildAsync();
            return result.Predict(x).ToArray();
        }

        double[] first = await Predictions();
        Assert.True(first.Distinct().Count() > 1, "The model learned nothing.");
        Assert.All(first, value => Assert.False(double.IsNaN(value)));
        if (seed is not null) Assert.Equal(first, await Predictions());
    }

    /// <summary>Every way to train a tree starts its random stream anew and records the seed.</summary>
    [Fact]
    public void ATree_StartsItsRandomStreamOnEveryTrainingPath()
    {
        var (x, y) = Data();
        var columns = DecisionTreeRegression<double>.ToColumns(x);
        int[] rows = Enumerable.Range(0, x.Rows).ToArray();
        var ones = new Vector<double>(Enumerable.Repeat(1.0, x.Rows));
        double[] Fit(int? seed, Action<DecisionTreeRegression<double>> train)
        {
            // Half of the features per node, so that the draw decides the tree.
            var tree = new DecisionTreeRegression<double>(new DecisionTreeOptions { MaxFeatures = 0.5, Seed = seed });
            train(tree);
            Assert.NotNull(tree.UsedSeed);
            if (seed is not null) Assert.Equal(seed, tree.UsedSeed);
            double[] once = tree.Predict(x).ToArray();
            train(tree);
            if (seed is not null) Assert.Equal(once, tree.Predict(x).ToArray());
            return once;
        }

        foreach (int? seed in new int?[] { null, 3 })
        {
            double[] matrix = Fit(seed, tree => tree.Train(x, y));
            double[] weighted = Fit(seed, tree => tree.TrainWithWeights(x, y, ones));
            double[] byColumns = Fit(seed, tree => tree.TrainOnColumns(columns, y.ToArray(), rows));
            if (seed is null) continue;
            Assert.Equal(matrix, weighted);
            Assert.Equal(matrix, byColumns);
        }
    }
}
