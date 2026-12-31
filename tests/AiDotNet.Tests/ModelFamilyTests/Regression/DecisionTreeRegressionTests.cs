using Xunit;
using AiDotNet.LinearAlgebra;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Regression;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.Regression;

public class DecisionTreeRegressionTests : RegressionModelTestBase
{
    /// <summary>Not equivariant under a shift of the targets (issue #2809); see the reason.</summary>
    protected override TargetEquivariance TranslationEquivariance => TargetEquivariance.NotEquivariant(
        "Splits with equal variance reduction in exact arithmetic (any split of a two-row node, for one) are broken by floating-point rounding, which a shift of the targets changes, so the fitted trees can differ at such ties; correctness is checked by the scikit-learn reference instead");

    /// <summary>Not equivariant under a rescaling of the targets (issue #2809); see the reason.</summary>
    protected override TargetEquivariance ScaleEquivariance => TargetEquivariance.NotEquivariant(
        "Splits with equal variance reduction in exact arithmetic (any split of a two-row node, for one) are broken by floating-point rounding, which a rescaling of the targets changes, so the fitted trees can differ at such ties; correctness is checked by the scikit-learn reference instead");

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new DecisionTreeRegression<double>();

    protected override string? Reference => "sklearn.tree.DecisionTreeRegressor(max_depth=6, min_samples_leaf=5)";

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateReferenceModel(RegressionReference reference, int featureCount)
        => new DecisionTreeRegression<double>(new DecisionTreeOptions { MaxDepth = 6, MinSamplesLeaf = 5, MaxFeatures = 1.0, Seed = 0 });

    private const string AtDefaults = "sklearn.tree.DecisionTreeRegressor() defaults: no depth limit";

    protected override IEnumerable<string> FurtherReferences => new[] { AtDefaults };

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateReferenceModel(RegressionReference reference, int featureCount, int seed)
        => new DecisionTreeRegression<double>(new DecisionTreeOptions { Seed = seed });

    [Fact]
    public void LargeTargetValues_UnweightedFitMatchesUnitWeightedFit()
    {
        var x = new Matrix<double>(4, 1);
        for (int i = 0; i < 4; i++) x[i, 0] = i;
        var y = new Vector<double>(new[] { 0.0, 5e153, 5e153, 5e153 });
        var unitWeights = new Vector<double>(new[] { 1.0, 1.0, 1.0, 1.0 });

        var unweighted = new DecisionTreeRegression<double>(new DecisionTreeOptions { Seed = 0 });
        unweighted.Train(x, y);

        var weighted = new DecisionTreeRegression<double>(new DecisionTreeOptions { Seed = 0 });
        weighted.TrainWithWeights(x, y, unitWeights);

        Assert.False(unweighted.FittedRoot!.IsLeaf);
        Assert.Equal(weighted.Predict(x).ToArray(), unweighted.Predict(x).ToArray());
    }
}

/// <summary>
/// Trees grow without a depth limit by default, so nothing that builds, walks, saves, loads or copies a tree may call
/// itself once per level. Every check runs on a thread with a small stack, where such a call chain would end the process.
/// </summary>
public class DeepTreeTests
{
    private const int Rows = 100_000;

    /// <summary>The defaults come from each model's paper or, where it gives none, from its reference implementation.</summary>
    [Fact]
    public void Defaults_are_those_of_the_papers_and_reference_implementations()
    {
        // scikit-learn 1.10.0: max_depth=None for DecisionTreeRegressor and RandomForestRegressor.
        Assert.Equal(int.MaxValue, new DecisionTreeOptions().MaxDepth);
        Assert.Equal(int.MaxValue, new RandomForestRegressionOptions().MaxDepth);

        // Geurts, Ernst and Wehenkel (2006): n_min = 5 for regression, all features, 100 trees, grown fully.
        var extra = new ExtremelyRandomizedTreesRegressionOptions();
        Assert.Equal((int.MaxValue, 5, 1.0, 100), (extra.MaxDepth, extra.MinSamplesSplit, extra.MaxFeatures, extra.NumberOfTrees));

        // scikit-learn: AdaBoostRegressor boosts DecisionTreeRegressor(max_depth=3); GradientBoostingRegressor uses 3.
        Assert.Equal(3, new AdaBoostR2RegressionOptions().MaxDepth);
        Assert.Equal(3, new GradientBoostingRegressionOptions().MaxDepth);
        Assert.Equal(3, new NGBoostRegressionOptions<double>().MaxDepth);

        // Meinshausen (2006): 1000 trees, a third of the variables, more than 10 observations in each node.
        var quantile = new QuantileRegressionForestsOptions();
        Assert.Equal((int.MaxValue, 1000, 1.0 / 3.0, 11),
            (quantile.MaxDepth, quantile.NumberOfTrees, quantile.MaxFeatures, quantile.MinSamplesLeaf));

        // Quinlan (1992): a set is split until it holds few cases or varies little, a subtree gives way only to a model
        // with a lower estimated error, and the smoothing constant is 15.
        var m5 = new M5ModelTreeOptions();
        Assert.Equal((int.MaxValue, 0.0, 15.0), (m5.MaxDepth, m5.PruningFactor, m5.SmoothingConstant));

        // Rashmi and Gilad-Bachrach (2015), Algorithm 1: no shrinkage, no skipped rounds, at least one dropped tree.
        // LightGBM: drop_rate = 0.1.
        var dart = new DARTOptions();
        Assert.Equal((1.0, 0.0, true, 0.1), (dart.LearningRate, dart.SkipDropRate, dart.OneDrop, dart.DropoutRate));

        // partykit: ctree_control(minsplit = 20, minbucket = 7, maxdepth = Inf, alpha = 0.05).
        var conditional = new ConditionalInferenceTreeOptions();
        Assert.Equal((int.MaxValue, 20, 7, 0.05),
            (conditional.MaxDepth, conditional.MinSamplesSplit, conditional.MinSamplesLeaf, conditional.SignificanceLevel));

        // SuperLearner.CV.control(V = 10, stratifyCV = FALSE).
        Assert.Equal((10, false), (new SuperLearnerOptions().NumFolds, new SuperLearnerOptions().UseStratifiedFolds));

        // gamlss.control(c.crit = 0.001, n.cyc = 20); linear terms are fitted without a penalty.
        var gamlss = new GAMLSSOptions();
        Assert.Equal((20, 0.001, false), (gamlss.MaxOuterIterations, gamlss.Tolerance, gamlss.UseRegularization));

        // statsmodels: ZeroInflatedPoisson.fit is maximum likelihood without a penalty.
        var zeroInflated = new ZeroInflatedRegressionOptions();
        Assert.Equal((0.0, 0.0), (zeroInflated.CountL2Regularization, zeroInflated.ZeroInflationL2Regularization));
    }

    /// <summary>Distinct sorted targets give every row its own leaf, a constant target gives one leaf.</summary>
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void Tree_without_a_depth_limit_handles_sorted_and_constant_targets(bool constant) => OnSmallStack(() =>
    {
        var (x, y) = Data(Rows, i => constant ? 7.0 : i);
        var tree = new DecisionTreeRegression<double>();
        tree.Train(x, y);

        Assert.Equal(constant ? 1 : (2 * Rows) - 1, TreeNodes.Count(tree.FittedRoot));
        CheckLifecycle(tree, new DecisionTreeRegression<double>(), x, y.ToArray());
    });

    /// <summary>
    /// Targets 0, 1, 0, 1, ... are cut off one row at a time from an end. scikit-learn 1.10.0's DecisionTreeRegressor()
    /// grows 3999 nodes and depth 1999 on 2000 such rows.
    /// </summary>
    [Theory]
    [InlineData(2000)]
    [InlineData(8000)]
    public void Chain_like_tree_is_grown_as_in_scikit_learn(int rows) => OnSmallStack(() =>
    {
        var (x, y) = Data(rows, i => i % 2);
        var tree = new DecisionTreeRegression<double>();
        tree.Train(x, y);

        Assert.Equal((2 * rows) - 1, TreeNodes.Count(tree.FittedRoot));
        Assert.Equal(rows - 1, Depth(tree.FittedRoot));
        CheckLifecycle(tree, new DecisionTreeRegression<double>(), x, y.ToArray());
    });

    [Fact]
    public void Chain_like_tree_of_an_ensemble_survives_fit_save_load_and_copy() => OnSmallStack(() =>
    {
        var (x, y) = Data(4000, i => i % 2);
        var options = new GradientBoostingRegressionOptions { NumberOfTrees = 1, LearningRate = 1.0, MaxDepth = int.MaxValue, Seed = 1 };
        var model = new GradientBoostingRegression<double>(options);
        model.Train(x, y);

        double[] expected = model.Predict(x).ToArray();
        for (int i = 0; i < expected.Length; i++) Assert.Equal(y[i], expected[i], 9);
        CheckLifecycle(model, new GradientBoostingRegression<double>(), x, expected);
    });

    /// <summary>A chain of 100,000 splits, far deeper than any thread's stack could follow by calls.</summary>
    [Fact]
    public void Tree_of_100_000_levels_predicts_saves_loads_and_copies() => OnSmallStack(() =>
    {
        var (x, y) = Data(4, i => i);
        var tree = new DecisionTreeRegression<double>();
        tree.Train(x, y);
        tree.SetRoot(Chain(Rows));

        var query = new Matrix<double>(3, 1);
        query[0, 0] = -1;
        query[1, 0] = (Rows / 2) - 0.5;
        query[2, 0] = Rows + 5;
        double[] expected = { 0, Rows / 2, Rows };
        CheckLifecycle(tree, new DecisionTreeRegression<double>(), query, expected);
        Assert.True(TreeNodes.SameSplits(tree.FittedRoot, ((DecisionTreeRegression<double>)tree.Clone()).FittedRoot));
        Assert.Equal(expected, tree.WithParameters(tree.GetParameters()).Predict(query).ToArray());
        Assert.Equal(new[] { 0 }, tree.GetActiveFeatureIndices().ToArray());
    });

    [Fact]
    public void Soft_tree_of_100_000_levels_predicts() => OnSmallStack(() =>
    {
        var (x, y) = Data(4, i => i);
        var tree = new DecisionTreeRegression<double>(new DecisionTreeOptions { UseSoftTree = true, SoftTreeTemperature = 1.0 });
        tree.Train(x, y);
        tree.SetRoot(Chain(Rows));

        var query = new Matrix<double>(1, 1);
        query[0, 0] = Rows / 2;

        // Level i keeps a row left with weight s(i - x), so the answer is the sum of level * weight * the product before it.
        double reach = 1.0, expected = 0.0;
        for (int i = 0; i < Rows; i++)
        {
            double left = 1.0 / (1.0 + Math.Exp(query[0, 0] - i));
            expected += reach * left * i;
            reach *= 1.0 - left;
        }

        Assert.Equal(expected + (reach * Rows), tree.Predict(query)[0], 6);
    });

    /// <summary>One feature explains all of a prediction: its SHAP value is the prediction minus the mean target.</summary>
    [Fact]
    public void Tree_shap_follows_a_chain_of_8000_levels() => OnSmallStack(() =>
    {
        var (x, y) = Data(8000, i => i % 2);
        var tree = new DecisionTreeRegression<double>();
        tree.Train(x, y);
        var root = tree.FittedRoot ?? throw new InvalidOperationException("The tree has no root.");
        var explainer = new AiDotNet.Interpretability.Explainers.TreeSHAPExplainer<double>(root, 1, 0.5);
        foreach (int row in new[] { 0, 4001, 7998 })
        {
            Assert.Equal(y[row] - 0.5, explainer.Explain(x.GetRow(row)).ShapValues[0], 9);
        }
    });

    [Theory]
    [InlineData("conditional")]
    [InlineData("m5")]
    public void Other_unlimited_trees_handle_many_sorted_rows(string kind) => OnSmallStack(() =>
    {
        var (x, y) = Data(3000, i => i % 2);
        AiDotNet.Interfaces.IFullModel<double, Matrix<double>, Vector<double>> Create() => kind == "m5"
            ? new M5ModelTree<double>(new M5ModelTreeOptions { MinInstancesPerLeaf = 1, UsePruning = false })
            : new ConditionalInferenceTreeRegression<double>(new ConditionalInferenceTreeOptions
            {
                SignificanceLevel = 1.0, MinSamplesLeaf = 1, MinSamplesSplit = 2,
            });
        var model = Create();
        model.Train(x, y);
        CheckLifecycle(model, Create(), x, model.Predict(x).ToArray());
    });

    /// <summary>A file keeps the depth it was trained with, also when the loaded model is trained further.</summary>
    [Fact]
    public void Saved_depth_wins_over_the_default_when_a_loaded_tree_trains_again()
    {
        var (x, y) = Data(4000, i => i);
        var saved = new DecisionTreeRegression<double>(new DecisionTreeOptions { MaxDepth = 10 });
        saved.Train(x, y);

        var loaded = new DecisionTreeRegression<double>();
        loaded.Deserialize(saved.Serialize());
        loaded.Train(x, y);

        Assert.Equal(10, loaded.MaxDepth);
        Assert.Equal(10, Depth(loaded.FittedRoot));
    }

    private static void CheckLifecycle(
        AiDotNet.Interfaces.IFullModel<double, Matrix<double>, Vector<double>> model,
        AiDotNet.Interfaces.IFullModel<double, Matrix<double>, Vector<double>> empty,
        Matrix<double> x, double[] expected)
    {
        Assert.Equal(expected, model.Predict(x).ToArray());
        Assert.Equal(expected, model.Clone().Predict(x).ToArray());
        empty.Deserialize(model.Serialize());
        Assert.Equal(expected, empty.Predict(x).ToArray());
    }

    // Level i sends x <= i to a leaf that answers i, and everything else one level further down.
    private static DecisionTreeNode<double> Chain(int levels)
    {
        var node = new DecisionTreeNode<double> { IsLeaf = true, Prediction = levels };
        for (int i = levels - 1; i >= 0; i--)
        {
            node = new DecisionTreeNode<double>
            {
                FeatureIndex = 0, SplitValue = i, Threshold = i, IsLeaf = false,
                Left = new DecisionTreeNode<double> { IsLeaf = true, Prediction = i },
                Right = node,
            };
        }

        return node;
    }

    private static int Depth(DecisionTreeNode<double>? root)
    {
        int deepest = 0;
        var pending = new Stack<(DecisionTreeNode<double> Node, int Depth)>();
        if (root is not null) pending.Push((root, 0));
        while (pending.Count > 0)
        {
            var (node, depth) = pending.Pop();
            deepest = Math.Max(deepest, depth);
            if (node.Left is not null) pending.Push((node.Left, depth + 1));
            if (node.Right is not null) pending.Push((node.Right, depth + 1));
        }

        return deepest;
    }

    private static (Matrix<double> X, Vector<double> Y) Data(int rows, Func<int, double> target)
    {
        var x = new Matrix<double>(rows, 1);
        var y = new Vector<double>(rows);
        for (int i = 0; i < rows; i++)
        {
            x[i, 0] = i;
            y[i] = target(i);
        }

        return (x, y);
    }

    private static void OnSmallStack(Action check)
    {
        System.Runtime.ExceptionServices.ExceptionDispatchInfo? failure = null;
        var thread = new Thread(() =>
        {
            try
            {
                check();
            }
            catch (Exception error)
            {
                failure = System.Runtime.ExceptionServices.ExceptionDispatchInfo.Capture(error);
            }
        }, 512 * 1024);
        thread.Start();
        thread.Join();
        failure?.Throw();
    }
}
