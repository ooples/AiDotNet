using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Regression;
using AiDotNet.Onnx;
using Newtonsoft.Json;
using Newtonsoft.Json.Linq;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.Regression;

/// <summary>
/// The regression tree and its ensembles against scikit-learn, one option at a time, on inputs with ties, a constant
/// feature, missing values and sample weights. The answers come from scripts/reference-fixtures/tree_regression.py,
/// which keeps a case only when scikit-learn gives the same answer for 25 random states.
/// </summary>
public class TreeRegressionReferenceTests
{
    private static readonly Lazy<Fixture> Reference = new(Load);

    public static IEnumerable<object[]> TreeCases() => Reference.Value.Trees.Select(c => new object[] { c.Name });

    public static IEnumerable<object[]> BoostingCases() => Reference.Value.Boosting.Select(c => new object[] { c.Name });

    public static IEnumerable<object[]> Ensembles() =>
        new[] { "forest", "boosting", "extraTrees", "quantileForest" }.Select(name => new object[] { name });

    [Theory]
    [MemberData(nameof(TreeCases))]
    public void Tree_matches_scikit_learn(string name) => CheckTree<double>(name, 1e-9);

    [Theory]
    [MemberData(nameof(TreeCases))]
    public void Tree_in_single_precision_matches_scikit_learn(string name) => CheckTree<float>(name, 1e-5);

    [Theory]
    [MemberData(nameof(BoostingCases))]
    public void Boosting_matches_scikit_learn(string name)
    {
        var reference = Reference.Value.Boosting.Single(c => c.Name == name);
        var options = new GradientBoostingRegressionOptions
        {
            NumberOfTrees = reference.Options.Value<int>("trees"),
            MaxDepth = reference.Options.Value<int>("maxDepth"),
            LearningRate = reference.Options.Value<double?>("learningRate") ?? 0.1,
            MinSamplesLeaf = reference.Options.Value<int?>("minSamplesLeaf") ?? 1,
            Seed = 1,
        };
        var model = new GradientBoostingRegression<double>(options);
        model.Train(ToMatrix<double>(reference.X), ToVector<double>(reference.Y));

        AssertClose(reference.Train, model.Predict(ToMatrix<double>(reference.X)), 1e-9, "training rows");
        AssertClose(reference.Test, model.Predict(ToMatrix<double>(reference.XTest)), 1e-9, "held-out rows");
        AssertClose(reference.Importances, model.FeatureImportances, 1e-9, "importances");
    }

    [Fact]
    public void Boosting_uses_the_stored_float_baseline_for_its_residuals()
    {
        var x = new Matrix<float>(2, 1);
        x[1, 0] = 1;
        var model = new GradientBoostingRegression<float>(new GradientBoostingRegressionOptions
        {
            NumberOfTrees = 1, MaxDepth = 1, MinSamplesLeaf = 1, MinSamplesSplit = 2, LearningRate = 1.0,
        });
        var y = new Vector<float>(new[] { 100000000f, 100000008f });
        model.Train(x, y);
        Assert.Equal(y.ToArray(), model.Predict(x).ToArray());
    }

    [Fact]
    public void Parameter_reader_cannot_borrow_children_from_the_next_tree()
    {
        var model = new GradientBoostingRegression<double>();
        var invalid = new Vector<double>(new[] { 1.0, 0, 0, 0, 0, 1, 0, 0, 0, 1 });
        Assert.Throws<ArgumentException>(() => model.WithParameters(invalid));
    }

    [Fact]
    public void Onnx_ensemble_keeps_each_trees_missing_direction()
    {
        var trees = new OnnxTreeEnsemble();
        foreach (bool missingLeft in new[] { true, false })
        {
            trees.Add(new AiDotNet.LinearAlgebra.DecisionTreeNode<double>
            {
                FeatureIndex = 0, SplitValue = 1, MissingGoesLeft = missingLeft, IsLeaf = false,
                Left = new AiDotNet.LinearAlgebra.DecisionTreeNode<double> { IsLeaf = true, Prediction = 2 },
                Right = new AiDotNet.LinearAlgebra.DecisionTreeNode<double> { IsLeaf = true, Prediction = 3 },
            }, 0.5);
        }
        var builder = new OnnxGraphBuilder(new OnnxExportOptions());
        OnnxClassicalModelWriter.TreeEnsemble(builder, "x", 1, trees, 0);
        var attributes = Assert.Single(builder.GraphForTesting.Node).Attribute;
        var missing = attributes.Single(a => a.Name == "nodes_missing_value_tracks_true");
        Assert.Equal(new long[] { 1, 0, 0, 0, 0, 0 }, missing.Ints.ToArray());
    }

    [Fact]
    public void Tree_keeps_every_option_through_save_and_load()
    {
        var (x, y) = Data("plain_data");
        var tree = new DecisionTreeRegression<double>(new DecisionTreeOptions
        {
            MaxDepth = 7, MinSamplesSplit = 5, MinSamplesLeaf = 3, MaxFeatures = 0.33, MinImpurityDecrease = 0.001,
            SplitCriterion = SplitCriterion.MeanAbsoluteError, Seed = -1,
        });
        tree.Train(x, y);

        var loaded = new DecisionTreeRegression<double>();
        loaded.Deserialize(tree.Serialize());

        var options = Assert.IsType<DecisionTreeOptions>(loaded.GetOptions());
        Assert.Equal(7, options.MaxDepth);
        Assert.Equal(5, options.MinSamplesSplit);
        Assert.Equal(3, options.MinSamplesLeaf);
        Assert.Equal(0.33, options.MaxFeatures);
        Assert.Equal(0.001, options.MinImpurityDecrease);
        Assert.Equal(SplitCriterion.MeanAbsoluteError, options.SplitCriterion);
        Assert.Equal(-1, options.Seed);
        Assert.Equal(tree.Predict(x).ToArray(), loaded.Predict(x).ToArray());

        // The loaded model trains with those options: no leaf holds fewer than three rows.
        loaded.Train(x, y);
        Assert.All(loaded.Predict(x).ToArray().GroupBy(v => v), leaf => Assert.True(leaf.Count() >= 3));
    }

    [Theory]
    [MemberData(nameof(Ensembles))]
    public void Ensemble_describes_and_copies_its_fitted_trees(string kind)
    {
        // Feature 3 is constant in this dataset, so no tree can use it.
        var (x, y) = Data("constant_feature");
        var model = CreateEnsemble(kind);
        model.Train(x, y);
        double[] expected = model.Predict(x).ToArray();

        var importances = model.GetFeatureImportance();
        Assert.Equal(5, importances.Count);
        Assert.Equal(1.0, importances.Values.Sum(), 1e-9);
        Assert.Equal(0.0, importances["Feature_3"]);
        Assert.True(model.IsFeatureUsed(0));
        Assert.False(model.IsFeatureUsed(3));
        Assert.DoesNotContain(3, model.GetActiveFeatureIndices());

        var parameters = model.GetParameters();
        Assert.Equal(model.ParameterCount, parameters.Length);
        Assert.Equal(expected, model.WithParameters(parameters).Predict(x).ToArray());
        Assert.Equal(expected, model.Clone().Predict(x).ToArray());

        var loaded = CreateEnsemble(kind);
        loaded.Deserialize(model.Serialize());
        Assert.Equal(expected, loaded.Predict(x).ToArray());

        Assert.Throws<ArgumentException>(() => model.WithParameters(parameters.GetSubVector(0, parameters.Length - 1)));
    }

    public static IEnumerable<object[]> SavedModels() => Ensembles().Append(new object[] { "tree" });

    [Theory]
    [MemberData(nameof(SavedModels))]
    public void Model_saved_by_an_earlier_version_is_refused_with_the_reason(string kind)
    {
        var (x, y) = Data("plain_data");
        ITreeBasedRegression<double> model = kind == "tree" ? new DecisionTreeRegression<double>() : CreateEnsemble(kind);
        model.Train(x, y);
        double[] expected = model.Predict(x).ToArray();
        byte[] old = EarlierVersionPayload();

        var error = Assert.Throws<InvalidDataException>(() => model.Deserialize(old));
        Assert.Contains("saved by an earlier AiDotNet version", error.Message);
        Assert.Contains("Train the model again", error.Message);

        string path = Path.Combine(Path.GetTempPath(), Guid.NewGuid().ToString("N") + ".model");
        try
        {
            File.WriteAllBytes(path, old);
            Assert.Contains("saved by an earlier AiDotNet version",
                Assert.Throws<InvalidDataException>(() => model.LoadModel(path)).Message);
        }
        finally
        {
            File.Delete(path);
        }

        // The refused load left the fitted model as it was.
        Assert.Equal(expected, model.Predict(x).ToArray());
    }

    [Fact]
    public void Column_fits_restart_the_seeded_feature_and_threshold_stream()
    {
        // Ensembles fit columns directly, bypassing the public matrix-based training methods.
        var tree = new DecisionTreeRegression<double>(new DecisionTreeOptions
        {
            Seed = 17, MaxDepth = 3, MinSamplesSplit = 2, MinSamplesLeaf = 1,
        }) { UseRandomThresholds = true };
        double[][] columns = { new[] { 0.0, 1, 2, 3, 4, 5 }, new[] { 1.0, 3, 5, 0, 2, 4 } };
        double[] targets = { 0, 1, 2, 3, 4, 5 };
        int[] rows = Enumerable.Range(0, targets.Length).ToArray();

        tree.TrainOnColumns(columns, targets, rows);
        Assert.Equal(17, tree.UsedSeed);
        Assert.False(tree.GetRoot()!.IsLeaf);
        double[] parameters = tree.GetParameters().ToArray();

        tree.TrainOnColumns(columns, targets, rows);
        Assert.Equal(parameters, tree.GetParameters().ToArray());
    }

    [Fact]
    public void Boosting_subsample_follows_the_seed()
    {
        var (x, y) = Data("plain_data");
        double[] Fit(int seed)
        {
            var model = new GradientBoostingRegression<double>(new GradientBoostingRegressionOptions
            {
                NumberOfTrees = 10, SubsampleRatio = 0.5, Seed = seed,
            });
            model.Train(x, y);
            return model.Predict(x).ToArray();
        }

        Assert.Equal(Fit(3), Fit(3));
        Assert.NotEqual(Fit(3), Fit(4));
    }

    [Theory]
    [InlineData(SplitCriterion.VarianceReduction)]
    [InlineData(SplitCriterion.MeanSquaredError)]
    [InlineData(SplitCriterion.MeanAbsoluteError)]
    [InlineData(SplitCriterion.FriedmanMSE)]
    public void Split_score_is_larger_for_the_better_split(SplitCriterion criterion)
    {
        var y = new Vector<double>(new[] { 0.0, 0.0, 0.0, 10.0, 10.0, 10.0 });
        double Score(int left) => StatisticsHelper<double>.CalculateSplitScore(
            y, Enumerable.Range(0, left).ToList(), Enumerable.Range(left, 6 - left).ToList(), criterion);

        Assert.True(Score(3) > Score(1), $"{criterion}: clean split {Score(3)}, poor split {Score(1)}.");
    }

    [Fact]
    public void Single_precision_tree_separates_neighbouring_floats()
    {
        // The midpoint of two neighbouring floats rounds onto one of them.
        int bits = BitConverter.ToInt32(BitConverter.GetBytes(1.0f), 0);
        for (int step = 0; step < 4; step++)
        {
            float lower = BitConverter.ToSingle(BitConverter.GetBytes(bits + step), 0);
            float upper = BitConverter.ToSingle(BitConverter.GetBytes(bits + step + 1), 0);
            var x = new Matrix<float>(2, 1);
            x[0, 0] = lower;
            x[1, 0] = upper;
            var tree = new DecisionTreeRegression<float>();
            tree.Train(x, new Vector<float>(new[] { 1f, 2f }));

            Assert.Equal(new[] { 1f, 2f }, tree.Predict(x).ToArray());
        }
    }

    // The layout before the format header: depth, minimum split size, whole-number max features (-1 for NaN), seed
    // (-1 for none), criterion, importances.
    private static byte[] EarlierVersionPayload()
    {
        using var stream = new MemoryStream();
        using (var writer = new BinaryWriter(stream))
        {
            writer.Write(10);
            writer.Write(2);
            writer.Write(1);
            writer.Write(-1);
            writer.Write((int)SplitCriterion.VarianceReduction);
            writer.Write(1);
            writer.Write(1.0);
        }

        return stream.ToArray();
    }

    private static AsyncDecisionTreeRegressionBase<double> CreateEnsemble(string kind) => kind switch
    {
        "forest" => new RandomForestRegression<double>(new RandomForestRegressionOptions { NumberOfTrees = 8, Seed = 1 }),
        "boosting" => new GradientBoostingRegression<double>(new GradientBoostingRegressionOptions { NumberOfTrees = 8, Seed = 1 }),
        "extraTrees" => new ExtremelyRandomizedTreesRegression<double>(
            new ExtremelyRandomizedTreesRegressionOptions { NumberOfTrees = 8, Seed = 1 }),
        "quantileForest" => new QuantileRegressionForests<double>(
            new QuantileRegressionForestsOptions { NumberOfTrees = 8, Seed = 1 }),
        _ => throw new ArgumentOutOfRangeException(nameof(kind), kind, "Unknown ensemble."),
    };

    private static void CheckTree<T>(string name, double tolerance)
    {
        var reference = Reference.Value.Trees.Single(c => c.Name == name);
        var criterion = reference.Options.Value<string>("criterion");
        var tree = new DecisionTreeRegression<T>(new DecisionTreeOptions
        {
            MaxDepth = reference.Options.Value<int>("maxDepth"),
            MinSamplesLeaf = reference.Options.Value<int?>("minSamplesLeaf") ?? 1,
            MinSamplesSplit = reference.Options.Value<int?>("minSamplesSplit") ?? 2,
            MinImpurityDecrease = reference.Options.Value<double?>("minImpurityDecrease") ?? 0.0,
            SplitCriterion = criterion is null
                ? SplitCriterion.VarianceReduction
                : (SplitCriterion)Enum.Parse(typeof(SplitCriterion), criterion),
            Seed = 1,
        });
        var x = ToMatrix<T>(reference.X);
        var xTest = ToMatrix<T>(reference.XTest);
        if (reference.Weights is null) tree.Train(x, ToVector<T>(reference.Y));
        else tree.TrainWithWeights(x, ToVector<T>(reference.Y), ToVector<T>(reference.Weights));

        AssertClose(reference.Train, tree.Predict(x), tolerance, "training rows");
        AssertClose(reference.Test, tree.Predict(xTest), tolerance, "held-out rows");
        AssertClose(reference.Importances, tree.FeatureImportances, tolerance, "importances");

        // The copies must route every row alike, the ones with missing values included.
        double[] expected = ToDoubles(tree.Predict(xTest));
        Assert.Equal(expected, ToDoubles(tree.Clone().Predict(xTest)));
        Assert.Equal(expected, ToDoubles(tree.WithParameters(tree.GetParameters()).Predict(xTest)));
    }

    private static (Matrix<double> X, Vector<double> Y) Data(string caseName)
    {
        string name = caseName == "plain_data" ? "squared_error" : caseName;
        var reference = Reference.Value.Trees.Single(c => c.Name == name);
        return (ToMatrix<double>(reference.X), ToVector<double>(reference.Y));
    }

    private static void AssertClose<T>(double[] expected, Vector<T> actual, double tolerance, string what)
    {
        double[] values = ToDoubles(actual);
        Assert.Equal(expected.Length, values.Length);
        for (int i = 0; i < expected.Length; i++)
        {
            double allowed = tolerance * Math.Max(1.0, Math.Abs(expected[i]));
            Assert.True(Math.Abs(expected[i] - values[i]) <= allowed,
                $"{what}, entry {i}: scikit-learn {expected[i]:R}, AiDotNet {values[i]:R}.");
        }
    }

    private static double[] ToDoubles<T>(Vector<T> values)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        return values.ToArray().Select(v => ops.ToDouble(v)).ToArray();
    }

    private static Vector<T> ToVector<T>(double[] values)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        return new Vector<T>(values.Select(v => ops.FromDouble(v)).ToArray());
    }

    private static Matrix<T> ToMatrix<T>(double?[][] rows)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        var matrix = new Matrix<T>(rows.Length, rows[0].Length);
        for (int i = 0; i < rows.Length; i++)
        {
            for (int j = 0; j < rows[i].Length; j++) matrix[i, j] = ops.FromDouble(rows[i][j] ?? double.NaN);
        }

        return matrix;
    }

    private static Fixture Load()
    {
        string path = Path.Combine(AppContext.BaseDirectory, "IntegrationTests", "Regression", "ReferenceData",
            "tree_regression_reference.json");
        return JsonConvert.DeserializeObject<Fixture>(File.ReadAllText(path))
            ?? throw new InvalidOperationException($"{path} is empty.");
    }

    private sealed class Fixture
    {
        public List<Case> Trees { get; set; } = new();

        public List<Case> Boosting { get; set; } = new();
    }

    private sealed class Case
    {
        public string Name { get; set; } = string.Empty;

        public JObject Options { get; set; } = new();

        public double?[][] X { get; set; } = Array.Empty<double?[]>();

        public double[] Y { get; set; } = Array.Empty<double>();

        public double[]? Weights { get; set; }

        public double?[][] XTest { get; set; } = Array.Empty<double?[]>();

        public double[] Train { get; set; } = Array.Empty<double>();

        public double[] Test { get; set; } = Array.Empty<double>();

        public double[] Importances { get; set; } = Array.Empty<double>();
    }
}
