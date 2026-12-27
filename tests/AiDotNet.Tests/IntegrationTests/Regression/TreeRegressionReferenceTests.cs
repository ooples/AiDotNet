using System.IO;
using System.IO.Compression;
using AiDotNet.Classification.Boosting;
using AiDotNet.Classification.Ensemble;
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
    public void Payload_without_header_or_state_is_refused_with_the_reason(string kind)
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
    public void Released_fixtures_cover_every_required_model()
    {
        // MemberData enumerates what is present, so a partial regeneration must fail separately.
        string[] required =
        {
            "AdaBoostClassifier", "DARTClassifier", "DecisionTreeRegression", "DeepHit", "DeepSurv",
            "ExplainableBoostingClassifier", "ExplainableBoostingClassifier/pairs",
            "ExplainableBoostingMachineRegression", "ExplainableBoostingMachineRegression/pairs",
            "GradientBoostingClassifier", "GradientBoostingClassifier/three classes", "GradientBoostingRegression",
            "HistGradientBoostingClassifier", "HistGradientBoostingRegression", "M5ModelTree", "M5ModelTree/means",
            "NGBoostClassifier", "NGBoostRegression", "QuantileRegressionForests", "RandomForestRegression",
        };
        Assert.All(required, name => Assert.Contains(name, Reference.Value.Released.Keys));
    }

    [Fact]
    public void AdaBoost_from_the_release_keeps_its_vote_shares_through_a_second_save()
    {
        var x = ReleasedInputs();
        var loaded = new AdaBoostClassifier<double>();
        loaded.Deserialize(Unzip(Reference.Value.Released["AdaBoostClassifier"].File));
        // At (0, -4) the released stumps vote for 2, 1, 0, 1 and 0. Sum their weights by class.
        double[] shares = { 0.3521242059676394, 0.35681742231480423, 0.29105837171755644 };
        void CheckVotes()
        {
            var scores = loaded.PredictProbabilities(x);
            for (int c = 0; c < shares.Length; c++) Assert.Equal(shares[c], scores[0, c], 12);
        }
        CheckVotes();
        loaded.Deserialize(loaded.Serialize());
        CheckVotes();

    }

    [Theory]
    [InlineData("_trees", "[null,{},{}]")]
    [InlineData("_trees", "[{LeftChild:{}},{},{}]")]
    [InlineData("_trees", "[{RightChild:{}},{},{}]")]
    [InlineData("_trees", "[{LeftChild:{},RightChild:{},FeatureIndex:-1},{},{}]")]
    [InlineData("_trees", "[{LeftChild:{},RightChild:{},FeatureIndex:2},{},{}]")]
    [InlineData("_trees", "[{LeftChild:{},RightChild:{},BinThreshold:-1},{},{}]")]
    [InlineData("_binBoundaries", "[null,[0.5]]")]
    public void Incomplete_histogram_splits_are_rejected(string field, string json)
    {
        var payload = Unzip(Reference.Value.Released["HistGradientBoostingClassifier"].File);
        var broken = RewriteEntry(payload, "HistGradientBoostingClassifier." + field, json);
        Assert.Throws<InvalidDataException>(() => new HistGradientBoostingClassifier<double>().Deserialize(broken));
    }

    [Fact]
    public void Histogram_threshold_past_the_final_edge_always_takes_the_left_child()
    {
        var payload = Unzip(Reference.Value.Released["HistGradientBoostingClassifier"].File);
        var model = new HistGradientBoostingClassifier<double>();
        model.Deserialize(RewriteEntry(payload, "HistGradientBoostingClassifier._trees",
            "[{LeftChild:{LeafValue:2},RightChild:{LeafValue:-2},BinThreshold:999},{},{}]"));
        var x = ReleasedInputs();
        double[] first = model.PredictProbabilities(x).GetColumn(0).ToArray();
        model.Deserialize(RewriteEntry(payload, "HistGradientBoostingClassifier._trees", "[{LeafValue:2},{},{}]"));
        Assert.Equal(first, model.PredictProbabilities(x).GetColumn(0).ToArray());
    }

    // Preserve the model body and every other entry. Only the named entry gets other JSON.
    private static byte[] RewriteEntry(byte[] file, string name, string json)
    {
        using var input = new BinaryReader(new MemoryStream(file));
        using var output = new MemoryStream();
        using var writer = new BinaryWriter(output);
        int start = file.Length - 8 - BitConverter.ToInt32(file, file.Length - 8);
        writer.Write(input.ReadBytes(start));
        int entries = input.ReadInt32();
        writer.Write(entries);
        int changed = 0;
        for (int i = 0; i < entries; i++)
        {
            string key = input.ReadString();
            byte[] data = input.ReadBytes(input.ReadInt32());
            if (key == name)
            {
                changed++;
                using var buffer = new MemoryStream();
                using var replacement = new BinaryWriter(buffer);
                replacement.Write(true);
                replacement.Write(JToken.Parse(json).ToString(Formatting.None));
                data = buffer.ToArray();
            }
            writer.Write(key);
            writer.Write(data.Length);
            writer.Write(data);
        }
        Assert.Equal(1, changed);
        writer.Write(checked((int)output.Length - start));
        writer.Write(BitConverter.ToInt32(file, file.Length - 4));
        return output.ToArray();
    }

    // Explainable boosting models with pairs load, but do not predict: see their own test.
    public static IEnumerable<object[]> ReleasedModels(bool refused) => Reference.Value.Released.Keys
        .Where(name => !name.EndsWith("/pairs", StringComparison.Ordinal) && RefusedReleasedModels.Contains(name) == refused).Select(name => new object[] { name });

    // Their scores were wrong in 0.236.1, or the file lacks what the right ones need.
    private static readonly string[] RefusedReleasedModels =
    {
        "GradientBoostingClassifier/three classes", "QuantileRegressionForests",
    };

    /// <summary>Files written with the published 0.236.1 package predict as they did there, also after saving again.</summary>
    [Theory]
    [MemberData(nameof(ReleasedModels), false)]
    public void Model_saved_by_0_236_1_predicts_as_it_did(string name)
    {
        var saved = Reference.Value.Released[name];
        var x = ReleasedInputs();
        var loaded = CreateReleased(name);
        loaded.Deserialize(Unzip(saved.File));

        AssertClose(saved.Expected, loaded.Predict(x), 1e-9, "loaded");
        AssertClose(saved.Expected, loaded.Clone().Predict(x), 1e-9, "copied");
        var again = CreateReleased(name);
        again.Deserialize(loaded.Serialize());
        AssertClose(saved.Expected, again.Predict(x), 1e-9, "saved again");
    }

    /// <summary>
    /// A DARTClassifier of 0.236.1 keeps the dropout and the learning rate it was trained with, not the paper's of new models,
    /// so it is also trained further as before.
    /// </summary>
    [Fact]
    public void DART_classifier_saved_by_0_236_1_keeps_its_dropout()
    {
        var saved = Reference.Value.Released["DARTClassifier"];
        var loaded = CreateReleased("DARTClassifier");
        loaded.Deserialize(Unzip(saved.File));
        var again = CreateReleased("DARTClassifier");
        again.Deserialize(loaded.Serialize());
        foreach (var model in new[] { loaded, loaded.Clone(), again })
        {
            var options = Assert.IsType<DARTClassifierOptions<double>>(((IConfigurableModel<double>)model).GetOptions());
            Assert.False(options.OneDrop);
            Assert.Equal(DARTDropoutType.Uniform, options.DropoutType);
            Assert.Equal(0.1, options.LearningRate);
            Assert.Equal(0.0, options.SkipDropRate);
            AssertClose(saved.Expected, model.Predict(ReleasedInputs()), 1e-9, "older file");
        }
    }

    /// <summary>A load over a trained model leaves nothing of that model behind, and the loaded one can be trained again.</summary>
    [Theory]
    [MemberData(nameof(ReleasedModels), false)]
    public void Model_saved_by_0_236_1_replaces_a_trained_model_and_trains_again(string name)
    {
        var saved = Reference.Value.Released[name];
        var x = ReleasedInputs();
        bool classifies = name.Contains("Classifier");
        var y = new Vector<double>(Enumerable.Range(0, x.Rows).Select(i => classifies ? (x[i, 0] > x[i, 1] ? 1 : 0) : 20 + x[i, 0] - x[i, 1]).ToArray());
        var model = CreateReleased(name);
        model.Train(x, y);
        model.Deserialize(Unzip(saved.File));
        AssertClose(saved.Expected, model.Predict(x), 1e-9, "loaded over a trained model");

        model.Train(x, y);
        double[] retrained = model.Predict(x).ToArray();
        var copy = CreateReleased(name);
        copy.Deserialize(model.Serialize());
        Assert.Equal(retrained, copy.Predict(x).ToArray());
        Assert.NotEqual(saved.Expected, retrained);
    }

    [Theory]
    [MemberData(nameof(ReleasedModels), true)]
    public void Model_saved_by_0_236_1_that_cannot_predict_right_is_refused_with_the_reason(string name)
    {
        var error = Assert.Throws<InvalidDataException>(
            () => CreateReleased(name).Deserialize(Unzip(Reference.Value.Released[name].File)));
        Assert.Contains("saved by an earlier AiDotNet version", error.Message);
        Assert.Contains("Train the model again", error.Message);
    }

    /// <summary>
    /// The importances are those the release reported: the regressor's from the file, the classifier's as shares of the 52
    /// splits counted in the file. They were all 0 because those files hold no gains.
    /// </summary>
    [Theory]
    [InlineData("HistGradientBoostingRegression", 0.16844417855996388, 0.8315558214400361)]
    [InlineData("HistGradientBoostingClassifier", 29.0 / 52, 23.0 / 52)]
    public void Histogram_boosting_saved_by_0_236_1_keeps_its_importances(string name, double first, double second)
    {
        var loaded = CreateReleased(name);
        loaded.Deserialize(Unzip(Reference.Value.Released[name].File));
        var again = CreateReleased(name);
        again.Deserialize(loaded.Serialize());
        foreach (var model in new[] { loaded, again })
        {
            var importances = model.GetFeatureImportance();
            Assert.Equal(2, importances.Count);
            Assert.Equal(first, importances["Feature_0"], 12);
            Assert.Equal(second, importances["Feature_1"], 12);
        }
    }

    [Theory]
    [InlineData("\"FeatureIndex\":1", "\"FeatureIndex\":9", "splits on feature 9")]
    [InlineData("\"BinThreshold\":10", "\"BinThreshold\":-1", "bin threshold -1")]
    [InlineData("\"RightChild\":{", "\"RightChilx\":{", "one side")]
    public void Damaged_histogram_boosting_trees_of_0_236_1_are_refused(string text, string damaged, string reason)
    {
        // One character is one byte in this encoding, so the lengths stored in the file stay right.
        var bytes = System.Text.Encoding.GetEncoding("iso-8859-1");
        string file = bytes.GetString(Unzip(Reference.Value.Released["HistGradientBoostingClassifier"].File));
        int at = file.IndexOf(text, StringComparison.Ordinal);
        Assert.True(at >= 0);
        byte[] changed = bytes.GetBytes(file.Substring(0, at) + damaged + file.Substring(at + text.Length));

        var error = Assert.Throws<InvalidDataException>(() => CreateReleased("HistGradientBoostingClassifier").Deserialize(changed));
        Assert.Contains(reason, error.Message);
    }

    /// <summary>The first feature's bins are missing: every row used to go left at its splits.</summary>
    [Fact]
    public void A_histogram_boosting_regressor_of_0_236_1_without_a_features_bins_is_refused()
    {
        byte[] file = Unzip(Reference.Value.Released["HistGradientBoostingRegression"].File);
        byte[] name = System.Text.Encoding.UTF8.GetBytes("HistGradientBoostingRegression._binThresholds");
        int at = Enumerable.Range(0, file.Length - name.Length).First(i => file.AsSpan(i, name.Length).SequenceEqual(name))
            + name.Length + sizeof(int);
        Assert.Equal(2, BitConverter.ToInt32(file, at));

        // [2, n0, values, n1, values] becomes [2, -1, n0 + n1, values, values], which has the same length.
        int first = at + sizeof(int), n0 = BitConverter.ToInt32(file, first);
        int second = first + sizeof(int) + n0 * sizeof(double), n1 = BitConverter.ToInt32(file, second);
        byte[] values = file.Skip(first + sizeof(int)).Take(n0 * sizeof(double)).ToArray();
        BitConverter.GetBytes(-1).CopyTo(file, first);
        BitConverter.GetBytes(n0 + n1).CopyTo(file, first + sizeof(int));
        values.CopyTo(file, first + 2 * sizeof(int));

        var error = Assert.Throws<InvalidDataException>(() => CreateReleased("HistGradientBoostingRegression").Deserialize(file));
        Assert.Contains("for which it holds no bins", error.Message);
    }

    /// <summary>The refusal comes while the file is read; the model used to lose its training targets by then.</summary>
    [Fact]
    public async Task A_quantile_forest_that_refuses_a_file_of_0_236_1_still_predicts()
    {
        var x = ReleasedInputs();
        var model = new QuantileRegressionForests<double>(new QuantileRegressionForestsOptions { NumberOfTrees = 3, Seed = 1 });
        model.Train(x, new Vector<double>(Enumerable.Range(0, x.Rows).Select(i => x[i, 0] - x[i, 1]).ToArray()));
        double[] before = (await model.PredictQuantileAsync(x, 0.8)).ToArray();

        Assert.Throws<InvalidDataException>(
            () => model.Deserialize(Unzip(Reference.Value.Released["QuantileRegressionForests"].File)));

        Assert.Equal(before, (await model.PredictQuantileAsync(x, 0.8)).ToArray());
    }

    /// <summary>
    /// The release gave distributions of the standardized targets. The file holds the mean and standard deviation of the
    /// targets, so the distributions are now those of the targets. The numbers were calculated from the trees in the file
    /// with Python's statistics.NormalDist.
    /// </summary>
    [Fact]
    public async Task NGBoost_saved_by_0_236_1_gives_distributions_in_the_units_of_the_targets()
    {
        var saved = Reference.Value.Released["NGBoostRegression"];
        var x = ReleasedInputs();
        var loaded = new NGBoostRegression<double>();
        loaded.Deserialize(Unzip(saved.File));
        var again = new NGBoostRegression<double>();
        again.Deserialize(loaded.Serialize());
        foreach (var model in new[] { loaded, again })
        {
            var distributions = await model.PredictDistributionsAsync(x);
            AssertClose(saved.Expected, new Vector<double>(distributions.Select(distribution => distribution.Mean).ToArray()), 1e-9, "means");
            Assert.Equal(11.936287915291674, distributions[0].StdDev, 9);
            Assert.Equal(12.339099482541803, distributions[2].StdDev, 9);

            // The library's normal quantile is an approximation with a relative error of about 1e-9.
            var (lower, upper) = await model.PredictIntervalAsync(x);
            Assert.Equal(16.313139317083024, lower[0], 5);
            Assert.Equal(63.102528163227745, upper[0], 5);
            Assert.Equal(14.915937605365478, lower[2], 5);
            Assert.Equal(63.28431878024297, upper[2], 5);
        }
    }

    /// <summary>
    /// The survival networks of 0.236.1 keep their old rule only until they are trained again: then they equal a new model
    /// with the same options, and a file without the marks of the old rules clears them too.
    /// </summary>
    [Theory]
    [InlineData("DeepSurv")]
    [InlineData("DeepHit")]
    public void Survival_network_saved_by_0_236_1_follows_the_new_rule_once_trained_again(string name)
    {
        var x = ReleasedInputs();
        var y = new Vector<double>(Enumerable.Range(0, x.Rows).Select(i => 20 + x[i, 0] - x[i, 1]).ToArray());
        IFullModel<double, Matrix<double>, Vector<double>> fresh = name == "DeepSurv"
            ? new DeepSurv<double>(new DeepSurvOptions<double>
            {
                HiddenLayerSize = 2, NumHiddenLayers = 1, Epochs = 2, Seed = 1, BatchSize = 32, DropoutRate = 0.1,
                EarlyStoppingPatience = 10, L2Regularization = 0.001, LearningRate = 0.01, UseBatchNormalization = true,
            })
            : new DeepHit<double>(new DeepHitOptions<double>
            {
                HiddenLayerSize = 2, NumSharedLayers = 1, NumCauseLayers = 1, Epochs = 2, Seed = 1, BatchSize = 64,
                DropoutRate = 0.1, EarlyStoppingPatience = 10, L2Regularization = 0.001, LearningRate = 0.001,
                UseBatchNormalization = true,
            });
        fresh.Train(x, y);
        double[] expected = fresh.Predict(x).ToArray();

        byte[] released = Unzip(Reference.Value.Released[name].File);
        var model = CreateReleased(name);
        model.Deserialize(released);
        model.Train(x, y);
        Assert.Equal(expected, model.Predict(x).ToArray());

        // The reader skips an entry whose name it does not know. The new names have the same length.
        var bytes = System.Text.Encoding.GetEncoding("iso-8859-1");
        string file = bytes.GetString(fresh.Serialize());
        string[] marks = name == "DeepSurv" ? new[] { "_averagesSurvivalAtEvents" } : new[] { "_lacksEventFreeOutput", "_timesGivenAnEvent" };
        foreach (string mark in marks)
        {
            Assert.Contains(name + "." + mark, file);
            file = file.Replace(name + "." + mark, name + "." + new string('x', mark.Length));
        }

        // Two unknown entries of one name would be refused, but the two marks differ in length.
        model.Deserialize(released);
        model.Deserialize(bytes.GetBytes(file));
        Assert.Equal(expected, model.Predict(x).ToArray());
    }

    /// <summary>The network of 0.236.1 had no output for "no event by the end", so its probabilities sum to one.</summary>
    [Fact]
    public void DeepHit_saved_by_0_236_1_keeps_its_probabilities()
    {
        var x = ReleasedInputs();
        double[] Totals(DeepHit<double> model)
        {
            var pmf = model.PredictPMF(x);
            return Enumerable.Range(0, x.Rows).Select(i => Enumerable.Range(0, pmf.Shape[2]).Sum(bin => pmf[i, 0, bin])).ToArray();
        }

        var model = new DeepHit<double>();
        model.Deserialize(Unzip(Reference.Value.Released["DeepHit"].File));
        Assert.All(Totals(model), total => Assert.Equal(1.0, total, 8));

        model.Train(x, new Vector<double>(Enumerable.Range(0, x.Rows).Select(i => 20 + x[i, 0] - x[i, 1]).ToArray()));
        Assert.All(Totals(model), total => Assert.InRange(total, 0.0, 0.9999));
    }

    /// <summary>A Poisson distribution of standardized targets, for one, says nothing about the targets.</summary>
    [Fact]
    public async Task NGBoost_saved_by_0_236_1_refuses_distributions_that_have_no_location_and_scale()
    {
        var x = ReleasedInputs();
        var model = new NGBoostRegression<double>(new NGBoostRegressionOptions<double> { NumberOfIterations = 3, DistributionType = NGBoostDistributionType.Exponential });
        model.Train(x, new Vector<double>(Enumerable.Range(0, x.Rows).Select(i => 20 + x[i, 0] - x[i, 1]).ToArray()));
        SetField(model, "_standardizedTargets", true);
        var error = await Assert.ThrowsAsync<InvalidOperationException>(() => model.PredictDistributionsAsync(x));
        Assert.Contains("Train the model again", error.Message);

        model.Train(x, new Vector<double>(Enumerable.Range(0, x.Rows).Select(i => 20 + x[i, 0] - x[i, 1]).ToArray()));
        Assert.Equal(x.Rows, (await model.PredictDistributionsAsync(x)).Length);
    }

    /// <summary>
    /// A file without the entry that marks a fit of 0.236.1 holds no such fit. The instance used to keep the mark of the
    /// file it had loaded before, and then gave its distributions in the wrong units.
    /// </summary>
    [Fact]
    public async Task NGBoost_forgets_the_file_of_0_236_1_when_it_loads_one_without_that_entry()
    {
        var x = ReleasedInputs();
        var current = new NGBoostRegression<double>(new NGBoostRegressionOptions<double> { NumberOfIterations = 3 });
        current.Train(x, new Vector<double>(Enumerable.Range(0, x.Rows).Select(i => x[i, 0] - x[i, 1]).ToArray()));

        // The reader skips an entry whose name it does not know. The new name has the same length, so the file stays valid.
        const string entry = "NGBoostRegression._standardizedTargets";
        var bytes = System.Text.Encoding.GetEncoding("iso-8859-1");
        string file = bytes.GetString(current.Serialize());
        int at = file.IndexOf(entry, StringComparison.Ordinal);
        Assert.True(at >= 0);
        byte[] without = bytes.GetBytes(file.Substring(0, at) + entry.Replace("_standardized", "_unknownEntry") + file.Substring(at + entry.Length));

        var model = new NGBoostRegression<double>(new NGBoostRegressionOptions<double> { NumberOfIterations = 3 });
        model.Deserialize(Unzip(Reference.Value.Released["NGBoostRegression"].File));
        model.Deserialize(without);

        Assert.Equal(x.Rows, (await model.PredictDistributionsAsync(x)).Length);
        Assert.Equal(current.Predict(x).ToArray(), model.Predict(x).ToArray());
    }

    /// <summary>
    /// Both explainable boosting models of 0.236.1 left their pairs out of the file. They load, also when saved again, but
    /// neither predict nor explain until they are trained again.
    /// </summary>
    [Theory]
    [InlineData("ExplainableBoostingClassifier/pairs")]
    [InlineData("ExplainableBoostingMachineRegression/pairs")]
    public void Explainable_boosting_saved_by_0_236_1_without_its_pairs_answers_only_after_training_again(string name)
    {
        var x = ReleasedInputs();
        bool classifies = name.Contains("Classifier");
        void Explain(IFullModel<double, Matrix<double>, Vector<double>> model)
        {
            if (model is ExplainableBoostingClassifier<double> classifier) classifier.ExplainPrediction(x.GetRow(0));
            else Assert.IsType<ExplainableBoostingMachineRegression<double>>(model).GetFeatureContributions(x.GetRow(0));
        }

        var loaded = CreateReleased(name);
        loaded.Deserialize(Unzip(Reference.Value.Released[name].File));
        var again = CreateReleased(name);
        again.Deserialize(loaded.Serialize());
        foreach (var model in new[] { loaded, again })
        {
            foreach (var use in new Action[] { () => model.Predict(x), () => Explain(model) })
            {
                Assert.Contains("left its feature interactions out of the file",
                    Assert.Throws<InvalidOperationException>(use).Message);
            }

            model.Train(x, new Vector<double>(Enumerable.Range(0, x.Rows)
                .Select(i => classifies ? (x[i, 0] > x[i, 1] ? 1 : 0) : x[i, 0] - x[i, 1]).ToArray()));
            double[] predicted = model.Predict(x).ToArray();
            Explain(model);
            var copy = CreateReleased(name);
            copy.Deserialize(model.Serialize());
            Assert.Equal(predicted, copy.Predict(x).ToArray());
        }
    }

    /// <summary>MaxInteractionBins was the number of pairs in 0.236.1 and is never read as bins.</summary>
    [Fact]
    public void Explainable_boosting_saved_by_0_236_1_keeps_its_pair_count_as_pairs()
    {
        var options = new ExplainableBoostingMachineOptions();
        new ExplainableBoostingMachineRegression<double>(options)
            .Deserialize(Unzip(Reference.Value.Released["ExplainableBoostingMachineRegression"].File));
        Assert.Equal(64, options.MaxInteractionBins);
        Assert.Equal(10, options.MaxInteractions);
    }

    // A payload from before the header, which still had the state of today: version 1 put a marker and its number in front.
    private static byte[] WithoutHeader(byte[] file) => file.Skip(2 * sizeof(int)).ToArray();

    /// <summary>A file without a header can hold the leaf models already. Rebuilding them gave each leaf its mean.</summary>
    [Fact]
    public void M5_model_tree_keeps_the_leaf_models_of_a_file_without_header()
    {
        var x = new Matrix<double>(60, 1);
        for (int i = 0; i < x.Rows; i++) x[i, 0] = 0.1 * i;
        double[] line = Enumerable.Range(0, x.Rows).Select(i => 2 * x[i, 0] + 1).ToArray();
        var trained = new M5ModelTree<double>();
        trained.Train(x, new Vector<double>(line));
        AssertClose(line, trained.Predict(x), 1e-6, "trained");

        var loaded = new M5ModelTree<double>();
        loaded.Deserialize(WithoutHeader(trained.Serialize()));
        AssertClose(line, loaded.Predict(x), 1e-6, "loaded");
        var again = new M5ModelTree<double>();
        again.Deserialize(loaded.Serialize());
        AssertClose(line, again.Predict(x), 1e-6, "saved again");

        // Models of another width are refused, and the loaded one keeps what it had.
        SetField(trained, "_leafModels", new List<Vector<double>> { new(new[] { 1.0 }) });
        Assert.Throws<InvalidDataException>(() => loaded.Deserialize(WithoutHeader(trained.Serialize())));
        AssertClose(line, loaded.Predict(x), 1e-6, "after a refused file");
    }

    private static void SetField(object model, string name, object value)
        => (model.GetType().GetField(name, System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic)
            ?? throw new InvalidOperationException($"{name} is missing.")).SetValue(model, value);

    /// <summary>A file without a header can hold the pairs already. Only one that lacks them cannot predict.</summary>
    [Fact]
    public void Explainable_boosting_keeps_the_pairs_of_a_file_without_header()
    {
        // The sign of a product: only the pair explains it.
        var x = new Matrix<double>(196, 2);
        for (int i = 0; i < x.Rows; i++)
        {
            x[i, 0] = i % 14 - 6.5;
            x[i, 1] = i / 14 - 6.5;
        }

        double[] target = Enumerable.Range(0, x.Rows).Select(i => (double)Math.Sign(x[i, 0] * x[i, 1])).ToArray();
        ExplainableBoostingMachineRegression<double> New()
            => new(new ExplainableBoostingMachineOptions { DetectInteractions = true, Seed = 1 });
        var trained = New();
        trained.Train(x, new Vector<double>(target));
        var expected = trained.Predict(x).ToArray();
        int signs = Enumerable.Range(0, x.Rows).Count(i => expected[i] * target[i] > 0);
        Assert.True(signs > 180, $"The pair gave the sign of {signs} of {x.Rows} rows.");

        var loaded = New();
        loaded.Deserialize(WithoutHeader(trained.Serialize()));
        var again = New();
        again.Deserialize(loaded.Serialize());
        foreach (var model in new[] { loaded, again })
        {
            Assert.Equal(expected, model.Predict(x).ToArray());
            Assert.Single(model.InteractionTerms);
        }

        // A matrix without its pair of features is refused, and the loaded model keeps what it had.
        SetField(trained, "_interactionPairs", Array.Empty<int>());
        Assert.Throws<InvalidDataException>(() => loaded.Deserialize(WithoutHeader(trained.Serialize())));
        Assert.Equal(expected, loaded.Predict(x).ToArray());

        // The pairs of an earlier model must not stand in for those a file lacks.
        loaded.Deserialize(Unzip(Reference.Value.Released["ExplainableBoostingMachineRegression/pairs"].File));
        Assert.Empty(loaded.InteractionTerms);
        Assert.Throws<InvalidOperationException>(() => loaded.Predict(ReleasedInputs()));
    }

    private static IFullModel<double, Matrix<double>, Vector<double>> CreateReleased(string name) => name.Split('/')[0] switch
    {
        "AdaBoostClassifier" => new AdaBoostClassifier<double>(),
        "DARTClassifier" => new DARTClassifier<double>(),
        "GradientBoostingClassifier" => new GradientBoostingClassifier<double>(),
        "HistGradientBoostingClassifier" => new HistGradientBoostingClassifier<double>(),
        "NGBoostClassifier" => new NGBoostClassifier<double>(),
        "DecisionTreeRegression" => new DecisionTreeRegression<double>(),
        "DeepHit" => new DeepHit<double>(),
        "DeepSurv" => new DeepSurv<double>(),
        "ExplainableBoostingClassifier" => new ExplainableBoostingClassifier<double>(),
        "ExplainableBoostingMachineRegression" => new ExplainableBoostingMachineRegression<double>(),
        "GradientBoostingRegression" => new GradientBoostingRegression<double>(new GradientBoostingRegressionOptions()),
        "HistGradientBoostingRegression" => new HistGradientBoostingRegression<double>(),
        "M5ModelTree" => new M5ModelTree<double>(),
        "NGBoostRegression" => new NGBoostRegression<double>(),
        "QuantileRegressionForests" => new QuantileRegressionForests<double>(new QuantileRegressionForestsOptions()),
        "RandomForestRegression" => new RandomForestRegression<double>(new RandomForestRegressionOptions()),
        _ => throw new ArgumentException($"No released model '{name}'.", nameof(name)),
    };

    // The rows the files were trained on (scripts/reference-fixtures/README.md).
    private static Matrix<double> ReleasedInputs()
    {
        var x = new Matrix<double>(60, 2);
        for (int i = 0; i < 60; i++)
        {
            x[i, 0] = i % 13 * 0.5;
            x[i, 1] = i * 7 % 17 - 4;
        }

        return x;
    }

    private static byte[] Unzip(string packed)
    {
        using var zip = new GZipStream(new MemoryStream(Convert.FromBase64String(packed)), CompressionMode.Decompress);
        using var file = new MemoryStream();
        zip.CopyTo(file);
        return file.ToArray();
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
                $"{what}, entry {i}: expected {expected[i]:R}, AiDotNet {values[i]:R}.");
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
        public Dictionary<string, ReleasedModel> Released { get; set; } = new();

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

    private sealed class ReleasedModel
    {
        public string File { get; set; } = "";
        public double[] Expected { get; set; } = [];
    }
}
