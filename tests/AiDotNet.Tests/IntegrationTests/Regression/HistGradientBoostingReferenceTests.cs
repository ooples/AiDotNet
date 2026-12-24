using System.IO;
using System.Reflection;
using AiDotNet.Classification.Boosting;
using AiDotNet.Data.Loaders;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Models;
using AiDotNet.Models.Options;
using AiDotNet.Models.Results;
using AiDotNet.Regression;
using AiDotNet.TreeBoosting;
using Newtonsoft.Json;
using Newtonsoft.Json.Linq;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.Regression;

/// <summary>
/// Histogram gradient boosting, regression and classification, against scikit-learn, one option at a time. The answers
/// come from scripts/reference-fixtures/hist_gradient_boosting.py.
/// </summary>
public class HistGradientBoostingReferenceTests
{
    private static readonly Lazy<Fixture> Reference = new(Load);

    public static IEnumerable<object[]> AllCases() => Reference.Value.Cases.Select(c => new object[] { c.Name });

    public static IEnumerable<object[]> UnweightedCases()
        => Reference.Value.Cases.Where(c => c.Weights is null).Select(c => new object[] { c.Name });

    public static IEnumerable<object[]> Distributions() => Reference.Value.Distributions.Select(d => new object[] { d.Name });

    public static IEnumerable<object[]> Kinds() => new[] { new object[] { false }, new object[] { true } };

    [Theory]
    [InlineData(-1)]
    [InlineData(2)]
    [InlineData(int.MaxValue)]
    public void Saved_interaction_groups_reject_invalid_lengths(int length)
    {
        Assert.Throws<InvalidDataException>(() => BoostedModelBinding.ReadInteractionGroups(new[] { 1, 3, length, 2 }));
    }

    [Fact]
    public void Saved_interaction_groups_keep_empty_groups_and_their_order()
    {
        Assert.Null(BoostedModelBinding.ReadInteractionGroups(null));
        var groups = BoostedModelBinding.ReadInteractionGroups(new[] { 0, 2, 3, 1, 1, 0 });
        Assert.Equal(new[] { Array.Empty<int>(), new[] { 3, 1 }, new[] { 0 } }, groups);
    }

    [Theory]
    [InlineData(0, 0)]
    [InlineData(-1, 2)]
    [InlineData(1, 1)]
    [InlineData(1, 3)]
    public void Saved_boosted_trees_require_distinct_forward_children(int left, int right)
    {
        var tree = new BoostedTree(new[]
        {
            new BoostedTree.Node { Feature = 0, Left = left, Right = right, CategorySet = -1 },
            new BoostedTree.Node { Feature = -1, Value = 2 },
            new BoostedTree.Node { Feature = -1, Value = 3 },
        }, Array.Empty<ulong[]>());
        var model = new BoostedTreeModel(1, new[] { 0.0 }, new List<BoostedTree[]> { new[] { tree } },
            new double[]?[] { null }, ColumnSpreads.Empty(1));
        Assert.Throws<InvalidDataException>(() => BoostedTreeModel.FromBytes(model.ToBytes()));
    }

    [Theory]
    [InlineData(double.PositiveInfinity, 1.0)]
    [InlineData(4.0, 0.0)]
    public void Soft_boosted_tree_keeps_inclusive_hard_boundaries(double threshold, double temperature)
    {
        var tree = new BoostedTree(new[]
        {
            new BoostedTree.Node { Feature = 0, Value = threshold, Left = 1, Right = 2, CategorySet = -1 },
            new BoostedTree.Node { Feature = -1, Value = 2 },
            new BoostedTree.Node { Feature = -1, Value = 3 },
        }, Array.Empty<ulong[]>());
        double[][] x = { new[] { threshold } };
        double[]?[] categories = { null };
        Assert.Equal(2.0, tree.Predict(x, categories, 0));
        Assert.Equal(2.0, tree.PredictSoft(x, categories, 0, new GateTemperatures(temperature, null)));
        Assert.Equal(0.0, SoftSplit.LeftWeight(threshold, threshold, temperature, missingGoesLeft: false));
    }

    [Fact]
    public void Extreme_finite_values_keep_distinct_bins_and_finite_spreads()
    {
        double Edges(double[] column, int bins, double[]? weights = null) => Assert.Single(
            BinnedData.Create(new[] { column }, weights, bins, new[] { false }, new Random(1),
                new ParallelOptions { MaxDegreeOfParallelism = 1 }).Features[0].Edges);

        Assert.InRange(Edges(new[] { -1.6e308, -1.2e308 }, 2), -1.41e308, -1.39e308);
        Assert.InRange(Edges(new[] { 1.2e308, 1.6e308 }, 2), 1.39e308, 1.41e308);
        Assert.Equal(0, Edges(new[] { -1.4e308, -1e308, 1e308, 1.4e308 }, 2));
        Assert.InRange(Edges(new[] { -1.7e308, -1.6e308, -1.2e308, -1e308 }, 2, new[] { 1.0, 1, 1, 1 }), -1.41e308, -1.39e308);
        var endpoints = new[] { -1e308, 1e308 };
        var sorted = ColumnSpreads.Empty(1);
        sorted.SetFromSorted(0, endpoints);
        foreach (var spreads in new[] { sorted, ColumnSpreads.Measure(new[] { endpoints }) })
        {
            Assert.InRange(spreads.Of(SoftTreeSpread.InterquartileRange)[0], 7.4e307, 7.5e307);
        }
    }

    [Theory]
    [InlineData(2, 1.0)]
    [InlineData(3, 1.0)]
    [InlineData(3, 0.2)]
    public void Median_renewal_respects_monotone_bounds_at_the_leaf_limit(int limit, double rate)
    {
        var columns = new[] { new[] { 0.0, 0, 0, 0, 1, 1 }, new[] { 0.0, 1, 1, 1, 0, 1 } };
        var settings = new HistogramBoostingSettings
        {
            Seed = 1, NumberOfIterations = 1, LearningRate = rate, MaxLeafNodes = limit, MaxBins = 255,
            MinSamplesLeaf = 1, MaxFeatures = 1, NJobs = 1, EarlyStoppingRounds = 1, MonotonicConstraints = new[] { 1, 0 },
        };
        var fit = HistogramBooster.Fit(columns, new[] { 10.0, -10, -10, -10, 1, 2 }, null,
            QuantileObjective.AbsoluteError(), settings, stratify: false);
        var scores = fit.RawScores(columns, 6, new ParallelOptions { MaxDegreeOfParallelism = 1 })[0];
        Assert.True(scores[0] <= scores[4]);
        Assert.True(scores[1] <= scores[5]);
    }

    [Fact]
    public void Classifier_preserves_labels_that_share_a_double_representation()
    {
        void Check<T>(T first, T second)
        {
            var model = new HistGradientBoostingClassifier<T>(new HistGradientBoostingClassifierOptions<T>
            {
                NumberOfIterations = 1, MinSamplesLeaf = 1, NJobs = 1,
            });
            var x = new Matrix<T>(4, 1);
            model.Train(x, new Vector<T>(new[] { second, first, first, second }));
            Assert.Equal(new[] { first, second }, model.ClassLabels?.ToArray());
        }

        Check(9007199254740992L, 9007199254740993L);
        Check(1m, 1.0000000000000000001m);
    }

    private sealed class FittedLossProbe : HistGradientBoostingRegression<double>
    {
        public void ReadLoss(int? value)
        {
            var source = new ModelStateRegistry<double>();
            if (value is int code) source.DeclareInt32("fitted-loss", () => code, _ => { });
            using var stream = new MemoryStream();
            using (var writer = new BinaryWriter(stream, System.Text.Encoding.UTF8, leaveOpen: true))
                source.WriteAll(writer);

            var target = new ModelStateRegistry<double>();
            RegisterState(target);
            stream.Position = 0;
            using var reader = new BinaryReader(stream);
            target.ReadBeforeParameters(reader);
        }
    }

    [Fact]
    public void Fitted_loss_accepts_known_codes_and_rejects_corruption_without_losing_the_link()
    {
        using var model = new FittedLossProbe();
        foreach (HistGradientBoostingLoss loss in Enum.GetValues(typeof(HistGradientBoostingLoss)))
        {
            model.ReadLoss((int)loss);
            Assert.Equal(loss.ToString(), model.GetModelMetadata().AdditionalInfo["Loss"]);
        }

        model.ReadLoss((int)HistGradientBoostingLoss.Poisson);
        Assert.Throws<InvalidDataException>(() => model.ReadLoss(-1));
        Assert.Throws<InvalidDataException>(() => model.ReadLoss(int.MaxValue));
        Assert.Equal(nameof(HistGradientBoostingLoss.Poisson), model.GetModelMetadata().AdditionalInfo["Loss"]);
        model.ReadLoss(null);
        Assert.Equal(nameof(HistGradientBoostingLoss.SquaredError), model.GetModelMetadata().AdditionalInfo["Loss"]);
    }

    [Theory]
    [InlineData(HistGradientBoostingLoss.Poisson)]
    [InlineData(HistGradientBoostingLoss.Gamma)]
    public void Changing_options_or_failing_a_refit_keeps_the_prediction_link(HistGradientBoostingLoss loss)
    {
        var options = new HistGradientBoostingOptions { Loss = loss, NumberOfIterations = 1 };
        var model = new HistGradientBoostingRegression<double>(options);
        var x = new Matrix<double>(4, 1);
        var y = new Vector<double>(new[] { 2.0, 2, 2, 2 });
        model.Train(x, y);
        double[] expected = model.Predict(x).ToArray();
        Assert.All(expected, value => Assert.Equal(2.0, value, 10));
        options.Loss = HistGradientBoostingLoss.SquaredError;
        Assert.Equal(expected, model.Predict(x).ToArray());
        options.MaxBins = 1;
        Assert.ThrowsAny<ArgumentException>(() => model.Train(x, y));
        Assert.Equal(expected, model.Predict(x).ToArray());
        Assert.Equal(loss.ToString(), model.GetModelMetadata().AdditionalInfo["Loss"]);
        options.MaxBins = 255;
        var loaded = new HistGradientBoostingRegression<double>();
        loaded.Deserialize(model.Serialize());
        Assert.Equal(expected, loaded.Predict(x).ToArray());
    }

    /// <summary>The raw scores, sample weights included, before a model turns them into predictions or labels.</summary>
    [Theory]
    [MemberData(nameof(AllCases))]
    public void Raw_scores_match_scikit_learn(string name)
    {
        Case reference = Find(name);
        var settings = new HistogramBoostingSettings
        {
            MaxBins = 255, NumberOfIterations = 100, LearningRate = 0.1, MaxLeafNodes = 31, MinSamplesLeaf = 20,
            MaxFeatures = 1, ValidationFraction = 0.1, EarlyStoppingRounds = 10, Tolerance = 1e-7, NJobs = 2, Seed = 1,
        };
        Apply(reference.Options, settings);

        BoostedTreeModel model = HistogramBooster.Fit(Columns(Reference.Value.Matrices[reference.X]), reference.Y,
            reference.Weights, Objective(reference), settings, stratify: reference.Loss is null);
        model = BoostedTreeModel.FromBytes(model.ToBytes());

        Assert.Equal(reference.Iterations, model.Trees.Count);
        AssertClose(reference.Train, Scores(model, reference.X), 1e-9, "training rows");
        AssertClose(reference.Test, Scores(model, reference.New), 1e-9, "new rows");
    }

    [Theory]
    [MemberData(nameof(UnweightedCases))]
    public void Model_matches_scikit_learn(string name) => CheckModel<double>(name, 1e-9);

    [Theory]
    [MemberData(nameof(UnweightedCases))]
    public void Model_in_single_precision_matches_scikit_learn(string name) => CheckModel<float>(name, 1e-5);

    public static IEnumerable<object[]> ProbabilityCases()
        => Reference.Value.Cases.Where(c => c.Probabilities is not null && c.Weights is null).Select(c => new object[] { c.Name });

    [Theory]
    [MemberData(nameof(ProbabilityCases))]
    public void Probabilities_match_scikit_learn(string name)
    {
        CheckProbabilities<double>(name, 1e-9);
        CheckProbabilities<float>(name, 1e-5);
    }

    /// <summary>A single known class is certain, in one column.</summary>
    [Fact]
    public void One_class_has_probability_one()
    {
        var x = ToMatrix<double>(Reference.Value.Matrices["plain"]);
        var model = new HistGradientBoostingClassifier<double>();
        model.Train(x, new Vector<double>(Enumerable.Repeat(3.0, x.Rows).ToArray()));
        Matrix<double> probabilities = model.PredictProbabilities(x);
        Assert.Equal(1, probabilities.Columns);
        Assert.All(Enumerable.Range(0, x.Rows), row => Assert.Equal(1.0, probabilities[row, 0]));
        Assert.All(model.Predict(x).ToArray(), label => Assert.Equal(3.0, label));
    }

    /// <summary>
    /// Feature sampling and held-out rows are drawn differently, so the error over 40 seeds is compared: the means by
    /// a two-sample test at four standard errors, the spreads within a factor of two.
    /// </summary>
    [Theory]
    [MemberData(nameof(Distributions))]
    public void Random_options_give_scikit_learns_error_distribution(string name)
    {
        Distribution reference = Reference.Value.Distributions.Single(d => d.Name == name);
        Case data = Find("defaults");
        var x = ToMatrix<double>(Reference.Value.Matrices["plain"]);
        double?[][] rows = Reference.Value.Matrices["new"];
        var xNew = ToMatrix<double>(rows);
        double[] truth = rows.Select(row => row.Select(v => v ?? double.NaN).ToArray())
            .Select(v => 2 * v[0] - v[1] * v[1] + Math.Sin(3 * v[2]) + v[0] * v[3]).ToArray();

        var errors = new double[reference.Seeds];
        for (int seed = 0; seed < errors.Length; seed++)
        {
            var options = new HistGradientBoostingOptions { Seed = seed };
            Apply(reference.Options, options);
            var model = new HistGradientBoostingRegression<double>(options);
            model.Train(x, new Vector<double>(data.Y));
            errors[seed] = model.Predict(xNew).ToArray().Zip(truth, (p, t) => (p - t) * (p - t)).Average();
        }

        double mean = errors.Average();
        double deviation = Math.Sqrt(errors.Sum(e => (e - mean) * (e - mean)) / (errors.Length - 1));
        double standardError = Math.Sqrt((deviation * deviation + reference.Deviation * reference.Deviation) / errors.Length);
        Assert.True(Math.Abs(mean - reference.Mean) <= 4 * standardError,
            $"mean error {mean}, scikit-learn {reference.Mean}, standard error {standardError}");
        Assert.InRange(deviation / reference.Deviation, 0.5, 2.0);
    }

    [Fact]
    public void Defaults_are_scikit_learns()
    {
        var regression = new HistGradientBoostingOptions();
        Assert.Equal(HistGradientBoostingLoss.SquaredError, regression.Loss);
        Assert.Null(regression.Quantile);
        foreach (object options in new object[] { regression, new HistGradientBoostingClassifierOptions<double>() })
        {
            object? Value(string name) => options.GetType().GetProperty(name)?.GetValue(options);
            Assert.Equal(255, Value("MaxBins"));
            Assert.Equal(100, Value("NumberOfIterations"));
            Assert.Equal(0.1, Value("LearningRate"));
            Assert.Null(Value("MaxDepth"));
            Assert.Equal(31, Value("MaxLeafNodes"));
            Assert.Equal(20, Value("MinSamplesLeaf"));
            Assert.Equal(0.0, Value("L1Regularization"));
            Assert.Equal(0.0, Value("L2Regularization"));
            Assert.Equal(1.0, Value("MaxFeatures"));
            Assert.Null(Value("UseEarlyStopping"));
            Assert.Equal(0.1, Value("ValidationFraction"));
            Assert.Equal(10, Value("EarlyStoppingRounds"));
            Assert.Equal(1e-7, Value("Tolerance"));
        }
    }

    /// <summary>Early stopping turns itself on above 10,000 rows and not at 10,000.</summary>
    [Theory]
    [InlineData(10_000, false)]
    [InlineData(10_001, true)]
    public void Early_stopping_is_automatic_for_large_data(int rows, bool stops)
    {
        var x = new Matrix<double>(rows, 1);
        var y = new Vector<double>(rows);
        for (int i = 0; i < rows; i++)
        {
            // Nothing to learn, so any held-out loss stalls at once.
            x[i, 0] = i % 97;
            y[i] = i * 7919L % 1009;
        }

        var model = new HistGradientBoostingRegression<double>(new HistGradientBoostingOptions { NumberOfIterations = 60, MaxLeafNodes = 3, Seed = 1 });
        model.Train(x, y);
        Assert.Equal(stops, (int)model.GetModelMetadata().AdditionalInfo["NumberOfTrees"] < 60);
    }

    /// <summary>Bins beyond scikit-learn's limit of 255: with a bin per value, a split can fall between any two.</summary>
    [Fact]
    public void More_than_255_bins_separate_more_values()
    {
        const int rows = 2000;
        var x = new Matrix<double>(rows, 1);
        var y = new Vector<double>(rows);
        for (int i = 0; i < rows; i++)
        {
            x[i, 0] = i;
            y[i] = i < 1003 ? 0 : 1;
        }

        double Largest(int bins)
        {
            var model = new HistGradientBoostingRegression<double>(new HistGradientBoostingOptions
            {
                MaxBins = bins, MaxLeafNodes = 2, LearningRate = 1, NumberOfIterations = 1,
            });
            model.Train(x, y);
            return model.Predict(x).ToArray().Zip(y.ToArray(), (p, t) => Math.Abs(p - t)).Max();
        }

        Assert.True(Largest(255) > 0.1);
        Assert.Equal(0.0, Largest(4000), 1e-6);
    }

    /// <summary>
    /// Saved, loaded, cloned and rebuilt models predict exactly alike, new rows with missing values and unseen
    /// categories included, and a loaded model trains again with every option, the list-valued ones too.
    /// </summary>
    [Theory]
    [MemberData(nameof(Kinds))]
    public void Copies_predict_alike_and_retrain_alike(bool classify)
    {
        CheckCopies<double>(classify);
        CheckCopies<float>(classify);
    }

    [Theory]
    [MemberData(nameof(Kinds))]
    public void Parameters_are_the_starting_scores_and_leaf_values(bool classify)
    {
        Case data = Find(classify ? "multiclass" : "defaults");
        var x = ToMatrix<double>(Reference.Value.Matrices["plain"]);
        IFullModel<double, Matrix<double>, Vector<double>> model = Create<double>(classify, new JObject { ["NumberOfIterations"] = 3 });
        Assert.Equal(0, model.ParameterCount);
        model.Train(x, new Vector<double>(data.Y));

        var parameters = model.GetParameters();
        Assert.Equal(model.ParameterCount, parameters.Length);
        double[] before = model.Predict(x).ToArray();
        if (!classify)
        {
            // Raising the starting score by one raises every prediction by one.
            parameters[0] += 1;
            Assert.All(model.WithParameters(parameters).Predict(x).ToArray().Zip(before, (a, b) => a - b), d => Assert.Equal(1.0, d, 1e-9));
        }

        Assert.Equal(before, model.Predict(x).ToArray());
        Assert.ThrowsAny<ArgumentException>(() => model.WithParameters(parameters.GetSubVector(0, parameters.Length - 1)));
    }

    [Theory]
    [MemberData(nameof(Kinds))]
    public void Importances_and_used_features_come_from_the_splits(bool classify)
    {
        // Feature 4 is constant in this dataset.
        Case data = Find("ties_and_constant_feature");
        var x = ToMatrix<double>(Reference.Value.Matrices["ties"]);
        var y = new Vector<double>(classify ? data.Y.Select(v => v > 0 ? 1.0 : 0.0).ToArray() : data.Y);
        IFullModel<double, Matrix<double>, Vector<double>> model = Create<double>(classify, new JObject());
        model.Train(x, y);

        Dictionary<string, double> importances = model.GetFeatureImportance();
        Assert.Equal(5, importances.Count);
        Assert.Equal(1.0, importances.Values.Sum(), 1e-9);
        Assert.Equal(0.0, importances["Feature_4"]);
        Assert.Equal("Feature_0", importances.OrderByDescending(pair => pair.Value).First().Key);
        var features = Assert.IsAssignableFrom<IFeatureAware>(model);
        Assert.True(features.IsFeatureUsed(0));
        Assert.False(features.IsFeatureUsed(4));
        Assert.DoesNotContain(4, features.GetActiveFeatureIndices());
    }

    [Fact]
    public void Decision_threshold_moves_the_class_border()
    {
        Case data = Find("binary");
        var x = ToMatrix<double>(Reference.Value.Matrices["plain"]);
        double[] raw = Reference.Value.Cases.Single(c => c.Name == "binary").Train.Select(row => row[0]).ToArray();
        var model = new HistGradientBoostingClassifier<double>(new HistGradientBoostingClassifierOptions<double>
        {
            NumberOfIterations = 12, DecisionThreshold = 0.8,
        });
        model.Train(x, new Vector<double>(data.Y));

        double[] expected = raw.Select(score => 1 / (1 + Math.Exp(-score)) >= 0.8 ? 1.0 : 0.0).ToArray();
        Assert.Equal(expected, model.Predict(x).ToArray());
        Assert.Contains("DecisionThreshold", Assert.Throws<InvalidOperationException>(
            () => model.Train(x, new Vector<double>(Find("multiclass").Y))).Message);
    }

    [Theory]
    [InlineData(-0.1)]
    [InlineData(1.1)]
    [InlineData(double.NaN)]
    public void Decision_threshold_outside_0_to_1_is_refused(double threshold)
    {
        var model = new HistGradientBoostingClassifier<double>(new HistGradientBoostingClassifierOptions<double> { DecisionThreshold = threshold });
        Assert.Contains("DecisionThreshold", Assert.Throws<InvalidOperationException>(
            () => model.Train(ToMatrix<double>(Reference.Value.Matrices["plain"]), new Vector<double>(Find("binary").Y))).Message);
    }

    [Fact]
    public void Decision_threshold_of_zero_always_predicts_the_second_class()
    {
        var x = ToMatrix<double>(Reference.Value.Matrices["plain"]);
        var model = new HistGradientBoostingClassifier<double>(new HistGradientBoostingClassifierOptions<double> { NumberOfIterations = 2, DecisionThreshold = 0 });
        model.Train(x, new Vector<double>(Find("binary").Y));
        Assert.All(model.Predict(x).ToArray(), label => Assert.Equal(1.0, label));
    }

    public static IEnumerable<object[]> BadOptions() => new[]
    {
        new object[] { "MaxBins", 1 }, new object[] { "MaxBins", 70_000 }, new object[] { "NumberOfIterations", 0 },
        new object[] { "LearningRate", 0.0 }, new object[] { "MaxDepth", 0 }, new object[] { "MaxLeafNodes", 1 },
        new object[] { "MinSamplesLeaf", 0 }, new object[] { "L1Regularization", -1.0 }, new object[] { "L2Regularization", -1.0 }, new object[] { "MaxFeatures", 0.0 },
        new object[] { "MaxFeatures", 1.5 }, new object[] { "ValidationFraction", 1.0 }, new object[] { "EarlyStoppingRounds", 0 },
        new object[] { "Tolerance", -1.0 }, new object[] { "NJobs", 0 }, new object[] { "CategoricalFeatures", new[] { 5 } },
        new object[] { "MonotonicConstraints", new[] { 1 } }, new object[] { "MonotonicConstraints", new[] { 2, 0, 0, 0, 0 } },
        new object[] { "InteractionConstraints", new[] { new[] { 9 } } },
    };

    [Theory]
    [MemberData(nameof(BadOptions))]
    public void Invalid_options_are_named(string option, object value)
    {
        foreach (bool classify in new[] { false, true })
        {
            var model = Create<double>(classify, new JObject { [option] = JToken.FromObject(value) });
            Exception error = Assert.ThrowsAny<Exception>(
                () => model.Train(ToMatrix<double>(Reference.Value.Matrices["plain"]), new Vector<double>(Find("binary").Y)));
            Assert.True(error is ArgumentException or InvalidOperationException, error.ToString());
            Assert.Contains(option, error.Message);
        }
    }

    [Fact]
    public void Unusable_targets_and_combinations_are_refused()
    {
        var x = ToMatrix<double>(Reference.Value.Matrices["plain"]);
        var y = new Vector<double>(Find("defaults").Y);
        void Refused(HistGradientBoostingOptions options, Vector<double> targets, string expected)
            => Assert.Contains(expected, Assert.ThrowsAny<Exception>(
                () => new HistGradientBoostingRegression<double>(options).Train(x, targets)).Message);

        Refused(new HistGradientBoostingOptions { Loss = HistGradientBoostingLoss.Gamma }, y, "gamma");
        Refused(new HistGradientBoostingOptions { Loss = HistGradientBoostingLoss.Poisson }, y, "Poisson");
        Refused(new HistGradientBoostingOptions { Loss = HistGradientBoostingLoss.Quantile }, y, "Quantile");
        Refused(new HistGradientBoostingOptions { Quantile = 0.5 }, y, "Quantile");
        Refused(new HistGradientBoostingOptions(), new Vector<double>(y.ToArray().Select((v, i) => i == 0 ? double.NaN : v).ToArray()), "NaN");
        Refused(new HistGradientBoostingOptions { CategoricalFeatures = new[] { 2 }, MonotonicConstraints = new[] { 0, 0, 1, 0, 0 } }, y, "monotonic");
        Refused(new HistGradientBoostingOptions { CategoricalFeatures = new[] { 0 }, MaxBins = 20 }, y, "categories");

        var classifier = new HistGradientBoostingClassifier<double>(new HistGradientBoostingClassifierOptions<double>
        {
            MonotonicConstraints = new[] { 1, 0, 0, 0, 0 },
        });
        Assert.Contains("two classes", Assert.Throws<ArgumentException>(
            () => classifier.Train(x, new Vector<double>(Find("multiclass").Y))).Message);
        Assert.Throws<InvalidOperationException>(() => new HistGradientBoostingRegression<double>().Predict(x));
        Assert.Throws<InvalidOperationException>(() => new HistGradientBoostingClassifier<double>().Predict(x));
    }

    /// <summary>
    /// Files from the versions before the shared engine hold no layout version. Built here by removing the declared
    /// state from a current file, which leaves what an old reader and writer had in common.
    /// </summary>
    [Theory]
    [MemberData(nameof(Kinds))]
    public void Model_saved_by_an_earlier_version_is_refused_with_the_reason(bool classify)
    {
        var x = ToMatrix<double>(Reference.Value.Matrices["plain"]);
        var model = Create<double>(classify, new JObject { ["NumberOfIterations"] = 2 });
        model.Train(x, new Vector<double>(Find("binary").Y));
        byte[] current = model.Serialize();

        int stateLength;
        if (classify)
        {
            // The trailer: state, its length, a marker.
            stateLength = BitConverter.ToInt32(current, current.Length - 8) + 8;
        }
        else
        {
            // One parameter, the starting score, was all the old regressor declared.
            var parameterCount = checked((int)model.ParameterCount);
            stateLength = current.Length - IndexAfterParameters(current, parameterCount);
        }

        byte[] old = current.Take(current.Length - stateLength).ToArray();
        var error = Assert.ThrowsAny<Exception>(() => Create<double>(classify, new JObject()).Deserialize(old));
        Assert.Contains("saved by an earlier AiDotNet version", error.Message);
        Assert.Contains("Train the model again", error.Message);
    }

    [Theory]
    [MemberData(nameof(Kinds))]
    public async Task Builder_trains_predicts_saves_and_loads(bool classify)
    {
        var x = ToMatrix<double>(Reference.Value.Matrices["missing"]);
        var y = new Vector<double>(Find(classify ? "missing_binary" : "missing").Y);
        var result = await new AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigureModel(Create<double>(classify, new JObject { ["NumberOfIterations"] = 20 }))
            .ConfigureDataLoader(new InMemoryDataLoader<double, Matrix<double>, Vector<double>>(x, y))
            .BuildAsync();
        // The default facade validates all numeric inputs. Exercise it on the complete rows,
        // and verify the fitted model's missing-value routes separately on every training row.
        var complete = ToMatrix<double>(Reference.Value.Matrices["missing"].Where(row => row.All(v => v.HasValue)).ToArray());
        Assert.True(complete.Rows > 0);
        Assert.Contains("InvalidValue", Assert.Throws<InvalidOperationException>(() => result.Predict(x)).Message);
        double[] expected = result.Predict(complete).ToArray();
        Assert.NotNull(result.Model);
        double[] includingMissing = result.Model.Predict(x).ToArray();
        Assert.True(expected.Distinct().Count() > 1);

        string path = Path.Combine(Path.GetTempPath(), Guid.NewGuid().ToString("N") + ".aimodel");
        try
        {
            result.SaveModel(path);
            var loaded = new AiModelResult<double, Matrix<double>, Vector<double>>();
            loaded.LoadFromFile(path);
            Assert.Equal(expected, loaded.Predict(complete).ToArray());
            Assert.NotNull(loaded.Model);
            Assert.Equal(includingMissing, loaded.Model.Predict(x).ToArray());
        }
        finally
        {
            File.Delete(path);
        }
    }

    private static void CheckModel<T>(string name, double tolerance)
    {
        Case reference = Find(name);
        bool classify = reference.Loss is null;
        JObject options = (JObject)reference.Options.DeepClone();
        if (!classify)
        {
            options["Loss"] = (int)Enum.Parse(typeof(HistGradientBoostingLoss), reference.Loss ?? string.Empty);
            options["Quantile"] = reference.Quantile;
        }

        var model = Create<T>(classify, options);
        var y = ToVector<T>(reference.Y);
        model.Train(ToMatrix<T>(Reference.Value.Matrices[reference.X]), y);
        foreach ((string matrix, double[][] scores) in new[] { (reference.X, reference.Train), (reference.New, reference.Test) })
        {
            double[] actual = ToDoubles(model.Predict(ToMatrix<T>(Reference.Value.Matrices[matrix])));
            double[] labels = reference.Y.Distinct().OrderBy(v => v).ToArray();
            double[][] expected = scores.Select(raw => new[]
            {
                !classify ? reference.Loss is "Gamma" or "Poisson" ? Math.Exp(raw[0]) : raw[0]
                    : raw.Length > 1 ? labels[Array.IndexOf(raw, raw.Max())]
                    : labels[raw[0] > 0 && labels.Length > 1 ? 1 : 0],
            }).ToArray();
            AssertClose(expected, actual.Select(v => new[] { v }).ToArray(), tolerance, matrix);
        }
    }

    private static void CheckProbabilities<T>(string name, double tolerance)
    {
        Case reference = Find(name);
        var options = new HistGradientBoostingClassifierOptions<T>();
        Apply(reference.Options, options);
        var model = new HistGradientBoostingClassifier<T>(options);
        model.Train(ToMatrix<T>(Reference.Value.Matrices[reference.X]), ToVector<T>(reference.Y));
        var input = ToMatrix<T>(Reference.Value.Matrices[reference.New]);
        AssertClose(reference.Probabilities ?? Array.Empty<double[]>(), Rows(model.PredictProbabilities(input)), tolerance, "probabilities");
        AssertClose(reference.LogProbabilities ?? Array.Empty<double[]>(), Rows(model.PredictLogProbabilities(input)), tolerance, "log-probabilities");
    }

    private static double[][] Rows<T>(Matrix<T> matrix)
        => Enumerable.Range(0, matrix.Rows).Select(row => ToDoubles(matrix.GetRow(row))).ToArray();

    private static void CheckCopies<T>(bool classify)
    {
        Case data = Find(classify ? "categorical_binary" : "categorical_missing");
        var x = ToMatrix<T>(Reference.Value.Matrices[data.X]);
        var xNew = ToMatrix<T>(Reference.Value.Matrices["category_missing_new"]);
        var options = new JObject
        {
            ["NumberOfIterations"] = 8, ["MaxFeatures"] = 0.6, ["Seed"] = 5, ["CategoricalFeatures"] = new JArray(2),
            ["MonotonicConstraints"] = new JArray(1, 0, 0, 0, 0), ["MinSamplesLeaf"] = 5,
            ["InteractionConstraints"] = new JArray(new JArray(0, 1), new JArray(1, 2)),
        };
        var model = Create<T>(classify, options);
        model.Train(x, ToVector<T>(data.Y));
        T[] expected = model.Predict(xNew).ToArray();

        var loaded = Create<T>(classify, new JObject());
        loaded.Deserialize(model.Serialize());
        Assert.Equal(expected, loaded.Predict(xNew).ToArray());
        Assert.Equal(expected, model.Clone().Predict(xNew).ToArray());
        Assert.Equal(expected, model.WithParameters(model.GetParameters()).Predict(xNew).ToArray());
        Assert.Equal(model.GetFeatureImportance(), loaded.GetFeatureImportance());

        loaded.Train(x, ToVector<T>(data.Y));
        Assert.Equal(expected, loaded.Predict(xNew).ToArray());
    }

    private static IFullModel<T, Matrix<T>, Vector<T>> Create<T>(bool classify, JObject options)
    {
        if (classify)
        {
            var settings = new HistGradientBoostingClassifierOptions<T>();
            Apply(options, settings);
            return new HistGradientBoostingClassifier<T>(settings);
        }

        var regression = new HistGradientBoostingOptions();
        Apply(options, regression);
        return new HistGradientBoostingRegression<T>(regression);
    }

    private static void Apply(JObject values, object options)
    {
        foreach (JProperty value in values.Properties())
        {
            PropertyInfo property = options.GetType().GetProperty(value.Name)
                ?? throw new InvalidOperationException($"{options.GetType().Name} has no option {value.Name}.");
            property.SetValue(options, value.Value.ToObject(property.PropertyType));
        }
    }

    // Finds where the declared state starts: right after the last parameter, which the payload stores as a double.
    private static int IndexAfterParameters(byte[] payload, int count)
    {
        for (int start = 0; start + 4 + count * 8 <= payload.Length; start++)
        {
            if (BitConverter.ToInt32(payload, start) == count) return start + 4 + count * 8;
        }

        throw new InvalidOperationException("The parameter count was not found in the payload.");
    }

    private static BoostingObjective Objective(Case reference) => reference.Loss switch
    {
        "SquaredError" => new SquaredErrorObjective(),
        "AbsoluteError" => QuantileObjective.AbsoluteError(),
        "Quantile" => QuantileObjective.ForLevel(reference.Quantile ?? double.NaN),
        "Poisson" => new PoissonObjective(),
        "Gamma" => new GammaObjective(),
        null when reference.Y.Distinct().Count() > 2 => new MulticlassLogLossObjective(reference.Y.Distinct().Count()),
        null => new BinaryLogLossObjective(),
        _ => throw new InvalidOperationException($"Unknown loss {reference.Loss}."),
    };

    private static double[][] Scores(BoostedTreeModel model, string matrix)
    {
        double?[][] rows = Reference.Value.Matrices[matrix];
        double[][] raw = model.RawScores(Columns(rows), rows.Length, HistogramBooster.Threads(2));
        return Enumerable.Range(0, rows.Length).Select(i => raw.Select(scores => scores[i]).ToArray()).ToArray();
    }

    private static double[][] Columns(double?[][] rows)
        => Enumerable.Range(0, rows[0].Length).Select(f => rows.Select(row => row[f] ?? double.NaN).ToArray()).ToArray();

    private static void AssertClose(double[][] expected, double[][] actual, double tolerance, string what)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
        {
            Assert.Equal(expected[i].Length, actual[i].Length);
            for (int k = 0; k < expected[i].Length; k++)
            {
                double allowed = tolerance * Math.Max(1.0, Math.Abs(expected[i][k]));
                Assert.True(Math.Abs(expected[i][k] - actual[i][k]) <= allowed,
                    $"{what}, row {i}, output {k}: scikit-learn {expected[i][k]:R}, AiDotNet {actual[i][k]:R}.");
            }
        }
    }

    private static Case Find(string name) => Reference.Value.Cases.Single(c => c.Name == name);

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
            "hist_gradient_boosting_reference.json");
        return JsonConvert.DeserializeObject<Fixture>(File.ReadAllText(path))
            ?? throw new InvalidOperationException($"{path} is empty.");
    }

    private sealed class Fixture
    {
        public Dictionary<string, double?[][]> Matrices { get; set; } = new();

        public List<Case> Cases { get; set; } = new();

        public List<Distribution> Distributions { get; set; } = new();
    }

    private sealed class Distribution
    {
        public string Name { get; set; } = string.Empty;

        public JObject Options { get; set; } = new();

        public double Mean { get; set; }

        public double Deviation { get; set; }

        public int Seeds { get; set; }
    }

    private sealed class Case
    {
        public string Name { get; set; } = string.Empty;

        /// <summary>The regression loss, or null for classification.</summary>
        public string? Loss { get; set; }

        public double? Quantile { get; set; }

        public JObject Options { get; set; } = new();

        /// <summary>The name of the training matrix.</summary>
        public string X { get; set; } = string.Empty;

        /// <summary>The name of the matrix of new rows.</summary>
        public string New { get; set; } = string.Empty;

        public double[] Y { get; set; } = Array.Empty<double>();

        public double[]? Weights { get; set; }

        public double[][] Train { get; set; } = Array.Empty<double[]>();

        public double[][] Test { get; set; } = Array.Empty<double[]>();

        public double[][]? Probabilities { get; set; }

        public double[][]? LogProbabilities { get; set; }

        public int Iterations { get; set; }
    }
}
