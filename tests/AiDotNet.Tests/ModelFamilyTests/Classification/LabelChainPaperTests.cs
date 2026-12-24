using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using AiDotNet.Classification.Meta;
using AiDotNet.Classification.MultiLabel;
using AiDotNet.Classification.NaiveBayes;
using AiDotNet.Classification.Neighbors;
using AiDotNet.Classification.Ordinal;
using AiDotNet.Classification.SVM;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Models.Results;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;
using Xunit;

namespace AiDotNet.Tests.ModelFamilyTests.Classification;

/// <summary>
/// Models that train one classifier per label or per label combination, against scikit-learn. The references come from
/// scripts/reference-fixtures/label_chain.py.
/// </summary>
public class LabelChainPaperTests
{
    private static readonly Lazy<JsonElement[]> Cases = new(() =>
    {
        using var document = JsonDocument.Parse(File.ReadAllText(RegressionReferenceFixtures.ResolvePath(
            Path.Combine("ModelFamilyTests", "Classification", "ReferenceData", "label_chain.json"))));
        return document.RootElement.Clone().GetProperty("cases").EnumerateArray().ToArray();
    });

    public static IEnumerable<object[]> Names => new[] { "iris", "wine", "several labels" }.Select(name => new object[] { name });

    private static JsonElement Case(string name) => Cases.Value.Single(c => c.GetProperty("name").GetString() == name);

    private static Matrix<double> Rows(JsonElement of, string name)
    {
        double[][] rows = of.GetProperty(name).EnumerateArray()
            .Select(row => row.EnumerateArray().Select(value => value.GetDouble()).ToArray()).ToArray();
        var matrix = new Matrix<double>(rows.Length, rows[0].Length);
        for (int i = 0; i < matrix.Rows; i++)
            for (int j = 0; j < matrix.Columns; j++) matrix[i, j] = rows[i][j];
        return matrix;
    }

    private static int[] Order(JsonElement of) => of.GetProperty("order").EnumerateArray().Select(value => value.GetInt32()).ToArray();

    private static void Near(Matrix<double> expected, Matrix<double> actual, double tolerance)
    {
        Assert.Equal((expected.Rows, expected.Columns), (actual.Rows, actual.Columns));
        for (int i = 0; i < expected.Rows; i++)
            for (int j = 0; j < expected.Columns; j++)
                Assert.True(Math.Abs(expected[i, j] - actual[i, j]) <= tolerance, $"[{i}, {j}]: {expected[i, j]} but was {actual[i, j]}");
    }

    private static ClassifierChain<double> Chain(int[] order, Func<IClassifier<double>>? link = null)
    {
        var options = new ClassifierChainOptions<double> { Order = order };
        return new ClassifierChain<double>(link ?? DefaultLink, options);
    }

    private static IClassifier<double> DefaultLink()
        => new OrdinalLogisticRegression<double>(new OrdinalLogisticRegressionOptions<double> { Regularization = 1.0 });

    [Theory]
    [MemberData(nameof(Names))]
    public void Chain_of_logistic_regressions_matches_scikit_learn(string name)
    {
        var c = Case(name);
        var chain = Chain(Order(c));
        chain.TrainMultiLabel(Rows(c, "x"), Rows(c, "y"));
        var q = Rows(c, "q");
        Near(Rows(c, "chainLabels"), chain.PredictMultiLabel(q), 0.0);
        Near(Rows(c, "chainProbabilities"), chain.PredictMultiLabelProbabilities(q), 1e-6);

        var second = new ClassifierChainClassifier<double>(DefaultLink, new ClassifierChainOptions<double> { Order = Order(c) });
        second.Train(Rows(c, "x"), Rows(c, "y"));
        Near(Rows(c, "chainProbabilities"), second.PredictMultiLabelProbabilities(q), 1e-6);
    }

    [Theory]
    [MemberData(nameof(Names))]
    public void Chain_uses_the_base_it_is_given(string name)
    {
        var c = Case(name);
        var chain = Chain(Order(c), () => new KNeighborsClassifier<double>());
        chain.TrainMultiLabel(Rows(c, "x"), Rows(c, "y"));
        Near(Rows(c, "neighborLabels"), chain.PredictMultiLabel(Rows(c, "q")), 0.0);
        Near(Rows(c, "neighborProbabilities"), chain.PredictMultiLabelProbabilities(Rows(c, "q")), 1e-12);
    }

    [Theory]
    [InlineData("iris")]
    [InlineData("wine")]
    public void Chain_without_probabilities_ranks_classes_by_decision_value(string name)
    {
        var c = Case(name);
        var y = Rows(c, "y");
        var chain = Chain(Order(c), Machine);
        chain.Train(Rows(c, "x"), Classes(y));

        var q = Rows(c, "q");
        Near(Rows(c, "machineLabels"), chain.PredictMultiLabel(q), 0.0);
        var decisions = Rows(c, "machineDecisions");
        var predicted = chain.Predict(q);
        for (int i = 0; i < q.Rows; i++)
        {
            int best = Enumerable.Range(0, 3).OrderByDescending(k => decisions[i, k]).First();
            Assert.Equal(best, predicted[i]);
        }
    }

    [Theory]
    [MemberData(nameof(Names))]
    public void Default_models_match_scikit_learn(string name)
    {
        var c = Case(name);
        var separate = new BinaryRelevance<double>();
        separate.Train(Rows(c, "x"), Rows(c, "y"));
        Near(Rows(c, "separateProbabilities"), separate.PredictMultiLabelProbabilities(Rows(c, "q")), 1e-6);

        // Three labels in sets of three: one set, so the result is one regression over the label combinations.
        var sets = new RAkELClassifier<double>();
        sets.Train(Rows(c, "x"), Rows(c, "y"));
        Near(Rows(c, "powersetProbabilities"), sets.PredictMultiLabelProbabilities(Rows(c, "q")), 1e-3);

        var powerset = new LabelPowerset<double>();
        powerset.Train(Rows(c, "x"), Rows(c, "y"));
        Near(sets.PredictMultiLabelProbabilities(Rows(c, "q")), powerset.PredictMultiLabelProbabilities(Rows(c, "q")), 1e-12);
    }

    [Fact]
    public void Gradient_of_the_default_powerset_is_the_slope_of_its_loss()
    {
        var c = Case("iris");
        var (x, y) = (Rows(c, "x"), Rows(c, "y"));
        var model = new LabelPowerset<double>();
        model.Train(x, y);
        var gradient = model.ComputeGradients(x, y);
        var parameters = model.GetParameters();
        Assert.Equal(parameters.Length, gradient.Length);

        // One step down the slope lowers the loss by the step times the squared length of the gradient.
        const double Step = 1e-6;
        double before = CombinationLoss(model, x, y), expected = gradient.ToArray().Sum(g => g * g) * Step;
        model.ApplyGradients(gradient, Step);
        Assert.True(Math.Abs(before - CombinationLoss(model, x, y) - expected) <= 0.01 * expected);
    }

    // Mean cross-entropy for one-hot labels, where every combination is one label.
    private static double CombinationLoss(LabelPowerset<double> model, Matrix<double> x, Matrix<double> y)
    {
        var probabilities = model.PredictMultiLabelProbabilities(x);
        double sum = 0.0;
        for (int i = 0; i < y.Rows; i++)
            for (int j = 0; j < y.Columns; j++) sum -= y[i, j] * Math.Log(probabilities[i, j]);
        return sum / y.Rows;
    }

    [Fact]
    public void Default_base_is_logistic_regression()
    {
        var c = Case("iris");
        var chain = new ClassifierChain<double>();
        chain.TrainMultiLabel(Rows(c, "x"), Rows(c, "y"));
        Near(Rows(c, "chainProbabilities"), chain.PredictMultiLabelProbabilities(Rows(c, "q")), 1e-6);

        var second = new ClassifierChainClassifier<double>();
        second.Train(Rows(c, "x"), Rows(c, "y"));
        Near(Rows(c, "chainProbabilities"), second.PredictMultiLabelProbabilities(Rows(c, "q")), 1e-6);
    }

    [Theory]
    [MemberData(nameof(Names))]
    public void Saved_models_keep_the_base_they_were_trained_with(string name)
    {
        var c = Case(name);
        var (x, y, q) = (Rows(c, "x"), Rows(c, "y"), Rows(c, "q"));
        foreach (Func<IClassifier<double>> link in new Func<IClassifier<double>>[] { DefaultLink, () => new GaussianNaiveBayes<double>() })
        {
            var chain = Chain(Order(c), link);
            chain.TrainMultiLabel(x, y);
            var openedChain = new ClassifierChain<double>();
            openedChain.Deserialize(chain.Serialize());
            Near(chain.PredictMultiLabelProbabilities(q), openedChain.PredictMultiLabelProbabilities(q), 0.0);

            var pairs = new (MultiLabelClassifierBase<double> Trained, MultiLabelClassifierBase<double> Opened)[]
            {
                (new BinaryRelevance<double>(link), new BinaryRelevance<double>()),
                (new LabelPowerset<double>(), new LabelPowerset<double>()),
                (new LabelPowerset<double>(() => new KNeighborsClassifier<double>()), new LabelPowerset<double>()),
                (new ClassifierChainClassifier<double>(link, new ClassifierChainOptions<double> { Order = Order(c) }), new ClassifierChainClassifier<double>()),
                (new RAkELClassifier<double>(new RAkELOptions<double> { RandomSeed = 1 }), new RAkELClassifier<double>()),
            };
            foreach (var (trained, opened) in pairs)
            {
                trained.Train(x, y);
                opened.Deserialize(trained.Serialize());
                var expected = trained.PredictMultiLabelProbabilities(q);
                Near(expected, opened.PredictMultiLabelProbabilities(q), 0.0);
                Near(expected, ((MultiLabelClassifierBase<double>)trained.Clone()).PredictMultiLabelProbabilities(q), 0.0);
            }
        }
    }

    [Theory]
    [InlineData(new[] { 0, 1 })]
    [InlineData(new[] { 0, 1, 1 })]
    [InlineData(new[] { 0, 1, 3 })]
    [InlineData(new[] { 0, 1, 2, 3 })]
    public void Wrong_order_is_refused(int[] order)
    {
        var c = Case("iris");
        Assert.Throws<ArgumentException>(() => Chain(order).TrainMultiLabel(Rows(c, "x"), Rows(c, "y")));
        Assert.Throws<ArgumentException>(
            () => new ClassifierChainClassifier<double>(DefaultLink, new ClassifierChainOptions<double> { Order = order }).Train(Rows(c, "x"), Rows(c, "y")));
    }

    [Fact]
    public void Random_order_differs_without_a_seed_and_repeats_with_one()
    {
        // Twelve labels have 479 million orders, so two equal random ones mean a hidden seed.
        var x = new Matrix<double>(24, 2);
        var y = new Matrix<double>(24, 12);
        for (int i = 0; i < 24; i++)
        {
            x[i, 0] = i;
            x[i, 1] = i % 5;
            for (int j = 0; j < 12; j++) y[i, j] = (i * (j + 3) / 7) % 2;
        }

        int[] Trained(int? seed)
        {
            var chain = new ClassifierChainClassifier<double>(
                DefaultLink, new ClassifierChainOptions<double> { RandomOrder = true, Seed = seed });
            chain.Train(x, y);
            return chain.ChainOrder ?? Array.Empty<int>();
        }

        int[] TrainedSingle(int? seed)
        {
            var chain = new ClassifierChain<double>(DefaultLink, new ClassifierChainOptions<double> { RandomOrder = true, Seed = seed });
            Assert.Null(chain.ChainOrder);
            chain.TrainMultiLabel(x, y);
            return chain.ChainOrder ?? Array.Empty<int>();
        }

        foreach (Func<int?, int[]> trained in new Func<int?, int[]>[] { Trained, TrainedSingle })
        {
            Assert.Equal(Enumerable.Range(0, 12), trained(3).OrderBy(label => label));
            Assert.Equal(trained(3), trained(3));
            Assert.NotEqual(trained(null), trained(null));
        }
    }

    [Theory]
    [InlineData("iris", ClassifierChainMethod.Predict, "predict")]
    [InlineData("iris", ClassifierChainMethod.PredictProbability, "predict_proba")]
    [InlineData("iris", ClassifierChainMethod.PredictLogProbability, "predict_log_proba")]
    [InlineData("iris", ClassifierChainMethod.DecisionFunction, "decision_function")]
    [InlineData("wine", ClassifierChainMethod.Predict, "predict")]
    [InlineData("wine", ClassifierChainMethod.PredictProbability, "predict_proba")]
    [InlineData("several labels", ClassifierChainMethod.Predict, "predict")]
    [InlineData("several labels", ClassifierChainMethod.PredictProbability, "predict_proba")]
    [InlineData("several labels", ClassifierChainMethod.PredictLogProbability, "predict_log_proba")]
    [InlineData("several labels", ClassifierChainMethod.DecisionFunction, "decision_function")]
    public void Folds_and_methods_match_scikit_learn(string name, ClassifierChainMethod method, string reference)
    {
        var c = Case(name);
        var expected = c.GetProperty("folds").GetProperty(reference);
        bool machine = method == ClassifierChainMethod.DecisionFunction;
        Func<IClassifier<double>> link = machine ? Machine : DefaultLink;
        var options = new ClassifierChainOptions<double> { Order = Order(c), CrossValidationFolds = 4, ChainMethod = method };
        var chain = new ClassifierChain<double>(link, options);
        chain.TrainMultiLabel(Rows(c, "x"), Rows(c, "y"));
        Near(Rows(expected, "labels"), chain.PredictMultiLabel(Rows(c, "q")), 0.0);
        if (!machine) Near(Rows(expected, "output"), chain.PredictMultiLabelProbabilities(Rows(c, "q")), 1e-5);

        var second = new ClassifierChainClassifier<double>(link, options);
        second.Train(Rows(c, "x"), Rows(c, "y"));
        Near(chain.PredictMultiLabelProbabilities(Rows(c, "q")), second.PredictMultiLabelProbabilities(Rows(c, "q")), 0.0);

        // The method belongs to the trained chain, so a file opened by a chain with other options keeps it.
        var opened = new ClassifierChain<double>();
        opened.Deserialize(chain.Serialize());
        Near(chain.PredictMultiLabelProbabilities(Rows(c, "q")), opened.PredictMultiLabelProbabilities(Rows(c, "q")), 0.0);
        Assert.Equal(Order(c), opened.ChainOrder);
    }

    [Theory]
    [MemberData(nameof(Names))]
    public void Folds_are_dealt_like_scikit_learns(string name)
    {
        var c = Case(name);
        var label = Rows(c, "y").GetColumn(Order(c)[0]);
        Assert.Equal(
            c.GetProperty("foldOfFirstLabel").EnumerateArray().Select(value => value.GetInt32()),
            AiDotNet.Classification.LabelChain.Folds(label, 4));
    }

    [Fact]
    public void Options_that_cannot_work_are_refused()
    {
        foreach (int folds in new[] { 1, 0, -3 })
        {
            var options = new ClassifierChainOptions<double> { CrossValidationFolds = folds };
            Assert.Throws<InvalidOperationException>(options.Validate);
            Assert.Throws<InvalidOperationException>(() => new ClassifierChain<double>(DefaultLink, options));
            Assert.Throws<InvalidOperationException>(() => new ClassifierChainClassifier<double>(DefaultLink, options));
        }

        Assert.Throws<InvalidOperationException>(() => new RAkELClassifier<double>(new RAkELOptions<double> { LabelsetSize = 1 }));
        Assert.Throws<InvalidOperationException>(() => new RAkELClassifier<double>(new RAkELOptions<double> { NumModels = 0 }));

        var c = Case("iris");
        var many = new ClassifierChainOptions<double> { CrossValidationFolds = 1000 };
        var error = Assert.Throws<ArgumentException>(
            () => new ClassifierChain<double>(DefaultLink, many).TrainMultiLabel(Rows(c, "x"), Rows(c, "y")));
        Assert.Contains("CrossValidationFolds", error.Message);
    }

    [Theory]
    [InlineData(ClassifierChainMethod.DecisionFunction, null)]
    [InlineData(ClassifierChainMethod.DecisionFunction, 3)]
    [InlineData(ClassifierChainMethod.PredictProbability, null)]
    [InlineData(ClassifierChainMethod.PredictLogProbability, 3)]
    public void A_base_that_lacks_what_the_method_needs_is_refused(ClassifierChainMethod method, int? folds)
    {
        var c = Case("iris");
        var options = new ClassifierChainOptions<double> { ChainMethod = method, CrossValidationFolds = folds };
        Func<IClassifier<double>> link = method == ClassifierChainMethod.DecisionFunction ? () => new KNeighborsClassifier<double>() : Machine;
        var error = Assert.Throws<InvalidOperationException>(
            () => new ClassifierChain<double>(link, options).TrainMultiLabel(Rows(c, "x"), Rows(c, "y")));
        Assert.Contains("ChainMethod", error.Message);
        Assert.Throws<InvalidOperationException>(
            () => new ClassifierChainClassifier<double>(link, options).Train(Rows(c, "x"), Rows(c, "y")));
    }

    [Fact]
    public void Label_sets_use_the_base_they_are_given()
    {
        var c = Case("several labels");
        var (x, y, q) = (Rows(c, "x"), Rows(c, "y"), Rows(c, "q"));

        // Three labels in sets of three: one set, the same as a label powerset with this base.
        var sets = new RAkELClassifier<double>(() => new KNeighborsClassifier<double>());
        sets.Train(x, y);
        var powerset = new LabelPowerset<double>(() => new KNeighborsClassifier<double>());
        powerset.Train(x, y);
        Near(powerset.PredictMultiLabelProbabilities(q), sets.PredictMultiLabelProbabilities(q), 1e-12);

        // A base without probabilities gives the predicted combination, and a file keeps the base.
        var plain = new RAkELClassifier<double>(Machine);
        plain.Train(x, y);
        var labels = plain.PredictMultiLabelProbabilities(q);
        Assert.All(labels.ToArray().Cast<double>(), value => Assert.True(value is 0.0 or 1.0));
        foreach (var trained in new[] { sets, plain })
        {
            var opened = new RAkELClassifier<double>();
            opened.Deserialize(trained.Serialize());
            Near(trained.PredictMultiLabelProbabilities(q), opened.PredictMultiLabelProbabilities(q), 0.0);
        }
    }

    [Fact]
    public void The_builder_trains_saves_and_loads_a_single_label_chain()
    {
        var c = Case("iris");
        var (x, y, q) = (Rows(c, "x"), Rows(c, "y"), Rows(c, "q"));
        var classes = Classes(y);
        ClassifierChain<double> Create() => new(DefaultLink, Options(c));
        var direct = Create();
        direct.Train(x, classes);
        var result = new AiModelBuilder<double, Matrix<double>, Vector<double>>().ConfigureModel(Create()).Build(
            x, classes, new AiDotNet.Models.Inputs.TrainingRowData<double, Matrix<double>, Vector<double>>
            {
                ValidationFeatures = x, ValidationLabels = classes,
            });
        var restored = new AiModelResult<double, Matrix<double>, Vector<double>>();
        restored.Deserialize(result.Serialize());
        Assert.Equal(direct.Predict(q).ToArray(), result.Predict(q).ToArray());
        Assert.Equal(direct.Predict(q).ToArray(), restored.Predict(q).ToArray());
    }

    [Theory]
    [InlineData("chain")]
    [InlineData("own regression")]
    [InlineData("neighbors")]
    [InlineData("powerset")]
    public void The_builder_trains_saves_and_loads_models_with_several_labels(string kind)
    {
        var c = Case("several labels");
        var (x, y, q) = (Rows(c, "x"), Rows(c, "y"), Rows(c, "q"));
        var sets = new RAkELOptions<double> { LabelsetSize = 2, NumModels = 2, RandomSeed = 5 };
        MultiLabelClassifierBase<double> Create() => kind switch
        {
            "chain" => new ClassifierChainClassifier<double>(DefaultLink, Options(c)),
            "neighbors" => new RAkELClassifier<double>(() => new KNeighborsClassifier<double>(), sets),
            "powerset" => new LabelPowerset<double>(),
            _ => new RAkELClassifier<double>(sets),
        };
        var direct = Create();
        direct.Train(x, y);
        var result = new AiModelBuilder<double, Matrix<double>, Matrix<double>>().ConfigureModel(Create()).Build(
            x, y, new AiDotNet.Models.Inputs.TrainingRowData<double, Matrix<double>, Matrix<double>>
            {
                ValidationFeatures = x, ValidationLabels = y,
            });
        var restored = new AiModelResult<double, Matrix<double>, Matrix<double>>();
        restored.Deserialize(result.Serialize());
        Near(direct.Predict(q), result.Predict(q), 0.0);
        Near(direct.Predict(q), restored.Predict(q), 0.0);
    }

    private static ClassifierChainOptions<double> Options(JsonElement of) => new()
    {
        Order = Order(of), CrossValidationFolds = 4, ChainMethod = ClassifierChainMethod.PredictProbability,
    };

    private static IClassifier<double> Machine() => new SupportVectorClassifier<double>(
        new SVMOptions<double> { Kernel = KernelType.Linear, Tolerance = 1e-8 });

    private static Vector<double> Classes(Matrix<double> oneHot)
    {
        var classes = new Vector<double>(oneHot.Rows);
        for (int i = 0; i < oneHot.Rows; i++) classes[i] = oneHot[i, 1] + 2.0 * oneHot[i, 2];
        return classes;
    }
}
