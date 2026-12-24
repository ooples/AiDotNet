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
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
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

        var second = new ClassifierChainClassifier<double>(DefaultLink, Order(c));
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
        var classes = new Vector<double>(y.Rows);
        for (int i = 0; i < y.Rows; i++) classes[i] = y[i, 1] + 2.0 * y[i, 2];
        var chain = Chain(Order(c), () => new SupportVectorClassifier<double>(
            new SVMOptions<double> { Kernel = AiDotNet.Enums.KernelType.Linear, Tolerance = 1e-8 }));
        chain.Train(Rows(c, "x"), classes);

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
        var sets = new RAkELClassifier<double>(labelsetSize: 3, seed: 1);
        sets.Train(Rows(c, "x"), Rows(c, "y"));
        Near(Rows(c, "powersetProbabilities"), sets.PredictMultiLabelProbabilities(Rows(c, "q")), 1e-3);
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
                (new ClassifierChainClassifier<double>(link, Order(c)), new ClassifierChainClassifier<double>()),
                (new RAkELClassifier<double>(seed: 1), new RAkELClassifier<double>()),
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
            () => new ClassifierChainClassifier<double>(DefaultLink, order).Train(Rows(c, "x"), Rows(c, "y")));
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
            var chain = new ClassifierChainClassifier<double>(DefaultLink, useRandomOrder: true, seed: seed);
            chain.Train(x, y);
            return chain.ChainOrder ?? Array.Empty<int>();
        }

        Matrix<double> Probabilities(int? seed)
        {
            var chain = new ClassifierChain<double>(DefaultLink, new ClassifierChainOptions<double> { RandomOrder = true, Seed = seed });
            chain.TrainMultiLabel(x, y);
            return chain.PredictMultiLabelProbabilities(x);
        }

        Assert.Equal(Enumerable.Range(0, 12), Trained(3).OrderBy(label => label));
        Assert.Equal(Trained(3), Trained(3));
        Assert.NotEqual(Trained(null), Trained(null));
        Near(Probabilities(3), Probabilities(3), 0.0);
        var (first, second) = (Probabilities(null), Probabilities(null));
        Assert.Contains(Enumerable.Range(0, 24 * 12), at => first[at / 12, at % 12] != second[at / 12, at % 12]);
    }
}
