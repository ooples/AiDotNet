using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using AiDotNet.Classification.NaiveBayes;
using AiDotNet.Classification.SemiSupervised;
using AiDotNet.Classification.SVM;
using AiDotNet.Models.Options;
using AiDotNet.Models.Results;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;
using Xunit;
using RowData = AiDotNet.Models.Inputs.TrainingRowData<
    double, AiDotNet.Tensors.LinearAlgebra.Matrix<double>, AiDotNet.Tensors.LinearAlgebra.Vector<double>>;

namespace AiDotNet.Tests.ModelFamilyTests.Classification;

/// <summary>
/// What holds for every naive Bayes classifier, against scikit-learn's. The references come from
/// scripts/reference-fixtures/naive_bayes.py.
/// </summary>
public abstract class NaiveBayesPaperTestBase
{
    private static readonly Lazy<JsonElement> Reference = new(() => Load("naive_bayes.json"));
    private static readonly Lazy<JsonElement> Old = new(() => Load("naive_bayes-0.236.1.json"));

    /// <summary>scikit-learn's name of the classifier.</summary>
    protected abstract string ReferenceName { get; }

    protected abstract NaiveBayesBase<double> Create(NaiveBayesOptions<double> options, bool normalize = false, double threshold = 0.0);

    /// <summary>Training rows this classifier refuses, or null.</summary>
    protected virtual Matrix<double>? Refused => new(new[,] { { 1.0, 0.0 }, { 0.0, -1.0 } });

    protected static JsonElement Section(string name) => Reference.Value.GetProperty(name);

    private static JsonElement Load(string file)
    {
        using var document = JsonDocument.Parse(File.ReadAllText(RegressionReferenceFixtures.ResolvePath(
            Path.Combine("ModelFamilyTests", "Classification", "ReferenceData", file))));
        return document.RootElement.Clone();
    }

    private static double[] Numbers(JsonElement array) => NeighborReference.Numbers(array);

    private IEnumerable<JsonElement> Cases()
        => Reference.Value.GetProperty("cases").EnumerateArray().Where(c => c.GetProperty("model").GetString() == ReferenceName);

    private static (Matrix<double> X, Vector<double> Y, Vector<double>? Weights, Matrix<double> Query) Data(JsonElement entry)
    {
        var data = Reference.Value.GetProperty("datasets").GetProperty(entry.GetProperty("data").GetString() ?? string.Empty);
        double[] y = Numbers(Reference.Value.GetProperty("y")), weights = Numbers(Reference.Value.GetProperty("weights"));
        int[] rows = Enumerable.Range(0, y.Length).Where(i => !entry.GetProperty("two").GetBoolean() || y[i] < 9.0).ToArray();
        return (NeighborReference.Rows(data.GetProperty("x")).GetRows(rows),
            new Vector<double>(Array.ConvertAll(rows, i => y[i])),
            entry.GetProperty("weighted").GetBoolean() ? new Vector<double>(Array.ConvertAll(rows, i => weights[i])) : null,
            NeighborReference.Rows(data.GetProperty("query")));
    }

    [Fact]
    public void ManyRows_ScoreLikeFewRows_AndABadValueAnywhereIsRefused()
    {
        var entry = Cases().First();
        var (x, y, _, query) = Data(entry);
        var model = Model(entry);
        model.Train(x, y);
        double[] few = NeighborReference.Flat(model.PredictLogProbabilities(query));

        // Enough rows for several blocks.
        int copies = 200_000 / (query.Rows * query.Columns) + 1;
        var many = query.GetRows(Enumerable.Range(0, copies * query.Rows).Select(i => i % query.Rows).ToArray());
        double[] all = NeighborReference.Flat(model.PredictLogProbabilities(many));
        Assert.Equal(copies * few.Length, all.Length);
        for (int i = 0; i < all.Length; i++) Assert.Equal(few[i % few.Length], all[i], 12);

        many[many.Rows - 1, 0] = double.NaN;
        Assert.Throws<ArgumentException>(() => model.PredictLogProbabilities(many));
    }

    [Fact]
    public void ManyRows_TrainLikeWeightedRows_AndABadValueLeavesTheModelAsItWas()
    {
        var entry = Cases().First();
        var (x, y, _, query) = Data(entry);
        int copies = 300_000 / (x.Rows * x.Columns) + 1;
        int[] rows = Enumerable.Range(0, copies * x.Rows).Select(i => i % x.Rows).ToArray();
        var many = x.GetRows(rows);
        var labels = new Vector<double>(Array.ConvertAll(rows, i => y[i]));
        var weighted = Model(entry);
        weighted.Train(x, y, new Vector<double>(Enumerable.Repeat((double)copies, x.Rows).ToArray()));
        double[] expected = NeighborReference.Flat(weighted.PredictLogProbabilities(query));
        var model = Model(entry);
        model.Train(many, labels);
        NeighborReference.Close(expected, NeighborReference.Flat(model.PredictLogProbabilities(query)), 1e-9);

        double[] before = NeighborReference.Flat(model.PredictLogProbabilities(query));
        many[many.Rows - 1, 0] = double.NaN;
        labels[0] = 100.0;
        Assert.Throws<ArgumentException>(() => model.Train(many, labels));
        Assert.Equal(before, NeighborReference.Flat(model.PredictLogProbabilities(query)));
    }

    private NaiveBayesBase<double> Model(JsonElement entry)
    {
        var given = entry.GetProperty("options");
        double[]? Array(string name) => given.TryGetProperty(name, out var value) ? Numbers(value) : null;
        double Number(string name, double other) => given.TryGetProperty(name, out var value) ? value.GetDouble() : other;
        bool Flag(string name, bool other) => given.TryGetProperty(name, out var value) ? value.GetBoolean() : other;
        return Create(new NaiveBayesOptions<double>
        {
            Alpha = Number("alpha", 1.0),
            VarianceSmoothing = Number("varianceSmoothing", 1e-9),
            FitPriors = Flag("fitPriors", true),
            ClassPriors = Array("classPriors"),
            FeatureAlphas = Array("featureAlphas"),
            MinCategories = Array("minCategories")?.Select(n => (int)n).ToArray(),
        }, Flag("normalize", false), Number("threshold", 0.0));
    }

    private static void Train(NaiveBayesBase<double> model, Matrix<double> x, Vector<double> y, Vector<double>? weights)
    {
        if (weights is null) model.Train(x, y);
        else model.Train(x, y, weights);
    }

    private static double[] LogProbabilities(NaiveBayesBase<double> model, Matrix<double> query)
        => NeighborReference.Flat(model.PredictLogProbabilities(query));

    [Fact]
    public void LogProbabilitiesAndClasses_MatchScikitLearn_AlsoSavedAndCloned()
    {
        var cases = Cases().ToArray();
        Assert.True(cases.Length >= 9);
        foreach (var entry in cases)
        {
            var (x, y, weights, query) = Data(entry);
            var model = Model(entry);
            Train(model, x, y, weights);
            double[] expected = NeighborReference.Flat(NeighborReference.Rows(entry.GetProperty("logProbabilities")));
            double[] actual = LogProbabilities(model, query);
            for (int i = 0; i < expected.Length; i++)
            {
                Assert.True(Math.Abs(expected[i] - actual[i]) <= 1e-10 * Math.Max(1.0, Math.Abs(expected[i])),
                    $"{entry.GetProperty("options")} value {i}: expected {expected[i]:R}, got {actual[i]:R}.");
            }

            Assert.Equal(Numbers(entry.GetProperty("classes")), model.Predict(query).ToArray());
            NeighborReference.Close(
                Array.ConvertAll(expected, Math.Exp), NeighborReference.Flat(model.PredictProbabilities(query)), 1e-10);

            var loaded = Create(new NaiveBayesOptions<double>());
            loaded.Deserialize(model.Serialize());
            foreach (var copy in new[] { loaded, (NaiveBayesBase<double>)model.Clone() })
            {
                Assert.Equal(actual, LogProbabilities(copy, query));
                // A copy also trains the same: it has all the options.
                Train(copy, x, y, weights);
                Assert.Equal(actual, LogProbabilities(copy, query));
            }
        }
    }

    [Fact]
    public void ARowWeight_ActsLikeRepeatingTheRow()
    {
        var (x, y, _, query) = Data(Cases().First());
        int[] repeated = Enumerable.Range(0, x.Rows).SelectMany(i => Enumerable.Repeat(i, 1 + i % 3)).ToArray();
        // The largest variance that Gaussian smoothing uses is unweighted, so leave the smoothing out.
        var options = new NaiveBayesOptions<double> { VarianceSmoothing = 0.0 };
        var weighted = Create(options);
        Assert.True(weighted.SupportsSampleWeights);
        weighted.Train(x, y, new Vector<double>(Enumerable.Range(0, x.Rows).Select(i => 1.0 + i % 3).ToArray()));
        var copies = Create(options);
        copies.Train(x.GetRows(repeated), new Vector<double>(Array.ConvertAll(repeated, i => y[i])));
        NeighborReference.Close(LogProbabilities(copies, query), LogProbabilities(weighted, query), 1e-9);
    }

    [Fact]
    public void AFileOf0236_StillPredictsTheSame()
    {
        string name = GetType().Name.Replace("PaperTests", string.Empty);
        foreach (string key in name == "MultinomialNaiveBayes" ? new[] { name, "MultinomialShifted" } : new[] { name })
        {
            var entry = Old.Value.GetProperty(key);
            var query = NeighborReference.Rows(entry.GetProperty("query"));
            var model = Create(new NaiveBayesOptions<double>());
            model.Deserialize(Convert.FromBase64String(entry.GetProperty("file").GetString() ?? string.Empty));
            // That version predicted the index of the label instead of the label.
            double[] labels = { 1.0, 4.0, 7.0 };
            Assert.Equal(Numbers(entry.GetProperty("predictions")).Select(i => labels[(int)i]), model.Predict(query).ToArray());
            NeighborReference.Close(
                NeighborReference.Flat(NeighborReference.Rows(entry.GetProperty("probabilities"))),
                NeighborReference.Flat(model.PredictProbabilities(query)), 1e-12);
        }
    }

    [Fact]
    public void TheBuilder_TrainsSavesAndLoadsTheSameModel()
    {
        var (x, y, weights, query) = Data(Cases().First(c => c.GetProperty("weighted").GetBoolean()));
        var direct = Create(new NaiveBayesOptions<double>());
        Train(direct, x, y, weights);
        var data = new RowData { SampleWeights = weights, ValidationFeatures = x, ValidationLabels = y };
        var result = new AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigureModel(Create(new NaiveBayesOptions<double>())).Build(x, y, data);
        var restored = new AiModelResult<double, Matrix<double>, Vector<double>>();
        restored.Deserialize(result.Serialize());
        Assert.Equal(direct.Predict(query).ToArray(), result.Predict(query).ToArray());
        Assert.Equal(direct.Predict(query).ToArray(), restored.Predict(query).ToArray());
    }

    [Fact]
    public void BadInput_IsRefused()
    {
        var (x, y, _, query) = Data(Cases().First());
        foreach (var options in new[]
        {
            new NaiveBayesOptions<double> { Alpha = -1.0 }, new NaiveBayesOptions<double> { Alpha = double.NaN },
            new NaiveBayesOptions<double> { VarianceSmoothing = -1e-9 }, new NaiveBayesOptions<double> { FeatureAlphas = new[] { 1.0 } },
            new NaiveBayesOptions<double> { ClassPriors = new[] { 0.5, 0.5 } },
            new NaiveBayesOptions<double> { ClassPriors = new[] { 0.5, 0.7, -0.2 } }, new NaiveBayesOptions<double> { ClassPriors = new double[3] },
            new NaiveBayesOptions<double> { MinCategories = new[] { 0 } }, new NaiveBayesOptions<double> { MinCategories = new[] { 2, 2 } },
        })
        {
            Assert.Throws<InvalidOperationException>(() => Create(options).Train(x, y));
        }

        var model = Create(new NaiveBayesOptions<double>());
        Assert.Throws<InvalidOperationException>(() => model.Predict(query));
        Assert.Throws<ArgumentException>(() => model.Train(x, y, new Vector<double>(x.Rows)));
        if (Refused is { } refused) Assert.Throws<ArgumentException>(() => model.Train(refused, new Vector<double>(new[] { 0.0, 1.0 })));
        model.Train(x, y);
        Assert.Throws<ArgumentException>(() => model.Predict(new Matrix<double>(2, x.Columns + 1)));
        var bad = new Matrix<double>(1, x.Columns);
        bad[0, 0] = double.NaN;
        Assert.Throws<ArgumentException>(() => model.Predict(bad));
    }
}

public class GaussianNaiveBayesPaperTests : NaiveBayesPaperTestBase
{
    protected override string ReferenceName => "GaussianNB";

    protected override Matrix<double>? Refused => null;

    protected override NaiveBayesBase<double> Create(NaiveBayesOptions<double> options, bool normalize = false, double threshold = 0.0)
        => new GaussianNaiveBayes<double>(options);

    [Fact]
    public void ConstantFeatures_LeaveThePriorsToDecide_AndPriorsMustSumToOne()
    {
        var x = new Matrix<double>(3, 2);
        var y = new Vector<double>(new[] { 0.0, 1.0, 1.0 });
        var model = new GaussianNaiveBayes<double>();
        model.Train(x, y);
        NeighborReference.Close(new[] { 1.0 / 3.0, 2.0 / 3.0 }, NeighborReference.Flat(model.PredictProbabilities(new Matrix<double>(1, 2))), 1e-12);
        Assert.Throws<InvalidOperationException>(
            () => new GaussianNaiveBayes<double>(new NaiveBayesOptions<double> { VarianceSmoothing = 0.0 }).Train(x, y));
        Assert.Throws<InvalidOperationException>(
            () => new GaussianNaiveBayes<double>(new NaiveBayesOptions<double> { ClassPriors = new[] { 0.5, 0.6 } }).Train(x, y));
        Assert.Throws<InvalidOperationException>(
            () => new GaussianNaiveBayes<double>(new NaiveBayesOptions<double> { FeatureAlphas = new[] { 1.0, 1.0 } }).Train(x, y));
    }
}

public class MultinomialNaiveBayesPaperTests : NaiveBayesPaperTestBase
{
    protected override string ReferenceName => "MultinomialNB";

    protected override NaiveBayesBase<double> Create(NaiveBayesOptions<double> options, bool normalize = false, double threshold = 0.0)
        => new MultinomialNaiveBayes<double>(options);

    [Fact]
    public void WithoutSmoothing_AnUnseenFeatureRulesTheClassOut()
    {
        // scikit-learn 1.10.0 multiplies the absent feature's count of 0 by minus infinity here and returns NaN.
        var model = new MultinomialNaiveBayes<double>(new NaiveBayesOptions<double> { Alpha = 0.0 });
        model.Train(new Matrix<double>(new[,] { { 1.0, 1.0, 0.0 }, { 1.0, 1.0, 2.0 }, { 2.0, 2.0, 4.0 } }), new Vector<double>(new[] { 0.0, 1.0, 1.0 }));
        var probabilities = model.PredictProbabilities(new Matrix<double>(new[,] { { 1.0, 0.0, 0.0 }, { 0.0, 1.0, 1.0 } }));
        NeighborReference.Close(new[] { 0.5, 0.5, 0.0, 1.0 }, NeighborReference.Flat(probabilities), 1e-12);
    }
}

public class ComplementNaiveBayesPaperTests : NaiveBayesPaperTestBase
{
    protected override string ReferenceName => "ComplementNB";

    protected override NaiveBayesBase<double> Create(NaiveBayesOptions<double> options, bool normalize = false, double threshold = 0.0)
        => new ComplementNaiveBayes<double>(options, normalize);

    [Fact]
    public void TheDefault_LeavesTheWeightsAsTheyAre_LikeScikitLearn()
    {
        var iris = Section("iris");
        var x = NeighborReference.Rows(iris.GetProperty("x"));
        var y = new Vector<double>(NeighborReference.Numbers(iris.GetProperty("y")));
        var query = NeighborReference.Rows(iris.GetProperty("query"));
        foreach (var (name, model) in new[]
                 {
                     ("plain", new ComplementNaiveBayes<double>()), ("normalized", new ComplementNaiveBayes<double>(normalize: true)),
                 })
        {
            model.Train(x, y);
            var expected = iris.GetProperty(name);
            Assert.Equal(NeighborReference.Numbers(expected.GetProperty("classes")), model.Predict(query).ToArray());
            NeighborReference.Close(NeighborReference.Flat(NeighborReference.Rows(expected.GetProperty("logProbabilities"))),
                NeighborReference.Flat(model.PredictLogProbabilities(query)), 1e-10);
        }
    }

    [Fact]
    public void GivenPriors_EnterTheDecisionRuleOfThePaper()
    {
        var x = new Matrix<double>(new[,] { { 3.0, 1.0 }, { 1.0, 2.0 } });
        var y = new Vector<double>(new[] { 0.0, 1.0 });
        var plain = new ComplementNaiveBayes<double>();
        plain.Train(x, y);
        var given = new ComplementNaiveBayes<double>(new NaiveBayesOptions<double> { ClassPriors = new[] { 0.9, 0.1 } });
        given.Train(x, y);
        var (before, after) = (plain.PredictProbabilities(x), given.PredictProbabilities(x));
        for (int i = 0; i < 2; i++)
        {
            Assert.Equal(9.0 * before[i, 0] / before[i, 1], after[i, 0] / after[i, 1], 10);
        }
    }
}

public class BernoulliNaiveBayesPaperTests : NaiveBayesPaperTestBase
{
    protected override string ReferenceName => "BernoulliNB";

    protected override Matrix<double>? Refused => null;

    protected override NaiveBayesBase<double> Create(NaiveBayesOptions<double> options, bool normalize = false, double threshold = 0.0)
        => new BernoulliNaiveBayes<double>(options, threshold);
}

public class CategoricalNaiveBayesPaperTests : NaiveBayesPaperTestBase
{
    protected override string ReferenceName => "CategoricalNB";

    protected override NaiveBayesBase<double> Create(NaiveBayesOptions<double> options, bool normalize = false, double threshold = 0.0)
        => new CategoricalNaiveBayes<double>(options);

    [Fact]
    public void AnUnseenCategory_IsRefused_UnlessMinCategoriesReservedIt()
    {
        var x = new Matrix<double>(new[,] { { 0.0 }, { 1.0 }, { 1.0 } });
        var y = new Vector<double>(new[] { 0.0, 1.0, 1.0 });
        var unseen = new Matrix<double>(new[,] { { 2.0 } });
        var model = new CategoricalNaiveBayes<double>();
        model.Train(x, y);
        Assert.Contains("MinCategories", Assert.Throws<ArgumentException>(() => model.Predict(unseen)).Message);

        model = new CategoricalNaiveBayes<double>(new NaiveBayesOptions<double> { MinCategories = new[] { 3 }, FeatureAlphas = new[] { 2.0 } });
        model.Train(x, y);
        double first = 1.0 / 3.0 * 2.0 / 7.0, second = 2.0 / 3.0 * 2.0 / 8.0;
        NeighborReference.Close(
            new[] { first / (first + second), second / (first + second) }, NeighborReference.Flat(model.PredictProbabilities(unseen)), 1e-12);
    }
}

/// <summary>Self-training on Gaussian naive Bayes against scikit-learn's SelfTrainingClassifier.</summary>
public class SelfTrainingClassifierPaperTests
{
    [Fact]
    public void Probabilities_MatchScikitLearn()
    {
        using var document = JsonDocument.Parse(File.ReadAllText(RegressionReferenceFixtures.ResolvePath(
            Path.Combine("ModelFamilyTests", "Classification", "ReferenceData", "naive_bayes.json"))));
        var root = document.RootElement;
        var numbers = root.GetProperty("datasets").GetProperty("numbers");
        var expected = root.GetProperty("selfTraining");
        var (x, query) = (NeighborReference.Rows(numbers.GetProperty("x")), NeighborReference.Rows(numbers.GetProperty("query")));
        double[] y = NeighborReference.Numbers(root.GetProperty("y"));
        int labeled = expected.GetProperty("labeled").GetInt32();

        var model = new SelfTrainingClassifier<double>(new GaussianNaiveBayes<double>());
        Assert.Throws<InvalidOperationException>(() => model.PredictProbabilities(query));
        model.TrainSemiSupervised(
            x.GetRows(Enumerable.Range(0, labeled).ToArray()), new Vector<double>(y.Take(labeled).ToArray()),
            x.GetRows(Enumerable.Range(labeled, x.Rows - labeled).ToArray()));

        Assert.Equal(expected.GetProperty("added").GetInt32(), model.SamplesAdded);
        double[] logs = NeighborReference.Flat(NeighborReference.Rows(expected.GetProperty("logProbabilities")));
        NeighborReference.Close(logs, NeighborReference.Flat(model.PredictLogProbabilities(query)), 1e-8);
        NeighborReference.Close(Array.ConvertAll(logs, Math.Exp), NeighborReference.Flat(model.PredictProbabilities(query)), 1e-10);
        Assert.Equal(NeighborReference.Numbers(expected.GetProperty("classes")), model.Predict(query).ToArray());
    }

    [Fact]
    public void ABaseClassifierWithoutProbabilities_IsNamedInTheError()
    {
        var x = new Matrix<double>(new[,] { { 0.0 }, { 0.5 }, { 3.0 }, { 3.5 } });
        var model = new SelfTrainingClassifier<double>(new SupportVectorClassifier<double>());
        model.Train(x, new Vector<double>(new[] { 0.0, 0.0, 1.0, 1.0 }));
        Assert.Contains("SupportVectorClassifier", Assert.Throws<InvalidOperationException>(() => model.PredictProbabilities(x)).Message);
    }
}
