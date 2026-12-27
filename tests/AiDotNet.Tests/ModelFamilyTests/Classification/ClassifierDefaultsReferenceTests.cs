using AiDotNet.Classification.DiscriminantAnalysis;
using AiDotNet.Classification.ImbalancedEnsemble;
using AiDotNet.Classification.Linear;
using AiDotNet.Classification.NaiveBayes;
using AiDotNet.Classification.Neighbors;
using AiDotNet.Classification.SemiSupervised;
using AiDotNet.Classification.Trees;
using AiDotNet.Interfaces;
using AiDotNet.Kernels;
using AiDotNet.Models;
using AiDotNet.Models.Options;
using AiDotNet.OnlineLearning;
using AiDotNet.SurvivalAnalysis;
using AiDotNet.Tensors.LinearAlgebra;
using Newtonsoft.Json.Linq;
using Xunit;

namespace AiDotNet.Tests.ModelFamilyTests.Classification;

/// <summary>
/// Classifiers made without any setting answer as scikit-learn 1.10.0's do, also after saving, loading and copying
/// (ReferenceData/classifier_defaults.json, scripts/reference-fixtures/classifier_defaults.py).
/// </summary>
public class ClassifierDefaultsReferenceTests
{
    private static readonly Lazy<JObject> Fixture = new(() => JObject.Parse(File.ReadAllText(Path.Combine(
        AppContext.BaseDirectory, "ModelFamilyTests", "Classification", "ReferenceData", "classifier_defaults.json"))));

    public static TheoryData<string, string> Cases()
    {
        var cases = new TheoryData<string, string>();
        foreach (var item in (JArray)Fixture.Value["cases"]!) cases.Add((string)item["model"]!, (string)item["data"]!);
        return cases;
    }

    [Theory]
    [MemberData(nameof(Cases))]
    public void Default_MatchesScikitLearn(string name, string data)
    {
        var expected = Fixture.Value["cases"]!.Single(c => (string)c["model"]! == name && (string)c["data"]! == data);
        var model = Create(name);
        model.Train(Rows(data, "trainX"), Labels(data));
        AssertSame(expected, model, Rows(data, "testX"), "trained");

        var loaded = Create(name);
        loaded.Deserialize(model.Serialize());
        AssertSame(expected, loaded, Rows(data, "testX"), "loaded");

        AssertSame(expected, (IProbabilisticClassifier<double>)model.Clone(), Rows(data, "testX"), "copied");
    }

    public static TheoryData<string, string, double> Ridges()
    {
        var cases = new TheoryData<string, string, double>();
        foreach (var item in (JArray)Fixture.Value["ridges"]!)
            cases.Add((string)item["model"]!, (string)item["data"]!, (double)item["regularization"]!);
        return cases;
    }

    /// <summary>scikit-learn with a covariance estimator that adds the value to the diagonal of its own estimate.</summary>
    [Theory]
    [MemberData(nameof(Ridges))]
    public void DiscriminantAnalysis_WithRegularization_MatchesScikitLearn(string name, string data, double regularization)
    {
        var expected = Fixture.Value["ridges"]!.Single(c => (string)c["model"]! == name && (string)c["data"]! == data
            && (double)c["regularization"]! == regularization);
        var model = Discriminant(name, regularization);
        model.Train(Rows(data, "trainX"), Labels(data));
        AssertSame(expected, model, Rows(data, "testX"), "trained");
    }

    /// <summary>One column with classes [-1, 1] and [1, 3]: variance 1 over n, so a row at 0 is of the first class with
    /// probability 1 / (1 + e^-2). Neither a tiny regularization nor moving all rows changes that.</summary>
    [Theory]
    [InlineData("LinearDiscriminantAnalysis", 0.0, 0.0)]
    [InlineData("LinearDiscriminantAnalysis", 1e-12, 0.0)]
    [InlineData("LinearDiscriminantAnalysis", 0.0, 1e15)]
    [InlineData("QuadraticDiscriminantAnalysis", 0.0, 0.0)]
    [InlineData("QuadraticDiscriminantAnalysis", 1e-12, 0.0)]
    [InlineData("QuadraticDiscriminantAnalysis", 0.0, 1e15)]
    public void DiscriminantAnalysis_DependsOnTheSpreadOnly(string name, double regularization, double offset)
    {
        var x = new Matrix<double>(4, 1);
        var values = new[] { -1.0, 1.0, 1.0, 3.0 };
        for (int i = 0; i < 4; i++) x[i, 0] = values[i] + offset;
        var model = Discriminant(name, regularization);
        model.Train(x, new Vector<double>(new[] { 0.0, 0.0, 1.0, 1.0 }));
        var row = new Matrix<double>(1, 1);
        row[0, 0] = offset;
        Assert.Equal(1.0 / (1.0 + Math.Exp(-2.0)), model.PredictProbabilities(row)[0, 0], 9);
    }

    private static IProbabilisticClassifier<double> Discriminant(string name, double regularization)
    {
        var options = new DiscriminantAnalysisOptions<double> { RegularizationParam = regularization };
        return name == "LinearDiscriminantAnalysis"
            ? new LinearDiscriminantAnalysis<double>(options)
            : new QuadraticDiscriminantAnalysis<double>(options);
    }

    /// <summary>The variance of these values doesn't fit in a double, but the billionth of it that is added does.</summary>
    [Fact]
    public void GaussianNaiveBayes_TakesValuesWhoseVarianceOverflows()
    {
        var x = new Matrix<double>(4, 1);
        for (int i = 0; i < 4; i++) x[i, 0] = i < 2 ? -1e157 : 1e157;
        var y = new Vector<double>(new[] { 0.0, 0.0, 1.0, 1.0 });
        var model = new GaussianNaiveBayes<double>();
        model.Train(x, y);
        Assert.Equal(y.ToArray(), model.Predict(x).ToArray());
        var probabilities = model.PredictProbabilities(x);
        for (int i = 0; i < 4; i++) Assert.Equal(1.0, probabilities[i, i / 2], 12);
    }

    /// <summary>One options object for two classifiers: each keeps its own defaults and what the caller has set.</summary>
    [Fact]
    public void LinearClassifiers_ShareOptionsWithoutChangingThem()
    {
        LinearClassifierOptions<double> Options() => new() { Seed = 1, MaxIterations = 30, Alpha = 0.001 };
        var shared = Options();
        var sgd = new SGDClassifier<double>(shared);
        var perceptron = new PerceptronClassifier<double>(shared);
        Assert.Equal((0.01, LinearPenalty.L2, LearningRateSchedule.Constant), (shared.LearningRate, shared.Penalty, shared.LearningRateSchedule));
        foreach (var (one, other) in new (LinearClassifierBase<double>, LinearClassifierBase<double>)[]
        {
            (sgd, new SGDClassifier<double>(Options())), (perceptron, new PerceptronClassifier<double>(Options())),
        })
        {
            one.Train(Rows("iris", "trainX"), Labels("iris"));
            other.Train(Rows("iris", "trainX"), Labels("iris"));
            Assert.Equal(other.PredictProbabilities(Rows("iris", "testX")).ToRowVector().ToArray(),
                one.PredictProbabilities(Rows("iris", "testX")).ToRowVector().ToArray());
        }

        var chosen = new LinearClassifierOptions<double> { LearningRate = 0.5 };
        Assert.Equal(0.5, ((LinearClassifierOptions<double>)new PerceptronClassifier<double>(chosen).GetOptions()).LearningRate);
        Assert.Equal(0.5, ((LinearClassifierOptions<double>)new SGDClassifier<double>(chosen).GetOptions()).LearningRate);
    }

    /// <summary>Files from before the settings were saved go on with what the caller gives, also when that is today's
    /// default, and otherwise with the defaults of their release: a decaying rate and an L2 penalty of 0.0001.</summary>
    [Theory]
    [InlineData(0.01, null, 0.0, null)]
    [InlineData(0.5, null, 0.0, null)]
    [InlineData(0.01, null, 0.001, null)]
    [InlineData(0.01, LearningRateSchedule.Constant, 0.0, null)]
    [InlineData(0.5, LearningRateSchedule.Constant, 0.001, null)]
    [InlineData(0.01, null, 0.0, 0.0)]
    [InlineData(0.5, LearningRateSchedule.Constant, 0.0, 0.0)]
    [InlineData(0.5, LearningRateSchedule.StepDecay, 0.0, 0.2)]
    public void OnlineSGDClassifier_OlderFile_TrainsOnAsBefore(double rate, LearningRateSchedule? schedule, double l1, double? l2)
    {
        void Learn(OnlineSGDClassifier<double> model, int first)
        {
            for (int i = first; i < first + 200; i++)
                model.PartialFit(new Vector<double>(new[] { i % 7 - 3.0, i % 5 - 2.0 }), i % 7 + i % 5 > 5 ? 1.0 : 0.0);
        }

        double[] Learned(OnlineSGDClassifier<double> model) => model.GetWeights()!.ToArray().Append(model.GetBias()).ToArray();

        // The settings as the older release had them.
        OnlineSGDClassifier<double> Before() => new(rate, schedule ?? LearningRateSchedule.InverseScaling, l1, l2 ?? 0.0001);
        var saved = Before();
        Learn(saved, 0);
        byte[] file = ModelStateEnvelope.Extract(new ModelStateRegistry<double>(), saved.Serialize());

        var before = Before();
        before.Deserialize(file);
        var today = new OnlineSGDClassifier<double>(rate, schedule, l1, l2);
        today.Deserialize(file);
        var learned = Learned(saved);
        Assert.Equal(learned, Learned(today));
        Learn(before, 200);
        Learn(today, 200);
        Assert.NotEqual(learned, Learned(today));
        Assert.Equal(Learned(before), Learned(today));
    }

    [Theory]
    [InlineData(0.0)]
    [InlineData(0.1)]
    public void QuadraticDiscriminantAnalysis_NamesTheClassWithoutFullRank(double regularization)
    {
        var model = new QuadraticDiscriminantAnalysis<double>(
            new DiscriminantAnalysisOptions<double> { RegularizationParam = regularization });
        var x = Rows("iris_collinear", "trainX");
        var y = Labels("iris_collinear");
        if (regularization > 0)
        {
            model.Train(x, y);
            Assert.Equal(x.Rows, model.Predict(x).Length);
            Assert.All(model.Predict(x).ToArray(), label => Assert.Contains(label, new[] { 0.0, 1.0, 2.0 }));
            return;
        }

        var error = Assert.Throws<InvalidOperationException>(() => model.Train(x, y));
        Assert.Contains("class 0", error.Message);
        Assert.Contains("RegularizationParam", error.Message);
        Assert.Contains("constant", error.Message);

        var few = Assert.Throws<InvalidOperationException>(() => model.Train(x.GetSubMatrix(0, 0, 9, 4),
            new Vector<double>(new double[] { 4, 4, 4, 7, 7, 7, 7, 7, 7 })));
        Assert.Contains("class 4", few.Message);
        Assert.Contains("3 rows", few.Message);
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void SemiSupervised_KeepsTheWidthOfItsKernel(bool spreading)
    {
        IProbabilisticClassifier<double> Make(double? width)
        {
            IKernelFunction<double>? kernel = width is { } w ? new GaussianKernel<double>(w) : null;
            return spreading
                ? new LabelSpreading<double>(kernel, 30, 1e-3, 0.2, 1)
                : new LabelPropagation<double>(kernel, 1000, 1e-3, 1);
        }

        var model = Make(0.7);
        model.Train(Rows("iris", "trainX"), Labels("iris"));
        var expected = model.PredictProbabilities(Rows("iris", "testX"));
        var loaded = Make(null);
        loaded.Deserialize(model.Serialize());
        var actual = loaded.PredictProbabilities(Rows("iris", "testX"));
        Assert.Equal((Rows("iris", "testX").Rows, 3), (expected.Rows, expected.Columns));
        Assert.Equal((expected.Rows, expected.Columns), (actual.Rows, actual.Columns));
        Assert.Equal(expected.ToRowVector().ToArray(), actual.ToRowVector().ToArray());
    }

    [Fact]
    public void Defaults_AreTheReferences()
    {
        // ngboost.NGBClassifier: minibatch_frac=1.0.
        Assert.Equal(1.0, new NGBoostClassifierOptions<double>().SubsampleRatio);

        // sksurv.ensemble.RandomSurvivalForest: max_depth=None, min_samples_leaf=3, max_features="sqrt".
        var forest = new RandomSurvivalForestOptions();
        Assert.Equal((int.MaxValue, 3, 0), (forest.MaxDepth, forest.MinSamplesLeaf, forest.MaxFeatures));

        // river.tree.HoeffdingTreeClassifier: max_depth=None.
        Assert.Equal(0, new HoeffdingTreeOptions<double>().MaxDepth);
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void BalancedRandomForest_BootstrapDecidesWhetherRowsRepeat(bool bootstrap)
    {
        // Two rows of each class: without repetition a tree sees all four and separates them, whatever the seed. With
        // repetition most trees miss a row, and some of them then misplace it.
        var x = new Matrix<double>(4, 1);
        for (int i = 0; i < 4; i++) x[i, 0] = i;
        var y = new Vector<double>(new[] { 0.0, 1.0, 0.0, 1.0 });
        bool alwaysRight = Enumerable.Range(1, 20).All(seed =>
        {
            var model = new BalancedRandomForestClassifier<double>(nEstimators: 1, bootstrap: bootstrap, seed: seed);
            model.Train(x, y);
            return model.Predict(x).ToArray().SequenceEqual(y.ToArray());
        });
        Assert.Equal(!bootstrap, alwaysRight);
    }

    [Fact(Timeout = 600000)]
    public async Task RandomSurvivalForest_WithoutDepthLimit_TakesManySortedRows()
    {
        await Task.Yield();
        const int n = 100_000;
        var x = new Matrix<double>(n, 1);
        var times = new Vector<double>(n);
        var events = new Vector<int>(n);
        for (int i = 0; i < n; i++)
        {
            x[i, 0] = i;
            times[i] = i + 1;
            events[i] = 1;
        }

        var model = new RandomSurvivalForest<double>(new RandomSurvivalForestOptions { NumTrees = 2, Seed = 1 });
        model.FitSurvival(x, times, events);
        var some = x.GetSubMatrix(n / 2, 0, 10, 1);
        var before = model.Predict(some).ToArray();
        Assert.All(before, time => Assert.InRange(time, n / 2 - 100, n / 2 + 100));

        var loaded = new RandomSurvivalForest<double>();
        loaded.Deserialize(model.Serialize());
        Assert.Equal(before, loaded.Predict(some).ToArray());
        Assert.Equal(before, ((RandomSurvivalForest<double>)model.DeepCopy()).Predict(some).ToArray());
    }

    /// <summary>The rows differ only after the 17th digit, so a threshold read as a double sends them all to one side.</summary>
    [Fact]
    public void RandomSurvivalForest_OfDecimals_KeepsEveryDigitOfItsThresholds()
    {
        var (model, x, times) = DecimalForest(0.0000000000000000001m);
        var before = Curves(model, x, times);
        Assert.NotEqual(before.Take(x.Rows), before.Skip((x.Rows - 1) * x.Rows));

        model.SetParameters(model.GetParameters());
        Assert.Equal(before, Curves(model, x, times));
    }

    /// <summary>A saved file also holds the thresholds as doubles, so whole numbers here: finer decimals are refused on loading.</summary>
    [Fact]
    public void RandomSurvivalForest_OfDecimals_AnswersTheSameAfterLoadingAndCopying()
    {
        var (model, x, times) = DecimalForest(1m);
        var before = Curves(model, x, times);

        var loaded = new RandomSurvivalForest<decimal>();
        loaded.Deserialize(model.Serialize());
        Assert.Equal(before, Curves(loaded, x, times));
        Assert.Equal(before, Curves((RandomSurvivalForest<decimal>)model.DeepCopy(), x, times));
    }

    private static decimal[] Curves(RandomSurvivalForest<decimal> forest, Matrix<decimal> x, Vector<decimal> times)
        => forest.PredictSurvivalProbability(x, times).ToRowVector().ToArray();

    private static (RandomSurvivalForest<decimal> Model, Matrix<decimal> X, Vector<decimal> Times) DecimalForest(decimal step)
    {
        const int n = 24;
        var x = new Matrix<decimal>(n, 1);
        var times = new Vector<decimal>(n);
        var events = new Vector<int>(n);
        for (int i = 0; i < n; i++)
        {
            x[i, 0] = 1m + (2 * i + 1) * step;
            times[i] = i + 1;
            events[i] = 1;
        }

        var model = new RandomSurvivalForest<decimal>(new RandomSurvivalForestOptions { NumTrees = 3, Seed = 1 });
        model.FitSurvival(x, times, events);
        return (model, x, times);
    }

    /// <summary>
    /// Labels that alternate along one sorted column make the deepest tree there is: scikit-learn 1.10.0 reaches depth
    /// n - 1 with n leaves too.
    /// </summary>
    [Fact(Timeout = 600000)]
    public async Task DecisionTree_WithoutDepthLimit_GrowsAsDeepAsTheRowsNeed()
    {
        await Task.Yield();
        const int n = 12_000;
        var x = new Matrix<double>(n, 1);
        var y = new Vector<double>(n);
        for (int i = 0; i < n; i++)
        {
            x[i, 0] = i;
            y[i] = i % 2;
        }

        var model = new DecisionTreeClassifier<double>();
        model.Train(x, y);
        Assert.Equal(n, model.LeafCount);
        Assert.Equal(n - 1, model.MaxDepth);
        Assert.Equal(y.ToArray(), model.Predict(x).ToArray());

        var loaded = new DecisionTreeClassifier<double>();
        loaded.Deserialize(model.Serialize());
        Assert.Equal(y.ToArray(), loaded.Predict(x).ToArray());
        Assert.Equal(y.ToArray(), ((DecisionTreeClassifier<double>)model.Clone()).Predict(x).ToArray());
    }

    private static IProbabilisticClassifier<double> Create(string name) => name switch
    {
        "GaussianNaiveBayes" => new GaussianNaiveBayes<double>(),
        "MultinomialNaiveBayes" => new MultinomialNaiveBayes<double>(),
        "ComplementNaiveBayes" => new ComplementNaiveBayes<double>(),
        "BernoulliNaiveBayes" => new BernoulliNaiveBayes<double>(),
        "CategoricalNaiveBayes" => new CategoricalNaiveBayes<double>(),
        "LinearDiscriminantAnalysis" => new LinearDiscriminantAnalysis<double>(),
        "QuadraticDiscriminantAnalysis" => new QuadraticDiscriminantAnalysis<double>(),
        "KNeighborsClassifier" => new KNeighborsClassifier<double>(),
        "LabelPropagation" => new LabelPropagation<double>(),
        "LabelSpreading" => new LabelSpreading<double>(),
        _ => throw new ArgumentException($"No model '{name}'.", nameof(name)),
    };

    private static void AssertSame(JToken expected, IProbabilisticClassifier<double> model, Matrix<double> x, string state)
    {
        Assert.Equal(expected["labels"]!.Select(label => (double)label).ToArray(), model.Predict(x).ToArray());
        var probabilities = model.PredictProbabilities(x);
        Assert.Equal((x.Rows, ((JArray)expected["probabilities"]![0]!).Count), (probabilities.Rows, probabilities.Columns));
        for (int i = 0; i < x.Rows; i++)
        {
            for (int c = 0; c < probabilities.Columns; c++)
            {
                double want = (double)expected["probabilities"]![i]![c]!;
                Assert.True(Math.Abs(probabilities[i, c] - want) <= 1e-8,
                    $"{state}, row {i}, class {c}: {probabilities[i, c]:R}, scikit-learn {want:R}.");
            }
        }
    }

    private static Matrix<double> Rows(string data, string part)
    {
        var rows = (JArray)Fixture.Value["sets"]![data]![part]!;
        var x = new Matrix<double>(rows.Count, ((JArray)rows[0]).Count);
        for (int i = 0; i < x.Rows; i++)
        {
            for (int j = 0; j < x.Columns; j++) x[i, j] = (double)rows[i][j]!;
        }

        return x;
    }

    private static Vector<double> Labels(string data)
        => new(Fixture.Value["sets"]![data]!["trainY"]!.Select(label => (double)label).ToArray());
}
