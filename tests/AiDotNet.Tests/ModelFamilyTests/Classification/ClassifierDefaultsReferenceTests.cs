using AiDotNet.Classification.DiscriminantAnalysis;
using AiDotNet.Classification.ImbalancedEnsemble;
using AiDotNet.Classification.NaiveBayes;
using AiDotNet.Classification.Neighbors;
using AiDotNet.Classification.SemiSupervised;
using AiDotNet.Classification.Trees;
using AiDotNet.Interfaces;
using AiDotNet.Kernels;
using AiDotNet.Models.Options;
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
