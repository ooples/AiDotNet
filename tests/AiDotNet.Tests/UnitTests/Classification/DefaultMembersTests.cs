using System;
using System.Linq;
using AiDotNet.Classification.Meta;
using AiDotNet.Classification.NaiveBayes;
using AiDotNet.Classification.SemiSupervised;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Regression;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Classification;

/// <summary>The inner models that ensembles choose themselves, and files that carry other ones.</summary>
public class DefaultMembersTests
{
    private static IFullModel<double, Matrix<double>, Vector<double>> Create(string name) => name switch
    {
        "Bagging" => new BaggingClassifier<double>(),
        "OneVsOne" => new OneVsOneClassifier<double>(),
        "OneVsRest" => new OneVsRestClassifier<double>(),
        "MultiOutput" => new MultiOutputClassifier<double>(),
        "SelfTraining" => new SelfTrainingClassifier<double>(),
        "Voting" => new VotingClassifier<double>(),
        "Stacking" => new StackingClassifier<double>(),
        _ => throw new ArgumentException(name, nameof(name)),
    };

    // The same models with one naive Bayes member, as they were by default before.
    private static IFullModel<double, Matrix<double>, Vector<double>> CreateNaive(string name)
    {
        IClassifier<double> Naive() => new GaussianNaiveBayes<double>();
        return name switch
        {
            "Bagging" => new BaggingClassifier<double>(Naive),
            "OneVsOne" => new OneVsOneClassifier<double>(Naive),
            "OneVsRest" => new OneVsRestClassifier<double>(Naive),
            "MultiOutput" => new MultiOutputClassifier<double>(Naive),
            "SelfTraining" => new SelfTrainingClassifier<double>(Naive()),
            "Voting" => new VotingClassifier<double>(new[] { Naive() }),
            "Stacking" => new StackingClassifier<double>(new[] { Naive() }, Naive),
            _ => throw new ArgumentException(name, nameof(name)),
        };
    }

    // Three classes on a checkerboard, where every class has the same mean and spread: naive Bayes is lost here.
    private static (Matrix<double> X, Vector<double> Y) Board(int rows, int seed)
    {
        var random = new Random(seed);
        var x = new Matrix<double>(rows, 2);
        var y = new Vector<double>(rows);
        for (int i = 0; i < rows; i++)
        {
            x[i, 0] = random.NextDouble() * 6;
            x[i, 1] = random.NextDouble() * 6000;
            y[i] = 3 + (((int)x[i, 0] + (int)(x[i, 1] / 1000)) % 3);
        }

        return (x, y);
    }

    [Theory]
    [InlineData("Bagging")]
    [InlineData("OneVsOne")]
    [InlineData("OneVsRest")]
    [InlineData("MultiOutput")]
    [InlineData("SelfTraining")]
    [InlineData("Voting")]
    [InlineData("Stacking")]
    public void Defaults_learn_what_naive_Bayes_cannot_and_load_files_with_other_members(string name)
    {
        var (x, y) = Board(600, 1);
        var (testX, testY) = Board(300, 2);
        double Accuracy(Vector<double> p) => Enumerable.Range(0, testY.Length).Average(i => p[i] == testY[i] ? 1.0 : 0.0);

        var naive = CreateNaive(name);
        naive.Train(x, y);
        double[] before = naive.Predict(testX).ToArray();
        var model = Create(name);
        model.Train(x, y);
        double[] predicted = model.Predict(testX).ToArray();
        Assert.True(Accuracy(new Vector<double>(predicted)) > Accuracy(new Vector<double>(before)) + 0.2);

        var loaded = Create(name);
        loaded.Deserialize(naive.Serialize());
        Assert.Equal(before, loaded.Predict(testX).ToArray());
        Assert.Equal(before, loaded.Clone().Predict(testX).ToArray());
        loaded.Deserialize(model.Serialize());
        Assert.Equal(predicted, loaded.Predict(testX).ToArray());
    }

    [Fact]
    public void SuperLearner_combines_three_kinds_and_loads_files_with_one()
    {
        var random = new Random(3);
        var x = new Matrix<double>(300, 3);
        var y = new Vector<double>(300);
        for (int i = 0; i < 300; i++)
        {
            for (int j = 0; j < 3; j++) x[i, j] = random.NextDouble() * 4;
            y[i] = (2 * x[i, 0]) + (5 * Math.Sin(3 * x[i, 1]));
        }

        double Error(Vector<double> p) => Enumerable.Range(0, 300).Average(i => (p[i] - y[i]) * (p[i] - y[i]));
        var ridge = new SuperLearner<double>(new IFullModel<double, Matrix<double>, Vector<double>>[] { new RidgeRegression<double>() });
        ridge.Train(x, y);
        var model = new SuperLearner<double>();
        model.Train(x, y);
        Assert.Equal(3, model.GetMetaWeights().Length);
        Assert.True(Error(model.Predict(x)) < 0.2 * Error(ridge.Predict(x)));

        double[] before = ridge.Predict(x).ToArray();
        var loaded = new SuperLearner<double>();
        loaded.Deserialize(ridge.Serialize());
        Assert.Equal(before, loaded.Predict(x).ToArray());
    }

    [Fact]
    public void One_seed_repeats_an_ensemble_with_its_own_members()
    {
        var (x, y) = Board(200, 4);
        double[] Fit()
        {
            var model = new VotingClassifier<double>();
            model.GetOptions().Seed = 5;
            model.Train(x, y);
            return model.PredictProbabilities(x).ToArray().Cast<double>().ToArray();
        }

        Assert.Equal(Fit(), Fit());
    }

    /// <summary>scikit-learn 1.10.0: LogisticRegression(tol=1e-12, max_iter=100000).predict_proba of the first three rows.</summary>
    [Theory]
    [InlineData(2, new[] { 0.7818714065, 0.2181285935, 0.4235418768, 0.5764581232, 0.7198982723, 0.2801017277 })]
    [InlineData(3, new[] { 0.5758475261, 0.3191075843, 0.1050448897, 0.1731057846, 0.4856968108, 0.3411974045, 0.4169182263, 0.474286599, 0.1087951746 })]
    public void The_final_estimator_of_stacking_matches_scikit_learn(int classes, double[] expected)
    {
        var x = new Matrix<double>(40, 2);
        var y = new Vector<double>(40);
        for (int i = 0; i < 40; i++)
        {
            x[i, 0] = i * 7 % 11 / 10.0;
            x[i, 1] = i * 5 % 13 / 12.0;
            double s = (x[i, 0] * 2) - x[i, 1] + (i % 4 / 5.0);
            y[i] = classes == 2 ? (s > 0.9 ? 1 : 0) : s < 0.4 ? 0 : s < 1.2 ? 1 : 2;
        }

        var model = new AiDotNet.Classification.Linear.StackingLogisticClassifier<double>();
        model.Train(x, y);
        var actual = model.PredictProbabilities(x);
        for (int k = 0; k < expected.Length; k++) Assert.Equal(expected[k], actual[k / classes, k % classes], 1e-5);
    }

    /// <summary>The seed in the options decides the fit, whenever it was set and however often the model was trained.</summary>
    [Theory]
    [InlineData("BalancedBagging")]
    [InlineData("BalancedForest")]
    [InlineData("EasyEnsemble")]
    [InlineData("Bagging")]
    [InlineData("Forest")]
    [InlineData("ForestRegression")]
    [InlineData("ExtraTreesRegression")]
    [InlineData("QuantileForest")]
    public void One_seed_gives_one_model(string name)
    {
        var (x, y) = Board(200, 6);
        if (name == "EasyEnsemble")   // for two classes only
            for (int i = 0; i < y.Length; i++) y[i] = Math.Min(y[i], 4);
        IFullModel<double, Matrix<double>, Vector<double>> New() => name switch
        {
            "BalancedBagging" => new AiDotNet.Classification.ImbalancedEnsemble.BalancedBaggingClassifier<double>(),
            "BalancedForest" => new AiDotNet.Classification.ImbalancedEnsemble.BalancedRandomForestClassifier<double>(nEstimators: 10),
            "EasyEnsemble" => new AiDotNet.Classification.ImbalancedEnsemble.EasyEnsembleClassifier<double>(nSubsets: 3, nEstimatorsPerSubset: 5),
            "Bagging" => new BaggingClassifier<double>(),
            "Forest" => new AiDotNet.Classification.Ensemble.RandomForestClassifier<double>(),
            "ForestRegression" => new RandomForestRegression<double>(new RandomForestRegressionOptions { NumberOfTrees = 10 }),
            "ExtraTreesRegression" => new ExtremelyRandomizedTreesRegression<double>(new ExtremelyRandomizedTreesRegressionOptions { NumberOfTrees = 10 }),
            _ => new QuantileRegressionForests<double>(new QuantileRegressionForestsOptions { NumberOfTrees = 10 }),
        };

        double[] Fit(IFullModel<double, Matrix<double>, Vector<double>> model)
        {
            Assert.IsAssignableFrom<IConfigurableModel<double>>(model).GetOptions().Seed = 11;
            model.Train(x, y);
            return model.Predict(x).ToArray();
        }

        var first = New();
        double[] expected = Fit(first);
        Assert.Equal(expected, Fit(New()));
        Assert.Equal(expected, Fit(first));
    }
}
