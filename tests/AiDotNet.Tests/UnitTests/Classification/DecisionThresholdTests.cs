using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.Classification;
using AiDotNet.Classification.Boosting;
using AiDotNet.Classification.Calibration;
using AiDotNet.Classification.DiscriminantAnalysis;
using AiDotNet.Classification.Ensemble;
using AiDotNet.Classification.Linear;
using AiDotNet.Classification.Meta;
using AiDotNet.Classification.MultiLabel;
using AiDotNet.Classification.NaiveBayes;
using AiDotNet.Classification.Neighbors;
using AiDotNet.Classification.Online;
using AiDotNet.Classification.Ordinal;
using AiDotNet.Classification.SemiSupervised;
using AiDotNet.Classification.SVM;
using AiDotNet.Classification.TimeSeries;
using AiDotNet.Classification.Trees;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.TransferLearning.DomainAdaptation;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Classification;

/// <summary>
/// <see cref="ClassifierOptions{T}.DecisionThreshold"/> on every classifier that has it: the second label when its probability
/// is at least the threshold, the normal rule at 0.5, and an error where it can't apply.
/// </summary>
public class DecisionThresholdTests
{
    private const int Features = 12;
    private static readonly double[] Thresholds = { 0.0, 0.1, 0.3, 0.45, 0.55, 0.7, 0.9, 1.0 };

    private static readonly Dictionary<string, Func<ClassifierBase<double>>> Models = new()
    {
        ["GaussianNaiveBayes"] = () => new GaussianNaiveBayes<double>(),
        ["MultinomialNaiveBayes"] = () => new MultinomialNaiveBayes<double>(),
        ["ComplementNaiveBayes"] = () => new ComplementNaiveBayes<double>(),
        ["BernoulliNaiveBayes"] = () => new BernoulliNaiveBayes<double>(),
        ["CategoricalNaiveBayes"] = () => new CategoricalNaiveBayes<double>(),
        ["KNeighbors"] = () => new KNeighborsClassifier<double>(),
        ["LinearDiscriminant"] = () => new LinearDiscriminantAnalysis<double>(),
        ["QuadraticDiscriminant"] = () => new QuadraticDiscriminantAnalysis<double>(),
        ["PassiveAggressive"] = () => new PassiveAggressiveClassifier<double>(),
        ["Perceptron"] = () => new PerceptronClassifier<double>(),
        ["Ridge"] = () => new RidgeClassifier<double>(),
        ["Sgd"] = () => new SGDClassifier<double>(),
        ["SupportVector"] = () => new SupportVectorClassifier<double>(new SVMOptions<double> { Probability = true }),
        ["NuSupportVector"] = () => new NuSupportVectorClassifier<double>(new SVMOptions<double> { Probability = true }),
        ["Calibrated"] = () => new CalibratedClassifier<double>(),
        ["Bagging"] = () => new BaggingClassifier<double>(),
        ["ClassifierChain"] = () => new ClassifierChain<double>(),
        ["MultiOutput"] = () => new MultiOutputClassifier<double>(),
        ["OneVsOne"] = () => new OneVsOneClassifier<double>(),
        ["OneVsRest"] = () => new OneVsRestClassifier<double>(),
        ["Stacking"] = () => new StackingClassifier<double>(),
        ["VotingHard"] = () => Voting(VotingType.Hard),
        ["VotingSoft"] = () => Voting(VotingType.Soft),
        ["OnlineNaiveBayes"] = () => new OnlineNaiveBayesClassifier<double>(),
        ["HoeffdingTree"] = () => new HoeffdingTreeClassifier<double>(),
        ["AdaptiveRandomForest"] = () => new AdaptiveRandomForestClassifier<double>(),
        ["OrdinalLogistic"] = () => new OrdinalLogisticRegression<double>(),
        ["OrdinalRidge"] = () => new OrdinalRidgeRegression<double>(),
        ["Ordinal"] = () => new OrdinalRegression<double>(),
        ["LabelPropagation"] = () => new LabelPropagation<double>(),
        ["LabelSpreading"] = () => new LabelSpreading<double>(),
        ["SelfTraining"] = () => new SelfTrainingClassifier<double>(),
        ["DecisionTree"] = () => new DecisionTreeClassifier<double>(new DecisionTreeClassifierOptions<double> { MaxDepth = 2 }),
        ["RandomForest"] = () => new RandomForestClassifier<double>(),
        ["ExtraTrees"] = () => new ExtraTreesClassifier<double>(),
        ["AdaBoost"] = () => new AdaBoostClassifier<double>(),
        ["GradientBoosting"] = () => new GradientBoostingClassifier<double>(),
        ["Dart"] = () => new DARTClassifier<double>(),
        ["NgBoost"] = () => new NGBoostClassifier<double>(),
        ["ExplainableBoosting"] = () => new ExplainableBoostingClassifier<double>(),
        ["TimeSeriesForest"] = () => new TimeSeriesForestClassifier<double>(),
        ["DeepCoral"] = () => new DeepCoralClassifier<double>(),
        ["DomainAdversarial"] = () => new DomainAdversarialNeuralNetwork<double>(),
        ["DeepAdaptation"] = () => new DeepAdaptationNetwork<double>(),
    };

    // Two-class models only: they have a refusal of their own for more classes, or need no check here.
    private static readonly string[] BinaryOnly = { "ExplainableBoosting" };

    public static IEnumerable<object[]> Names => Models.Keys.Select(name => new object[] { name });

    public static IEnumerable<object[]> ManyClassNames => Models.Keys.Except(BinaryOnly).Select(name => new object[] { name });

    private static VotingClassifier<double> Voting(VotingType type) => new(
        new IClassifier<double>[] { new GaussianNaiveBayes<double>(), new KNeighborsClassifier<double>(), new LinearDiscriminantAnalysis<double>() },
        new VotingClassifierOptions<double> { Voting = type });

    private static ClassifierOptions<double> OptionsOf(ClassifierBase<double> model)
        => Assert.IsAssignableFrom<ClassifierOptions<double>>(model.GetOptions());

    // Overlapping classes with labels 3, 7 (and 9), and whole values of zero or more, which every model accepts.
    private static (Matrix<double> X, Vector<double> Y) Data(int classes, int rows, int seed)
    {
        var random = new Random(seed);
        var x = new Matrix<double>(rows, Features);
        var y = new Vector<double>(rows);
        double[] labels = { 3.0, 7.0, 9.0 };
        for (int i = 0; i < rows; i++)
        {
            int c = i % classes;
            y[i] = labels[c];
            for (int j = 0; j < Features; j++) x[i, j] = random.Next(0, 4) + (random.NextDouble() < 0.35 && j % classes == c ? 1 : 0);
        }

        return (x, y);
    }

    private static double[]? SecondClassProbability(ClassifierBase<double> model, Matrix<double> x) => model switch
    {
        // Hard voting decides by the share of the votes, not by the averaged probability.
        VotingClassifier<double> voting when ((VotingClassifierOptions<double>)voting.GetOptions()).Voting == VotingType.Hard => null,
        IProbabilisticClassifier<double> probabilistic => probabilistic.PredictProbabilities(x).GetColumn(1).ToArray(),
        OrdinalClassifierBase<double> ordinal => ordinal.PredictProbabilities(x).GetColumn(1).ToArray(),
        TimeSeriesForestClassifier<double> forest
            => forest.PredictSequenceProbabilities(new Tensor<double>(new[] { x.Rows, x.Columns }, x)).GetColumn(1).ToArray(),
        _ => null,
    };

    [Theory(Timeout = 120000)]
    [MemberData(nameof(Names))]
    public async Task TwoClasses_FollowTheThreshold(string name)
    {
        await Task.Yield();
        var (x, y) = Data(2, 80, 1);
        var (query, _) = Data(2, 60, 2);
        var model = Models[name]();
        model.Train(x, y);
        double[] normal = model.Predict(query).ToArray();
        double[]? probability = SecondClassProbability(model, query);

        var options = OptionsOf(model);
        bool[]? before = null;
        foreach (double threshold in Thresholds)
        {
            options.DecisionThreshold = threshold;
            bool[] second = model.Predict(query).ToArray().Select(label => label == 7.0).ToArray();
            if (threshold == 0.0) Assert.All(second, Assert.True);
            if (probability is not null) Assert.Equal(probability.Select(p => p >= threshold).ToArray(), second);

            // A higher threshold never adds a row to the second class.
            if (before is not null) Assert.DoesNotContain(true, second.Zip(before, (now, then) => now && !then));
            before = second;
        }

        options.DecisionThreshold = 0.5;
        Assert.Equal(normal, model.Predict(query).ToArray());
    }

    [Theory(Timeout = 120000)]
    [MemberData(nameof(ManyClassNames))]
    public async Task MoreThanTwoClasses_AreRefused(string name)
    {
        await Task.Yield();
        var (x, y) = Data(3, 60, 3);
        var model = Models[name]();
        OptionsOf(model).DecisionThreshold = 0.3;
        var error = Assert.Throws<InvalidOperationException>(() => model.Train(x, y));
        Assert.Contains("DecisionThreshold", error.Message);
    }

    [Theory(Timeout = 120000)]
    [InlineData(-0.1)]
    [InlineData(1.1)]
    [InlineData(double.NaN)]
    public async Task AValueThatIsNoProbability_IsRefused(double threshold)
    {
        await Task.Yield();
        var (x, y) = Data(2, 40, 4);
        var model = new GaussianNaiveBayes<double>(new NaiveBayesOptions<double> { DecisionThreshold = threshold });
        Assert.Contains("DecisionThreshold", Assert.Throws<InvalidOperationException>(() => model.Train(x, y)).Message);

        var labels = new Matrix<double>(x.Rows, 2);
        for (int i = 0; i < x.Rows; i++) labels[i, i % 2] = 1.0;
        var multiLabel = new BinaryRelevance<double>(() => new GaussianNaiveBayes<double>(), new ClassifierOptions<double> { DecisionThreshold = threshold });
        Assert.Contains("DecisionThreshold", Assert.Throws<InvalidOperationException>(() => multiLabel.Train(x, labels)).Message);

        // The same after training: predicting checks it again.
        var options = new ClassifierOptions<double>();
        var trained = new BinaryRelevance<double>(() => new GaussianNaiveBayes<double>(), options);
        trained.Train(x, labels);
        options.DecisionThreshold = threshold;
        Assert.Contains("DecisionThreshold", Assert.Throws<InvalidOperationException>(() => trained.Predict(x)).Message);
    }

    [Fact(Timeout = 120000)]
    public async Task ModelsWithoutProbabilities_RefuseIt()
    {
        await Task.Yield();
        var (x, y) = Data(2, 40, 5);
        foreach (var model in new ClassifierBase<double>[]
        {
            new LinearSupportVectorClassifier<double>(), new RocketClassifier<double>(new RocketOptions<double> { NumKernels = 20 }),
            new MiniRocketClassifier<double>(),
        })
        {
            OptionsOf(model).DecisionThreshold = 0.3;
            Assert.Contains("DecisionThreshold", Assert.Throws<InvalidOperationException>(() => model.Train(x, y)).Message);
            OptionsOf(model).DecisionThreshold = 0.5;
            model.Train(x, y);
            OptionsOf(model).DecisionThreshold = 0.3;
            Assert.Contains("DecisionThreshold", Assert.Throws<InvalidOperationException>(() => model.Predict(x)).Message);
        }
    }

    [Theory(Timeout = 120000)]
    [MemberData(nameof(Names))]
    public async Task AValueThatIsNoProbability_SetAfterTraining_IsRefusedWhenPredicting(string name)
    {
        await Task.Yield();
        var (x, y) = Data(2, 40, 10);
        var model = Models[name]();
        model.Train(x, y);
        foreach (double threshold in new[] { -0.1, 2.0, double.NaN })
        {
            OptionsOf(model).DecisionThreshold = threshold;
            Assert.Contains("DecisionThreshold", Assert.Throws<InvalidOperationException>(() => model.Predict(x)).Message);
        }
    }

    [Theory(Timeout = 120000)]
    [MemberData(nameof(ManyClassNames))]
    public async Task AThresholdSetAfterTrainingOnThreeClasses_IsRefusedWhenPredicting(string name)
    {
        await Task.Yield();
        var (x, y) = Data(3, 60, 11);
        var model = Models[name]();
        model.Train(x, y);
        OptionsOf(model).DecisionThreshold = 0.3;
        Assert.Contains("DecisionThreshold", Assert.Throws<InvalidOperationException>(() => model.Predict(x)).Message);
    }

    [Fact(Timeout = 120000)]
    public async Task OnlineModels_RefuseAThirdClass_AndKeepTheFirstTwo()
    {
        await Task.Yield();
        var (x, y) = Data(2, 40, 6);
        foreach (string name in new[] { "OnlineNaiveBayes", "HoeffdingTree", "AdaptiveRandomForest" })
        {
            var model = Models[name]();
            OptionsOf(model).DecisionThreshold = 0.3;
            model.Train(x, y);
            var online = Assert.IsAssignableFrom<IOnlineClassifier<double>>(model);
            Assert.Throws<InvalidOperationException>(() => online.PartialFit(x.GetRow(0), 9.0));
            Assert.Equal(new[] { 3.0, 7.0 }, (model.ClassLabels ?? throw new InvalidOperationException("No labels.")).ToArray());
        }
    }

    [Theory(Timeout = 120000)]
    [InlineData("BinaryRelevance")]
    [InlineData("ClassifierChain")]
    [InlineData("LabelPowerset")]
    [InlineData("RAkEL")]
    [InlineData("MLkNN")]
    public async Task MultiLabelModels_ApplyItToEveryLabel(string name)
    {
        await Task.Yield();
        var (x, _) = Data(2, 80, 7);
        var labels = LabelsOf(x);
        MultiLabelClassifierBase<double> model = name switch
        {
            "BinaryRelevance" => new BinaryRelevance<double>(),
            "ClassifierChain" => new ClassifierChainClassifier<double>(),
            "LabelPowerset" => new LabelPowerset<double>(),
            "RAkEL" => new RAkELClassifier<double>(labelsetSize: 2, seed: 1),
            _ => new MLkNNClassifier<double>(),
        };
        model.Train(x, labels);
        var options = Assert.IsAssignableFrom<ClassifierOptions<double>>(model.GetOptions());
        foreach (double threshold in Thresholds)
        {
            options.DecisionThreshold = threshold;
            AssertAtLeast(model.PredictProbabilities(x), threshold, model.Predict(x));
        }
    }

    [Fact(Timeout = 120000)]
    public async Task WrappersTrainedOnManyLabels_ApplyItToEveryLabel()
    {
        await Task.Yield();
        var (x, _) = Data(2, 80, 8);
        var labels = LabelsOf(x);
        var rest = new OneVsRestClassifier<double>();
        rest.TrainMultiLabel(x, labels);
        var outputs = new MultiOutputClassifier<double>();
        outputs.TrainMultiLabel(x, labels);
        var chain = new ClassifierChain<double>();
        chain.TrainMultiLabel(x, labels);
        foreach (double threshold in Thresholds.Append(0.5))
        {
            foreach (var model in new ClassifierBase<double>[] { rest, outputs, chain }) OptionsOf(model).DecisionThreshold = threshold;
            AssertAtLeast(rest.PredictMultiLabelProbabilities(x), threshold, rest.PredictMultiLabel(x));
            AssertAtLeast(outputs.PredictMultiLabelProbabilities(x), threshold, outputs.PredictMultiLabel(x));
            AssertAtLeast(chain.PredictMultiLabelProbabilities(x), threshold, chain.PredictMultiLabel(x));
        }
    }

    [Theory(Timeout = 120000)]
    [InlineData("GaussianNaiveBayes")]
    [InlineData("KNeighbors")]
    [InlineData("LinearDiscriminant")]
    [InlineData("OrdinalLogistic")]
    public async Task ALoadedModel_KeepsTheThreshold(string name)
    {
        await Task.Yield();
        var (x, y) = Data(2, 80, 9);
        var model = Models[name]();
        OptionsOf(model).DecisionThreshold = 0.2;
        model.Train(x, y);
        double[] expected = model.Predict(x).ToArray();
        var loaded = Models[name]();
        loaded.Deserialize(model.Serialize());
        Assert.Equal(0.2, OptionsOf(loaded).DecisionThreshold);
        Assert.Equal(expected, loaded.Predict(x).ToArray());
        Assert.Equal(expected, model.Clone().Predict(x).ToArray());
    }

    private static Matrix<double> LabelsOf(Matrix<double> x)
    {
        var labels = new Matrix<double>(x.Rows, 3);
        for (int i = 0; i < x.Rows; i++)
        {
            for (int label = 0; label < 3; label++) labels[i, label] = x[i, label] + x[i, label + 3] > 3.0 ? 1.0 : 0.0;
        }

        return labels;
    }

    private static void AssertAtLeast(Matrix<double> probabilities, double threshold, Matrix<double> predicted)
    {
        for (int i = 0; i < probabilities.Rows; i++)
        {
            for (int label = 0; label < probabilities.Columns; label++)
            {
                Assert.Equal(probabilities[i, label] >= threshold ? 1.0 : 0.0, predicted[i, label]);
            }
        }
    }
}
