using AiDotNet.Classification;
using AiDotNet.Classification.Boosting;
using AiDotNet.Classification.Calibration;
using AiDotNet.Classification.DiscriminantAnalysis;
using AiDotNet.Classification.Ensemble;
using AiDotNet.Classification.ImbalancedEnsemble;
using AiDotNet.Classification.Linear;
using AiDotNet.Classification.Meta;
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
using AiDotNet.OnlineLearning;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.TransferLearning.DomainAdaptation;
using Newtonsoft.Json.Linq;
using Xunit;

namespace AiDotNet.Tests.ModelFamilyTests.Classification;

/// <summary>
/// Issue #2886: two invariances every classifier must keep. Renaming the classes ({0, 1, 2} to {1, 5, 9}) gives
/// the same predictions renamed and the same probability matrix, column for column, with ClassLabels sorted as
/// scikit-learn's classes_ (13 classifiers returned class indices from Predict, so Bagging and Voting collapsed to
/// one class). Adding a constant to every feature leaves the predictions of a model with an unpenalized intercept,
/// or one that only compares feature differences, unchanged.
/// </summary>
/// <remarks>
/// The data are the Iris rows of ClassificationIrisReferenceTests (120 train, 30 test), each value times 10 and
/// divided by 8: multiples of 1/8, so a shift by 1000 is exact and differences between values are the same bits.
/// Time-series classifiers get a seeded three-class set of length-32 series instead, and binary-only classifiers
/// the Iris versicolor and virginica rows. Randomized models are seeded so that two fits draw the same numbers.
/// </remarks>
public class ClassificationLabelInvarianceTests
{
    private const double Shift = 1000.0;
    private static readonly double[] Relabel = { 1.0, 5.0, 9.0 };

    private enum DataKind
    {
        Iris,
        IrisBinary,
        Series,
    }

    private sealed class Case
    {
        public Case(Func<IFullModel<double, Matrix<double>, Vector<double>>> create, DataKind data = DataKind.Iris,
            string? shiftExclusion = null)
        {
            Create = create;
            Data = data;
            ShiftExclusion = shiftExclusion;
        }

        public Func<IFullModel<double, Matrix<double>, Vector<double>>> Create { get; }
        public DataKind Data { get; }

        /// <summary>Why adding a constant to the features may change this model's predictions (null: it may not).</summary>
        public string? ShiftExclusion { get; }
    }

    private const string StochasticGradient =
        "fitted by stochastic gradient steps from zero weights: the path, and where it stops, depends on the offset";

    /// <summary>Every classifier, by its generic type definition's full name.</summary>
    private static readonly IReadOnlyDictionary<string, Case> Cases = new Dictionary<string, Case>(StringComparer.Ordinal)
    {
        [Name(typeof(AdaBoostClassifier<>))] = new(() => new AdaBoostClassifier<double>(new AdaBoostClassifierOptions<double> { Seed = 7 })),
        [Name(typeof(AdaptiveRandomForestClassifier<>))] = new(() => new AdaptiveRandomForestClassifier<double>(new AdaptiveRandomForestOptions<double> { Seed = 7 })),
        [Name(typeof(BaggingClassifier<>))] = new(() => new BaggingClassifier<double>(() => new GaussianNaiveBayes<double>(), new BaggingClassifierOptions<double> { Seed = 7 })),
        [Name(typeof(BalancedBaggingClassifier<>))] = new(() => new BalancedBaggingClassifier<double>(seed: 7)),
        [Name(typeof(BalancedRandomForestClassifier<>))] = new(() => new BalancedRandomForestClassifier<double>(nEstimators: 30, seed: 7)),
        [Name(typeof(BernoulliNaiveBayes<>))] = new(() => new BernoulliNaiveBayes<double>(),
            shiftExclusion: "reads each feature as present or absent at a fixed threshold, so an offset changes what it sees"),
        [Name(typeof(CalibratedClassifier<>))] = new(() => new CalibratedClassifier<double>(new GaussianNaiveBayes<double>(), new CalibratedClassifierOptions<double> { Seed = 7 })),
        [Name(typeof(CategoricalNaiveBayes<>))] = new(() => new CategoricalNaiveBayes<double>(),
            shiftExclusion: "reads values as integer category codes (scikit-learn's CategoricalNB), so they are not continuous"),
        [Name(typeof(ClassifierChain<>))] = new(() => new ClassifierChain<double>()),
        [Name(typeof(ComplementNaiveBayes<>))] = new(() => new ComplementNaiveBayes<double>(),
            shiftExclusion: "features are counts whose relative frequencies an offset changes"),
        [Name(typeof(DARTClassifier<>))] = new(() => new DARTClassifier<double>(new DARTClassifierOptions<double> { Seed = 7 })),
        [Name(typeof(DecisionTreeClassifier<>))] = new(() => new DecisionTreeClassifier<double>(new DecisionTreeClassifierOptions<double> { Seed = 7 })),
        [Name(typeof(DeepAdaptationNetwork<>))] = new(() => new DeepAdaptationNetwork<double>(new DeepAdaptationNetworkOptions<double> { Seed = 7, Epochs = 20 }),
            shiftExclusion: "a neural network trained by gradient steps from a random start: the offset changes the path"),
        [Name(typeof(DeepCoralClassifier<>))] = new(() => new DeepCoralClassifier<double>(new DeepCoralClassifierOptions<double> { Seed = 7, Epochs = 20 }),
            shiftExclusion: "a neural network trained by gradient steps from a random start: the offset changes the path"),
        [Name(typeof(DomainAdversarialNeuralNetwork<>))] = new(() => new DomainAdversarialNeuralNetwork<double>(new DomainAdversarialNeuralNetworkOptions<double> { Seed = 7, Epochs = 20 }),
            shiftExclusion: "a neural network trained by gradient steps from a random start: the offset changes the path"),
        [Name(typeof(EasyEnsembleClassifier<>))] = new(() => new EasyEnsembleClassifier<double>(nSubsets: 4, nEstimatorsPerSubset: 10, seed: 7), DataKind.IrisBinary),
        [Name(typeof(ExplainableBoostingClassifier<>))] = new(() => new ExplainableBoostingClassifier<double>(new ExplainableBoostingClassifierOptions<double> { Seed = 7, MaxInteractions = 0 }), DataKind.IrisBinary),
        [Name(typeof(ExtraTreesClassifier<>))] = new(() => new ExtraTreesClassifier<double>(new ExtraTreesClassifierOptions<double> { Seed = 7 })),
        [Name(typeof(GaussianNaiveBayes<>))] = new(() => new GaussianNaiveBayes<double>()),
        [Name(typeof(GradientBoostingClassifier<>))] = new(() => new GradientBoostingClassifier<double>(new GradientBoostingClassifierOptions<double> { Seed = 7 })),
        [Name(typeof(HistGradientBoostingClassifier<>))] = new(() => new HistGradientBoostingClassifier<double>(new HistGradientBoostingClassifierOptions<double> { Seed = 7 })),
        [Name(typeof(HoeffdingTreeClassifier<>))] = new(() => new HoeffdingTreeClassifier<double>(new HoeffdingTreeOptions<double> { Seed = 7 })),
        [Name(typeof(KNeighborsClassifier<>))] = new(() => new KNeighborsClassifier<double>()),
        [Name(typeof(LabelPropagation<>))] = new(() => new LabelPropagation<double>()),
        [Name(typeof(LabelSpreading<>))] = new(() => new LabelSpreading<double>()),
        [Name(typeof(LinearDiscriminantAnalysis<>))] = new(() => new LinearDiscriminantAnalysis<double>()),
        [Name(typeof(LinearSupportVectorClassifier<>))] = new(() => new LinearSupportVectorClassifier<double>(),
            shiftExclusion: "liblinear penalizes the intercept with the weights (intercept_scaling), so an offset changes the fit"),
        [Name(typeof(MiniRocketClassifier<>))] = new(() => new MiniRocketClassifier<double>(new MiniRocketOptions<double> { Seed = 7, NumFeatures = 840 }), DataKind.Series,
            shiftExclusion: "its bias quantiles and positive-proportion features are taken from padded convolutions, which an offset changes at the edges"),
        [Name(typeof(MultiOutputClassifier<>))] = new(() => new MultiOutputClassifier<double>()),
        [Name(typeof(MultinomialNaiveBayes<>))] = new(() => new MultinomialNaiveBayes<double>(),
            shiftExclusion: "features are counts whose relative frequencies an offset changes"),
        [Name(typeof(NGBoostClassifier<>))] = new(() => new NGBoostClassifier<double>(new NGBoostClassifierOptions<double> { Seed = 7 })),
        [Name(typeof(NuSupportVectorClassifier<>))] = new(() => new NuSupportVectorClassifier<double>(new SVMOptions<double> { Probability = true, Seed = 7 })),
        [Name(typeof(OneVsOneClassifier<>))] = new(() => new OneVsOneClassifier<double>()),
        [Name(typeof(OneVsRestClassifier<>))] = new(() => new OneVsRestClassifier<double>()),
        [Name(typeof(OnlineNaiveBayesClassifier<>))] = new(() => new OnlineNaiveBayesClassifier<double>(new OnlineNaiveBayesOptions<double> { Seed = 7 })),
        [Name(typeof(OnlinePassiveAggressiveClassifier<>))] = new(() => new OnlinePassiveAggressiveClassifier<double>(), shiftExclusion: StochasticGradient),
        [Name(typeof(OnlineSGDClassifier<>))] = new(() => new OnlineSGDClassifier<double>(), shiftExclusion: StochasticGradient),
        [Name(typeof(OrdinalLogisticRegression<>))] = new(() => new OrdinalLogisticRegression<double>()),
        [Name(typeof(OrdinalRegression<>))] = new(() => new OrdinalRegression<double>()),
        [Name(typeof(OrdinalRidgeRegression<>))] = new(() => new OrdinalRidgeRegression<double>()),
        [Name(typeof(PassiveAggressiveClassifier<>))] = new(() => new PassiveAggressiveClassifier<double>(new PassiveAggressiveOptions<double> { Seed = 7 }), shiftExclusion: StochasticGradient),
        [Name(typeof(PerceptronClassifier<>))] = new(() => new PerceptronClassifier<double>(new LinearClassifierOptions<double> { Seed = 7 }), shiftExclusion: StochasticGradient),
        [Name(typeof(QuadraticDiscriminantAnalysis<>))] = new(() => new QuadraticDiscriminantAnalysis<double>()),
        [Name(typeof(RandomForestClassifier<>))] = new(() => new RandomForestClassifier<double>(new RandomForestClassifierOptions<double> { Seed = 7, NEstimators = 30 })),
        [Name(typeof(RidgeClassifier<>))] = new(() => new RidgeClassifier<double>()),
        [Name(typeof(StackingLogisticClassifier<>))] = new(() => new StackingLogisticClassifier<double>()),
        [Name(typeof(RocketClassifier<>))] = new(() => new RocketClassifier<double>(new RocketOptions<double> { RandomSeed = 7, NumKernels = 500 }), DataKind.Series,
            shiftExclusion: "its convolutions are zero-padded and their biases random, so an offset changes the max and positive-proportion features"),
        [Name(typeof(SelfTrainingClassifier<>))] = new(() => new SelfTrainingClassifier<double>()),
        [Name(typeof(SGDClassifier<>))] = new(() => new SGDClassifier<double>(new LinearClassifierOptions<double> { Seed = 7 }), shiftExclusion: StochasticGradient),
        [Name(typeof(StackingClassifier<>))] = new(() => new StackingClassifier<double>(
            new IClassifier<double>[] { new GaussianNaiveBayes<double>(), new DecisionTreeClassifier<double>(new DecisionTreeClassifierOptions<double> { Seed = 7 }) },
            () => new GaussianNaiveBayes<double>(), new StackingClassifierOptions<double> { Seed = 7 })),
        [Name(typeof(SupportVectorClassifier<>))] = new(() => new SupportVectorClassifier<double>(new SVMOptions<double> { Probability = true, Seed = 7 })),
        [Name(typeof(TimeSeriesForestClassifier<>))] = new(() => new TimeSeriesForestClassifier<double>(new TimeSeriesForestOptions<double> { Seed = 7, NumTrees = 30 }), DataKind.Series),
        [Name(typeof(VotingClassifier<>))] = new(() => new VotingClassifier<double>(new IClassifier<double>[]
        {
            new GaussianNaiveBayes<double>(),
            new DecisionTreeClassifier<double>(new DecisionTreeClassifierOptions<double> { Seed = 7 }),
            new KNeighborsClassifier<double>(),
        })),
    };

    private static string Name(Type type) => type.FullName!;

    public static IEnumerable<object[]> AllClassifiers()
        => Cases.Keys.OrderBy(n => n, StringComparer.Ordinal).Select(n => new object[] { n });

    public static IEnumerable<object[]> ShiftInvariantClassifiers()
        => Cases.Where(c => c.Value.ShiftExclusion is null).Select(c => c.Key)
            .OrderBy(n => n, StringComparer.Ordinal).Select(n => new object[] { n });

    /// <summary>
    /// Every concrete classifier in the AiDotNet assembly is listed above, so a new one cannot miss these checks. A
    /// shift exclusion must say why.
    /// </summary>
    [Fact(Timeout = 60000)]
    public async Task EveryClassifier_IsCovered()
    {
        await Task.Yield();
        var classifierTypes = typeof(IClassifier<>).Assembly.GetTypes()
            .Where(t => t.IsClass && !t.IsAbstract && t.GetInterfaces().Any(i =>
                i.IsGenericType && i.GetGenericTypeDefinition() == typeof(IClassifier<>)))
            .Select(t => t.IsGenericType ? t.GetGenericTypeDefinition().FullName! : t.FullName!)
            .ToArray();
        Assert.NotEmpty(classifierTypes);

        var missing = classifierTypes.Where(t => !Cases.ContainsKey(t)).OrderBy(t => t, StringComparer.Ordinal).ToArray();
        Assert.True(missing.Length == 0,
            "Classifiers without a label-invariance case in ClassificationLabelInvarianceTests: " + string.Join(", ", missing));

        foreach (var entry in Cases)
        {
            Assert.True(entry.Value.ShiftExclusion is null || entry.Value.ShiftExclusion.Length > 20,
                $"{entry.Key} is excluded from the feature-shift check without a reason.");
            using var model = entry.Value.Create();
            Assert.Equal(entry.Key, model.GetType().IsGenericType ? model.GetType().GetGenericTypeDefinition().FullName : model.GetType().FullName);
        }
    }

    [Fact]
    public void SupportVectorClassifiersKeepAdjacentLabelsBeyondDoublePrecision()
    {
        const decimal lower = 9007199254740992m, upper = lower + 1;
        var x = new Matrix<decimal>(new decimal[,] { { -3 }, { -2 }, { -1 }, { 1 }, { 2 }, { 3 } });
        var y = new Vector<decimal>(new[] { lower, lower, lower, upper, upper, upper });
        IClassifier<decimal>[] classifiers =
        {
            new LinearSupportVectorClassifier<decimal>(),
            new SupportVectorClassifier<decimal>(),
            new NuSupportVectorClassifier<decimal>(),
        };
        foreach (var classifier in classifiers)
        {
            using (classifier)
            {
                classifier.Train(x, y);
                Assert.Equal(new[] { lower, upper }, classifier.ClassLabels!.ToArray());
                Assert.Equal(y.ToArray(), classifier.Predict(x).ToArray());
            }
        }

        var weights = new SVMOptions<decimal>
        {
            ClassWeightMode = AiDotNet.Enums.ClassWeightMode.Custom,
            ClassWeights = new Dictionary<double, double> { [(double)lower] = 2.0 },
        };
        using var ambiguous = new SupportVectorClassifier<decimal>(weights);
        Assert.Throws<ArgumentException>("y", () => ambiguous.Train(x, y));
    }

    /// <summary>
    /// Training with the labels {1, 5, 9} in place of {0, 1, 2} gives the same predictions renamed, the same
    /// probabilities column for column, and ClassLabels {1, 5, 9} in sorted order.
    /// </summary>
    [Theory(Timeout = 120000)]
    [MemberData(nameof(AllClassifiers))]
    public async Task RenamingTheClasses_RenamesThePredictions(string classifier)
    {
        await Task.Yield();
        var spec = Cases[classifier];
        var (trainX, trainY, testX) = Data(spec.Data);
        int classes = trainY.Distinct().Count();
        var renamed = trainY.Select(c => Relabel[(int)c]).ToArray();

        using var original = spec.Create();
        original.Train(trainX, new Vector<double>(trainY));
        using var relabeled = spec.Create();
        relabeled.Train(trainX, new Vector<double>(renamed));

        var expected = original.Predict(testX).ToArray();
        var actual = relabeled.Predict(testX).ToArray();
        Assert.All(expected, p => Assert.Contains(p, Enumerable.Range(0, classes).Select(c => (double)c)));
        Assert.Equal(expected.Select(p => Relabel[(int)p]).ToArray(), actual);

        if (relabeled is IClassifier<double> labeled)
        {
            Assert.Equal(Relabel.Take(classes).ToArray(), labeled.ClassLabels!.ToArray());
        }

        if (original is IProbabilisticClassifier<double> first && relabeled is IProbabilisticClassifier<double> second)
        {
            var p = first.PredictProbabilities(testX);
            var q = second.PredictProbabilities(testX);
            Assert.Equal(p.Rows, q.Rows);
            Assert.Equal(p.Columns, q.Columns);
            for (int i = 0; i < p.Rows; i++)
            {
                for (int c = 0; c < p.Columns; c++)
                {
                    Assert.True(Math.Abs(p[i, c] - q[i, c]) <= 1e-9,
                        $"Row {i}, column {c}: {p[i, c]:R} with labels 0..{classes - 1}, {q[i, c]:R} with labels {{1, 5, 9}}.");
                }
            }

            // The two kernel SVMs learn probability calibration separately from pairwise votes.
            // The predicted class can differ from the largest calibrated probability.
            if (relabeled is SupportVectorClassifier<double> or NuSupportVectorClassifier<double>)
            {
                Assert.Equal(classes, q.Columns);
                for (int i = 0; i < q.Rows; i++)
                {
                    var row = q.GetRow(i).ToArray();
                    Assert.All(row, value => Assert.InRange(value, 0.0, 1.0));
                    Assert.Equal(1.0, row.Sum(), 9);
                }
                return;
            }

            // Hard voting can also disagree with the largest averaged probability.
            bool hardVote = relabeled is VotingClassifier<double>;
            for (int i = 0; i < q.Rows && !hardVote; i++)
            {
                double best = Enumerable.Range(0, q.Columns).Max(c => q[i, c]);
                int predictedColumn = Array.IndexOf(Relabel, actual[i]);
                Assert.True(q[i, predictedColumn] >= best - 1e-9,
                    $"Row {i}: predicted {actual[i]} but its column holds {q[i, predictedColumn]:R}, the largest is {best:R}.");
            }
        }
    }

    /// <summary>
    /// Adding 1000 to every feature (exactly, on this data) leaves the predictions of a model with an unpenalized
    /// intercept, or one that only compares feature differences, unchanged. Models whose fit depends on the offset
    /// are excluded in the case list with the reason.
    /// </summary>
    [Theory(Timeout = 120000)]
    [MemberData(nameof(ShiftInvariantClassifiers))]
    public async Task ShiftingTheFeatures_KeepsThePredictions(string classifier)
    {
        await Task.Yield();
        var spec = Cases[classifier];
        Assert.Null(spec.ShiftExclusion);
        var (trainX, trainY, testX) = Data(spec.Data);

        using var original = spec.Create();
        original.Train(trainX, new Vector<double>(trainY));
        using var shifted = spec.Create();
        shifted.Train(Shifted(trainX), new Vector<double>(trainY));

        var expected = original.Predict(testX).ToArray();
        var actual = shifted.Predict(Shifted(testX)).ToArray();
        var changed = Enumerable.Range(0, expected.Length).Where(i => expected[i] != actual[i]).ToArray();
        Assert.True(changed.Length == 0,
            $"{changed.Length} of {expected.Length} predictions changed when every feature was shifted by {Shift}: rows " +
            string.Join(", ", changed.Select(i => $"{i} ({expected[i]} -> {actual[i]})")));
    }

    /// <summary>
    /// Bagging and Voting over members that used to return class indices (#2886: every prediction became label 1
    /// with the labels {1, 5, 9}) predict as accurately with renamed labels as with 0..K-1.
    /// </summary>
    [Fact(Timeout = 60000)]
    public async Task BaggingAndVoting_KeepTheirAccuracy_WithRenamedLabels()
    {
        await Task.Yield();
        var (trainX, trainY, testX) = Data(DataKind.Iris);
        var testY = IrisTestY();
        var renamed = new Vector<double>(trainY.Select(c => Relabel[(int)c]).ToArray());
        var renamedTestY = testY.Select(c => Relabel[(int)c]).ToArray();

        IClassifier<double>[] models =
        {
            new BaggingClassifier<double>(() => new GaussianNaiveBayes<double>(), new BaggingClassifierOptions<double> { Seed = 3 }),
            new BaggingClassifier<double>(() => new DecisionTreeClassifier<double>(), new BaggingClassifierOptions<double> { Seed = 3 }),
            new VotingClassifier<double>(new IClassifier<double>[] { new GaussianNaiveBayes<double>(), new KNeighborsClassifier<double>(), new DecisionTreeClassifier<double>(new DecisionTreeClassifierOptions<double> { Seed = 3 }) }),
        };
        foreach (var model in models)
        {
            using (model)
            {
                model.Train(trainX, renamed);
                var predicted = model.Predict(testX).ToArray();
                double accuracy = predicted.Zip(renamedTestY, (p, t) => p == t ? 1.0 : 0.0).Average();
                Assert.True(accuracy >= 0.9, $"{model.GetType().Name}: accuracy {accuracy:F2} with the labels {{1, 5, 9}}.");
            }
        }
    }

    private static Matrix<double> Shifted(Matrix<double> x)
    {
        var result = new Matrix<double>(x.Rows, x.Columns);
        for (int i = 0; i < x.Rows; i++)
        {
            for (int j = 0; j < x.Columns; j++)
            {
                result[i, j] = x[i, j] + Shift;
            }
        }

        return result;
    }

    private static readonly Lazy<JObject> IrisFixture = new(() => JObject.Parse(File.ReadAllText(Path.Combine(
        AppContext.BaseDirectory, "ModelFamilyTests", "Classification", "ReferenceData", "classification_iris_reference.json"))));

    private static double[] IrisTestY() => IrisFixture.Value["testY"]!.Select(v => (double)v).ToArray();

    private static (Matrix<double> TrainX, double[] TrainY, Matrix<double> TestX) Data(DataKind kind)
    {
        switch (kind)
        {
            case DataKind.Series:
                return Series();
            case DataKind.IrisBinary:
            {
                var trainY = IrisFixture.Value["trainY"]!.Select(v => (double)v).ToArray();
                var testY = IrisTestY();
                var trainRows = Enumerable.Range(0, trainY.Length).Where(i => trainY[i] > 0).ToArray();
                var testRows = Enumerable.Range(0, testY.Length).Where(i => testY[i] > 0).ToArray();
                return (Iris("trainX", trainRows), trainRows.Select(i => trainY[i] - 1).ToArray(), Iris("testX", testRows));
            }

            default:
                return (Iris("trainX", null), IrisFixture.Value["trainY"]!.Select(v => (double)v).ToArray(), Iris("testX", null));
        }
    }

    // Each Iris value (one decimal) times 10 over 8: a multiple of 1/8, exact in double after adding 1000.
    private static Matrix<double> Iris(string key, int[]? rows)
    {
        var all = (JArray)IrisFixture.Value[key]!;
        var picked = rows ?? Enumerable.Range(0, all.Count).ToArray();
        int columns = ((JArray)all[0]).Count;
        var x = new Matrix<double>(picked.Length, columns);
        for (int i = 0; i < picked.Length; i++)
        {
            for (int j = 0; j < columns; j++)
            {
                x[i, j] = Math.Round((double)all[picked[i]][j]! * 10.0) / 8.0;
            }
        }

        return x;
    }

    // Three classes of length-32 series (a sine, a square wave, a ramp) with seeded noise in steps of 1/8.
    private static (Matrix<double> TrainX, double[] TrainY, Matrix<double> TestX) Series()
    {
        const int length = 32, perClassTrain = 20, perClassTest = 8;
        var rng = new Random(2886);
        Matrix<double> Make(int perClass, out double[] labels)
        {
            var x = new Matrix<double>(3 * perClass, length);
            labels = new double[3 * perClass];
            for (int i = 0; i < 3 * perClass; i++)
            {
                int c = i % 3;
                labels[i] = c;
                double phase = rng.Next(8);
                for (int t = 0; t < length; t++)
                {
                    double value = c switch
                    {
                        0 => 4.0 * Math.Sin(2.0 * Math.PI * (t + phase) / 16.0),
                        1 => ((t + (int)phase) / 4) % 2 == 0 ? 3.0 : -3.0,
                        _ => (t - length / 2.0) / 4.0,
                    };
                    x[i, t] = Math.Round((value + rng.Next(-8, 9) / 8.0) * 8.0) / 8.0;
                }
            }

            return x;
        }

        var trainX = Make(perClassTrain, out var trainY);
        var testX = Make(perClassTest, out _);
        return (trainX, trainY, testX);
    }

    public static IEnumerable<object[]> OnlineClassifiers()
    {
        yield return new object[] { "HoeffdingTree" };
        yield return new object[] { "AdaptiveRandomForest" };
        yield return new object[] { "OnlineNaiveBayes" };
    }

    private static ClassifierBase<double> Online(string name) => name switch
    {
        "HoeffdingTree" => new HoeffdingTreeClassifier<double>(new HoeffdingTreeOptions<double> { Seed = 7 }),
        "AdaptiveRandomForest" => new AdaptiveRandomForestClassifier<double>(new AdaptiveRandomForestOptions<double> { Seed = 7 }),
        _ => new OnlineNaiveBayesClassifier<double>(new OnlineNaiveBayesOptions<double> { Seed = 7 }),
    };

    [Theory]
    [MemberData(nameof(OnlineClassifiers))]
    public void OnlineClassifier_RejectedBatch_RegistersNoClasses(string name)
    {
        // A fresh online model registers a batch's classes in sorted order before fitting it. A batch with more
        // labels than rows must be rejected before that, or its labels stay registered after the exception.
        var model = Online(name);
        Assert.Throws<ArgumentException>(() => model.Train(new Matrix<double>(1, 2), new Vector<double>(new[] { 1.0, 5.0 })));

        var x = new Matrix<double>(4, 2);
        for (int i = 0; i < 4; i++)
        {
            x[i, 0] = i < 2 ? 0.0 : 10.0;
            x[i, 1] = i;
        }

        model.Train(x, new Vector<double>(new[] { 9.0, 9.0, 3.0, 3.0 }));
        Assert.Equal(new[] { 3.0, 9.0 }, model.ClassLabels!.ToArray());
    }
}
