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
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Tabular;
using AiDotNet.OnlineLearning;
using AiDotNet.Preprocessing;
using AiDotNet.Preprocessing.Imputers;
using AiDotNet.Preprocessing.Scalers;
using AiDotNet.Regression;
using AiDotNet.SurvivalAnalysis;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.ModelFamilyTests.Classification;

/// <summary>
/// Every model for tables, trained at its defaults, gives exactly the same labels and probabilities after it is saved and
/// loaded into a new instance, and as a copy.
/// </summary>
public class OfferedTabularModelsSaveLoadCopyTests
{
    private const int Rows = 90, Features = 12, Classes = 3;

    private static readonly Dictionary<string, Func<IFullModel<double, Matrix<double>, Vector<double>>>> Models = new()
    {
        ["AdaBoostClassifier"] = () => new AdaBoostClassifier<double>(),
        ["BaggingClassifier"] = () => new BaggingClassifier<double>(),
        ["BalancedBaggingClassifier"] = () => new BalancedBaggingClassifier<double>(),
        ["BalancedRandomForestClassifier"] = () => new BalancedRandomForestClassifier<double>(),
        ["CalibratedClassifier"] = () => new CalibratedClassifier<double>(),
        ["CategoricalNaiveBayes"] = () => new CategoricalNaiveBayes<double>(),
        ["ClassifierChain"] = () => new ClassifierChain<double>(),
        ["ComplementNaiveBayes"] = () => new ComplementNaiveBayes<double>(),
        ["DARTClassifier"] = () => new DARTClassifier<double>(),
        ["DecisionTreeClassifier"] = () => new DecisionTreeClassifier<double>(),
        ["EasyEnsembleClassifier"] = () => new EasyEnsembleClassifier<double>(),
        ["ExplainableBoostingClassifier"] = () => new ExplainableBoostingClassifier<double>(),
        ["ExtraTreesClassifier"] = () => new ExtraTreesClassifier<double>(),
        ["GaussianNaiveBayes"] = () => new GaussianNaiveBayes<double>(),
        ["GradientBoostingClassifier"] = () => new GradientBoostingClassifier<double>(),
        ["HistGradientBoostingClassifier"] = () => new HistGradientBoostingClassifier<double>(),
        ["HoeffdingTreeClassifier"] = () => new HoeffdingTreeClassifier<double>(),
        ["KNeighborsClassifier"] = () => new KNeighborsClassifier<double>(),
        ["LabelPropagation"] = () => new LabelPropagation<double>(),
        ["LabelSpreading"] = () => new LabelSpreading<double>(),
        ["LinearDiscriminantAnalysis"] = () => new LinearDiscriminantAnalysis<double>(),
        ["LinearSupportVectorClassifier"] = () => new LinearSupportVectorClassifier<double>(),
        ["LogisticRegression"] = () => new AiDotNet.Regression.LogisticRegression<double>(),
        ["MiniRocketClassifier"] = () => new MiniRocketClassifier<double>(),
        ["MultinomialNaiveBayes"] = () => new MultinomialNaiveBayes<double>(),
        ["MultiOutputClassifier"] = () => new MultiOutputClassifier<double>(),
        ["NGBoostClassifier"] = () => new NGBoostClassifier<double>(),
        // The kernel machines only have probabilities when they are asked for.
        ["NuSupportVectorClassifier"] = () => new NuSupportVectorClassifier<double>(new SVMOptions<double> { Probability = true }),
        ["OneVsOneClassifier"] = () => new OneVsOneClassifier<double>(),
        ["OneVsRestClassifier"] = () => new OneVsRestClassifier<double>(),
        ["OnlineNaiveBayesClassifier"] = () => new OnlineNaiveBayesClassifier<double>(),
        ["OnlinePassiveAggressiveClassifier"] = () => new OnlinePassiveAggressiveClassifier<double>(),
        ["OnlinePassiveAggressiveRegressor"] = () => new OnlinePassiveAggressiveRegressor<double>(),
        ["OnlineSGDClassifier"] = () => new OnlineSGDClassifier<double>(),
        ["OrdinalLogisticRegression"] = () => new OrdinalLogisticRegression<double>(),
        ["OrdinalRegression"] = () => new OrdinalRegression<double>(),
        ["OrdinalRidgeRegression"] = () => new OrdinalRidgeRegression<double>(),
        ["PassiveAggressiveClassifier"] = () => new PassiveAggressiveClassifier<double>(),
        ["PerceptronClassifier"] = () => new PerceptronClassifier<double>(),
        ["QuadraticDiscriminantAnalysis"] = () => new QuadraticDiscriminantAnalysis<double>(),
        ["RandomForestClassifier"] = () => new RandomForestClassifier<double>(),
        ["RidgeClassifier"] = () => new RidgeClassifier<double>(),
        ["RocketClassifier"] = () => new RocketClassifier<double>(),
        ["SelfTrainingClassifier"] = () => new SelfTrainingClassifier<double>(),
        ["SGDClassifier"] = () => new SGDClassifier<double>(),
        ["StackingClassifier"] = () => new StackingClassifier<double>(),
        ["SupportVectorClassifier"] = () => new SupportVectorClassifier<double>(new SVMOptions<double> { Probability = true }),
        ["TimeSeriesForestClassifier"] = () => new TimeSeriesForestClassifier<double>(),
        ["VotingClassifier"] = () => new VotingClassifier<double>(),
    };

    // These models tell two classes apart.
    private static readonly HashSet<string> TwoClasses = new()
    {
        "EasyEnsembleClassifier", "ExplainableBoostingClassifier", "OnlinePassiveAggressiveClassifier", "OnlineSGDClassifier",
    };

    public static TheoryData<string> Names
    {
        get
        {
            var names = new TheoryData<string>();
            foreach (string name in Models.Keys) names.Add(name);
            return names;
        }
    }

    [Theory(Timeout = 600_000)]
    [MemberData(nameof(Names))]
    public async Task SavedLoadedAndCopied_GivesTheSameAnswers(string name)
    {
        await Task.Yield();
        int classes = TwoClasses.Contains(name) ? 2 : Classes;
        // A Hoeffding tree splits only after many rows.
        var (x, y) = Table(0, classes, name == "HoeffdingTreeClassifier" ? 3000 : Rows);
        var (other, _) = Table(1, classes);
        using var model = Models[name]();
        model.Train(x, y);
        double[] labels = model.Predict(other).ToArray();
        double[]? chances = Chances(model, other);
        Assert.True(labels.Distinct().Count() > 1, "One answer for every row would hide what a file loses.");

        using var loaded = Models[name]();
        loaded.Deserialize(model.Serialize());
        using var copy = model.DeepCopy();
        using var clone = model.Clone();
        using var copyOfLoaded = loaded.DeepCopy();
        foreach (var same in new[] { loaded, copy, clone, copyOfLoaded })
        {
            Assert.Equal(labels, same.Predict(other).ToArray());
            Assert.Equal(chances, Chances(same, other));
        }
    }

    [Theory(Timeout = 600_000)]
    [InlineData("CoxProportionalHazards")]
    [InlineData("WeibullAFT")]
    [InlineData("LogNormalAFT")]
    [InlineData("RandomSurvivalForest")]
    public async Task SurvivalModel_SavedLoadedAndCopied_GivesTheSameAnswers(string name)
    {
        await Task.Yield();
        SurvivalModelBase<double> Create() => name switch
        {
            "CoxProportionalHazards" => new CoxProportionalHazards<double>(),
            "WeibullAFT" => new WeibullAFT<double>(),
            "LogNormalAFT" => new LogNormalAFT<double>(),
            "RandomSurvivalForest" => new RandomSurvivalForest<double>(),
            _ => throw new ArgumentException($"No survival model '{name}'.", nameof(name)),
        };

        var random = new Random(4);
        var x = new Matrix<double>(Rows, 3);
        var times = new Vector<double>(Rows);
        var events = new Vector<int>(Rows);
        for (int i = 0; i < Rows; i++)
        {
            for (int f = 0; f < 3; f++) x[i, f] = random.NextDouble();
            times[i] = Math.Exp(1 + x[i, 0] - 0.5 * x[i, 1]) * (0.2 + random.NextDouble());
            events[i] = i % 4 == 0 ? 0 : 1;
        }

        var asked = new Vector<double>(new[] { 0.5, 1.5, 3.0, 5.0 });
        double[][] Answers(SurvivalModelBase<double> model) => new[]
        {
            model.PredictSurvivalProbability(x, asked).ToArray(),
            // The hazard ratio of a log-normal model changes with time; its acceleration factor doesn't.
            (model is LogNormalAFT<double> logNormal ? logNormal.PredictAccelerationFactor(x) : model.PredictHazardRatio(x)).ToArray(),
            model.GetBaselineSurvival(asked).ToArray(),
            model.Predict(x).ToArray(),
        };

        var model = Create();
        model.FitSurvival(x, times, events);
        double[][] expected = Answers(model);
        Assert.True(expected[1].Distinct().Count() > 1, "One answer for every row would hide what a file loses.");

        var loaded = Create();
        loaded.Deserialize(model.Serialize());
        foreach (var same in new[] { loaded, (SurvivalModelBase<double>)model.DeepCopy(), (SurvivalModelBase<double>)loaded.DeepCopy() })
        {
            Assert.Equal(expected, Answers(same));
        }
    }

    [Theory(Timeout = 600_000)]
    [InlineData("GANDALFNetwork")]
    [InlineData("TabMNetwork")]
    public async Task Network_SavedLoadedAndCopied_GivesTheSameAnswers(string name)
    {
        await Task.Yield();
        NeuralNetworkBase<double> Create()
        {
            var architecture = new NeuralNetworkArchitecture<double>(
                InputType.OneDimensional, NeuralNetworkTaskType.MultiClassClassification, inputSize: Features, outputSize: Classes);
            return name == "TabMNetwork" ? new TabMNetwork<double>(architecture) : new GANDALFNetwork<double>(architecture);
        }

        var (x, y) = Table(0, Classes);
        var input = new Tensor<double>(new[] { Rows, Features });
        var target = new Tensor<double>(new[] { Rows, Classes });
        for (int i = 0; i < Rows; i++)
        {
            for (int f = 0; f < Features; f++) input[i, f] = x[i, f];
            target[i, (int)y[i]] = 1;
        }

        using var model = Create();
        for (int step = 0; step < 3; step++) model.Train(input, target);
        double[] expected = model.Predict(input).ToArray();
        Assert.True(expected.Distinct().Count() > Classes, "One answer for every row would hide what a file loses.");

        using var loaded = Create();
        loaded.Deserialize(model.Serialize());
        using var copy = model.DeepCopy();
        using var copyOfLoaded = loaded.DeepCopy();
        foreach (var same in new[] { loaded, copy, copyOfLoaded }) Assert.Equal(expected, same.Predict(input).ToArray());
    }

    private static double[]? Chances(IFullModel<double, Matrix<double>, Vector<double>> model, Matrix<double> x)
        => ClassifierProbabilities.Of<double>(model)?.PredictProbabilities(x).ToArray()
            ?? (model as OrdinalClassifierBase<double>)?.PredictProbabilities(x).ToArray()
            ?? (model as OnlineSGDClassifier<double>)?.PredictProbabilities(x).ToArray();

    // Counts from 0 to 4, which every naive Bayes accepts too; the class decides which features are often high.
    private static (Matrix<double> X, Vector<double> Y) Table(int seed, int classes, int rows = Rows)
    {
        var random = new Random(20 + seed);
        var x = new Matrix<double>(rows, Features);
        var y = new Vector<double>(rows);
        for (int i = 0; i < rows; i++)
        {
            int label = i % classes;
            y[i] = label;
            // Every value occurs in every column, so that new rows hold no unknown category.
            for (int f = 0; f < Features; f++)
                x[i, f] = i < 5 ? (i + f) % 5 : Math.Min(4, random.Next(4) + (f % classes == label ? random.Next(3) : 0));
        }

        return (x, y);
    }

    public static IEnumerable<object[]> OnlineModels() => new[]
    {
        new object[] { "OnlineSGDRegressor" }, new object[] { "OnlinePassiveAggressiveRegressor" }, new object[] { "OnlineSGDClassifier" },
    };

    /// <summary>The online models check a whole table as the regression models do; ordinary rows still train.</summary>
    [Theory]
    [MemberData(nameof(OnlineModels))]
    public void Online_models_refuse_unusable_rows(string name)
    {
        OnlineLearningModelBase<double> New() => name switch
        {
            "OnlineSGDRegressor" => new OnlineSGDRegressor<double>(),
            "OnlinePassiveAggressiveRegressor" => new OnlinePassiveAggressiveRegressor<double>(),
            _ => new OnlineSGDClassifier<double>(),
        };
        var x = new Matrix<double>(new double[,] { { 0.1, 1 }, { 0.9, 0 }, { 0.2, 1 }, { 0.8, 0 } });
        var y = new Vector<double>(new double[] { 0, 1, 0, 1 });
        var gap = new Matrix<double>(new double[,] { { 0.1, 1 }, { double.NaN, 0 }, { 0.2, 1 }, { 0.8, 0 } });

        Assert.Throws<ArgumentException>(() => New().Train(new Matrix<double>(0, 2), new Vector<double>(0)));
        Assert.Throws<ArgumentException>(() => New().Train(x, new Vector<double>(new double[] { 0, 1, 0 })));
        Assert.Throws<ArgumentException>(() => New().Train(x, new Vector<double>(new[] { 0, double.NaN, 0, 1 })));
        Assert.Throws<ArgumentException>(() => New().Train(x, new Vector<double>(new[] { 0, double.PositiveInfinity, 0, 1 })));
        Assert.Throws<ArgumentException>(() => New().Train(gap, y));
        Assert.Throws<InvalidOperationException>(() => New().Predict(x));

        var model = New();
        model.Train(x, y);
        Assert.Equal(4, model.Predict(x).Length);
        Assert.Throws<ArgumentException>(() => model.Predict(gap));
        Assert.Throws<ArgumentException>(() => model.Predict(new Matrix<double>(4, 3)));
    }

    /// <summary>Gaps that the model's own pipeline fills are no fault of the rows, also in a loaded model.</summary>
    [Fact]
    public void SymbolicRegression_accepts_the_gaps_its_pipeline_fills()
    {
        static PreprocessingPipeline<double, Matrix<double>, Matrix<double>> Fill() =>
            new PreprocessingPipeline<double, Matrix<double>, Matrix<double>>().Add("fill", new SimpleImputer<double>());
        static SymbolicRegression<double> New(PreprocessingPipeline<double, Matrix<double>, Matrix<double>>? pipeline) =>
            new(new SymbolicRegressionOptions { PopulationSize = 30, MaxGenerations = 5, Seed = 3 }, preprocessingPipeline: pipeline);
        var (gaps, filled) = (new Matrix<double>(20, 2), new Matrix<double>(20, 2));
        var y = new Vector<double>(20);
        for (int i = 0; i < 20; i++)
        {
            gaps[i, 0] = filled[i, 0] = i;
            gaps[i, 1] = filled[i, 1] = i % 3;
            y[i] = 2 * i + 1;
        }

        gaps[3, 0] = double.NaN;
        // The mean of the other 19 values of the column.
        filled[3, 0] = (190 - 3) / 19.0;

        using var plain = New(null);
        plain.Train(filled, y);
        double[] expected = plain.Predict(filled).ToArray();
        Assert.Throws<ArgumentException>(() => plain.Predict(gaps));
        Assert.Throws<ArgumentException>(() => New(null).Train(gaps, y));

        using var model = New(Fill());
        model.Train(gaps, y);
        Assert.Equal(expected, model.Predict(gaps).ToArray());

        byte[] file = model.Serialize();
        using var loaded = New(null);
        loaded.Deserialize(file);
        Assert.Equal(expected, loaded.Predict(gaps).ToArray());
        using var trainedOn = New(null);
        trainedOn.Deserialize(file);
        trainedOn.Train(gaps, y);
        Assert.Equal(expected, trainedOn.Predict(gaps).ToArray());

        // A pipeline that leaves the gap does not help.
        var otherColumn = new PreprocessingPipeline<double, Matrix<double>, Matrix<double>>().Add("fill", new SimpleImputer<double>(columnIndices: new[] { 1 }));
        Assert.Throws<ArgumentException>(() => New(otherColumn).Train(gaps, y));
    }

    /// <summary>A refused retraining changes no answer, and a load replaces the pipeline of an earlier fit.</summary>
    [Theory]
    [InlineData("SymbolicRegression")]
    [InlineData("GeneticAlgorithmRegression")]
    public void Regression_keeps_the_pipeline_its_answers_belong_to(string name)
    {
        // Scales every column and fills only the second.
        static PreprocessingPipeline<double, Matrix<double>, Matrix<double>> Steps() =>
            new PreprocessingPipeline<double, Matrix<double>, Matrix<double>>()
                .Add("scale", new StandardScaler<double>(columnIndices: new[] { 0 }))
                .Add("fill", new SimpleImputer<double>(columnIndices: new[] { 1 }));
        IFullModel<double, Matrix<double>, Vector<double>> New(PreprocessingPipeline<double, Matrix<double>, Matrix<double>>? steps) =>
            name == "SymbolicRegression"
                ? new SymbolicRegression<double>(new SymbolicRegressionOptions { PopulationSize = 30, MaxGenerations = 5, Seed = 3 }, preprocessingPipeline: steps)
                : new GeneticAlgorithmRegression<double>(new RegressionOptions<double> { Seed = 3 }, preprocessingPipeline: steps);
        var (x, shifted, gap) = (new Matrix<double>(20, 2), new Matrix<double>(20, 2), new Matrix<double>(20, 2));
        var y = new Vector<double>(20);
        for (int i = 0; i < 20; i++)
        {
            x[i, 0] = i;
            shifted[i, 0] = gap[i, 0] = 50 + 7 * i;
            x[i, 1] = shifted[i, 1] = gap[i, 1] = i % 3;
            y[i] = 2 * i + 1;
        }

        gap[3, 0] = double.NaN;
        using var model = New(Steps());
        model.Train(x, y);
        double[] before = model.Predict(x).ToArray();
        Assert.True(before.Distinct().Count() > 1);
        Assert.Throws<ArgumentException>(() => model.Train(gap, y));
        Assert.Equal(before, model.Predict(x).ToArray());

        using var other = New(Steps());
        other.Train(shifted, y);
        other.Deserialize(model.Serialize());
        Assert.Equal(before, other.Predict(x).ToArray());
        using var copy = other.DeepCopy();
        Assert.Equal(before, copy.Predict(x).ToArray());

        // A model without a pipeline, loaded into one that was fitted with a pipeline.
        using var plain = New(null);
        plain.Train(x, y);
        other.Deserialize(plain.Serialize());
        Assert.Equal(plain.Predict(x).ToArray(), other.Predict(x).ToArray());

        // Trained on, symbolic regression goes on without a pipeline, as the saved model would. The genetic model fits the
        // pipeline it was constructed with, so its answers may differ from the plain model's in the last digits.
        if (name != "SymbolicRegression") return;
        other.Train(x, y);
        Assert.Equal(plain.Predict(x).ToArray(), other.Predict(x).ToArray());
    }

    /// <summary>With fewer rows than folds each row is its own fold; none is empty.</summary>
    [Theory]
    [InlineData(6, false)]
    [InlineData(6, true)]
    [InlineData(9, false)]
    public void SuperLearner_makes_no_empty_folds(int rows, bool stratified)
    {
        var x = new Matrix<double>(rows, 1);
        var y = new Vector<double>(rows);
        for (int i = 0; i < rows; i++)
        {
            x[i, 0] = i;
            y[i] = 2 * i + 1;
        }

        using var model = new SuperLearner<double>(
            new IFullModel<double, Matrix<double>, Vector<double>>[] { new RidgeRegression<double>(), new DecisionTreeRegression<double>() },
            new SuperLearnerOptions { UseStratifiedFolds = stratified, Seed = 1 });
        Assert.Equal(Enumerable.Range(0, rows), model.GenerateFoldIndices(y).OrderBy(fold => fold));
        model.Train(x, y);
        Assert.All(model.Predict(x).ToArray(), value => Assert.True(!double.IsNaN(value) && !double.IsInfinity(value)));
        Assert.Throws<ArgumentException>(() => model.Train(new Matrix<double>(1, 1), new Vector<double>(1)));
    }
}
