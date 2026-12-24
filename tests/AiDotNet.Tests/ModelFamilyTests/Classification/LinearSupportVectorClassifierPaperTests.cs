using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using AiDotNet.Classification.Calibration;
using AiDotNet.Classification.NaiveBayes;
using AiDotNet.Classification.SVM;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Models.Results;
using AiDotNet.Preprocessing.DataPreparation;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;
using Xunit;
using RowData = AiDotNet.Models.Inputs.TrainingRowData<
    double, AiDotNet.Tensors.LinearAlgebra.Matrix<double>, AiDotNet.Tensors.LinearAlgebra.Vector<double>>;

namespace AiDotNet.Tests.ModelFamilyTests.Classification;

/// <summary>
/// The linear classifiers of LIBLINEAR (Fan and others, 2008), checked against scikit-learn's LinearSVC and, where it has no
/// such option, against SciPy. scripts/reference-fixtures/linear_svm.py writes the answers.
/// </summary>
public class LinearSupportVectorClassifierPaperTests
{
    [Fact]
    public void CopyKeepsInheritedSettingsAndOwnsTheClassWeights()
    {
        var original = new LinearSupportVectorClassifierOptions<double>
        {
            Seed = 42, TaskType = ClassificationTaskType.MultiClass, DecisionThreshold = 0.4,
            C = 3.0, Loss = LinearSvmLoss.Hinge, L1Ratio = 0.2, MultiClass = LinearSvmMultiClass.CrammerSinger,
            Tolerance = 1e-6, MaxIterations = 20, UseIntercept = false, InterceptScaling = 4,
            ClassWeightMode = ClassWeightMode.Custom, ClassWeights = new Dictionary<double, double> { [17] = 2 },
        };
        var copy = new LinearSupportVectorClassifierOptions<double>(original);
        original.ClassWeights[17] = 9;
        Assert.Equal((42, ClassificationTaskType.MultiClass, 0.4), (copy.Seed, copy.TaskType, copy.DecisionThreshold));
        Assert.Equal((3.0, LinearSvmLoss.Hinge, 0.2, LinearSvmMultiClass.CrammerSinger),
            (copy.C, copy.Loss, copy.L1Ratio, copy.MultiClass));
        Assert.Equal((1e-6, 20, false, 4.0), (copy.Tolerance, copy.MaxIterations, copy.UseIntercept, copy.InterceptScaling));
        Assert.Equal(ClassWeightMode.Custom, copy.ClassWeightMode);
        Assert.Equal(2.0, copy.ClassWeights![17]);
        Assert.Throws<ArgumentNullException>("other", () => new LinearSupportVectorClassifierOptions<double>(null!));
    }

    [Fact]
    public void OneRound_TakesOneNewtonStep()
    {
        var x = new Matrix<double>(new[,] { { -1.0 }, { 1.0 } });
        var y = new Vector<double>(new[] { 0.0, 1.0 });
        int calls = 0;
        var model = new LinearSupportVectorClassifier<double>(
            new LinearSupportVectorClassifierOptions<double> { MaxIterations = 1, UseIntercept = false })
        {
            TrainingEpochCallback = _ => { calls++; return true; },
        };
        model.Train(x, y);
        Assert.Equal(1, model.IterationCount);
        Assert.Equal(1, model.ObjectiveHistory?.Length);
        Assert.Equal(1, calls);
        Assert.Equal(y.ToArray(), model.Predict(x).ToArray());
    }

    [Fact]
    public void SparseFit_VisitsColumnsBeyondTheFirstBlock()
    {
        const int n = 1001;
        var x = new Matrix<double>(n, n);
        for (int j = 0; j < n; j++) x[j, j] = 1;
        var y = new Vector<double>(n);
        y[n - 1] = 1;
        var model = new LinearSupportVectorClassifier<double>(new LinearSupportVectorClassifierOptions<double>
        {
            C = 1, L1Ratio = 0.5, UseIntercept = false, MaxIterations = 4,
        });
        model.Train(x, y);
        Assert.True(model.DecisionFunction(x)[n - 1, 0] > 0);
    }

    private static readonly Lazy<JsonElement> File = new(() =>
    {
        using var document = JsonDocument.Parse(System.IO.File.ReadAllText(RegressionReferenceFixtures.ResolvePath(
            Path.Combine("ModelFamilyTests", "Classification", "ReferenceData", "linear-svm.json"))));
        return document.RootElement.Clone();
    });

    private static (Matrix<double> X, Vector<double> Y, Matrix<double> Query, Vector<double> Weights) Data(string name)
    {
        var data = File.Value.GetProperty("datasets").GetProperty(name);
        return (SvmReference.Rows(data.GetProperty("x")), new Vector<double>(SvmReference.Numbers(data.GetProperty("y"))),
            SvmReference.Rows(data.GetProperty("query")), new Vector<double>(SvmReference.Numbers(data.GetProperty("weights"))));
    }

    public static IEnumerable<object[]> Cases()
        => Enumerable.Range(0, File.Value.GetProperty("cases").GetArrayLength()).Select(index => new object[] { index });

    [Theory]
    [MemberData(nameof(Cases))]
    public void WeightsDecisionsAndLabels_AreThoseOfTheReference(int index)
    {
        var entry = File.Value.GetProperty("cases")[index];
        string name = entry.GetProperty("data").GetString() ?? string.Empty;
        var (x, y, query, weights) = Data(name);
        bool together = entry.GetProperty("together").GetBoolean();
        var options = new LinearSupportVectorClassifierOptions<double>
        {
            C = entry.GetProperty("c").GetDouble(),
            Loss = entry.GetProperty("hinge").GetBoolean() ? LinearSvmLoss.Hinge : LinearSvmLoss.SquaredHinge,
            L1Ratio = entry.GetProperty("l1Ratio").GetDouble(),
            MultiClass = together ? LinearSvmMultiClass.CrammerSinger : LinearSvmMultiClass.OneVsRest,
            UseIntercept = entry.GetProperty("intercept").GetBoolean(),
            InterceptScaling = entry.GetProperty("scaling").GetDouble(),
            Tolerance = 1e-6,
            MaxIterations = together ? 100_000 : 1000,
        };
        string? classWeight = entry.GetProperty("classWeight").GetString();
        if (classWeight == "balanced") options.ClassWeightMode = ClassWeightMode.Balanced;
        if (classWeight == "custom")
        {
            options.ClassWeightMode = ClassWeightMode.Custom;
            options.ClassWeights = File.Value.GetProperty("classWeights").GetProperty(name).EnumerateArray()
                .ToDictionary(pair => pair[0].GetDouble(), pair => pair[1].GetDouble());
        }

        var model = new LinearSupportVectorClassifier<double>(options);
        if (entry.GetProperty("weighted").GetBoolean()) model.Train(x, y, weights);
        else model.Train(x, y);

        Assert.True(model.Converged, model.StopMessage);
        var coefficients = SvmReference.Rows(entry.GetProperty("coefficients"));
        double[] intercepts = SvmReference.Numbers(entry.GetProperty("intercepts"));
        double[] expected = Enumerable.Range(0, coefficients.Rows).SelectMany(i => coefficients.GetRow(i).ToArray()).Concat(intercepts).ToArray();
        double[] actual = model.GetParameters().ToArray();
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
        {
            Assert.True(Math.Abs(expected[i] - actual[i]) <= 2e-6, $"Parameter {i}: expected {expected[i]:R}, got {actual[i]:R}.");
            if (options.L1Ratio > 0.0 && expected[i] == 0.0) Assert.Equal(0.0, actual[i]);
        }

        SvmReference.Close(SvmReference.Rows(entry.GetProperty("decision")), model.DecisionFunction(query), 2e-5);
        Assert.Equal(SvmReference.Numbers(entry.GetProperty("labels")), model.Predict(query).ToArray());
    }

    [Theory]
    [InlineData(LinearSvmLoss.SquaredHinge)]
    [InlineData(LinearSvmLoss.Hinge)]
    public void AtTheDefaultTolerance_TheWeightsAreAsCloseAsPromised(LinearSvmLoss loss)
    {
        var (x, y, _, _) = Data("three");
        double[] Weights(double tolerance)
        {
            var model = new LinearSupportVectorClassifier<double>(
                new LinearSupportVectorClassifierOptions<double> { Loss = loss, Tolerance = tolerance });
            model.Train(x, y);
            Assert.True(model.Converged);
            return model.GetParameters().ToArray();
        }

        // Objective / 2 of a machine is at least the squared distance over the squared tolerance; each stays below 60.
        double distance = Math.Sqrt(Weights(1e-4).Zip(Weights(1e-6), (a, b) => (a - b) * (a - b)).Sum());
        Assert.True(distance <= 1e-4 * Math.Sqrt(2.0 * 3.0 * 60.0), $"The weights are {distance:R} from the best ones.");
    }

    [Fact]
    public void ALoadedOrClonedModel_PredictsTheSame()
    {
        var (x, y, query, _) = Data("three");
        var model = new LinearSupportVectorClassifier<double>(new LinearSupportVectorClassifierOptions<double> { C = 0.3, L1Ratio = 0.5 });
        model.Train(x, y);
        var loaded = new LinearSupportVectorClassifier<double>();
        loaded.Deserialize(model.Serialize());
        foreach (var copy in new[] { loaded, (LinearSupportVectorClassifier<double>)model.Clone() })
        {
            SvmReference.Close(model.DecisionFunction(query), copy.DecisionFunction(query), 0.0);
            Assert.Equal(model.Predict(query).ToArray(), copy.Predict(query).ToArray());
        }
    }

    [Fact]
    public void TheBuilder_TrainsSavesAndLoadsTheSameModel()
    {
        var (x, y, query, weights) = Data("three");
        var direct = new LinearSupportVectorClassifier<double>(new LinearSupportVectorClassifierOptions<double> { Tolerance = 1e-6 });
        // Fit the direct model on the builder's default training rows, with the same weights in the same order.
        var (train, _, _) = DataSplitter.SplitRows(x.Rows, 0.7, 0.15, shuffle: true, randomSeed: 42, embargo: 0);
        direct.Train(x.GetRows(train), y.GetElements(train), weights.GetElements(train));

        var data = new RowData { SampleWeights = weights };
        var result = new AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigureModel(new LinearSupportVectorClassifier<double>(new LinearSupportVectorClassifierOptions<double> { Tolerance = 1e-6 }))
            .Build(x, y, data);
        var restored = new AiModelResult<double, Matrix<double>, Vector<double>>();
        restored.Deserialize(result.Serialize());
        Assert.Equal(direct.Predict(query).ToArray(), result.Predict(query).ToArray());
        Assert.Equal(direct.Predict(query).ToArray(), restored.Predict(query).ToArray());
    }

    [Fact]
    public void AFileOf0236_StillPredictsTheSame()
    {
        var (file, query, labels, decision) = SvmReference.Old("LinearSupportVectorClassifier");
        var model = new LinearSupportVectorClassifier<double>();
        model.Deserialize(file);
        Assert.Equal(labels, model.Predict(query).ToArray());
        SvmReference.Close(
            new Vector<double>(decision).AsTensor().Reshape(decision.Length, 1).ToMatrix(), model.DecisionFunction(query), 1e-12);
        Assert.Null(model.Converged);
    }

    [Fact]
    public void AThreeClassFileOf0236_IsRefused_BecauseItHoldsOneMachine()
        => Assert.Contains("the predictions of that model were wrong as well", Assert.Throws<InvalidDataException>(
            () => new LinearSupportVectorClassifier<double>().Deserialize(SvmReference.Old("LinearThreeClasses").File)).Message);

    [Fact]
    public void AThreeClassFileInTheLayoutOf0238_Loads()
    {
        // Two features and three classes: the weights of the first feature come first.
        var labels = new Vector<double>(new[] { 1.0, 2.0, 7.0 });
        var state = new AiDotNet.Models.ModelStateRegistry<double>();
        state.Declare("ClassifierBase.ClassLabels", () => labels, _ => { });
        state.DeclareInt32("ClassifierBase.NumClasses", () => 3, _ => { });
        state.DeclareInt32("ClassifierBase.NumFeatures", () => 2, _ => { });
        state.Declare("LinearSupportVectorClassifier._weights", () => new Vector<double>(new[] { 1.0, 2.0, 3.0, 4.0, 5.0, 6.0 }), _ => { });
        state.DeclareScalar("LinearSupportVectorClassifier._bias", () => 0.0, _ => { });
        state.Declare("SVMBase._intercept", () => new Vector<double>(new[] { 0.1, 0.2, -9.0 }), _ => { });
        var model = new LinearSupportVectorClassifier<double>();
        model.Deserialize(AiDotNet.Models.ModelStateEnvelope.Append(state, SvmReference.Header(labels, 2)));

        var query = new Matrix<double>(new[,] { { 1.0, 0.0 }, { 0.0, 1.0 } });
        SvmReference.Close(new Matrix<double>(new[,] { { 1.1, 2.2, -6.0 }, { 4.1, 5.2, -3.0 } }), model.DecisionFunction(query), 1e-12);
        Assert.Equal(new[] { 2.0, 2.0 }, model.Predict(query).ToArray());
    }

    [Fact]
    public void TheReport_CountsRoundsAndTellsWhyTrainingStopped()
    {
        var (x, y, _, _) = Data("three");
        var seen = new List<TrainingProgress<double>>();
        var model = new LinearSupportVectorClassifier<double>(new LinearSupportVectorClassifierOptions<double> { Loss = LinearSvmLoss.Hinge })
        {
            TrainingEpochCallback = progress =>
            {
                seen.Add(progress);
                return true;
            },
        };
        model.Train(x, y);
        Assert.Equal(SolverStopReason.Converged, model.StopReason);
        Assert.Equal(model.IterationCount, model.ObjectiveHistory?.Length);
        Assert.Equal(model.ObjectiveHistory?.ToArray(), seen.Select(progress => progress.Loss).ToArray());

        var limited = new LinearSupportVectorClassifier<double>(
            new LinearSupportVectorClassifierOptions<double> { Loss = LinearSvmLoss.Hinge, MaxIterations = 2 });
        limited.Train(x, y);
        Assert.Equal(SolverStopReason.IterationLimit, limited.StopReason);
        Assert.False(limited.Converged);
        Assert.Contains("MaxIterations", limited.StopMessage);

        var stopped = new LinearSupportVectorClassifier<double> { TrainingEpochCallback = progress => progress.Epoch < 2 };
        stopped.Train(x, y);
        Assert.Equal(SolverStopReason.StoppedByCallback, stopped.StopReason);
        Assert.Equal(2, stopped.IterationCount);

        // The other classes got one step each, so all three can still be predicted.
        Assert.Equal(3, stopped.Predict(x).ToArray().Distinct().Count());
    }

    [Fact]
    public void CrammerSinger_RepeatsWithItsSeed_AndRecordsTheOneItUsed()
    {
        var (x, y, query, _) = Data("three");
        var options = new LinearSupportVectorClassifierOptions<double> { MultiClass = LinearSvmMultiClass.CrammerSinger };
        var model = new LinearSupportVectorClassifier<double>(options);
        string before = SvmReference.OptionValues(options);
        Assert.Null(model.UsedSeed);
        model.Train(x, y);
        int? first = model.UsedSeed;
        Assert.NotNull(first);
        var again = new LinearSupportVectorClassifier<double>(
            new LinearSupportVectorClassifierOptions<double> { MultiClass = LinearSvmMultiClass.CrammerSinger, Seed = first });
        again.Train(x, y);
        Assert.Equal(first, again.UsedSeed);
        SvmReference.Close(model.DecisionFunction(query), again.DecisionFunction(query), 0.0);
        var loaded = new LinearSupportVectorClassifier<double>();
        loaded.Deserialize(model.Serialize());
        Assert.Equal(first, loaded.UsedSeed);

        model.Train(x, y);
        Assert.NotNull(model.UsedSeed);
        Assert.NotEqual(first, model.UsedSeed);
        Assert.Equal(before, SvmReference.OptionValues(options));

        // One machine per class draws nothing.
        options.MultiClass = LinearSvmMultiClass.OneVsRest;
        model.Train(x, y);
        Assert.Null(model.UsedSeed);
    }

    [Fact]
    public void ItDoesNotClaimProbabilities()
        => Assert.False(typeof(IProbabilisticClassifier<double>).IsAssignableFrom(typeof(LinearSupportVectorClassifier<double>)));

    public static IEnumerable<object[]> CalibratedCases()
        => Enumerable.Range(0, File.Value.GetProperty("calibrated").GetArrayLength()).Select(index => new object[] { index });

    [Theory]
    [MemberData(nameof(CalibratedCases))]
    public void Calibrated_ItGivesTheProbabilitiesOfTheReference(int index)
    {
        var entry = File.Value.GetProperty("calibrated")[index];
        var (x, y, query, weights) = Data(entry.GetProperty("data").GetString() ?? string.Empty);
        bool ensemble = entry.GetProperty("ensemble").GetBoolean();
        IClassifier<double> inner = entry.GetProperty("base").GetString() == "linear"
            ? new LinearSupportVectorClassifier<double>(new LinearSupportVectorClassifierOptions<double> { Tolerance = 1e-6 })
            : new SupportVectorClassifier<double>(new SVMOptions<double> { Tolerance = 1e-9 });
        var model = new CalibratedClassifier<double>(inner, new CalibratedClassifierOptions<double>
        {
            CalibrationMethod = entry.GetProperty("method").GetString() == "sigmoid"
                ? ProbabilityCalibrationMethod.PlattScaling : ProbabilityCalibrationMethod.IsotonicRegression,
            CrossValidationFolds = 5,
            Seed = 7,
            Ensemble = ensemble ? CalibrationEnsemble.On : CalibrationEnsemble.Off,
        });
        if (entry.GetProperty("weighted").GetBoolean()) model.Train(x, y, weights);
        else model.Train(x, y);
        Assert.Equal(ensemble, model.GetModelMetadata().AdditionalInfo["Ensemble"]);

        var probabilities = model.PredictProbabilities(query);
        SvmReference.Close(SvmReference.Rows(entry.GetProperty("probabilities")), probabilities, 1e-5);
        var loaded = new CalibratedClassifier<double>(entry.GetProperty("base").GetString() == "linear"
            ? new LinearSupportVectorClassifier<double>() : new SupportVectorClassifier<double>());
        loaded.Deserialize(model.Serialize());
        SvmReference.Close(probabilities, loaded.PredictProbabilities(query), 0.0);
        SvmReference.Close(probabilities, ((CalibratedClassifier<double>)model.Clone()).PredictProbabilities(query), 0.0);
    }

    [Theory]
    [InlineData(ProbabilityCalibrationMethod.IsotonicRegression, 5, true)]
    [InlineData(ProbabilityCalibrationMethod.PlattScaling, 5, false)]
    [InlineData(ProbabilityCalibrationMethod.BetaCalibration, 5, false)]
    [InlineData(ProbabilityCalibrationMethod.TemperatureScaling, 5, false)]
    [InlineData(ProbabilityCalibrationMethod.IsotonicRegression, 1, false)]
    [InlineData(ProbabilityCalibrationMethod.IsotonicRegression, 25, false)]
    public void Automatic_KeepsAModelPerFold_OnlyForIsotonicRegressionWithEnoughRows(
        ProbabilityCalibrationMethod method, int folds, bool expected)
    {
        // Each of the three classes has 30 rows here, or 20 when only 60 rows are used.
        var (x, y, _, _) = Data("three");
        int[] rows = Enumerable.Range(0, 3).SelectMany(
            c => Enumerable.Range(0, y.Length).Where(i => y[i] == new[] { 1.0, 2.0, 7.0 }[c]).Take(20)).ToArray();
        var options = new CalibratedClassifierOptions<double> { CalibrationMethod = method, CrossValidationFolds = folds, Seed = 3 };
        Assert.Equal(CalibrationEnsemble.Automatic, options.Ensemble);
        var model = new CalibratedClassifier<double>(new LinearSupportVectorClassifier<double>(), options);
        using var written = new StringWriter();
        using var listener = new System.Diagnostics.TextWriterTraceListener(written);
        System.Diagnostics.Trace.Listeners.Add(listener);
        try
        {
            model.Train(x.GetRows(rows), new Vector<double>(Array.ConvertAll(rows, row => y[row])));
        }
        finally
        {
            System.Diagnostics.Trace.Listeners.Remove(listener);
        }

        listener.Flush();
        if (folds == 25) Assert.Contains("Ensemble is off, because class 1 has 20 rows, fewer than the 25 folds", written.ToString());
        Assert.Equal(expected, model.GetModelMetadata().AdditionalInfo["Ensemble"]);
    }

    [Fact]
    public void Ensemble_ForcedOn_IsRefusedWhereItCannotWork()
    {
        var (x, y, _, _) = Data("two");
        CalibratedClassifier<double> New(int folds) => new(
            new LinearSupportVectorClassifier<double>(),
            new CalibratedClassifierOptions<double> { Ensemble = CalibrationEnsemble.On, CrossValidationFolds = folds });
        Assert.Throws<InvalidOperationException>(() => New(1).Train(x, y));
        Assert.Contains("CrossValidationFolds", Assert.Throws<ArgumentException>(() => New(40).Train(x, y)).Message);
    }

    [Fact]
    public void Calibration_RecordsTheSeedOfItsFolds()
    {
        var (x, y, query, _) = Data("three");
        var options = new CalibratedClassifierOptions<double> { Ensemble = CalibrationEnsemble.On };
        var model = new CalibratedClassifier<double>(new LinearSupportVectorClassifier<double>(), options);
        string before = SvmReference.OptionValues(options);
        Assert.Null(model.UsedSeed);
        model.Train(x, y);
        int? first = model.UsedSeed;
        Assert.NotNull(first);
        var again = new CalibratedClassifier<double>(
            new LinearSupportVectorClassifier<double>(),
            new CalibratedClassifierOptions<double> { Ensemble = CalibrationEnsemble.On, Seed = first });
        again.Train(x, y);
        Assert.Equal(first, again.UsedSeed);
        SvmReference.Close(model.PredictProbabilities(query), again.PredictProbabilities(query), 0.0);
        Assert.Equal(first, ((CalibratedClassifier<double>)model.Clone()).UsedSeed);

        model.Train(x, y);
        Assert.NotNull(model.UsedSeed);
        Assert.NotEqual(first, model.UsedSeed);
        Assert.Equal(before, SvmReference.OptionValues(options));
    }

    [Theory]
    [InlineData("Gaussian", "PlattScaling")]
    [InlineData("Gaussian", "IsotonicRegression")]
    [InlineData("Svc", "PlattScaling")]
    [InlineData("Svc", "IsotonicRegression")]
    [InlineData("Linear", "PlattScaling")]
    [InlineData("Linear", "IsotonicRegression")]
    public void ACalibratedFileOf0236_StillGivesTheSameProbabilities(string inner, string method)
    {
        using var document = JsonDocument.Parse(System.IO.File.ReadAllText(RegressionReferenceFixtures.ResolvePath(
            Path.Combine("ModelFamilyTests", "Classification", "ReferenceData", "svm-0.236.1.json"))));
        var entry = document.RootElement.GetProperty($"Calibrated{inner}2{method}");
        IClassifier<double> classifier = inner switch
        {
            "Svc" => new SupportVectorClassifier<double>(),
            "Linear" => new LinearSupportVectorClassifier<double>(),
            _ => new GaussianNaiveBayes<double>(),
        };
        var model = new CalibratedClassifier<double>(classifier);

        // Trained before, so that nothing of that training may be left after loading.
        var (x, y, _, _) = Data("two");
        model.Train(x, y);
        model.Deserialize(Convert.FromBase64String(entry.GetProperty("file").GetString() ?? string.Empty));
        SvmReference.Close(
            SvmReference.Rows(entry.GetProperty("probabilities")),
            model.PredictProbabilities(SvmReference.Rows(document.RootElement.GetProperty("query"))), 1e-9);
    }

    public static IEnumerable<object[]> BadOptions() => new Action<LinearSupportVectorClassifierOptions<double>>[]
    {
        o => o.C = 0.0, o => o.C = double.NaN, o => o.Loss = (LinearSvmLoss)9, o => o.L1Ratio = 1.1, o => o.L1Ratio = -0.1,
        o => o.MultiClass = (LinearSvmMultiClass)9, o => o.Tolerance = 0.0, o => o.MaxIterations = 0, o => o.InterceptScaling = 0.0,
        o => o.DecisionThreshold = 0.4,
        o =>
        {
            o.MultiClass = LinearSvmMultiClass.CrammerSinger;
            o.L1Ratio = 0.5;
        },
    }.Select(change => new object[] { change });

    [Theory]
    [MemberData(nameof(BadOptions))]
    public void UnusableOptions_AreRefused(Action<LinearSupportVectorClassifierOptions<double>> change)
    {
        var options = new LinearSupportVectorClassifierOptions<double>();
        change(options);
        var (x, y, _, _) = Data("two");
        Assert.Throws<InvalidOperationException>(() => new LinearSupportVectorClassifier<double>(options).Train(x, y));
    }

    [Theory]
    [InlineData(false, true)]
    [InlineData(true, false)]
    [InlineData(true, true)]
    public void CallbackChangesDoNotAffectTheFittedIntercept(bool initial, bool replacement)
    {
        var x = new Matrix<double>(new[,] { { 0.0 }, { 1.0 }, { 2.0 }, { 3.0 } });
        var y = new Vector<double>(new[] { 0.0, 0.0, 1.0, 1.0 });
        var options = new LinearSupportVectorClassifierOptions<double> { UseIntercept = initial, InterceptScaling = 2 };
        var expected = new LinearSupportVectorClassifier<double>(new LinearSupportVectorClassifierOptions<double>(options));
        expected.Train(x, y);
        var model = new LinearSupportVectorClassifier<double>(options)
        {
            TrainingEpochCallback = _ =>
            {
                options.UseIntercept = replacement;
                options.InterceptScaling = 10;
                return true;
            },
        };

        model.Train(x, y);
        Assert.Equal(10.0, options.InterceptScaling);
        SvmReference.Close(expected.DecisionFunction(x), model.DecisionFunction(x), 1e-12);
    }

    [Fact]
    public void DecisionOverflowFromFiniteFeaturesIsANumericalFailure()
    {
        var model = new LinearSupportVectorClassifier<double>(
            new LinearSupportVectorClassifierOptions<double> { C = 100, UseIntercept = false });
        model.Train(new Matrix<double>(new[,] { { -0.1 }, { 0.1 } }), new Vector<double>(new[] { 0.0, 1.0 }));
        var large = new Matrix<double>(new[,] { { 1e308 } });
        Assert.Throws<ArithmeticException>(() => model.DecisionFunction(large));
        Assert.Throws<ArithmeticException>(() => model.Predict(large));
        var invalid = new Matrix<double>(new[,] { { double.PositiveInfinity } });
        Assert.Throws<ArgumentException>(() => model.DecisionFunction(invalid));
    }

    [Fact]
    public void UnusableData_IsRefused()
    {
        var (x, y, query, _) = Data("two");
        var model = new LinearSupportVectorClassifier<double>();
        Assert.Throws<InvalidOperationException>(() => model.Predict(query));
        Assert.Throws<ArgumentException>(() => model.Train(x, new Vector<double>(x.Rows)));
        Assert.Throws<ArgumentException>(() => model.Train(x, y, new Vector<double>(x.Rows)));
        model.Train(x, y);
        Assert.Throws<ArgumentException>(() => model.Predict(new Matrix<double>(1, x.Columns + 1)));
        var bad = x.Clone();
        bad[0, 0] = double.NaN;
        Assert.Throws<ArgumentException>(() => model.Train(bad, y));
    }

    [Theory]
    [InlineData(3, double.NaN)]
    [InlineData(3, double.PositiveInfinity)]
    [InlineData(5000, double.NaN)]
    [InlineData(5000, double.NegativeInfinity)]
    public void ABadValue_IsRefusedInPrediction_EvenWhereTheWeightIsZero(int rows, double value)
    {
        var (x, y, _, _) = Data("two");
        var model = new LinearSupportVectorClassifier<double>(new LinearSupportVectorClassifierOptions<double> { L1Ratio = 1.0, C = 0.001 });
        model.Train(x, y);
        int unused = Array.IndexOf(model.GetParameters().ToArray(), 0.0, 0, x.Columns);
        Assert.True(unused >= 0);
        var input = new Matrix<double>(rows, x.Columns);
        input[rows - 1, unused] = value;
        Assert.Throws<ArgumentException>(() => model.Predict(input));
    }
}
