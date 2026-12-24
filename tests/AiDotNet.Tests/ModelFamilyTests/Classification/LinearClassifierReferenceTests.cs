using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Text.Json;
using AiDotNet.Classification.Linear;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Models.Results;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;
using Xunit;

namespace AiDotNet.Tests.ModelFamilyTests.Classification;

/// <summary>
/// SGD, the perceptron, the passive-aggressive models and ridge classification against scikit-learn's.
/// scripts/reference-fixtures/linear_classifiers.py writes the answers.
/// </summary>
public class LinearClassifierReferenceTests
{
    private static readonly Lazy<JsonElement> File = new(() =>
    {
        using var document = JsonDocument.Parse(System.IO.File.ReadAllText(RegressionReferenceFixtures.ResolvePath(
            Path.Combine("ModelFamilyTests", "Classification", "ReferenceData", "linear_classifiers.json"))));
        return document.RootElement.Clone();
    });

    private static (Matrix<double> X, Vector<double> Y, Vector<double> Weights) Data(string name)
    {
        var data = File.Value.GetProperty("datasets").GetProperty(name);
        return (SvmReference.Rows(data.GetProperty("x")), new Vector<double>(SvmReference.Numbers(data.GetProperty("y"))),
            new Vector<double>(SvmReference.Numbers(data.GetProperty("weights"))));
    }

    private static readonly string[] Models = { "sgd", "perceptron", "passiveAggressive", "ridge" };

    private static LinearClassifierOptions<double> NewOptions(string model) => model switch
    {
        "sgd" => new SGDClassifierOptions<double>(),
        "perceptron" => new PerceptronOptions<double>(),
        "passiveAggressive" => new PassiveAggressiveOptions<double>(),
        _ => new RidgeClassifierOptions<double>(),
    };

    private static LinearClassifierBase<double> Create(LinearClassifierOptions<double> options) => options switch
    {
        SGDClassifierOptions<double> sgd => new SGDClassifier<double>(sgd),
        PerceptronOptions<double> perceptron => new PerceptronClassifier<double>(perceptron),
        PassiveAggressiveOptions<double> passive => new PassiveAggressiveClassifier<double>(passive),
        RidgeClassifierOptions<double> ridge => new RidgeClassifier<double>(ridge),
        _ => throw new ArgumentOutOfRangeException(nameof(options)),
    };

    private static void Set(object options, string name, object? value)
    {
        var property = options.GetType().GetProperty(name) ?? throw new InvalidOperationException($"No option {name}.");
        property.SetValue(options, value);
    }

    // The weights of every machine and its intercept, read through the decision values of the unit rows.
    private static (double[][] Weights, double[] Intercepts) Machines(LinearClassifierBase<double> model, int columns)
    {
        var probe = new Matrix<double>(columns + 1, columns);
        for (int j = 0; j < columns; j++) probe[j + 1, j] = 1.0;
        var values = model.NumClasses == 2
            ? new[] { model.DecisionFunctionBatch(probe).ToArray() }
            : Enumerable.Range(0, model.NumClasses).Select(c => model.ClassDecisionFunction(probe).GetColumn(c).ToArray()).ToArray();
        return (values.Select(v => v.Skip(1).Select(value => value - v[0]).ToArray()).ToArray(), values.Select(v => v[0]).ToArray());
    }

    public static IEnumerable<object[]> Cases()
        => Enumerable.Range(0, File.Value.GetProperty("cases").GetArrayLength()).Select(index => new object[] { index });

    [Theory]
    [MemberData(nameof(Cases))]
    public void Weights_AreThoseOfScikitLearn(int index)
    {
        var entry = File.Value.GetProperty("cases")[index];
        string model = entry.GetProperty("model").GetString() ?? string.Empty, data = entry.GetProperty("data").GetString() ?? string.Empty;
        var (x, y, weights) = Data(data);
        var options = NewOptions(model);
        if (options is StochasticLinearClassifierOptions<double> byRow) byRow.Shuffle = false;
        foreach (var option in entry.GetProperty("options").EnumerateObject())
        {
            var type = (options.GetType().GetProperty(option.Name) ?? throw new InvalidOperationException(option.Name)).PropertyType;
            type = Nullable.GetUnderlyingType(type) ?? type;
            Set(options, option.Name, type.IsEnum ? Enum.Parse(type, option.Value.GetString() ?? string.Empty)
                : type == typeof(bool) ? option.Value.GetBoolean()
                : type == typeof(int) ? option.Value.GetInt32() : option.Value.GetDouble());
        }

        string? classWeight = entry.GetProperty("classWeight").GetString();
        if (classWeight == "balanced") options.ClassWeightMode = ClassWeightMode.Balanced;
        if (classWeight == "custom")
        {
            options.ClassWeightMode = ClassWeightMode.Custom;
            options.ClassWeights = File.Value.GetProperty("classWeights").GetProperty(data).EnumerateArray()
                .ToDictionary(pair => pair[0].GetDouble(), pair => pair[1].GetDouble());
        }

        var classifier = Create(options);
        if (entry.GetProperty("weighted").GetBoolean()) classifier.Train(x, y, weights);
        else classifier.Train(x, y);

        var (actual, intercepts) = Machines(classifier, x.Columns);
        double[][] expected = entry.GetProperty("weights").EnumerateArray().Select(SvmReference.Numbers).ToArray();
        double[] expectedIntercepts = SvmReference.Numbers(entry.GetProperty("intercepts"));
        Assert.Equal(expected.Length, actual.Length);
        // scikit-learn's solver for positive weights only gets this close.
        double tolerance = options is RidgeClassifierOptions<double> { Positive: true } ? 1e-5 : 1e-8;
        for (int m = 0; m < expected.Length; m++)
        {
            for (int j = 0; j < expected[m].Length; j++) Assert.InRange(actual[m][j] - expected[m][j], -tolerance, tolerance);
            Assert.InRange(intercepts[m] - expectedIntercepts[m], -tolerance, tolerance);
        }

        if (entry.GetProperty("iterations").ValueKind == JsonValueKind.Number)
        {
            Assert.Equal(entry.GetProperty("iterations").GetInt32(), classifier.IterationCount);
        }
    }

    [Theory]
    [InlineData(20, 200)]
    [InlineData(200, 20)]
    public void EverySolverOfRidge_GivesTheSameWeights(int rows, int columns)
    {
        var random = new Random(3);
        var x = new Matrix<double>(rows, columns);
        var y = new Vector<double>(rows);
        for (int i = 0; i < rows; i++)
        {
            for (int j = 0; j < columns; j++) x[i, j] = random.NextDouble();
            y[i] = i % 3;
        }

        double[]? first = null;
        foreach (var solver in new[] { RidgeClassifierSolver.Auto, RidgeClassifierSolver.Cholesky, RidgeClassifierSolver.Svd, RidgeClassifierSolver.ConjugateGradient })
        {
            var model = new RidgeClassifier<double>(new RidgeClassifierOptions<double>
            {
                Solver = solver, Tolerance = solver == RidgeClassifierSolver.ConjugateGradient ? 1e-13 : null,
            });
            model.Train(x, y);
            double[] weights = model.GetParameters().ToArray();
            first ??= weights;
            for (int i = 0; i < weights.Length; i++) Assert.InRange(weights[i] - first[i], -1e-8, 1e-8);
            Assert.Equal(solver == RidgeClassifierSolver.ConjugateGradient ? true : null, model.Converged);
            Assert.Equal(solver == RidgeClassifierSolver.ConjugateGradient, model.IterationCount is not null);
        }
    }

    [Fact]
    public void RidgeWithoutPenalty_OnEqualColumns_SharesTheWeight()
    {
        var x = new Matrix<double>(6, 2);
        var y = new Vector<double>(6);
        for (int i = 0; i < 6; i++) (x[i, 0], x[i, 1], y[i]) = (i, i, i < 3 ? 0 : 1);
        var model = new RidgeClassifier<double>(new RidgeClassifierOptions<double> { Alpha = 0.0 });
        model.Train(x, y);
        var (weights, _) = Machines(model, 2);
        // Least squares of -1, -1, -1, 1, 1, 1 on 0..5 has slope 18 / 35; the smallest weights split it evenly.
        Assert.Equal(9.0 / 35.0, weights[0][0], 10);
        Assert.Equal(9.0 / 35.0, weights[0][1], 10);
    }

    [Fact]
    public void APassiveAggressiveStep_PutsTheRowOnTheMargin()
    {
        var x = new Matrix<double>(2, 2) { [0, 0] = 1.0, [0, 1] = 2.0, [1, 0] = -3.0, [1, 1] = 0.5 };
        var model = new PassiveAggressiveClassifier<double>(new PassiveAggressiveOptions<double>
        {
            PAType = PassiveAggressiveType.PA, Shuffle = false, MaxIterations = 1,
        });
        model.Train(x, new Vector<double>(new[] { 0.0, 1.0 }));

        // The last row was wrong when it came, so its own step puts it exactly on the margin of its class.
        Assert.Equal(1.0, model.DecisionFunctionBatch(x)[1], 12);
    }

    // For every option a change that has to show, and what has to be set for the option to be in use.
    private static readonly Dictionary<string, (object Value, Action<object>? Prepare)> Changes = new()
    {
        ["FitIntercept"] = (false, null),
        ["ClassWeightMode"] = (ClassWeightMode.Balanced, null),
        ["ClassWeights"] = (new Dictionary<double, double> { [7.0] = 5.0 }, o => Set(o, "ClassWeightMode", ClassWeightMode.Custom)),
        ["MaxIterations"] = (2, null),
        ["Tolerance"] = (0.5, null),
        ["IterationsWithoutImprovement"] = (1, null),
        ["Shuffle"] = (false, null),
        ["Seed"] = (12, null),
        ["EarlyStopping"] = (true, null),
        ["ValidationFraction"] = (0.5, o => Set(o, "EarlyStopping", true)),
        ["LearningRate"] = (0.1, null),
        ["LearningRateSchedule"] = (SGDLearningRateSchedule.Optimal, null),
        ["PowerT"] = (0.1, o => Set(o, "LearningRateSchedule", SGDLearningRateSchedule.InverseScaling)),
        ["Loss"] = (LinearLoss.Log, null),
        ["Penalty"] = (LinearPenalty.L1, null),
        ["Alpha"] = (0.03, o => { if (o is PerceptronOptions<double> p) p.Penalty = LinearPenalty.L2; }),
        ["L1Ratio"] = (0.9, o => Set(o, "Penalty", LinearPenalty.ElasticNet)),
        ["AverageAfterSamples"] = (1, null),
        ["C"] = (0.01, null),
        ["PAType"] = (PassiveAggressiveType.PA_II, null),
        ["Positive"] = (true, null),
    };

    public static IEnumerable<object[]> OptionsOfEveryModel()
        => from model in Models
           from property in NewOptions(model).GetType().GetProperties(BindingFlags.Public | BindingFlags.Instance)
           where property.CanWrite && property.Name is not ("TaskType" or "DecisionThreshold")
           where !(model == "ridge" && property.Name is "Seed" or "Solver")
           select new object[] { model, property.Name };

    /// <summary>
    /// Changing any option changes the weights. Left out: TaskType, which describes the target, DecisionThreshold, which only
    /// prediction reads, the seed of ridge, which has nothing random, and its solver, which has to give the same weights.
    /// </summary>
    [Theory]
    [MemberData(nameof(OptionsOfEveryModel))]
    public void EveryOption_ChangesTheWeights(string model, string option)
    {
        Assert.True(Changes.ContainsKey(option), $"{option} has no test value.");
        var (value, prepare) = Changes[option];
        var (x, y, _) = Data("three");
        double[] Fit(bool change)
        {
            var options = NewOptions(model);
            options.Seed = 11;
            if (options is RidgeClassifierOptions<double> && option is "MaxIterations" or "Tolerance") Set(options, "Solver", RidgeClassifierSolver.ConjugateGradient);
            if (option == "ClassWeights")
            {
                options.ClassWeightMode = ClassWeightMode.Custom;
                options.ClassWeights = new Dictionary<double, double> { [7.0] = 1.0 };
            }

            prepare?.Invoke(options);
            if (change) Set(options, option, value);
            var classifier = Create(options);
            classifier.Train(x, y);
            return classifier.GetParameters().ToArray();
        }

        Assert.Equal(Fit(false), Fit(false));
        Assert.NotEqual(Fit(false), Fit(true));
    }

    public static IEnumerable<object[]> Unusable()
    {
        object[] Case(string model, params (string Name, object Value)[] settings) => new object[] { model, settings };
        yield return Case("sgd", ("LearningRateSchedule", SGDLearningRateSchedule.Optimal), ("LearningRate", 0.1));
        yield return Case("sgd", ("PowerT", 0.3));
        yield return Case("sgd", ("L1Ratio", 0.3));
        yield return Case("sgd", ("Penalty", LinearPenalty.None), ("Alpha", 0.1));
        yield return Case("sgd", ("LearningRateSchedule", SGDLearningRateSchedule.Optimal), ("Alpha", 0.0));
        yield return Case("sgd", ("LearningRate", 0.0));
        yield return Case("sgd", ("AverageAfterSamples", 0));
        yield return Case("sgd", ("ValidationFraction", 0.2));
        yield return Case("sgd", ("EarlyStopping", true), ("ValidationFraction", 1.0));
        yield return Case("sgd", ("MaxIterations", 0));
        yield return Case("sgd", ("Tolerance", double.NaN));
        yield return Case("sgd", ("IterationsWithoutImprovement", 0));
        yield return Case("perceptron", ("Alpha", 0.1));
        yield return Case("perceptron", ("LearningRate", -1.0));
        yield return Case("perceptron", ("Penalty", LinearPenalty.ElasticNet), ("L1Ratio", 1.5));
        yield return Case("passiveAggressive", ("PAType", PassiveAggressiveType.PA), ("C", 1.0));
        yield return Case("passiveAggressive", ("C", 0.0));
        yield return Case("ridge", ("Alpha", -1.0));
        yield return Case("ridge", ("MaxIterations", 10));
        yield return Case("ridge", ("Tolerance", 0.1));
        yield return Case("ridge", ("Positive", true), ("Solver", RidgeClassifierSolver.Svd));
        foreach (string model in Models)
        {
            yield return Case(model, ("ClassWeightMode", ClassWeightMode.Custom));
            yield return Case(model, ("ClassWeights", new Dictionary<double, double> { [1.0] = 2.0 }));
        }
    }

    [Theory]
    [MemberData(nameof(Unusable))]
    public void SettingsThatAreWrongOrWithoutEffect_AreRefused(string model, (string Name, object Value)[] settings)
    {
        var options = NewOptions(model);
        foreach (var (name, value) in settings) Set(options, name, value);
        var (x, y, _) = Data("three");
        Assert.Throws<InvalidOperationException>(() => options.Validate());
        Assert.Throws<InvalidOperationException>(() => Create(options).Train(x, y));
    }

    [Theory]
    [InlineData("sgd")]
    [InlineData("perceptron")]
    [InlineData("passiveAggressive")]
    [InlineData("ridge")]
    public void AClassWeightForALabelThatIsNotThere_IsRefused(string model)
    {
        var (x, y, _) = Data("three");
        var options = NewOptions(model);
        options.ClassWeightMode = ClassWeightMode.Custom;
        options.ClassWeights = new Dictionary<double, double> { [1.0] = 1.0, [2.0] = 1.0, [7.0] = 1.0, [8.0] = 3.0 };
        Assert.Contains("8", Assert.Throws<ArgumentException>(() => Create(options).Train(x, y)).Message);
    }

    [Theory]
    [InlineData("sgd")]
    [InlineData("perceptron")]
    [InlineData("passiveAggressive")]
    [InlineData("ridge")]
    public void ALoadedOrClonedModel_PredictsTheSame_AndKeepsItsReport(string model)
    {
        foreach (string data in new[] { "two", "three" })
        {
            var (x, y, _) = Data(data);
            var trained = Create(NewOptions(model));
            trained.Train(x, y);
            var loaded = Create(NewOptions(model));
            loaded.Deserialize(trained.Serialize());
            foreach (var copy in new[] { loaded, (LinearClassifierBase<double>)trained.Clone() })
            {
                Assert.Equal(trained.Predict(x).ToArray(), copy.Predict(x).ToArray());
                Assert.Equal(trained.PredictProbabilities(x).ToArray(), copy.PredictProbabilities(x).ToArray());
                Assert.Equal(trained.IterationCount, copy.IterationCount);
                Assert.Equal(trained.StopReason, copy.StopReason);
            }
        }
    }

    /// <summary>
    /// linear-0.236.1.json holds files of the published 0.236.1 package and what that version predicted. They still predict the
    /// same, and the options they come back with can be trained again.
    /// </summary>
    [Fact]
    public void FilesOf0236_StillPredictTheSame()
    {
        using var document = JsonDocument.Parse(System.IO.File.ReadAllText(RegressionReferenceFixtures.ResolvePath(
            Path.Combine("ModelFamilyTests", "Classification", "ReferenceData", "linear-0.236.1.json"))));
        int cases = 0;
        foreach (var entry in document.RootElement.GetProperty("cases").EnumerateArray())
        {
            string kind = entry.GetProperty("kind").GetString() ?? string.Empty;
            var model = Create(NewOptions(kind));
            model.Deserialize(Convert.FromBase64String(entry.GetProperty("file").GetString() ?? string.Empty));
            var query = SvmReference.Rows(entry.GetProperty("query"));
            Assert.Equal(SvmReference.Numbers(entry.GetProperty("predictions")), model.Predict(query).ToArray());
            var expected = SvmReference.Rows(entry.GetProperty("probabilities"));
            var actual = model.PredictProbabilities(query);
            for (int i = 0; i < query.Rows; i++)
            {
                for (int c = 0; c < expected.Columns; c++) Assert.Equal(expected[i, c], actual[i, c], 12);
            }

            Assert.Null(model.Converged);
            Assert.Null(model.IterationCount);
            var options = Assert.IsAssignableFrom<LinearClassifierOptions<double>>(model.GetOptions());
            options.Validate();
            if (options is SGDClassifierOptions<double> sgd) Assert.Equal(SGDLearningRateSchedule.Constant, sgd.LearningRateSchedule);
            var (x, y, _) = Data("three");
            model.Train(x, y);
            Assert.Equal(3, model.NumClasses);
            cases++;
        }

        Assert.Equal(12, cases);
    }

    [Theory]
    [InlineData("sgd")]
    [InlineData("perceptron")]
    [InlineData("passiveAggressive")]
    [InlineData("ridge")]
    public void TheBuilder_TrainsSavesAndLoadsTheSameModel(string model)
    {
        var (x, y, _) = Data("three");
        var options = NewOptions(model);
        options.Seed = 5;
        var direct = Create(options);
        direct.Train(x, y);

        var again = NewOptions(model);
        again.Seed = 5;
        var result = new AiModelBuilder<double, Matrix<double>, Vector<double>>().ConfigureModel(Create(again)).Build(x, y);
        double[] labels = result.Predict(x).ToArray();
        Assert.All(labels, label => Assert.Contains(label, new[] { 1.0, 2.0, 7.0 }));

        var loaded = new AiModelResult<double, Matrix<double>, Vector<double>>();
        loaded.Deserialize(result.Serialize());
        Assert.Equal(labels, loaded.Predict(x).ToArray());
        Assert.Equal(direct.ClassLabels?.ToArray(), new[] { 1.0, 2.0, 7.0 });
    }

    [Fact]
    public void TheReport_TellsWhyTrainingStopped()
    {
        var (x, y, _) = Data("three");
        SGDClassifier<double> Train(Action<SGDClassifierOptions<double>> change)
        {
            var options = new SGDClassifierOptions<double> { Seed = 1 };
            change(options);
            var model = new SGDClassifier<double>(options);
            Assert.Null(model.Converged);
            model.Train(x, y);
            return model;
        }

        var done = Train(_ => { });
        Assert.True(done.Converged);
        Assert.Null(done.StopMessage);
        Assert.Equal(done.IterationCount, done.ObjectiveHistory?.Length);

        var limited = Train(options => options.MaxIterations = 2);
        Assert.False(limited.Converged);
        Assert.Equal(SolverStopReason.IterationLimit, limited.StopReason);
        Assert.Contains("MaxIterations", limited.StopMessage);

        // Rows kept back say nothing about the tolerance of the objective.
        var early = Train(options => options.EarlyStopping = true);
        Assert.Null(early.Converged);
        Assert.Equal(SolverStopReason.SolverSpecific, early.StopReason);
    }

    [Theory]
    [InlineData("sgd")]
    [InlineData("perceptron")]
    [InlineData("passiveAggressive")]
    [InlineData("ridge")]
    public void Training_LeavesTheOptionsAlone_SoTheyCanBeSharedAndUsedAgain(string model)
    {
        LinearClassifierOptions<double> Seeded()
        {
            var seeded = NewOptions(model);
            seeded.Seed = 5;
            return seeded;
        }

        var (first, second) = (Data("two"), Data("three"));
        var fresh = Create(Seeded());
        fresh.Train(second.X, second.Y);
        double[] expected = fresh.GetParameters().ToArray();

        var options = Seeded();
        string[] before = Snapshot(options);
        var again = Create(options);
        again.Train(first.X, first.Y);
        again.Train(second.X, second.Y);
        var sharing = Create(options);
        sharing.Train(second.X, second.Y);

        Assert.Equal(expected, again.GetParameters().ToArray());
        Assert.Equal(expected, sharing.GetParameters().ToArray());
        Assert.Equal(before, Snapshot(options));
    }

    [Theory]
    [InlineData("sgd")]
    [InlineData("perceptron")]
    [InlineData("passiveAggressive")]
    public void WithoutASeed_EveryFitDrawsOne_AndTheModelRecordsIt(string model)
    {
        var (x, y, _) = Data("three");
        var options = NewOptions(model);
        Assert.Null(options.Seed);
        string[] before = Snapshot(options);
        var trained = Create(options);
        Assert.Null(trained.UsedSeed);
        trained.Train(x, y);
        int? first = trained.UsedSeed;
        Assert.NotNull(first);

        var seeded = NewOptions(model);
        seeded.Seed = first;
        var again = Create(seeded);
        again.Train(x, y);
        Assert.Equal(first, again.UsedSeed);
        Assert.Equal(trained.GetParameters().ToArray(), again.GetParameters().ToArray());
        var loaded = Create(NewOptions(model));
        loaded.Deserialize(trained.Serialize());
        Assert.Equal(first, loaded.UsedSeed);

        trained.Train(x, y);
        Assert.NotNull(trained.UsedSeed);
        Assert.NotEqual(first, trained.UsedSeed);
        Assert.Equal(before, Snapshot(options));
    }

    [Fact]
    public void Ridge_DrawsNothing()
    {
        var (x, y, _) = Data("three");
        var model = new RidgeClassifier<double>();
        model.Train(x, y);
        Assert.Null(model.UsedSeed);
    }

    // Every option that can be read, as text.
    private static string[] Snapshot(object options)
        => options.GetType().GetProperties().Where(property => property.CanRead && property.GetIndexParameters().Length == 0)
            .Select(property => $"{property.Name}={property.GetValue(options)}").ToArray();
}
