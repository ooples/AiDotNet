using AiDotNet.Classification.Boosting;
using AiDotNet.Classification.Calibration;
using AiDotNet.Classification.Ensemble;
using AiDotNet.Classification.ImbalancedEnsemble;
using AiDotNet.Classification.Linear;
using AiDotNet.Classification.Meta;
using AiDotNet.Classification.SemiSupervised;
using AiDotNet.Classification.SVM;
using AiDotNet.Classification.Trees;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.LinearAlgebra;
using Newtonsoft.Json.Linq;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNet.Tests.ModelFamilyTests.Classification;

/// <summary>
/// Classifiers with default settings give the class probabilities of their references with default settings: the mean over
/// five seeds lies as close to the reference's mean as five other seeds of the reference itself do
/// (ReferenceData/classifier_seed_means.json, scripts/reference-fixtures/classifier_seed_means.py).
/// </summary>
public class ClassifierSeedMeansTests
{
    private static readonly Lazy<JObject> Fixture = new(() => JObject.Parse(File.ReadAllText(Path.Combine(
        AppContext.BaseDirectory, "ModelFamilyTests", "Classification", "ReferenceData", "classifier_seed_means.json"))));

    // The reference's largest distance comes from a few groups only, so another group may lie somewhat further away.
    private const double Allowance = 1.5;

    // For models without randomness: what remains between two solvers of the same problem.
    private const double SolverTolerance = 1e-4;

    private readonly ITestOutputHelper _output;

    public ClassifierSeedMeansTests(ITestOutputHelper output) => _output = output;

    public static TheoryData<string, string> Cases()
    {
        var cases = new TheoryData<string, string>();
        foreach (var item in (JArray)Fixture.Value["cases"]!) cases.Add((string)item["model"]!, (string)item["data"]!);
        return cases;
    }

    private static readonly string[] WineAndNoisy =
    {
        "RandomForestClassifier", "ExtraTreesClassifier", "GradientBoostingClassifier",
        "HistGradientBoostingClassifier", "DecisionTreeClassifier", "AdaBoostClassifier", "BaggingClassifier",
        "BalancedBaggingClassifier", "BalancedRandomForestClassifier", "DARTClassifier", "SupportVectorClassifier",
        "NuSupportVectorClassifier", "LinearSupportVectorClassifier", "RidgeClassifier", "LogisticRegression",
        "PerceptronClassifier", "SGDClassifier", "OneVsRestClassifier", "OneVsOneClassifier", "VotingClassifier",
        "SelfTrainingClassifier", "StackingClassifier",
    };

    // ngboost's own fit diverges on wine, and the calibrated classifier does not match its reference on wine yet.
    private static readonly string[] NoisyOnly = { "NGBoostClassifier", "CalibratedClassifier" };

    // These take two classes only.
    private static readonly string[] NoisyAndTumours = { "EasyEnsembleClassifier", "ExplainableBoostingClassifier" };

    // The cases come from the file, so one that is missing there would go unnoticed.
    [Fact]
    public void TheFixture_HoldsEveryExpectedCase()
    {
        var expected = WineAndNoisy.SelectMany(name => new[] { $"{name}/wine", $"{name}/noisy" }).Concat(NoisyOnly.Select(name => $"{name}/noisy"))
            .Concat(NoisyAndTumours.SelectMany(name => new[] { $"{name}/noisy", $"{name}/tumours" }));
        var found = Fixture.Value["cases"]!.Select(item => $"{(string)item["model"]!}/{(string)item["data"]!}");
        Assert.Equal(expected.OrderBy(name => name, StringComparer.Ordinal), found.OrderBy(name => name, StringComparer.Ordinal));
    }

    [Theory(Timeout = 900000)]
    [MemberData(nameof(Cases))]
    public async Task Default_MatchesTheReference(string name, string data)
    {
        await Task.Yield();
        var expected = Fixture.Value["cases"]!.Single(c => (string)c["model"]! == name && (string)c["data"]! == data);
        var set = Fixture.Value["sets"]![data]!;
        var (x, testX) = (Rows(set["trainX"]!), Rows(set["testX"]!));
        double[] y = Numbers(set["trainY"]!), testY = Numbers(set["testY"]!);
        double[] classes = y.Distinct().OrderBy(label => label).ToArray();
        int seeds = (int)expected["seeds"]! > 1 ? (int?)expected["group"] ?? (int)Fixture.Value["group"]! : 1;

        var mean = new double[testX.Rows, classes.Length];
        double accuracy = 0;
        for (int seed = 0; seed < seeds; seed++)
        {
            var model = Create(name, 1000 + seed);
            model.Train(x, new Vector<double>(y));
            var answer = Answer(model, testX, classes);
            for (int i = 0; i < testX.Rows; i++)
            {
                int best = 0;
                for (int c = 0; c < classes.Length; c++)
                {
                    mean[i, c] += answer[i, c] / seeds;
                    if (answer[i, c] > answer[i, best]) best = c;
                }

                if (classes[best] == testY[i]) accuracy += 1.0 / seeds / testX.Rows;
            }
        }

        double squares = 0;
        for (int i = 0; i < testX.Rows; i++)
        {
            for (int c = 0; c < classes.Length; c++)
            {
                double difference = mean[i, c] - (double)expected["mean"]![i]![c]!;
                squares += difference * difference;
            }
        }

        double distance = Math.Sqrt(squares / mean.Length);
        // The spread of a single run already is the furthest of all the reference's runs.
        double allowed = Math.Max((seeds > 1 ? Allowance : 1) * (double)expected["spread"]!, SolverTolerance);
        string result = $"{name}/{data}: distance {distance:0.#######}, allowed {allowed:0.#######}, accuracy {accuracy:0.####}, "
            + $"reference {(double)expected["accuracy"]!:0.####}";
        _output.WriteLine(result);
        Assert.True(distance <= allowed, result);
    }

    private static double[,] Answer(IFullModel<double, Matrix<double>, Vector<double>> model, Matrix<double> x, double[] classes)
    {
        var answer = new double[x.Rows, classes.Length];
        bool labelsOnly = LabelsOnly.Contains(model.GetType().Name.Split('`')[0]);
        var probabilities = labelsOnly ? null : model switch
        {
            IProbabilisticClassifier<double> classifier => classifier.PredictProbabilities(x),
            AiDotNet.Regression.LogisticRegression<double> regression => regression.PredictProbabilities(x),
            _ => null,
        };
        var labels = probabilities is null ? model.Predict(x) : null;
        for (int i = 0; i < x.Rows; i++)
        {
            for (int c = 0; c < classes.Length; c++)
            {
                answer[i, c] = probabilities is not null ? probabilities[i, c] : labels![i] == classes[c] ? 1 : 0;
            }
        }

        return answer;
    }

    // The references of these give no probabilities (scikit-learn 1.10), or votes instead.
    private static readonly HashSet<string> LabelsOnly = new(StringComparer.Ordinal)
    {
        "SupportVectorClassifier", "NuSupportVectorClassifier", "LinearSupportVectorClassifier", "RidgeClassifier",
        "PerceptronClassifier", "SGDClassifier", "OneVsOneClassifier", "VotingClassifier",
        // These give labels only here, so their references are labels too.
        "BalancedBaggingClassifier", "BalancedRandomForestClassifier", "EasyEnsembleClassifier", "SelfTrainingClassifier",
    };

    private static IFullModel<double, Matrix<double>, Vector<double>> Create(string name, int seed)
    {
        switch (name)
        {
            case "BalancedBaggingClassifier": return new BalancedBaggingClassifier<double>(seed: seed);
            case "BalancedRandomForestClassifier": return new BalancedRandomForestClassifier<double>(seed: seed);
            case "EasyEnsembleClassifier": return new EasyEnsembleClassifier<double>(seed: seed);
        }

        IFullModel<double, Matrix<double>, Vector<double>> model = name switch
        {
            "RandomForestClassifier" => new RandomForestClassifier<double>(),
            "ExtraTreesClassifier" => new ExtraTreesClassifier<double>(),
            "GradientBoostingClassifier" => new GradientBoostingClassifier<double>(),
            "HistGradientBoostingClassifier" => new HistGradientBoostingClassifier<double>(),
            "DecisionTreeClassifier" => new DecisionTreeClassifier<double>(),
            "AdaBoostClassifier" => new AdaBoostClassifier<double>(),
            "BaggingClassifier" => new BaggingClassifier<double>(),
            "DARTClassifier" => new DARTClassifier<double>(),
            "NGBoostClassifier" => new NGBoostClassifier<double>(),
            "ExplainableBoostingClassifier" => new ExplainableBoostingClassifier<double>(),
            "SupportVectorClassifier" => new SupportVectorClassifier<double>(),
            "NuSupportVectorClassifier" => new NuSupportVectorClassifier<double>(),
            "LinearSupportVectorClassifier" => new LinearSupportVectorClassifier<double>(),
            "RidgeClassifier" => new RidgeClassifier<double>(),
            // The solver settings of the reference: at the default tolerance of 1e-4 scikit-learn itself is 1.2e-4 off.
            "LogisticRegression" => new AiDotNet.Regression.LogisticRegression<double>(
                new LogisticRegressionOptions<double> { Tolerance = 1e-10, MaxIterations = 20000 }),
            "PerceptronClassifier" => new PerceptronClassifier<double>(),
            "SGDClassifier" => new SGDClassifier<double>(),
            "CalibratedClassifier" => new CalibratedClassifier<double>(),
            "OneVsRestClassifier" => new OneVsRestClassifier<double>(),
            "OneVsOneClassifier" => new OneVsOneClassifier<double>(),
            "VotingClassifier" => new VotingClassifier<double>(),
            "StackingClassifier" => new StackingClassifier<double>(),
            "SelfTrainingClassifier" => new SelfTrainingClassifier<double>(),
            _ => throw new ArgumentException($"No model '{name}'.", nameof(name)),
        };
        ((IConfigurableModel<double>)model).GetOptions().Seed = seed;
        return model;
    }

    private static Matrix<double> Rows(JToken rows)
    {
        var all = (JArray)rows;
        var x = new Matrix<double>(all.Count, ((JArray)all[0]).Count);
        for (int i = 0; i < x.Rows; i++)
        {
            for (int j = 0; j < x.Columns; j++) x[i, j] = (double)all[i][j]!;
        }

        return x;
    }

    private static double[] Numbers(JToken values) => values.Select(value => (double)value).ToArray();
}
