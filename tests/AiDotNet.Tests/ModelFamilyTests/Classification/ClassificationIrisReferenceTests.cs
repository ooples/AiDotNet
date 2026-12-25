using AiDotNet.Classification.Linear;
using AiDotNet.Classification;
using AiDotNet.Classification.Meta;
using AiDotNet.Classification.SemiSupervised;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.LinearAlgebra;
using Newtonsoft.Json.Linq;
using Xunit;

namespace AiDotNet.Tests.ModelFamilyTests.Classification;

/// <summary>
/// The cases of issues #2821, #2830 and #2831 on the split they report (Iris, train_test_split(test_size=0.2,
/// random_state=42, stratify=y)), against scikit-learn's answers in ReferenceData/classification_iris_reference.json
/// (scripts/reference-fixtures/classification_iris.py).
/// </summary>
public class ClassificationIrisReferenceTests
{
    private static readonly Lazy<JObject> Fixture = new(() => JObject.Parse(File.ReadAllText(Path.Combine(
        AppContext.BaseDirectory, "ModelFamilyTests", "Classification", "ReferenceData", "classification_iris_reference.json"))));

    /// <summary>
    /// #2821: a default RidgeClassifier regularizes with Alpha 1.0, as scikit-learn's RidgeClassifier() does: the same
    /// 30 test labels (29 of which alpha 1e-4 also gives) and the same per-class decision values.
    /// </summary>
    [Fact(Timeout = 60000)]
    public async Task RidgeClassifier_Default_MatchesScikitLearnAlphaOne()
    {
        await Task.Yield();
        var reference = (JObject)Fixture.Value["RidgeClassifier"]!;
        var expected = Ints(reference["predicted"]!);
        var unregularized = Ints(reference["predictedAlpha1e-4"]!);
        Assert.Equal(1, expected.Zip(unregularized, (a, b) => a != b ? 1 : 0).Sum());

        var model = new RidgeClassifier<double>();
        model.Train(Matrix("trainX"), new Vector<double>(Doubles(Fixture.Value["trainY"]!)));
        var testX = Matrix("testX");
        Assert.Equal(expected, Ints(model.Predict(testX)));

        var decision = model.ClassDecisionFunction(testX);
        var expectedDecision = (JArray)reference["decision"]!;
        for (int i = 0; i < decision.Rows; i++)
        {
            for (int c = 0; c < decision.Columns; c++)
            {
                double want = (double)expectedDecision[i][c]!;
                Assert.True(Math.Abs(decision[i, c] - want) <= 1e-9 * Math.Max(1.0, Math.Abs(want)),
                    $"Row {i}, class {c}: decision {decision[i, c]:R}, scikit-learn {want:R}.");
            }
        }

        // An explicit Alpha is still honoured: 1e-4 reproduces scikit-learn's RidgeClassifier(alpha=1e-4)
        var small = new RidgeClassifier<double>(new LinearClassifierOptions<double> { Alpha = 1e-4 });
        small.Train(Matrix("trainX"), new Vector<double>(Doubles(Fixture.Value["trainY"]!)));
        Assert.Equal(unregularized, Ints(small.Predict(testX)));
    }

    /// <summary>
    /// #2830: OneVsRestClassifier probabilities are the binary estimators' positive probabilities over their row sum
    /// (scikit-learn's predict_proba), not a softmax of them, which capped them at e / (e + 2) = 0.576.
    /// </summary>
    [Fact(Timeout = 60000)]
    public async Task OneVsRest_PredictProbabilities_MatchScikitLearn()
    {
        await Task.Yield();
        var reference = (JObject)Fixture.Value["OneVsRestClassifier"]!;
        var model = new OneVsRestClassifier<double>(() => new AiDotNet.Classification.NaiveBayes.GaussianNaiveBayes<double>());
        model.Train(Matrix("trainX"), new Vector<double>(Doubles(Fixture.Value["trainY"]!)));
        var testX = Matrix("testX");

        Assert.Equal(Ints(reference["predicted"]!), Ints(model.Predict(testX)));
        var probabilities = model.PredictProbabilities(testX);
        var expected = (JArray)reference["probabilities"]!;
        double largest = 0, worst = 0;
        for (int i = 0; i < probabilities.Rows; i++)
        {
            for (int c = 0; c < probabilities.Columns; c++)
            {
                largest = Math.Max(largest, probabilities[i, c]);
                worst = Math.Max(worst, Math.Abs(probabilities[i, c] - (double)expected[i][c]!));
            }
        }

        Assert.True(largest > 0.999, $"The largest probability is {largest:R}; scikit-learn's is 1.0.");
        Assert.True(worst <= 1e-9, $"Probabilities differ from scikit-learn by up to {worst:R}.");
    }

    /// <summary>
    /// #2831: LabelPropagation and LabelSpreading are IProbabilisticClassifier, so their probabilities (scikit-learn's
    /// predict_proba with the same kernel) reach meta-estimators: OneVsRestClassifier over them matches scikit-learn's
    /// OneVsRestClassifier(LabelPropagation / LabelSpreading) instead of falling back to 0/1 labels.
    /// </summary>
    [Theory(Timeout = 120000)]
    [InlineData("LabelPropagation")]
    [InlineData("LabelSpreading")]
    public async Task SemiSupervised_IsProbabilistic_AndFeedsOneVsRest(string name)
    {
        await Task.Yield();
        Func<IClassifier<double>> create = name == "LabelPropagation"
            ? () => new LabelPropagation<double>()
            : () => new LabelSpreading<double>();
        var reference = (JObject)Fixture.Value[name]!;
        var trainX = Matrix("trainX");
        var trainY = new Vector<double>(Doubles(Fixture.Value["trainY"]!));
        var testX = Matrix("testX");

        IClassifier<double> model = create();
        var probabilistic = Assert.IsAssignableFrom<IProbabilisticClassifier<double>>(model);
        model.Train(trainX, trainY);
        var probabilities = probabilistic.PredictProbabilities(testX);
        AssertClose($"{name} probabilities", (JArray)reference["probabilities"]!, probabilities, 1e-9);
        AssertLogOf(probabilities, probabilistic.PredictLogProbabilities(testX));

        var ovr = new OneVsRestClassifier<double>(create);
        ovr.Train(trainX, trainY);
        AssertClose($"OneVsRest({name}) probabilities", (JArray)reference["oneVsRestProbabilities"]!,
            ovr.PredictProbabilities(testX), 1e-9);
    }

    /// <summary>
    /// #2831: OrdinalRegression is IProbabilisticClassifier, so OneVsRestClassifier uses its binary probabilities: on
    /// the ordinal diabetes split they are the logistic-regression MLE of each class against the rest (statsmodels
    /// Logit), divided by their row sum.
    /// </summary>
    [Fact(Timeout = 900000)]
    public async Task OrdinalRegression_IsProbabilistic_AndFeedsOneVsRest()
    {
        await Task.Yield();
        var data = (JObject)JObject.Parse(File.ReadAllText(Path.Combine(AppContext.BaseDirectory, "ModelFamilyTests",
            "Classification", "ReferenceData", "datasets.json")))["diabetes_ordinal"]!;
        var trainX = ToMatrix((JArray)data["train_x"]!);
        var trainY = new Vector<double>(Doubles(data["train_y"]!));
        var testX = ToMatrix((JArray)data["test_x"]!);
        Func<IClassifier<double>> create = () => new OrdinalRegression<double>(new OrdinalRegressionOptions<double>
        {
            MaxIterations = 100000, Tolerance = 0.0, RegularizationStrength = 0.0, FitIntercept = true,
        });

        IClassifier<double> model = create();
        var probabilistic = Assert.IsAssignableFrom<IProbabilisticClassifier<double>>(model);
        model.Train(trainX, trainY);
        AssertLogOf(probabilistic.PredictProbabilities(testX), probabilistic.PredictLogProbabilities(testX));

        var ovr = new OneVsRestClassifier<double>(create);
        ovr.Train(trainX, trainY);
        AssertClose("OneVsRest(OrdinalRegression) probabilities",
            (JArray)Fixture.Value["OrdinalRegression"]!["oneVsRestProbabilities"]!, ovr.PredictProbabilities(testX), 1e-6);
    }

    private static void AssertClose(string subject, JArray expected, Matrix<double> actual, double tolerance)
    {
        Assert.Equal(expected.Count, actual.Rows);
        double worst = 0;
        for (int i = 0; i < actual.Rows; i++)
        {
            for (int c = 0; c < actual.Columns; c++)
            {
                worst = Math.Max(worst, Math.Abs(actual[i, c] - (double)expected[i][c]!));
            }
        }

        Assert.True(worst <= tolerance, $"{subject} differ from the reference by up to {worst:R} (allowed {tolerance:R}).");
    }

    private static void AssertLogOf(Matrix<double> probabilities, Matrix<double> logProbabilities)
    {
        for (int i = 0; i < probabilities.Rows; i++)
        {
            for (int c = 0; c < probabilities.Columns; c++)
            {
                Assert.Equal(Math.Log(Math.Max(probabilities[i, c], 1e-15)), logProbabilities[i, c], 12);
            }
        }
    }

    private static Matrix<double> ToMatrix(JArray rows)
    {
        int columns = ((JArray)rows[0]).Count;
        var matrix = new Matrix<double>(rows.Count, columns);
        for (int i = 0; i < rows.Count; i++)
        {
            for (int j = 0; j < columns; j++) matrix[i, j] = (double)rows[i][j]!;
        }

        return matrix;
    }

    private static Matrix<double> Matrix(string key)
    {
        var rows = (JArray)Fixture.Value[key]!;
        int columns = ((JArray)rows[0]).Count;
        var matrix = new Matrix<double>(rows.Count, columns);
        for (int i = 0; i < rows.Count; i++)
        {
            for (int j = 0; j < columns; j++) matrix[i, j] = (double)rows[i][j]!;
        }

        return matrix;
    }

    private static double[] Doubles(JToken values) => ((JArray)values).Select(v => (double)v).ToArray();

    private static int[] Ints(JToken values) => ((JArray)values).Select(v => (int)v).ToArray();

    private static int[] Ints(Vector<double> values)
        => Enumerable.Range(0, values.Length).Select(i => (int)Math.Round(values[i])).ToArray();
}
