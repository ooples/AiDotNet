using AiDotNet.Classification.Linear;
using AiDotNet.Classification.Meta;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.LinearAlgebra;
using Newtonsoft.Json.Linq;
using Xunit;

namespace AiDotNet.Tests.ModelFamilyTests.Classification;

/// <summary>
/// The cases of issues #2821 and #2830 on the split they report (Iris, train_test_split(test_size=0.2,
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
        var model = new OneVsRestClassifier<double>();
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
