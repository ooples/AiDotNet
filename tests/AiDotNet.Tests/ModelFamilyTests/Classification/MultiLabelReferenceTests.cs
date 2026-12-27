using AiDotNet.Classification.MultiLabel;
using AiDotNet.Classification.NaiveBayes;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.LinearAlgebra;
using Newtonsoft.Json.Linq;
using Xunit;

namespace AiDotNet.Tests.ModelFamilyTests.Classification;

/// <summary>
/// The multi-label classifiers against scikit-learn's label probabilities on 40 held-out rows, in
/// ReferenceData/multi_label_reference.json (scripts/reference-fixtures/multi_label.py). RAkELClassifier has no counterpart
/// there.
/// </summary>
public class MultiLabelReferenceTests
{
    private const double Tolerance = 1e-8;

    private static readonly Lazy<JObject> Fixture = new(() => JObject.Parse(File.ReadAllText(Path.Combine(
        AppContext.BaseDirectory, "ModelFamilyTests", "Classification", "ReferenceData", "multi_label_reference.json"))));

    [Theory]
    [InlineData("BinaryRelevance")]
    [InlineData("ClassifierChainNatural")]
    [InlineData("ClassifierChainExplicit")]
    [InlineData("LabelPowerset")]
    [InlineData("MLkNNClassifier")]
    public void LabelProbabilities_MatchTheReference(string name)
    {
        var testX = Read(Fixture.Value["testX"]);
        var expected = Read(Fixture.Value[name]?["probabilities"]);
        var model = Create(name);
        model.Train(Read(Fixture.Value["trainX"]), Read(Fixture.Value["trainY"]));

        var probabilities = model.PredictProbabilities(testX);
        var labels = model.Predict(testX);

        Assert.Equal(expected.Rows, probabilities.Rows);
        Assert.Equal(expected.Columns, probabilities.Columns);
        for (int i = 0; i < expected.Rows; i++)
        {
            for (int j = 0; j < expected.Columns; j++)
            {
                Assert.True(Math.Abs(expected[i, j] - probabilities[i, j]) <= Tolerance,
                    $"{name}, row {i}, label {j}: probability {probabilities[i, j]:R}, reference {expected[i, j]:R}.");
                Assert.Equal(expected[i, j] > 0.5 ? 1.0 : 0.0, labels[i, j]);
            }
        }
    }

    private static MultiLabelClassifierBase<double> Create(string name) => name switch
    {
        "BinaryRelevance" => new BinaryRelevance<double>(),
        "ClassifierChainNatural" => new ClassifierChainClassifier<double>(),
        "ClassifierChainExplicit" => new ClassifierChainClassifier<double>(
            () => new GaussianNaiveBayes<double>(), chainOrder: new[] { 2, 0, 1 }),
        "LabelPowerset" => new LabelPowerset<double>(),
        "MLkNNClassifier" => new MLkNNClassifier<double>(new MLkNNOptions<double> { KNeighbors = 5, Smoothing = 1.0 }),
        _ => throw new ArgumentOutOfRangeException(nameof(name))
    };

    private static Matrix<double> Read(JToken? token)
    {
        var rows = token?.ToObject<double[][]>() ?? throw new InvalidDataException("The reference file misses a matrix.");
        var matrix = new Matrix<double>(rows.Length, rows[0].Length);
        for (int i = 0; i < matrix.Rows; i++)
            for (int j = 0; j < matrix.Columns; j++) matrix[i, j] = rows[i][j];
        return matrix;
    }
}
