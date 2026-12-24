using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using AiDotNet.Classification.Neighbors;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Models.Results;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;
using Xunit;
using RowData = AiDotNet.Models.Inputs.TrainingRowData<
    double, AiDotNet.Tensors.LinearAlgebra.Matrix<double>, AiDotNet.Tensors.LinearAlgebra.Vector<double>>;

namespace AiDotNet.Tests.ModelFamilyTests.Classification;

/// <summary>What scripts/reference-fixtures/knn.py wrote, for the tests of the two nearest-neighbor models.</summary>
internal static class NeighborReference
{
    private static readonly Lazy<JsonElement> Current = new(() => Load("knn.json"));
    private static readonly Lazy<JsonElement> Old = new(() => Load("knn-0.236.1.json"));

    internal static int Cases => Current.Value.GetProperty("cases").GetArrayLength();

    internal static Matrix<double> X => Rows(Current.Value.GetProperty("x"));

    internal static Matrix<double> Query => Rows(Current.Value.GetProperty("query"));

    internal static Vector<double> Labels => new(Numbers(Current.Value.GetProperty("labels")));

    internal static Vector<double> Targets => new(Numbers(Current.Value.GetProperty("targets")));

    private static JsonElement Load(string file)
    {
        using var document = JsonDocument.Parse(File.ReadAllText(RegressionReferenceFixtures.ResolvePath(
            Path.Combine("ModelFamilyTests", "Classification", "ReferenceData", file))));
        return document.RootElement.Clone();
    }

    internal static double[] Numbers(JsonElement array) => array.EnumerateArray().Select(v => v.GetDouble()).ToArray();

    internal static Matrix<double> Rows(JsonElement array)
    {
        double[][] rows = array.EnumerateArray().Select(Numbers).ToArray();
        var matrix = new Matrix<double>(rows.Length, rows[0].Length);
        for (int i = 0; i < matrix.Rows; i++)
            for (int j = 0; j < matrix.Columns; j++) matrix[i, j] = rows[i][j];
        return matrix;
    }

    internal static (JsonElement Entry, KNeighborsOptions<double> Options) Case(int index)
    {
        var entry = Current.Value.GetProperty("cases")[index];
        TEnum Parse<TEnum>(string name) => (TEnum)Enum.Parse(typeof(TEnum), entry.GetProperty(name).GetString() ?? string.Empty);
        return (entry, new KNeighborsOptions<double>
        {
            NNeighbors = entry.GetProperty("k").GetInt32(),
            Metric = Parse<DistanceMetric>("metric"),
            P = entry.GetProperty("p").GetDouble(),
            Weights = Parse<WeightingScheme>("weights"),
            Temperature = entry.GetProperty("temperature").GetDouble(),
            Bandwidth = entry.GetProperty("bandwidth").ValueKind == JsonValueKind.Null ? null : entry.GetProperty("bandwidth").GetDouble(),
            FeatureWeights = entry.GetProperty("byFeature").GetBoolean() ? Numbers(Current.Value.GetProperty("featureWeights")) : null,
        });
    }

    internal static (byte[] File, Matrix<double> Query, double[] Predictions, JsonElement Entry) OldFile(string name)
    {
        var entry = Old.Value.GetProperty(name);
        return (Convert.FromBase64String(entry.GetProperty("file").GetString() ?? string.Empty),
            Rows(Old.Value.GetProperty("query")), Numbers(entry.GetProperty("predictions")), entry);
    }

    internal static void Close(double[] expected, IEnumerable<double> actual, double tolerance)
    {
        double[] values = actual.ToArray();
        Assert.Equal(expected.Length, values.Length);
        for (int i = 0; i < values.Length; i++)
        {
            Assert.True(Math.Abs(expected[i] - values[i]) <= tolerance, $"Value {i}: expected {expected[i]:R}, got {values[i]:R}.");
        }
    }

    internal static double[] Flat(Matrix<double> matrix)
        => Enumerable.Range(0, matrix.Rows).SelectMany(i => Enumerable.Range(0, matrix.Columns).Select(j => matrix[i, j])).ToArray();

    internal static IEnumerable<KNeighborsOptions<double>> BadOptions()
    {
        yield return new KNeighborsOptions<double> { NNeighbors = 0 };
        yield return new KNeighborsOptions<double> { P = 0.0 };
        yield return new KNeighborsOptions<double> { P = double.PositiveInfinity };
        yield return new KNeighborsOptions<double> { LeafSize = 0 };
        yield return new KNeighborsOptions<double> { Temperature = 0.0 };
        yield return new KNeighborsOptions<double> { Bandwidth = -1.0 };
        yield return new KNeighborsOptions<double> { Weights = WeightingScheme.Custom };
        yield return new KNeighborsOptions<double> { CustomWeighting = new Squares(_ => null) };
        yield return new KNeighborsOptions<double> { Weights = (WeightingScheme)99 };
        yield return new KNeighborsOptions<double> { FeatureWeights = new[] { 1.0, 1.0 } };
        yield return new KNeighborsOptions<double> { FeatureWeights = new[] { 1.0, -1.0, 1.0, 1.0 } };
        yield return new KNeighborsOptions<double> { FeatureWeights = new double[4] };
    }

    /// <summary>1 / (1 + d^2), or whatever the function returns.</summary>
    internal sealed class Squares : INeighborWeighting
    {
        private readonly Func<double[], double[]?> _weigh;

        internal Squares(Func<double[], double[]?>? weigh = null)
            => _weigh = weigh ?? (distances => Array.ConvertAll(distances, d => 1.0 / (1.0 + d * d)));

        public double[] GetWeights(double[] distances) => _weigh(distances) ?? Array.Empty<double>();
    }
}

/// <summary>The nearest-neighbor classifier against scikit-learn's KNeighborsClassifier.</summary>
public class KNeighborsClassifierPaperTests
{
    private static KNeighborsClassifier<double> Trained(KNeighborsOptions<double>? options = null)
    {
        var model = new KNeighborsClassifier<double>(options);
        model.Train(NeighborReference.X, NeighborReference.Labels);
        return model;
    }

    public static IEnumerable<object[]> Cases() => Enumerable.Range(0, NeighborReference.Cases).Select(i => new object[] { i });

    [Theory]
    [MemberData(nameof(Cases))]
    public void Probabilities_MatchScikitLearn_WithEverySearch(int index)
    {
        var (entry, options) = NeighborReference.Case(index);
        double[] expected = NeighborReference.Flat(NeighborReference.Rows(entry.GetProperty("probabilities")));
        foreach (KNNAlgorithm algorithm in new[] { KNNAlgorithm.Auto, KNNAlgorithm.BruteForce, KNNAlgorithm.KDTree, KNNAlgorithm.BallTree })
        {
            options.Algorithm = algorithm;
            options.LeafSize = 4;
            var model = Trained(options);
            NeighborReference.Close(expected, NeighborReference.Flat(model.PredictProbabilities(NeighborReference.Query)), 1e-10);
            NeighborReference.Close(NeighborReference.Numbers(entry.GetProperty("classes")), model.Predict(NeighborReference.Query).ToArray(), 0.0);

            // A saved and a cloned model predict the same.
            var loaded = new KNeighborsClassifier<double>();
            loaded.Deserialize(model.Serialize());
            foreach (var copy in new[] { loaded, (KNeighborsClassifier<double>)model.Clone() })
            {
                Assert.Equal(
                    NeighborReference.Flat(model.PredictProbabilities(NeighborReference.Query)),
                    NeighborReference.Flat(copy.PredictProbabilities(NeighborReference.Query)));
            }
        }
    }

    [Fact]
    public void Defaults_AreScikitLearns()
    {
        var options = new KNeighborsOptions<double>();
        Assert.Equal((5, WeightingScheme.Uniform, DistanceMetric.Euclidean, 2.0, KNNAlgorithm.Auto, 30),
            (options.NNeighbors, options.Weights, options.Metric, options.P, options.Algorithm, options.LeafSize));
        Assert.Equal((1.0, null, null, null), (options.Temperature, options.Bandwidth, options.CustomWeighting, options.FeatureWeights));
    }

    [Fact]
    public void ACustomWeighting_IsUsed_AndMustBeSetAgainAfterLoading()
    {
        var weighting = new NeighborReference.Squares();
        var model = Trained(new KNeighborsOptions<double> { NNeighbors = 90, Weights = WeightingScheme.Custom, CustomWeighting = weighting });
        var (x, labels, query) = (NeighborReference.X, NeighborReference.Labels, NeighborReference.Query);
        double[] expected = new double[query.Rows * 3];
        for (int q = 0; q < query.Rows; q++)
        {
            double[] weights = Enumerable.Range(0, x.Rows)
                .Select(i => 1.0 / (1.0 + Enumerable.Range(0, 4).Sum(j => (x[i, j] - query[q, j]) * (x[i, j] - query[q, j])))).ToArray();
            for (int i = 0; i < x.Rows; i++) expected[q * 3 + (labels[i] == 3.0 ? 0 : labels[i] == 7.0 ? 1 : 2)] += weights[i] / weights.Sum();
        }

        NeighborReference.Close(expected, NeighborReference.Flat(model.PredictProbabilities(query)), 1e-12);

        var loaded = new KNeighborsClassifier<double>();
        loaded.Deserialize(model.Serialize());
        Assert.Contains("CustomWeighting", Assert.Throws<InvalidOperationException>(() => loaded.Predict(query)).Message);
        ((KNeighborsOptions<double>)loaded.GetOptions()).CustomWeighting = weighting;
        NeighborReference.Close(expected, NeighborReference.Flat(loaded.PredictProbabilities(query)), 1e-12);

        foreach (double[]? bad in new[] { null, new double[90], new double[3], Enumerable.Repeat(-1.0, 90).ToArray(), Enumerable.Repeat(double.NaN, 90).ToArray() })
        {
            var wrong = Trained(new KNeighborsOptions<double>
            {
                NNeighbors = 90, Weights = WeightingScheme.Custom, CustomWeighting = new NeighborReference.Squares(_ => bad),
            });
            Assert.Throws<InvalidOperationException>(() => wrong.Predict(query));
        }
    }

    [Fact]
    public void OptionsChangedAfterTraining_ApplyToTheNextPrediction()
    {
        // The model keeps the training rows, so nothing has to be trained again.
        var options = new KNeighborsOptions<double>();
        var model = Trained(options);
        model.Predict(NeighborReference.Query);
        for (int index = 0; index < NeighborReference.Cases; index += 5)
        {
            var (entry, wanted) = NeighborReference.Case(index);
            (options.NNeighbors, options.Metric, options.P, options.Weights) = (wanted.NNeighbors, wanted.Metric, wanted.P, wanted.Weights);
            (options.Temperature, options.Bandwidth, options.FeatureWeights) = (wanted.Temperature, wanted.Bandwidth, wanted.FeatureWeights);
            NeighborReference.Close(
                NeighborReference.Flat(NeighborReference.Rows(entry.GetProperty("probabilities"))),
                NeighborReference.Flat(model.PredictProbabilities(NeighborReference.Query)), 1e-10);
        }
    }

    [Fact]
    public void ARowOfZeros_IsAtCosineDistanceOne()
    {
        var model = new KNeighborsClassifier<double>(new KNeighborsOptions<double> { NNeighbors = 1, Metric = DistanceMetric.Cosine });
        model.Train(new Matrix<double>(new double[,] { { 0.0, 0.0 }, { 1.0, 1.0 }, { -1.0, 0.0 } }), new Vector<double>(new[] { 0.0, 1.0, 2.0 }));
        var predictions = model.Predict(new Matrix<double>(new double[,] { { 3e200, 2e200 }, { -5.0, 0.1 }, { 1.0, -2.0 } }));
        Assert.Equal(new[] { 1.0, 2.0, 0.0 }, predictions.ToArray());
    }

    [Theory]
    [InlineData("ClassifierDefaults")]
    [InlineData("ClassifierDistance")]
    public void AFileOf0236_StillPredictsTheSame(string name)
    {
        var (file, query, predictions, entry) = NeighborReference.OldFile(name);
        var model = new KNeighborsClassifier<double>();
        model.Deserialize(file);
        NeighborReference.Close(predictions, model.Predict(query).ToArray(), 0.0);
        NeighborReference.Close(
            NeighborReference.Flat(NeighborReference.Rows(entry.GetProperty("probabilities"))),
            NeighborReference.Flat(model.PredictProbabilities(query)), 1e-12);
    }

    [Fact]
    public void TheBuilder_TrainsSavesAndLoadsTheSameModel()
    {
        var options = new KNeighborsOptions<double>
        {
            NNeighbors = 9, Weights = WeightingScheme.Gaussian, FeatureWeights = new[] { 0.5, 2.0, 0.0, 1.25 },
        };
        var direct = Trained(options);
        var result = new AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigureModel(new KNeighborsClassifier<double>(options)).Build(
                NeighborReference.X, NeighborReference.Labels,
                new RowData { ValidationFeatures = NeighborReference.X, ValidationLabels = NeighborReference.Labels });
        var restored = new AiModelResult<double, Matrix<double>, Vector<double>>();
        restored.Deserialize(result.Serialize());
        double[] expected = direct.Predict(NeighborReference.Query).ToArray();
        Assert.Equal(expected, result.Predict(NeighborReference.Query).ToArray());
        Assert.Equal(expected, restored.Predict(NeighborReference.Query).ToArray());
    }

    [Fact]
    public void BadInput_IsRefused()
    {
        foreach (var options in NeighborReference.BadOptions())
        {
            Assert.Throws<InvalidOperationException>(() => Trained(options));
        }

        Assert.Throws<ArgumentException>(() => Trained(new KNeighborsOptions<double> { NNeighbors = 91 }));
        Assert.Throws<InvalidOperationException>(() => new KNeighborsClassifier<double>().Predict(NeighborReference.Query));
        var model = Trained();
        Assert.Throws<ArgumentException>(() => model.Predict(new Matrix<double>(2, 3)));
        var bad = NeighborReference.X;
        bad[3, 1] = double.NaN;
        Assert.Throws<ArgumentException>(() => model.Predict(bad));
        Assert.Throws<ArgumentException>(() => new KNeighborsClassifier<double>().Train(bad, NeighborReference.Labels));
    }
}
