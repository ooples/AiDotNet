using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.Models.Options;
using AiDotNet.Models.Results;
using AiDotNet.Regression;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Classification;
using Xunit;
using RowData = AiDotNet.Models.Inputs.TrainingRowData<
    double, AiDotNet.Tensors.LinearAlgebra.Matrix<double>, AiDotNet.Tensors.LinearAlgebra.Vector<double>>;

namespace AiDotNet.Tests.ModelFamilyTests.Regression;

/// <summary>Nearest-neighbor regression against scikit-learn's KNeighborsRegressor, written by scripts/reference-fixtures/knn.py.</summary>
public class KNearestNeighborsRegressionPaperTests
{
    private static KNearestNeighborsOptions From(KNeighborsOptions<double> options) => new()
    {
        K = options.NNeighbors, Metric = options.Metric, P = options.P, Weights = options.Weights, LeafSize = options.LeafSize,
        Temperature = options.Temperature, Bandwidth = options.Bandwidth, FeatureWeights = options.FeatureWeights,
        Algorithm = options.Algorithm, CustomWeighting = options.CustomWeighting,
    };

    private static KNearestNeighborsRegression<double> Trained(KNearestNeighborsOptions? options = null)
    {
        var model = new KNearestNeighborsRegression<double>(options);
        model.Train(NeighborReference.X, NeighborReference.Targets);
        return model;
    }

    public static IEnumerable<object[]> Cases() => Enumerable.Range(0, NeighborReference.Cases).Select(i => new object[] { i });

    [Theory]
    [MemberData(nameof(Cases))]
    public void Predictions_MatchScikitLearn_WithEverySearch(int index)
    {
        var (entry, options) = NeighborReference.Case(index);
        foreach (KNNAlgorithm algorithm in new[] { KNNAlgorithm.Auto, KNNAlgorithm.BruteForce, KNNAlgorithm.KDTree, KNNAlgorithm.BallTree })
        {
            options.Algorithm = algorithm;
            options.LeafSize = 4;
            var model = Trained(From(options));
            var predictions = model.Predict(NeighborReference.Query);
            NeighborReference.Close(NeighborReference.Numbers(entry.GetProperty("predictions")), predictions.ToArray(), 1e-10);

            // A saved and a cloned model predict the same.
            var loaded = new KNearestNeighborsRegression<double>();
            loaded.Deserialize(model.Serialize());
            Assert.Equal(predictions.ToArray(), loaded.Predict(NeighborReference.Query).ToArray());
            Assert.Equal(predictions.ToArray(), model.Clone().Predict(NeighborReference.Query).ToArray());
        }
    }

    [Fact]
    public void Defaults_AreScikitLearns()
    {
        var options = new KNearestNeighborsOptions();
        Assert.Equal((5, WeightingScheme.Uniform, DistanceMetric.Euclidean, 2.0, KNNAlgorithm.Auto, 30),
            (options.K, options.Weights, options.Metric, options.P, options.Algorithm, options.LeafSize));
        Assert.Equal((1.0, null, null, null), (options.Temperature, options.Bandwidth, options.CustomWeighting, options.FeatureWeights));
    }

    [Fact]
    public void ACustomWeighting_IsUsed_AndMustBeSetAgainAfterLoading()
    {
        var weighting = new NeighborReference.Squares(distances => distances.Select((_, i) => i == 1 ? 3.0 : 0.0).ToArray());
        var model = Trained(new KNearestNeighborsOptions { K = 2, Weights = WeightingScheme.Custom, CustomWeighting = weighting });
        double[] first = Trained(new KNearestNeighborsOptions { K = 1 }).Predict(NeighborReference.Query).ToArray();
        double[] mean = Trained(new KNearestNeighborsOptions { K = 2 }).Predict(NeighborReference.Query).ToArray();
        double[] second = first.Zip(mean, (one, both) => 2.0 * both - one).ToArray();
        NeighborReference.Close(second, model.Predict(NeighborReference.Query).ToArray(), 1e-12);

        var loaded = new KNearestNeighborsRegression<double>();
        loaded.Deserialize(model.Serialize());
        Assert.Contains("CustomWeighting", Assert.Throws<InvalidOperationException>(() => loaded.Predict(NeighborReference.Query)).Message);
        ((KNearestNeighborsOptions)loaded.GetOptions()).CustomWeighting = weighting;
        NeighborReference.Close(second, loaded.Predict(NeighborReference.Query).ToArray(), 1e-12);
    }

    [Fact]
    public void ChangingTheTrainingDataAfterwards_LeavesTheModelAlone()
    {
        var (x, y) = (NeighborReference.X, NeighborReference.Targets);
        var model = new KNearestNeighborsRegression<double>();
        model.Train(x, y);
        for (int i = 0; i < x.Rows; i++) (x[i, 0], y[i]) = (0.0, 100.0);
        Assert.Equal(Trained().Predict(NeighborReference.Query).ToArray(), model.Predict(NeighborReference.Query).ToArray());
    }

    [Fact]
    public void TheUsedFeatures_AreThoseWithAWeight()
    {
        var model = Trained(new KNearestNeighborsOptions { FeatureWeights = new[] { 0.5, 2.0, 0.0, 1.25 } });
        Assert.Equal(new[] { 0, 1, 3 }, model.GetActiveFeatureIndices());
        Assert.False(model.IsFeatureUsed(2));
        Assert.True(Trained().IsFeatureUsed(2));
    }

    [Theory]
    [InlineData("RegressorDefaults")]
    [InlineData("RegressorThree")]
    public void AFileOf0236_LoadsAndPredictsTheMeanOfTheNeighbors(string name)
    {
        // That version fitted a line through the neighbors or weighted them by distance, which was not KNN regression.
        var (file, query, predictions, _) = NeighborReference.OldFile(name);
        var model = new KNearestNeighborsRegression<double>();
        using var notice = new StringWriter();
        using var listener = new System.Diagnostics.TextWriterTraceListener(notice);
        System.Diagnostics.Trace.Listeners.Add(listener);
        try
        {
            model.Deserialize(file);
            listener.Flush();
        }
        finally
        {
            System.Diagnostics.Trace.Listeners.Remove(listener);
        }

        Assert.Contains("0.236.1", notice.ToString());
        NeighborReference.Close(predictions, model.Predict(query).ToArray(), 1e-12);
    }

    [Fact]
    public void TheBuilder_TrainsSavesAndLoadsTheSameModel()
    {
        KNearestNeighborsOptions Options() => new()
        {
            K = 9, Weights = WeightingScheme.Gaussian, FeatureWeights = new[] { 0.5, 2.0, 0.0, 1.25 },
        };
        var result = new AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigureModel(new KNearestNeighborsRegression<double>(Options())).Build(
                NeighborReference.X, NeighborReference.Targets,
                new RowData { ValidationFeatures = NeighborReference.X, ValidationLabels = NeighborReference.Targets });
        var restored = new AiModelResult<double, Matrix<double>, Vector<double>>();
        restored.Deserialize(result.Serialize());
        double[] expected = Trained(Options()).Predict(NeighborReference.Query).ToArray();
        Assert.Equal(expected, result.Predict(NeighborReference.Query).ToArray());
        Assert.Equal(expected, restored.Predict(NeighborReference.Query).ToArray());
    }

    [Fact]
    public void BadInput_IsRefused()
    {
        foreach (var options in NeighborReference.BadOptions())
        {
            Assert.Throws<InvalidOperationException>(() => Trained(From(options)));
        }

        Assert.Throws<ArgumentException>(() => Trained(new KNearestNeighborsOptions { K = 91 }));
        Assert.Throws<InvalidOperationException>(() => new KNearestNeighborsRegression<double>().Predict(NeighborReference.Query));
        var model = Trained();
        Assert.Throws<ArgumentException>(() => model.Predict(new Matrix<double>(2, 3)));
        var bad = NeighborReference.X;
        bad[3, 1] = double.NaN;
        Assert.Throws<ArgumentException>(() => model.Predict(bad));
        Assert.Throws<ArgumentException>(() => new KNearestNeighborsRegression<double>().Train(bad, NeighborReference.Targets));
    }
}
