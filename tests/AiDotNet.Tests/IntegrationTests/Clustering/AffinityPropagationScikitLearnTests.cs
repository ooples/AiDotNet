using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.Clustering.DistanceMetrics;
using AiDotNet.Clustering.Options;
using AiDotNet.Clustering.Partitioning;
using AiDotNet.Interfaces;
using AiDotNet.Models.Results;
using AiDotNet.Tensors.LinearAlgebra;
using Newtonsoft.Json.Linq;
using Xunit;
using static AiDotNet.Tests.IntegrationTests.Clustering.ClassicalUnsupervisedReference;

namespace AiDotNet.Tests.IntegrationTests.Clustering;

/// <summary>
/// Affinity propagation against scikit-learn 1.10.0: exemplars, labels, iterations and the labels of new rows.
/// </summary>
public class AffinityPropagationScikitLearnTests
{
    public static IEnumerable<object[]> Cases => ClassicalUnsupervisedReference.Names("affinityPropagation");

    [Theory(Timeout = 120000)]
    [MemberData(nameof(Cases))]
    public async Task EveryOption_MatchesScikitLearn_Double(string name)
    {
        await Task.Yield();
        AssertMatches<double>(name);
    }

    [Theory(Timeout = 120000)]
    [MemberData(nameof(Cases))]
    public async Task EveryOption_MatchesScikitLearn_Float(string name)
    {
        await Task.Yield();
        AssertMatches<float>(name);
    }

    [Fact]
    public void Defaults_AreThoseOfScikitLearn()
    {
        var options = new AffinityPropagationOptions<double>();
        Assert.Equal(0.5, options.Damping);
        Assert.Equal(200, options.MaxIterations);
        Assert.Equal(15, options.ConvergenceIterations);
        Assert.Equal(AffinityPropagationAffinityType.Euclidean, options.AffinityType);
        Assert.Null(options.Preference);
        Assert.Null(options.Preferences);
        Assert.Null(options.Seed);
    }

    [Fact(Timeout = 120000)]
    public async Task NotConverged_IsReported_AlsoAfterLoading()
    {
        await Task.Yield();
        foreach (string name in new[] { "not-converged", "no-exemplars" })
        {
            var model = Fit<double>(Case("affinityPropagation", name));
            var loaded = new AffinityPropagation<double>();
            loaded.Deserialize(model.Serialize());
            Assert.Contains("did not converge", Assert.Single(((ITrainingNoticeSource)model).TrainingNotices));
            Assert.Contains("did not converge", Assert.Single(((ITrainingNoticeSource)loaded).TrainingNotices));
        }

        Assert.Empty(((ITrainingNoticeSource)Fit<double>(Case("affinityPropagation", "defaults"))).TrainingNotices);
    }

    [Fact(Timeout = 120000)]
    public async Task Precomputed_PredictsFromTheSimilaritiesToTheTrainingRows()
    {
        await Task.Yield();
        var model = Fit<double>(Case("affinityPropagation", "precomputed"));
        Assert.Equal(Labels(model.Labels), Labels(model.Predict(Matrix<double>(Case("affinityPropagation", "precomputed"), "data"))));
    }

    [Fact(Timeout = 120000)]
    public async Task OtherMetrics_AreUsed()
    {
        await Task.Yield();
        // The same clustering from the metric and from its similarities, given as a matrix.
        var data = Matrix<double>(Case("affinityPropagation", "defaults"), "data");
        var metric = new ManhattanDistance<double>();
        var similarities = new Matrix<double>(data.Rows, data.Rows);
        for (int i = 0; i < data.Rows; i++)
        {
            for (int j = 0; j < data.Rows; j++) similarities[i, j] = -Math.Pow(metric.Compute(data.GetRow(i), data.GetRow(j)), 2);
        }

        var model = new AffinityPropagation<double>(new AffinityPropagationOptions<double> { DistanceMetric = metric });
        var precomputed = new AffinityPropagation<double>(new AffinityPropagationOptions<double>
        {
            AffinityType = AffinityPropagationAffinityType.Precomputed
        });
        model.Train(data);
        precomputed.Train(similarities);
        Assert.Equal(precomputed.ExemplarIndices, model.ExemplarIndices);
        Assert.Equal(Labels(precomputed.Labels), Labels(model.Labels));
        Assert.Equal(Labels(model.Labels), Labels(model.Predict(data)));
    }

    [Fact(Timeout = 120000)]
    public async Task SameSeed_RepeatsAFitWithTies()
    {
        await Task.Yield();
        // The corners of a square: every exemplar is as good as another, so the noise decides.
        var data = new Matrix<double>(new[,] { { 0.0, 0 }, { 0, 1 }, { 1, 0 }, { 1, 1 }, { 9, 9 }, { 9, 8 }, { 8, 9 }, { 8, 8 } });
        AffinityPropagation<double> Train(int? seed)
        {
            var model = new AffinityPropagation<double>(new AffinityPropagationOptions<double> { Seed = seed });
            model.Train(data);
            return model;
        }

        var first = Train(null);
        var second = Train(first.UsedSeed);
        Assert.Equal(first.ExemplarIndices, second.ExemplarIndices);
        Assert.Equal(Labels(first.Labels), Labels(second.Labels));
    }

    [Fact(Timeout = 120000)]
    public async Task SavedLoadedAndCloned_PredictTheSame()
    {
        await Task.Yield();
        var reference = Case("affinityPropagation", "defaults");
        var model = Fit<double>(reference);
        var loaded = new AffinityPropagation<double>();
        loaded.Deserialize(model.Serialize());
        var clone = Assert.IsType<AffinityPropagation<double>>(model.DeepCopy());
        var other = Matrix<double>(reference, "other");
        Assert.Equal(model.Predict(other).ToArray(), loaded.Predict(other).ToArray());
        Assert.Equal(model.Predict(other).ToArray(), clone.Predict(other).ToArray());
        Assert.Equal(model.ExemplarIndices, loaded.ExemplarIndices);
        Assert.Equal(model.NumIterations, loaded.NumIterations);
        Assert.Null(loaded.SimilarityMatrix);
    }

    [Fact(Timeout = 120000)]
    public async Task FileFromAStandardizingVersion_DoesNotLoad()
    {
        await Task.Yield();
        // Such a file has no iteration count. Renaming the entry leaves a file without it.
        var bytes = Fit<double>(Case("affinityPropagation", "defaults")).Serialize();
        var latin = System.Text.Encoding.GetEncoding("ISO-8859-1");
        string text = latin.GetString(bytes);
        Assert.Contains("_numIterations", text);
        var old = latin.GetBytes(text.Replace("_numIterations", "_numIteration_"));
        var error = Assert.ThrowsAny<Exception>(() => new AffinityPropagation<double>().Deserialize(old));
        Assert.Contains("Refit the model and save it again", error.ToString());
    }

    [Fact(Timeout = 120000)]
    public async Task BuiltSavedAndLoaded_PredictsTheSame()
    {
        await Task.Yield();
        var reference = Case("affinityPropagation", "defaults");
        var result = new AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigureModel(new AffinityPropagation<double>()).Build(Matrix<double>(reference, "data"));
        var loaded = new AiModelResult<double, Matrix<double>, Vector<double>>();
        loaded.Deserialize(result.Serialize());
        var other = Matrix<double>(reference, "other");
        Assert.Equal(Integers(reference, "otherLabels"), Labels(result.Predict(other)));
        Assert.Equal(result.Predict(other).ToArray(), loaded.Predict(other).ToArray());
    }

    [Fact(Timeout = 120000)]
    public async Task InvalidSettingsAndData_AreRejected()
    {
        await Task.Yield();
        var data = Matrix<double>(Case("affinityPropagation", "defaults"), "data");
        void Rejects(AffinityPropagationOptions<double> options, Matrix<double> x)
            => Assert.ThrowsAny<ArgumentException>(() => new AffinityPropagation<double>(options).Train(x));

        Rejects(new() { Damping = 0.4 }, data);
        Rejects(new() { Damping = 1 }, data);
        Rejects(new() { MaxIterations = 0 }, data);
        Rejects(new() { ConvergenceIterations = 0 }, data);
        Rejects(new() { Preference = double.NaN }, data);
        Rejects(new() { Preferences = new Vector<double>(3) }, data);
        Rejects(new() { Preference = -5, Preferences = new Vector<double>(data.Rows) }, data);
        Rejects(new() { AffinityType = AffinityPropagationAffinityType.Precomputed }, data);
        Rejects(new(), new Matrix<double>(0, 2));
        var withNaN = data.Clone();
        withNaN[3, 1] = double.NaN;
        Rejects(new(), withNaN);
    }

    private static void AssertMatches<T>(string name)
    {
        var reference = Case("affinityPropagation", name);
        var model = Fit<T>(reference);
        Assert.Equal(Integers(reference, "exemplars"), model.ExemplarIndices);
        Assert.Equal(Integers(reference, "labels"), Labels(model.Labels));
        Assert.Equal(Integer(reference, "iterations"), model.NumIterations);
        if (reference["otherLabels"] is JArray)
        {
            Assert.Equal(Integers(reference, "otherLabels"), Labels(model.Predict(Matrix<T>(reference, "other"))));
        }
    }

    private static AffinityPropagation<T> Fit<T>(JToken reference)
    {
        var options = new AffinityPropagationOptions<T>();
        foreach (var option in ((JObject)Field(reference, "options")).Properties())
        {
            switch (option.Name)
            {
                case "preference" when option.Value is JArray each:
                    options.Preferences = AiDotNet.Helpers.HostDoubles.ToVector<T>(each.Select(value => value.Value<double>()).ToArray());
                    break;
                case "preference": options.Preference = option.Value.Value<double>(); break;
                case "damping": options.Damping = option.Value.Value<double>(); break;
                case "max_iter": options.MaxIterations = option.Value.Value<int>(); break;
                case "convergence_iter": options.ConvergenceIterations = option.Value.Value<int>(); break;
                case "affinity": options.AffinityType = AffinityPropagationAffinityType.Precomputed; break;
                default: throw new ArgumentOutOfRangeException(nameof(reference), option.Name, "Unknown option.");
            }
        }

        var model = new AffinityPropagation<T>(options);
        model.Train(Matrix<T>(reference, "data"));
        return model;
    }
}
