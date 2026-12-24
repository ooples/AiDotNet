using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.Clustering.DistanceMetrics;
using AiDotNet.Clustering.Options;
using AiDotNet.Clustering.Partitioning;
using AiDotNet.Interfaces;
using AiDotNet.Models.Results;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using Newtonsoft.Json.Linq;
using Xunit;
using static AiDotNet.Tests.IntegrationTests.Clustering.ClassicalUnsupervisedReference;

namespace AiDotNet.Tests.IntegrationTests.Clustering;

/// <summary>
/// Fuzzy c-means against scikit-fuzzy 0.5.0 from given memberships: centers, memberships, iterations and new rows.
/// </summary>
public class FuzzyCMeansReferenceTests
{
    public static IEnumerable<object[]> Cases => ClassicalUnsupervisedReference.Names("fuzzy");

    [Theory(Timeout = 120000)]
    [MemberData(nameof(Cases))]
    public async Task EveryOption_MatchesScikitFuzzy_Double(string name)
    {
        await Task.Yield();
        AssertMatches<double>(name, 1e-9);
    }

    [Theory(Timeout = 120000)]
    [MemberData(nameof(Cases))]
    public async Task EveryOption_MatchesScikitFuzzy_Float(string name)
    {
        await Task.Yield();
        AssertMatches<float>(name, 1e-4);
    }

    [Fact(Timeout = 120000)]
    public async Task MoreStarts_FindALowerObjective_AndTheSeedRepeatsThem()
    {
        await Task.Yield();
        var data = Matrix<double>(Case("fuzzy", "defaults"), "data");
        FuzzyCMeans<double> Fit(int? starts, int? seed)
        {
            var model = new FuzzyCMeans<double>(new FuzzyCMeansOptions<double> { NumClusters = 6, NumInitializations = starts, Seed = seed });
            model.Train(data);
            return model;
        }

        for (int seed = 0; seed < 10; seed++) Assert.True(Objective(Fit(null, seed), data) <= Objective(Fit(1, seed), data));
        var first = Fit(2, null);
        Assert.Equal(first.MembershipMatrix.ToArray(), Fit(2, first.UsedSeed).MembershipMatrix.ToArray());
    }

    [Fact(Timeout = 120000)]
    public async Task NotConverged_IsReported()
    {
        await Task.Yield();
        Assert.Contains("did not converge", Assert.Single(((ITrainingNoticeSource)Fit<double>(Case("fuzzy", "few-iterations"))).TrainingNotices));
        Assert.Empty(((ITrainingNoticeSource)Fit<double>(Case("fuzzy", "defaults"))).TrainingNotices);
    }

    [Fact(Timeout = 120000)]
    public async Task SavedLoadedAndCloned_PredictTheSame()
    {
        await Task.Yield();
        var reference = Case("fuzzy", "manhattan");
        var other = Matrix<double>(reference, "other");
        var model = Fit<double>(reference);
        var loaded = new FuzzyCMeans<double>();
        loaded.Deserialize(model.Serialize());
        var clone = Assert.IsType<FuzzyCMeans<double>>(model.DeepCopy());
        Assert.Equal(model.PredictMembership(other).ToArray(), loaded.PredictMembership(other).ToArray());
        Assert.Equal(model.PredictMembership(other).ToArray(), clone.PredictMembership(other).ToArray());
        Assert.Equal(model.Predict(other).ToArray(), loaded.Predict(other).ToArray());
        Assert.Equal(model.PartitionCoefficient, loaded.PartitionCoefficient);
        // The rows can be worked out from their memberships, so the file leaves those out and reading them says so.
        Assert.Contains("SaveTrainingRows", Assert.Throws<InvalidOperationException>(() => loaded.MembershipMatrix).Message);
    }

    [Fact(Timeout = 120000)]
    public async Task BuiltSavedAndLoaded_PredictsTheSame()
    {
        await Task.Yield();
        var reference = Case("fuzzy", "defaults");
        var result = new AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigureModel(new FuzzyCMeans<double>(Options<double>(reference))).Build(Matrix<double>(reference, "data"));
        var loaded = new AiModelResult<double, Matrix<double>, Vector<double>>();
        loaded.Deserialize(result.Serialize());
        var other = Matrix<double>(reference, "other");
        Assert.Equal(HardLabels(reference, "otherMemberships"), Labels(result.Predict(other)));
        Assert.Equal(result.Predict(other).ToArray(), loaded.Predict(other).ToArray());
    }

    [Fact(Timeout = 120000)]
    public async Task InvalidSettingsAndData_AreRejected()
    {
        await Task.Yield();
        var data = Matrix<double>(Case("fuzzy", "defaults"), "data");
        void Rejects(FuzzyCMeansOptions<double> options, Matrix<double> x)
            => Assert.ThrowsAny<ArgumentException>(() => new FuzzyCMeans<double>(options).Train(x));

        Assert.Throws<ArgumentOutOfRangeException>(() => new FuzzyCMeansOptions<double> { Fuzziness = 1 });
        Assert.Throws<ArgumentOutOfRangeException>(() => new FuzzyCMeansOptions<double> { Fuzziness = double.NaN });
        Rejects(new() { NumClusters = 0 }, data);
        Rejects(new() { NumClusters = data.Rows + 1 }, data);
        Rejects(new() { MaxIterations = 0 }, data);
        Rejects(new() { Tolerance = double.NaN }, data);
        Rejects(new() { NumInitializations = 0 }, data);
        Rejects(new() { InitialMemberships = new Matrix<double>(2, 3) }, data);
        var withNaN = data.Clone();
        withNaN[3, 1] = double.NaN;
        Rejects(new(), withNaN);
    }

    private static double Objective(FuzzyCMeans<double> model, Matrix<double> data)
    {
        var centers = model.ClusterCenters ?? throw new InvalidOperationException("no centers");
        var distances = new EuclideanDistance<double>().ComputePairwise(data, centers);
        var memberships = model.PredictMembership(data);
        double objective = 0;
        for (int i = 0; i < data.Rows; i++)
        {
            for (int c = 0; c < centers.Rows; c++) objective += Math.Pow(memberships[i, c] * distances[i, c], 2);
        }

        return objective;
    }

    private static int[] HardLabels(JToken reference, string field)
    {
        var memberships = Matrix<double>(reference, field);
        return Enumerable.Range(0, memberships.Rows).Select(row => Array.IndexOf(memberships.GetRow(row).ToArray(), memberships.GetRow(row).ToArray().Max())).ToArray();
    }

    private static void AssertMatches<T>(string name, double tolerance)
    {
        var reference = Case("fuzzy", name);
        var model = Fit<T>(reference);
        Assert.Equal(Integer(reference, "iterations"), model.NumIterations);
        AssertClose(reference, "centers", model.ClusterCenters ?? throw new InvalidOperationException("no centers"), tolerance);
        AssertClose(reference, "memberships", model.MembershipMatrix, tolerance);
        AssertClose(reference, "otherMemberships", model.PredictMembership(Matrix<T>(reference, "other")), tolerance);
        Assert.InRange(model.PartitionCoefficient - Number(reference, "coefficient"), -tolerance, tolerance);
        Assert.Equal(HardLabels(reference, "memberships"), Labels(model.Labels));
        Assert.Equal(HardLabels(reference, "otherMemberships"), Labels(model.Predict(Matrix<T>(reference, "other"))));
    }

    private static void AssertClose<T>(JToken reference, string field, Matrix<T> actual, double tolerance)
    {
        var expected = Matrix<double>(reference, field);
        var ops = MathHelper.GetNumericOperations<T>();
        Assert.Equal((expected.Rows, expected.Columns), (actual.Rows, actual.Columns));
        for (int i = 0; i < expected.Rows; i++)
        {
            for (int j = 0; j < expected.Columns; j++) Assert.InRange(ops.ToDouble(actual[i, j]) - expected[i, j], -tolerance, tolerance);
        }
    }

    private static FuzzyCMeans<T> Fit<T>(JToken reference)
    {
        var model = new FuzzyCMeans<T>(Options<T>(reference));
        model.Train(Matrix<T>(reference, "data"));
        return model;
    }

    private static FuzzyCMeansOptions<T> Options<T>(JToken reference) => new()
    {
        NumClusters = Integer(reference, "clusters"),
        Fuzziness = Number(reference, "fuzziness"),
        Tolerance = Number(reference, "tolerance"),
        MaxIterations = Integer(reference, "maxIterations"),
        InitialMemberships = Matrix<T>(reference, "start"),
        DistanceMetric = Field(reference, "metric").Value<string>() == "cityblock" ? new ManhattanDistance<T>() : null
    };
}
