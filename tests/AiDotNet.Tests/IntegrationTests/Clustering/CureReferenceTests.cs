using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.Clustering.DistanceMetrics;
using AiDotNet.Clustering.Hierarchical;
using AiDotNet.Clustering.Options;
using AiDotNet.Interfaces;
using AiDotNet.Models.Results;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using Newtonsoft.Json.Linq;
using Xunit;
using static AiDotNet.Tests.IntegrationTests.Clustering.ClassicalUnsupervisedReference;

namespace AiDotNet.Tests.IntegrationTests.Clustering;

/// <summary>
/// CURE against pyclustering 0.10.1.2, made to always merge the closest pair as the paper does, and the steps of the paper
/// that pyclustering does not have.
/// </summary>
public class CureReferenceTests
{
    public static IEnumerable<object[]> Cases => ClassicalUnsupervisedReference.Names("cure");

    [Theory(Timeout = 120000)]
    [MemberData(nameof(Cases))]
    public async Task EveryOption_MatchesPyclustering_Double(string name)
    {
        await Task.Yield();
        AssertMatches<double>(name);
    }

    [Theory(Timeout = 120000)]
    [MemberData(nameof(Cases))]
    public async Task EveryOption_MatchesPyclustering_Float(string name)
    {
        await Task.Yield();
        AssertMatches<float>(name);
    }

    [Fact]
    public void Defaults_AreThoseOfThePaper()
    {
        var options = new CUREOptions<double>();
        Assert.Equal(10, options.NumRepresentatives);
        Assert.Equal(0.3, options.ShrinkFactor);
        Assert.False(options.UsePartitioning);
        Assert.Equal(3, options.PartitionReduction);
        Assert.Equal(5, options.MaxOutlierGroupSize);
        Assert.True(options.RemoveOutliers);
        Assert.Equal(1, options.SampleFraction);
    }

    [Theory(Timeout = 120000)]
    [InlineData(1.0, true)]
    [InlineData(0.5, false)]
    [InlineData(0.5, true)]
    public async Task SamplesAndPartitions_FindSeparatedGroups_AndRepeatWithTheUsedSeed(double sample, bool partitions)
    {
        await Task.Yield();
        var (data, groups) = Groups(outliers: 0);
        CURE<double> Fit(int? seed)
        {
            var model = new CURE<double>(new CUREOptions<double>
            {
                NumClusters = 3, SampleFraction = sample, UsePartitioning = partitions, NumPartitions = 3, Seed = seed
            });
            model.Train(data);
            return model;
        }

        for (int run = 0; run < 5; run++)
        {
            var model = Fit(null);
            Assert.Equal(groups, Labels(model.Labels));
            Assert.Equal(model.Predict(data).ToArray(), Fit(model.UsedSeed).Predict(data).ToArray());
        }
    }

    [Theory(Timeout = 120000)]
    [InlineData(false)]
    [InlineData(true)]
    public async Task RemoveOutliers_KeepsTheGroups_WhereOutliersOtherwiseGetTheirOwnCluster(bool partitions)
    {
        await Task.Yield();
        var (data, groups) = Groups(outliers: 2);
        var plain = new CURE<double>(new CUREOptions<double> { NumClusters = 3, RemoveOutliers = false });
        plain.Train(data);
        Assert.NotEqual(groups.Take(150), Labels(plain.Labels).Take(150));

        var model = new CURE<double>(new CUREOptions<double>
        {
            NumClusters = 3, UsePartitioning = partitions, NumPartitions = 2, Seed = 4
        });
        model.Train(data);
        Assert.Equal(groups.Take(150), Labels(model.Labels).Take(150));
        Assert.All(Labels(model.Labels), label => Assert.InRange(label, 0, 2));
        Assert.Empty(((ITrainingNoticeSource)plain).TrainingNotices);
        // Rows at the edge of a group that are still alone after the first step count as outliers too.
        var removed = System.Text.RegularExpressions.Regex.Match(
            Assert.Single(((ITrainingNoticeSource)model).TrainingNotices), @"^CURE removed (\d+) rows as outliers");
        Assert.True(removed.Success);
        Assert.InRange(int.Parse(removed.Groups[1].Value), 2, data.Rows - 3);

        // A loaded model has no training rows, so it labels the removed ones as new rows: with the same result.
        var loaded = new CURE<double>();
        loaded.Deserialize(model.Serialize());
        Assert.Equal(Labels(model.Labels).Skip(150), Labels(loaded.Predict(data)).Skip(150));
        Assert.Single(((ITrainingNoticeSource)loaded).TrainingNotices);
    }

    [Fact(Timeout = 120000)]
    public async Task OtherMetrics_AreUsed()
    {
        await Task.Yield();
        // Two directions: the cosine distance separates them, the Euclidean distance separates short from long.
        var data = new Matrix<double>(new[,] { { 1.0, 0.02 }, { 50, 0.5 }, { 2, 0.01 }, { 0.02, 1.0 }, { 0.3, 50 }, { 0.01, 2 } });
        var model = new CURE<double>(new CUREOptions<double> { NumClusters = 2, RemoveOutliers = false, DistanceMetric = new CosineDistance<double>() });
        model.Train(data);
        Assert.Equal(new[] { 0, 0, 0, 1, 1, 1 }, Labels(model.Labels));
    }

    [Fact(Timeout = 120000)]
    public async Task Duplicates_AndAsManyClustersAsRows_Work()
    {
        await Task.Yield();
        var data = new Matrix<double>(new[,] { { 1.0, 1 }, { 1, 1 }, { 1, 1 }, { 4, 4 }, { 4, 4 }, { 9, 9 } });
        var model = new CURE<double>(new CUREOptions<double> { NumClusters = 3 });
        model.Train(data);
        Assert.Equal(new[] { 0, 0, 0, 1, 1, 2 }, Labels(model.Labels));

        var single = new CURE<double>(new CUREOptions<double> { NumClusters = 6 });
        single.Train(data);
        Assert.Equal(Enumerable.Range(0, 6), Labels(single.Labels));
    }

    [Fact(Timeout = 120000)]
    public async Task SavedLoadedAndCloned_PredictTheSame()
    {
        await Task.Yield();
        var data = Matrix<double>(Case("cure", "four"), "data");
        var other = Matrix<double>(Case("cure", "moons"), "data");
        var model = new CURE<double>(new CUREOptions<double> { NumClusters = 4, Seed = 3 });
        model.Train(data);
        var loaded = new CURE<double>();
        loaded.Deserialize(model.Serialize());
        var clone = Assert.IsType<CURE<double>>(model.DeepCopy());

        Assert.Equal(model.Predict(other).ToArray(), loaded.Predict(other).ToArray());
        Assert.Equal(model.Predict(other).ToArray(), clone.Predict(other).ToArray());
        Assert.Equal(model.Predict(data).ToArray(), clone.Predict(data).ToArray());
        Assert.Equal(3, loaded.UsedSeed);
        Assert.Equal(model.ClusterCenters?.ToArray(), loaded.ClusterCenters?.ToArray());
    }

    [Fact(Timeout = 120000)]
    public async Task BuiltSavedAndLoaded_PredictsTheSame()
    {
        await Task.Yield();
        var data = Matrix<double>(Case("cure", "four"), "data");
        var other = Matrix<double>(Case("cure", "moons"), "data");
        var result = new AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigureModel(new CURE<double>(new CUREOptions<double> { NumClusters = 4 })).Build(data);
        var loaded = new AiModelResult<double, Matrix<double>, Vector<double>>();
        loaded.Deserialize(result.Serialize());
        Assert.Equal(result.Predict(other).ToArray(), loaded.Predict(other).ToArray());
    }

    [Fact(Timeout = 120000)]
    public async Task InvalidSettingsAndData_AreRejected()
    {
        await Task.Yield();
        var data = Matrix<double>(Case("cure", "four"), "data");
        void Rejects(CUREOptions<double> options, Matrix<double> x)
            => Assert.Throws<ArgumentException>(() => new CURE<double>(options).Train(x));

        Rejects(new() { NumClusters = 0 }, data);
        Rejects(new() { NumClusters = data.Rows + 1 }, data);
        Rejects(new() { NumRepresentatives = 0 }, data);
        Rejects(new() { ShrinkFactor = 1.1 }, data);
        Rejects(new() { ShrinkFactor = double.NaN }, data);
        Rejects(new() { SampleFraction = 0 }, data);
        Rejects(new() { UsePartitioning = true, NumPartitions = 0 }, data);
        Rejects(new() { PartitionReduction = 1 }, data);
        Rejects(new() { RemoveOutliers = true, MaxOutlierGroupSize = 0 }, data);
        Rejects(new(), new Matrix<double>(0, 2));
        var withNaN = data.Clone();
        withNaN[3, 1] = double.NaN;
        Rejects(new(), withNaN);
    }

    // Three groups of 50 rows, far apart, then single rows farther away.
    private static (Matrix<double> Data, int[] Groups) Groups(int outliers)
    {
        var random = RandomHelper.CreateSeededRandom(7);
        var data = new Matrix<double>(150 + outliers, 2);
        var groups = new int[150 + outliers];
        for (int i = 0; i < 150; i++)
        {
            groups[i] = i / 50;
            data[i, 0] = groups[i] * 10 + random.NextDouble() * 3;
            data[i, 1] = random.NextDouble() * 3;
        }

        for (int i = 0; i < outliers; i++)
        {
            data[150 + i, 0] = 10;
            data[150 + i, 1] = i % 2 == 0 ? 60 : -60;
        }

        return (data, groups);
    }

    private static void AssertMatches<T>(string name)
    {
        var reference = Case("cure", name);
        var data = Matrix<T>(reference, "data");
        var model = new CURE<T>(new CUREOptions<T>
        {
            NumClusters = Integer(reference, "clusters"),
            NumRepresentatives = Integer(reference, "representatives"),
            ShrinkFactor = Number(reference, "shrink"),
            RemoveOutliers = false // pyclustering does not have it
        });
        model.Train(data);

        Assert.Equal(Integers(reference, "labels"), Labels(model.Labels));
        Assert.Equal(Integers(reference, "labels"), Labels(model.Predict(data)));

        // Each representative point of the reference belongs to its own cluster.
        var points = Field(reference, "points").Select(cluster => (JArray)cluster).ToArray();
        var rows = points.SelectMany(cluster => cluster).Select(point => point.Select(value => value.Value<double>()).ToArray()).ToArray();
        var owners = points.SelectMany((cluster, index) => Enumerable.Repeat(index, cluster.Count)).ToArray();
        var ops = MathHelper.GetNumericOperations<T>();
        var representatives = new Matrix<T>(rows.Length, data.Columns);
        for (int i = 0; i < rows.Length; i++)
        {
            for (int c = 0; c < data.Columns; c++) representatives[i, c] = ops.FromDouble(rows[i][c]);
        }

        Assert.Equal(owners, Labels(model.Predict(representatives)));
    }
}
