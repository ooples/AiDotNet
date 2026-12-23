using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.Clustering.Density;
using AiDotNet.Clustering.DistanceMetrics;
using AiDotNet.Clustering.Options;
using AiDotNet.Models.Results;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using Newtonsoft.Json.Linq;
using Xunit;
using static AiDotNet.Tests.IntegrationTests.Clustering.ClassicalUnsupervisedReference;

namespace AiDotNet.Tests.IntegrationTests.Clustering;

/// <summary>
/// Mean shift against scikit-learn 1.10.0, with every search algorithm.
/// </summary>
public class MeanShiftScikitLearnTests
{
    private static readonly NeighborAlgorithm[] Algorithms =
        { NeighborAlgorithm.Auto, NeighborAlgorithm.KDTree, NeighborAlgorithm.BallTree, NeighborAlgorithm.BruteForce };

    public static IEnumerable<object[]> Cases => ClassicalUnsupervisedReference.Names("meanShift");

    [Theory(Timeout = 120000)]
    [MemberData(nameof(Cases))]
    public async Task EveryOption_MatchesScikitLearn_Double(string name)
    {
        await Task.Yield();
        foreach (var algorithm in Algorithms) AssertMatches<double>(name, algorithm, 1e-9);
    }

    [Theory(Timeout = 120000)]
    [MemberData(nameof(Cases))]
    public async Task EveryOption_MatchesScikitLearn_Float(string name)
    {
        await Task.Yield();
        AssertMatches<float>(name, NeighborAlgorithm.Auto, 1e-5);
    }

    [Fact]
    public void Defaults_AreThoseOfScikitLearn()
    {
        var options = new MeanShiftOptions<double>();
        Assert.Null(options.Bandwidth);
        Assert.Null(options.Seeds);
        Assert.Equal(0.3, options.BandwidthQuantile);
        Assert.False(options.BinSeeding);
        Assert.True(options.ClusterAll);
        Assert.Equal(1, options.MinBinFrequency);
        Assert.Equal(300, options.MaxIterations);
        Assert.Equal(1e-3, options.Tolerance);
        Assert.Equal(1, options.NumJobs);
        Assert.Equal(30, options.LeafSize);
    }

    [Fact(Timeout = 120000)]
    public async Task ThreadsAndLeafSize_DoNotChangeTheResult()
    {
        await Task.Yield();
        var data = Matrix<double>(Case("meanShift", "bandwidth"), "data");
        double[] Fit(int jobs, int leafSize)
        {
            var model = new MeanShift<double>(new MeanShiftOptions<double> { Bandwidth = 2, NumJobs = jobs, LeafSize = leafSize });
            model.Train(data);
            return model.ClusterCenters?.ToArray() ?? Array.Empty<double>();
        }

        var expected = Fit(1, 30);
        Assert.Equal(expected, Fit(3, 30));
        Assert.Equal(expected, Fit(-1, 30));
        var otherLeaves = Fit(1, 2);
        Assert.Equal(expected.Length, otherLeaves.Length);
        for (int i = 0; i < expected.Length; i++) Assert.Equal(expected[i], otherLeaves[i], 10);
    }

    [Fact(Timeout = 120000)]
    public async Task MergeThreshold_AndTolerance_Work()
    {
        await Task.Yield();
        var data = Matrix<double>(Case("meanShift", "bandwidth"), "data");
        int Clusters(double? merge)
        {
            var model = new MeanShift<double>(new MeanShiftOptions<double> { Bandwidth = 2, ClusterMergeThreshold = merge });
            model.Train(data);
            return model.NumClusters;
        }

        Assert.Equal(1, Clusters(100));
        Assert.True(Clusters(0) > Clusters(null));

        // A tolerance of one bandwidth stops every point after its first move.
        var loose = new MeanShift<double>(new MeanShiftOptions<double> { Bandwidth = 2, Tolerance = 1 });
        var once = new MeanShift<double>(new MeanShiftOptions<double> { Bandwidth = 2, MaxIterations = 0 });
        loose.Train(data);
        once.Train(data);
        Assert.Equal(once.ClusterCenters?.ToArray(), loose.ClusterCenters?.ToArray());
    }

    [Fact(Timeout = 120000)]
    public async Task OtherMetrics_GiveTheSameWithATreeAsWithoutOne()
    {
        await Task.Yield();
        var data = Matrix<double>(Case("meanShift", "bandwidth"), "data");
        foreach (var algorithm in new[] { NeighborAlgorithm.KDTree, NeighborAlgorithm.BallTree })
        {
            var models = new[] { algorithm, NeighborAlgorithm.BruteForce }.Select(search =>
            {
                var model = new MeanShift<double>(new MeanShiftOptions<double>
                {
                    Bandwidth = 3, Algorithm = search, DistanceMetric = new ManhattanDistance<double>()
                });
                model.Train(data);
                return model;
            }).ToArray();
            Assert.Equal(Labels(models[1].Labels), Labels(models[0].Labels));
        }
    }

    [Fact(Timeout = 120000)]
    public async Task SavedLoadedAndCloned_PredictTheSame()
    {
        await Task.Yield();
        var reference = Case("meanShift", "noise");
        var model = new MeanShift<double>(Options<double>(reference));
        model.Train(Matrix<double>(reference, "data"));
        var loaded = new MeanShift<double>();
        loaded.Deserialize(model.Serialize());
        var clone = Assert.IsType<MeanShift<double>>(model.DeepCopy());
        var other = Matrix<double>(reference, "other");
        Assert.Equal(model.Predict(other).ToArray(), loaded.Predict(other).ToArray());
        Assert.Equal(model.Predict(other).ToArray(), clone.Predict(other).ToArray());
        Assert.Equal(model.Bandwidth, loaded.Bandwidth);
    }

    [Fact(Timeout = 120000)]
    public async Task BuiltSavedAndLoaded_PredictsTheSame()
    {
        await Task.Yield();
        var reference = Case("meanShift", "bandwidth");
        var result = new AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigureModel(new MeanShift<double>(Options<double>(reference))).Build(Matrix<double>(reference, "data"));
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
        var data = Matrix<double>(Case("meanShift", "bandwidth"), "data");
        void Rejects(MeanShiftOptions<double> options, Matrix<double> x)
            => Assert.ThrowsAny<ArgumentException>(() => new MeanShift<double>(options).Train(x));

        Rejects(new() { Bandwidth = 0 }, data);
        Rejects(new() { Bandwidth = double.NaN }, data);
        Rejects(new() { BandwidthQuantile = 1.5 }, data);
        Rejects(new() { ClusterMergeThreshold = -1 }, data);
        Rejects(new() { MinBinFrequency = 0 }, data);
        Rejects(new() { Tolerance = -1 }, data);
        Rejects(new() { MaxIterations = -1 }, data);
        Rejects(new() { NumJobs = 0 }, data);
        Rejects(new() { Seeds = new Matrix<double>(2, 5) }, data);
        Rejects(new(), new Matrix<double>(0, 2));
        Rejects(new(), new Matrix<double>(10, 2)); // all rows equal: no bandwidth can be estimated
        var withNaN = data.Clone();
        withNaN[3, 1] = double.NaN;
        Rejects(new(), withNaN);

        // No row is near the only starting point.
        var far = new Matrix<double>(1, data.Columns);
        far[0, 0] = 1000;
        Assert.Throws<InvalidOperationException>(
            () => new MeanShift<double>(new MeanShiftOptions<double> { Bandwidth = 1, Seeds = far }).Train(data));
    }

    private static void AssertMatches<T>(string name, NeighborAlgorithm algorithm, double tolerance)
    {
        var reference = Case("meanShift", name);
        var options = Options<T>(reference);
        options.Algorithm = algorithm;
        var model = new MeanShift<T>(options);
        model.Train(Matrix<T>(reference, "data"));

        double bandwidth = Number(reference, "bandwidth");
        Assert.True(Math.Abs(bandwidth - MathHelper.GetNumericOperations<T>().ToDouble(model.Bandwidth)) <= tolerance * bandwidth);
        AssertClose(Matrix<double>(reference, "centers"), model.ClusterCenters, tolerance, "centers");
        Assert.Equal(Integers(reference, "labels"), Labels(model.Labels));
        Assert.Equal(Integers(reference, "otherLabels"), Labels(model.Predict(Matrix<T>(reference, "other"))));
    }

    private static MeanShiftOptions<T> Options<T>(JToken reference)
    {
        var options = new MeanShiftOptions<T> { BandwidthQuantile = Number(reference, "quantile") };
        var given = (JObject)Field(reference, "options");
        foreach (var option in given.Properties())
        {
            switch (option.Name)
            {
                case "bandwidth": options.Bandwidth = option.Value.Value<double>(); break;
                case "bin_seeding": options.BinSeeding = option.Value.Value<bool>(); break;
                case "min_bin_freq": options.MinBinFrequency = option.Value.Value<int>(); break;
                case "cluster_all": options.ClusterAll = option.Value.Value<bool>(); break;
                case "max_iter": options.MaxIterations = option.Value.Value<int>(); break;
                case "seeds": options.Seeds = Matrix<T>(given, "seeds"); break;
                default: throw new ArgumentOutOfRangeException(nameof(reference), option.Name, "Unknown option.");
            }
        }

        return options;
    }
}
