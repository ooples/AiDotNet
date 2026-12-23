using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.Clustering.Density;
using AiDotNet.Clustering.DistanceMetrics;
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
/// OPTICS against scikit-learn 1.10.0: the ordering, reachabilities, core distances, predecessors, all clusters of the
/// ξ method and the labels, on columns with different scales and with every search algorithm.
/// </summary>
public class OpticsScikitLearnTests
{
    public static IEnumerable<object[]> Cases => ClassicalUnsupervisedReference.Names("optics");

    [Theory(Timeout = 120000)]
    [MemberData(nameof(Cases))]
    public async Task EveryOption_MatchesScikitLearn_Double(string name)
    {
        await Task.Yield();
        var algorithms = name == "cosine"
            ? new[] { NeighborAlgorithm.Auto, NeighborAlgorithm.BruteForce }
            : new[] { NeighborAlgorithm.Auto, NeighborAlgorithm.KDTree, NeighborAlgorithm.BallTree, NeighborAlgorithm.BruteForce };
        foreach (var algorithm in algorithms)
        {
            var reference = Case("optics", name);
            var model = Fit<double>(reference, algorithm);
            Assert.Equal(Integers(reference, "ordering"), model.Ordering);
            Assert.Equal(Integers(reference, "predecessor"), model.Predecessors);
            AssertDistances((JArray)Field(reference, "reachability"), model.ReachabilityDistances, 1e-12);
            AssertDistances((JArray)Field(reference, "core"), model.CoreDistances, 1e-12);
            Assert.Equal(Integers(reference, "labels"), Labels(model.Labels));
            var hierarchy = Has(reference, "hierarchy")
                ? Field(reference, "hierarchy").Select(pair => (pair.First?.Value<int>() ?? -1, pair.Last?.Value<int>() ?? -1)).ToArray()
                : Array.Empty<(int, int)>();
            Assert.Equal(hierarchy, model.ClusterHierarchy);
        }
    }

    [Theory(Timeout = 120000)]
    [MemberData(nameof(Cases))]
    public async Task EveryOption_MatchesScikitLearn_Float(string name)
    {
        await Task.Yield();
        var reference = Case("optics", name);
        var model = Fit<float>(reference, NeighborAlgorithm.Auto);
        Assert.Equal(Integers(reference, "labels"), Labels(model.Labels));
        AssertDistances((JArray)Field(reference, "reachability"), model.ReachabilityDistances, 1e-5);
    }

    [Fact]
    public void Defaults_AreThoseOfScikitLearn()
    {
        var options = new OPTICSOptions<double>();
        Assert.Equal(5, options.MinSamples);
        Assert.Equal(double.PositiveInfinity, options.MaxEpsilon);
        Assert.Equal(OPTICSExtractionMethod.Xi, options.ExtractionMethod);
        Assert.Equal(0.05, options.Xi);
        Assert.Null(options.MinClusterSize);
        Assert.Equal(0, options.MinClusterSizeFraction);
        Assert.Null(options.ClusterEpsilon);
        Assert.True(options.PredecessorCorrection);
        Assert.Equal(NeighborAlgorithm.Auto, options.Algorithm);
        Assert.Equal(30, options.LeafSize);
        Assert.Equal(1, options.NumJobs);
    }

    [Fact(Timeout = 120000)]
    public async Task Threads_DoNotChangeTheResult_AndExtractionAtEpsilonEqualsAFit()
    {
        await Task.Yield();
        var data = Matrix<double>(Case("optics", "defaults"), "data");
        var one = new OPTICS<double>();
        var many = new OPTICS<double>(new OPTICSOptions<double> { NumJobs = -1 });
        one.Train(data);
        many.Train(data);
        Assert.Equal(one.Ordering, many.Ordering);
        Assert.Equal(one.ReachabilityDistances.ToArray(), many.ReachabilityDistances.ToArray());
        Assert.Equal(Integers(Case("optics", "dbscan"), "labels"), Labels(one.ExtractClustersAtEpsilon(4.0)));
        Assert.Equal(one.Ordering, one.GetReachabilityPlot().Select(point => point.Index));
    }

    [Fact(Timeout = 120000)]
    public async Task AllNoise_IsReported()
    {
        await Task.Yield();
        ITrainingNoticeSource noise = Fit<double>(Case("optics", "all-noise"), NeighborAlgorithm.Auto);
        ITrainingNoticeSource clusters = Fit<double>(Case("optics", "defaults"), NeighborAlgorithm.Auto);
        Assert.Contains("every row is noise", Assert.Single(noise.TrainingNotices));
        Assert.Empty(clusters.TrainingNotices);
    }

    [Fact(Timeout = 120000)]
    public async Task SavedLoadedAndCloned_PredictTheSame()
    {
        await Task.Yield();
        var reference = Case("optics", "defaults");
        var model = Fit<double>(reference, NeighborAlgorithm.Auto);
        var loaded = new OPTICS<double>();
        loaded.Deserialize(model.Serialize());
        var clone = Assert.IsType<OPTICS<double>>(model.DeepCopy());
        var other = Matrix<double>(Case("optics", "duplicates"), "data") * 1.01;
        var expected = model.Predict(other).ToArray();
        Assert.Contains(expected, label => label >= 0);
        Assert.Contains(expected, label => label < 0);
        Assert.Equal(expected, loaded.Predict(other).ToArray());
        Assert.Equal(expected, clone.Predict(other).ToArray());
        Assert.Equal(model.ClusterHierarchy, loaded.ClusterHierarchy);
    }

    [Fact(Timeout = 120000)]
    public async Task BuiltSavedAndLoaded_PredictsTheSame()
    {
        await Task.Yield();
        var data = Matrix<double>(Case("optics", "defaults"), "data");
        var result = new AiModelBuilder<double, Matrix<double>, Vector<double>>().ConfigureModel(new OPTICS<double>()).Build(data);
        var loaded = new AiModelResult<double, Matrix<double>, Vector<double>>();
        loaded.Deserialize(result.Serialize());
        var other = data * 1.01;
        Assert.Equal(result.Predict(other).ToArray(), loaded.Predict(other).ToArray());
    }

    [Fact(Timeout = 120000)]
    public async Task InvalidSettingsAndData_AreRejected()
    {
        await Task.Yield();
        var data = Matrix<double>(Case("optics", "defaults"), "data");
        void Rejects(OPTICSOptions<double> options, Matrix<double> x)
            => Assert.ThrowsAny<ArgumentException>(() => new OPTICS<double>(options).Train(x));

        Rejects(new() { MinSamples = 1 }, data);
        Rejects(new() { MinSamples = data.Rows + 1 }, data);
        Rejects(new() { MaxEpsilon = double.NaN }, data);
        Rejects(new() { Xi = 1 }, data);
        Rejects(new() { MinClusterSizeFraction = 1.1 }, data);
        Rejects(new() { MinClusterSize = 1 }, data);
        Rejects(new() { MinClusterSize = 5, MinClusterSizeFraction = 0.1 }, data);
        Rejects(new() { MaxEpsilon = 1, ClusterEpsilon = 2 }, data);
        Rejects(new() { NumJobs = 0 }, data);
        var withNaN = data.Clone();
        withNaN[3, 1] = double.NaN;
        Rejects(new(), withNaN);

        var limited = new OPTICS<double>(new OPTICSOptions<double> { MaxEpsilon = 5 });
        limited.Train(data);
        Assert.Throws<ArgumentException>(() => limited.ExtractClustersAtEpsilon(6));
    }

    private static void AssertDistances<T>(JArray expected, Vector<T> actual, double tolerance)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        Assert.Equal(expected.Count, actual.Length);
        for (int i = 0; i < actual.Length; i++)
        {
            double value = ops.ToDouble(actual[i]);
            if (expected[i].Type == JTokenType.Null) Assert.Equal(double.PositiveInfinity, value);
            else Assert.True(Math.Abs(expected[i].Value<double>() - value) <= tolerance * Math.Max(1, value), $"row {i}: {expected[i]} and {value}");
        }
    }

    private static OPTICS<T> Fit<T>(JToken reference, NeighborAlgorithm algorithm)
    {
        var options = new OPTICSOptions<T> { Algorithm = algorithm };
        foreach (var option in ((JObject)Field(reference, "options")).Properties())
        {
            switch (option.Name)
            {
                case "min_samples": options.MinSamples = option.Value.Value<int>(); break;
                case "max_eps": options.MaxEpsilon = option.Value.Value<double>(); break;
                case "xi": options.Xi = option.Value.Value<double>(); break;
                case "eps": options.ClusterEpsilon = option.Value.Value<double>(); break;
                case "predecessor_correction": options.PredecessorCorrection = option.Value.Value<bool>(); break;
                case "cluster_method": options.ExtractionMethod = OPTICSExtractionMethod.DbscanStyle; break;
                case "min_cluster_size" when option.Value.Type == JTokenType.Integer: options.MinClusterSize = option.Value.Value<int>(); break;
                case "min_cluster_size": options.MinClusterSizeFraction = option.Value.Value<double>(); break;
                case "metric":
                    options.DistanceMetric = option.Value.Value<string>() switch
                    {
                        "manhattan" => new ManhattanDistance<T>(),
                        "chebyshev" => new ChebyshevDistance<T>(),
                        "cosine" => new CosineDistance<T>(),
                        _ => throw new ArgumentOutOfRangeException(nameof(reference), option.Value, "Unknown metric.")
                    };
                    break;
                default: throw new ArgumentOutOfRangeException(nameof(reference), option.Name, "Unknown option.");
            }
        }

        var model = new OPTICS<T>(options);
        model.Train(Matrix<T>(reference, "data"));
        return model;
    }
}
