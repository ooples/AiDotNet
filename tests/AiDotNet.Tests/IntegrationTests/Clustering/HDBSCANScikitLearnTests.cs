using System.Threading.Tasks;
using AiDotNet.Clustering.Density;
using AiDotNet.Clustering.DistanceMetrics;
using AiDotNet.Clustering.Interfaces;
using AiDotNet.Clustering.Options;
using AiDotNet.Models.Results;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using Newtonsoft.Json.Linq;
using Xunit;
using static AiDotNet.Tests.IntegrationTests.Clustering.ClassicalUnsupervisedReference;

namespace AiDotNet.Tests.IntegrationTests.Clustering;

/// <summary>
/// HDBSCAN against scikit-learn 1.10.0. The outlier scores follow the definition of GLOSH on scikit-learn's tree; they
/// equal those of the hdbscan package 0.8.44.
/// </summary>
public class HDBSCANScikitLearnTests
{
    public static IEnumerable<object[]> Cases => Names("hdbscan");

    [Theory(Timeout = 120000)]
    [MemberData(nameof(Cases))]
    public async Task EveryOption_MatchesScikitLearn_Double(string name)
    {
        await Task.Yield();
        AssertMatches<double>(name, 1e-9);
    }

    [Theory(Timeout = 120000)]
    [MemberData(nameof(Cases))]
    public async Task EveryOption_MatchesScikitLearn_Float(string name)
    {
        await Task.Yield();
        AssertMatches<float>(name, 1e-4);
    }

    [Fact]
    public void Defaults_AreThoseOfScikitLearn()
    {
        var options = new HDBSCANOptions<double>();
        Assert.Equal(5, options.MinClusterSize);
        Assert.Null(options.MinSamples);
        Assert.Equal(HDBSCANClusterSelection.EOM, options.ClusterSelection);
        Assert.False(options.AllowSingleCluster);
        Assert.Equal(0.0, options.ClusterSelectionEpsilon);
        Assert.Equal(1.0, options.Alpha);
    }

    [Theory(Timeout = 120000)]
    [InlineData("defaults")]
    [InlineData("manhattan")]
    public async Task SavedLoadedAndCloned_IsTheSameModel(string name)
    {
        await Task.Yield();
        var model = Fit<double>(name);
        var fresh = Shifted(Matrix<double>(Case("hdbscan", name), "data"));

        var loaded = new HDBSCAN<double>();
        loaded.Deserialize(model.Serialize());
        var clone = Assert.IsType<HDBSCAN<double>>(model.DeepCopy());

        foreach (var other in new[] { loaded, clone })
        {
            Assert.Equal(model.Labels?.ToArray(), other.Labels?.ToArray());
            Assert.Equal(model.Probabilities, other.Probabilities);
            Assert.Equal(model.OutlierScores, other.OutlierScores);
            Assert.Equal(model.Predict(fresh).ToArray(), other.Predict(fresh).ToArray());
        }
    }

    [Fact(Timeout = 120000)]
    public async Task BuiltSavedAndLoaded_PredictsTheSame()
    {
        await Task.Yield();
        var data = Matrix<double>(Case("hdbscan", "defaults"), "data");
        var result = new AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigureModel(new HDBSCAN<double>()).Build(data);
        var loaded = new AiModelResult<double, Matrix<double>, Vector<double>>();
        loaded.Deserialize(result.Serialize());

        Assert.Equal(Numbers(Case("hdbscan", "defaults"), "labels"), result.Predict(data).ToArray());
        Assert.Equal(result.Predict(Shifted(data)).ToArray(), loaded.Predict(Shifted(data)).ToArray());
    }

    /// <summary>Copies of a row are at distance zero, which makes lambda infinite.</summary>
    [Fact(Timeout = 120000)]
    public async Task RepeatedRows_GiveFiniteResults()
    {
        await Task.Yield();
        var data = new Matrix<double>(24, 2);
        for (int i = 0; i < 24; i++)
        {
            data[i, 0] = i < 12 ? 0 : 5;
            data[i, 1] = i % 12 < 8 ? 1 : 1 + 0.1 * (i % 12);
        }

        var model = new HDBSCAN<double>();
        model.Train(data);

        Assert.Equal(2, model.NumClusters);
        Assert.All(model.Probabilities ?? Array.Empty<double>(), value => Assert.InRange(value, 0, 1));
        Assert.All(model.OutlierScores ?? Array.Empty<double>(), value => Assert.InRange(value, 0, 1));
        Assert.All(model.Predict(data).ToArray().Take(8), label => Assert.Equal(model.Predict(data)[0], label));
    }

    [Fact(Timeout = 120000)]
    public async Task InvalidSettingsAndData_AreRejected()
    {
        await Task.Yield();
        var data = Matrix<double>(Case("hdbscan", "no-cluster"), "data");
        void Rejects(HDBSCANOptions<double> options, Matrix<double> x)
            => Assert.Throws<ArgumentException>(() => new HDBSCAN<double>(options).Train(x));

        Rejects(new() { MinClusterSize = 1 }, data);
        Rejects(new() { MinSamples = 0 }, data);
        Rejects(new() { MinSamples = data.Rows + 1 }, data);
        Rejects(new() { Alpha = 0 }, data);
        Rejects(new() { ClusterSelectionEpsilon = -0.1 }, data);
        Rejects(new() { MinSamples = 1 }, data.GetSubMatrix(0, 0, 1, 2));
        var withNaN = data.Clone();
        withNaN[4, 1] = double.NaN;
        Rejects(new(), withNaN);
    }

    private static Matrix<double> Shifted(Matrix<double> data)
    {
        var fresh = data.Clone();
        for (int i = 0; i < fresh.Rows; i++) fresh[i, 0] += 0.137;
        return fresh;
    }

    private static void AssertMatches<T>(string name, double tolerance)
    {
        var reference = Case("hdbscan", name);
        var ops = MathHelper.GetNumericOperations<T>();
        var model = Fit<T>(name);
        var labels = Numbers(reference, "labels");

        Assert.Equal(labels, model.Labels?.ToArray().Select(ops.ToDouble).ToArray());
        Assert.Equal((int)labels.Max() + 1, model.NumClusters);
        AssertClose(Numbers(reference, "probabilities"), new Vector<T>(model.Probabilities ?? Array.Empty<T>()), tolerance, "probability");
        AssertClose(Numbers(reference, "outliers"), new Vector<T>(model.OutlierScores ?? Array.Empty<T>()), tolerance, "outlier score");
        if (model.NumClusters > 0) AssertClose(Matrix<double>(reference, "centers"), model.ClusterCenters, tolerance, "center");
    }

    private static HDBSCAN<T> Fit<T>(string name)
    {
        var reference = Case("hdbscan", name);
        var model = new HDBSCAN<T>(new HDBSCANOptions<T>
        {
            MinClusterSize = Integer(reference, "minClusterSize"),
            MinSamples = Has(reference, "minSamples") ? Integer(reference, "minSamples") : null,
            ClusterSelection = Text(reference, "selection") == "leaf" ? HDBSCANClusterSelection.Leaf : HDBSCANClusterSelection.EOM,
            Alpha = Number(reference, "alpha"),
            ClusterSelectionEpsilon = Number(reference, "epsilon"),
            AllowSingleCluster = Field(reference, "single").Value<bool>(),
            DistanceMetric = Text(reference, "metric") switch
            {
                "manhattan" => new ManhattanDistance<T>(),
                "chebyshev" => new ChebyshevDistance<T>(),
                "cosine" => new CosineDistance<T>(),
                _ => new EuclideanDistance<T>()
            }
        });
        model.Train(Matrix<T>(reference, "data"));
        return model;
    }
}
