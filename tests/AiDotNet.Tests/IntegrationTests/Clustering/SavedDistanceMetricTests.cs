using System;
using System.Collections.Generic;
using System.Threading.Tasks;
using AiDotNet.Clustering.DistanceMetrics;
using AiDotNet.Clustering.Hierarchical;
using AiDotNet.Clustering.Options;
using AiDotNet.Clustering.Partitioning;
using AiDotNet.Interfaces;
using AiDotNet.Models;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using static AiDotNet.Tests.IntegrationTests.Clustering.ClassicalUnsupervisedReference;

namespace AiDotNet.Tests.IntegrationTests.Clustering;

/// <summary>A clusterer loaded into an instance with default options still measures by the metric it was trained with.</summary>
public class SavedDistanceMetricTests
{
    [Theory(Timeout = 120000)]
    [InlineData("BIRCH")]
    [InlineData("CURE")]
    [InlineData("BisectingKMeans")]
    [InlineData("KMeans")]
    [InlineData("KMedoids")]
    public async Task LoadedModel_KeepsItsMetric(string name)
    {
        await Task.Yield();
        var data = Matrix<double>(Case("cure", "four"), "data");
        var other = Matrix<double>(Case("cure", "defaults"), "data");
        for (int i = 0; i < other.Rows; i++) other[i, 0] = 5 - other[i, 0];
        var model = Create(name, trained: true);
        model.Train(data, new Vector<double>(data.Rows));
        var loaded = Create(name, trained: false);
        loaded.Deserialize(model.Serialize());

        Assert.IsType<ChebyshevDistance<double>>(((ClusteringOptions<double>)((IConfigurableModel<double>)loaded).GetOptions()).DistanceMetric);
        Assert.Equal(model.Predict(other).ToArray(), loaded.Predict(other).ToArray());
    }

    [Fact]
    public void FileWithoutAMetric_Warns_UnlessTheInstanceHasOne()
    {
        string[] Load(ClusteringOptions<double> options)
        {
            var warnings = new List<string>();
            var state = new ModelStateRegistry<double>();
            DistanceMetricState.Declare(state, () => options, warnings.Add);
            state.RestoreAbsent(restoreAfterParameters: null);
            return warnings.ToArray();
        }

        Assert.Contains("does not say which distance metric", Assert.Single(Load(new BIRCHOptions<double>())));
        var given = new BIRCHOptions<double> { DistanceMetric = new ManhattanDistance<double>() };
        Assert.Empty(Load(given));
        Assert.IsType<ManhattanDistance<double>>(given.DistanceMetric);
    }

    private static IFullModel<double, Matrix<double>, Vector<double>> Create(string name, bool trained)
    {
        var metric = trained ? new ChebyshevDistance<double>() : null;
        return name switch
        {
            "BIRCH" => new BIRCH<double>(new BIRCHOptions<double> { DistanceMetric = metric }),
            "CURE" => new CURE<double>(new CUREOptions<double> { DistanceMetric = metric }),
            "BisectingKMeans" => new BisectingKMeans<double>(new BisectingKMeansOptions<double> { DistanceMetric = metric }),
            "KMeans" => new KMeans<double>(new KMeansOptions<double> { DistanceMetric = metric }),
            "KMedoids" => new KMedoids<double>(new KMedoidsOptions<double> { DistanceMetric = metric }),
            _ => throw new ArgumentOutOfRangeException(nameof(name), name, "Unknown model.")
        };
    }
}
