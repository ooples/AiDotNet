using System;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.Clustering.Hierarchical;
using AiDotNet.Clustering.Options;
using AiDotNet.Clustering.Partitioning;
using AiDotNet.Clustering.Streaming;
using AiDotNet.Interfaces;
using AiDotNet.Models.Results;
using AiDotNet.Preprocessing.Scalers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using static AiDotNet.Tests.IntegrationTests.Clustering.ClassicalUnsupervisedReference;

namespace AiDotNet.Tests.IntegrationTests.Clustering;

/// <summary>
/// AiModelResult.PartialFit: every clusterer that can add rows does so after a build, a load and a copy.
/// </summary>
public class PartialFitAfterBuildTests
{
    private static readonly Matrix<double> Data = Matrix<double>(Case("birch", "in-parts"), "data");
    private static readonly Matrix<double> First = Rows(0, 120), Second = Rows(120, 40), Third = Rows(160, 40);

    public static TheoryData<string> Names => new() { "BIRCH", "MiniBatchKMeans", "OnlineKMeans" };

    [Theory(Timeout = 120000)]
    [MemberData(nameof(Names))]
    public async Task AddsRows_LikeTheModelItself(string name)
    {
        await Task.Yield();
        var result = Build(name, scaled: false);
        var model = Create(name);
        model.Train(First, new Vector<double>(First.Rows));
        ((IPartialFitModel<Matrix<double>>)model).PartialFit(Second);

        Assert.True(result.SupportsPartialFit);
        var before = result.Predict(Data).ToArray();
        result.PartialFit(Second);
        Assert.Equal(model.Predict(Data).ToArray(), result.Predict(Data).ToArray());
        if (name == "BIRCH") Assert.NotEqual(before, result.Predict(Data).ToArray());
    }

    [Theory(Timeout = 120000)]
    [MemberData(nameof(Names))]
    public async Task SavedAndCopiedResults_KeepTheAddedRows_AndCanAddMore(string name)
    {
        await Task.Yield();
        var result = Build(name, scaled: true);
        result.PartialFit(Second);

        var loaded = new AiModelResult<double, Matrix<double>, Vector<double>>();
        loaded.Deserialize(result.Serialize());
        var copy = Assert.IsType<AiModelResult<double, Matrix<double>, Vector<double>>>(result.DeepCopy());
        foreach (var other in new[] { loaded, copy })
        {
            Assert.Equal(result.Predict(Data).ToArray(), other.Predict(Data).ToArray());
            Assert.Equal(Centers(result), Centers(other));
        }

        foreach (var each in new[] { result, loaded, copy }) each.PartialFit(Third);
        foreach (var other in new[] { loaded, copy })
        {
            Assert.Equal(result.Predict(Data).ToArray(), other.Predict(Data).ToArray());
            Assert.Equal(Centers(result), Centers(other));
        }

        var again = new AiModelResult<double, Matrix<double>, Vector<double>>();
        again.Deserialize(loaded.Serialize());
        Assert.Equal(Centers(result), Centers(again));
    }

    [Theory(Timeout = 120000)]
    [MemberData(nameof(Names))]
    public async Task NewRows_GoThroughThePreprocessingOfTheBuild(string name)
    {
        await Task.Yield();
        var result = Build(name, scaled: true);
        result.PartialFit(Second);

        var scaler = new StandardScaler<double>();
        var first = scaler.FitTransform(First);
        var model = Create(name);
        model.Train(first, new Vector<double>(first.Rows));
        ((IPartialFitModel<Matrix<double>>)model).PartialFit(scaler.Transform(Second));
        Assert.Equal(model.Predict(scaler.Transform(Data)).ToArray(), result.Predict(Data).ToArray());
    }

    [Fact(Timeout = 120000)]
    public async Task ModelsThatCannotAddRows_SayWhichOnesCan()
    {
        await Task.Yield();
        var result = new AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigureModel(new KMeans<double>(new KMeansOptions<double> { NumClusters = 4 })).Build(First);
        Assert.False(result.SupportsPartialFit);
        Assert.Contains("BIRCH", Assert.Throws<NotSupportedException>(() => result.PartialFit(Second)).Message);
    }

    private static AiModelResult<double, Matrix<double>, Vector<double>> Build(string name, bool scaled)
    {
        var builder = new AiModelBuilder<double, Matrix<double>, Vector<double>>();
        if (scaled) builder.ConfigurePreprocessing(new StandardScaler<double>());
        return builder.ConfigureModel(Create(name)).Build(First);
    }

    private static IFullModel<double, Matrix<double>, Vector<double>> Create(string name) => name switch
    {
        "BIRCH" => new BIRCH<double>(new BIRCHOptions<double> { NumClusters = 4, Threshold = 0.4 }),
        "MiniBatchKMeans" => new MiniBatchKMeans<double>(new MiniBatchKMeansOptions<double> { NumClusters = 4, Seed = 5 }),
        "OnlineKMeans" => new OnlineKMeans<double>(new OnlineKMeansOptions<double> { NumClusters = 4, Seed = 5 }),
        _ => throw new ArgumentOutOfRangeException(nameof(name), name, "Unknown model.")
    };

    private static double[]? Centers(AiModelResult<double, Matrix<double>, Vector<double>> result)
        => ((AiDotNet.Clustering.Interfaces.IClustering<double>?)result.Model)?.ClusterCenters?.ToArray();

    private static Matrix<double> Rows(int start, int count) => Data.GetSubMatrix(start, 0, count, Data.Columns);
}
