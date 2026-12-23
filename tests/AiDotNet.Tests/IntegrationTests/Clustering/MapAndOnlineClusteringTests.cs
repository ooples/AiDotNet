using System;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.Clustering.Neural;
using AiDotNet.Clustering.Options;
using AiDotNet.Clustering.Streaming;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using static AiDotNet.Tests.IntegrationTests.Clustering.ClassicalUnsupervisedReference;

namespace AiDotNet.Tests.IntegrationTests.Clustering;

/// <summary>
/// The self-organizing map and online k-means: options, recorded seeds, continued training and invalid input.
/// </summary>
public class MapAndOnlineClusteringTests
{
    [Fact(Timeout = 120000)]
    public async Task Som_NumClusters_IsTheNumberOfNeuronGroups()
    {
        await Task.Yield();
        var data = Blobs();
        foreach (int clusters in new[] { 1, 3, 7 })
        {
            var model = new SelfOrganizingMap<double>(new() { GridWidth = 5, GridHeight = 4, NumClusters = clusters, Seed = 3 });
            model.Train(data);
            Assert.Equal(clusters, model.NumClusters);
            Assert.Equal(Enumerable.Range(0, clusters), (model.NeuronLabels ?? Array.Empty<int>()).Distinct().OrderBy(label => label));
            var centers = model.ClusterCenters ?? throw new InvalidOperationException("no centers");
            Assert.Equal(clusters, centers.Rows);
            Assert.All(centers.ToArray(), value => Assert.InRange(value, -5, 25)); // also clusters without rows
        }

        var unset = new SelfOrganizingMap<double>(new() { GridWidth = 5, GridHeight = 5, Seed = 3 });
        unset.Train(data);
        Assert.Equal(5, unset.NumClusters);
    }

    [Fact(Timeout = 120000)]
    public async Task Som_UMatrix_OfAHexagonalGrid_HasSixNeighbors()
    {
        await Task.Yield();
        var model = new SelfOrganizingMap<double>(new() { GridWidth = 4, GridHeight = 5, Topology = SOMTopology.Hexagonal, Seed = 3 });
        model.Train(Blobs());
        var weights = model.Weights ?? throw new InvalidOperationException("no weights");
        var actual = model.GetUMatrix();
        (double X, double Y) Position(int row, int column) => (column + (row % 2 == 1 ? 0.5 : 0), row * Math.Sqrt(0.75));
        for (int r = 0; r < 5; r++)
        {
            for (int c = 0; c < 4; c++)
            {
                // The neighbors are the neurons one unit away.
                var (x, y) = Position(r, c);
                var distances = (from row in Enumerable.Range(0, 5)
                    from column in Enumerable.Range(0, 4)
                    let other = Position(row, column)
                    where Math.Abs(Math.Sqrt((x - other.X) * (x - other.X) + (y - other.Y) * (y - other.Y)) - 1) < 1e-9
                    select Math.Sqrt(Enumerable.Range(0, 2).Sum(f => Math.Pow(weights[r, c, f] - weights[row, column, f], 2)))).ToArray();
                Assert.InRange(distances.Length, 2, 6);
                Assert.Equal(distances.Average(), actual[r, c], 9);
            }
        }
    }

    [Fact(Timeout = 120000)]
    public async Task UsedSeed_RepeatsAnUnseededFit()
    {
        await Task.Yield();
        var data = Blobs();
        var som = new SelfOrganizingMap<double>(new() { GridWidth = 4, GridHeight = 4 });
        som.Train(data);
        var somAgain = new SelfOrganizingMap<double>(new() { GridWidth = 4, GridHeight = 4, Seed = som.UsedSeed });
        somAgain.Train(data);
        Assert.Equal(som.Weights?.ToArray(), somAgain.Weights?.ToArray());
        Assert.Equal(Labels(som.Labels), Labels(somAgain.Labels));

        var online = new OnlineKMeans<double>(new() { NumClusters = 6 });
        online.Train(data);
        var onlineAgain = new OnlineKMeans<double>(new() { NumClusters = 6, Seed = online.UsedSeed });
        onlineAgain.Train(data);
        Assert.Equal(online.ClusterCenters?.ToArray(), onlineAgain.ClusterCenters?.ToArray());
    }

    [Fact(Timeout = 120000)]
    public async Task LoadedAndClonedModels_PredictAndContinueTheSame()
    {
        await Task.Yield();
        var data = Blobs();
        var som = new SelfOrganizingMap<double>(new() { GridWidth = 4, GridHeight = 4, Seed = 3 });
        som.Train(data);
        var loadedSom = new SelfOrganizingMap<double>();
        loadedSom.Deserialize(som.Serialize());
        Assert.Equal(Labels(som.Labels), Labels(som.Predict(data)));
        Assert.Equal(som.Predict(data).ToArray(), loadedSom.Predict(data).ToArray());
        Assert.Equal(som.Predict(data).ToArray(), som.DeepCopy().Predict(data).ToArray());
        Assert.Equal(som.GetUMatrix().ToArray(), loadedSom.GetUMatrix().ToArray());

        foreach (double? rate in new double?[] { null, 0.3 })
        {
            var online = new OnlineKMeans<double>(new() { NumClusters = 3, LearningRate = rate, Seed = 3 });
            online.Train(data);
            var loaded = new OnlineKMeans<double>();
            loaded.Deserialize(online.Serialize());
            var clone = (OnlineKMeans<double>)online.DeepCopy();
            foreach (var model in new[] { online, loaded, clone })
            {
                model.PartialFit(new Vector<double>(new[] { 4.0, 5 }));
                model.PartialFit(data);
                Assert.Equal(2 * data.Rows + 1, model.TotalPointsSeen);
                Assert.Equal(online.ClusterCenters?.ToArray(), model.ClusterCenters?.ToArray());
                Assert.Equal(online.CurrentLearningRate, model.CurrentLearningRate);
            }
        }
    }

    [Fact(Timeout = 120000)]
    public async Task OnlineKMeans_CentersAreCurrent_AfterEveryKindOfUpdate()
    {
        await Task.Yield();
        var model = new OnlineKMeans<double>(new() { NumClusters = 2, LearningRate = 0.5, DecayLearningRate = false, Seed = 3 });
        model.InitializeWithRandom(2, new[] { 0.0, 0 }, new[] { 1.0, 1 });
        var before = model.ClusterCenters ?? throw new InvalidOperationException("no centers");
        Assert.All(before.ToArray(), value => Assert.InRange(value, 0, 1));
        int cluster = model.PartialFit(new Vector<double>(new[] { 3.0, 5 }));
        var after = model.ClusterCenters ?? throw new InvalidOperationException("no centers");
        Assert.Equal((before[cluster, 0] + 3) / 2, after[cluster, 0], 12);
        Assert.Equal((before[cluster, 1] + 5) / 2, after[cluster, 1], 12);
        Assert.Equal(before.GetRow(1 - cluster).ToArray(), after.GetRow(1 - cluster).ToArray());
    }

    [Fact(Timeout = 120000)]
    public async Task InvalidSettingsAndData_AreRejected()
    {
        await Task.Yield();
        var data = Blobs();
        var withNaN = data.Clone();
        withNaN[3, 1] = double.NaN;
        void Som(SOMOptions<double> options, Matrix<double>? x = null)
            => Assert.ThrowsAny<ArgumentException>(() => new SelfOrganizingMap<double>(options).Train(x ?? data));
        void Online(OnlineKMeansOptions<double> options, Matrix<double>? x = null)
            => Assert.ThrowsAny<ArgumentException>(() => new OnlineKMeans<double>(options).Train(x ?? data));

        Som(new() { GridWidth = 0 });
        Som(new() { MaxIterations = 0 });
        Som(new() { InitialLearningRate = 0 });
        Som(new() { GridWidth = 2, GridHeight = 2, NumClusters = 5 });
        Som(new() { NumClusters = 0 });
        Som(new(), withNaN);
        Som(new(), new Matrix<double>(0, 2));
        Online(new() { NumClusters = 0 });
        Online(new() { LearningRate = 0 });
        Online(new() { LearningRate = 1.5 });
        Online(new() { LearningRate = 0.1, MinLearningRate = double.NaN });
        Online(new(), withNaN);

        var trained = new OnlineKMeans<double>(new() { Seed = 3 });
        trained.Train(data);
        Assert.ThrowsAny<ArgumentException>(() => trained.PartialFit(withNaN));
        Assert.Equal(data.Rows, trained.TotalPointsSeen);
    }

    private static Matrix<double> Blobs()
    {
        var random = new Random(11);
        var centers = new[] { (0.0, 0.0), (20, 0), (10, 17) };
        var data = new Matrix<double>(90, 2);
        for (int i = 0; i < 90; i++)
        {
            data[i, 0] = centers[i % 3].Item1 + 2 * random.NextDouble();
            data[i, 1] = centers[i % 3].Item2 + 2 * random.NextDouble();
        }

        return data;
    }
}
