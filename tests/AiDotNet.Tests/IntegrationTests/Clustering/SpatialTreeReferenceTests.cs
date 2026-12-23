using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.Clustering.DistanceMetrics;
using AiDotNet.Clustering.Interfaces;
using AiDotNet.Clustering.SpatialIndex;
using Newtonsoft.Json.Linq;
using Xunit;
using static AiDotNet.Tests.IntegrationTests.Clustering.ClassicalUnsupervisedReference;

namespace AiDotNet.Tests.IntegrationTests.Clustering;

/// <summary>The k-d tree and the ball tree find the rows that a comparison with every row finds.</summary>
public class SpatialTreeReferenceTests
{
    internal static IDistanceMetric<T> Metric<T>(JToken reference) => Text(reference, "metric") switch
    {
        "euclidean" => new EuclideanDistance<T>(),
        "manhattan" => new ManhattanDistance<T>(),
        "chebyshev" => new ChebyshevDistance<T>(),
        "minkowski3" => new MinkowskiDistance<T>(3),
        "cosine" => new CosineDistance<T>(),
        "mahalanobis" => new MahalanobisDistance<T>(Matrix<T>(reference, "inverseCovariance")),
        var other => throw new InvalidOperationException($"No metric for {other}."),
    };

    [Theory(Timeout = 120000)]
    [InlineData("euclidean")]
    [InlineData("manhattan")]
    [InlineData("chebyshev")]
    [InlineData("minkowski3")]
    public async Task Trees_AgreeWithBruteForce(string name)
    {
        await Task.Yield();
        var reference = Case("dbscan", name);
        var data = Matrix<double>(reference, "data");
        var metric = Metric<double>(reference);
        double radius = Number(reference, "eps");
        var kdTree = new KDTree<double>(metric, 4);
        var ballTree = new BallTree<double>(metric, 4);
        kdTree.Build(data);
        ballTree.Build(data);
        for (int i = 0; i < data.Rows; i++)
        {
            var query = data.GetRow(i);
            var distances = Enumerable.Range(0, data.Rows).Select(j => metric.Compute(query, data.GetRow(j))).ToArray();

            // Points on the boundary may round either way between the two ways of computing a distance.
            var within = Enumerable.Range(0, data.Rows).Where(j => distances[j] <= radius * (1 - 1e-9)).ToArray();
            var around = Enumerable.Range(0, data.Rows).Where(j => distances[j] <= radius * (1 + 1e-9)).ToArray();
            var nearest = distances.OrderBy(distance => distance).Take(6).ToArray();
            foreach (var found in new[]
            {
                kdTree.QueryRadius(query, radius).Select(pair => pair.Index).ToArray(),
                ballTree.QueryRadius(query, radius).Select(pair => pair.Index).ToArray(),
                kdTree.QueryRadiusIndices(query, radius * radius),
            })
            {
                Assert.Subset(new HashSet<int>(found), new HashSet<int>(within));
                Assert.Subset(new HashSet<int>(around), new HashSet<int>(found));
            }

            foreach (var found in new[] { kdTree.QueryKNearest(query, 6), ballTree.QueryKNearest(query, 6) })
            {
                Assert.Equal(6, found.Length);
                for (int k = 0; k < 6; k++) Assert.Equal(nearest[k], found[k].Distance, 9);
            }
        }
    }

    [Fact(Timeout = 120000)]
    public async Task Trees_RejectMetricsTheyCannotSearchBy()
    {
        await Task.Yield();
        foreach (string name in new[] { "cosine", "mahalanobis" })
        {
            var reference = Case("dbscan", name);
            Assert.Throws<ArgumentException>(() => new KDTree<double>(Metric<double>(reference), 4).Build(Matrix<double>(reference, "data")));
        }

        var cosine = Case("dbscan", "cosine");
        Assert.Throws<ArgumentException>(() => new BallTree<double>(Metric<double>(cosine), 4).Build(Matrix<double>(cosine, "data")));

        // A ball tree can search by the Mahalanobis distance.
        var mahalanobis = Case("dbscan", "mahalanobis");
        var data = Matrix<double>(mahalanobis, "data");
        var metric = Metric<double>(mahalanobis);
        var tree = new BallTree<double>(metric, 4);
        tree.Build(data);
        for (int i = 0; i < data.Rows; i++)
        {
            var nearest = Enumerable.Range(0, data.Rows).Select(j => metric.Compute(data.GetRow(i), data.GetRow(j))).OrderBy(d => d).Take(6).ToArray();
            var found = tree.QueryKNearest(data.GetRow(i), 6);
            for (int k = 0; k < 6; k++) Assert.Equal(nearest[k], found[k].Distance, 9);
        }
    }
}
