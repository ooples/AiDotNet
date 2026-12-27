using AiDotNet.Interfaces;
using AiDotNet.Clustering.DistanceMetrics;
using AiDotNet.Clustering.Hierarchical;
using AiDotNet.Clustering.Options;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;
using Xunit;

namespace AiDotNet.Tests.ModelFamilyTests.Clustering;

public class AgglomerativeClusteringTests : ClusteringModelTestBase
{
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new AgglomerativeClustering<double>(new HierarchicalOptions<double>
        {
            NumClusters = NumClusters
        });

    // Hierarchical clustering doesn't have flat centroid parameters
    protected override bool HasFlatParameters => false;

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateSingleClusterModel()
        => new AgglomerativeClustering<double>(new HierarchicalOptions<double> { NumClusters = 1 });

    protected override string Reference => "sklearn.cluster.AgglomerativeClustering(n_clusters=3, linkage='ward')";

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateReferenceModel(
        ClusteringReferenceCase reference, int seed)
        => new AgglomerativeClustering<double>(new HierarchicalOptions<double> { NumClusters = 3, Linkage = LinkageMethod.Ward });

    /// <summary>The other linkages against scikit-learn on the same data; each is deterministic.</summary>
    [Theory(Timeout = 300000)]
    [InlineData("complete", LinkageMethod.Complete)]
    [InlineData("average", LinkageMethod.Average)]
    [InlineData("single", LinkageMethod.Single)]
    public async Task Labels_MatchReferenceLibrary_OtherLinkages(string name, LinkageMethod linkage)
    {
        await Task.Yield();
        var reference = ClusteringReference.Load("AgglomerativeClustering." + name);
        AssertMatchesReference($"sklearn.cluster.AgglomerativeClustering(n_clusters=3, linkage='{name}')", reference,
            _ => new AgglomerativeClustering<double>(new HierarchicalOptions<double> { NumClusters = 3, Linkage = linkage }));
    }

    /// <summary>
    /// The merges are those of a plain search over all pairs, also where many distances are equal: rows on a small grid, some
    /// of them twice.
    /// </summary>
    [Theory]
    [InlineData(LinkageMethod.Ward)]
    [InlineData(LinkageMethod.Complete)]
    [InlineData(LinkageMethod.Average)]
    [InlineData(LinkageMethod.Weighted)]
    [InlineData(LinkageMethod.Single)]
    [InlineData(LinkageMethod.Centroid)]
    [InlineData(LinkageMethod.Median)]
    public void Merges_AreThoseOfASearchOverAllPairs(LinkageMethod linkage)
    {
        var x = new Matrix<double>(40, 2);
        for (int i = 0; i < x.Rows; i++)
        {
            x[i, 0] = i * 7 % 6;
            x[i, 1] = i * 5 % 9;
        }

        var model = new AgglomerativeClustering<double>(new HierarchicalOptions<double> { NumClusters = 1, Linkage = linkage });
        model.Train(x);

        var expected = SearchAllPairs(x, linkage);
        var actual = model.Dendrogram ?? throw new InvalidOperationException("The model has no dendrogram.");
        Assert.Equal(expected.Select(m => (m.A, m.B, m.Size)), actual.Select(m => (m.Cluster1, m.Cluster2, m.Size)));
        for (int m = 0; m < expected.Count; m++) Assert.Equal(expected[m].Distance, actual[m].Distance, 10);
    }

    // A merged cluster takes the place of the second of the two; the first closest pair in the order of the places is merged.
    private static List<(int A, int B, double Distance, int Size)> SearchAllPairs(Matrix<double> x, LinkageMethod linkage)
    {
        int n = x.Rows;
        var pairwise = new EuclideanDistance<double>().ComputePairwise(x);
        var d = new double[n, n];
        for (int i = 0; i < n; i++)
            for (int j = 0; j < n; j++) d[i, j] = linkage == LinkageMethod.Ward ? pairwise[i, j] * pairwise[i, j] : pairwise[i, j];
        var ids = Enumerable.Range(0, n).ToArray();
        var sizes = Enumerable.Repeat(1.0, n).ToArray();
        var merges = new List<(int A, int B, double Distance, int Size)>();
        for (int next = n; next < 2 * n - 1; next++)
        {
            int a = -1, b = -1;
            for (int i = 0; i < n; i++)
                for (int j = i + 1; j < n; j++)
                    if (ids[i] >= 0 && ids[j] >= 0 && (a < 0 || d[i, j] < d[a, b])) (a, b) = (i, j);

            double merged = d[a, b], sa = sizes[a], sb = sizes[b];
            merges.Add((ids[a], ids[b], merged, (int)(sa + sb)));
            for (int k = 0; k < n; k++)
            {
                if (ids[k] < 0 || k == a || k == b) continue;
                double toA = d[a, k], toB = d[b, k], sk = sizes[k];
                d[b, k] = d[k, b] = linkage switch
                {
                    LinkageMethod.Complete => Math.Max(toA, toB),
                    LinkageMethod.Average => (toA * sa + toB * sb) / (sa + sb),
                    LinkageMethod.Weighted => (toA + toB) * 0.5,
                    LinkageMethod.Ward => ((sk + sa) * toA + (sk + sb) * toB - sk * merged) / (sk + (sa + sb)),
                    LinkageMethod.Centroid => (toA * sa + toB * sb) / (sa + sb) - sa * sb * merged / ((sa + sb) * (sa + sb)),
                    LinkageMethod.Median => (toA + toB) * 0.5 - merged / 4.0,
                    _ => Math.Min(toA, toB)
                };
            }

            ids[a] = -1;
            ids[b] = next;
            sizes[b] = sa + sb;
        }

        return merges;
    }
}
