using AiDotNet.Interfaces;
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
}
