using AiDotNet.Interfaces;
using AiDotNet.Clustering.Ensemble;
using AiDotNet.Clustering.Options;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;
using Xunit;

namespace AiDotNet.Tests.ModelFamilyTests.Clustering;

public class ConsensusClusteringTests : ClusteringModelTestBase
{
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new ConsensusClustering<double>(new AiDotNet.Clustering.Ensemble.ConsensusClusteringOptions<double>
        {
            NumClusters = NumClusters,
            Seed = 42
        });

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateSingleClusterModel()
        => new ConsensusClustering<double>(new AiDotNet.Clustering.Ensemble.ConsensusClusteringOptions<double>
        {
            NumClusters = 1,
            Seed = 42
        });

    protected override string Reference =>
        "co-association of 50 sklearn KMeans(k in [2, sqrt(n)), n_init=1) runs" +
        " + scipy.cluster.hierarchy.linkage(1 - C, 'average') cut at 3";

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateReferenceModel(
        ClusteringReferenceCase reference, int seed)
        => new ConsensusClustering<double>(new ConsensusClusteringOptions<double>
        {
            NumClusters = 3, NumBaseClusterings = 50, Method = ConsensusMethod.CoAssociation,
            FinalAlgorithm = FinalClusteringAlgorithm.Hierarchical, Seed = seed
        });

    // The other Method and FinalAlgorithm values, each against its own reference. EvidenceAccumulation with Spectral
    // is the CoAssociation spectral case (the same matrix), and Voting does not use FinalAlgorithm.
    [Theory(Timeout = 300000)]
    [InlineData("evidence_accumulation", ConsensusMethod.EvidenceAccumulation, FinalClusteringAlgorithm.Hierarchical,
        "Fred and Jain EAC: co-association of 50 sklearn KMeans(k in [2, sqrt(n)), n_init=1) runs" +
        " + scipy.cluster.hierarchy.linkage(1 - C, 'single') cut at 3")]
    [InlineData("spectral", ConsensusMethod.CoAssociation, FinalClusteringAlgorithm.Spectral,
        "co-association of 50 sklearn KMeans(k in [2, sqrt(n)), n_init=1) runs" +
        " + sklearn.cluster.SpectralClustering(3, affinity='precomputed') on C")]
    [InlineData("voting", ConsensusMethod.Voting, FinalClusteringAlgorithm.Hierarchical,
        "voting: 50 sklearn KMeans(3, n_init=1) runs, each relabelled by Hungarian matching to the running" +
        " vote counts (Dudoit and Fridlyand 2003), label = majority vote")]
    public async Task Labels_MatchReferenceLibrary_OtherMethods(
        string name, ConsensusMethod method, FinalClusteringAlgorithm finalAlgorithm, string declaration)
    {
        await Task.Yield();
        var reference = ClusteringReference.Load("ConsensusClustering." + name);
        AssertMatchesReference(declaration, reference, seed => new ConsensusClustering<double>(new ConsensusClusteringOptions<double>
        {
            NumClusters = 3, NumBaseClusterings = 50, Method = method, FinalAlgorithm = finalAlgorithm, Seed = seed
        }));
    }
}
