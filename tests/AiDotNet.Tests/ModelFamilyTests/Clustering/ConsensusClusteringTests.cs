using AiDotNet.Interfaces;
using AiDotNet.Clustering.Ensemble;
using AiDotNet.Clustering.Options;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;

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
        ClusteringReferenceCase reference)
        => new ConsensusClustering<double>(new ConsensusClusteringOptions<double>
        {
            NumClusters = 3, NumBaseClusterings = 50, Method = ConsensusMethod.CoAssociation,
            FinalAlgorithm = FinalClusteringAlgorithm.Hierarchical, Seed = 0
        });
}
