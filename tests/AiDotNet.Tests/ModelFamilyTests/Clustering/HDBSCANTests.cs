using AiDotNet.Interfaces;
using AiDotNet.Clustering.Density;
using AiDotNet.Clustering.Options;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.Clustering;

public class HDBSCANTests : ClusteringModelTestBase
{
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new HDBSCAN<double>(new AiDotNet.Clustering.Options.HDBSCANOptions<double>
        {
            MinClusterSize = 5,
            MinSamples = 3,
            ClusterSelection = AiDotNet.Clustering.Options.HDBSCANClusterSelection.EOM,
            AllowSingleCluster = true // Per Campello et al. 2013
        });

    // HDBSCAN is density-based — doesn't have centroid parameters
    protected override bool HasFlatParameters => false;

    protected override string Reference => "sklearn.cluster.HDBSCAN(min_cluster_size=5)";

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateReferenceModel(
        ClusteringReferenceCase reference, int seed)
        => new HDBSCAN<double>(new HDBSCANOptions<double>
        {
            MinClusterSize = 5, ClusterSelection = HDBSCANClusterSelection.EOM, AllowSingleCluster = false
        });
}
