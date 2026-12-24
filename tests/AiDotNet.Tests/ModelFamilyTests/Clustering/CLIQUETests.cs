using AiDotNet.Interfaces;
using AiDotNet.Clustering.Subspace;
using AiDotNet.Clustering.Options;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.Clustering;

public class CLIQUETests : ClusteringModelTestBase
{
    // With MinLabelCoverage = 0 CLIQUE labels a point by the dense units of the full space (as pyclustering does); its
    // clusters in lower subspaces stay in SubspaceClusters. A full-space unit must hold DensityThreshold * n points, so with the
    // family's 90 points the grid is set coarse enough that each cluster fills its full-space units, also when
    // an extra noise feature splits them: 3 intervals per dimension and 5% of the points per unit.
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new CLIQUE<double>(new CLIQUEOptions<double>
        {
            NumIntervals = 3,
            DensityThreshold = 0.05,
            MinLabelCoverage = 0
        });

    // Single-cluster data (90 points, std=0.01): 2 intervals per dimension put about 11 points in each of the
    // 8 full-space units around the center, so all of them are dense and connected.
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateSingleClusterModel()
        => new CLIQUE<double>(new CLIQUEOptions<double>
        {
            NumIntervals = 2,
            DensityThreshold = 0.05,
            MinLabelCoverage = 0
        });

    protected override string Reference => "pyclustering.cluster.clique.clique(data, amount_intervals=10, density_threshold=3)";

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateReferenceModel(
        ClusteringReferenceCase reference, int seed)
        => new CLIQUE<double>(new CLIQUEOptions<double> { NumIntervals = 10, MinPoints = 4, MinLabelCoverage = 0 });
}
