using AiDotNet.Interfaces;
using AiDotNet.Clustering.Neural;
using AiDotNet.Clustering.Options;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.Clustering;

public class SelfOrganizingMapTests : ClusteringModelTestBase
{
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new SelfOrganizingMap<double>(new AiDotNet.Clustering.Options.SOMOptions<double>
        {
            GridWidth = 5,
            GridHeight = 5,
            MaxIterations = 2000,
            Seed = 42
        });

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateSingleClusterModel()
        => new SelfOrganizingMap<double>(new AiDotNet.Clustering.Options.SOMOptions<double>
        {
            GridWidth = 1,
            GridHeight = 1,
            MaxIterations = 2000,
            Seed = 42
        });

    protected override string Reference =>
        "minisom.MiniSom(3, 3, sigma=1.5, learning_rate=0.5, linear decays).train_random(X, 5000)" +
        " + sklearn.cluster.KMeans(3) on the codebook";

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateReferenceModel(
        ClusteringReferenceCase reference, int seed)
        => new SelfOrganizingMap<double>(new SOMOptions<double>
        {
            GridWidth = 3, GridHeight = 3, InitialLearningRate = 0.5, InitialNeighborhoodRadius = 1.5,
            NeighborhoodType = NeighborhoodFunction.Gaussian, Topology = SOMTopology.Rectangular, MaxIterations = 5000,
            Seed = seed
        });
}
