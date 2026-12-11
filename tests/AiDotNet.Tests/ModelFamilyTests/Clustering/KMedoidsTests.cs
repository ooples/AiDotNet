using AiDotNet.Interfaces;
using AiDotNet.Clustering.Partitioning;
using AiDotNet.Clustering.Options;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.Clustering;

public class KMedoidsTests : ClusteringModelTestBase
{
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new KMedoids<double>(new KMedoidsOptions<double> { NumClusters = NumClusters });

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateSingleClusterModel()
        => new KMedoids<double>(new KMedoidsOptions<double> { NumClusters = 1 });

    protected override string Reference => "kmedoids.pam(euclidean distances, 3, init='build')";

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateReferenceModel(
        ClusteringReferenceCase reference, int seed)
        => new KMedoids<double>(new KMedoidsOptions<double>
        {
            NumClusters = 3, Init = KMedoidsInit.Build, Algorithm = KMedoidsAlgorithm.PAM, MaxIterations = 300
        });
}
