using AiDotNet.Interfaces;
using AiDotNet.Clustering.Partitioning;
using AiDotNet.Clustering.Options;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.Clustering;

public class FuzzyCMeansTests : ClusteringModelTestBase
{
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new FuzzyCMeans<double>(new AiDotNet.Clustering.Options.FuzzyCMeansOptions<double> { NumClusters = NumClusters });

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateSingleClusterModel()
        => new FuzzyCMeans<double>(new AiDotNet.Clustering.Options.FuzzyCMeansOptions<double> { NumClusters = 1 });

    protected override string Reference => "skfuzzy.cmeans(X.T, c=3, m=2, error=1e-4, maxiter=300)  # label = argmax membership";

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateReferenceModel(
        ClusteringReferenceCase reference, int seed)
        => new FuzzyCMeans<double>(new FuzzyCMeansOptions<double>
        {
            NumClusters = 3, Fuzziness = 2.0, Tolerance = 1e-4, MaxIterations = 300, Seed = seed
        });
}
