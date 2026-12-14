using AiDotNet.Interfaces;
using AiDotNet.Clustering.Probabilistic;
using AiDotNet.Clustering.Options;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.Clustering;

public class GaussianMixtureModelTests : ClusteringModelTestBase
{
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new GaussianMixtureModel<double>(new GMMOptions<double>
        {
            NumComponents = NumClusters
        });

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateSingleClusterModel()
        => new GaussianMixtureModel<double>(new GMMOptions<double> { NumComponents = 1 });

    protected override string Reference =>
        "sklearn.mixture.GaussianMixture(n_components=3, covariance_type='full', max_iter=300," +
        " tol=1e-4)";

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateReferenceModel(
        ClusteringReferenceCase reference, int seed)
        => new GaussianMixtureModel<double>(new GMMOptions<double>
        {
            NumComponents = 3, CovarianceType = CovarianceType.Full, RegularizationCovariance = 1e-6,
            InitMethod = GMMInitMethod.KMeans, MaxIterations = 300, Tolerance = 1e-4, NumInitializations = 1, Seed = seed
        });
}
