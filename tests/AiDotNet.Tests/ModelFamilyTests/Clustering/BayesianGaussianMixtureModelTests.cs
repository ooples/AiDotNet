using AiDotNet.Clustering.Options;
using AiDotNet.Clustering.Probabilistic;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.Clustering;

public class BayesianGaussianMixtureModelTests : ClusteringModelTestBase
{
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new BayesianGaussianMixtureModel<double>(new BayesianGMMOptions<double> { NumComponents = NumClusters });

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateSingleClusterModel()
        => new BayesianGaussianMixtureModel<double>(new BayesianGMMOptions<double> { NumComponents = 1 });

    protected override string Reference =>
        "sklearn.mixture.BayesianGaussianMixture(n_components=3, covariance_type='full', max_iter=300, tol=1e-4)";

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateReferenceModel(
        ClusteringReferenceCase reference, int seed)
        => new BayesianGaussianMixtureModel<double>(new BayesianGMMOptions<double>
        {
            NumComponents = 3, MaxIterations = 300, Tolerance = 1e-4, Seed = seed
        });
}
