using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Regression;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.Regression;

public class SupportVectorRegressionTests : RegressionModelTestBase
{
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new SupportVectorRegression<double>();

    protected override string? Reference => "sklearn.svm.SVR(kernel='rbf', C=100, epsilon=10, gamma=10)";

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateReferenceModel(RegressionReference reference, int featureCount)
        => new SupportVectorRegression<double>(new SupportVectorRegressionOptions { KernelType = KernelType.RBF, C = 100, Epsilon = 10, Gamma = 10, Tolerance = 1e-10, MaxIterations = 1000000 });

    /// <summary>
    /// SVR defaults to an RBF kernel (as scikit-learn's SVR does), whose influence decays with
    /// distance from the training points. Probing from -5 to 15 leaves the training support, where
    /// the prediction correctly relaxes toward the bias instead of continuing to rise, so the
    /// linear-extrapolation invariant does not apply.
    /// </summary>
    protected override bool MonotonicResponseInvariantApplicable => false;
}
