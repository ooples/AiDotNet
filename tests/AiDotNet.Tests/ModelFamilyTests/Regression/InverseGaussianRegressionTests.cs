using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Regression;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.Regression;

public class InverseGaussianRegressionTests : RegressionModelTestBase
{
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new InverseGaussianRegression<double>();

    protected override string? Reference => "statsmodels.GLM(family=InverseGaussian(link=Log()))";

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateReferenceModel(RegressionReference reference, int featureCount)
        => new InverseGaussianRegression<double>(new InverseGaussianRegressionOptions<double> { MaxIterations = 1000, Tolerance = 1e-12 });
    /// <summary>
    /// A log-link GLM is multiplicative, not additive, so the base class's translation-equivariance and
    /// identity-link quality invariants do not apply. The replacement is the reference check,
    /// <see cref="RegressionModelTestBase{T}.ReferenceImplementation_ReproducesHeldOutPredictions"/>: every held-out
    /// prediction against statsmodels' GLM maximum-likelihood fit on real data.
    /// </summary>
    protected override bool IdentityLinkInvariantsApplicable => false;

    /// <summary>The response must be strictly positive values; the structural invariants run on a monotone map of the target.</summary>
    protected override Vector<double> ToTarget(Vector<double> y) => ToPositive(y);
}
