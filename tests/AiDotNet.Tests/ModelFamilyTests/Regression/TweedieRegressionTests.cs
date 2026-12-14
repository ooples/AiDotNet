using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Regression;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.Regression;

public class TweedieRegressionTests : RegressionModelTestBase
{
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new TweedieRegression<double>();

    protected override string? Reference => "statsmodels.GLM(family=Tweedie(var_power=1.5, link=Log()))";

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateReferenceModel(RegressionReference reference, int featureCount)
        => new TweedieRegression<double>(new TweedieRegressionOptions<double> { PowerParameter = 1.5, MaxIterations = 1000, Tolerance = 1e-12 });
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
