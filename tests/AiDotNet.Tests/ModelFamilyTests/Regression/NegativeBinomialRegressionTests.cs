using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Regression;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.Regression;

public class NegativeBinomialRegressionTests : RegressionModelTestBase
{
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new NegativeBinomialRegression<double>();

    protected override string? Reference => "statsmodels.discrete.NegativeBinomial(loglike_method='nb2') (joint MLE of coefficients and alpha)";

    /// <summary>Issue #2812's own case: diabetes, all ten features, the parameterless constructor.</summary>
    private const string IssueCase = "statsmodels.discrete.NegativeBinomial(loglike_method='nb2') on diabetes, default options (#2812)";

    protected override IEnumerable<string> FurtherReferences => new[] { IssueCase };

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateReferenceModel(RegressionReference reference, int featureCount)
        => reference.Reference == IssueCase
            ? new NegativeBinomialRegression<double>()
            : new NegativeBinomialRegression<double>(new NegativeBinomialRegressionOptions<double> { MaxIterations = 1000, Tolerance = 1e-12 });
    /// <summary>
    /// A log-link GLM is multiplicative, not additive, so the base class's translation-equivariance and
    /// identity-link quality invariants do not apply. The replacement is the reference check,
    /// <see cref="RegressionModelTestBase{T}.ReferenceImplementation_ReproducesHeldOutPredictions"/>: every held-out
    /// prediction against statsmodels' GLM maximum-likelihood fit on real data.
    /// </summary>
    protected override bool IdentityLinkInvariantsApplicable => false;

    /// <summary>The response must be non-negative counts; the structural invariants run on a monotone map of the target.</summary>
    protected override Vector<double> ToTarget(Vector<double> y) => ToCounts(y);
}
