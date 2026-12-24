using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Regression;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.Regression;

public class ZeroInflatedRegressionTests : RegressionModelTestBase
{
    /// <summary>
    /// A zero-inflated count model with a log link: multiplicative in its features and defined for counts, so the
    /// additive, identity-link invariants do not apply. Correctness is checked by the statsmodels reference instead.
    /// </summary>
    protected override bool IdentityLinkInvariantsApplicable => false;

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new ZeroInflatedRegression<double>();

    protected override string? Reference => "statsmodels.ZeroInflatedPoisson(exog_infl=X, inflation='logit') [mean]";

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateReferenceModel(RegressionReference reference, int featureCount)
        => new ZeroInflatedRegression<double>(new ZeroInflatedRegressionOptions
        {
            DistributionFamily = ZeroInflatedDistributionFamily.Poisson, ModelZeroInflation = true,
            CountL2Regularization = 0, ZeroInflationL2Regularization = 0,
            MaxIterations = 100000, Tolerance = 1e-12,
        });
}

/// <summary>
/// The negative-binomial family of <see cref="ZeroInflatedRegression{T}"/>: a ZINB maximum-likelihood fit of the count
/// coefficients, the inflation coefficients and the NB2 dispersion, checked against statsmodels'
/// ZeroInflatedNegativeBinomialP(p=2).
/// </summary>
public class ZeroInflatedNegativeBinomialRegressionTests : RegressionModelTestBase
{
    /// <summary>
    /// A zero-inflated count model with a log link: multiplicative in its features and defined for counts, so the
    /// additive, identity-link invariants do not apply. Correctness is checked by the statsmodels reference instead.
    /// </summary>
    protected override bool IdentityLinkInvariantsApplicable => false;

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new ZeroInflatedRegression<double>(new ZeroInflatedRegressionOptions
        {
            DistributionFamily = ZeroInflatedDistributionFamily.NegativeBinomial,
        });

    protected override string? Reference
        => "statsmodels.ZeroInflatedNegativeBinomialP(p=2, exog_infl=X, inflation='logit') [mean] [no health dummies]";

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateReferenceModel(RegressionReference reference, int featureCount)
        => new ZeroInflatedRegression<double>(new ZeroInflatedRegressionOptions
        {
            DistributionFamily = ZeroInflatedDistributionFamily.NegativeBinomial, ModelZeroInflation = true,
            CountL2Regularization = 0, ZeroInflationL2Regularization = 0, MaxIterations = 100000, Tolerance = 1e-12,
        });
}
