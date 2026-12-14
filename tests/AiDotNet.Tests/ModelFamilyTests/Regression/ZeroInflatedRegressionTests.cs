using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Regression;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.Regression;

public class ZeroInflatedRegressionTests : RegressionModelTestBase
{
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new ZeroInflatedRegression<double>();

    protected override string? Reference => "statsmodels.ZeroInflatedPoisson(exog_infl=X, inflation='logit') [mean]";

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateReferenceModel(RegressionReference reference, int featureCount)
        => new ZeroInflatedRegression<double>(new ZeroInflatedRegressionOptions
        {
            DistributionFamily = ZeroInflatedDistributionFamily.Poisson, ModelZeroInflation = true, UseRegularization = false,
            MaxIterations = 100000, Tolerance = 1e-12,
        });
}
