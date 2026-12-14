using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Regression;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.Regression;

public class GAMLSSRegressionTests : RegressionModelTestBase
{
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new GAMLSSRegression<double>();

    protected override string? Reference => "Normal GAMLSS (mu ~ X, log sigma ~ X) by maximum likelihood: scipy.optimize.minimize(BFGS)";

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateReferenceModel(RegressionReference reference, int featureCount)
        => new GAMLSSRegression<double>(new GAMLSSOptions
        {
            DistributionFamily = GAMLSSDistributionFamily.Normal, LocationModelType = GAMLSSModelType.Linear,
            ScaleModelType = GAMLSSModelType.Linear, UseRegularization = false, MaxOuterIterations = 10000, Tolerance = 1e-12,
        });
}
