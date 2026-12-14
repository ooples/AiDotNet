using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Regression;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.Regression;

public class BayesianRegressionTests : RegressionModelTestBase
{
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new BayesianRegression<double>();

    protected override string? Reference => "sklearn.linear_model.Ridge(alpha=Alpha/Beta=1, fit_intercept=False) on [1, X]";

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateReferenceModel(RegressionReference reference, int featureCount)
        => new BayesianRegression<double>(new BayesianRegressionOptions<double> { Alpha = 1.0, Beta = 1.0 });
}
