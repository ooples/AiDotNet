using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Regression;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.Regression;

public class MultipleRegressionTests : RegressionModelTestBase
{
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new MultipleRegression<double>();

    protected override string? Reference => "sklearn.linear_model.LinearRegression()";

    /// <summary>
    /// The reference is scikit-learn's estimator at its defaults, so the model is built at AiDotNet's defaults: a
    /// default that differs from the documented one (issue #2800) fails the reference check (issue #2809).
    /// </summary>
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateReferenceModel(RegressionReference reference, int featureCount)
        => new MultipleRegression<double>();
}
