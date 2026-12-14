using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Regression;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.Regression;

public class QuantileRegressionTests : RegressionModelTestBase
{
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new QuantileRegression<double>();

    protected override string? Reference => "sklearn.linear_model.QuantileRegressor(quantile=0.5, alpha=0, solver='highs')";

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateReferenceModel(RegressionReference reference, int featureCount)
        => new QuantileRegression<double>(new QuantileRegressionOptions<double> { Quantile = 0.5 });
}
