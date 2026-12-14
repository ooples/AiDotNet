using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Regression;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.Regression;

public class RadialBasisFunctionRegressionTests : RegressionModelTestBase
{
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new RadialBasisFunctionRegression<double>();

    protected override string? Reference => "KMeans(10, lloyd, farthest-point init from row 0) centers + LinearRegression() on [X, exp(-10 |x - c|^2)]";

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateReferenceModel(RegressionReference reference, int featureCount)
        => new RadialBasisFunctionRegression<double>(new RadialBasisFunctionOptions { NumberOfCenters = 10, Gamma = 10.0 });
}
