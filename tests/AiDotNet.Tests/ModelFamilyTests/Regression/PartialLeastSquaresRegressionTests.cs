using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Regression;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.Regression;

public class PartialLeastSquaresRegressionTests : RegressionModelTestBase
{
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new PartialLeastSquaresRegression<double>();

    protected override string? Reference => "sklearn.cross_decomposition.PLSRegression(n_components=2, scale=True)";

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateReferenceModel(RegressionReference reference, int featureCount)
        => new PartialLeastSquaresRegression<double>(new PartialLeastSquaresRegressionOptions<double> { NumComponents = 2 });
}
