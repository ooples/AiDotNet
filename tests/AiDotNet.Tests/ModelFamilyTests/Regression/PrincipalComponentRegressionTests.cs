using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Regression;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.Regression;

public class PrincipalComponentRegressionTests : RegressionModelTestBase
{
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new PrincipalComponentRegression<double>();

    protected override string? Reference => "StandardScaler() + PCA(n_components=5) + LinearRegression()";

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateReferenceModel(RegressionReference reference, int featureCount)
        => new PrincipalComponentRegression<double>(new PrincipalComponentRegressionOptions<double> { NumComponents = 5 });
}
