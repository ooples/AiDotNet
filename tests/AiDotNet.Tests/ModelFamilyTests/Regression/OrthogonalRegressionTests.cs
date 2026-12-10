using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Regression;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.Regression;

public class OrthogonalRegressionTests : RegressionModelTestBase
{
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new OrthogonalRegression<double>();

    protected override string? Reference => "Total least squares: scipy.linalg.svd of standardized [X | y], smallest singular vector [bmi, bp, s1, s5]";

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateReferenceModel(RegressionReference reference, int featureCount)
        => new OrthogonalRegression<double>(new OrthogonalRegressionOptions<double> { ScaleVariables = true });
}
