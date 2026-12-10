using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Regression;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.Regression;

public class SplineRegressionTests : RegressionModelTestBase
{
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new SplineRegression<double>();

    protected override string? Reference => "LinearRegression() on the cubic truncated-power spline basis, 3 knots at training quantiles [bmi]";

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateReferenceModel(RegressionReference reference, int featureCount)
        => new SplineRegression<double>(new SplineRegressionOptions { NumberOfKnots = 3, Degree = 3 });
}
