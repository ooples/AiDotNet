using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Regression;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.Regression;

public class LocallyWeightedRegressionTests : RegressionModelTestBase
{
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new LocallyWeightedRegression<double>();

    protected override string? Reference => "statsmodels.nonparametric.lowess(frac=0.75, it=0) [bmi]";

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateReferenceModel(RegressionReference reference, int featureCount)
        => new LocallyWeightedRegression<double>(new LocallyWeightedRegressionOptions { Span = 0.75 });
}
