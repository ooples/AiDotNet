using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Regression;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.Regression;

public class StepwiseRegressionTests : RegressionModelTestBase
{
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new StepwiseRegression<double>();

    protected override string? Reference => "Forward selection by adjusted R^2 (min improvement 0.001) with LinearRegression(); selects [2, 8, 3, 4, 5, 1, 7]";

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateReferenceModel(RegressionReference reference, int featureCount)
        => new StepwiseRegression<double>(new StepwiseRegressionOptions<double> { Method = StepwiseMethod.Forward, MinImprovement = 0.001 });
}
