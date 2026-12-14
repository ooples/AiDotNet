using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Regression;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.Regression;

public class RobustRegressionTests : RegressionModelTestBase
{
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new RobustRegression<double>();

    protected override string? Reference => "statsmodels.RLM(M=HuberT(t=1.345), scale_est='mad')";

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateReferenceModel(RegressionReference reference, int featureCount)
        => new RobustRegression<double>(new RobustRegressionOptions<double> { WeightFunction = WeightFunction.Huber, TuningConstant = 1.345, MaxIterations = 200, Tolerance = 1e-9 });
}
