using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Regression;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.Regression;

public class GeneralizedAdditiveModelTests : RegressionModelTestBase
{
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new GeneralizedAdditiveModel<double>();

    protected override string? Reference => "LinearRegression() on the additive cubic truncated-power basis, 3 knots per feature [age, bmi, bp, s5]";

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateReferenceModel(RegressionReference reference, int featureCount)
        => new GeneralizedAdditiveModel<double>(new GeneralizedAdditiveModelOptions<double> { NumSplines = 3, Degree = 3 });
}
