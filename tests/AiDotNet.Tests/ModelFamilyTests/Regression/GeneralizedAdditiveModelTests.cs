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

    protected override string? Reference => "LinearGAM(lam=0.6, 20 cubic P-splines per feature): scipy BSpline design, numpy least squares with second differences [age, bmi, bp, s5]";

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateReferenceModel(RegressionReference reference, int featureCount)
        => new GeneralizedAdditiveModel<double>();
}
