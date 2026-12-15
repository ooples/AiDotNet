using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Regression;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.Regression;

public class LassoRegressionTests : RegressionModelTestBase
{
    /// <summary>Not equivariant under a rescaling of the targets (issue #2809); see the reason.</summary>
    protected override TargetEquivariance ScaleEquivariance => TargetEquivariance.NotEquivariant(
        "The L1 penalty alpha is fixed in target units, so rescaling the targets changes the solution (sklearn's Lasso is not scale-equivariant either)");

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new LassoRegression<double>();

    protected override string? Reference => "sklearn.linear_model.Lasso(alpha=1.0)";

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateReferenceModel(RegressionReference reference, int featureCount)
        => new LassoRegression<double>(new LassoRegressionOptions<double> { Alpha = 1.0 });
}
