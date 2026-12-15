using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Regression;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.Regression;

public class ElasticNetRegressionTests : RegressionModelTestBase
{
    /// <summary>Not equivariant under a rescaling of the targets (issue #2809); see the reason.</summary>
    protected override TargetEquivariance ScaleEquivariance => TargetEquivariance.NotEquivariant(
        "The L1/L2 penalty alpha is fixed in target units, so rescaling the targets changes the solution (sklearn's ElasticNet is not scale-equivariant either)");

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new ElasticNetRegression<double>();

    protected override string? Reference => "sklearn.linear_model.ElasticNet(alpha=1.0, l1_ratio=0.5)";

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateReferenceModel(RegressionReference reference, int featureCount)
        => new ElasticNetRegression<double>(new ElasticNetRegressionOptions<double> { Alpha = 1.0, L1Ratio = 0.5 });
}
