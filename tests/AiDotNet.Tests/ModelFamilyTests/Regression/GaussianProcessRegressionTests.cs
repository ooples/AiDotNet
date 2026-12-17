using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Regression;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.Regression;

public class GaussianProcessRegressionTests : RegressionModelTestBase
{
    /// <summary>Not equivariant under a shift of the targets (issue #2809); see the reason.</summary>
    protected override TargetEquivariance TranslationEquivariance => TargetEquivariance.NotEquivariant(
        "The Gaussian-process prior has mean zero, so a target shifted away from zero is pulled back towards it between and beyond the training points");

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new GaussianProcessRegression<double>();

    protected override string? Reference => "sklearn.gaussian_process.GaussianProcessRegressor(5000*RBF(0.2), alpha=3000, optimizer=None)";

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateReferenceModel(RegressionReference reference, int featureCount)
        => new GaussianProcessRegression<double>(new GaussianProcessRegressionOptions { SignalVariance = 5000, LengthScale = 0.2, NoiseLevel = 3000, OptimizeHyperparameters = false });
}
