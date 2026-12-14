using AiDotNet.Models.Options;
using AiDotNet.Interfaces;
using AiDotNet.Regression;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.Regression;

public class MixedEffectsModelTests : RegressionModelTestBase
{
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new MixedEffectsModel<double>();

    protected override string? Reference => "statsmodels.MixedLM(groups=firm, reml=True) fixed part + BLUP [MixedEffectsModel]";

    /// <summary>REML with a random intercept per firm, read from column 0, run to the reference's convergence.</summary>
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateReferenceModel(RegressionReference reference, int featureCount)
        => new MixedEffectsModel<double>(new MixedEffectsModelOptions
        {
            GroupColumnIndex = 0,
            OptimizationMethod = MixedEffectsOptimization.REML,
            IncludeRandomIntercept = true,
            MaxIterations = 100000,
            Tolerance = 1e-12
        });
}
