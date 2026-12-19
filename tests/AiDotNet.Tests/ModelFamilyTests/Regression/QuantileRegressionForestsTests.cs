using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Regression;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.Regression;

public class QuantileRegressionForestsTests : RegressionModelTestBase
{
    /// <summary>Not equivariant under a shift of the targets (issue #2809); see the reason.</summary>
    protected override TargetEquivariance TranslationEquivariance => TargetEquivariance.NotEquivariant(
        "Splits with equal variance reduction in exact arithmetic (any split of a two-row node, for one) are broken by floating-point rounding, which a shift of the targets changes, so the fitted trees can differ at such ties; correctness is checked by the scikit-learn reference instead");

    /// <summary>Not equivariant under a rescaling of the targets (issue #2809); see the reason.</summary>
    protected override TargetEquivariance ScaleEquivariance => TargetEquivariance.NotEquivariant(
        "Splits with equal variance reduction in exact arithmetic (any split of a two-row node, for one) are broken by floating-point rounding, which a rescaling of the targets changes, so the fitted trees can differ at such ties; correctness is checked by the scikit-learn reference instead");

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new QuantileRegressionForests<double>();

    protected override string? Reference => "Meinshausen (2006) quantile regression forest, median: leaf co-membership weights of the training targets over sklearn.ensemble.RandomForestRegressor(n_estimators=100, max_depth=10, max_features=1.0)";

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateReferenceModel(RegressionReference reference, int featureCount, int seed)
        => new QuantileRegressionForests<double>(new QuantileRegressionForestsOptions { NumberOfTrees = 100, MaxDepth = 10, MaxFeatures = 1.0, Seed = seed });
}
