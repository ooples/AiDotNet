using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Regression;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.Regression;

public class RandomForestRegressionTests : RegressionModelTestBase
{
    protected override bool AcceptsMissingFeatures => true;

    /// <summary>Not equivariant under a shift of the targets (issue #2809); see the reason.</summary>
    protected override TargetEquivariance TranslationEquivariance => TargetEquivariance.NotEquivariant(
        "Splits with equal variance reduction in exact arithmetic (any split of a two-row node, for one) are broken by floating-point rounding, which a shift of the targets changes, so the fitted trees can differ at such ties; correctness is checked by the scikit-learn reference instead");

    /// <summary>Not equivariant under a rescaling of the targets (issue #2809); see the reason.</summary>
    protected override TargetEquivariance ScaleEquivariance => TargetEquivariance.NotEquivariant(
        "Splits with equal variance reduction in exact arithmetic (any split of a two-row node, for one) are broken by floating-point rounding, which a rescaling of the targets changes, so the fitted trees can differ at such ties; correctness is checked by the scikit-learn reference instead");

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new RandomForestRegression<double>();

    protected override string? Reference => "sklearn.ensemble.RandomForestRegressor(n_estimators=100, max_depth=10, max_features=1.0)";

    private const string AtDefaults = "sklearn.ensemble.RandomForestRegressor() defaults: 100 trees, no depth limit";

    protected override IEnumerable<string> FurtherReferences => new[] { AtDefaults };

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateReferenceModel(RegressionReference reference, int featureCount, int seed)
        => reference.Reference == AtDefaults
            ? new RandomForestRegression<double>(new RandomForestRegressionOptions { Seed = seed })
            : new RandomForestRegression<double>(new RandomForestRegressionOptions { NumberOfTrees = 100, MaxDepth = 10, MaxFeatures = 1.0, Seed = seed });
}
