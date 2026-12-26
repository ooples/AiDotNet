using AiDotNet.Interfaces;
using AiDotNet.Regression;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;
using AiDotNet.TransferLearning.Algorithms;
using AiDotNet.TransferLearning.FeatureMapping;

namespace AiDotNet.Tests.ModelFamilyTests.Regression;

/// <summary>
/// Manual test factory for MappedRandomForestModel, which requires constructor arguments
/// (base model, feature mapper, target features) that the auto-generated scaffold cannot provide.
/// </summary>
public class MappedRandomForestModelTests : RegressionModelTestBase
{
    /// <summary>Not equivariant under a shift of the targets (issue #2809); see the reason.</summary>
    protected override TargetEquivariance TranslationEquivariance => TargetEquivariance.NotEquivariant(
        "Splits with equal variance reduction in exact arithmetic (any split of a two-row node, for one) are broken by floating-point rounding, which a shift of the targets changes, so the fitted trees can differ at such ties; correctness is checked by the scikit-learn reference instead");

    /// <summary>Not equivariant under a rescaling of the targets (issue #2809); see the reason.</summary>
    protected override TargetEquivariance ScaleEquivariance => TargetEquivariance.NotEquivariant(
        "Splits with equal variance reduction in exact arithmetic (any split of a two-row node, for one) are broken by floating-point rounding, which a rescaling of the targets changes, so the fitted trees can differ at such ties; correctness is checked by the scikit-learn reference instead");

    // Use default 3 features to match standard regression test expectations.
    // The wrapper adds no feature-space transformation for same-domain operation.
    // protected override int Features => 5;

    protected override bool AcceptsMissingFeatures => true;

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
    {
        // Create a base random forest model with deterministic seed for reproducible
        // results through the builder pipeline (builder splits data, reducing training
        // size from 100 → 70, so a stable RF is critical for positive R²).
        var options = new AiDotNet.Models.Options.RandomForestRegressionOptions
        {
            Seed = 42,
            NumberOfTrees = 100
        };
        var baseModel = new RandomForestRegression<double>(options);
        var mapper = new LinearFeatureMapper<double>();
        return new MappedRandomForestModel<double>(baseModel, mapper, Features);
    }

    protected override string? Reference => "sklearn.ensemble.RandomForestRegressor(n_estimators=100, max_depth=10, max_features=1.0) [MappedRandomForestModel, same-domain LinearFeatureMapper]";

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateReferenceModel(RegressionReference reference, int featureCount, int seed)
        => new MappedRandomForestModel<double>(
            new RandomForestRegression<double>(new AiDotNet.Models.Options.RandomForestRegressionOptions { NumberOfTrees = 100, MaxDepth = 10, MaxFeatures = 1.0, Seed = seed }),
            new LinearFeatureMapper<double>(), featureCount);
}
