using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Regression;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.Regression;

public class NGBoostRegressionTests : RegressionModelTestBase
{
    protected override bool AcceptsMissingFeatures => true;

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new NGBoostRegression<double>();

    /// <summary>
    /// The shared identity-link invariants (R-squared, residual mean, the toy linear task) assume a fit run to its
    /// optimum; NGBoost takes a fixed number of shrunken natural-gradient steps, so its fit stays between the marginal
    /// mean and the optimum. Equivariance to the target's units (which the line search's former absolute step-norm cap
    /// broke) is checked by NGBoostTargetUnitsTests, and the algorithm by the reference test
    /// (ReferenceImplementation_ReproducesHeldOutPredictions against ngboost 0.6.1 itself).
    /// </summary>
    protected override bool IdentityLinkInvariantsApplicable => false;

    protected override string? Reference => "ngboost.NGBRegressor(Dist=Normal, Score=LogScore, Base=DecisionTreeRegressor(max_depth=3), n_estimators=500, learning_rate=0.01, minibatch_frac=1.0)";

    // The reference's settings, set explicitly (they are also ngboost's and AiDotNet's defaults). It is a seed-spread
    // reference: its fit depends on the base trees' random_state, so AiDotNet runs one fit per seed.
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateReferenceModel(RegressionReference reference, int featureCount)
        => CreateReferenceModel(reference, featureCount, 0);

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateReferenceModel(RegressionReference reference, int featureCount, int seed)
        => new NGBoostRegression<double>(new NGBoostRegressionOptions<double>
        {
            NumberOfIterations = 500,
            LearningRate = 0.01,
            MaxDepth = 3,
            SubsampleRatio = 1.0,
            Seed = seed
        });
}
