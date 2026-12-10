using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Regression;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.Regression;

public class NGBoostRegressionTests : RegressionModelTestBase
{
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new NGBoostRegression<double>();

    /// <summary>
    /// NGBoost is not scale-equivariant: its line search (Duan et al.'s reference implementation) only accepts a step
    /// whose mean norm in parameter space is below 5, an absolute bound, so multiplying the targets by 100 shrinks every
    /// location step and the fit stays nearer the marginal mean. The algorithm is checked instead by the reference test
    /// (ReferenceImplementation_ReproducesHeldOutPredictions against the numpy NGBoost of the fixture generator).
    /// </summary>
    protected override bool IdentityLinkInvariantsApplicable => false;

    protected override string? Reference => "NGBoost(Dist=Normal, Score=LogScore, Base=DecisionTreeRegressor(max_depth=3), n_estimators=500, learning_rate=0.01, minibatch_frac=1.0) per Duan et al. 2019 Algorithm 1, numpy";

    // The reference uses the whole training set each round (minibatch_frac=1.0); AiDotNet defaults to half.
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateReferenceModel(RegressionReference reference, int featureCount)
        => new NGBoostRegression<double>(new NGBoostRegressionOptions<double>
        {
            NumberOfIterations = 500,
            LearningRate = 0.01,
            MaxDepth = 3,
            SubsampleRatio = 1.0,
            Seed = 0
        });
}
