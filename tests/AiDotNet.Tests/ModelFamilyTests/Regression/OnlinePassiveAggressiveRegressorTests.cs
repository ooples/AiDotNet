using AiDotNet.Interfaces;
using AiDotNet.OnlineLearning;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.Regression;

/// <summary>
/// Passive-Aggressive regression (PA-I, Crammer et al. 2006, "Online Passive-Aggressive Algorithms", JMLR 7,
/// Fig. 1 with the epsilon-insensitive loss), checked against scikit-learn's PA-I update.
/// </summary>
public class OnlinePassiveAggressiveRegressorTests : RegressionModelTestBase
{
    /// <summary>
    /// Five batch epochs let the bounded PA-I steps converge on the generic invariants' data, including the
    /// translated targets. One epoch is the paper's single online pass, which <c>PartialFit</c> keeps.
    /// </summary>
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new OnlinePassiveAggressiveRegressor<double>(batchEpochs: 5);

    /// <summary>
    /// Not equivariant under a rescaling of the targets. PA-I's epsilon-insensitive tube and its step cap C are both
    /// fixed in target units (Crammer et al. 2006, Sec. 3). The tube decides which rows trigger an update, and C
    /// bounds every step. Multiplying the targets by 100 widens no tube and lifts no cap, so the scaled run takes
    /// different, capped steps. scikit-learn's PA-I (SGDRegressor learning_rate='pa1') behaves the same way, as
    /// SVR's tube does.
    /// </summary>
    protected override TargetEquivariance ScaleEquivariance => TargetEquivariance.NotEquivariant(
        "PA-I's epsilon-insensitive tube and its aggressiveness cap C are fixed in target units (Crammer et al. 2006), "
        + "so rescaling the targets changes which rows update and how far each capped step moves");

    protected override string? Reference =>
        "sklearn.linear_model.SGDRegressor(loss='epsilon_insensitive', epsilon=0.1, learning_rate='pa1', eta0=1, "
        + "penalty=None, shuffle=False, max_iter=5) on centred X, y";

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateReferenceModel(RegressionReference reference, int featureCount)
        => new OnlinePassiveAggressiveRegressor<double>(c: 1.0, epsilon: 0.1, type: PAType.PA_I, fitIntercept: true, batchEpochs: 5);
}
