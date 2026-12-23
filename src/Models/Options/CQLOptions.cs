using AiDotNet.Attributes;
using AiDotNet.LossFunctions;

namespace AiDotNet.Models.Options;

/// <summary>
/// Configuration options for Conservative Q-Learning (CQL) agent.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// CQL is an offline RL algorithm that learns from fixed datasets without environment interaction.
/// It addresses overestimation by adding a conservative penalty to Q-values.
/// </para>
/// <para><b>For Beginners:</b>
/// CQL is designed for learning from logged data without trying new actions.
/// This is useful when you have historical data but can't experiment in the real environment
/// (e.g., medical treatment, autonomous driving).
///
/// Key innovation:
/// - **Conservative Q-Learning**: Penalizes Q-values for unseen actions to prevent overoptimistic estimates
/// - **Offline Learning**: No environment interaction during training
///
/// Think of it like learning to drive from dashcam footage - you can't try new maneuvers,
/// so you need to be conservative about what you haven't seen.
///
/// Based on SAC architecture with conservative regularization.
/// </para>
/// </remarks>
[PaperDefault(nameof(PolicyLearningRate), 3e-05, Source = "Kumar et al. 2020, implementation details appendix")]
[PaperDefault(nameof(QLearningRate), 0.0003, Source = "Kumar et al. 2020, implementation details appendix")]
[PaperDefault(nameof(CQLNumActions), 10, Source = "Kumar et al. 2020, implementation details appendix")]
[PaperDefault(nameof(CQLAlpha), 5.0, Source = "Kumar et al. 2020, implementation details appendix: 5 without the Lagrange form")]
public class CQLOptions<T> : OffPolicyAgentOptions<T>
{
    /// <summary>Initializes the options with the paper's values.</summary>
    public CQLOptions()
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        PolicyLearningRate = numOps.FromDouble(0.00003);
        QLearningRate = numOps.FromDouble(0.0003);
        AlphaLearningRate = numOps.FromDouble(0.00003);
        TargetUpdateTau = numOps.FromDouble(0.005);
        InitialTemperature = numOps.One;
        CQLAlpha = numOps.FromDouble(5.0);
        CQLTargetActionGap = numOps.FromDouble(10.0);
        BatchSize = 256;
        WarmupSteps = 0;
    }

    /// <summary>Copies every option from <paramref name="other"/>.</summary>
    public CQLOptions(CQLOptions<T> other) : base(other)
    {
        PolicyLearningRate = other.PolicyLearningRate;
        QLearningRate = other.QLearningRate;
        AlphaLearningRate = other.AlphaLearningRate;
        InitialTemperature = other.InitialTemperature;
        AutoTuneTemperature = other.AutoTuneTemperature;
        TargetEntropy = other.TargetEntropy;
        CQLAlpha = other.CQLAlpha;
        CQLNumActions = other.CQLNumActions;
        CQLLagrange = other.CQLLagrange;
        CQLTargetActionGap = other.CQLTargetActionGap;
        BehaviorCloningSteps = other.BehaviorCloningSteps;
        QLossFunction = other.QLossFunction;
        PolicyHiddenLayers = new List<int>(other.PolicyHiddenLayers);
        QHiddenLayers = new List<int>(other.QHiddenLayers);
    }

    /// <summary>The learning rate of the policy.</summary>
    public T PolicyLearningRate { get; set; }

    /// <summary>The learning rate of both critics and of the Lagrange multiplier.</summary>
    public T QLearningRate { get; set; }

    /// <summary>The learning rate of the temperature.</summary>
    public T AlphaLearningRate { get; set; }

    /// <summary>The temperature at the start.</summary>
    public T InitialTemperature { get; set; }

    /// <summary>Whether the temperature is learned. Otherwise it stays at the initial value.</summary>
    public bool AutoTuneTemperature { get; set; } = true;

    /// <summary>The entropy the temperature is tuned towards; null means minus the number of action dimensions.</summary>
    public double? TargetEntropy { get; set; }

    /// <summary>The weight of the conservative penalty. In the Lagrange form it multiplies the learned multiplier; use 1 there for the paper's threshold.</summary>
    public T CQLAlpha { get; set; }

    /// <summary>The actions drawn from each of the three proposals (uniform, the policy here, the policy at the next state).</summary>
    public int CQLNumActions { get; set; } = 10;

    /// <summary>Whether the penalty is scaled by a learned multiplier that aims at CQLTargetActionGap.</summary>
    public bool CQLLagrange { get; set; } = false;

    /// <summary>The gap between sampled and dataset action values that the Lagrange form allows.</summary>
    public T CQLTargetActionGap { get; set; }

    /// <summary>The first updates in which the policy imitates the data instead of following the critics.</summary>
    public int BehaviorCloningSteps { get; set; } = 40_000;

    /// <summary>The loss between a critic's value and its target.</summary>
    public ILossFunction<T> QLossFunction { get; set; } = new MeanSquaredErrorLoss<T>();

    /// <summary>The widths of the policy's ReLU hidden layers.</summary>
    public List<int> PolicyHiddenLayers { get; set; } = new List<int> { 256, 256, 256 };

    /// <summary>The widths of each critic's ReLU hidden layers.</summary>
    public List<int> QHiddenLayers { get; set; } = new List<int> { 256, 256, 256 };
}
