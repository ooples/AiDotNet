using AiDotNet.Attributes;
using AiDotNet.LossFunctions;

namespace AiDotNet.Models.Options;

/// <summary>Configures Conservative Q-Learning (CQL) on a fixed dataset.</summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> The agent learns from recorded actions and rewards. A conservative penalty reduces the
/// chance of assigning high values to actions with little support in the dataset.</para>
/// <para><b>Architecture:</b> The policy and each of two critics use three 256-unit hidden layers by default.</para>
/// <para><b>Reference:</b> Kumar et al. (2020), Conservative Q-Learning for Offline Reinforcement Learning,
/// implementation details appendix.</para>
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
    /// <value>Defaults to 0.00003.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> This controls how far each update moves the policy toward actions that the critics
    /// rate highly.</para>
    /// </remarks>
    public T PolicyLearningRate { get; set; }

    /// <summary>The learning rate of both critics and of the Lagrange multiplier.</summary>
    /// <value>Defaults to 0.0003.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Both critics use this step size to correct their predictions of future
    /// reward.</para>
    /// </remarks>
    public T QLearningRate { get; set; }

    /// <summary>The learning rate of the temperature.</summary>
    /// <value>Defaults to 0.00003.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> With automatic tuning enabled, a higher rate lets the temperature respond faster to
    /// changes in the policy's randomness.</para>
    /// </remarks>
    public T AlphaLearningRate { get; set; }

    /// <summary>The temperature at the start.</summary>
    /// <value>Defaults to 1.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> A higher temperature gives more weight to keeping a range of possible actions.
    /// Disable automatic tuning to keep this value fixed.</para>
    /// </remarks>
    public T InitialTemperature { get; set; }

    /// <summary>Whether the temperature is learned. Otherwise it stays at the initial value.</summary>
    /// <value>Defaults to <see langword="true"/>.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> The agent adjusts the temperature to keep the policy near its target level of
    /// randomness.</para>
    /// </remarks>
    public bool AutoTuneTemperature { get; set; } = true;

    /// <summary>The target entropy for automatic temperature tuning.</summary>
    /// <value>Defaults to <see langword="null"/>, which uses the negative of the action dimension.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> With two continuous action coordinates the automatic target is -2. Set an explicit
    /// value to change the goal for temperature tuning.</para>
    /// </remarks>
    public double? TargetEntropy { get; set; }

    /// <summary>The conservative penalty weight, applied before the optional learned multiplier.</summary>
    /// <value>Defaults to 5.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> A larger weight pushes down estimates for actions outside the dataset more
    /// strongly. Use one to apply the paper's unscaled gap threshold with a learned multiplier.</para>
    /// </remarks>
    public T CQLAlpha { get; set; }

    /// <summary>The actions drawn from each of the three proposals (uniform, the policy here, the policy at the next state).</summary>
    /// <value>Defaults to 10 samples per proposal.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Each state gets samples from a uniform distribution and from the policy at the
    /// current and next states. Ten per source gives 30 candidate actions.</para>
    /// </remarks>
    public int CQLNumActions { get; set; } = 10;

    /// <summary>Whether the penalty is scaled by a learned multiplier that aims at CQLTargetActionGap.</summary>
    /// <value>Defaults to <see langword="false"/>.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Enable this to adjust the penalty strength as the gap between sampled and recorded
    /// action values changes.</para>
    /// </remarks>
    public bool CQLLagrange { get; set; } = false;

    /// <summary>The gap between sampled and dataset action values that the Lagrange form allows.</summary>
    /// <value>Defaults to 10.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> When the learned multiplier is enabled, a smaller allowed gap encourages a stronger
    /// penalty for overly optimistic predictions.</para>
    /// </remarks>
    public T CQLTargetActionGap { get; set; }

    /// <summary>The first updates in which the policy imitates the data instead of following the critics.</summary>
    /// <value>Defaults to 40,000 updates.</value>
    /// <remarks>
    /// <para>The paper does not mention this phase; the default is this library's choice.</para>
    /// <para><b>For Beginners:</b> The policy first learns to reproduce recorded actions. Set this to zero to start
    /// learning from the critic estimates immediately.</para>
    /// </remarks>
    public int BehaviorCloningSteps { get; set; } = 40_000;

    /// <summary>The loss between a critic's value and its target.</summary>
    /// <value>Defaults to mean squared error.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> This measures how far each predicted action value is from the training target.
    /// Larger errors receive a larger penalty.</para>
    /// </remarks>
    public ILossFunction<T> QLossFunction { get; set; } = new MeanSquaredErrorLoss<T>();

    /// <summary>The widths of the policy's ReLU hidden layers.</summary>
    /// <value>Defaults to <c>[256, 256, 256]</c>.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Each entry sets the number of units in one hidden layer used to choose a
    /// distribution of actions for the current observation.</para>
    /// </remarks>
    public List<int> PolicyHiddenLayers { get; set; } = new List<int> { 256, 256, 256 };

    /// <summary>The widths of each critic's ReLU hidden layers.</summary>
    /// <value>Defaults to <c>[256, 256, 256]</c>.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Both critics use the same layer widths to estimate the return of a state and action
    /// pair. Each learns its own weights.</para>
    /// </remarks>
    public List<int> QHiddenLayers { get; set; } = new List<int> { 256, 256, 256 };
}
