using AiDotNet.Attributes;
using AiDotNet.LossFunctions;

namespace AiDotNet.Models.Options;

/// <summary>Configures Soft Actor-Critic (SAC) for continuous control.</summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> The actor learns a range of actions and two critics estimate their returns. The
/// temperature sets how much the actor values keeping several choices open while it learns.</para>
/// <para><b>Architecture:</b> The policy and each critic use two 256-unit hidden layers by default.</para>
/// <para><b>Reference:</b> Haarnoja et al. (2018), Soft Actor-Critic Algorithms and Applications, Table 1.</para>
/// </remarks>
[PaperDefault(nameof(PolicyLearningRate), 0.0003, Source = "Haarnoja et al. 2018b, Table 1")]
[PaperDefault(nameof(QLearningRate), 0.0003, Source = "Haarnoja et al. 2018b, Table 1")]
[PaperDefault(nameof(AlphaLearningRate), 0.0003, Source = "Haarnoja et al. 2018b, Table 1")]
[PaperDefault(nameof(DiscountFactor), 0.99, Source = "Haarnoja et al. 2018b, Table 1")]
[PaperDefault(nameof(ReplayBufferSize), 1000000, Source = "Haarnoja et al. 2018b, Table 1")]
[PaperDefault(nameof(BatchSize), 256, Source = "Haarnoja et al. 2018b, Table 1")]
[PaperDefault(nameof(TargetUpdateTau), 0.005, Source = "Haarnoja et al. 2018b, Table 1")]
[PaperDefault(nameof(GradientSteps), 1, Source = "Haarnoja et al. 2018b, Table 1")]
public class SACOptions<T> : OffPolicyAgentOptions<T>
{
    /// <summary>Initializes the options with the values of the authors' code.</summary>
    public SACOptions()
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        PolicyLearningRate = numOps.FromDouble(0.0003);
        QLearningRate = numOps.FromDouble(0.0003);
        AlphaLearningRate = numOps.FromDouble(0.0003);
        TargetUpdateTau = numOps.FromDouble(0.005);
        InitialTemperature = numOps.One;
        BatchSize = 256;
        WarmupSteps = 1000;
        RandomWarmupActions = true;
    }

    /// <summary>Copies every option from <paramref name="other"/>.</summary>
    public SACOptions(SACOptions<T> other) : base(other)
    {
        PolicyLearningRate = other.PolicyLearningRate;
        QLearningRate = other.QLearningRate;
        AlphaLearningRate = other.AlphaLearningRate;
        InitialTemperature = other.InitialTemperature;
        AutoTuneTemperature = other.AutoTuneTemperature;
        TargetEntropy = other.TargetEntropy;
        QLossFunction = other.QLossFunction;
        PolicyHiddenLayers = new List<int>(other.PolicyHiddenLayers);
        QHiddenLayers = new List<int>(other.QHiddenLayers);
    }

    /// <summary>The learning rate of the actor.</summary>
    /// <value>Defaults to 0.0003.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> This controls how far each update moves the policy toward actions that the critics
    /// rate highly.</para>
    /// </remarks>
    public T PolicyLearningRate { get; set; }

    /// <summary>The learning rate of both critics.</summary>
    /// <value>Defaults to 0.0003.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Both critics use this step size to correct their predictions of future
    /// reward.</para>
    /// </remarks>
    public T QLearningRate { get; set; }

    /// <summary>The learning rate of the temperature.</summary>
    /// <value>Defaults to 0.0003.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> With automatic tuning enabled, a higher rate lets the temperature respond faster to
    /// changes in the policy's randomness.</para>
    /// </remarks>
    public T AlphaLearningRate { get; set; }

    /// <summary>The temperature at the start: how much entropy counts against reward.</summary>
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

    /// <summary>The loss between a critic's value and its target.</summary>
    /// <value>Defaults to mean squared error.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> This measures how far each predicted action value is from the training target.
    /// Larger errors receive a larger penalty.</para>
    /// </remarks>
    public ILossFunction<T> QLossFunction { get; set; } = new MeanSquaredErrorLoss<T>();

    /// <summary>The widths of the actor's ReLU hidden layers.</summary>
    /// <value>Defaults to <c>[256, 256]</c>.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Each entry sets the number of units in one hidden layer used to choose a
    /// distribution of actions for the current observation.</para>
    /// </remarks>
    public List<int> PolicyHiddenLayers { get; set; } = new List<int> { 256, 256 };

    /// <summary>The widths of each critic's ReLU hidden layers.</summary>
    /// <value>Defaults to <c>[256, 256]</c>.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Both critics use the same layer widths to estimate the return of a state and action
    /// pair. Each learns its own weights.</para>
    /// </remarks>
    public List<int> QHiddenLayers { get; set; } = new List<int> { 256, 256 };
}
