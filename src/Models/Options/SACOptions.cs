using AiDotNet.Attributes;
using AiDotNet.LossFunctions;

namespace AiDotNet.Models.Options;

/// <summary>
/// Configuration options for Soft Actor-Critic (SAC) agents.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// SAC is a state-of-the-art off-policy actor-critic algorithm that combines maximum
/// entropy RL with stable off-policy learning. It's particularly effective for
/// continuous control tasks and is known for excellent sample efficiency and robustness.
/// </para>
/// <para><b>For Beginners:</b>
/// SAC is one of the best algorithms for continuous control (like robot movement).
///
/// Key innovations:
/// - **Maximum Entropy**: Encourages exploration by being "random on purpose"
/// - **Off-Policy**: Learns from old experiences (sample efficient)
/// - **Twin Q-Networks**: Uses two Q-functions to prevent overestimation
/// - **Automatic Tuning**: Adjusts exploration automatically
///
/// Think of it like learning to drive while staying diverse in your driving style -
/// you don't just learn one way to drive, you stay flexible and adaptable.
///
/// Used by: Robotic manipulation, dexterous control, autonomous systems
/// </para>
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
    public T PolicyLearningRate { get; set; }

    /// <summary>The learning rate of both critics.</summary>
    public T QLearningRate { get; set; }

    /// <summary>The learning rate of the temperature.</summary>
    public T AlphaLearningRate { get; set; }

    /// <summary>The temperature at the start: how much entropy counts against reward.</summary>
    public T InitialTemperature { get; set; }

    /// <summary>Whether the temperature is learned. Otherwise it stays at the initial value.</summary>
    public bool AutoTuneTemperature { get; set; } = true;

    /// <summary>The entropy the temperature is tuned towards; null means minus the number of action dimensions.</summary>
    public double? TargetEntropy { get; set; }

    /// <summary>The loss between a critic's value and its target.</summary>
    public ILossFunction<T> QLossFunction { get; set; } = new MeanSquaredErrorLoss<T>();

    /// <summary>The widths of the actor's ReLU hidden layers.</summary>
    public List<int> PolicyHiddenLayers { get; set; } = new List<int> { 256, 256 };

    /// <summary>The widths of each critic's ReLU hidden layers.</summary>
    public List<int> QHiddenLayers { get; set; } = new List<int> { 256, 256 };
}
