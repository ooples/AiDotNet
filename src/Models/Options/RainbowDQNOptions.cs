using AiDotNet.Attributes;
using AiDotNet.LossFunctions;

namespace AiDotNet.Models.Options;

/// <summary>
/// Configuration options for Rainbow DQN agent.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// Rainbow DQN combines six extensions to DQN:
/// 1. Double Q-learning: Reduces overestimation bias
/// 2. Dueling networks: Separates value and advantage streams
/// 3. Prioritized replay: Samples important experiences more frequently
/// 4. Multi-step learning: Uses n-step returns for better credit assignment
/// 5. Distributional RL: Learns full distribution of returns (C51)
/// 6. Noisy networks: Parameter noise for exploration
/// </remarks>
[PaperDefault(nameof(LearningRate), 6.25e-05, Source = "Hessel et al. 2018, Table 1")]
[PaperDefault(nameof(WarmupSteps), 20000, Source = "Hessel et al. 2018, Table 1: 80K frames of 4 steps")]
[PaperDefault(nameof(TargetUpdateFrequency), 8000, Source = "Hessel et al. 2018, Table 1: 32K frames of 4 steps")]
[PaperDefault(nameof(NoisyNetSigma), 0.5, Source = "Hessel et al. 2018, Table 1")]
[PaperDefault(nameof(PriorityAlpha), 0.5, Source = "Hessel et al. 2018, Table 1")]
[PaperDefault(nameof(PriorityBeta), 0.4, Source = "Hessel et al. 2018, Table 1")]
[PaperDefault(nameof(NSteps), 3, Source = "Hessel et al. 2018, Table 1")]
[PaperDefault(nameof(NumAtoms), 51, Source = "Hessel et al. 2018, Table 1")]
[PaperDefault(nameof(VMin), -10.0, Source = "Hessel et al. 2018, Table 1")]
[PaperDefault(nameof(VMax), 10.0, Source = "Hessel et al. 2018, Table 1")]
public class RainbowDQNOptions<T> : DeepQOptions<T>
{
    /// <summary>Initializes the options with the paper's values (Hessel et al. 2018, Table 1), counted in agent steps.</summary>
    public RainbowDQNOptions()
    {
        LearningRate = MathHelper.GetNumericOperations<T>().FromDouble(0.0000625);
        LossFunction = new HuberLoss<T>();
        SumLossOverBatch = false;
        MaxGradientNorm = 10.0;
        WarmupSteps = 20_000;
        TargetUpdateFrequency = 8_000;
        EpsilonEnd = 0.01;
        EpsilonDecaySteps = 62_500;
        UsePrioritizedReplay = true;
        PriorityAlpha = 0.5;
        PriorityBetaSteps = 50_000_000;
    }

    /// <summary>Copies every option from <paramref name="other"/>.</summary>
    public RainbowDQNOptions(RainbowDQNOptions<T> other) : base(other)
    {
        UseNoisyNetworks = other.UseNoisyNetworks;
        NoisyNetSigma = other.NoisyNetSigma;
        SharedLayers = new List<int>(other.SharedLayers);
        ValueStreamLayers = new List<int>(other.ValueStreamLayers);
        AdvantageStreamLayers = new List<int>(other.AdvantageStreamLayers);
        SharedGradientScale = other.SharedGradientScale;
        NSteps = other.NSteps;
        UseDistributional = other.UseDistributional;
        NumAtoms = other.NumAtoms;
        VMin = other.VMin;
        VMax = other.VMax;
    }

    /// <summary>
    /// Whether the agent explores through noise in the weights of both streams instead of random actions. The epsilon
    /// settings then have no effect, as in the paper, where epsilon is 0.
    /// </summary>
    public bool UseNoisyNetworks { get; set; } = true;

    /// <summary>The initial noise scale sigma_0 of the noisy layers.</summary>
    public double NoisyNetSigma { get; set; } = 0.5;

    /// <summary>The widths of the ReLU layers both streams share.</summary>
    public List<int> SharedLayers { get; set; } = new List<int> { 128 };

    /// <summary>The widths of the ReLU layers of the state-value stream.</summary>
    public List<int> ValueStreamLayers { get; set; } = new List<int> { 128 };

    /// <summary>The widths of the ReLU layers of the advantage stream.</summary>
    public List<int> AdvantageStreamLayers { get; set; } = new List<int> { 128 };

    /// <summary>What the gradient from both streams into the shared layers is multiplied by (Wang et al., 2016).</summary>
    public double SharedGradientScale { get; set; } = 1.0 / Math.Sqrt(2.0);

    /// <summary>The number of rewards summed before the value of the state reached is added.</summary>
    public int NSteps { get; set; } = 3;

    /// <summary>Whether the agent learns the distribution of the return (C51) instead of its mean.</summary>
    public bool UseDistributional { get; set; } = true;

    /// <summary>The number of values the return distribution is spread over.</summary>
    public int NumAtoms { get; set; } = 51;

    /// <summary>The lowest return the distribution can express.</summary>
    public double VMin { get; set; } = -10.0;

    /// <summary>The highest return the distribution can express.</summary>
    public double VMax { get; set; } = 10.0;
}
