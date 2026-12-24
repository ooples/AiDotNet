using AiDotNet.Attributes;
using AiDotNet.LossFunctions;

namespace AiDotNet.Models.Options;

/// <summary>Configures the components of a Rainbow deep Q-network.</summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> Rainbow combines Double Q-learning, dueling streams, prioritized replay, multi-step
/// returns, a distribution over possible returns and noisy weights for exploration.</para>
/// <para><b>Architecture:</b> The shared layer and the hidden layer in each stream have 128 units each by default. The
/// distributional head predicts 51 probabilities per action.</para>
/// <para><b>Reference:</b> Hessel et al. (2018), Rainbow: Combining Improvements in Deep Reinforcement Learning, Table
/// 1.</para>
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
    /// <value>Defaults to <see langword="true"/>.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> The agent explores by varying network weights. Turn this off to use the epsilon
    /// schedule for random actions.</para>
    /// </remarks>
    public bool UseNoisyNetworks { get; set; } = true;

    /// <summary>The initial noise scale sigma_0 of the noisy layers.</summary>
    /// <value>Defaults to 0.5.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> This sets how much the noisy weights can vary at the start of training. A larger
    /// scale produces more exploration.</para>
    /// </remarks>
    public double NoisyNetSigma { get; set; } = 0.5;

    /// <summary>The widths of the ReLU layers both streams share.</summary>
    /// <value>Defaults to <c>[128]</c>.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Both streams read the same features from these layers. Each entry specifies the
    /// number of units in one layer before the split.</para>
    /// </remarks>
    public List<int> SharedLayers { get; set; } = new List<int> { 128 };

    /// <summary>The widths of the ReLU layers of the state-value stream.</summary>
    /// <value>Defaults to <c>[128]</c>.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> These layers estimate how promising the state is overall, independently of the next
    /// action.</para>
    /// </remarks>
    public List<int> ValueStreamLayers { get; set; } = new List<int> { 128 };

    /// <summary>The widths of the ReLU layers of the advantage stream.</summary>
    /// <value>Defaults to <c>[128]</c>.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> These layers estimate how much better or worse each action is than the alternatives
    /// in the same state.</para>
    /// </remarks>
    public List<int> AdvantageStreamLayers { get; set; } = new List<int> { 128 };

    /// <summary>What the gradient from both streams into the shared layers is multiplied by (Wang et al., 2016).</summary>
    /// <value>Defaults to <c>1 / sqrt(2)</c>, about 0.707.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> The shared layers receive updates from both streams. This factor reduces the
    /// combined update so that the shared layers learn at a comparable pace.</para>
    /// </remarks>
    public double SharedGradientScale { get; set; } = 1.0 / Math.Sqrt(2.0);

    /// <summary>The number of rewards summed before the value of the state reached is added.</summary>
    /// <value>Defaults to 3 steps.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> The update combines up to three observed rewards before estimating the rest of the
    /// return. Use one for a single-step target.</para>
    /// </remarks>
    public int NSteps { get; set; } = 3;

    /// <summary>Whether the agent learns the distribution of the return (C51) instead of its mean.</summary>
    /// <value>Defaults to <see langword="true"/>.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> The agent learns the chance of each possible return on a fixed grid. Turning this
    /// off makes it predict one average return per action.</para>
    /// </remarks>
    public bool UseDistributional { get; set; } = true;

    /// <summary>The number of values the return distribution is spread over.</summary>
    /// <value>Defaults to 51.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Each atom is one point on the return grid. More atoms give finer resolution between
    /// the lower and upper bounds.</para>
    /// </remarks>
    public int NumAtoms { get; set; } = 51;

    /// <summary>The lowest return the distribution can express.</summary>
    /// <value>Defaults to -10.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Returns below this lower bound are represented at the first point on the
    /// distributional grid.</para>
    /// </remarks>
    public double VMin { get; set; } = -10.0;

    /// <summary>The highest return the distribution can express.</summary>
    /// <value>Defaults to 10.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Returns above this upper bound are represented at the last point on the
    /// distributional grid.</para>
    /// </remarks>
    public double VMax { get; set; } = 10.0;
}
