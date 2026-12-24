using AiDotNet.Attributes;
namespace AiDotNet.Models.Options;

/// <summary>Configures the shared features and two output streams of a dueling Q-network.</summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> One stream estimates the value of the current state. The other compares the available
/// actions. Combining them gives a score for each action.</para>
/// <para><b>Architecture:</b> A shared 128-unit hidden layer feeds two streams with one 128-unit hidden layer
/// each.</para>
/// <para><b>Reference:</b> Wang et al. (2016), Dueling Network Architectures for Deep Reinforcement Learning, section
/// 4.2.</para>
/// </remarks>
[PaperDefault(nameof(MaxGradientNorm), 10.0, Source = "Wang et al. 2016, Sec. 4.2")]
[PaperDefault(nameof(BatchSize), 32, Source = "Mnih et al. 2015, Extended Data Table 1")]
[PaperDefault(nameof(TrainFrequency), 4, Source = "Mnih et al. 2015, Extended Data Table 1")]
public class DuelingDQNOptions<T> : DeepQOptions<T>
{
    /// <summary>
    /// Initializes the options with the paper's values: those of DQN and gradients clipped to a norm of 10. The paper
    /// calls its learning rate only "slightly lower" than DQN's; 0.0000625 is the one Rainbow uses.
    /// </summary>
    public DuelingDQNOptions()
    {
        LearningRate = MathHelper.GetNumericOperations<T>().FromDouble(0.0000625);
        MaxGradientNorm = 10.0;
    }

    /// <summary>Copies every option from <paramref name="other"/>.</summary>
    public DuelingDQNOptions(DuelingDQNOptions<T> other) : base(other)
    {
        SharedLayers = new List<int>(other.SharedLayers);
        ValueStreamLayers = new List<int>(other.ValueStreamLayers);
        AdvantageStreamLayers = new List<int>(other.AdvantageStreamLayers);
        SharedGradientScale = other.SharedGradientScale;
    }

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

    /// <summary>
    /// What the gradient from both streams into the shared layers is multiplied by. The paper uses 1/sqrt(2), because
    /// two streams send a gradient back.
    /// </summary>
    /// <value>Defaults to <c>1 / sqrt(2)</c>, about 0.707.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> The shared layers receive updates from both streams. This factor reduces the
    /// combined update so that the shared layers learn at a comparable pace.</para>
    /// </remarks>
    public double SharedGradientScale { get; set; } = 1.0 / Math.Sqrt(2.0);
}
