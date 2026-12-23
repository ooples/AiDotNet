using AiDotNet.Attributes;
namespace AiDotNet.Models.Options;

/// <summary>
/// Configuration options for Dueling DQN agent.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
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
    public List<int> SharedLayers { get; set; } = new List<int> { 128 };

    /// <summary>The widths of the ReLU layers of the state-value stream.</summary>
    public List<int> ValueStreamLayers { get; set; } = new List<int> { 128 };

    /// <summary>The widths of the ReLU layers of the advantage stream.</summary>
    public List<int> AdvantageStreamLayers { get; set; } = new List<int> { 128 };

    /// <summary>
    /// What the gradient from both streams into the shared layers is multiplied by. The paper uses 1/sqrt(2), because
    /// two streams send a gradient back.
    /// </summary>
    public double SharedGradientScale { get; set; } = 1.0 / Math.Sqrt(2.0);
}
