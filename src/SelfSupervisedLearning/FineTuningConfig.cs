namespace AiDotNet.SelfSupervisedLearning;

/// <summary>
/// Configuration for fine-tuning SSL pretrained encoders.
/// </summary>
public class FineTuningConfig
{
    /// <summary>Fine-tuning strategy.</summary>
    public FineTuningStrategy Strategy { get; set; } = FineTuningStrategy.FullFineTuning;

    /// <summary>Number of epochs (default: 100).</summary>
    public int? Epochs { get; set; }

    /// <summary>Samples per step (default: 256).</summary>
    public int? BatchSize { get; set; }

    /// <summary>Learning rate of the classifier at the start (default: 0.01).</summary>
    public double? LearningRate { get; set; }

    /// <summary>Learning rate multiplier for encoder (default: 0.1).</summary>
    public double EncoderLRMultiplier { get; set; } = 0.1;

    /// <summary>Weight decay (default: 0).</summary>
    public double WeightDecay { get; set; }

    /// <summary>Seed of the order of the samples (default: random).</summary>
    public int? Seed { get; set; }
}
