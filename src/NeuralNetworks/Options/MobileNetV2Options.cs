using AiDotNet.Attributes;

namespace AiDotNet.NeuralNetworks.Options;

/// <summary>
/// Configuration options for the MobileNetV2Network.
/// </summary>
public class MobileNetV2Options : ImageClassifierOptions
{
    /// <summary>
    /// Initializes a new instance of the <see cref="MobileNetV2Options"/> class.
    /// </summary>
    public MobileNetV2Options()
    {
        LabelSmoothing = 0.1;
    }

    /// <summary>
    /// Initializes a new instance of the <see cref="MobileNetV2Options"/> class
    /// by copying an existing options instance.
    /// </summary>
    /// <param name="other">The options instance to copy.</param>
    public MobileNetV2Options(MobileNetV2Options other)
        : base(other)
    {
        DropoutRate = other.DropoutRate;
        DisableFusedOptimizerStep = other.DisableFusedOptimizerStep;
    }

    /// <summary>The share of the pooled features dropped before the final layer while training; 0.2 by default.</summary>
    [PaperDefault(0.2, Source = "Official code (tensorflow/models, mobilenet_v2.training_scope): dropout_keep_prob 0.8")]
    public double DropoutRate { get; set; } = 0.2;

    /// <summary>
    /// Gets or sets whether MobileNetV2 should bypass the generic fused
    /// compiled optimizer step and train through the eager tape path.
    /// </summary>
    /// <remarks>
    /// Defaults to <see langword="false"/>: the compiled step reproduces the eager tape's loss and update for the
    /// stem and the inverted-residual blocks MobileNetV2 builds (with and without expansion, stride 1 with the
    /// residual add, stride 2; #2382). It was <see langword="true"/>
    /// while the eager path froze the top-level batch-norm statistics and the compiled step did not, which read as a
    /// plan defect. Set it to train through the eager tape instead.
    /// </remarks>
    public bool DisableFusedOptimizerStep { get; set; } = false;

    /// <inheritdoc/>
    public override void Validate()
    {
        base.Validate();
        ValidateRate(DropoutRate, nameof(DropoutRate));
    }
}
