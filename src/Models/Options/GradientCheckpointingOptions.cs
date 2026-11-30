using System;

namespace AiDotNet.Models.Options;

/// <summary>
/// Configures activation gradient checkpointing for <c>AiModelBuilder.ConfigureGradientCheckpointing</c>.
/// </summary>
/// <remarks>
/// <para>
/// Gradient checkpointing partitions a deep network into segments of <see cref="CheckpointEveryNLayers"/> layers,
/// storing only segment-boundary activations during the forward pass and recomputing interior activations on demand
/// during backward. When paired with streaming training, gradients at each segment boundary are flushed immediately
/// to the streaming optimizer via batched GPU updates.
/// </para>
/// <para><b>For Beginners:</b> Deep models normally keep every layer's intermediate output in memory until the
/// backward pass finishes. Gradient checkpointing saves memory by keeping only periodic checkpoints and recalculating
/// the layers in between, allowing deeper models or larger batch sizes on the same GPU.</para>
/// <example>
/// <code>
/// var options = new GradientCheckpointingOptions
/// {
///     Enabled = true,
///     CheckpointEveryNLayers = 4,
/// };
/// options.Validate();
/// </code>
/// </example>
/// </remarks>
public class GradientCheckpointingOptions : ModelOptions
{
    /// <summary>Initializes a new instance with default settings.</summary>
    public GradientCheckpointingOptions() { }

    /// <summary>Initializes a new instance with explicit enablement and segment length.</summary>
    /// <param name="enabled">Whether gradient checkpointing is enabled.</param>
    /// <param name="checkpointEveryNLayers">Layers per checkpointed segment, or <c>0</c> for automatic <c>sqrt(L)</c> sizing.</param>
    public GradientCheckpointingOptions(bool enabled, int checkpointEveryNLayers = 0)
    {
        Enabled = enabled;
        CheckpointEveryNLayers = checkpointEveryNLayers;
    }

    /// <summary>Initializes a new instance by copying from another instance.</summary>
    /// <param name="other">The options instance to copy from.</param>
    /// <exception cref="ArgumentNullException"><paramref name="other"/> is null.</exception>
    public GradientCheckpointingOptions(GradientCheckpointingOptions other)
        : base(other ?? throw new ArgumentNullException(nameof(other)))
    {
        Enabled = other.Enabled;
        CheckpointEveryNLayers = other.CheckpointEveryNLayers;
        GradientClipMode = other.GradientClipMode;
        MaxGradientNorm = other.MaxGradientNorm;
        RetainLastStepGradients = other.RetainLastStepGradients;
        DropGpuActivationCacheEachStep = other.DropGpuActivationCacheEachStep;
    }

    /// <summary>Gets or sets whether activation gradient checkpointing is enabled.</summary>
    /// <value>Defaults to <c>true</c>.</value>
    public bool Enabled { get; set; } = true;

    /// <summary>
    /// Gets or sets the number of layers per checkpointed segment, or <c>0</c> to choose <c>sqrt(layerCount)</c> automatically.
    /// </summary>
    /// <value>Non-negative integer; defaults to <c>0</c> (automatic segment sizing).</value>
    public int CheckpointEveryNLayers { get; set; } = 0;

    /// <summary>
    /// Gets or sets how global gradient-norm clipping is computed during checkpointed and streaming backward passes.
    /// </summary>
    /// <value>Defaults to <see cref="StreamingGradientClipMode.ExactStagedGlobalNorm"/>.</value>
    public StreamingGradientClipMode GradientClipMode { get; set; } = StreamingGradientClipMode.ExactStagedGlobalNorm;

    /// <summary>
    /// Gets or sets an optional global gradient L2 norm clipping threshold (<c>0</c> disables network clipping; <c>null</c> keeps the model/optimizer configuration).
    /// </summary>
    public double? MaxGradientNorm { get; set; }

    /// <summary>
    /// Gets or sets whether streaming steps retain a shadow snapshot of per-parameter gradients for post-step inspection via <c>GetParameterGradients()</c>.
    /// </summary>
    /// <value>Defaults to <c>false</c> so streaming steps avoid allocating unscoped shadow copies.</value>
    public bool RetainLastStepGradients { get; set; } = false;

    /// <summary>
    /// Gets or sets whether the GPU activation cache is dropped at the end of each checkpointed/streaming step when graph capture is not active.
    /// </summary>
    /// <value>Defaults to <c>true</c>.</value>
    public bool DropGpuActivationCacheEachStep { get; set; } = true;

    /// <summary>Validates option values and throws if any setting is out of range.</summary>
    /// <exception cref="ArgumentOutOfRangeException">Any option value is out of range.</exception>
    public void Validate()
    {
        if (CheckpointEveryNLayers < 0)
        {
            throw new ArgumentOutOfRangeException(
                nameof(CheckpointEveryNLayers),
                CheckpointEveryNLayers,
                "CheckpointEveryNLayers must be non-negative (0 selects sqrt(layerCount) automatically).");
        }

        if (!Enum.IsDefined(typeof(StreamingGradientClipMode), GradientClipMode))
        {
            throw new ArgumentOutOfRangeException(
                nameof(GradientClipMode),
                GradientClipMode,
                "GradientClipMode must be a defined StreamingGradientClipMode value.");
        }

        if (MaxGradientNorm is double maxNorm && (maxNorm < 0.0 || double.IsNaN(maxNorm) || double.IsInfinity(maxNorm)))
        {
            throw new ArgumentOutOfRangeException(
                nameof(MaxGradientNorm),
                maxNorm,
                "MaxGradientNorm must be a finite, non-negative value when set (0 disables network gradient clipping).");
        }
    }
}
