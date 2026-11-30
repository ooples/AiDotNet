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
    /// <remarks>
    /// <para>When <c>true</c>, forward execution stores only segment-boundary activations and recomputes interior
    /// layer activations during the backward pass. Set to <c>false</c> to disable checkpointing while keeping an
    /// options instance configured on the builder.</para>
    /// <para><b>For Beginners:</b> Leave this <c>true</c> to trade a small amount of extra compute for much lower
    /// activation memory usage on deep networks, or set <c>false</c> to revert to standard full-activation caching.</para>
    /// </remarks>
    public bool Enabled { get; set; } = true;

    /// <summary>
    /// Gets or sets the number of layers per checkpointed segment, or <c>0</c> to choose <c>sqrt(layerCount)</c> automatically.
    /// </summary>
    /// <value>Non-negative integer; defaults to <c>0</c> (automatic segment sizing).</value>
    /// <remarks>
    /// <para>Smaller segment sizes retain fewer boundary tensors (saving more memory at the cost of recomputing shorter
    /// segments more frequently), whereas <c>0</c> selects <c>ceil(sqrt(L))</c> once the network's layers are materialized
    /// to balance activation memory and recomputation overhead.</para>
    /// <para><b>For Beginners:</b> Leave this at <c>0</c> so AiDotNet picks a balanced checkpoint interval automatically,
    /// or set a small number like <c>1</c> or <c>2</c> for maximum memory savings.</para>
    /// </remarks>
    public int CheckpointEveryNLayers { get; set; } = 0;

    /// <summary>
    /// Gets or sets how global gradient-norm clipping is computed during checkpointed and streaming backward passes.
    /// </summary>
    /// <value>Defaults to <see cref="StreamingGradientClipMode.ExactStagedGlobalNorm"/>.</value>
    /// <remarks>
    /// <para>Controls how global L2 gradient clipping interacts with per-segment checkpoint flushing:
    /// <see cref="StreamingGradientClipMode.ExactStagedGlobalNorm"/> stages compact parameter gradients and clips by the
    /// exact global norm before updating parameters; <see cref="StreamingGradientClipMode.ExactTwoPassCheckpointed"/>
    /// measures the exact global norm in Pass 1 and applies scaled updates per segment in Pass 2; and
    /// <see cref="StreamingGradientClipMode.AdaptiveEmaClamped"/> uses a single-pass EMA estimate bounded by a per-segment ceiling.</para>
    /// <para><b>For Beginners:</b> Leave this at <see cref="StreamingGradientClipMode.ExactStagedGlobalNorm"/> for exact
    /// gradient clipping with low activation memory, or choose <see cref="StreamingGradientClipMode.ExactTwoPassCheckpointed"/>
    /// when parameter-gradient staging itself is tight on memory.</para>
    /// </remarks>
    public StreamingGradientClipMode GradientClipMode { get; set; } = StreamingGradientClipMode.ExactStagedGlobalNorm;

    /// <summary>
    /// Gets or sets an optional global gradient L2 norm clipping threshold (<c>0</c> disables network clipping; <c>null</c> keeps the model/optimizer configuration).
    /// </summary>
    /// <value>A finite non-negative threshold, or <c>null</c> (the default) to inherit the model or optimizer setting.</value>
    /// <remarks>
    /// <para>When set to a positive value, layer-owned parameter gradients are scaled jointly whenever their global L2 norm
    /// exceeds <see cref="MaxGradientNorm"/>. Setting <c>0</c> explicitly disables the network-level clip override while
    /// respecting any explicit optimizer clip configuration; leaving it <c>null</c> keeps the model's existing threshold.</para>
    /// <para><b>For Beginners:</b> This caps how large a single training update can be so one outlier batch cannot derail
    /// learning. A value of <c>1.0</c> is a common choice for deep networks; leave it <c>null</c> to use the default limit.</para>
    /// </remarks>
    public double? MaxGradientNorm { get; set; }

    /// <summary>
    /// Gets or sets whether streaming steps retain a shadow snapshot of per-parameter gradients for post-step inspection via <c>GetParameterGradients()</c>.
    /// </summary>
    /// <value>Defaults to <c>false</c> so streaming steps avoid allocating unscoped shadow copies.</value>
    /// <remarks>
    /// <para>When <c>false</c>, per-segment gradients are released immediately after staging or applying optimizer updates.
    /// Set to <c>true</c> to retain a copy of the latest step's gradients (up to the model's scalar cap) for post-step diagnostics.</para>
    /// <para><b>For Beginners:</b> Leave this <c>false</c> during normal training to minimize memory use; enable it only
    /// when you explicitly call <c>GetParameterGradients()</c> to inspect gradients after a step.</para>
    /// </remarks>
    public bool RetainLastStepGradients { get; set; } = false;

    /// <summary>
    /// Gets or sets whether the GPU activation cache is dropped at the end of each checkpointed/streaming step when graph capture is not active.
    /// </summary>
    /// <value>Defaults to <c>true</c>.</value>
    /// <remarks>
    /// <para>Releases cached device activation buffers after each step when static graph capture is inactive so
    /// recomputed segment intermediates do not accumulate across variable-shape batches.</para>
    /// <para><b>For Beginners:</b> Keep this <c>true</c> to prevent unused GPU activation buffers from piling up between
    /// steps; set <c>false</c> only for fixed-shape workloads when prioritizing pool reuse over free VRAM.</para>
    /// </remarks>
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
