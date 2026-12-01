namespace AiDotNet.Models.Options;

/// <summary>
/// Controls how global gradient-norm clipping is computed and applied during streaming and
/// activation-checkpointed training steps.
/// </summary>
/// <remarks>
/// <para>
/// Naive single-pass streaming clipping that uses a previous-step exponential moving average (EMA)
/// of the gradient norm leaves sudden single-step gradient spikes unclipped on the exact step they
/// occur, which can corrupt optimizer moments or produce <c>NaN</c>/<c>Infinity</c> weights. The exact
/// modes below guarantee current-step global L2 norm clipping before any parameter is mutated.
/// </para>
/// <para><b>For Beginners:</b> Gradient clipping prevents unusually large updates ("gradient spikes")
/// from destabilizing training. The default (<see cref="ExactStagedGlobalNorm"/>) measures the exact
/// size of the current step's gradients while still freeing intermediate layer activations early to
/// save memory.</para>
/// </remarks>
internal enum StreamingGradientClipMode
{
    /// <summary>
    /// Single backward pass that frees interior segment activations immediately per segment while
    /// staging compact per-parameter gradients <c>O(P)</c>, accumulates the exact current-step global
    /// L2 norm across all unique parameters, and clips all staged gradients by
    /// <c>min(1.0, maxNorm / (globalNorm + 1e-6))</c> before mutating any parameter. This is the default.
    /// </summary>
    ExactStagedGlobalNorm = 0,

    /// <summary>
    /// Single backward pass that stages accumulated per-parameter gradients in host memory <c>O(P)</c>
    /// so GPU VRAM holds at most one checkpoint segment's activations at a time, then computes the
    /// exact current-step global L2 norm, clips, and steps the optimizer.
    /// </summary>
    ExactHostStagedGlobalNorm = 1,

    /// <summary>
    /// Two-pass checkpointed backward with zero <c>O(P)</c> full-model gradient staging for ultra-large
    /// parameter counts: Pass 1 accumulates exact per-segment squared gradient norms without retaining
    /// segment activations; Pass 2 scales each segment's gradients by the exact current-step clip factor
    /// and flushes updates via batched streaming steps.
    /// </summary>
    ExactTwoPassCheckpointed = 2,

    /// <summary>
    /// Explicit opt-in approximate single-pass mode using an EMA of prior steps' global gradient norms,
    /// augmented with a mandatory per-segment safety ceiling
    /// (<c>min(emaScale, maxNorm / (segmentNorm + 1e-6))</c> whenever <c>segmentNorm &gt; maxNorm</c>)
    /// so single-step gradient spikes cannot update parameters unclipped. Never enabled automatically.
    /// </summary>
    AdaptiveEmaClamped = 3,
}
