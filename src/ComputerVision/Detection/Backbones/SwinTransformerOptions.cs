using AiDotNet.Enums;
using AiDotNet.Models.Options;

namespace AiDotNet.ComputerVision.Detection.Backbones;

/// <summary>
/// Configuration options for the SwinTransformer detection backbone.
/// </summary>
/// <remarks>
/// <para>
/// Introduced by issue #2090: these values were constructor parameters, so the backbone advertised
/// no configuration surface at all and nothing could be set through an options object.
/// </para>
/// </remarks>
public class SwinTransformerOptions : DetectionBackboneOptions
{
    /// <summary>
    /// Gets or sets which published size of the model to build. Default: <c>SwinVariant.SwinTiny</c>.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The same architecture is usually published at several sizes. A bigger
    /// one is more accurate and slower; a smaller one fits where the big one will not. Picking a
    /// variant selects the widths and depths the paper reports for it - it changes the network that
    /// gets built, not merely how it is labelled.
    /// </para>
    /// </remarks>
    public SwinVariant Variant { get; set; } = SwinVariant.SwinTiny;

    /// <summary>
    /// Side length, in patches, of the local window self-attention is computed within. Default: <c>7</c>.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> Swin computes attention inside small windows instead of across the whole image, which is what makes it affordable at high resolution. The paper uses 7.</para>
    /// </remarks>
    public int WindowSize { get; set; } = 7;

    /// <summary>
    /// The largest probability of skipping a block for one image during training (stochastic depth); it rises evenly from 0 at
    /// the first block to this at the last. Default: 0. The authors' detectors use 0.2.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> randomly leaving out parts of a deep network while it learns keeps it from relying on any one
    /// of them. It changes nothing once training is over.</para>
    /// </remarks>
    public double StochasticDepthRate { get; set; }

    /// <summary>
    /// The first stage, counted from 0, whose feature map ends in a layer norm, or null for no such norms. Setting it selects the
    /// network of the authors' detection code, which also shifts the windows of a map that fits in one window. Default: null.
    /// </summary>
    internal int? FirstNormalizedStage { get; set; }

    /// <summary>
    /// Throws when a value on this instance cannot produce a working backbone.
    /// </summary>
    /// <exception cref="ArgumentException">
    /// Thrown when a dimension or multiplier is not greater than zero.
    /// </exception>
    public void Validate()
    {
        ValidateBackboneCore();
        Require(WindowSize, nameof(WindowSize));
        if (!(StochasticDepthRate >= 0 && StochasticDepthRate < 1))
            throw new ArgumentException($"{nameof(StochasticDepthRate)} must be at least 0 and below 1, but was {StochasticDepthRate}.", nameof(StochasticDepthRate));
    }
}
