using AiDotNet.Enums;
using AiDotNet.Models.Options;

namespace AiDotNet.ComputerVision.Segmentation.Medical;

/// <summary>
/// Configuration options for nnU-Net v2 medical segmentation.
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> These options configure the NnUNet model. Default values follow the original paper settings.</para>
/// </remarks>
public class NnUNetOptions : SegmentationModelOptions
{
    /// <summary>Initializes a new instance with default values.</summary>
    public NnUNetOptions()
    {
        NumClasses = 14;
        DropRate = 0;
        ModelSize = NnUNetModelSize.UNet3DFull;
    }

    /// <summary>Initializes a new instance by copying from another instance.</summary>
    /// <param name="other">The options instance to copy from.</param>
    /// <exception cref="ArgumentNullException">Thrown when other is null.</exception>
    public NnUNetOptions(NnUNetOptions other)
    {
        if (other == null)
            throw new ArgumentNullException(nameof(other));

        Seed = other.Seed;
        EmaDecay = other.EmaDecay;
        EvalWithEmaWeights = other.EvalWithEmaWeights;
        MaxGradNorm = other.MaxGradNorm;
        MaxGradNormWasSet = other.MaxGradNormWasSet;
        NumClasses = other.NumClasses;
        DropRate = other.DropRate;
        IgnoreIndex = other.IgnoreIndex;
        ModelSize = other.ModelSize;
    }

    /// <summary>
    /// Gets or sets which published size variant of the model to build.
    /// Default: <c>NnUNetModelSize.UNet3DFull</c>, the configuration the paper reports for volumetric data.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Most of these models were published in several sizes that
    /// trade accuracy against speed and memory. Picking a variant selects the widths and
    /// depths the paper reports for it; it is not a hint, it changes the network that gets
    /// built.
    /// </para>
    /// <para>
    /// Declared here rather than on <see cref="SegmentationModelOptions"/> because each
    /// model names its own variants with its own enum, so there is no shared type to
    /// declare.
    /// </para>
    /// </remarks>
    public NnUNetModelSize ModelSize { get; set; }

    /// <inheritdoc/>
    /// <remarks>The default loss reads class labels, so <see cref="SegmentationModelOptions.IgnoreIndex"/> applies.</remarks>
    private protected override bool SupportsIgnoreIndex => true;

    /// <summary>
    /// Throws when a value on this instance cannot produce a working model.
    /// </summary>
    /// <exception cref="ArgumentException">
    /// Thrown when <see cref="SegmentationModelOptions.NumClasses"/> is not positive, or when
    /// <see cref="SegmentationModelOptions.DropRate"/> is not 0: nnU-Net's planned <c>PlainConvUNet</c> has no dropout.
    /// </exception>
    public void Validate()
    {
        ValidateSegmentationCore();
        if (DropRate != 0)
            throw new ArgumentException($"nnU-Net has no dropout (its planned PlainConvUNet sets no dropout_op), so DropRate must be 0 (was {DropRate}).", nameof(DropRate));
    }
}
