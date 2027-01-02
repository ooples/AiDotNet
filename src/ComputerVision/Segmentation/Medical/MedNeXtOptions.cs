using AiDotNet.Enums;
using AiDotNet.Models.Options;

namespace AiDotNet.ComputerVision.Segmentation.Medical;

/// <summary>
/// Configuration options for MedNeXt medical segmentation.
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> These options configure the MedNeXt model. Default values follow the original paper settings.</para>
/// </remarks>
public class MedNeXtOptions : SegmentationModelOptions
{
    /// <summary>Initializes a new instance with default values.</summary>
    public MedNeXtOptions()
    {
        NumClasses = 14;
        DropRate = 0;
        ModelSize = MedNeXtModelSize.Small;
    }

    /// <summary>Initializes a new instance by copying from another instance.</summary>
    /// <param name="other">The options instance to copy from.</param>
    /// <exception cref="ArgumentNullException">Thrown when other is null.</exception>
    public MedNeXtOptions(MedNeXtOptions other)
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
        SpatialDimensions = other.SpatialDimensions;
        KernelSize = other.KernelSize;
    }

    /// <summary>
    /// Gets or sets which published size variant of the model to build.
    /// Default: <c>MedNeXtModelSize.Small</c>.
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
    public MedNeXtModelSize ModelSize { get; set; }

    /// <summary>
    /// Gets or sets whether the network convolves images (2) or volumes (3).
    /// Default: <c>3</c>, the paper's volumetric setting.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> With 2 the model segments images <c>[C, H, W]</c>; with 3 it segments volumes
    /// <c>[C, D, H, W]</c> (CT or MRI scans) with 3D convolutions, the setting of the paper's experiments. The
    /// reference implementation offers both. Every spatial side must be a multiple of 16.
    /// </para>
    /// </remarks>
    public int SpatialDimensions { get; set; } = 3;

    /// <summary>
    /// Gets or sets the side of the depthwise convolution kernels.
    /// Default: <c>3</c> (the paper's k3 models; its k5 models use 5).
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Larger kernels let every block see a wider neighbourhood. The paper trains k3 models and
    /// then initializes k5 models from them (UpKern).
    /// </para>
    /// </remarks>
    public int KernelSize { get; set; } = 3;

    /// <inheritdoc/>
    /// <remarks>The default loss reads class labels, so <see cref="SegmentationModelOptions.IgnoreIndex"/> applies.</remarks>
    private protected override bool SupportsIgnoreIndex => true;

    /// <summary>
    /// Throws when a value on this instance cannot produce a working model.
    /// </summary>
    /// <exception cref="ArgumentException">
    /// Thrown when <see cref="SegmentationModelOptions.NumClasses"/> is not positive, or when
    /// <see cref="SegmentationModelOptions.DropRate"/> is not 0 (the MedNeXt network has no dropout), when
    /// <see cref="SpatialDimensions"/> is not 2 or 3, or when <see cref="KernelSize"/> is not a positive odd number.
    /// </exception>
    public void Validate()
    {
        ValidateSegmentationCore();
        if (DropRate != 0)
            throw new ArgumentException($"MedNeXt has no dropout (nnunet_mednext's network has none), so DropRate must be 0 (was {DropRate}).", nameof(DropRate));
        if (SpatialDimensions != 2 && SpatialDimensions != 3)
            throw new ArgumentException($"SpatialDimensions must be 2 or 3 (was {SpatialDimensions}).", nameof(SpatialDimensions));
        if (KernelSize <= 0 || KernelSize % 2 == 0)
            throw new ArgumentException($"KernelSize must be a positive odd number (was {KernelSize}).", nameof(KernelSize));
    }
}
