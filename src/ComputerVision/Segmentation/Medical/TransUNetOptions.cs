using AiDotNet.Enums;
using AiDotNet.Models.Options;

namespace AiDotNet.ComputerVision.Segmentation.Medical;

/// <summary>
/// Configuration options for TransUNet medical segmentation.
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> These options configure the TransUNet model. Default values follow the original paper settings.</para>
/// </remarks>
public class TransUNetOptions : SegmentationModelOptions
{
    /// <summary>Initializes a new instance with default values.</summary>
    public TransUNetOptions()
    {
        NumClasses = 9;
        DropRate = 0.1;
        ModelSize = TransUNetModelSize.Base;
    }

    /// <summary>Initializes a new instance by copying from another instance.</summary>
    /// <param name="other">The options instance to copy from.</param>
    /// <exception cref="ArgumentNullException">Thrown when other is null.</exception>
    public TransUNetOptions(TransUNetOptions other)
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
        HiddenSize = other.HiddenSize;
        TransformerLayers = other.TransformerLayers;
        AttentionHeads = other.AttentionHeads;
        MlpSize = other.MlpSize;
    }

    /// <summary>
    /// Gets or sets which published size variant of the model to build.
    /// Default: <c>TransUNetModelSize.Base</c>.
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
    [AiDotNet.Attributes.OptionBehaviourExempt("Base and Large (R50-ViT-B_16 / R50-ViT-L_16) differ only in the transformer's width, depth, heads and MLP size, "
        + "which the test fixture fixes through HiddenSize, TransformerLayers, AttentionHeads and MlpSize to keep the model small; the ResNetV2 stem and decoder are the same.")]
    public TransUNetModelSize ModelSize { get; set; }

    /// <summary>
    /// Gets or sets the transformer width, or null for the <see cref="ModelSize"/> preset (768 for R50-ViT-B_16, 1024 for
    /// R50-ViT-L_16).
    /// </summary>
    public int? HiddenSize { get; set; }

    /// <summary>Gets or sets the number of transformer layers, or null for the preset (12 for Base, 24 for Large).</summary>
    public int? TransformerLayers { get; set; }

    /// <summary>Gets or sets the number of attention heads, or null for the preset (12 for Base, 16 for Large).</summary>
    public int? AttentionHeads { get; set; }

    /// <summary>Gets or sets the transformer MLP width, or null for the preset (3072 for Base, 4096 for Large).</summary>
    public int? MlpSize { get; set; }

    /// <inheritdoc/>
    /// <remarks>The default loss reads class labels, so <see cref="SegmentationModelOptions.IgnoreIndex"/> applies.</remarks>
    private protected override bool SupportsIgnoreIndex => true;

    /// <summary>
    /// Throws when a value on this instance cannot produce a working model.
    /// </summary>
    /// <exception cref="ArgumentException">
    /// Thrown when <see cref="SegmentationModelOptions.NumClasses"/> is not positive, or when
    /// <see cref="SegmentationModelOptions.DropRate"/> is not a fraction in [0, 1), when a transformer override is not
    /// positive, or when the width does not divide by the head count.
    /// </exception>
    public void Validate()
    {
        ValidateSegmentationCore();
        if (!Enum.IsDefined(typeof(TransUNetModelSize), ModelSize))
            throw new ArgumentException($"{nameof(ModelSize)} {ModelSize} is not a TransUNet size.", OptionsParameterName);
        foreach (var (value, name) in new[] { (HiddenSize, nameof(HiddenSize)), (TransformerLayers, nameof(TransformerLayers)),
                     (AttentionHeads, nameof(AttentionHeads)), (MlpSize, nameof(MlpSize)) })
            if (value is int v && v <= 0)
                throw new ArgumentException($"{name} is {v}, but it must be positive (or null for the preset).", OptionsParameterName);
        int hidden = HiddenSize ?? (ModelSize == TransUNetModelSize.Large ? 1024 : 768);
        int heads = AttentionHeads ?? (ModelSize == TransUNetModelSize.Large ? 16 : 12);
        if (hidden % heads != 0)
            throw new ArgumentException($"The transformer width {hidden} does not divide by {heads} heads.", OptionsParameterName);
    }
}
