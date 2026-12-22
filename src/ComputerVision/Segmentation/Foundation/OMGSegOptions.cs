using AiDotNet.Enums;
using AiDotNet.Models.Options;

namespace AiDotNet.ComputerVision.Segmentation.Foundation;

/// <summary>
/// Configuration options for the OMG-Seg model.
/// </summary>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> OMG-Seg handles 10+ segmentation tasks with one model using only 70M
/// trainable parameters. Options inherit from NeuralNetworkOptions.
/// </para>
/// </remarks>
public class OMGSegOptions : PanopticSegmentationOptions, AiDotNet.Models.IConfigurationCopyCompletion
{
    /// <summary>Initializes a new instance with default values.</summary>
    public OMGSegOptions()
    {
        NumClasses = 150;   // ADE20K
        NumQueries = 300;   // omg_convl_*.py num_queries
        DropRate = 0.1;
        ModelSize = OMGSegModelSize.Base;
    }

    /// <summary>Initializes a new instance by copying from another instance.</summary>
    /// <param name="other">The options instance to copy from.</param>
    /// <exception cref="ArgumentNullException">Thrown when other is null.</exception>
    public OMGSegOptions(OMGSegOptions other)
    {
        if (other == null)
            throw new ArgumentNullException(nameof(other));

        Seed = other.Seed;
        EncoderLayerCount = other.EncoderLayerCount;
        NumClasses = other.NumClasses;
        NumQueries = other.NumQueries;
        DropRate = other.DropRate;
        IgnoreIndex = other.IgnoreIndex;
        ModelSize = other.ModelSize;
        ArchitectureOverride = other.ArchitectureOverride;
        TextDimOverride = other.TextDimOverride;
    }

    /// <summary>
    /// Gets or sets the backbone size variant. Default: <see cref="OMGSegModelSize.Base"/>.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> Which size of backbone to use. A larger one is more
    /// accurate and slower.</para>
    /// </remarks>
    [AiDotNet.Attributes.OptionBehaviourExempt("ModelSize selects the ConvNeXt-B and ConvNeXt-L presets and their CLIP text widths; the generated fixture builds the same network at test width through the internal ArchitectureOverride and TextDimOverride, which replace every field the preset sets, because the presets do not fit the test budget.")]
    public OMGSegModelSize ModelSize { get; set; }

    /// <summary>A network configuration that replaces the one <see cref="ModelSize"/> selects (reduced widths for tests).</summary>
    internal AiDotNet.ComputerVision.Segmentation.Common.Mask2FormerNetworkConfiguration? ArchitectureOverride { get; set; }

    /// <summary>A text-space width that replaces the CLIP one (reduced widths for tests).</summary>
    internal int? TextDimOverride { get; set; }

    /// <summary>
    /// Throws if a value this model requires has been left unset or is not positive.
    /// </summary>
    /// <exception cref="ArgumentException">
    /// Thrown when a required dimension is zero or negative.
    /// </exception>
    public void Validate() => ValidateCore();

    /// <summary>Carries the internal test overrides, which the property-based options copy does not see.</summary>
    void AiDotNet.Models.IConfigurationCopyCompletion.CompleteConfigurationCopy(object source)
    {
        var copy = (OMGSegOptions)source;
        ArchitectureOverride = copy.ArchitectureOverride;
        TextDimOverride = copy.TextDimOverride;
    }
}
