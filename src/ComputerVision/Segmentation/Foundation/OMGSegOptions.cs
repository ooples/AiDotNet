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
        ArchitectureScale = other.ArchitectureScale;
    }

    /// <summary>
    /// Gets or sets the backbone size variant. Default: <see cref="OMGSegModelSize.Base"/>.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> Which size of backbone to use. A larger one is more
    /// accurate and slower.</para>
    /// </remarks>
    public OMGSegModelSize ModelSize { get; set; }

    /// <summary>A network configuration that replaces the one <see cref="ModelSize"/> selects (reduced widths for tests).</summary>
    internal AiDotNet.ComputerVision.Segmentation.Common.Mask2FormerNetworkConfiguration? ArchitectureOverride { get; set; }

    /// <summary>A text-space width that replaces the CLIP one (reduced widths for tests).</summary>
    internal int? TextDimOverride { get; set; }

    /// <summary>
    /// A proportional reduction of the <see cref="ModelSize"/> configuration (tests): the selected size's paper
    /// configuration is built narrower and shallower, so every size still builds a distinct network. Null builds the
    /// paper size.
    /// </summary>
    internal AiDotNet.ComputerVision.Segmentation.Common.ArchitectureScale? ArchitectureScale { get; set; }

    /// <summary>
    /// Throws if a value this model requires has been left unset or is not positive.
    /// </summary>
    /// <exception cref="ArgumentException">
    /// Thrown when a required dimension is zero or negative.
    /// </exception>
    public void Validate()
    {
        ValidateCore();
        ArchitectureScale?.Validate();
    }

    /// <summary>Carries the internal test overrides, which the property-based options copy does not see.</summary>
    void AiDotNet.Models.IConfigurationCopyCompletion.CompleteConfigurationCopy(object source)
    {
        var copy = (OMGSegOptions)source;
        ArchitectureOverride = copy.ArchitectureOverride;
        TextDimOverride = copy.TextDimOverride;
        ArchitectureScale = copy.ArchitectureScale;
    }
}
