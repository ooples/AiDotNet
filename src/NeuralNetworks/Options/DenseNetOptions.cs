using AiDotNet.Enums;
using AiDotNet.Models.Options;

namespace AiDotNet.NeuralNetworks.Options;

/// <summary>
/// Configuration options for <see cref="DenseNetNetwork{T}"/>.
/// </summary>
public class DenseNetOptions : ModelHyperparameterOptions, AiDotNet.Models.ISavedOptionsUpgrade, AiDotNet.Models.IPendingOptionsMigration
{
    private const string PaperOptimizerKey = "TrainsWithPaperOptimizer";

    /// <summary>
    /// Whether the network comes from a file of a release whose default optimizer was Adam in its AMSGrad form at 1e-4. Such a network trains on with it.
    /// </summary>
    internal bool TrainsWithOlderOptimizer { get; private set; }

    string? AiDotNet.Models.IPendingOptionsMigration.PendingMigrationKey => TrainsWithOlderOptimizer ? null : PaperOptimizerKey;

    void AiDotNet.Models.ISavedOptionsUpgrade.UpgradeSaved(ICollection<string> savedNames)
    {
        if (savedNames is null) throw new ArgumentNullException(nameof(savedNames));
        TrainsWithOlderOptimizer = !savedNames.Contains(PaperOptimizerKey);
    }

    /// <summary>
    /// Initializes a new instance of the <see cref="DenseNetOptions"/> class.
    /// </summary>
    public DenseNetOptions()
    {
        // Huang et al. 2017 state no gradient clipping.
        MaxGradNorm = 0;
    }

    /// <summary>
    /// Initializes a new instance of the <see cref="DenseNetOptions"/> class
    /// by copying an existing options instance.
    /// </summary>
    /// <param name="other">The options instance to copy.</param>
    public DenseNetOptions(DenseNetOptions other)
    {
        if (other is null)
            throw new ArgumentNullException(nameof(other));

        MaxGradNorm = other.MaxGradNorm;
        MaxGradNormWasSet = other.MaxGradNormWasSet;
        Seed = other.Seed;
        Variant = other.Variant;
        NumClasses = other.NumClasses;
        InputHeight = other.InputHeight;
        InputWidth = other.InputWidth;
        InputChannels = other.InputChannels;
        GrowthRate = other.GrowthRate;
        CompressionFactor = other.CompressionFactor;
        CustomBlockLayers = other.CustomBlockLayers?.ToArray();
        Pretrained = other.Pretrained;
        FreezeBackbone = other.FreezeBackbone;
        TrainsWithOlderOptimizer = other.TrainsWithOlderOptimizer;
    }

    /// <summary>
    /// Gets or sets the DenseNet variant to use. Default: <see cref="DenseNetVariant.DenseNet121"/>.
    /// </summary>
    public DenseNetVariant Variant { get; set; } = DenseNetVariant.DenseNet121;

    /// <summary>
    /// Gets or sets the number of output classes for classification. Default: 1000.
    /// </summary>
    public int NumClasses { get; set; } = 1000;

    /// <summary>
    /// Gets or sets the height of input images in pixels. Default: 224.
    /// </summary>
    public int InputHeight { get; set; } = 224;

    /// <summary>
    /// Gets or sets the width of input images in pixels. Default: 224.
    /// </summary>
    public int InputWidth { get; set; } = 224;

    /// <summary>
    /// Gets or sets the number of input channels. Default: 3 (RGB).
    /// </summary>
    public int InputChannels { get; set; } = 3;

    /// <summary>
    /// Gets or sets the growth rate (k). Default: 32.
    /// </summary>
    public int GrowthRate { get; set; } = 32;

    /// <summary>
    /// Gets or sets the compression factor for transition layers. Default: 0.5.
    /// </summary>
    public double CompressionFactor { get; set; } = 0.5;

    /// <summary>
    /// Gets or sets the custom block layers (used when <see cref="Variant"/> is <see cref="DenseNetVariant.Custom"/>).
    /// </summary>
    public int[]? CustomBlockLayers { get; set; }

    /// <summary>
    /// Gets or sets whether to load published pretrained weights into the backbone on construction.
    /// </summary>
    public bool Pretrained { get; set; }

    /// <summary>
    /// Gets or sets whether to freeze the convolutional backbone during training so only the classification head updates.
    /// </summary>
    public bool FreezeBackbone { get; set; }

    /// <summary>
    /// Gets the computed input shape as [channels, height, width].
    /// </summary>
    public int[] InputShape => [InputChannels, InputHeight, InputWidth];

    /// <summary>
    /// Validates the configured options.
    /// </summary>
    public void Validate()
    {
        if (NumClasses <= 0)
            throw new ArgumentOutOfRangeException(nameof(NumClasses), "Number of classes must be greater than 0.");
        if (InputHeight <= 0)
            throw new ArgumentOutOfRangeException(nameof(InputHeight), "Input height must be greater than 0.");
        if (InputWidth <= 0)
            throw new ArgumentOutOfRangeException(nameof(InputWidth), "Input width must be greater than 0.");
        if (InputChannels <= 0)
            throw new ArgumentOutOfRangeException(nameof(InputChannels), "Input channels must be greater than 0.");
        if (GrowthRate <= 0)
            throw new ArgumentOutOfRangeException(nameof(GrowthRate), "Growth rate must be greater than 0.");
        if (CompressionFactor <= 0 || CompressionFactor > 1)
            throw new ArgumentOutOfRangeException(nameof(CompressionFactor), "Compression factor must be between 0 (exclusive) and 1 (inclusive).");
        if (Variant == DenseNetVariant.Custom && (CustomBlockLayers is null || CustomBlockLayers.Length == 0))
            throw new ArgumentException("Custom block layers must be provided when using Custom variant.", nameof(CustomBlockLayers));
    }

    /// <summary>
    /// Gets the number of layers per dense block for this variant.
    /// </summary>
    public int[] GetBlockLayers() => Variant switch
    {
        DenseNetVariant.DenseNet121 => [6, 12, 24, 16],
        DenseNetVariant.DenseNet169 => [6, 12, 32, 32],
        DenseNetVariant.DenseNet201 => [6, 12, 48, 32],
        DenseNetVariant.DenseNet264 => [6, 12, 64, 48],
        DenseNetVariant.Custom => CustomBlockLayers ?? [2, 2, 2, 2],
        _ => [6, 12, 24, 16]
    };

    /// <summary>
    /// Gets the expected total layer count for this configuration without constructing the network.
    /// </summary>
    public int GetExpectedLayerCount()
    {
        var blockLayers = GetBlockLayers();
        int stemLayers = 3;
        int denseBlockLayers = 0;
        foreach (var layers in blockLayers)
            denseBlockLayers += layers * 2;
        int transitionLayers = (blockLayers.Length - 1) * 2;
        int finalLayers = 2;
        return stemLayers + denseBlockLayers + transitionLayers + finalLayers;
    }

    /// <summary>
    /// Creates a DenseNet-121 options instance (recommended default).
    /// </summary>
    public static DenseNetOptions CreateDenseNet121(int numClasses)
    {
        var options = new DenseNetOptions { Variant = DenseNetVariant.DenseNet121, NumClasses = numClasses };
        options.Validate();
        return options;
    }
}
