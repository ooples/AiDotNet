using AiDotNet.Configuration;
using AiDotNet.Enums;
using AiDotNet.Models.Options;

namespace AiDotNet.NeuralNetworks.Options;

/// <summary>
/// Configuration options for <see cref="ResNetNetwork{T}"/>.
/// </summary>
public class ResNetOptions : ModelHyperparameterOptions
{
    private int[]? _widths;
    private int[]? _blocks;

    /// <summary>
    /// Initializes a new instance of the <see cref="ResNetOptions"/> class.
    /// </summary>
    public ResNetOptions()
    {
    }

    /// <summary>
    /// Initializes a new instance of the <see cref="ResNetOptions"/> class
    /// by copying an existing options instance.
    /// </summary>
    /// <param name="other">The options instance to copy.</param>
    public ResNetOptions(ResNetOptions other)
    {
        if (other is null)
            throw new ArgumentNullException(nameof(other));

        MaxGradNorm = other.MaxGradNorm;
        MaxGradNormWasSet = other.MaxGradNormWasSet;
        Seed = other.Seed;
        EmaDecay = other.EmaDecay;
        EvalWithEmaWeights = other.EvalWithEmaWeights;
        Variant = other.Variant;
        NumClasses = other.NumClasses;
        InputHeight = other.InputHeight;
        InputWidth = other.InputWidth;
        InputChannels = other.InputChannels;
        IncludeClassifier = other.IncludeClassifier;
        ZeroInitResidual = other.ZeroInitResidual;
        Pretrained = other.Pretrained;
        FreezeBackbone = other.FreezeBackbone;
        _widths = other._widths?.ToArray();
        _blocks = other._blocks?.ToArray();
    }

    /// <summary>
    /// Gets or sets the ResNet variant to use. Default: <see cref="ResNetVariant.ResNet50"/>.
    /// </summary>
    public ResNetVariant Variant { get; set; } = ResNetVariant.ResNet50;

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
    /// Gets or sets whether to include the fully connected classifier layer. Default: <see langword="true"/>.
    /// </summary>
    public bool IncludeClassifier { get; set; } = true;

    /// <summary>
    /// Gets or sets whether to use zero-initialization for the last batch normalization in each residual block. Default: <see langword="false"/>.
    /// </summary>
    public bool ZeroInitResidual { get; set; }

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
    /// Gets the total number of input features (channels * height * width).
    /// </summary>
    public int TotalInputSize => InputChannels * InputHeight * InputWidth;

    /// <summary>
    /// Gets whether this variant uses BasicBlock (ResNet18/34) or BottleneckBlock (ResNet50/101/152).
    /// </summary>
    public bool UsesBottleneck => Variant is ResNetVariant.ResNet50 or ResNetVariant.ResNet101 or ResNetVariant.ResNet152;

    /// <summary>
    /// Gets the block counts for each of the 4 stages based on the variant.
    /// </summary>
    public int[] BlockCounts => Variant switch
    {
        ResNetVariant.ResNet18 => [2, 2, 2, 2],
        ResNetVariant.ResNet34 => [3, 4, 6, 3],
        ResNetVariant.ResNet50 => [3, 4, 6, 3],
        ResNetVariant.ResNet101 => [3, 4, 23, 3],
        ResNetVariant.ResNet152 => [3, 8, 36, 3],
        _ => throw new NotSupportedException($"ResNet variant {Variant} is not supported.")
    };

    /// <summary>
    /// Gets the base channel counts for each stage.
    /// </summary>
    public int[] BaseChannels => (_widths ?? new[] { 64, 64, 128, 256, 512 }).Skip(1).ToArray();

    internal ResNetOptions WithShape(int[] blockCounts, int[] widths)
    {
        var copy = new ResNetOptions(this)
        {
            _blocks = blockCounts,
            _widths = widths
        };
        return copy;
    }

    internal ResNetTrunkConfiguration Trunk
        => new(_blocks ?? BlockCounts, UsesBottleneck, InputChannels, _widths, ZeroInitResidual);

    /// <summary>
    /// Gets the expansion factor for the blocks (1 for BasicBlock, 4 for BottleneckBlock).
    /// </summary>
    public int Expansion => UsesBottleneck ? 4 : 1;

    /// <summary>
    /// Gets the total number of convolutional layers in the network.
    /// </summary>
    public int NumConvLayers
    {
        get
        {
            int blocksPerStage = BlockCounts.Sum();
            int convsPerBlock = UsesBottleneck ? 3 : 2;
            return 1 + (blocksPerStage * convsPerBlock);
        }
    }

    /// <summary>
    /// Gets the total number of weight layers (conv + FC).
    /// </summary>
    public int NumWeightLayers => NumConvLayers + 1;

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
        if (InputHeight < 32)
            throw new ArgumentOutOfRangeException(nameof(InputHeight), "ResNet requires input dimensions of at least 32x32 pixels.");
        if (InputWidth < 32)
            throw new ArgumentOutOfRangeException(nameof(InputWidth), "ResNet requires input dimensions of at least 32x32 pixels.");
    }

    /// <summary>
    /// Creates options for ResNet50.
    /// </summary>
    public static ResNetOptions CreateResNet50(int numClasses)
    {
        var options = new ResNetOptions { Variant = ResNetVariant.ResNet50, NumClasses = numClasses };
        options.Validate();
        return options;
    }

    /// <summary>
    /// Creates options for CIFAR-10/CIFAR-100 datasets (32x32).
    /// </summary>
    public static ResNetOptions CreateForCIFAR(ResNetVariant variant, int numClasses)
    {
        var options = new ResNetOptions
        {
            Variant = variant,
            NumClasses = numClasses,
            InputHeight = 32,
            InputWidth = 32
        };
        options.Validate();
        return options;
    }

    /// <summary>
    /// Creates lightweight options using ResNet18.
    /// </summary>
    public static ResNetOptions CreateLightweight(int numClasses)
    {
        var options = new ResNetOptions { Variant = ResNetVariant.ResNet18, NumClasses = numClasses };
        options.Validate();
        return options;
    }
}
