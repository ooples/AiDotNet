using AiDotNet.Enums;
using AiDotNet.Models.Options;

namespace AiDotNet.NeuralNetworks.Options;

/// <summary>
/// Configuration options for <see cref="VGGNetwork{T}"/>.
/// </summary>
public class VGGOptions : ModelHyperparameterOptions
{
    /// <summary>
    /// Initializes a new instance of the <see cref="VGGOptions"/> class.
    /// </summary>
    public VGGOptions()
    {
    }

    /// <summary>
    /// Initializes a new instance of the <see cref="VGGOptions"/> class
    /// by copying an existing options instance.
    /// </summary>
    /// <param name="other">The options instance to copy.</param>
    public VGGOptions(VGGOptions other)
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
        DropoutRate = other.DropoutRate;
        IncludeClassifier = other.IncludeClassifier;
        Pretrained = other.Pretrained;
        FreezeBackbone = other.FreezeBackbone;
    }

    /// <summary>
    /// Gets or sets the VGG variant to use. Default: <see cref="VGGVariant.VGG16"/>, the paper's configuration D.
    /// </summary>
    /// <remarks>The paper has no batch normalization; the <c>_BN</c> variants add it after every convolution, as torchvision does.</remarks>
    public VGGVariant Variant { get; set; } = VGGVariant.VGG16;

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
    /// Gets or sets the dropout rate applied to the fully connected layers. Default: 0.5.
    /// </summary>
    public double DropoutRate { get; set; } = 0.5;

    /// <summary>
    /// Gets or sets whether to include the fully connected classifier layers. Default: <see langword="true"/>.
    /// </summary>
    public bool IncludeClassifier { get; set; } = true;

    /// <summary>
    /// Gets or sets whether to load published pretrained weights into the backbone on construction.
    /// </summary>
    public bool Pretrained { get; set; }

    /// <summary>
    /// Gets or sets whether to freeze the convolutional backbone during training so only the classification head updates.
    /// </summary>
    public bool FreezeBackbone { get; set; }

    /// <summary>
    /// Gets whether this variant uses batch normalization.
    /// </summary>
    public bool UseBatchNormalization => Variant is VGGVariant.VGG11_BN or VGGVariant.VGG13_BN
        or VGGVariant.VGG16_BN or VGGVariant.VGG19_BN;

    /// <summary>
    /// Gets the computed input shape as [channels, height, width].
    /// </summary>
    public int[] InputShape => [InputChannels, InputHeight, InputWidth];

    /// <summary>
    /// Gets the total number of input features (channels * height * width).
    /// </summary>
    public int TotalInputSize => InputChannels * InputHeight * InputWidth;

    /// <summary>
    /// Gets the number of convolutional layers based on the variant.
    /// </summary>
    public int NumConvLayers => Variant switch
    {
        VGGVariant.VGG11 or VGGVariant.VGG11_BN => 8,
        VGGVariant.VGG13 or VGGVariant.VGG13_BN => 10,
        VGGVariant.VGG16 or VGGVariant.VGG16_BN => 13,
        VGGVariant.VGG19 or VGGVariant.VGG19_BN => 16,
        _ => throw new NotSupportedException($"VGG variant {Variant} is not supported.")
    };

    /// <summary>
    /// Gets the total number of weight layers (conv + FC).
    /// </summary>
    public int NumWeightLayers => NumConvLayers + 3;

    /// <summary>
    /// Gets the layer configuration for each VGG block.
    /// </summary>
    public int[][] BlockConfiguration => Variant switch
    {
        VGGVariant.VGG11 or VGGVariant.VGG11_BN =>
        [
            [64],
            [128],
            [256, 256],
            [512, 512],
            [512, 512]
        ],
        VGGVariant.VGG13 or VGGVariant.VGG13_BN =>
        [
            [64, 64],
            [128, 128],
            [256, 256],
            [512, 512],
            [512, 512]
        ],
        VGGVariant.VGG16 or VGGVariant.VGG16_BN =>
        [
            [64, 64],
            [128, 128],
            [256, 256, 256],
            [512, 512, 512],
            [512, 512, 512]
        ],
        VGGVariant.VGG19 or VGGVariant.VGG19_BN =>
        [
            [64, 64],
            [128, 128],
            [256, 256, 256, 256],
            [512, 512, 512, 512],
            [512, 512, 512, 512]
        ],
        _ => throw new NotSupportedException($"VGG variant {Variant} is not supported.")
    };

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
        if (DropoutRate < 0.0 || DropoutRate >= 1.0)
            throw new ArgumentOutOfRangeException(nameof(DropoutRate), "Dropout rate must be between 0.0 (inclusive) and 1.0 (exclusive).");
        if (InputHeight < 32)
            throw new ArgumentOutOfRangeException(nameof(InputHeight), "VGG requires input dimensions of at least 32x32 pixels.");
        if (InputWidth < 32)
            throw new ArgumentOutOfRangeException(nameof(InputWidth), "VGG requires input dimensions of at least 32x32 pixels.");
    }

    /// <summary>
    /// Creates options for VGG16 with batch normalization.
    /// </summary>
    public static VGGOptions CreateVGG16BN(int numClasses)
    {
        var options = new VGGOptions { Variant = VGGVariant.VGG16_BN, NumClasses = numClasses };
        options.Validate();
        return options;
    }

    /// <summary>
    /// Creates options for CIFAR-10/CIFAR-100 datasets (32x32).
    /// </summary>
    public static VGGOptions CreateForCIFAR(VGGVariant variant, int numClasses)
    {
        var options = new VGGOptions
        {
            Variant = variant,
            NumClasses = numClasses,
            InputHeight = 32,
            InputWidth = 32
        };
        options.Validate();
        return options;
    }
}
