using AiDotNet.Enums;
using AiDotNet.Models.Options;

namespace AiDotNet.NeuralNetworks.Options;

/// <summary>
/// Configuration options for <see cref="MobileNetV2Network{T}"/>.
/// </summary>
public class MobileNetV2Options : ModelHyperparameterOptions
{
    /// <summary>
    /// Initializes a new instance of the <see cref="MobileNetV2Options"/> class.
    /// </summary>
    public MobileNetV2Options()
    {
    }

    /// <summary>
    /// Initializes a new instance of the <see cref="MobileNetV2Options"/> class
    /// by copying an existing options instance.
    /// </summary>
    /// <param name="other">The options instance to copy.</param>
    public MobileNetV2Options(MobileNetV2Options other)
    {
        if (other is null)
            throw new ArgumentNullException(nameof(other));

        MaxGradNorm = other.MaxGradNorm;
        MaxGradNormWasSet = other.MaxGradNormWasSet;
        Seed = other.Seed;
        EmaDecay = other.EmaDecay;
        EvalWithEmaWeights = other.EvalWithEmaWeights;
        WidthMultiplier = other.WidthMultiplier;
        NumClasses = other.NumClasses;
        InputHeight = other.InputHeight;
        InputWidth = other.InputWidth;
        InputChannels = other.InputChannels;
        Pretrained = other.Pretrained;
        FreezeBackbone = other.FreezeBackbone;
        DropoutRate = other.DropoutRate;
        PretrainedWeightsPath = other.PretrainedWeightsPath;
        DisableFusedOptimizerStep = other.DisableFusedOptimizerStep;
    }

    /// <summary>
    /// Gets or sets the width multiplier for the network. Default: <see cref="MobileNetV2WidthMultiplier.Alpha100"/>.
    /// </summary>
    public MobileNetV2WidthMultiplier WidthMultiplier { get; set; } = MobileNetV2WidthMultiplier.Alpha100;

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
    /// Gets or sets whether to load published ImageNet weights into the backbone on construction.
    /// When <see cref="NumClasses"/> differs from 1000, the classification head is kept freshly initialized.
    /// </summary>
    public bool Pretrained { get; set; }

    /// <summary>
    /// Gets or sets whether to freeze the convolutional backbone during training so only the classification head updates.
    /// </summary>
    public bool FreezeBackbone { get; set; }

    /// <summary>
    /// Gets or sets the share of the features dropped before the classification head during training. Default: 0.2.
    /// </summary>
    /// <remarks>The authors' code (tensorflow/models, slim/nets/mobilenet) and torchvision use it; the paper does not mention it.</remarks>
    public double DropoutRate { get; set; } = 0.2;

    /// <summary>
    /// Gets or sets an optional local checkpoint path or URL for pretrained weights.
    /// When <see langword="null"/> and <see cref="Pretrained"/> is <see langword="true"/>, the published ImageNet checkpoint is downloaded and cached automatically.
    /// </summary>
    public string? PretrainedWeightsPath { get; set; }

    /// <summary>
    /// Gets or sets whether MobileNetV2 should bypass the generic fused
    /// compiled optimizer step and train through the eager tape path.
    /// </summary>
    public bool DisableFusedOptimizerStep { get; set; }

    /// <summary>
    /// Gets the computed input shape as [channels, height, width].
    /// </summary>
    public int[] InputShape => [InputChannels, InputHeight, InputWidth];

    /// <summary>
    /// Gets the alpha value (width multiplier as a double).
    /// </summary>
    public double Alpha => WidthMultiplier switch
    {
        MobileNetV2WidthMultiplier.Alpha035 => 0.35,
        MobileNetV2WidthMultiplier.Alpha050 => 0.50,
        MobileNetV2WidthMultiplier.Alpha075 => 0.75,
        MobileNetV2WidthMultiplier.Alpha100 => 1.0,
        MobileNetV2WidthMultiplier.Alpha125 => 1.25,
        MobileNetV2WidthMultiplier.Alpha130 => 1.3,
        MobileNetV2WidthMultiplier.Alpha140 => 1.4,
        _ => 1.0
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
        if (!(DropoutRate >= 0.0 && DropoutRate < 1.0))
            throw new ArgumentOutOfRangeException(nameof(DropoutRate), "Dropout rate must be between 0.0 (inclusive) and 1.0 (exclusive).");
    }

    /// <summary>
    /// Creates MobileNetV2 options with standard width (recommended default).
    /// </summary>
    public static MobileNetV2Options CreateStandard(int numClasses)
    {
        var options = new MobileNetV2Options
        {
            WidthMultiplier = MobileNetV2WidthMultiplier.Alpha100,
            NumClasses = numClasses
        };
        options.Validate();
        return options;
    }
}
