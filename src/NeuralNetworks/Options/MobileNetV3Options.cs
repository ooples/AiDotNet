using AiDotNet.Enums;
using AiDotNet.Models.Options;

namespace AiDotNet.NeuralNetworks.Options;

/// <summary>
/// Configuration options for <see cref="MobileNetV3Network{T}"/>.
/// </summary>
public class MobileNetV3Options : ModelHyperparameterOptions
{
    /// <summary>
    /// Initializes a new instance of the <see cref="MobileNetV3Options"/> class.
    /// </summary>
    public MobileNetV3Options()
    {
    }

    /// <summary>
    /// Initializes a new instance of the <see cref="MobileNetV3Options"/> class
    /// by copying an existing options instance.
    /// </summary>
    /// <param name="other">The options instance to copy.</param>
    public MobileNetV3Options(MobileNetV3Options other)
    {
        if (other is null)
            throw new ArgumentNullException(nameof(other));

        MaxGradNorm = other.MaxGradNorm;
        MaxGradNormWasSet = other.MaxGradNormWasSet;
        Seed = other.Seed;
        EmaDecay = other.EmaDecay;
        EvalWithEmaWeights = other.EvalWithEmaWeights;
        Variant = other.Variant;
        WidthMultiplier = other.WidthMultiplier;
        NumClasses = other.NumClasses;
        InputHeight = other.InputHeight;
        InputWidth = other.InputWidth;
        InputChannels = other.InputChannels;
        Pretrained = other.Pretrained;
        FreezeBackbone = other.FreezeBackbone;
        DropoutRate = other.DropoutRate;
    }

    /// <summary>
    /// Gets or sets the MobileNetV3 variant to use. Default: <see cref="MobileNetV3Variant.Large"/>.
    /// </summary>
    public MobileNetV3Variant Variant { get; set; } = MobileNetV3Variant.Large;

    /// <summary>
    /// Gets or sets the width multiplier for the network. Default: <see cref="MobileNetV3WidthMultiplier.Alpha100"/>.
    /// </summary>
    public MobileNetV3WidthMultiplier WidthMultiplier { get; set; } = MobileNetV3WidthMultiplier.Alpha100;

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
    /// Gets or sets whether to load published pretrained weights into the backbone on construction.
    /// </summary>
    public bool Pretrained { get; set; }

    /// <summary>
    /// Gets or sets whether to freeze the convolutional backbone during training so only the classification head updates.
    /// </summary>
    public bool FreezeBackbone { get; set; }

    /// <summary>
    /// Gets or sets the share of the features dropped before the classification head during training. Default: 0.2.
    /// </summary>
    /// <remarks>Howard et al. 2019, Sec. 6, state it as "dropout of 0.8", the share that is kept.</remarks>
    public double DropoutRate { get; set; } = 0.2;

    /// <summary>
    /// Gets the computed input shape as [channels, height, width].
    /// </summary>
    public int[] InputShape => [InputChannels, InputHeight, InputWidth];

    /// <summary>
    /// Gets the alpha value (width multiplier as a double).
    /// </summary>
    public double Alpha => WidthMultiplier switch
    {
        MobileNetV3WidthMultiplier.Alpha075 => 0.75,
        MobileNetV3WidthMultiplier.Alpha100 => 1.0,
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
    /// Creates a MobileNetV3-Large options instance (recommended default).
    /// </summary>
    public static MobileNetV3Options CreateLarge(int numClasses)
    {
        var options = new MobileNetV3Options
        {
            Variant = MobileNetV3Variant.Large,
            NumClasses = numClasses
        };
        options.Validate();
        return options;
    }

    /// <summary>
    /// Creates a MobileNetV3-Small options instance for low-latency applications.
    /// </summary>
    public static MobileNetV3Options CreateSmall(int numClasses)
    {
        var options = new MobileNetV3Options
        {
            Variant = MobileNetV3Variant.Small,
            NumClasses = numClasses
        };
        options.Validate();
        return options;
    }
}
