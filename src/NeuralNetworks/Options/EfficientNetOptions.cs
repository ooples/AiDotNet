using AiDotNet.Enums;
using AiDotNet.Models.Options;

namespace AiDotNet.NeuralNetworks.Options;

/// <summary>
/// Configuration options for <see cref="EfficientNetNetwork{T}"/>.
/// </summary>
public class EfficientNetOptions : ModelHyperparameterOptions
{
    /// <summary>
    /// Initializes a new instance of the <see cref="EfficientNetOptions"/> class.
    /// </summary>
    public EfficientNetOptions()
    {
    }

    /// <summary>
    /// Initializes a new instance of the <see cref="EfficientNetOptions"/> class
    /// by copying an existing options instance.
    /// </summary>
    /// <param name="other">The options instance to copy.</param>
    public EfficientNetOptions(EfficientNetOptions other)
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
        InputChannels = other.InputChannels;
        CustomInputHeight = other.CustomInputHeight;
        CustomWidthMultiplier = other.CustomWidthMultiplier;
        CustomDepthMultiplier = other.CustomDepthMultiplier;
        DropConnectRate = other.DropConnectRate;
        Pretrained = other.Pretrained;
        FreezeBackbone = other.FreezeBackbone;
    }

    /// <summary>
    /// Gets or sets the EfficientNet variant to use. Default: <see cref="EfficientNetVariant.B0"/>.
    /// </summary>
    public EfficientNetVariant Variant { get; set; } = EfficientNetVariant.B0;

    /// <summary>
    /// Gets or sets the number of output classes for classification. Default: 1000.
    /// </summary>
    public int NumClasses { get; set; } = 1000;

    /// <summary>
    /// Gets or sets the number of input channels. Default: 3 (RGB).
    /// </summary>
    public int InputChannels { get; set; } = 3;

    /// <summary>
    /// Gets or sets the custom input height (used when <see cref="Variant"/> is <see cref="EfficientNetVariant.Custom"/>).
    /// </summary>
    public int? CustomInputHeight { get; set; }

    /// <summary>
    /// Gets or sets the custom width multiplier (used when <see cref="Variant"/> is <see cref="EfficientNetVariant.Custom"/>).
    /// </summary>
    public double? CustomWidthMultiplier { get; set; }

    /// <summary>
    /// Gets or sets the custom depth multiplier (used when <see cref="Variant"/> is <see cref="EfficientNetVariant.Custom"/>).
    /// </summary>
    public double? CustomDepthMultiplier { get; set; }

    /// <summary>
    /// Gets or sets the stochastic-depth rate of the last MBConv block. Default: 0.2.
    /// </summary>
    public double DropConnectRate { get; set; } = 0.2;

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
    public int[] InputShape => [InputChannels, GetInputHeight(), GetInputWidth()];

    /// <summary>
    /// Validates the configured options.
    /// </summary>
    public void Validate()
    {
        if (NumClasses <= 0)
            throw new ArgumentOutOfRangeException(nameof(NumClasses), "Number of classes must be greater than 0.");
        if (InputChannels <= 0)
            throw new ArgumentOutOfRangeException(nameof(InputChannels), "Input channels must be greater than 0.");
        if (Variant == EfficientNetVariant.Custom)
        {
            if (CustomInputHeight is null || CustomInputHeight <= 0)
                throw new ArgumentException("Custom input height must be provided and positive when using Custom variant.", nameof(CustomInputHeight));
            if (CustomWidthMultiplier is null || CustomWidthMultiplier <= 0)
                throw new ArgumentException("Custom width multiplier must be provided and positive when using Custom variant.", nameof(CustomWidthMultiplier));
            if (CustomDepthMultiplier is null || CustomDepthMultiplier <= 0)
                throw new ArgumentException("Custom depth multiplier must be provided and positive when using Custom variant.", nameof(CustomDepthMultiplier));
        }
    }

    /// <summary>
    /// Gets the recommended input height for this variant.
    /// </summary>
    public int GetInputHeight() => Variant switch
    {
        EfficientNetVariant.B0 => 224,
        EfficientNetVariant.B1 => 240,
        EfficientNetVariant.B2 => 260,
        EfficientNetVariant.B3 => 300,
        EfficientNetVariant.B4 => 380,
        EfficientNetVariant.B5 => 456,
        EfficientNetVariant.B6 => 528,
        EfficientNetVariant.B7 => 600,
        EfficientNetVariant.Custom => CustomInputHeight ?? 32,
        _ => 224
    };

    /// <summary>
    /// Gets the recommended input width for this variant.
    /// </summary>
    public int GetInputWidth() => GetInputHeight();

    /// <summary>
    /// Gets the width multiplier for this variant.
    /// </summary>
    public double GetWidthMultiplier() => Variant switch
    {
        EfficientNetVariant.B0 => 1.0,
        EfficientNetVariant.B1 => 1.0,
        EfficientNetVariant.B2 => 1.1,
        EfficientNetVariant.B3 => 1.2,
        EfficientNetVariant.B4 => 1.4,
        EfficientNetVariant.B5 => 1.6,
        EfficientNetVariant.B6 => 1.8,
        EfficientNetVariant.B7 => 2.0,
        EfficientNetVariant.Custom => CustomWidthMultiplier ?? 1.0,
        _ => 1.0
    };

    /// <summary>
    /// Gets the depth multiplier for this variant.
    /// </summary>
    public double GetDepthMultiplier() => Variant switch
    {
        EfficientNetVariant.B0 => 1.0,
        EfficientNetVariant.B1 => 1.1,
        EfficientNetVariant.B2 => 1.2,
        EfficientNetVariant.B3 => 1.4,
        EfficientNetVariant.B4 => 1.8,
        EfficientNetVariant.B5 => 2.2,
        EfficientNetVariant.B6 => 2.6,
        EfficientNetVariant.B7 => 3.1,
        EfficientNetVariant.Custom => CustomDepthMultiplier ?? 1.0,
        _ => 1.0
    };

    /// <summary>
    /// Gets the dropout rate for this variant.
    /// </summary>
    public double GetDropoutRate() => Variant switch
    {
        EfficientNetVariant.B0 => 0.2,
        EfficientNetVariant.B1 => 0.2,
        EfficientNetVariant.B2 => 0.3,
        EfficientNetVariant.B3 => 0.3,
        EfficientNetVariant.B4 => 0.4,
        EfficientNetVariant.B5 => 0.4,
        EfficientNetVariant.B6 => 0.5,
        EfficientNetVariant.B7 => 0.5,
        EfficientNetVariant.Custom => 0.1,
        _ => 0.2
    };

    /// <summary>
    /// Creates an EfficientNet-B0 options instance (recommended default).
    /// </summary>
    public static EfficientNetOptions CreateB0(int numClasses)
    {
        var options = new EfficientNetOptions { Variant = EfficientNetVariant.B0, NumClasses = numClasses };
        options.Validate();
        return options;
    }
}
