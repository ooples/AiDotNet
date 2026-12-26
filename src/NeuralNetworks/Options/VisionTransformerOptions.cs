using AiDotNet.Models.Options;

namespace AiDotNet.NeuralNetworks.Options;

/// <summary>
/// Configuration options for <see cref="VisionTransformer{T}"/>.
/// </summary>
public class VisionTransformerOptions : ModelHyperparameterOptions
{
    /// <summary>Initializes a new instance carrying the model's published defaults (ViT-Base/16).</summary>
    public VisionTransformerOptions()
    {
        ImageHeight = 224;
        ImageWidth = 224;
        InputChannels = 3;
        PatchSize = 16;
        NumClasses = 1000;
        HiddenDim = 768;
        NumLayers = 12;
        NumHeads = 12;
        MlpDim = 3072;
    }

    /// <summary>
    /// Initializes a new instance of the <see cref="VisionTransformerOptions"/> class
    /// by copying an existing options instance.
    /// </summary>
    /// <param name="other">The options instance to copy.</param>
    public VisionTransformerOptions(VisionTransformerOptions other)
    {
        if (other is null)
            throw new ArgumentNullException(nameof(other));

        MaxGradNorm = other.MaxGradNorm;
        MaxGradNormWasSet = other.MaxGradNormWasSet;
        Seed = other.Seed;
        ImageHeight = other.ImageHeight;
        ImageWidth = other.ImageWidth;
        InputChannels = other.InputChannels;
        PatchSize = other.PatchSize;
        NumClasses = other.NumClasses;
        HiddenDim = other.HiddenDim;
        NumLayers = other.NumLayers;
        NumHeads = other.NumHeads;
        MlpDim = other.MlpDim;
        Pretrained = other.Pretrained;
        FreezeBackbone = other.FreezeBackbone;
    }

    /// <summary>Gets or sets the height of input images in pixels. Default: 224.</summary>
    public int ImageHeight { get; set; }

    /// <summary>Gets or sets the width of input images in pixels. Default: 224.</summary>
    public int ImageWidth { get; set; }

    /// <summary>Gets or sets the number of color channels in input images. Default: 3.</summary>
    public int InputChannels { get; set; }

    /// <summary>Gets or sets the size of each square patch in pixels. Default: 16.</summary>
    public int PatchSize { get; set; }

    /// <summary>Gets or sets the number of output classes for classification. Default: 1000.</summary>
    public int NumClasses { get; set; }

    /// <summary>Gets or sets the width of the transformer encoder. Default: 768.</summary>
    public int HiddenDim { get; set; }

    /// <summary>Gets or sets the number of transformer blocks. Default: 12.</summary>
    public int NumLayers { get; set; }

    /// <summary>Gets or sets the number of attention heads. Default: 12.</summary>
    public int NumHeads { get; set; }

    /// <summary>Gets or sets the width of the feed-forward block. Default: 3072.</summary>
    public int MlpDim { get; set; }

    /// <summary>Gets or sets whether to load published pretrained weights into the backbone on construction.</summary>
    public bool Pretrained { get; set; }

    /// <summary>Gets or sets whether to freeze the transformer backbone during training so only the classification head updates.</summary>
    public bool FreezeBackbone { get; set; }

    /// <summary>Throws if a value this model requires has been left unset or is not positive.</summary>
    public void Validate()
    {
        if (ImageHeight <= 0)
            throw new ArgumentOutOfRangeException(nameof(ImageHeight), ImageHeight, "Image height must be greater than 0.");
        if (ImageWidth <= 0)
            throw new ArgumentOutOfRangeException(nameof(ImageWidth), ImageWidth, "Image width must be greater than 0.");
        if (InputChannels <= 0)
            throw new ArgumentOutOfRangeException(nameof(InputChannels), InputChannels, "Number of channels must be greater than 0.");
        if (PatchSize <= 0)
            throw new ArgumentOutOfRangeException(nameof(PatchSize), PatchSize, "Patch size must be greater than 0.");
        if (NumClasses <= 0)
            throw new ArgumentOutOfRangeException(nameof(NumClasses), NumClasses, "Number of classes must be greater than 0.");
        Require(HiddenDim, nameof(HiddenDim));
        Require(NumLayers, nameof(NumLayers));
        Require(NumHeads, nameof(NumHeads));
        Require(MlpDim, nameof(MlpDim));

        if (ImageHeight % PatchSize != 0)
            throw new ArgumentException($"Image height ({ImageHeight}) must be divisible by patch size ({PatchSize}).", nameof(ImageHeight));
        if (ImageWidth % PatchSize != 0)
            throw new ArgumentException($"Image width ({ImageWidth}) must be divisible by patch size ({PatchSize}).", nameof(ImageWidth));

        if (HiddenDim % NumHeads != 0)
        {
            throw new ArgumentOutOfRangeException(
                nameof(HiddenDim),
                $"HiddenDim {HiddenDim} must be divisible by NumHeads {NumHeads} for multi-head attention.");
        }
    }
}
