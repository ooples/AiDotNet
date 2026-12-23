using AiDotNet.Models.Options;
using AiDotNet.Validation;

namespace AiDotNet.SelfSupervisedLearning;

/// <summary>What <see cref="SelfSupervisedVisionTransformer{T}"/> returns for an image.</summary>
public enum VisionTransformerFeatures
{
    /// <summary>The class token, <c>[B, E]</c>.</summary>
    ClassToken,

    /// <summary>The mean of the patch tokens, <c>[B, E]</c>.</summary>
    MeanOfPatches,

    /// <summary>The class token and all patch tokens, <c>[B, 1 + N, E]</c>.</summary>
    AllTokens,
}

/// <summary>How <see cref="SelfSupervisedVisionTransformer{T}"/> represents the position of a patch.</summary>
public enum PatchPositionEncoding
{
    /// <summary>Fixed sines and cosines of the row and the column (MAE, MoCo v3).</summary>
    SineCosine,

    /// <summary>A learned table, resized for images of another size (DINO, iBOT).</summary>
    Learned,
}

/// <summary>Settings of <see cref="SelfSupervisedVisionTransformer{T}"/>. The defaults are MAE's ViT-Base/16.</summary>
/// <remarks>
/// <para><b>For Beginners:</b> The network cuts an image into square patches and lets every patch look at every other one. A
/// larger <see cref="EmbeddingDimension"/> or <see cref="Depth"/> learns more and costs more time and memory.</para>
/// </remarks>
public class SelfSupervisedVisionTransformerOptions : NeuralNetworkOptions
{
    /// <summary>Creates the default settings.</summary>
    public SelfSupervisedVisionTransformerOptions()
    {
    }

    /// <summary>Creates a copy of other settings.</summary>
    /// <param name="other">The settings to copy.</param>
    public SelfSupervisedVisionTransformerOptions(SelfSupervisedVisionTransformerOptions other) : base(other)
    {
        Guard.NotNull(other);
        ImageHeight = other.ImageHeight;
        ImageWidth = other.ImageWidth;
        Channels = other.Channels;
        PatchSize = other.PatchSize;
        EmbeddingDimension = other.EmbeddingDimension;
        Depth = other.Depth;
        Heads = other.Heads;
        FeedForwardRatio = other.FeedForwardRatio;
        DropoutRate = other.DropoutRate;
        AttentionDropoutRate = other.AttentionDropoutRate;
        DropPathRate = other.DropPathRate;
        LayerNormEpsilon = other.LayerNormEpsilon;
        PositionEncoding = other.PositionEncoding;
        Features = other.Features;
        UniformInitialization = other.UniformInitialization;
    }

    /// <summary>Gets or sets the height of the images in pixels. Default: 224.</summary>
    public int ImageHeight { get; set; } = 224;

    /// <summary>Gets or sets the width of the images in pixels. Default: 224.</summary>
    public int ImageWidth { get; set; } = 224;

    /// <summary>Gets or sets the number of image channels. Default: 3.</summary>
    public int Channels { get; set; } = 3;

    /// <summary>Gets or sets the side of a square patch in pixels. Default: 16.</summary>
    public int PatchSize { get; set; } = 16;

    /// <summary>Gets or sets the width of a token. Default: 768.</summary>
    public int EmbeddingDimension { get; set; } = 768;

    /// <summary>Gets or sets the number of transformer blocks. Default: 12.</summary>
    public int Depth { get; set; } = 12;

    /// <summary>Gets or sets the number of attention heads. Default: 12.</summary>
    public int Heads { get; set; } = 12;

    /// <summary>Gets or sets the width of the feed-forward network as a multiple of the token width. Default: 4.</summary>
    public double FeedForwardRatio { get; set; } = 4;

    /// <summary>Gets or sets the dropout of the blocks' outputs. Default: 0.</summary>
    public double DropoutRate { get; set; }

    /// <summary>Gets or sets the dropout of the attention's shares. Default: 0.</summary>
    public double AttentionDropoutRate { get; set; }

    /// <summary>
    /// Gets or sets how often training leaves out a branch of the last block. The rate grows evenly from zero at the first
    /// block. Default: 0; DINO and iBOT train their student with 0.1.
    /// </summary>
    public double DropPathRate { get; set; }

    /// <summary>Gets or sets the value added to the variance in the layer normalizations. Default: 1e-6.</summary>
    public double LayerNormEpsilon { get; set; } = 1e-6;

    /// <summary>Gets or sets how positions are represented. Default: fixed sines and cosines.</summary>
    public PatchPositionEncoding PositionEncoding { get; set; } = PatchPositionEncoding.SineCosine;

    /// <summary>Gets or sets what the network returns for an image. Default: the class token.</summary>
    public VisionTransformerFeatures Features { get; set; } = VisionTransformerFeatures.ClassToken;

    /// <summary>
    /// Gets or sets whether the weights start from Glorot's uniform distribution, as in MAE. With false they start from a normal
    /// one with standard deviation 0.02, as in DINO and iBOT. Default: true.
    /// </summary>
    public bool UniformInitialization { get; set; } = true;

    /// <summary>Throws when a value is outside its range or two values do not fit together.</summary>
    public void Validate()
    {
        Guard.Positive(PatchSize);
        Guard.Positive(Channels);
        Guard.Positive(EmbeddingDimension);
        Guard.Positive(Depth);
        Guard.Positive(Heads);
        Guard.Positive(FeedForwardRatio);
        Guard.Positive(LayerNormEpsilon);
        if (ImageHeight < PatchSize || ImageHeight % PatchSize != 0)
            throw new ArgumentException($"The image height {ImageHeight} must be a multiple of the patch size {PatchSize}.", nameof(ImageHeight));
        if (ImageWidth < PatchSize || ImageWidth % PatchSize != 0)
            throw new ArgumentException($"The image width {ImageWidth} must be a multiple of the patch size {PatchSize}.", nameof(ImageWidth));
        if (EmbeddingDimension % Heads != 0)
            throw new ArgumentException($"The token width {EmbeddingDimension} must divide into {Heads} heads.", nameof(Heads));
        if (PositionEncoding == PatchPositionEncoding.SineCosine && EmbeddingDimension % 4 != 0)
            throw new ArgumentException($"Sine and cosine positions need a token width divisible by 4; got {EmbeddingDimension}.", nameof(EmbeddingDimension));
        RequireRate(DropoutRate, nameof(DropoutRate));
        RequireRate(AttentionDropoutRate, nameof(AttentionDropoutRate));
        RequireRate(DropPathRate, nameof(DropPathRate));
    }

    private static void RequireRate(double value, string name)
    {
        if (!(value >= 0 && value < 1)) throw new ArgumentOutOfRangeException(name, value, "The rate must be at least 0 and below 1.");
    }
}
