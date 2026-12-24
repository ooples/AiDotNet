using AiDotNet.Attributes;

namespace AiDotNet.NeuralNetworks.Options;

/// <summary>
/// Configuration options for the VisionTransformer. The defaults are ViT-Base.
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> ViT-Base has 86 million weights and needs millions of training images. For your own images,
/// load published weights with <see cref="ImageClassifierOptions.WeightsFile"/>, or make the network smaller.</para>
/// </remarks>
public class VisionTransformerOptions : ImageClassifierOptions
{
    /// <summary>Creates the published settings.</summary>
    public VisionTransformerOptions()
    {
        // Section 4.1: on ImageNet the gradients are clipped at a global norm of 1.
        MaxGradNorm = 1;
    }

    /// <summary>Copies every setting.</summary>
    /// <param name="other">The settings to copy.</param>
    public VisionTransformerOptions(VisionTransformerOptions other)
        : base(other)
    {
        HiddenDim = other.HiddenDim;
        NumLayers = other.NumLayers;
        NumHeads = other.NumHeads;
        MlpDim = other.MlpDim;
        DropoutRate = other.DropoutRate;
        AttentionDropoutRate = other.AttentionDropoutRate;
        LayerNormEpsilon = other.LayerNormEpsilon;
        RepresentationSize = other.RepresentationSize;
    }

    /// <summary>The width of the transformer encoder; 768 by default. It must be divisible by <see cref="NumHeads"/>.</summary>
    [PaperDefault(768, Source = "Table 1: ViT-Base, hidden size")]
    public int HiddenDim { get; set; } = 768;

    /// <summary>The number of transformer blocks; 12 by default.</summary>
    [PaperDefault(12, Source = "Table 1: ViT-Base, layers")]
    public int NumLayers { get; set; } = 12;

    /// <summary>The number of attention heads; 12 by default.</summary>
    [PaperDefault(12, Source = "Table 1: ViT-Base, heads")]
    public int NumHeads { get; set; } = 12;

    /// <summary>The width of the feed-forward layers; 3072 by default.</summary>
    [PaperDefault(3072, Source = "Table 1: ViT-Base, MLP size")]
    public int MlpDim { get; set; } = 3072;

    /// <summary>The share of values set to 0 in training after the positions are added and after every linear layer of the
    /// encoder except the attention's projections; 0.1 by default.</summary>
    [PaperDefault(0.1, Source = "Table 3: dropout 0.1 on ImageNet")]
    public double DropoutRate { get; set; } = 0.1;

    /// <summary>The share of attention weights set to 0 in training; 0 by default.</summary>
    [PaperDefault(0.0, Source = "Appendix B.1: no dropout after the qkv projections; torchvision's attention_dropout is 0")]
    public double AttentionDropoutRate { get; set; }

    /// <summary>The number added to the variance in every layer normalization; 1e-6 by default.</summary>
    [PaperDefault(1e-6, Source = "The authors' code (Flax LayerNorm) and torchvision's norm_layer: 1e-6")]
    public double LayerNormEpsilon { get; set; } = 1e-6;

    /// <summary>The outputs of a hidden layer with a tanh before the final layer; null, the default, for none.</summary>
    /// <remarks>The paper uses one only while it trains on the first, large data set.</remarks>
    public int? RepresentationSize { get; set; }

    /// <inheritdoc/>
    public override void Validate()
    {
        base.Validate();
        Require(HiddenDim, nameof(HiddenDim));
        Require(NumLayers, nameof(NumLayers));
        Require(NumHeads, nameof(NumHeads));
        Require(MlpDim, nameof(MlpDim));
        ValidateRate(DropoutRate, nameof(DropoutRate));
        ValidateRate(AttentionDropoutRate, nameof(AttentionDropoutRate));
        if (!(LayerNormEpsilon > 0) || double.IsInfinity(LayerNormEpsilon))
            throw new ArgumentOutOfRangeException(nameof(LayerNormEpsilon), LayerNormEpsilon, "The epsilon must be positive and finite.");
        if (RepresentationSize is <= 0)
            throw new ArgumentOutOfRangeException(nameof(RepresentationSize), RepresentationSize, "The hidden layer needs at least 1 output.");
        if (HiddenDim % NumHeads != 0)
            throw new ArgumentOutOfRangeException(nameof(HiddenDim),
                $"HiddenDim {HiddenDim} must be divisible by NumHeads {NumHeads}.");
    }
}
