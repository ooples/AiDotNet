using AiDotNet.Enums;
using AiDotNet.Models.Options;

namespace AiDotNet.ComputerVision.Segmentation.Interactive;

/// <summary>
/// Configuration options for SegGPT in-context segmentation.
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> These options configure the SegGPT model. The defaults are the published SegGPT ViT-L
/// (baaivision/Painter <c>seggpt_vit_large_patch16_input896x448</c>, as HuggingFace's <c>SegGptConfig</c> defaults
/// describe it): 16-pixel patches, a 1024-wide, 24-layer, 16-head ViT with 4096-wide MLPs, the 224-pixel pretraining
/// position table, the prompt and query streams merged after layer 2, layers 5, 11, 17 and 23 decoded by a 64-wide
/// head, and a 0.1 stochastic-depth rate (<see cref="SegmentationModelOptions.DropRate"/>).</para>
/// <para>The decoder paints a 3-channel (RGB) mask, so <see cref="SegmentationModelOptions.NumClasses"/> is 3: classes
/// are told apart by the colours of the prompt mask, not by output channels.</para>
/// </remarks>
public class SegGPTOptions : SegmentationModelOptions
{
    /// <summary>Initializes a new instance with default values.</summary>
    public SegGPTOptions()
    {
        NumClasses = 3;
        DropRate = 0.1;
        ModelSize = SegGPTModelSize.ViTLarge;
    }

    /// <summary>Initializes a new instance by copying from another instance.</summary>
    /// <param name="other">The options instance to copy from.</param>
    /// <exception cref="ArgumentNullException">Thrown when other is null.</exception>
    public SegGPTOptions(SegGPTOptions other)
    {
        if (other == null)
            throw new ArgumentNullException(nameof(other));

        Seed = other.Seed;
        EmaDecay = other.EmaDecay;
        EvalWithEmaWeights = other.EvalWithEmaWeights;
        MaxGradNorm = other.MaxGradNorm;
        MaxGradNormWasSet = other.MaxGradNormWasSet;
        NumClasses = other.NumClasses;
        DropRate = other.DropRate;
        IgnoreIndex = other.IgnoreIndex;
        ModelSize = other.ModelSize;
        PatchSize = other.PatchSize;
        HiddenSize = other.HiddenSize;
        NumLayers = other.NumLayers;
        NumHeads = other.NumHeads;
        MlpDim = other.MlpDim;
        PretrainImageSize = other.PretrainImageSize;
        MergeIndex = other.MergeIndex;
        IntermediateLayerIndices = other.IntermediateLayerIndices.ToArray();
        DecoderHiddenSize = other.DecoderHiddenSize;
    }

    /// <summary>
    /// Gets or sets which published size variant of the model to build.
    /// Default: <c>SegGPTModelSize.ViTLarge</c>.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> SegGPT was published in one size, ViT-L; the transformer sizes below are its values.
    /// </para>
    /// </remarks>
    public SegGPTModelSize ModelSize { get; set; }

    /// <summary>The side of the square patches the image and mask canvases are cut into (<c>patch_size</c>, 16).</summary>
    /// <value>16 pixels by default.</value>
    /// <remarks><b>For Beginners:</b> Smaller patches retain finer details and create more tokens.</remarks>
    public int PatchSize { get; set; } = 16;

    /// <summary>The ViT width (<c>hidden_size</c>, 1024).</summary>
    /// <value>1024 features by default.</value>
    /// <remarks><b>For Beginners:</b> Each patch is represented by this many numbers.</remarks>
    public int HiddenSize { get; set; } = 1024;

    /// <summary>The number of ViT layers (<c>num_hidden_layers</c>, 24).</summary>
    /// <value>24 layers by default.</value>
    /// <remarks><b>For Beginners:</b> Each layer refines the patch representations using information from other patches.</remarks>
    public int NumLayers { get; set; } = 24;

    /// <summary>The attention heads per layer (<c>num_attention_heads</c>, 16).</summary>
    /// <value>16 heads by default.</value>
    /// <remarks><b>For Beginners:</b> Heads look for different relationships in parallel. The width must divide evenly among them.</remarks>
    public int NumHeads { get; set; } = 16;

    /// <summary>The MLP width (<c>mlp_dim</c>, 4096 = 4 x <see cref="HiddenSize"/>).</summary>
    /// <value>4096 units by default.</value>
    /// <remarks><b>For Beginners:</b> This controls the temporary expansion of each patch representation inside a layer.</remarks>
    public int MlpDim { get; set; } = 4096;

    /// <summary>The image size the absolute position table was pretrained at (<c>pretrain_image_size</c>, 224): the
    /// table holds a class-token row and a (224/16)² grid, bicubically resized to the canvas' patch grid.</summary>
    /// <value>224 pixels by default.</value>
    /// <remarks><b>For Beginners:</b> Use the original training resolution so the position table can be scaled to a new canvas.</remarks>
    public int PretrainImageSize { get; set; } = 224;

    /// <summary>The layer after which the image and mask streams are averaged into one (<c>merge_index</c>, 2).</summary>
    /// <value>Zero-based layer index, default 2.</value>
    /// <remarks><b>For Beginners:</b> The model processes image and mask separately through this layer and then combines them.</remarks>
    public int MergeIndex { get; set; } = 2;

    /// <summary>The layers whose outputs (each through the final LayerNorm) the decoder concatenates
    /// (<c>intermediate_hidden_state_indices</c>, 5, 11, 17, 23); each must come after <see cref="MergeIndex"/>.</summary>
    /// <value>Zero-based indices, default 5, 11, 17 and 23.</value>
    /// <remarks><b>For Beginners:</b> The decoder combines features from these stages to recover both detail and context.</remarks>
    public int[] IntermediateLayerIndices { get; set; } = [5, 11, 17, 23];

    /// <summary>The decoder width (<c>decoder_hidden_size</c>, 64).</summary>
    /// <value>64 features by default.</value>
    /// <remarks><b>For Beginners:</b> This controls how much information the decoder uses to reconstruct each pixel.</remarks>
    public int DecoderHiddenSize { get; set; } = 64;

    /// <summary>
    /// Throws when a value on this instance cannot produce a working model.
    /// </summary>
    /// <exception cref="ArgumentException">
    /// Thrown when <see cref="SegmentationModelOptions.NumClasses"/> is not 3, when
    /// <see cref="SegmentationModelOptions.DropRate"/> is not a fraction in [0, 1), when a size is not positive, when the
    /// width does not divide by the head count, or when an intermediate layer index is out of range or not after the
    /// merge index.
    /// </exception>
    public void Validate()
    {
        ValidateSegmentationCore();
        if (!Enum.IsDefined(typeof(SegGPTModelSize), ModelSize))
            throw new ArgumentException($"{nameof(ModelSize)} {ModelSize} is not a SegGPT size.", OptionsParameterName);
        if (NumClasses != 3)
            throw new ArgumentException($"SegGPT paints a 3-channel (RGB) mask, so {nameof(NumClasses)} must be 3; got {NumClasses}.", OptionsParameterName);
        foreach (var (value, name) in new[] { (PatchSize, nameof(PatchSize)), (HiddenSize, nameof(HiddenSize)), (NumLayers, nameof(NumLayers)),
                     (NumHeads, nameof(NumHeads)), (MlpDim, nameof(MlpDim)), (PretrainImageSize, nameof(PretrainImageSize)),
                     (DecoderHiddenSize, nameof(DecoderHiddenSize)) })
            if (value <= 0)
                throw new ArgumentException($"{name} is {value}, but it must be positive.", OptionsParameterName);
        if (HiddenSize % NumHeads != 0)
            throw new ArgumentException($"The width {HiddenSize} does not divide by {NumHeads} heads.", OptionsParameterName);
        if (PretrainImageSize % PatchSize != 0)
            throw new ArgumentException($"{nameof(PretrainImageSize)} {PretrainImageSize} is not a multiple of the {PatchSize}-pixel patch.", OptionsParameterName);
        if (MergeIndex < 0 || MergeIndex >= NumLayers)
            throw new ArgumentException($"{nameof(MergeIndex)} {MergeIndex} is not a layer of {NumLayers}.", OptionsParameterName);
        if (IntermediateLayerIndices is null || IntermediateLayerIndices.Length == 0)
            throw new ArgumentException($"{nameof(IntermediateLayerIndices)} must name at least one layer.", OptionsParameterName);
        foreach (int index in IntermediateLayerIndices)
            if (index <= MergeIndex || index >= NumLayers)
                throw new ArgumentException(
                    $"Intermediate layer {index} must come after the merge index {MergeIndex} and be below {NumLayers}.", OptionsParameterName);
        if (IntermediateLayerIndices.Distinct().Count() != IntermediateLayerIndices.Length)
            throw new ArgumentException($"{nameof(IntermediateLayerIndices)} names a layer twice.", OptionsParameterName);
    }
}
