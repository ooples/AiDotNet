using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tokenization.HuggingFace;
using AiDotNet.Tokenization.Interfaces;
using AiDotNet.Validation;

namespace AiDotNet.Diffusion.Conditioning;

/// <summary>
/// SigLIP 2 text encoder conditioning module (Tschannen et al. 2025).
/// The text encoder is SigLIP's (<c>SiglipTextModel</c>) with a 256000-token multilingual
/// vocabulary; the paper's other changes are in training and the image tower.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
[ComponentType(ComponentType.Encoder)]
[PipelineStage(PipelineStage.Preprocessing)]
[ModelDomain(ModelDomain.Vision)]
[ModelCategory(ModelCategory.Diffusion)]
[ModelTask(ModelTask.Embedding)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper(
    "SigLIP 2: Multilingual Vision-Language Encoders with Improved Semantic Understanding, Localization, and Dense Features",
    "https://arxiv.org/abs/2502.14786",
    Year = 2025,
    Authors = "Michael Tschannen, Alexey Gritsenko, Xiao Wang, Muhammad Ferjad Naeem, Ibrahim Alabdulmohsin, Nikhil Parthasarathy, Talfan Evans, Lucas Beyer, Ye Xia, Basil Mustafa, Olivier Hénaff, Jeremiah Harmsen, Andreas Steiner, Xiaohua Zhai")]
public partial class SigLIP2TextConditioner<T> : TextConditioningBase<T>
{
    /// <summary>The sizes the encoder is built with: the variant's published ones or the checkpoint's, then the options'.</summary>
    private readonly ClipTextConfiguration _configuration;

    /// <summary>SigLIP's <c>head</c>: a linear map with bias over the last position, outside the layer stack.</summary>
    private readonly DenseLayer<T> _head;

    /// <inheritdoc />
    public override bool ProducesPooledOutput => true;

    /// <summary>Creates the encoder, with random weights unless the options name a <c>Pretrained</c> checkpoint.</summary>
    /// <param name="tokenizer">The encoder's tokenizer. Null reads the one published with the <c>Pretrained</c> checkpoint.</param>
    /// <param name="architecture">Optional architecture; its <see cref="NeuralNetworkArchitecture{T}.Layers"/> replace the
    /// default encoder.</param>
    /// <param name="options">The variant, the checkpoint and the sizes to change. The conditioner keeps its own copy.</param>
    /// <exception cref="ArgumentNullException">There is neither a tokenizer nor a checkpoint to read one from.</exception>
    /// <exception cref="FileNotFoundException">The checkpoint has no configuration, weights or tokenizer.</exception>
    /// <exception cref="InvalidDataException">The checkpoint lacks a tensor of the encoder, or stores another shape.</exception>
    public SigLIP2TextConditioner(ITokenizer? tokenizer = null,
        NeuralNetworkArchitecture<T>? architecture = null,
        SigLIP2TextConditionerOptions? options = null)
        : base(
            architecture: architecture ?? BuildDefaultArchitecture(),
            tokenizer: tokenizer = TextEncoderCheckpoint.Tokenizer(tokenizer, options = TextEncoderCheckpoint.Prepare(options)),
            maxSequenceLength: ResolveConfiguration(options, tokenizer).MaxPositions,
            embeddingDimension: ResolveConfiguration(options, tokenizer).HiddenSize,
            options: options)
    {
        _configuration = ResolveConfiguration(options, tokenizer);
        // SiglipPreTrainedModel._init_weights: LeCun normal.
        _head = TextEncoderMath<T>.Dense(_configuration.HiddenSize, _configuration.ProjectionSize,
            Math.Pow(_configuration.HiddenSize, -0.5), bias: true);

        // The stack is built here because CreateDefaultLayers reads this class's fields. Its weights are allocated when
        // first used, so a large variant costs nothing yet.
        InitializeLayers();
        using var checkpoint = TextEncoderCheckpoint.OpenWeights(options, TextEncoderCheckpoint.IsClipTextTensor);
        if (checkpoint is not null)
        {
            LoadTorchWeights(checkpoint.Weights);
            checkpoint.RequireAllUsed(TextEncoderCheckpoint.IsPositionBuffer);
        }
    }

    /// <summary>Loads a Hugging Face SigLIP state dict: the text model, or a whole SigLIP.</summary>
    internal void LoadTorchWeights(ModelLoading.TorchTensorSource source)
    {
        var text = source.Contains("text_model.final_layer_norm.weight") ? source.WithPrefix("text_model.") : source;
        Encoder("A published SigLIP checkpoint").LoadTorchWeights(text);
        TextEncoderMath<T>.LoadLinear(Engine, _head, _configuration.HiddenSize, _configuration.ProjectionSize, text, "head");
        InvalidateConditionerCompiledPlans();
    }

    private static ClipTextConfiguration ResolveConfiguration(SigLIP2TextConditionerOptions options, ITokenizer tokenizer)
    {
        options.Validate();
        var published = options.CheckpointConfig is { } config
            ? ClipTextConfiguration.SiglipFromJson(config)
            : ClipTextConfiguration.PublishedSiglip((int)options.Variant, 256000);
        return published.With(options, tokenizer);
    }

    /// <inheritdoc />
    protected override IEnumerable<ILayer<T>> CreateDefaultLayers()
    {
        yield return _configuration.CreateLayer<T>();
    }

    /// <inheritdoc />
    private protected override Tensor<T> EncodeMasked(Tensor<T> tokenIds, Tensor<T> attentionMask) =>
        Encoder("An attention mask").Encode(tokenIds, attentionMask, null);

    /// <summary>Lower case, which SigLIP 2 was trained on. Its published tokenizer.json does not do this itself: big_vision
    /// and transformers' <c>Siglip2Tokenizer</c> do it first.</summary>
    private protected override string PrepareText(string text) => text.ToLowerInvariant();

    private ClipTextEncoderLayer<T> Encoder(string use) => Layers.Count == 1 && Layers[0] is ClipTextEncoderLayer<T> encoder
        ? encoder
        : throw new NotSupportedException($"{use} needs the default encoder; this conditioner runs a custom layer list.");

    /// <summary>
    /// SigLIP's pooled embedding: the hidden state at the last position, padding included, through the head. SigLIP was
    /// trained on prompts padded to the full length and without a mask.
    /// </summary>
    public override Tensor<T> GetPooledEmbedding(Tensor<T> sequenceEmbeddings)
    {
        Guard.NotNull(sequenceEmbeddings);
        if (sequenceEmbeddings.Rank != 3)
            throw new ArgumentException($"GetPooledEmbedding expects rank-3 [B, S, D]; got rank {sequenceEmbeddings.Rank}.", nameof(sequenceEmbeddings));
        int batch = sequenceEmbeddings.Shape[0], length = sequenceEmbeddings.Shape[1], width = sequenceEmbeddings.Shape[2];
        return _head.Forward(Engine.Reshape(Engine.TensorNarrow(sequenceEmbeddings, 1, length - 1, 1), new[] { batch, width }));
    }

    /// <inheritdoc />
    internal override int PooledEmbeddingDimension => _configuration.ProjectionSize;

    private static NeuralNetworkArchitecture<T> BuildDefaultArchitecture() =>
        new NeuralNetworkArchitecture<T>(
            inputType: InputType.TwoDimensional,
            taskType: NeuralNetworkTaskType.Custom,
            complexity: NetworkComplexity.Deep,
            inputSize: 1);
}
