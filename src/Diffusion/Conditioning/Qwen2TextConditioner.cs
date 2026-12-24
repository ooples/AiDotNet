using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.ModelLoading.Pretrained;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tokenization.Interfaces;

namespace AiDotNet.Diffusion.Conditioning;

/// <summary>
/// Qwen2 as a text encoder (Yang et al. 2024): the language model without its head, giving the normalized final hidden
/// states. Its decoder has rotary grouped-query attention with query, key and value biases, a SiLU-gated feed-forward
/// network and RMSNorm.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
[ComponentType(ComponentType.Encoder)]
[PipelineStage(PipelineStage.Preprocessing)]
[ModelDomain(ModelDomain.NaturalLanguageProcessing)]
[ModelCategory(ModelCategory.Diffusion)]
[ModelTask(ModelTask.Embedding)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper(
    "Qwen2 Technical Report",
    "https://arxiv.org/abs/2407.10671",
    Year = 2024,
    Authors = "An Yang, Baosong Yang, Binyuan Hui, Bo Zheng, Bowen Yu, Chang Zhou, et al.")]
public class Qwen2TextConditioner<T> : TextConditioningBase<T>
{
    private readonly DecoderConfiguration _configuration;

    /// <inheritdoc />
    public override bool ProducesPooledOutput => false;

    /// <summary>Creates the encoder, with published weights when <paramref name="options"/> name a source.</summary>
    /// <param name="tokenizer">The model's own tokenizer. Null reads it from the options' <c>Pretrained</c> source.</param>
    /// <param name="architecture">A custom layer list, or null for the published network.</param>
    /// <param name="options">The variant, the source of published weights and the size overrides.</param>
    public Qwen2TextConditioner(ITokenizer? tokenizer = null,
        NeuralNetworkArchitecture<T>? architecture = null,
        Qwen2TextConditionerOptions? options = null)
        : base(
            architecture: architecture ?? BuildDefaultArchitecture(),
            tokenizer: tokenizer = TextEncoderCheckpoint.Tokenizer(tokenizer, options = TextEncoderCheckpoint.Prepare(options)),
            maxSequenceLength: options.MaxSequenceLength ?? Math.Min(512, ResolveConfiguration(options, tokenizer).MaxPositions),
            embeddingDimension: ResolveConfiguration(options, tokenizer).HiddenSize,
            options: options)
    {
        _configuration = ResolveConfiguration(options, tokenizer);
        // The stack is built here because CreateDefaultLayers reads this class's fields. Its weights are allocated when
        // first used, so a large variant costs nothing yet.
        InitializeLayers();
        using var checkpoint = TextEncoderCheckpoint.OpenWeights(options, DecoderStack<T>.IsStackTensor);
        if (checkpoint is not null) LoadTorchWeights(checkpoint.Weights);
    }

    /// <summary>Loads a published state dict, of the whole language model or of its decoder alone.</summary>
    internal void LoadTorchWeights(ModelLoading.TorchTensorSource source)
    {
        DecoderStack<T>.Load(Layers, _configuration, source);
        InvalidateConditionerCompiledPlans();
    }

    private static DecoderConfiguration ResolveConfiguration(Qwen2TextConditionerOptions options, ITokenizer tokenizer)
    {
        options.Validate();
        var published = DecoderTextConfiguration.Published(options.Variant);
        if (options.CheckpointConfig is { } config)
        {
            var stored = DecoderTextConfiguration.FromJson(config, "qwen2");
            // The default variant cannot be told from an unset one.
            published = options.Variant == Qwen2Variant.OnePointFiveB ? stored : stored.RequireVariant(options.Variant.ToString(), published);
        }
        return published.With(options, tokenizer);
    }

    /// <inheritdoc />
    protected override IEnumerable<ILayer<T>> CreateDefaultLayers() => new DecoderStack<T>(_configuration).Layers;

    private protected override Tensor<T> EncodeMasked(Tensor<T> tokenIds, Tensor<T> attentionMask) =>
        DecoderStack<T>.ForwardMasked(Layers, tokenIds, attentionMask);

    /// <summary>The embedding of the last position. Pass prompts without padding, or padded on the left.</summary>
    public override Tensor<T> GetPooledEmbedding(Tensor<T> sequenceEmbeddings) => LastPosition(sequenceEmbeddings);

    private static NeuralNetworkArchitecture<T> BuildDefaultArchitecture() =>
        new NeuralNetworkArchitecture<T>(
            inputType: InputType.TwoDimensional,
            taskType: NeuralNetworkTaskType.Custom,
            complexity: NetworkComplexity.Deep,
            inputSize: 1);
}
