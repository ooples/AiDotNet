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
/// T5 text encoder conditioning module (Raffel et al., JMLR 2020).
/// Used as the conditioning encoder for Stable Diffusion 3, FLUX.1, and
/// Imagen pipelines. The default sizes are T5 v1.1's (<c>google/t5-v1_1-*</c>), which those pipelines use.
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
    "Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer",
    "https://arxiv.org/abs/1910.10683",
    Year = 2020,
    Authors = "Colin Raffel, Noam Shazeer, Adam Roberts, Katherine Lee, Sharan Narang, Michael Matena, Yanqi Zhou, Wei Li, Peter J. Liu")]
public class T5TextConditioner<T> : TextConditioningBase<T>
{
    /// <summary>The sizes the encoder is built with: the variant's published ones or the checkpoint's, then the options'.</summary>
    private readonly T5TextConfiguration _configuration;

    /// <inheritdoc />
    public override bool ProducesPooledOutput => false;

    /// <summary>Creates the encoder, with random weights unless the options name a <c>Pretrained</c> checkpoint.</summary>
    /// <param name="tokenizer">The encoder's tokenizer. Null reads the one published with the <c>Pretrained</c> checkpoint.</param>
    /// <param name="architecture">Optional architecture; its <see cref="NeuralNetworkArchitecture{T}.Layers"/> replace the
    /// default encoder.</param>
    /// <param name="options">The variant, the checkpoint and the sizes to change. The conditioner keeps its own copy.</param>
    /// <exception cref="ArgumentNullException">There is neither a tokenizer nor a checkpoint to read one from.</exception>
    /// <exception cref="FileNotFoundException">The checkpoint has no configuration, weights or tokenizer.</exception>
    /// <exception cref="InvalidDataException">The checkpoint lacks a tensor of the encoder, or stores another shape.</exception>
    public T5TextConditioner(ITokenizer? tokenizer = null,
        NeuralNetworkArchitecture<T>? architecture = null,
        T5TextConditionerOptions? options = null)
        : base(
            architecture: architecture ?? BuildDefaultArchitecture(),
            tokenizer: tokenizer = TextEncoderCheckpoint.Tokenizer(tokenizer, options = TextEncoderCheckpoint.Prepare(options)),
            maxSequenceLength: options.MaxSequenceLength,
            embeddingDimension: ResolveConfiguration(options, tokenizer).HiddenSize,
            options: options)
    {
        _configuration = ResolveConfiguration(options, tokenizer);
        // The stack is built here because CreateDefaultLayers reads this class's fields. Its weights are allocated when
        // first used, so a large variant costs nothing yet.
        InitializeLayers();
        using var checkpoint = TextEncoderCheckpoint.OpenWeights(options, name => name == SharedTable || name.StartsWith("encoder.", StringComparison.Ordinal));
        if (checkpoint is not null)
        {
            LoadTorchWeights(checkpoint.Weights);
            TextEncoderCheckpoint.RequireT5WeightsUsed(checkpoint);
        }
    }

    private const string SharedTable = "shared.weight";

    /// <summary>Loads the encoder of a Hugging Face T5 state dict (<c>T5EncoderModel</c> or a whole T5).</summary>
    internal void LoadTorchWeights(ModelLoading.TorchTensorSource source)
    {
        Encoder("A published T5 checkpoint").LoadTorchWeights(
            source, source.Contains(SharedTable) ? SharedTable : "encoder.embed_tokens.weight");
        InvalidateConditionerCompiledPlans();
    }

    private static T5TextConfiguration ResolveConfiguration(T5TextConditionerOptions options, ITokenizer tokenizer)
    {
        options.Validate();
        var published = options.CheckpointConfig is { } config
            ? T5TextConfiguration.FromJson(config)
            : T5TextConfiguration.Published(options.Variant);
        return published.With(options, tokenizer);
    }

    /// <inheritdoc />
    protected override IEnumerable<ILayer<T>> CreateDefaultLayers()
    {
        yield return _configuration.CreateLayer<T>();
    }

    /// <inheritdoc />
    private protected override Tensor<T> EncodeMasked(Tensor<T> tokenIds, Tensor<T> attentionMask) =>
        Encoder("An attention mask").Encode(tokenIds, attentionMask);

    private T5TextEncoderLayer<T> Encoder(string use) => Layers.Count == 1 && Layers[0] is T5TextEncoderLayer<T> encoder
        ? encoder
        : throw new NotSupportedException($"{use} needs the default encoder; this conditioner runs a custom layer list.");

    /// <summary>
    /// The mean over every position, padding included; T5 itself defines no pooled output.
    /// </summary>
    public override Tensor<T> GetPooledEmbedding(Tensor<T> sequenceEmbeddings) =>
        MeanPool(sequenceEmbeddings);

    private static NeuralNetworkArchitecture<T> BuildDefaultArchitecture() =>
        new NeuralNetworkArchitecture<T>(
            inputType: InputType.TwoDimensional,
            taskType: NeuralNetworkTaskType.Custom,
            complexity: NetworkComplexity.Deep,
            inputSize: 1);
}
