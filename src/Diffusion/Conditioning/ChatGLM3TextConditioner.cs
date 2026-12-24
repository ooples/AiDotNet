using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.ModelLoading.Pretrained;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tokenization.Interfaces;

namespace AiDotNet.Diffusion.Conditioning;

/// <summary>
/// ChatGLM3 as a text encoder (Team GLM 2024), as Kolors uses it: the language model without its head, giving the
/// normalized final hidden states. Its decoder rotates half of each attention head, has query, key and value biases, a
/// SiLU-gated feed-forward network and RMSNorm.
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
    "GLM-130B: An Open Bilingual Pre-trained Model",
    "https://arxiv.org/abs/2210.02414",
    Year = 2023,
    Authors = "Aohan Zeng, Xiao Liu, Zhengxiao Du, Zihan Wang, Hanyu Lai, Ming Ding, Zhuoyi Yang, Yifan Xu, Wendi Zheng, Xiao Xia, Weng Lam Tam, Zixuan Ma, Yufei Xue, Jidong Zhai, Wenguang Chen, Peng Zhang, Yuxiao Dong, Jie Tang")]
public class ChatGLM3TextConditioner<T> : TextConditioningBase<T>
{
    private readonly DecoderConfiguration _configuration;

    /// <inheritdoc />
    public override bool ProducesPooledOutput => false;

    /// <summary>Creates the encoder, with published weights when <paramref name="options"/> name a source.</summary>
    /// <param name="tokenizer">The model's own tokenizer. Null reads it from the options' <c>Pretrained</c> source.</param>
    /// <param name="architecture">A custom layer list, or null for the published network.</param>
    /// <param name="options">The variant, the source of published weights and the size overrides.</param>
    public ChatGLM3TextConditioner(ITokenizer? tokenizer = null,
        NeuralNetworkArchitecture<T>? architecture = null,
        ChatGLM3TextConditionerOptions? options = null)
        : base(
            architecture: architecture ?? BuildDefaultArchitecture(),
            tokenizer: tokenizer = TextEncoderCheckpoint.Tokenizer(tokenizer, options = TextEncoderCheckpoint.Prepare(options)),
            maxSequenceLength: options.MaxSequenceLength ?? Math.Min(256, ResolveConfiguration(options, tokenizer).MaxPositions),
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

    private static DecoderConfiguration ResolveConfiguration(ChatGLM3TextConditionerOptions options, ITokenizer tokenizer)
    {
        options.Validate();
        var published = options.CheckpointConfig is { } config
            ? DecoderTextConfiguration.ChatGlmFromJson(config)
            : DecoderTextConfiguration.Published(options.Variant);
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
