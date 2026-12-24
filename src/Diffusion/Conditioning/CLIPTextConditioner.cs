using AiDotNet.ActivationFunctions;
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
/// CLIP text encoder conditioning module (Radford et al., ICML 2021).
/// Primary text conditioner for Stable Diffusion 1.x / 2.x and one of two
/// encoders in SDXL / SD3 / FLUX.1.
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
    "Learning Transferable Visual Models From Natural Language Supervision",
    "https://arxiv.org/abs/2103.00020",
    Year = 2021,
    Authors = "Alec Radford, Jong Wook Kim, Chris Hallacy, Aditya Ramesh, Gabriel Goh, Sandhini Agarwal, Girish Sastry, Amanda Askell, Pamela Mishkin, Jack Clark, Gretchen Krueger, Ilya Sutskever")]
public partial class CLIPTextConditioner<T> : TextConditioningBase<T>
{
    /// <summary>The sizes the encoder is built with: the variant's published ones or the checkpoint's, then the options'.</summary>
    private readonly ClipTextConfiguration _configuration;

    /// <summary>
    /// CLIP's <c>text_projection</c>: a bias-free linear map from the hidden width to the shared image-text space, applied to
    /// the end-of-text state only (Radford et al. 2021, Sec. 3.1), so it is not part of the layer stack.
    /// </summary>
    private readonly DenseLayer<T> _textProjection;

    /// <summary>
    /// The end-of-text positions of every encoding this conditioner returned. Pooling reads them, and the hidden states alone
    /// do not show them. Weakly keyed, so it keeps no encoding alive.
    /// </summary>
    [Scratch]
    private readonly System.Runtime.CompilerServices.ConditionalWeakTable<Tensor<T>, int[]> _endPositions = new();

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
    public CLIPTextConditioner(ITokenizer? tokenizer = null,
        NeuralNetworkArchitecture<T>? architecture = null,
        CLIPTextConditionerOptions? options = null)
        : base(
            architecture: architecture ?? BuildDefaultArchitecture(),
            tokenizer: tokenizer = TextEncoderCheckpoint.Tokenizer(tokenizer, options = TextEncoderCheckpoint.Prepare(options)),
            maxSequenceLength: ResolveConfiguration(options, tokenizer).MaxPositions,
            embeddingDimension: ResolveConfiguration(options, tokenizer).HiddenSize,
            options: options)
    {
        _configuration = ResolveConfiguration(options, tokenizer);
        // CLIPTextModelWithProjection._init_weights: N(0, 1/hidden).
        _textProjection = TextEncoderMath<T>.Dense(_configuration.HiddenSize, _configuration.ProjectionSize,
            Math.Pow(_configuration.HiddenSize, -0.5), bias: false);

        // The stack is built here because CreateDefaultLayers reads this class's fields. Its weights are allocated when
        // first used, so a large variant costs nothing yet.
        InitializeLayers();
        using var checkpoint = TextEncoderCheckpoint.OpenWeights(options, name =>
            TextEncoderCheckpoint.IsClipTextTensor(name) || name.StartsWith("text_projection.", StringComparison.Ordinal));
        if (checkpoint is not null)
        {
            LoadTorchWeights(checkpoint.Weights);
            checkpoint.RequireAllUsed(TextEncoderCheckpoint.IsPositionBuffer);
        }
    }

    /// <summary>Whether pooling applies the projection. Hugging Face's <c>CLIPTextModel</c>, which Stable Diffusion 1.x ships,
    /// has none and pools the end-of-text state itself.</summary>
    private bool UsesProjection => (Options as CLIPTextConditionerOptions)?.WithoutProjection != true;

    /// <summary>Loads a Hugging Face CLIP state dict: a text model, with or without a projection, or a whole CLIP.</summary>
    internal void LoadTorchWeights(ModelLoading.TorchTensorSource source)
    {
        Encoder("A published CLIP checkpoint").LoadTorchWeights(
            source.Contains("text_model.final_layer_norm.weight") ? source.WithPrefix("text_model.") : source);
        bool projected = source.Contains("text_projection.weight");
        if (!projected && Options is CLIPTextConditionerOptions { CheckpointConfig: { } config }
            && ((string?)config["model_type"] == "clip"
                || config["architectures"] is Newtonsoft.Json.Linq.JArray architectures
                    && architectures.Any(a => (string?)a is "CLIPModel" or "CLIPTextModelWithProjection")))
            throw new InvalidDataException("The configured CLIP encoder requires text_projection.weight.");
        if (projected)
            TextEncoderMath<T>.LoadLinear(Engine, _textProjection, _configuration.HiddenSize, _configuration.ProjectionSize, source, "text_projection");
        if (Options is CLIPTextConditionerOptions options) options.WithoutProjection = !projected;
        InvalidateConditionerCompiledPlans();
    }

    private static ClipTextConfiguration ResolveConfiguration(CLIPTextConditionerOptions options, ITokenizer tokenizer)
    {
        options.Validate();
        var published = options.CheckpointConfig is { } config
            ? ClipTextConfiguration.FromJson(config)
            : ClipTextConfiguration.Published(options.Variant);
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

    /// <summary>Whether this conditioner runs CLIP's encoder rather than the layers of a custom architecture.</summary>
    internal bool RunsDefaultEncoder => Layers.Count == 1 && Layers[0] is ClipTextEncoderLayer<T>;

    /// <summary>The second-to-last block's output (Hugging Face's <c>hidden_states[-2]</c>, without the final norm) and the
    /// final encoding, which pools like the result of <see cref="TextConditioningBase{T}.EncodeText"/>.</summary>
    internal (Tensor<T> Penultimate, Tensor<T> Encoded) EncodeWithPenultimate(Tensor<T> tokenIds)
    {
        Guard.NotNull(tokenIds);
        var states = new List<Tensor<T>>();
        var encoded = Encoder("Reading a hidden state").Encode(tokenIds, null, states);
        return (states[states.Count - 2], OnEncoded(encoded, tokenIds));
    }

    private ClipTextEncoderLayer<T> Encoder(string use) => Layers.Count == 1 && Layers[0] is ClipTextEncoderLayer<T> encoder
        ? encoder
        : throw new NotSupportedException($"{use} needs the default encoder; this conditioner runs a custom layer list.");

    /// <inheritdoc />
    private protected override Tensor<T> OnEncoded(Tensor<T> encoded, Tensor<T> tokenIds)
    {
        _endPositions.Remove(encoded);
        _endPositions.Add(encoded, EndPositions(tokenIds));
        return encoded;
    }

    /// <summary>Where each sequence ends, as transformers finds it: the first end-of-text token, or under the legacy
    /// <c>eos_token_id</c> 2 the first occurrence of the largest id. A sequence without one yields position 0.</summary>
    private int[] EndPositions(Tensor<T> tokenIds)
    {
        int length = tokenIds.Shape[tokenIds.Rank - 1];
        var ids = tokenIds.Cast<double>().ToArray();
        var positions = new int[length == 0 ? 0 : ids.Length / length];
        for (int b = 0; b < positions.Length; b++)
        {
            double best = double.NegativeInfinity;
            for (int i = 0; i < length; i++)
            {
                double id = ids[b * length + i];
                double score = _configuration.EndTokenId == ClipTextConfiguration.LegacyEndTokenId ? id : id == _configuration.EndTokenId ? 1 : 0;
                if (score <= best) continue;
                best = score;
                positions[b] = i;
            }
        }
        return positions;
    }

    /// <summary>
    /// CLIP's pooled embedding: the hidden state at each sequence's end-of-text token, through the text projection.
    /// </summary>
    /// <param name="sequenceEmbeddings">An encoding <c>[batch, length, hidden]</c> of this conditioner.</param>
    /// <remarks>
    /// Embeddings from elsewhere (a reshaped copy, a slice of a dual encoding) do not show where the text ends. Their last
    /// position is read, which is the end of text only for a prompt encoded without padding; pass the token ids to
    /// <see cref="GetPooledEmbedding(Tensor{T}, Tensor{T})"/> for any other.
    /// </remarks>
    public override Tensor<T> GetPooledEmbedding(Tensor<T> sequenceEmbeddings)
    {
        Guard.NotNull(sequenceEmbeddings);
        return PoolAt(sequenceEmbeddings, _endPositions.TryGetValue(sequenceEmbeddings, out var positions) ? positions : null);
    }

    /// <summary>
    /// CLIP's pooled embedding: the hidden state at each sequence's end-of-text token, through the text projection.
    /// </summary>
    /// <param name="sequenceEmbeddings">The encoding <c>[batch, length, hidden]</c> of <paramref name="tokenIds"/>.</param>
    /// <param name="tokenIds">The token ids <c>[batch, length]</c>, which show where each text ends.</param>
    public Tensor<T> GetPooledEmbedding(Tensor<T> sequenceEmbeddings, Tensor<T> tokenIds)
    {
        Guard.NotNull(sequenceEmbeddings);
        Guard.NotNull(tokenIds);
        if (sequenceEmbeddings.Rank != 3 || tokenIds.Length != sequenceEmbeddings.Shape[0] * sequenceEmbeddings.Shape[1]
            || tokenIds.Shape[tokenIds.Rank - 1] != sequenceEmbeddings.Shape[1])
            throw new ArgumentException(
                $"The token ids [{string.Join(", ", tokenIds.Shape.ToArray())}] do not belong to embeddings of shape " +
                $"[{string.Join(", ", sequenceEmbeddings.Shape.ToArray())}].", nameof(tokenIds));
        return PoolAt(sequenceEmbeddings, EndPositions(tokenIds));
    }

    /// <summary>The hidden state at each end-of-text token without the projection, which FLUX.1 reads.</summary>
    internal Tensor<T> GetUnprojectedPooledEmbedding(Tensor<T> sequenceEmbeddings, Tensor<T> tokenIds) =>
        StateAt(sequenceEmbeddings, EndPositions(tokenIds));

    private Tensor<T> PoolAt(Tensor<T> sequenceEmbeddings, int[]? positions)
    {
        var state = StateAt(sequenceEmbeddings, positions);
        return UsesProjection ? _textProjection.Forward(state) : state;
    }

    private Tensor<T> StateAt(Tensor<T> sequenceEmbeddings, int[]? positions)
    {
        if (sequenceEmbeddings.Rank != 3)
            throw new ArgumentException($"GetPooledEmbedding expects rank-3 [B, S, D]; got rank {sequenceEmbeddings.Rank}.", nameof(sequenceEmbeddings));
        int batch = sequenceEmbeddings.Shape[0], length = sequenceEmbeddings.Shape[1], width = sequenceEmbeddings.Shape[2];
        var rows = new int[batch];
        for (int b = 0; b < batch; b++) rows[b] = b * length + (positions is null ? length - 1 : positions[b]);
        var pooled = Engine.TensorIndexSelect(Engine.Reshape(sequenceEmbeddings, new[] { batch * length, width }),
            new Tensor<int>(rows, new[] { batch }), 0);
        return pooled;
    }

    /// <inheritdoc />
    /// <remarks>The text projection's output width, or the hidden width for a checkpoint without a projection.</remarks>
    internal override int PooledEmbeddingDimension => UsesProjection ? _configuration.ProjectionSize : _configuration.HiddenSize;

    private static NeuralNetworkArchitecture<T> BuildDefaultArchitecture() =>
        new NeuralNetworkArchitecture<T>(
            inputType: InputType.TwoDimensional,
            taskType: NeuralNetworkTaskType.Custom,
            complexity: NetworkComplexity.Deep,
            inputSize: 1);
}
