using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Tokenization.Interfaces;
using AiDotNet.ModelLoading;
using AiDotNet.Tokenization.Algorithms;

namespace AiDotNet.NeuralNetworks;

/// <summary>
/// SGPT: sentence embeddings from a GPT decoder (Muennighoff 2022, bi-encoder).
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (typically float or double).</typeparam>
/// <remarks>
/// <para>
/// The encoder is GPT-Neo, the base of the paper's 125M to 2.7B models. The embedding is the mean of the token states, each weighted
/// by its position. Training takes groups <c>[batch, texts, length]</c>: a text, its match and hard negatives; the match must score
/// highest among all texts of the batch.
/// </para>
/// <para>
/// <b>For Beginners:</b> GPT models read from left to right, so later words have seen more of the text. SGPT counts them more, and
/// gets good search embeddings from a model made for writing.
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.Language)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.Transformer)]
[ModelCategory(ModelCategory.EmbeddingModel)]
[ModelTask(ModelTask.Embedding)]
[ModelTask(ModelTask.Ranking)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("SGPT: GPT Sentence Embeddings for Semantic Search", "https://arxiv.org/abs/2202.08904", Year = 2022, Authors = "Niklas Muennighoff")]
public partial class SGPT<T> : TransformerEmbeddingNetwork<T>
{
    private readonly SGPTOptions _options;

    /// <summary>
    /// Creates the model with its default options.
    /// </summary>
    public SGPT()
        : this(new NeuralNetworkArchitecture<T>(
            inputType: InputType.OneDimensional,
            taskType: NeuralNetworkTaskType.Regression,
            inputSize: 768,
            outputSize: 768))
    {
    }

    /// <summary>
    /// Creates the model.
    /// </summary>
    /// <param name="architecture">The architecture; layers it holds replace the encoder.</param>
    /// <param name="options">The model's options; null uses the defaults.</param>
    /// <param name="tokenizer">Turns text into token ids; null uses the published model's.</param>
    /// <param name="optimizer">The optimizer; null uses Adam with the published learning rate.</param>
    /// <param name="lossFunction">Compares embeddings with target embeddings when training on single texts; null uses the
    /// mean squared error.</param>
    public SGPT(
        NeuralNetworkArchitecture<T> architecture,
        SGPTOptions? options = null,
        ITokenizer? tokenizer = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture, options ?? new SGPTOptions(), tokenizer, optimizer, lossFunction)
    {
        _options = (SGPTOptions)Options;
    }

    private TiktokenEncoding? _gpt2;

    /// <inheritdoc/>
    /// <remarks>The token table, the position table, the blocks and the final normalization.</remarks>
    private protected override IEnumerable<ILayer<T>> CreateEncoder(TransformerEmbeddingOptions options)
    {
        yield return new EmbeddingLayer<T>(options.VocabSize, options.EmbeddingDimension);
        yield return new EmbeddingLayer<T>(options.MaxPositionEmbeddings, options.EmbeddingDimension);
        for (int i = 0; i < options.NumLayers; i++)
            yield return new GptNeoBlockLayer<T>(options.EmbeddingDimension, options.NumHeads, options.FeedForwardDim,
                i % 2 == 0 ? 0 : ((SGPTOptions)options).LocalAttentionWindow, options.DropoutRate);
        yield return new LayerNormalizationLayer<T>(options.EmbeddingDimension, 1e-5);
    }

    /// <inheritdoc/>
    private protected override Tensor<T> Encode(Tensor<T> ids)
    {
        if (Layers.Count < 3 || Layers[2] is not GptNeoBlockLayer<T>) return base.Encode(ids);
        int length = ids.Shape[1];
        if (length > _options.MaxPositionEmbeddings)
            throw new ArgumentException($"The text has {length} tokens; the model has {_options.MaxPositionEmbeddings} positions.", nameof(ids));
        var positions = Engine.TensorBroadcastTo(Engine.Reshape(Engine.TensorArange<T>(0, length), new[] { 1, length }), ids.Shape.ToArray()).Contiguous();
        var states = Engine.TensorAdd(Layers[0].Forward(ids), Layers[1].Forward(positions));
        var mask = AttentionMask(ids);
        foreach (var block in Layers.OfType<GptNeoBlockLayer<T>>())
            states = mask is null ? block.Forward(states) : block.Forward(states, mask);
        return Layers[Layers.Count - 1].Forward(states);
    }

    /// <inheritdoc/>
    private protected override Func<IReadOnlyList<Tensor<T>>>? TrainedParameters()
    {
        if (!_options.TrainOnlyBiases || !Layers.OfType<GptNeoBlockLayer<T>>().Any()) return null;
        return () => Layers.OfType<GptNeoBlockLayer<T>>().SelectMany(block => block.Biases)
            .Concat(new[] { ((LayerNormalizationLayer<T>)Layers[Layers.Count - 1]).GetBetaTensor() }).ToList();
    }

    /// <inheritdoc/>
    private protected override List<int> EncodeText(string text, bool isQuery)
    {
        if (text is null) throw new ArgumentNullException(nameof(text));
        if (!_options.UseSpecialBrackets)
            return Content(text).Take(MaxTokens).ToList();
        var ids = Content(text).Take(MaxTokens - 2).ToList();
        ids.Insert(0, Bracket(isQuery ? "[" : "{"));
        ids.Add(Bracket(isQuery ? "]" : "}"));
        return ids;
    }

    private int Bracket(string bracket)
    {
        var ids = Content(bracket);
        return ids.Count == 1 ? ids[0]
            : throw new InvalidOperationException($"The tokenizer has no single token for \"{bracket}\"; set UseSpecialBrackets to false or pass a GPT-2 tokenizer.");
    }

    private List<int> Content(string text)
    {
        if (HasOwnTokenizer) return EncodeContent(text);
        var ids = (_gpt2 ??= WhisperTiktoken.English).Encode(text, allowSpecial: false).ToList();
        CheckIds(ids);
        return ids;
    }

    /// <summary>
    /// Embeds a search query, in square brackets when <see cref="SGPTOptions.UseSpecialBrackets"/> is on.
    /// </summary>
    /// <param name="query">The query.</param>
    /// <returns>The embedding, to be compared with those of documents from <c>Embed</c>.</returns>
    public Vector<T> EmbedQuery(string query) => EmbedRows(new[] { EncodeText(query, isQuery: true) }).GetRow(0);

    /// <inheritdoc/>
    private protected override void LoadWeights(TorchTensorSource source, TransformerEmbeddingOptions options)
    {
        var blocks = Layers.OfType<GptNeoBlockLayer<T>>().ToList();
        if (blocks.Count == 0)
            throw new InvalidOperationException("SGPT can load a GPT-Neo checkpoint only into its own GPT-Neo encoder.");
        string prefix = source.Contains("transformer.wte.weight") ? "transformer." : "";
        int stored = 0;
        while (source.Contains($"{prefix}h.{stored}.ln_1.weight")) stored++;
        if (stored != blocks.Count)
            throw new InvalidOperationException($"The checkpoint has {stored} GPT-Neo blocks but the model has {blocks.Count}; set NumLayers to {stored}.");
        LoadTable((EmbeddingLayer<T>)Layers[0], source, $"{prefix}wte.weight");
        LoadTable((EmbeddingLayer<T>)Layers[1], source, $"{prefix}wpe.weight");
        for (int i = 0; i < blocks.Count; i++)
            blocks[i].LoadTorchWeights(source, $"{prefix}h.{i}");
        TextToSpeech.CodecBased.TorchParameters.LayerNorm(Engine, (LayerNormalizationLayer<T>)Layers[Layers.Count - 1], source,
            $"{prefix}ln_f.weight", $"{prefix}ln_f.bias");
    }

    private void LoadTable(EmbeddingLayer<T> layer, TorchTensorSource source, string name)
    {
        var table = layer.GetMaterializedEmbeddingTable();
        source.CopyTo(name, new[] { layer.VocabularySize, layer.EmbeddingDimension }, table);
        Engine.InvalidatePersistentTensor(table);
    }

    /// <inheritdoc/>
    public override ModelMetadata<T> GetModelMetadata()
    {
        var metadata = base.GetModelMetadata();
        metadata.Name = "SGPT";
        metadata.Description = "SGPT (Sentence GPT) decoder-based embedding model";
        metadata.AdditionalInfo["TrainOnlyBiases"] = _options.TrainOnlyBiases;
        return metadata;
    }
}
