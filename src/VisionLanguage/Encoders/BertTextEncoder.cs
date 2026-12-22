using AiDotNet.ModelLoading;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tokenization.Algorithms;
using AiDotNet.Tokenization.HuggingFace;
using AiDotNet.Tokenization.Interfaces;
using AiDotNet.Tokenization.Models;
using AiDotNet.VisionLanguage.Interfaces;

namespace AiDotNet.VisionLanguage.Encoders;

/// <summary>
/// BERT (Devlin et al. 2019) as a text encoder: a WordPiece tokenizer and Hugging Face's
/// <c>BertModel(add_pooling_layer=False)</c>, returning the last layer's hidden states per token
/// (<see cref="ITokenTextEncoder{T}"/>) or their mask-weighted average (<see cref="ITextEncoder{T}"/>).
/// </summary>
/// <remarks>
/// <para>
/// Every text is tokenized as <c>[CLS] words [SEP]</c>, truncated to and padded up to
/// <see cref="BertTextEncoderOptions.MaxLength"/> with <c>[PAD]</c>, and encoded with the padding masked out of the
/// attention, as UNINEXT's <c>BertEncoder</c> runs it (MasterBin-IIAU/UNINEXT
/// <c>projects/UNINEXT/uninext/models/deformable_detr/bert_model.py</c>: the last hidden layer, <c>PAD_MAX</c>). The
/// pooled embedding is the average of the valid tokens' features (<c>agg_lang_feat</c>).
/// </para>
/// <para>
/// The encoder runs without gradients (its features are inputs to the models that use it). Without
/// <see cref="BertTextEncoderOptions.WeightsPath"/> it is <b>randomly initialized</b>; with it, the checkpoint must hold
/// every BERT tensor at this configuration's shape, or construction throws.
/// </para>
/// <para>
/// <b>For Beginners:</b> This turns text into numbers using BERT. Give it a real BERT checkpoint file for meaningful
/// features; nothing is downloaded for you.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <example>
/// <code>
/// using AiDotNet.VisionLanguage.Encoders;
///
/// var encoder = new BertTextEncoder&lt;float&gt;(new BertTextEncoderOptions { MaxLength = 32 });
/// var (tokens, mask) = encoder.EncodeTokens("person. bicycle. car");
/// var pooled = encoder.EncodeText("person. bicycle. car");
/// </code>
/// </example>
public sealed class BertTextEncoder<T> : ITextEncoder<T>, ITokenTextEncoder<T>
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();
    private readonly IEngine _engine;
    private readonly ITokenizer _tokenizer;
    private readonly BertNetwork<T> _network;
    private readonly int _maxLength;
    private readonly int _hidden;
    private readonly string? _weightsPath;

    /// <summary>Builds the encoder: loads the tokenizer and, when given, the checkpoint.</summary>
    /// <param name="options">The configuration; validated here.</param>
    /// <exception cref="ArgumentNullException"><paramref name="options"/> is null.</exception>
    /// <exception cref="InvalidDataException">The checkpoint lacks a BERT tensor or holds one of another shape.</exception>
    public BertTextEncoder(BertTextEncoderOptions options)
    {
        if (options is null) throw new ArgumentNullException(nameof(options));
        options.Validate();
        _engine = AiDotNetEngine.Current;
        _maxLength = options.MaxLength;
        _hidden = options.Hidden;
        _tokenizer = LoadTokenizer(options.TokenizerPath);
        var configuration = new BertConfiguration
        {
            VocabSize = _tokenizer.VocabularySize,
            Hidden = options.Hidden,
            Layers = options.Layers,
            Heads = options.Heads,
            Intermediate = 4 * options.Hidden,
        };
        _weightsPath = options.WeightsPath;
        _network = new BertNetwork<T>(_engine, new List<LayerBase<T>>(), configuration) { Training = false };
        Initialize(_network);
    }

    /// <summary>
    /// A trainable copy of the encoder's BERT, its layers added to <paramref name="layers"/>, initialized exactly as this
    /// encoder's (the checkpoint, or the same seeded draw): a model that fine-tunes BERT (UNINEXT's
    /// <c>FREEZE_TEXT_ENCODER = False</c>) owns its copy, so training it leaves this encoder unchanged.
    /// </summary>
    internal BertNetwork<T> CreateNetwork(IEngine engine, List<LayerBase<T>> layers)
    {
        var copy = new BertNetwork<T>(engine, layers, _network.Configuration);
        Initialize(copy);
        return copy;
    }

    /// <summary>Loads the checkpoint into <paramref name="network"/>, or draws BERT's initialization from seed 0.</summary>
    private void Initialize(BertNetwork<T> network)
    {
        if (_weightsPath is null)
        {
            network.InitializeLikeReference(AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(0));
            return;
        }

        using var file = Directory.Exists(_weightsPath)
            ? TorchCheckpointFile.OpenDirectory(_weightsPath, strictAxes: true)
            : TorchCheckpointFile.Open(_weightsPath, strictAxes: true);
        const string embeddings = "embeddings.word_embeddings.weight";
        string prefix = file.Contains(embeddings) ? string.Empty
            : file.Contains("bert." + embeddings) ? "bert."
            : throw new InvalidDataException(
                $"The checkpoint {_weightsPath} has no '{embeddings}' (nor 'bert.{embeddings}'): it is not a BERT checkpoint.");
        network.LoadTorchWeights(file, prefix);
    }

    /// <inheritdoc />
    public int MaxSequenceLength => _maxLength;

    /// <inheritdoc />
    public int TextEmbeddingDimension => _hidden;

    /// <summary>The last hidden states <c>[MaxLength, Hidden]</c> of <paramref name="text"/> and its attention mask
    /// <c>[MaxLength]</c> (1 for <c>[CLS]</c>, the word pieces and <c>[SEP]</c>; 0 for <c>[PAD]</c>).</summary>
    /// <param name="text">The text.</param>
    public (Tensor<T> tokens, Tensor<T> mask) EncodeTokens(string text)
    {
        var (ids, valid) = Tokenize(text);
        int l = ids.Length;
        var input = new int[1, l];
        var keys = new bool[1, l];
        var maskValues = new T[l];
        for (int i = 0; i < l; i++)
        {
            input[0, i] = ids[i];
            keys[0, i] = valid[i];
            maskValues[i] = valid[i] ? NumOps.One : NumOps.Zero;
        }
        Tensor<T> hidden;
        using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>())
            hidden = _network.Encode(input, attentionMask: BertNetwork<T>.KeyMask(keys));
        return (_engine.Reshape(hidden, new[] { l, _hidden }), new Tensor<T>(new[] { l }, new Vector<T>(maskValues)));
    }

    /// <summary>The average of the valid tokens' last hidden states <c>[Hidden]</c> (<c>agg_lang_feat</c>).</summary>
    /// <param name="text">The text.</param>
    public Tensor<T> EncodeText(string text)
    {
        var (tokens, mask) = EncodeTokens(text);
        int l = tokens.Shape[0];
        double count = mask.Cast<double>().ToArray().Sum();
        var weighted = _engine.TensorMultiply(tokens, _engine.TensorBroadcastTo(_engine.Reshape(mask, new[] { l, 1 }), new[] { l, _hidden }));
        return _engine.TensorMultiplyScalar(_engine.ReduceSum(weighted, new[] { 0 }, false), NumOps.FromDouble(1.0 / count));
    }

    /// <inheritdoc />
    public Tensor<T>[] EncodeTexts(string[] texts)
    {
        if (texts is null) throw new ArgumentNullException(nameof(texts));
        return texts.Select(EncodeText).ToArray();
    }

    /// <summary>How many word pieces <paramref name="text"/> has, without special tokens or padding.</summary>
    internal int ContentTokenCount(string text)
    {
        if (text is null) throw new ArgumentNullException(nameof(text));
        return _tokenizer.Encode(text, new EncodingOptions { AddSpecialTokens = false }).TokenIds.Count;
    }

    /// <summary>The padded token ids and which of them are valid.</summary>
    internal (int[] Ids, bool[] Valid) Tokenize(string text)
    {
        if (text is null) throw new ArgumentNullException(nameof(text));
        var encoded = _tokenizer.Encode(text, new EncodingOptions
        {
            AddSpecialTokens = true, MaxLength = _maxLength, Truncation = true, Padding = true, PaddingSide = "right",
        });
        if (encoded.TokenIds.Count != _maxLength || encoded.AttentionMask.Count != _maxLength)
            throw new InvalidOperationException($"The tokenizer returned {encoded.TokenIds.Count} tokens; {_maxLength} were asked for.");
        return (encoded.TokenIds.ToArray(), encoded.AttentionMask.Select(m => m != 0).ToArray());
    }

    private static ITokenizer LoadTokenizer(string? path)
    {
        if (path is null) return WordPieceTokenizer.BertBaseUncased();
        if (Directory.Exists(path)) return HuggingFaceTokenizerLoader.LoadFromDirectory(path);
        // A WordPiece vocab.txt: one token per line, its id the line number.
        var ids = new Dictionary<string, int>(StringComparer.Ordinal);
        foreach (var line in File.ReadAllLines(path))
            if (!ids.ContainsKey(line)) ids[line] = ids.Count;
        return new WordPieceTokenizer(new AiDotNet.Tokenization.Vocabulary.Vocabulary(ids, "[UNK]"), SpecialTokens.Bert());
    }
}
