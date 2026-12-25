using AiDotNet.ModelLoading;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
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
    private readonly IEngine _constructionEngine;
    private IEngine _engine => AiDotNet.Engines.ModelEngineLease.Current?.Engine ?? _constructionEngine;
    private readonly ITokenizer _tokenizer;
    private readonly BertNetwork<T> _network;
    private readonly int _maxLength;
    private readonly int _hidden;

    /// <summary>Builds the encoder: loads the tokenizer and, when given, the checkpoint.</summary>
    /// <param name="options">The configuration; validated here.</param>
    /// <exception cref="ArgumentNullException"><paramref name="options"/> is null.</exception>
    /// <exception cref="InvalidDataException">The checkpoint lacks a BERT tensor or holds one of another shape.</exception>
    public BertTextEncoder(BertTextEncoderOptions options)
    {
        if (options is null) throw new ArgumentNullException(nameof(options));
        options.Validate();
        _constructionEngine = AiDotNetEngine.Current;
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
        // The layers draw from a sequence of their own, so building an encoder does not shift another model's seeds.
        var enclosing = LayerInitializationSeedScope.CaptureScope();
        LayerInitializationSeedScope.ResetForModelConstruction(0);
        try
        {
            _network = new BertNetwork<T>(_constructionEngine, new List<LayerBase<T>>(), configuration) { Training = false };
            Initialize(_network, options.WeightsPath);
        }
        finally
        {
            LayerInitializationSeedScope.RestoreScope(enclosing);
        }
    }

    /// <summary>
    /// A trainable copy of the encoder's BERT, its layers added to <paramref name="layers"/>, holding copies of
    /// this encoder's loaded weights (the checkpoint is not read again): a model that fine-tunes BERT (UNINEXT's
    /// <c>FREEZE_TEXT_ENCODER = False</c>) owns its copy, so training it leaves this encoder unchanged.
    /// </summary>
    internal BertNetwork<T> CreateNetwork(IEngine engine, List<LayerBase<T>> layers)
    {
        var copy = new BertNetwork<T>(engine, layers, _network.Configuration);
        copy.CopyWeightsFrom(_network);
        return copy;
    }

    /// <summary>Loads the checkpoint into <paramref name="network"/>, or draws BERT's initialization from seed 0.</summary>
    private static void Initialize(BertNetwork<T> network, string? weightsPath)
    {
        if (weightsPath is null)
        {
            network.InitializeLikeReference(AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(0));
            return;
        }

        using var file = Directory.Exists(weightsPath)
            ? TorchCheckpointFile.OpenDirectory(weightsPath, strictAxes: true)
            : TorchCheckpointFile.Open(weightsPath, strictAxes: true);
        const string embeddings = "embeddings.word_embeddings.weight";
        string prefix = file.Contains(embeddings) ? string.Empty
            : file.Contains("bert." + embeddings) ? "bert."
            : throw new InvalidDataException(
                $"The checkpoint {weightsPath} has no '{embeddings}' (nor 'bert.{embeddings}'): it is not a BERT checkpoint.");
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

/// <summary>
/// Configuration of <see cref="BertTextEncoder{T}"/>: where its tokenizer and weights come from and the encoder's shape.
/// The defaults are BERT-base (uncased) as UNINEXT uses it (<c>LANG_DIM</c> 768, 12 layers and heads,
/// <c>MAX_QUERY_LEN</c> 256).
/// </summary>
/// <remarks>
/// <para>
/// Nothing is downloaded. <see cref="TokenizerPath"/> and <see cref="WeightsPath"/> name local files; when
/// <see cref="TokenizerPath"/> is null the library's bundled bert-base-uncased vocabulary is used, and when
/// <see cref="WeightsPath"/> is null the encoder is <b>randomly initialized</b> (BERT's N(0, 0.02²) initialization from a
/// fixed seed): its features then carry no language knowledge until the weights are loaded.
/// </para>
/// <para>
/// <b>For Beginners:</b> Point <see cref="WeightsPath"/> at a downloaded <c>bert-base-uncased</c> checkpoint
/// (<c>model.safetensors</c> or <c>pytorch_model.bin</c>) to get real BERT features.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// using AiDotNet.VisionLanguage.Encoders;
///
/// var options = new BertTextEncoderOptions { MaxLength = 64 };
/// options.Validate();
/// var encoder = new BertTextEncoder&lt;float&gt;(options);
/// var embedding = encoder.EncodeText("a dog on the grass");
/// </code>
/// </example>
public class BertTextEncoderOptions
{
    /// <summary>
    /// The tokenizer: a Hugging Face tokenizer directory (<c>tokenizer.json</c> or <c>vocab.txt</c> inside) or a
    /// WordPiece <c>vocab.txt</c> file (uncased: lowercased, accents stripped); null uses the bundled bert-base-uncased
    /// vocabulary.
    /// </summary>
    public string? TokenizerPath { get; set; }

    /// <summary>
    /// A Hugging Face <c>BertModel</c> checkpoint (a <c>.safetensors</c> or PyTorch file, or a directory of safetensors
    /// shards); names may carry the <c>bert.</c> prefix of task checkpoints. A missing tensor or a shape that does not
    /// match <see cref="Hidden"/>, <see cref="Layers"/> and the tokenizer's vocabulary throws. Null leaves the encoder
    /// randomly initialized.
    /// </summary>
    public string? WeightsPath { get; set; }

    /// <summary>The hidden width (768 for BERT-base); the feed-forward width is four times it.</summary>
    public int Hidden { get; set; } = 768;

    /// <summary>The number of Transformer layers (12 for BERT-base).</summary>
    public int Layers { get; set; } = 12;

    /// <summary>The number of attention heads (12 for BERT-base); it must divide <see cref="Hidden"/>.</summary>
    public int Heads { get; set; } = 12;

    /// <summary>
    /// The token length every text is padded or truncated to, special tokens included (UNINEXT's <c>MAX_QUERY_LEN</c>,
    /// 256); at most BERT's 512 positions.
    /// </summary>
    public int MaxLength { get; set; } = 256;

    /// <summary>Checks the options: positive sizes, heads dividing the width, a length in [2, 512] and existing paths.</summary>
    /// <exception cref="ArgumentOutOfRangeException">A size is out of range.</exception>
    /// <exception cref="ArgumentException">The heads do not divide the width.</exception>
    /// <exception cref="FileNotFoundException">A given path does not exist.</exception>
    public void Validate()
    {
        if (Hidden < 1) throw new ArgumentOutOfRangeException(nameof(Hidden), "The hidden width must be positive.");
        if (Layers < 1) throw new ArgumentOutOfRangeException(nameof(Layers), "BERT needs at least one layer.");
        if (Heads < 1) throw new ArgumentOutOfRangeException(nameof(Heads), "BERT needs at least one attention head.");
        if (Hidden % Heads != 0) throw new ArgumentException($"The {Heads} heads must divide the hidden width {Hidden}.", nameof(Heads));
        if (MaxLength < 2 || MaxLength > 512)
            throw new ArgumentOutOfRangeException(nameof(MaxLength), "The length holds [CLS] and [SEP] and at most BERT's 512 positions.");
        if (TokenizerPath is not null && !File.Exists(TokenizerPath) && !Directory.Exists(TokenizerPath))
            throw new FileNotFoundException($"The tokenizer {TokenizerPath} does not exist.", TokenizerPath);
        if (WeightsPath is not null && !File.Exists(WeightsPath) && !Directory.Exists(WeightsPath))
            throw new FileNotFoundException($"The BERT checkpoint {WeightsPath} does not exist.", WeightsPath);
    }
}
