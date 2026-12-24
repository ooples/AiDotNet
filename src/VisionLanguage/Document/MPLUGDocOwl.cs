using AiDotNet.Attributes;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.ModelLoading;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Generation;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tokenization;
using AiDotNet.Tokenization.Interfaces;
using AiDotNet.Onnx;
using AiDotNet.Optimizers;
using AiDotNet.VisionLanguage.Interfaces;

namespace AiDotNet.VisionLanguage.Document;

/// <summary>
/// mPLUG-DocOwl: modular MLLM for document understanding with visual abstractor.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// mPLUG-DocOwl (Alibaba, 2023) is a modularized multimodal large language model for document
/// understanding. It uses a visual abstractor module to compress high-resolution document image
/// features into a compact set of visual tokens, bridging the ViT encoder and LLM decoder
/// for efficient document VQA, information extraction, and document classification.
/// </para>
/// <para>
/// Native prediction produces one row of next-token logits per image. Supervised training
/// defaults to cross-entropy on the first answer token, using one target distribution per image.
/// The document methods return the scores for each generated token. Configure the tokenizer paired
/// with the weights for text questions and answers. Random initial weights need training before use.
/// A custom architecture continues to run its own feature layers. An ONNX graph receives only the image.
/// </para>
/// <para>Reference: <see href="https://arxiv.org/abs/2307.02499">Ye et al., mPLUG-DocOwl (2023)</see>.</para>
/// </remarks>
/// <example>
/// <code>
/// // The directory contains a single-grid mPLUG-Owl checkpoint with config.json,
/// // model.safetensors (or indexed shards), and its matching LLaMA tokenizer.
/// var reader = new AiModelBuilder&lt;float, Tensor&lt;float&gt;, Tensor&lt;float&gt;&gt;()
///     .ConfigureModel(AiDotNet.ModelLoading.Pretrained.PretrainedSource.Safetensors(directory))
///     .BuildForInference();
/// string title = reader.AnswerQuestion(page, "What is the title?");
/// </code>
/// </example>
[ModelDomain(ModelDomain.Vision)]
[ModelDomain(ModelDomain.Language)]
[ModelCategory(ModelCategory.Transformer)]
[ModelCategory(ModelCategory.FoundationModel)]
[ModelTask(ModelTask.Classification)]
[ModelTask(ModelTask.FeatureExtraction)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper(
    "mPLUG-DocOwl: Modularized Multimodal Large Language Model for Document Understanding",
    "https://arxiv.org/abs/2307.02499",
    Year = 2023,
    Authors = "Ye et al."
)]
public partial class MPLUGDocOwl<T> : VisionLanguageModelBase<T>, IDocumentUnderstandingModel<T>, IVisualQuestionAnswerer<T>
{
    private readonly MPLUGDocOwlOptions _options;

    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _optimizer;
    private readonly bool _useNativeMode;
    private bool _disposed;
    private int _encoderLayerEnd;
    private DocOwlNetwork<T>? _network;
    private ITokenizer? _savedTokenizer;

    // A UReaderOptions passed to plain DocOwl must not change its checkpoint layout.
    private MPLUGDocOwlOptions Snapshot(MPLUGDocOwlOptions? options) =>
        this is UReader<T> && options is UReaderOptions reader
            ? new UReaderOptions(reader)
            : new MPLUGDocOwlOptions(options ?? new MPLUGDocOwlOptions());

    /// <summary>Uses a single-input ONNX graph. Generation expects [batch, tokens, vocabulary] logits.</summary>
    public MPLUGDocOwl(
        NeuralNetworkArchitecture<T> architecture,
        string modelPath,
        MPLUGDocOwlOptions? options = null
    )
        : base(architecture)
    {
        _options = Snapshot(options);
        Options = _options;
        _useNativeMode = false;
        _ = _options.AnswerLength;
        base.ImageSize = _options.ImageSize;
        base.ImageChannels = 3;
        base.EmbeddingDim = _options.DecoderDim;
        if (string.IsNullOrWhiteSpace(modelPath))
            throw new ArgumentException("Model path cannot be null or empty.", nameof(modelPath));
        if (!File.Exists(modelPath))
            throw new FileNotFoundException($"ONNX model not found: {modelPath}", modelPath);
        _options.ModelPath = modelPath;
        OnnxModel = new OnnxModel<T>(modelPath, _options.OnnxOptions);
        InitializeLayers();
    }

    /// <summary>Builds the native network or uses explicitly supplied feature layers.</summary>
    public MPLUGDocOwl(
        NeuralNetworkArchitecture<T> architecture,
        MPLUGDocOwlOptions? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null
    )
        : this(architecture, options, optimizer, null) { }

    internal MPLUGDocOwl(NeuralNetworkArchitecture<T> architecture, MPLUGDocOwlOptions? options,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer, TorchTensorSource? weights)
        : base(architecture, architecture?.Layers is { Count: > 0 }
            ? null : new LossFunctions.CrossEntropyWithLogitsLoss<T>(classAxis: 1))
    {
        _options = Snapshot(options);
        Options = _options;
        _useNativeMode = true;
        if (Architecture.Layers is { Count: > 0 }) PromptVocabularySize = _options.VocabSize;
        _optimizer = optimizer ?? new AdamWOptimizer<T, Tensor<T>, Tensor<T>>(this,
            new AdamWOptimizerOptions<T, Tensor<T>, Tensor<T>>
            {
                InitialLearningRate = _options.LearningRate,
                WeightDecay = _options.WeightDecay,
            });
        base.ImageSize = _options.ImageSize;
        base.ImageChannels = 3;
        base.EmbeddingDim = _options.DecoderDim;
        InitializeNative(weights);
    }

    /// <inheritdoc />
    protected internal override IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? TrainingOptimizer => _optimizer;

    /// <inheritdoc />
    public int EmbeddingDimension => _options.DecoderDim;
    int IVisualEncoder<T>.ImageSize => _options.ImageSize;
    int IVisualEncoder<T>.ImageChannels => 3;
    /// <inheritdoc />
    public int MaxGenerationLength => _options.AnswerLength;
    /// <inheritdoc />
    public int DecoderEmbeddingDim => _options.DecoderDim;
    /// <inheritdoc />
    public bool IsOcrFree => _options.IsOcrFree;

    /// <inheritdoc />
    public Tensor<T> EncodeImage(Tensor<T> image)
    {
        ThrowIfDisposed();
        if (_network is not null)
        {
            SetTrainingMode(false);
            using var noGrad = new NoGradScope<T>();
            return _network.Encode(image);
        }
        var p = PreprocessImage(image);
        if (IsOnnxMode && OnnxModel is not null)
            return L2Normalize(OnnxModel.Run(p));
        for (int i = 0; i < _encoderLayerEnd; i++) p = Layers[i].Forward(p);
        return L2Normalize(p);
    }

    /// <summary>
    /// Greedy token scores [1, generated tokens, vocabulary], ending with the EOS row when one is selected.
    /// In ONNX mode the image-only graph supplies the sequence. A prompt requires the native decoder and tokenizer.
    /// </summary>
    public Tensor<T> GenerateFromImage(Tensor<T> image, string? prompt = null)
    {
        ThrowIfDisposed();
        if (IsOnnxMode) return LimitGraphSequence(RunAnswerGraph(image, prompt));
        var decoder = RequireNetwork().Decoder;
        SetTrainingMode(false);
        using var noGrad = new NoGradScope<T>();
        var request = Prompt(new[] { image }, string.IsNullOrEmpty(prompt) ? null : prompt);
        var input = request.Embed(decoder, Engine);
        var cache = new LlamaCache<T>();
        int end = EndToken();
        int limit = Math.Min(MaxGenerationLength, _options.MaxSequenceLength - request.Length);
        var rows = new List<Tensor<T>>();
        for (int step = 0; step < limit; step++)
        {
            var logits = decoder.Forward(input, attentionMask: null, positionIds: null, cache: cache, lastLogitsOnly: true).Logits
                ?? throw new InvalidOperationException("The mPLUG-DocOwl language model has no output head.");
            rows.Add(logits);
            if (step + 1 == limit) break;
            int token = Engine.TensorArgMax(logits, 2).ToArray().Single();
            if (token == end) break;
            input = decoder.Embed(new[,] { { token } });
        }
        return rows.Count == 1 ? rows[0] : Engine.TensorConcatenate(rows.ToArray(), 1);
    }

    /// <inheritdoc />
    public Tensor<T> ExtractText(Tensor<T> documentImage) => GenerateFromImage(documentImage);

    /// <inheritdoc />
    public Tensor<T> AnswerDocumentQuestion(Tensor<T> documentImage, string question)
    {
        if (string.IsNullOrWhiteSpace(question)) throw new ArgumentException("A question is required.", nameof(question));
        return GenerateFromImage(documentImage, question);
    }

    // The authors' LlamaForCausalLM emits logits [batch, sequence, vocabulary]. An embedding
    // or an axis of vocabulary scores must never be shortened to satisfy a token budget.
    private Tensor<T> LimitGraphSequence(Tensor<T> scores)
    {
        if (scores.Rank != 3 || scores.Length == 0 || scores.Shape[2] != _options.VocabSize)
            throw new NotSupportedException($"mPLUG-DocOwl generation needs logits [batch, sequence, {_options.VocabSize}]. " +
                "Use Predict for the unmodified output of an embedding graph.");
        return scores.Shape[1] <= MaxGenerationLength
            ? scores
            : Engine.TensorNarrow(scores, 1, 0, MaxGenerationLength);
    }

    private const string ReadPage = "Read the text in the document.";
    private ITokenizer? Tokenizer => _options.Tokenizer ?? _savedTokenizer;
    internal void AttachTokenizer(ITokenizer tokenizer)
    {
        if (tokenizer.VocabularySize > _options.VocabSize || Special(tokenizer, tokenizer.SpecialTokens.BosToken) != 1 ||
            Special(tokenizer, tokenizer.SpecialTokens.EosToken) != 2)
            throw new ArgumentException("mPLUG-Owl requires a matching LLaMA vocabulary with BOS 1 and EOS 2.", nameof(tokenizer));
        _options.Tokenizer = tokenizer;
    }

    private int EndToken() => Tokenizer is { } tokenizer ? Special(tokenizer, tokenizer.SpecialTokens.EosToken) : 2;

    private int Special(ITokenizer tokenizer, string token)
    {
        if (string.IsNullOrEmpty(token) || !tokenizer.Vocabulary.ContainsToken(token))
            throw new InvalidOperationException($"mPLUG-DocOwl needs its tokenizer's special token '{token}'.");
        int id = tokenizer.Vocabulary.GetTokenId(token);
        if (id < 0 || id >= _options.VocabSize)
            throw new InvalidOperationException($"The token '{token}' has id {id}, outside the model vocabulary.");
        return id;
    }

    // The single-image question template follows X-PLUG/mPLUG-DocOwl f91a768,
    // UReader/pipeline/evaluation.py. Adjacent text pieces are tokenized together.
    // With token labels alone the native path takes a LLaMA BOS and the visual prefix.
    // A caller-provided question must never be silently discarded in that mode.
    private VisualPrompt<T> Prompt(IReadOnlyList<Tensor<T>> images, string? question)
    {
        if (images is null) throw new ArgumentNullException(nameof(images));
        if (images.Count == 0 || images.Count > _options.MaxPages)
            throw new ArgumentException($"Expected one or more pages within MaxPages ({_options.MaxPages}).", nameof(images));
        var tokenizer = Tokenizer;
        if (tokenizer is null && !string.IsNullOrEmpty(question))
            throw new InvalidOperationException("Set MPLUGDocOwlOptions.Tokenizer to supply a question in text.");
        if (tokenizer is not null && tokenizer.VocabularySize > _options.VocabSize)
            throw new InvalidOperationException("The tokenizer has more tokens than the language model's vocabulary.");
        var prompt = new VisualPrompt<T>(tokenizer, _options.DecoderDim);
        prompt.Ids(new[] { tokenizer is null ? 1 : Special(tokenizer, tokenizer.SpecialTokens.BosToken) });
        foreach (var image in images) prompt.Text("Human: ").Features(RequireNetwork().Encode(image)).Text("\n");
        prompt.Text($"Human: {question ?? ReadPage}\nAI: ");
        if (prompt.Length >= _options.MaxSequenceLength)
            throw new ArgumentException($"The prompt fills MaxSequenceLength ({_options.MaxSequenceLength}), leaving no room for an answer.");
        return prompt;
    }

    string IVisualQuestionAnswerer<T>.Answer(IReadOnlyList<Tensor<T>> images, string question, TextGenerationOptions? options)
    {
        var (answers, decoding, tokenizer) = Generate(images, question, 1, options, reportsTokens: false);
        return GeneratedTextBuilder.Text(answers[0], tokenizer, decoding.StopSequences, trim: true);
    }

    IReadOnlyList<GeneratedText> IVisualQuestionAnswerer<T>.AnswerAlternatives(
        IReadOnlyList<Tensor<T>> images, string question, int count, TextGenerationOptions? options)
    {
        var (answers, decoding, tokenizer) = Generate(images, question, count, options, reportsTokens: true);
        return answers.Select(a => GeneratedTextBuilder.Build(a, tokenizer, decoding.StopSequences, trim: true)).ToArray();
    }

    private (IReadOnlyList<GeneratedSequence> Answers, TextDecoding Decoding, ITokenizer Tokenizer) Generate(
        IReadOnlyList<Tensor<T>> images, string question, int count, TextGenerationOptions? options, bool reportsTokens)
    {
        ThrowIfDisposed();
        if (string.IsNullOrWhiteSpace(question)) throw new ArgumentException("A question is required.", nameof(question));
        var decoder = RequireNetwork().Decoder;
        SetTrainingMode(false);
        using var noGrad = new NoGradScope<T>();
        var prompt = Prompt(images, question);
        var tokenizer = Tokenizer ?? throw new InvalidOperationException("Set MPLUGDocOwlOptions.Tokenizer to answer in text.");
        int[] ends = { EndToken() };
        var settings = TextDecoding.Resolve(options, new TextGenerationOptions { MaxNewTokens = MaxGenerationLength, Sample = false },
            ends, count, _options.MaxSequenceLength - prompt.Length, reportsTokens);
        var state = new LlamaDecodingState<T>(decoder, Engine, prompt.Embed(decoder, Engine));
        // The authors generate from inputs_embeds, so repetition checks see the continuation only.
        var generator = new TextGenerator(state, settings, Array.Empty<int>(), ends,
            ids => tokenizer.Decode(ids.ToList(), skipSpecialTokens: true), TextGenerator.RandomFor(settings.Seed), default);
        return (generator.Generate(count, answer => GeneratedTextBuilder.Text(answer, tokenizer, settings.StopSequences, trim: true)),
            settings, tokenizer);
    }

    internal DocOwlNetwork<T> RequireNetwork() => _network ?? throw new NotSupportedException(
        "mPLUG-DocOwl text decoding needs the native model. ONNX and custom feature stacks have no native language decoder.");

    /// <inheritdoc />
    protected override void InitializeLayers() => InitializeNative(null);

    private void InitializeNative(TorchTensorSource? weights)
    {
        if (!_useNativeMode || _network is not null || Layers.Count > 0) return;
        if (Architecture.Layers is { Count: > 0 })
        {
            Layers.AddRange(Architecture.Layers);
            _encoderLayerEnd = Layers.Count / 2;
            return;
        }
        _options.ValidateNative();
        var layers = new List<LayerBase<T>>();
        var network = new DocOwlNetwork<T>(Engine, layers, _options);
        if (weights is null) network.Initialize(Tensors.Helpers.RandomHelper.CreateSeededRandom(_options.Seed ?? 42));
        else network.LoadWeights(weights);
        _network = network;
        Layers.AddRange(layers);
    }

    /// <inheritdoc />
    public override Dictionary<string, Tensor<T>> GetNamedLayerActivations(Tensor<T> input) =>
        _network is null ? base.GetNamedLayerActivations(input) : ObservedLayerActivations(input);

    /// <inheritdoc />
    protected override void ResolveLazyLayerShapes()
    {
        // Registered attention branches do not form a sequential network.
        if (_network is null) base.ResolveLazyLayerShapes();
    }

    /// <inheritdoc />
    protected override bool SupportsFusedCompiledTraining => _network is null && base.SupportsFusedCompiledTraining;

    /// <inheritdoc />
    public override void SetTrainingMode(bool isTraining)
    {
        base.SetTrainingMode(isTraining);
        if (_network is not null) _network.Decoder.Training = isTraining;
    }

    /// <inheritdoc />
    public override Tensor<T> ForwardForTraining(Tensor<T> input) =>
        _network is null ? base.ForwardForTraining(input) : FirstTokenScores(input);

    private Tensor<T> FirstTokenScores(Tensor<T> input)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (input.Rank is not (3 or 4) || input.Length == 0)
            throw new ArgumentException("Expected [3, height, width] or [batch, 3, height, width].", nameof(input));
        var decoder = RequireNetwork().Decoder;
        int count = input.Rank == 3 ? 1 : input.Shape[0];
        var scores = new Tensor<T>[count];
        for (int i = 0; i < count; i++)
        {
            var image = input.Rank == 3 ? input : Engine.Reshape(
                Engine.TensorNarrow(input, 0, i, 1), new[] { input.Shape[1], input.Shape[2], input.Shape[3] });
            var prompt = Prompt(new[] { image }, null);
            var logits = decoder.Forward(prompt.Embed(decoder, Engine), attentionMask: null, positionIds: null,
                cache: null, lastLogitsOnly: true).Logits ?? throw new InvalidOperationException("The language model has no output head.");
            scores[i] = Engine.Reshape(logits, new[] { 1, _options.VocabSize });
        }
        return count == 1 ? scores[0] : Engine.TensorConcatenate(scores, 0);
    }

    /// <inheritdoc />
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        ThrowIfDisposed();
        if (IsOnnxMode && OnnxModel is not null) return OnnxModel.Run(input);
        if (_network is not null)
        {
            SetTrainingMode(false);
            return FirstTokenScores(input);
        }
        var c = input;
        foreach (var layer in Layers) c = layer.Forward(c);
        return c;
    }

    /// <inheritdoc />
    protected override void SerializeNetworkSpecificData(BinaryWriter writer)
    {
        base.SerializeNetworkSpecificData(writer);
        if (_network is null) return;
        var state = Tokenizer is { } tokenizer ? TokenizerState.Record(tokenizer).ToBytes() : Array.Empty<byte>();
        writer.Write(state.Length);
        writer.Write(state);
    }

    /// <inheritdoc />
    protected override void DeserializeNetworkSpecificData(BinaryReader reader)
    {
        base.DeserializeNetworkSpecificData(reader);
        if (_network is null) return;
        int count = reader.ReadInt32();
        if (count < 0 || count > reader.BaseStream.Length - reader.BaseStream.Position) throw new InvalidDataException("Invalid mPLUG-DocOwl tokenizer size.");
        var bytes = reader.ReadBytes(count);
        if (bytes.Length != count) throw new InvalidDataException("The saved mPLUG-DocOwl tokenizer is incomplete.");
        var saved = count == 0 ? null : TokenizerState.FromBytes(bytes);
        if (saved is { IsCustom: true } && _options.Tokenizer is null)
            throw new InvalidOperationException($"Supply the original {saved.CustomType} in MPLUGDocOwlOptions.Tokenizer.");
        _savedTokenizer = saved is { IsCustom: false } ? saved.ToTokenizer() : null;
    }

    /// <inheritdoc />
    public override void Deserialize(Stream source)
    {
        if (_network is not null && SavedNetworkHeader.Read(Architecture, source) is { } saved)
        {
            var first = Layers[0].GetType();
            if (saved.Layers != Layers.Count || saved.FirstType != DeserializationHelper.GetLayerTypeIdentity(
                    first.IsGenericType ? first.GetGenericTypeDefinition() : first))
                throw new NotSupportedException("This file uses different mPLUG-DocOwl options or a legacy document feature stack. " +
                    "A legacy stack has no visual abstractor or LLaMA head and cannot be used to generate text.");
        }
        base.Deserialize(source);
    }

    /// <inheritdoc />
    /// <remarks>In this mode the weights belong to the loaded graph. The base refuses the
    /// write on every parameter surface, so the guard is stated once here instead of being
    /// repeated -- and cannot be applied to one surface and forgotten on another.</remarks>
    protected override bool SupportsParameterMutation => _useNativeMode;
    /// <inheritdoc />
    protected override Tensor<T> PreprocessImage(Tensor<T> image) =>
        NormalizeImage(image, _options.ImageMean, _options.ImageStd);

    /// <inheritdoc />
    protected override Tensor<T> PostprocessOutput(Tensor<T> output) => output;

    /// <inheritdoc />
    public override ModelMetadata<T> GetModelMetadata()
    {
        var m = new ModelMetadata<T>
        {
            Name = _useNativeMode ? "mPLUG-DocOwl-Native" : "mPLUG-DocOwl-ONNX",
            Description =
                "mPLUG-DocOwl: modular MLLM for document understanding with visual abstractor.",
            FeatureCount = _options.DecoderDim,
            Complexity = _options.NumVisionLayers + _options.NumAbstractorLayers + _options.NumDecoderLayers,
        };
        m.AdditionalInfo["Architecture"] = "mPLUG-DocOwl";
        m.AdditionalInfo["OcrFree"] = _options.IsOcrFree.ToString();
        m.AdditionalInfo["MaxOutputTokens"] = MaxGenerationLength;
        m.AdditionalInfo["AbstractorDim"] = _options.AbstractorDim.ToString();
        return m;
    }

    private void ThrowIfDisposed()
    {
        if (_disposed)
            throw new ObjectDisposedException(GetType().FullName ?? nameof(MPLUGDocOwl<T>));
    }

    /// <inheritdoc />
    protected override void Dispose(bool disposing)
    {
        if (_disposed)
            return;
        _disposed = true;
        base.Dispose(disposing);
    }
}
