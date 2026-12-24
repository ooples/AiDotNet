using AiDotNet.Agentic.Models;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LearningRateSchedulers;
using AiDotNet.ModelLoading.Pretrained;
using AiDotNet.Models;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Generation;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Onnx;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tokenization.Interfaces;
using AiDotNet.VisionLanguage.Interfaces;

namespace AiDotNet.VisionLanguage.Document;

/// <summary>
/// GOT-OCR2: 580M unified OCR model for text, tables, charts, equations, and music scores.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// GOT-OCR2 (StepFun, 2024) is a 580M unified end-to-end OCR model that handles diverse visual
/// text including plain text, tables, charts, mathematical equations, and music scores. A SAM ViTDet-B
/// encoder reads a 1024 px page. Two stride-2 convolutions reduce it to 256 image tokens, which fill the
/// image slots of a ChatML prompt for the Qwen-0.5B decoder. The decoder then generates the text directly,
/// with no separate detection or recognition stage.
/// </para>
/// <para><b>References:</b>
/// <list type="bullet"><item>Paper: "General OCR Theory: Towards OCR-2.0 via a Unified End-to-end Model" (StepFun, 2024)</item></list></para>
/// <para><b>For Beginners:</b> GOT-OCR2 is a unified OCR model that handles text, tables,
/// charts, equations, and music scores. Default values follow the original paper settings.</para>
/// </remarks>
/// <example>
/// <code>
/// var architecture = new NeuralNetworkArchitecture&lt;float&gt;(
///     inputType: InputType.ThreeDimensional,
///     taskType: NeuralNetworkTaskType.TextGeneration,
///     inputHeight: 1024, inputWidth: 1024, inputDepth: 3, outputSize: 151860);
///
/// var model = new GOTOCR2&lt;float&gt;(architecture, new GOTOCR2Options
/// {
///     Pretrained = PretrainedSource.HuggingFace("stepfun-ai/GOT-OCR-2.0-hf"),
/// });
/// var page = Tensor&lt;float&gt;.CreateRandom(3, 1400, 1000);   // red, green and blue from 0 to 1
/// string text = model.ReadText(page);
/// string table = model.ReadText(page, new OcrRequest { FormatOutput = true, Region = new double[] { 100, 200, 900, 700 } });
/// </code>
/// </example>
[ModelDomain(ModelDomain.Vision)]
[ModelDomain(ModelDomain.Language)]
[ModelCategory(ModelCategory.Transformer)]
[ModelTask(ModelTask.Generation)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper(
    "General OCR Theory: Towards OCR-2.0 via a Unified End-to-end Model",
    "https://arxiv.org/abs/2409.01704",
    Year = 2024,
    Authors = "Wei et al."
)]
[PaperOptimizer(OptimizerKind.AdamW, LearningRate = 1e-4, ReferenceBatchSize = 128,
                MinLearningRate = 0,
                Schedule = LearningRateSchedulerType.CosineAnnealing,
                Phase = TrainingPhase.PreTraining,
                Source = "Wei et al. 2024, Sec. 3.3: the AdamW optimizer with a cosine annealing "
                        + "scheduler and a start learning rate of 1e-4, at a global batch size of 128 "
                        + "over 3 epochs of pre-training.")]
public partial class GOTOCR2<T> : VisualChatModelBase<T>, IVisualEncoder<T>
{
    private readonly GOTOCR2Options _options;
    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _optimizer;
    private readonly bool _useNativeMode;
    private GotOcr2Network<T>? _network;

    /// <summary>Runs an exported ONNX graph. It predicts; it does not answer in text.</summary>
    /// <param name="architecture">The architecture.</param>
    /// <param name="modelPath">The path of the ONNX file.</param>
    /// <param name="options">The options; null for the defaults.</param>
    /// <param name="tokenizer">Overrides the tokenizer in <paramref name="options"/>. ONNX prediction consumes tensors.</param>
    public GOTOCR2(NeuralNetworkArchitecture<T> architecture, string modelPath, GOTOCR2Options? options = null,
        ITokenizer? tokenizer = null)
        : base(architecture)
    {
        if (string.IsNullOrWhiteSpace(modelPath)) throw new ArgumentException("Model path cannot be null or empty.", nameof(modelPath));
        if (!File.Exists(modelPath)) throw new FileNotFoundException($"ONNX model not found: {modelPath}", modelPath);
        _options = new GOTOCR2Options(options ?? new GOTOCR2Options()) { ModelPath = modelPath };
        if (tokenizer is not null) _options.Tokenizer = tokenizer;
        Options = _options;
        _options.Validate();
        base.ImageSize = _options.ImageSize;
        base.EmbeddingDim = _options.DecoderDim;
        OnnxModel = new OnnxModel<T>(modelPath, _options.OnnxOptions);
    }

    /// <summary>Builds the network from its options, with the published weights when <see cref="GOTOCR2Options.Pretrained"/>
    /// names them.</summary>
    /// <param name="architecture">The architecture.</param>
    /// <param name="options">The options; null for the published model's sizes.</param>
    /// <param name="optimizer">The optimizer; null for the paper's AdamW with a cosine schedule.</param>
    /// <param name="tokenizer">Overrides the tokenizer in <paramref name="options"/> for this model only.</param>
    public GOTOCR2(NeuralNetworkArchitecture<T> architecture, GOTOCR2Options? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null, ITokenizer? tokenizer = null)
        : base(architecture)
    {
        _options = tokenizer is null
            ? options ?? new GOTOCR2Options()
            : new GOTOCR2Options(options ?? new GOTOCR2Options()) { Tokenizer = tokenizer };
        Options = _options;
        _options.Validate();
        _useNativeMode = true;
        base.ImageSize = _options.ImageSize;
        base.EmbeddingDim = _options.DecoderDim;
        // The paper's own rate and decay come from the declaration above; other values in the options replace them.
        var published = new GOTOCR2Options();
        _optimizer = optimizer
            ?? PaperOptimizerFactory.CreateFor<T, Tensor<T>, Tensor<T>>(this,
                learningRateOverride: _options.LearningRate == published.LearningRate ? null : _options.LearningRate,
                weightDecayOverride: _options.WeightDecay == published.WeightDecay ? null : _options.WeightDecay)
            ?? new AdamWOptimizer<T, Tensor<T>, Tensor<T>>(this);
        InitializeLayers();
    }

    /// <summary>The width of the image tokens.</summary>
    public int EmbeddingDimension => _options.DecoderDim;
    int IVisualEncoder<T>.ImageSize => _options.ImageSize;
    int IVisualEncoder<T>.ImageChannels => 3;

    /// <summary>The most tokens an answer has unless the caller sets another number.</summary>
    public int MaxGenerationLength => _options.AnswerLength;

    /// <summary>The tokens the decoder reads for one image: a quarter of the patches per side.</summary>
    public int ImageTokenCount => (_options.ImageSize / _options.PatchSize / 4) * (_options.ImageSize / _options.PatchSize / 4);

    internal GotOcr2Network<T> Network => _network ?? throw new NotSupportedException("GOT-OCR2 has no native network in ONNX mode.");

    /// <inheritdoc/>
    protected internal override IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? TrainingOptimizer => _optimizer;

    private protected override LlamaNetwork<T> Decoder => Network.Llm;
    private protected override ITokenizer? ConfiguredTokenizer => _options.Tokenizer;
    private protected override PretrainedSource? PretrainedSource => _options.Pretrained;
    private protected override int ContextLength => _options.MaxSequenceLength;
    private protected override string EndToken => "<|im_end|>";
    private protected override IReadOnlyCollection<int> EndTokenIds => new[] { TokenId(EndToken), TokenId("<|endoftext|>") };
    private protected override string ImageQuestion => new OcrRequest().Query(_options.FormatOutput, 1, 1, pages: false);

    private protected override TextGenerationOptions PublishedGeneration => new()
    {
        MaxNewTokens = MaxGenerationLength, Sample = false, NoRepeatNGramSize = 20,
    };

    // The authors' code allows repetition when it reads several pages or squares.
    private protected override TextGenerationOptions PublishedGenerationFor(int images) => images < 2
        ? PublishedGeneration
        : new TextGenerationOptions { MaxNewTokens = MaxGenerationLength, Sample = false };

    /// <summary>Reads the text in an image.</summary>
    /// <param name="image">An RGB image <c>[3, height, width]</c> of any size, with values from 0 to 1.</param>
    /// <param name="request">Which part to read and how to write it down; null for the plain text of the whole image.</param>
    /// <param name="options">Length, search and stop settings; null for the published ones.</param>
    public string ReadText(Tensor<T> image, OcrRequest? request = null, TextGenerationOptions? options = null)
    {
        RequireInput(image, nameof(image));
        request ??= new OcrRequest();
        string query = request.Query(_options.FormatOutput, image.Shape[1], image.Shape[2], pages: false);
        IReadOnlyList<Tensor<T>> images = request.CutIntoSquares
            ? Network.Cut(image, request.MinSquares, request.MaxSquares)
            : new[] { image };
        return AnswerImages(images, query, options, tiledImage: request.CutIntoSquares);
    }

    /// <summary>Reads several pages as one document, so that the text can go on from one page to the next.</summary>
    /// <param name="pages">The pages in order, RGB images <c>[3, height, width]</c> with values from 0 to 1.</param>
    /// <param name="request">How to write the text down; null for plain text.</param>
    /// <param name="options">Length, search and stop settings; null for the published ones.</param>
    public string ReadPages(IReadOnlyList<Tensor<T>> pages, OcrRequest? request = null, TextGenerationOptions? options = null)
    {
        if (pages is null) throw new ArgumentNullException(nameof(pages));
        if (pages.Count == 0) throw new ArgumentException("At least one page is required.", nameof(pages));
        CheckPageCount(pages.Count, nameof(pages));
        return Answer(pages, (request ?? new OcrRequest()).Query(_options.FormatOutput, 1, 1, pages: true), options);
    }

    /// <summary>The tokens <c>[tokens, width]</c> the decoder reads for an image.</summary>
    /// <param name="image">An RGB image <c>[3, height, width]</c> of any size, with values from 0 to 1.</param>
    public Tensor<T> EncodeImage(Tensor<T> image)
    {
        ThrowIfDisposed();
        if (IsOnnxMode && OnnxModel is not null) return OnnxModel.Run(PreprocessImage(image));
        RequireInput(image, nameof(image));
        SetTrainingMode(false);
        using var _ = new NoGradScope<T>();
        return Network.Encode(image);
    }

    private void CheckPageCount(long count, string parameter)
    {
        if (count > _options.MaxPages)
            throw new ArgumentException($"This request has {count} pages, exceeding MaxPages ({_options.MaxPages}).", parameter);
    }

    // The conversation of the authors' code: no line break after <|im_end|>, and all images of a message in one <img> block.
    private protected override void WritePrompt(VisualPrompt<T> prompt, IReadOnlyList<VisualChatTurn<T>> turns)
    {
        // Include earlier user messages in the same request. Check the whole document
        // before the first page is encoded, including calls via the question and chat APIs.
        if (_options.MaxPages != int.MaxValue)
            CheckPageCount(turns.Sum(turn => turn.IsTiledImage ? 1L : turn.Parts.LongCount(part => part.Image is not null)), nameof(turns));
        if (_options.SystemPrompt.Length > 0 && turns.All(turn => turn.Role != ChatRole.System)) Message("system", _options.SystemPrompt);
        foreach (var turn in turns)
        {
            if (turn.Role != ChatRole.User && turn.Images.Count > 0)
                throw new NotSupportedException("GOT-OCR2 reads images only in the user's messages.");
            switch (turn.Role)
            {
                case ChatRole.System:
                    Message("system", turn.Text);
                    break;
                case ChatRole.User:
                    prompt.Text("<|im_start|>user\n");
                    if (turn.Images.Count > 0)
                    {
                        prompt.Text("<img>");
                        foreach (var image in turn.Images) prompt.Features(Network.Encode(image), "<imgpad>");
                        prompt.Text("</img>\n");
                    }
                    prompt.Text((string.IsNullOrWhiteSpace(turn.Text) ? ImageQuestion : turn.Text) + "<|im_end|>");
                    break;
                case ChatRole.Assistant:
                    Message("assistant", turn.Text);
                    break;
                default:
                    throw new NotSupportedException($"GOT-OCR2 has no messages of role {turn.Role}.");
            }
        }
        prompt.Text("<|im_start|>assistant\n");
        void Message(string role, string text) => prompt.Text($"<|im_start|>{role}\n{text}<|im_end|>");
    }

    /// <inheritdoc/>
    protected override void InitializeLayers()
    {
        if (_options is null || !_useNativeMode || _network is not null) return;
        if (Architecture.Layers is { Count: > 0 })
            throw new NotSupportedException("GOT-OCR2 builds the published network from its options; custom layers are not supported.");
        var layers = new List<LayerBase<T>>();
        var network = new GotOcr2Network<T>(Engine, layers, _options);
        if (_options.Pretrained is { } source) Load(network, source);
        else network.Initialize(Tensors.Helpers.RandomHelper.CreateSeededRandom(_options.Seed ?? 42));
        _network = network;
        Layers.AddRange(layers);
    }

    private void Load(GotOcr2Network<T> network, PretrainedSource source)
    {
        var files = new PretrainedFiles(source);
        var config = files.ReadConfig();
        string? type = (string?)config["model_type"];
        if (type is not (null or "got_ocr2" or "GOT"))
            throw new NotSupportedException($"{source} is a '{type}' model, not GOT-OCR2 (got_ocr2).");
        // The authors' own file keeps the decoder's settings at the top and names no sizes of the encoder.
        string text = type == "GOT" ? string.Empty : "text_config.";
        RequireConfig(config, source,
            (text + "num_attention_heads", _options.DecoderHeads, nameof(GOTOCR2Options.DecoderHeads)),
            (text + "num_key_value_heads", _options.DecoderKeyValueHeads, nameof(GOTOCR2Options.DecoderKeyValueHeads)),
            (text + "num_hidden_layers", _options.NumDecoderLayers, nameof(GOTOCR2Options.NumDecoderLayers)),
            (text + "rope_theta", _options.RopeTheta, nameof(GOTOCR2Options.RopeTheta)),
            (text + "rope_parameters.rope_theta", _options.RopeTheta, nameof(GOTOCR2Options.RopeTheta)),
            (text + "rms_norm_eps", _options.RmsNormEpsilon, nameof(GOTOCR2Options.RmsNormEpsilon)),
            ("vision_config.num_attention_heads", _options.NumHeads, nameof(GOTOCR2Options.NumHeads)),
            ("vision_config.num_hidden_layers", _options.NumVisionLayers, nameof(GOTOCR2Options.NumVisionLayers)),
            ("vision_config.image_size", _options.ImageSize, nameof(GOTOCR2Options.ImageSize)),
            ("vision_config.window_size", _options.WindowSize, nameof(GOTOCR2Options.WindowSize)));
        if (config.SelectToken("vision_config.global_attn_indexes") is Newtonsoft.Json.Linq.JArray global
            && !global.Select(v => (int)v).SequenceEqual(Enumerable.Range(0, _options.NumVisionLayers).Where(i => (i + 1) % _options.GlobalAttentionEvery == 0)))
            throw new ArgumentException($"{source} attends globally in the blocks {string.Join(", ", global)}, which does not fit "
                + $"{nameof(GOTOCR2Options.GlobalAttentionEvery)} {_options.GlobalAttentionEvery}.");
        if ((bool?)(config["tie_word_embeddings"] ?? config.SelectToken(text + "tie_word_embeddings")) == false)
            throw new NotSupportedException($"{source} has an output layer of its own (tie_word_embeddings false); GOT-OCR2 scores tokens with its token table.");
        // The authors' file repeats the token table as lm_head.weight.
        using var opened = files.OpenWeights(PretrainedFiles.TransformersWeights, name => name != "lm_head.weight");
        network.LoadTorchWeights(opened.Weights);
        opened.RequireAllUsed();
    }

    /// <inheritdoc/>
    protected override bool SupportsParameterMutation => _useNativeMode;

    /// <summary>The image normalized with the options' mean and deviation, for an ONNX graph. The native network resizes and
    /// normalizes images itself.</summary>
    protected override Tensor<T> PreprocessImage(Tensor<T> image) => NormalizeImage(image, _options.ImageMean, _options.ImageStd);

    /// <inheritdoc/>
    protected override Tensor<T> PostprocessOutput(Tensor<T> output) => output;

    /// <inheritdoc/>
    public override ModelMetadata<T> GetModelMetadata()
    {
        var m = new ModelMetadata<T>
        {
            Name = _useNativeMode ? "GOT-OCR2-Native" : "GOT-OCR2-ONNX",
            Description = "GOT-OCR2: a SAM ViTDet encoder and a Qwen-0.5B decoder reading text, tables, charts, formulas and music.",
            FeatureCount = _options.DecoderDim,
            Complexity = _options.NumVisionLayers + _options.NumDecoderLayers,
        };
        m.AdditionalInfo["Architecture"] = "GOT-OCR2 (SAM ViTDet-B + Qwen)";
        m.AdditionalInfo["ImageTokens"] = ImageTokenCount.ToString(System.Globalization.CultureInfo.InvariantCulture);
        m.AdditionalInfo["FormatOutput"] = _options.FormatOutput.ToString();
        return m;
    }
}
