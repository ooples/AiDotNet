using AiDotNet.Agentic.Models;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Models;
using AiDotNet.ModelLoading.Pretrained;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Generation;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Onnx;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tokenization.Interfaces;
using AiDotNet.VisionLanguage.Generative;
using AiDotNet.VisionLanguage.Interfaces;

namespace AiDotNet.VisionLanguage.InstructionTuned;

/// <summary>
/// LLaVA-NeXT (LLaVA 1.6): answers questions about images, reading each in several high-resolution tiles.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// LLaVA-NeXT (Liu et al., 2024) gives CLIP's vision tower a small overview of the image and, beside it, the image cut into
/// tiles at the best fitting of several resolutions. A two-layer projector turns the features into tokens for the language
/// model, here Mistral-7B-Instruct-v0.2 as in <c>llava-hf/llava-v1.6-mistral-7b-hf</c>.
/// </para>
/// <para><b>References:</b>
/// <list type="bullet"><item>"LLaVA-NeXT: Improved reasoning, OCR, and world knowledge" (Liu et al., 2024),
/// https://llava-vl.github.io/blog/2024-01-30-llava-next/</item></list></para>
/// <para><b>For Beginners:</b> Show the model a picture and ask about it in plain words. Because it looks at the picture in
/// tiles, it can read small text and see details that a single shrunken copy would lose. Load the published weights with
/// <see cref="LLaVANeXTOptions.Pretrained"/>; without them the model knows nothing until it is trained.</para>
/// </remarks>
/// <example>
/// <code>
/// var architecture = new NeuralNetworkArchitecture&lt;float&gt;(
///     inputType: InputType.ThreeDimensional,
///     taskType: NeuralNetworkTaskType.TextGeneration,
///     inputHeight: 336, inputWidth: 336, inputDepth: 3, outputSize: 32064);
///
/// var model = new LLaVANeXT&lt;float&gt;(architecture, new LLaVANeXTOptions
/// {
///     Pretrained = PretrainedSource.HuggingFace("llava-hf/llava-v1.6-mistral-7b-hf"),
/// });
/// var image = Tensor&lt;float&gt;.CreateRandom(3, 480, 640);   // red, green and blue from 0 to 1
/// string answer = model.Answer(new[] { image }, "What is shown in this image?");
/// </code>
/// </example>
[ModelDomain(ModelDomain.Vision)]
[ModelDomain(ModelDomain.Language)]
[ModelCategory(ModelCategory.Transformer)]
[ModelTask(ModelTask.Generation)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper(
    "LLaVA-NeXT: Improved reasoning, OCR, and world knowledge",
    "https://llava-vl.github.io/blog/2024-01-30-llava-next/",
    Year = 2024,
    Authors = "Liu et al."
)]
public partial class LLaVANeXT<T> : VisualChatModelBase<T>, IVisualEncoder<T>
{
    private const string ImageToken = "<image>";

    private readonly LLaVANeXTOptions _options;
    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _optimizer;
    private readonly bool _useNativeMode;
    private LLaVANeXTNetwork<T>? _network;

    /// <summary>Runs an exported ONNX graph. It predicts; it does not answer in text.</summary>
    /// <param name="architecture">The architecture.</param>
    /// <param name="modelPath">The path of the ONNX file.</param>
    /// <param name="options">The options; null for the defaults.</param>
    public LLaVANeXT(NeuralNetworkArchitecture<T> architecture, string modelPath, LLaVANeXTOptions? options = null)
        : base(architecture)
    {
        if (string.IsNullOrWhiteSpace(modelPath)) throw new ArgumentException("Model path cannot be null or empty.", nameof(modelPath));
        if (!File.Exists(modelPath)) throw new FileNotFoundException($"ONNX model not found: {modelPath}", modelPath);
        _options = new LLaVANeXTOptions(options ?? new LLaVANeXTOptions()) { ModelPath = modelPath };
        Options = _options;
        base.ImageSize = _options.ImageSize;
        base.EmbeddingDim = _options.DecoderDim;
        OnnxModel = new OnnxModel<T>(modelPath, _options.OnnxOptions);
    }

    /// <summary>Builds the network from its options, with the published weights when
    /// <see cref="LLaVANeXTOptions.Pretrained"/> names them.</summary>
    /// <param name="architecture">The architecture.</param>
    /// <param name="options">The options; null for the published model's sizes.</param>
    /// <param name="optimizer">The optimizer; null for AdamW with the options' learning rate and weight decay.</param>
    public LLaVANeXT(NeuralNetworkArchitecture<T> architecture, LLaVANeXTOptions? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null)
        : base(architecture)
    {
        _options = options ?? new LLaVANeXTOptions();
        Options = _options;
        Validate(_options);
        _useNativeMode = true;
        base.ImageSize = _options.ImageSize;
        base.EmbeddingDim = _options.DecoderDim;
        _optimizer = optimizer ?? new AdamWOptimizer<T, Tensor<T>, Tensor<T>>(this, new AdamWOptimizerOptions<T, Tensor<T>, Tensor<T>>
        {
            InitialLearningRate = PaperOptimizerFactory.LearningRateFor(this, _options),
            WeightDecay = PaperOptimizerFactory.WeightDecayFor(this, _options),
        });
        InitializeLayers();
    }

    /// <summary>The width of the visual tokens.</summary>
    public int EmbeddingDimension => _options.DecoderDim;
    int IVisualEncoder<T>.ImageSize => _options.ImageSize;
    int IVisualEncoder<T>.ImageChannels => 3;

    /// <summary>The most tokens an answer has unless the caller sets another number.</summary>
    public int MaxGenerationLength => _options.MaxGenerationLength;

    /// <summary>The language model's name.</summary>
    public string LanguageModelName => _options.LanguageModelName;

    internal LLaVANeXTNetwork<T> Network => _network ?? throw new NotSupportedException("LLaVA-NeXT has no native network in ONNX mode.");

    /// <inheritdoc/>
    protected internal override IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? TrainingOptimizer => _optimizer;

    private protected override LlamaNetwork<T> Decoder => Network.Llm;
    private protected override ITokenizer? ConfiguredTokenizer => _options.Tokenizer;
    private protected override PretrainedSource? PretrainedSource => _options.Pretrained;
    private protected override int ContextLength => _options.MaxSequenceLength;
    private protected override TextGenerationOptions PublishedGeneration => new() { MaxNewTokens = _options.MaxGenerationLength, Sample = false };

    /// <summary>The visual tokens <c>[tokens, width]</c> the language model reads for an image.</summary>
    /// <param name="image">An RGB image <c>[3, height, width]</c> of any size, with values from 0 to 1.</param>
    public Tensor<T> EncodeImage(Tensor<T> image)
    {
        ThrowIfDisposed();
        if (image is null) throw new ArgumentNullException(nameof(image));
        if (IsOnnxMode && OnnxModel is not null) return OnnxModel.Run(PreprocessImage(image));
        if (image.Rank != 3 || image.Shape[0] != 3 || image.Length == 0)
            throw new ArgumentException($"An image must be RGB, [3, height, width]; got [{string.Join(", ", image.Shape.ToArray())}].", nameof(image));
        SetTrainingMode(false);
        using var _ = new NoGradScope<T>();
        return Network.Encode(image);
    }

    // The chat template of llava-v1.6-mistral-7b-hf: a turn's images come before its text.
    private protected override void WritePrompt(VisualPrompt<T> prompt, IReadOnlyList<VisualChatTurn<T>> turns)
    {
        prompt.Text("<s>");
        if (_options.SystemPrompt.Length > 0 && turns.All(turn => turn.Role != ChatRole.System)) System(_options.SystemPrompt);
        foreach (var turn in turns)
        {
            if (turn.Role != ChatRole.User && turn.Images.Count > 0)
                throw new NotSupportedException("LLaVA-NeXT reads images only in the user's messages.");
            switch (turn.Role)
            {
                case ChatRole.System:
                    System(turn.Text);
                    break;
                case ChatRole.User:
                    prompt.Text("[INST] ");
                    foreach (var image in turn.Images) prompt.Features(Network.Encode(image), ImageToken).Text("\n");
                    prompt.Text(turn.Text).Text(" [/INST]");
                    break;
                case ChatRole.Assistant:
                    prompt.Text(" " + turn.Text + "</s> ");
                    break;
                default:
                    throw new NotSupportedException($"LLaVA-NeXT has no messages of role {turn.Role}.");
            }
        }
        void System(string text) => prompt.Text("<<SYS>>\n" + text + "\n<</SYS>>\n\n");
    }

    /// <inheritdoc/>
    protected override void InitializeLayers()
    {
        if (_options is null || !_useNativeMode || _network is not null) return;
        if (Architecture.Layers is { Count: > 0 })
            throw new NotSupportedException("LLaVA-NeXT builds the published network from its options; custom layers are not supported.");
        var layers = new List<LayerBase<T>>();
        var network = new LLaVANeXTNetwork<T>(Engine, layers, _options);
        if (_options.Pretrained is { } source) Load(network, source);
        else network.Initialize(Tensors.Helpers.RandomHelper.CreateSeededRandom(_options.Seed ?? 42));
        _network = network;
        Layers.AddRange(layers);
    }

    private void Load(LLaVANeXTNetwork<T> network, PretrainedSource source)
    {
        var files = new PretrainedFiles(source);
        var config = files.ReadConfig();
        if ((string?)config["model_type"] is { } type && type != "llava_next")
            throw new NotSupportedException($"{source} is a '{type}' model, not LLaVA-NeXT (llava_next).");
        if ((string?)config.SelectToken("text_config.model_type") is { } language && language is not ("mistral" or "llama"))
            throw new NotSupportedException($"{source} has a '{language}' language model; LLaVA-NeXT loads Mistral and Llama ones.");
        RequireConfig(config, source,
            ("text_config.num_attention_heads", _options.DecoderNumHeads, nameof(LLaVANeXTOptions.DecoderNumHeads)),
            ("text_config.num_key_value_heads", _options.DecoderNumKeyValueHeads, nameof(LLaVANeXTOptions.DecoderNumKeyValueHeads)),
            ("text_config.num_hidden_layers", _options.NumDecoderLayers, nameof(LLaVANeXTOptions.NumDecoderLayers)),
            ("text_config.rope_theta", _options.RoPETheta, nameof(LLaVANeXTOptions.RoPETheta)),
            ("text_config.rms_norm_eps", 1e-5, "the model's epsilon"),
            ("vision_config.num_attention_heads", _options.VisionNumHeads, nameof(LLaVANeXTOptions.VisionNumHeads)),
            ("vision_config.num_hidden_layers", _options.NumVisionLayers, nameof(LLaVANeXTOptions.NumVisionLayers)),
            ("vision_config.image_size", _options.ImageSize, nameof(LLaVANeXTOptions.ImageSize)),
            ("vision_feature_layer", -2, "the vision layer this model reads"));
        using var opened = files.OpenWeights(PretrainedFiles.TransformersWeights, _ => true);
        network.LoadTorchWeights(opened.Weights);
        opened.RequireAllUsed();
    }

    private static void Validate(LLaVANeXTOptions options)
    {
        void Positive(double value, string name)
        {
            if (!(value > 0) || double.IsInfinity(value)) throw new ArgumentOutOfRangeException(name, value, $"{name} must be positive.");
        }
        Positive(options.ImageSize, nameof(options.ImageSize));
        Positive(options.PatchSize, nameof(options.PatchSize));
        Positive(options.VocabSize, nameof(options.VocabSize));
        Positive(options.ProjectionDim, nameof(options.ProjectionDim));
        Positive(options.MaxSequenceLength, nameof(options.MaxSequenceLength));
        Positive(options.MaxGenerationLength, nameof(options.MaxGenerationLength));
        Positive(options.MaxVisualTokens, nameof(options.MaxVisualTokens));
        Positive(options.RoPETheta, nameof(options.RoPETheta));
        // Null uses the paper's value.
        if (options.LearningRate is { } rate) Positive(rate, nameof(options.LearningRate));
        if (options.WeightDecay is { } decay && (!(decay >= 0) || double.IsInfinity(decay)))
            throw new ArgumentOutOfRangeException(nameof(options.WeightDecay), options.WeightDecay, "WeightDecay must not be negative.");
        if (!(options.DropoutRate >= 0 && options.DropoutRate < 1))
            throw new ArgumentOutOfRangeException(nameof(options.DropoutRate), options.DropoutRate, "DropoutRate must be at least 0 and below 1.");
        if (options.ImageSize % options.PatchSize != 0)
            throw new ArgumentException($"ImageSize ({options.ImageSize}) must be a multiple of PatchSize ({options.PatchSize}).", nameof(options));
        if (options.ImageGridPinpoints is not { Length: > 0 } || options.ImageGridPinpoints.Any(p => p is not { Length: 2 }
                || p[0] <= 0 || p[1] <= 0 || p[0] % options.ImageSize != 0 || p[1] % options.ImageSize != 0))
            throw new ArgumentException($"{nameof(options.ImageGridPinpoints)} must list heights and widths that are multiples of ImageSize "
                + $"({options.ImageSize}).", nameof(options));
        if (options.ImageMean is not { Length: 3 } || options.ImageStd is not { Length: 3 } || options.ImageStd.Any(v => !(v > 0)))
            throw new ArgumentException("ImageMean and ImageStd need three values, and ImageStd positive ones.", nameof(options));
        var defaults = new LLaVANeXTOptions();
        if (options.NumHeads != defaults.NumHeads)
            throw new ArgumentException($"NumHeads is not used by LLaVA-NeXT: set {nameof(options.VisionNumHeads)} and {nameof(options.DecoderNumHeads)}.", nameof(options));
        if (options.ArchitectureType != defaults.ArchitectureType || options.InstructionArchitectureType != defaults.InstructionArchitectureType)
            throw new ArgumentException("The architecture type of LLaVA-NeXT cannot be changed: it is a decoder behind an MLP projector.", nameof(options));
    }

    /// <inheritdoc/>
    protected override bool SupportsParameterMutation => _useNativeMode;

    /// <summary>The image normalized with the options' mean and deviation, for an ONNX graph. The native network tiles and
    /// normalizes images itself.</summary>
    protected override Tensor<T> PreprocessImage(Tensor<T> image) => NormalizeImage(image, _options.ImageMean, _options.ImageStd);

    /// <inheritdoc/>
    protected override Tensor<T> PostprocessOutput(Tensor<T> output) => output;

    /// <inheritdoc/>
    public override ModelMetadata<T> GetModelMetadata()
    {
        var m = new ModelMetadata<T>
        {
            Name = _useNativeMode ? "LLaVA-NeXT-Native" : "LLaVA-NeXT-ONNX",
            Description = "LLaVA-NeXT: Improved reasoning, OCR, and world knowledge (Liu et al., 2024)",
            FeatureCount = _options.DecoderDim,
            Complexity = _options.NumVisionLayers + _options.NumDecoderLayers,
        };
        m.AdditionalInfo["Architecture"] = "LLaVA-NeXT";
        m.AdditionalInfo["LanguageModel"] = _options.LanguageModelName;
        m.AdditionalInfo["ImageGridPinpoints"] = string.Join(", ", _options.ImageGridPinpoints.Select(p => $"{p[0]}x{p[1]}"));
        return m;
    }
}
