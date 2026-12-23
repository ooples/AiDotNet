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
/// Qwen2-VL: answers questions about images, reading each at close to its own size.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Qwen2-VL (Wang et al., 2024) reads images at any resolution: a vision transformer with rotary positions turns each into as
/// many tokens as its size asks for, and the Qwen2 language model places them by time, height and width (M-RoPE). The defaults
/// are <c>Qwen/Qwen2-VL-7B-Instruct</c>; the 2B model loads with its own sizes and
/// <see cref="Qwen2VLOptions.TieWordEmbeddings"/>.
/// </para>
/// <para><b>References:</b>
/// <list type="bullet"><item>"Qwen2-VL: Enhancing Vision-Language Model's Perception of the World at Any Resolution"
/// (Wang et al., 2024), https://arxiv.org/abs/2409.12191</item></list></para>
/// <para><b>For Beginners:</b> Show the model a picture and ask about it in plain words, in many languages. A large picture
/// becomes more tokens and a small one fewer, so no detail is lost to a fixed size. Load the published weights with
/// <see cref="Qwen2VLOptions.Pretrained"/>; without them the model knows nothing until it is trained.</para>
/// </remarks>
/// <example>
/// <code>
/// var architecture = new NeuralNetworkArchitecture&lt;float&gt;(
///     inputType: InputType.ThreeDimensional,
///     taskType: NeuralNetworkTaskType.TextGeneration,
///     inputHeight: 448, inputWidth: 448, inputDepth: 3, outputSize: 152064);
///
/// var model = new Qwen2VL&lt;float&gt;(architecture, new Qwen2VLOptions
/// {
///     Pretrained = PretrainedSource.HuggingFace("Qwen/Qwen2-VL-7B-Instruct"),
/// });
/// var image = Tensor&lt;float&gt;.CreateRandom(3, 480, 640);   // red, green and blue from 0 to 1
/// string answer = model.Answer(new[] { image }, "Describe this image.");
/// </code>
/// </example>
[ModelDomain(ModelDomain.Vision)]
[ModelDomain(ModelDomain.Language)]
[ModelCategory(ModelCategory.Transformer)]
[ModelCategory(ModelCategory.FoundationModel)]
[ModelTask(ModelTask.Generation)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper(
    "Qwen2-VL: Enhancing Vision-Language Model's Perception of the World at Any Resolution",
    "https://arxiv.org/abs/2409.12191",
    Year = 2024,
    Authors = "Wang et al."
)]
public partial class Qwen2VL<T> : VisualChatModelBase<T>, IVisualEncoder<T>
{

    private readonly Qwen2VLOptions _options;
    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _optimizer;
    private readonly bool _useNativeMode;
    private Qwen2VLNetwork<T>? _network;

    /// <summary>Runs an exported ONNX graph. It predicts; it does not answer in text.</summary>
    /// <param name="architecture">The architecture.</param>
    /// <param name="modelPath">The path of the ONNX file.</param>
    /// <param name="options">The options; null for the defaults.</param>
    public Qwen2VL(NeuralNetworkArchitecture<T> architecture, string modelPath, Qwen2VLOptions? options = null)
        : base(architecture)
    {
        if (string.IsNullOrWhiteSpace(modelPath)) throw new ArgumentException("Model path cannot be null or empty.", nameof(modelPath));
        if (!File.Exists(modelPath)) throw new FileNotFoundException($"ONNX model not found: {modelPath}", modelPath);
        _options = new Qwen2VLOptions(options ?? new Qwen2VLOptions()) { ModelPath = modelPath };
        Options = _options;
        base.ImageSize = _options.ImageSize;
        base.EmbeddingDim = _options.DecoderDim;
        OnnxModel = new OnnxModel<T>(modelPath, _options.OnnxOptions);
    }

    /// <summary>Builds the network from its options, with the published weights when
    /// <see cref="Qwen2VLOptions.Pretrained"/> names them.</summary>
    /// <param name="architecture">The architecture.</param>
    /// <param name="options">The options; null for the published model's sizes.</param>
    /// <param name="optimizer">The optimizer; null for AdamW with the options' learning rate and weight decay.</param>
    public Qwen2VL(NeuralNetworkArchitecture<T> architecture, Qwen2VLOptions? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null)
        : base(architecture)
    {
        _options = options ?? new Qwen2VLOptions();
        Options = _options;
        Validate(_options);
        _useNativeMode = true;
        base.ImageSize = _options.ImageSize;
        base.EmbeddingDim = _options.DecoderDim;
        _optimizer = optimizer ?? new AdamWOptimizer<T, Tensor<T>, Tensor<T>>(this, new AdamWOptimizerOptions<T, Tensor<T>, Tensor<T>>
        {
            InitialLearningRate = _options.LearningRate,
            WeightDecay = _options.WeightDecay,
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

    internal Qwen2VLNetwork<T> Network => _network ?? throw new NotSupportedException("Qwen2-VL has no native network in ONNX mode.");

    /// <inheritdoc/>
    protected internal override IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? TrainingOptimizer => _optimizer;

    private protected override LlamaNetwork<T> Decoder => Network.Llm;
    private protected override ITokenizer? ConfiguredTokenizer => _options.Tokenizer;
    private protected override PretrainedSource? PretrainedSource => _options.Pretrained;
    private protected override int ContextLength => _options.MaxSequenceLength;
    private protected override TextGenerationOptions PublishedGeneration => new()
    {
        MaxNewTokens = _options.MaxGenerationLength, Sample = true, Temperature = 0.01, TopK = 1, TopP = 0.001,
    };
    private protected override string EndToken => "<|im_end|>";
    private protected override IReadOnlyCollection<int> EndTokenIds => new[] { TokenId(EndToken), TokenId("<|endoftext|>") };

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
        return Network.Encode(image).Rows;
    }

    // The chat template of Qwen2-VL-7B-Instruct: a turn's images and texts in their order.
    private protected override void WritePrompt(VisualPrompt<T> prompt, IReadOnlyList<VisualChatTurn<T>> turns)
    {
        if (_options.SystemPrompt.Length > 0 && turns[0].Role != ChatRole.System)
            prompt.Text("<|im_start|>system\n" + _options.SystemPrompt + "<|im_end|>\n");
        foreach (var turn in turns)
        {
            prompt.Text("<|im_start|>" + turn.Role switch
            {
                ChatRole.System => "system",
                ChatRole.User => "user",
                ChatRole.Assistant => "assistant",
                _ => throw new NotSupportedException($"Qwen2-VL has no messages of role {turn.Role}."),
            } + "\n");
            if (turn.Role == ChatRole.Assistant && turn.Images.Count == 0)
            {
                prompt.Answer(turn.Text + "<|im_end|>").Text("\n");
                continue;
            }
            foreach (var part in turn.Parts)
            {
                if (part.Image is { } image)
                {
                    var (rows, grid) = Network.Encode(image);
                    prompt.Text("<|vision_start|>").Features(rows, "<|image_pad|>", grid).Text("<|vision_end|>");
                }
                else
                {
                    prompt.Text(part.Text ?? string.Empty);
                }
            }
            prompt.Text("<|im_end|>\n");
        }
        prompt.Text("<|im_start|>assistant\n");
    }

    /// <inheritdoc/>
    protected override void InitializeLayers()
    {
        if (_options is null || !_useNativeMode || _network is not null) return;
        if (Architecture.Layers is { Count: > 0 })
            throw new NotSupportedException("Qwen2-VL builds the published network from its options; custom layers are not supported.");
        var layers = new List<LayerBase<T>>();
        var network = new Qwen2VLNetwork<T>(Engine, layers, _options);
        if (_options.Pretrained is { } source) Load(network, source);
        else network.Initialize(Tensors.Helpers.RandomHelper.CreateSeededRandom(_options.Seed ?? 42));
        _network = network;
        Layers.AddRange(layers);
    }

    private void Load(Qwen2VLNetwork<T> network, PretrainedSource source)
    {
        var files = new PretrainedFiles(source);
        var config = files.ReadConfig();
        if ((string?)config["model_type"] is { } type && type != "qwen2_vl")
            throw new NotSupportedException($"{source} is a '{type}' model, not Qwen2-VL (qwen2_vl).");
        // The published files keep the language model's settings at the top; current classes write them under text_config.
        string text = config["text_config"] is Newtonsoft.Json.Linq.JObject ? "text_config." : string.Empty;
        var rope = (config.SelectToken(text + "rope_scaling") ?? config.SelectToken(text + "rope_parameters")) as Newtonsoft.Json.Linq.JObject;
        RequireConfig(config, source,
            (text + "num_attention_heads", _options.DecoderNumHeads, nameof(Qwen2VLOptions.DecoderNumHeads)),
            (text + "num_key_value_heads", _options.DecoderNumKeyValueHeads, nameof(Qwen2VLOptions.DecoderNumKeyValueHeads)),
            (text + "num_hidden_layers", _options.NumDecoderLayers, nameof(Qwen2VLOptions.NumDecoderLayers)),
            (text + "rope_theta", _options.RoPETheta, nameof(Qwen2VLOptions.RoPETheta)),
            (text + "rope_parameters.rope_theta", _options.RoPETheta, nameof(Qwen2VLOptions.RoPETheta)),
            (text + "rms_norm_eps", 1e-6, "the model's epsilon"),
            ("vision_config.num_heads", _options.VisionNumHeads, nameof(Qwen2VLOptions.VisionNumHeads)),
            ("vision_config.depth", _options.NumVisionLayers, nameof(Qwen2VLOptions.NumVisionLayers)),
            ("vision_config.patch_size", _options.PatchSize, nameof(Qwen2VLOptions.PatchSize)),
            ("vision_config.temporal_patch_size", _options.TemporalPatchSize, nameof(Qwen2VLOptions.TemporalPatchSize)),
            ("vision_config.spatial_merge_size", _options.SpatialMergeSize, nameof(Qwen2VLOptions.SpatialMergeSize)));
        if (rope?["mrope_section"] is Newtonsoft.Json.Linq.JArray sections && !sections.Select(v => (int)v).SequenceEqual(_options.RotarySections))
            throw new ArgumentException($"{source} has the rotary sections {string.Join(", ", sections)}, but "
                + $"{nameof(Qwen2VLOptions.RotarySections)} is {string.Join(", ", _options.RotarySections)}.");
        if ((bool?)(config["tie_word_embeddings"] ?? config.SelectToken(text + "tie_word_embeddings")) is { } tied && tied != _options.TieWordEmbeddings)
            throw new ArgumentException($"{source} has tie_word_embeddings {tied}, but {nameof(Qwen2VLOptions.TieWordEmbeddings)} is {_options.TieWordEmbeddings}.");
        using var opened = files.OpenWeights(PretrainedFiles.TransformersWeights, _ => true);
        network.LoadTorchWeights(opened.Weights);
        opened.RequireAllUsed();
    }

    private static void Validate(Qwen2VLOptions options)
    {
        void Positive(double value, string name)
        {
            if (!(value > 0) || double.IsInfinity(value)) throw new ArgumentOutOfRangeException(name, value, $"{name} must be positive.");
        }
        Positive(options.PatchSize, nameof(options.PatchSize));
        Positive(options.VocabSize, nameof(options.VocabSize));
        Positive(options.MaxSequenceLength, nameof(options.MaxSequenceLength));
        Positive(options.MaxGenerationLength, nameof(options.MaxGenerationLength));
        Positive(options.MaxVisualTokens, nameof(options.MaxVisualTokens));
        Positive(options.TemporalPatchSize, nameof(options.TemporalPatchSize));
        Positive(options.SpatialMergeSize, nameof(options.SpatialMergeSize));
        Positive(options.MinPixels, nameof(options.MinPixels));
        Positive(options.RoPETheta, nameof(options.RoPETheta));
        Positive(options.LearningRate, nameof(options.LearningRate));
        if (!(options.WeightDecay >= 0) || double.IsInfinity(options.WeightDecay))
            throw new ArgumentOutOfRangeException(nameof(options.WeightDecay), options.WeightDecay, "WeightDecay must not be negative.");
        if (!(options.DropoutRate >= 0 && options.DropoutRate < 1))
            throw new ArgumentOutOfRangeException(nameof(options.DropoutRate), options.DropoutRate, "DropoutRate must be at least 0 and below 1.");
        if (options.MaxPixels < options.MinPixels)
            throw new ArgumentException($"MaxPixels ({options.MaxPixels}) must be at least MinPixels ({options.MinPixels}).", nameof(options));
        if (options.VisionNumHeads <= 0 || options.VisionDim % (4 * options.VisionNumHeads) != 0)
            throw new ArgumentException($"VisionDim ({options.VisionDim}) must be a multiple of four times VisionNumHeads ({options.VisionNumHeads}).", nameof(options));
        if (options.RotarySections is not { Length: 3 })
            throw new ArgumentException("RotarySections needs three sizes: time, height and width.", nameof(options));
        if (options.ImageMean is not { Length: 3 } || options.ImageStd is not { Length: 3 } || options.ImageStd.Any(v => !(v > 0)))
            throw new ArgumentException("ImageMean and ImageStd need three values, and ImageStd positive ones.", nameof(options));
        var defaults = new Qwen2VLOptions();
        if (options.NumHeads != defaults.NumHeads)
            throw new ArgumentException($"NumHeads is not used by Qwen2-VL: set {nameof(options.VisionNumHeads)} and {nameof(options.DecoderNumHeads)}.", nameof(options));
        if (options.ImageSize != defaults.ImageSize)
            throw new ArgumentException($"ImageSize is not used by Qwen2-VL, which reads images at their own size: set {nameof(options.MinPixels)} and {nameof(options.MaxPixels)}.", nameof(options));
        if (options.ProjectionDim != defaults.ProjectionDim)
            throw new ArgumentException("ProjectionDim is not used by Qwen2-VL: its merger is VisionDim times the joined patches wide.", nameof(options));
        if (options.ArchitectureType != defaults.ArchitectureType || options.InstructionArchitectureType != defaults.InstructionArchitectureType)
            throw new ArgumentException("The architecture type of Qwen2-VL cannot be changed: it is a decoder behind an MLP merger.", nameof(options));
    }

    /// <inheritdoc/>
    protected override bool SupportsParameterMutation => _useNativeMode;

    /// <summary>The image normalized with the options' mean and deviation, for an ONNX graph. The native network cuts and
    /// normalizes images itself.</summary>
    protected override Tensor<T> PreprocessImage(Tensor<T> image) => NormalizeImage(image, _options.ImageMean, _options.ImageStd);

    /// <inheritdoc/>
    protected override Tensor<T> PostprocessOutput(Tensor<T> output) => output;

    /// <inheritdoc/>
    public override ModelMetadata<T> GetModelMetadata()
    {
        var m = new ModelMetadata<T>
        {
            Name = _useNativeMode ? "Qwen2-VL-Native" : "Qwen2-VL-ONNX",
            Description = "Qwen2-VL: Perception of the world at any resolution (Wang et al., 2024)",
            FeatureCount = _options.DecoderDim,
            Complexity = _options.NumVisionLayers + _options.NumDecoderLayers,
        };
        m.AdditionalInfo["Architecture"] = "Qwen2-VL";
        m.AdditionalInfo["LanguageModel"] = _options.LanguageModelName;
        m.AdditionalInfo["MaxPixels"] = _options.MaxPixels.ToString(System.Globalization.CultureInfo.InvariantCulture);
        return m;
    }
}
