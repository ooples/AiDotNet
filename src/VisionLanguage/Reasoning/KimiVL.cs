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
using AiDotNet.VisionLanguage.Interfaces;

namespace AiDotNet.VisionLanguage.Reasoning;

/// <summary>
/// Kimi-VL: answers questions about images with a language model that uses only a few of its many experts for each word.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Kimi-VL (Kimi Team, 2025) reads images at their own size with MoonViT, joins each four neighbouring patches into one token, and
/// answers with a mixture-of-experts language model of 16 billion weights, about 3 billion of which work on any one token. Its
/// context holds 128,000 tokens. The defaults are <c>moonshotai/Kimi-VL-A3B-Instruct</c>.
/// </para>
/// <para>
/// Training uses Muon, the report's optimizer, with the starting rate of its first fine-tuning stage; the report lowers it to a
/// tenth over that stage, which a learning-rate schedule on your own optimizer does. As in the published code, the biases that
/// balance the choice of experts do not change with the loss, and no balancing loss is added.
/// </para>
/// <para><b>References:</b>
/// <list type="bullet"><item>"Kimi-VL Technical Report" (Kimi Team, 2025), https://arxiv.org/abs/2504.07491</item>
/// <item>"DeepSeek-V3 Technical Report" (DeepSeek-AI, 2024), https://arxiv.org/abs/2412.19437</item></list></para>
/// <para><b>For Beginners:</b> Show the model pictures and ask about them. It is quick for its size, because each word passes through
/// a small part of the network only, but all of it has to be in memory: about 33 GB at 16 bits per weight. Load the published
/// weights with <see cref="KimiVLOptions.Pretrained"/>; without them the model knows nothing until it is trained.</para>
/// </remarks>
/// <example>
/// <code>
/// var architecture = new NeuralNetworkArchitecture&lt;float&gt;(
///     inputType: InputType.ThreeDimensional,
///     taskType: NeuralNetworkTaskType.TextGeneration,
///     inputHeight: 448, inputWidth: 448, inputDepth: 3, outputSize: 163840);
///
/// var model = new KimiVL&lt;float&gt;(architecture, new KimiVLOptions
/// {
///     Pretrained = PretrainedSource.HuggingFace("moonshotai/Kimi-VL-A3B-Instruct"),
/// });
/// var image = Tensor&lt;float&gt;.CreateRandom(3, 480, 640);   // red, green and blue from 0 to 1
/// string answer = model.Answer(new[] { image }, "Which season is it in this picture?");
/// </code>
/// </example>
[ModelDomain(ModelDomain.Vision)]
[ModelDomain(ModelDomain.Language)]
[ModelCategory(ModelCategory.Transformer)]
[ModelCategory(ModelCategory.FoundationModel)]
[ModelTask(ModelTask.Generation)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.VeryHigh)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper(
    "Kimi-VL Technical Report",
    "https://arxiv.org/abs/2504.07491",
    Year = 2025,
    Authors = "Kimi Team"
)]
public partial class KimiVL<T> : VisualChatModelBase<T>, IVisualEncoder<T>
{
    private readonly KimiVLOptions _options;
    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _optimizer;
    private readonly bool _useNativeMode;
    private KimiVLNetwork<T>? _network;

    /// <summary>Runs an exported ONNX graph. It predicts; it does not answer in text.</summary>
    /// <param name="architecture">The architecture.</param>
    /// <param name="modelPath">The path of the ONNX file.</param>
    /// <param name="options">The options; null for the defaults.</param>
    public KimiVL(NeuralNetworkArchitecture<T> architecture, string modelPath, KimiVLOptions? options = null)
        : base(architecture)
    {
        if (string.IsNullOrWhiteSpace(modelPath)) throw new ArgumentException("Model path cannot be null or empty.", nameof(modelPath));
        if (!File.Exists(modelPath)) throw new FileNotFoundException($"ONNX model not found: {modelPath}", modelPath);
        _options = new KimiVLOptions(options ?? new KimiVLOptions()) { ModelPath = modelPath };
        Options = _options;
        base.ImageSize = _options.ImageSize;
        base.EmbeddingDim = _options.DecoderDim;
        OnnxModel = new OnnxModel<T>(modelPath, _options.OnnxOptions);
    }

    /// <summary>Builds the network from its options, with the published weights when
    /// <see cref="KimiVLOptions.Pretrained"/> names them.</summary>
    /// <param name="architecture">The architecture.</param>
    /// <param name="options">The options; null for the published model's sizes.</param>
    /// <param name="optimizer">The optimizer; null for Muon with the options' learning rate and weight decay.</param>
    public KimiVL(NeuralNetworkArchitecture<T> architecture, KimiVLOptions? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null)
        : base(architecture)
    {
        _options = options ?? new KimiVLOptions();
        Options = _options;
        Validate(_options);
        _useNativeMode = true;
        base.ImageSize = _options.ImageSize;
        base.EmbeddingDim = _options.DecoderDim;
        _optimizer = optimizer ?? new MuonOptimizer<T, Tensor<T>, Tensor<T>>(this, new MuonOptimizerOptions<T, Tensor<T>, Tensor<T>>
        {
            InitialLearningRate = _options.LearningRate,
            WeightDecay = _options.WeightDecay,
            // Each expert's matrix is a parameter of its own in the published network.
            StackedMatrices = parameter => _network?.Llm.StackedMatrices(parameter),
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

    internal KimiVLNetwork<T> Network => _network ?? throw new NotSupportedException("Kimi-VL has no native network in ONNX mode.");

    /// <inheritdoc/>
    protected internal override IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? TrainingOptimizer => _optimizer;

    private protected override LlamaNetwork<T> Decoder => Network.Llm;
    private protected override ITokenizer? ConfiguredTokenizer => _options.Tokenizer;
    private protected override PretrainedSource? PretrainedSource => _options.Pretrained;
    private protected override int ContextLength => _options.MaxSequenceLength;

    // The model card's temperature.
    private protected virtual double PublishedTemperature => 0.2;
    private protected override TextGenerationOptions PublishedGeneration => new()
    {
        MaxNewTokens = _options.MaxGenerationLength, Sample = true, Temperature = PublishedTemperature,
    };
    private protected override string EndToken => "<|im_end|>";
    private protected override IReadOnlyCollection<int> EndTokenIds => new[] { TokenId(EndToken), TokenId("[EOS]") };

    // The biases that balance the experts follow how often each is chosen, not the loss; the published code leaves them alone.
    private protected override IReadOnlyList<LayerBase<T>>? TrainableLayers =>
        _network is null ? null : Layers.OfType<LayerBase<T>>().Except(_network.Llm.UntrainedLayers).ToList();

    /// <summary>The visual tokens <c>[tokens, width]</c> the language model reads for an image.</summary>
    /// <param name="image">An RGB image <c>[3, height, width]</c> of any size, with values from 0 to 1.</param>
    public Tensor<T> EncodeImage(Tensor<T> image)
    {
        ThrowIfDisposed();
        if (image is null) throw new ArgumentNullException(nameof(image));
        if (IsOnnxMode && OnnxModel is not null) return OnnxModel.Run(PreprocessImage(image));
        RequireInput(image, nameof(image));
        SetTrainingMode(false);
        using var _ = new NoGradScope<T>();
        return Network.Encode(image);
    }

    // The published chat template: a turn's images and texts in their order.
    private protected override void WritePrompt(VisualPrompt<T> prompt, IReadOnlyList<VisualChatTurn<T>> turns)
    {
        if (_options.SystemPrompt.Length > 0 && turns[0].Role != ChatRole.System)
            prompt.Text("<|im_system|>system<|im_middle|>" + _options.SystemPrompt + "<|im_end|>");
        foreach (var turn in turns)
        {
            string role = turn.Role switch
            {
                ChatRole.System => "system",
                ChatRole.User => "user",
                ChatRole.Assistant => "assistant",
                _ => throw new NotSupportedException($"Kimi-VL has no messages of role {turn.Role}."),
            };
            prompt.Text($"<|im_{role}|>{role}<|im_middle|>");
            if (turn.Role == ChatRole.Assistant && turn.Images.Count == 0)
            {
                prompt.Answer(turn.Text + "<|im_end|>");
                continue;
            }
            foreach (var part in turn.Parts)
            {
                if (part.Image is { } image)
                    prompt.Text("<|media_start|>image<|media_content|>").Features(Network.Encode(image), "<|media_pad|>").Text("<|media_end|>");
                else
                    prompt.Text(part.Text ?? string.Empty);
            }
            prompt.Text("<|im_end|>");
        }
        prompt.Text("<|im_assistant|>assistant<|im_middle|>");
    }

    /// <inheritdoc/>
    protected override void InitializeLayers()
    {
        if (_options is null || !_useNativeMode || _network is not null) return;
        if (Architecture.Layers is { Count: > 0 })
            throw new NotSupportedException("Kimi-VL builds the published network from its options; custom layers are not supported.");
        var layers = new List<LayerBase<T>>();
        var network = new KimiVLNetwork<T>(Engine, layers, _options);
        if (_options.Pretrained is { } source) Load(network, source);
        else network.Initialize(Tensors.Helpers.RandomHelper.CreateSeededRandom(_options.Seed ?? 42));
        _network = network;
        Layers.AddRange(layers);
    }

    private void Load(KimiVLNetwork<T> network, PretrainedSource source)
    {
        var files = new PretrainedFiles(source);
        var config = files.ReadConfig();
        if ((string?)config["model_type"] is { } type && type != "kimi_vl")
            throw new NotSupportedException($"{source} is a '{type}' model, not Kimi-VL (kimi_vl).");
        RequireConfig(config, source,
            ("vision_config.patch_size", _options.PatchSize, nameof(KimiVLOptions.PatchSize)),
            ("vision_config.num_attention_heads", _options.VisionNumHeads, nameof(KimiVLOptions.VisionNumHeads)),
            ("vision_config.num_hidden_layers", _options.NumVisionLayers, nameof(KimiVLOptions.NumVisionLayers)),
            ("vision_config.merge_kernel_size[0]", _options.SpatialMergeSize, nameof(KimiVLOptions.SpatialMergeSize)),
            ("vision_config.merge_kernel_size[1]", _options.SpatialMergeSize, nameof(KimiVLOptions.SpatialMergeSize)),
            ("text_config.num_attention_heads", _options.DecoderNumHeads, nameof(KimiVLOptions.DecoderNumHeads)),
            ("text_config.num_hidden_layers", _options.NumDecoderLayers, nameof(KimiVLOptions.NumDecoderLayers)),
            ("text_config.rope_theta", _options.RoPETheta, nameof(KimiVLOptions.RoPETheta)),
            ("text_config.kv_lora_rank", _options.KeyValueRank, nameof(KimiVLOptions.KeyValueRank)),
            ("text_config.qk_nope_head_dim", _options.PositionFreeHeadDim, nameof(KimiVLOptions.PositionFreeHeadDim)),
            ("text_config.qk_rope_head_dim", _options.RotaryHeadDim, nameof(KimiVLOptions.RotaryHeadDim)),
            ("text_config.v_head_dim", _options.ValueHeadDim, nameof(KimiVLOptions.ValueHeadDim)),
            ("text_config.n_routed_experts", _options.NumExperts, nameof(KimiVLOptions.NumExperts)),
            ("text_config.n_shared_experts", _options.NumSharedExperts, nameof(KimiVLOptions.NumSharedExperts)),
            ("text_config.num_experts_per_tok", _options.NumExpertsPerToken, nameof(KimiVLOptions.NumExpertsPerToken)),
            ("text_config.routed_scaling_factor", _options.ExpertOutputScale, nameof(KimiVLOptions.ExpertOutputScale)),
            ("text_config.first_k_dense_replace", _options.NumDenseLayers, nameof(KimiVLOptions.NumDenseLayers)),
            ("text_config.rms_norm_eps", 1e-5, "the model's epsilon"),
            ("text_config.n_group", 1, "the model's number of expert groups"),
            ("text_config.moe_layer_freq", 1, "the model's step between layers with experts"));
        if (config.SelectToken("text_config.q_lora_rank") is Newtonsoft.Json.Linq.JValue { Value: not null })
            throw new NotSupportedException($"{source} computes its queries from a narrow vector (q_lora_rank), which Kimi-VL does not.");
        if ((string?)config.SelectToken("text_config.scoring_func") is { } scores && scores != "sigmoid"
            || (bool?)config.SelectToken("text_config.norm_topk_prob") == false)
            throw new NotSupportedException($"{source} weighs its experts in another way than Kimi-VL, which uses sigmoid scores over their sum.");
        using var opened = files.OpenWeights(PretrainedFiles.TransformersWeights, name => !name.EndsWith("rotary_emb.inv_freq", StringComparison.Ordinal));
        network.LoadTorchWeights(opened.Weights);
        opened.RequireAllUsed();
    }

    private static void Validate(KimiVLOptions options)
    {
        void Positive(double value, string name)
        {
            if (!(value > 0) || double.IsInfinity(value)) throw new ArgumentOutOfRangeException(name, value, $"{name} must be positive.");
        }
        Positive(options.VisionDim, nameof(options.VisionDim));
        Positive(options.DecoderDim, nameof(options.DecoderDim));
        Positive(options.NumVisionLayers, nameof(options.NumVisionLayers));
        Positive(options.NumDecoderLayers, nameof(options.NumDecoderLayers));
        Positive(options.VisionFfnDim, nameof(options.VisionFfnDim));
        Positive(options.DecoderFfnDim, nameof(options.DecoderFfnDim));
        Positive(options.DecoderNumHeads, nameof(options.DecoderNumHeads));
        Positive(options.PatchSize, nameof(options.PatchSize));
        Positive(options.SpatialMergeSize, nameof(options.SpatialMergeSize));
        Positive(options.PositionTableSize, nameof(options.PositionTableSize));
        Positive(options.VocabSize, nameof(options.VocabSize));
        Positive(options.MaxSequenceLength, nameof(options.MaxSequenceLength));
        Positive(options.MaxGenerationLength, nameof(options.MaxGenerationLength));
        Positive(options.MaxVisualTokens, nameof(options.MaxVisualTokens));
        Positive(options.RoPETheta, nameof(options.RoPETheta));
        Positive(options.LearningRate, nameof(options.LearningRate));
        if (!(options.WeightDecay >= 0) || double.IsInfinity(options.WeightDecay))
            throw new ArgumentOutOfRangeException(nameof(options.WeightDecay), options.WeightDecay, "WeightDecay must not be negative.");
        if (!(options.DropoutRate >= 0 && options.DropoutRate < 1))
            throw new ArgumentOutOfRangeException(nameof(options.DropoutRate), options.DropoutRate, "DropoutRate must be at least 0 and below 1.");
        if (options.VisionNumHeads <= 0 || options.VisionDim % (4 * options.VisionNumHeads) != 0)
            throw new ArgumentException($"VisionDim ({options.VisionDim}) must be a multiple of four times VisionNumHeads ({options.VisionNumHeads}).", nameof(options));
        if (options.ImageMean is not { Length: 3 } || options.ImageStd is not { Length: 3 } || options.ImageStd.Any(v => !(v > 0)))
            throw new ArgumentException("ImageMean and ImageStd need three values, and ImageStd positive ones.", nameof(options));
        var defaults = new KimiVLOptions();
        if (options.NumHeads != defaults.NumHeads)
            throw new ArgumentException($"NumHeads is not used by Kimi-VL: set {nameof(options.VisionNumHeads)} and {nameof(options.DecoderNumHeads)}.", nameof(options));
        if (options.ImageSize != defaults.ImageSize)
            throw new ArgumentException($"ImageSize is not used by Kimi-VL, which reads images at their own size: set {nameof(options.MaxVisualTokens)}.", nameof(options));
        if (options.ProjectionDim != defaults.ProjectionDim)
            throw new ArgumentException("ProjectionDim is not used by Kimi-VL: its projector is VisionDim times the joined patches wide.", nameof(options));
        if (options.ArchitectureType != defaults.ArchitectureType || options.InstructionArchitectureType != defaults.InstructionArchitectureType)
            throw new ArgumentException("The architecture type of Kimi-VL cannot be changed: it is a decoder behind an MLP projector.", nameof(options));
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
            Name = _useNativeMode ? "Kimi-VL-Native" : "Kimi-VL-ONNX",
            Description = "Kimi-VL: mixture-of-experts vision-language model (Kimi Team, 2025)",
            FeatureCount = _options.DecoderDim,
            Complexity = _options.NumVisionLayers + _options.NumDecoderLayers,
        };
        m.AdditionalInfo["Architecture"] = "Kimi-VL";
        m.AdditionalInfo["LanguageModel"] = _options.LanguageModelName;
        m.AdditionalInfo["NumExperts"] = _options.NumExperts.ToString(System.Globalization.CultureInfo.InvariantCulture);
        return m;
    }
}
