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
using AiDotNet.Tokenization;
using AiDotNet.Tokenization.Interfaces;
using AiDotNet.VisionLanguage.InstructionTuned;
using AiDotNet.VisionLanguage.Interfaces;

namespace AiDotNet.VisionLanguage.Reasoning;

/// <summary>
/// Skywork R1V: a language model that reasons step by step, taught to see by a small projector.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Skywork R1V (Peng et al., 2025) connects the vision transformer InternViT-6B to DeepSeek-R1-Distill-Qwen-32B. An image is cut into
/// up to 12 tiles of 448 pixels, with a small copy of the whole image after them, and each tile becomes 256 tokens. The defaults are
/// <c>Skywork/Skywork-R1V-38B</c> with the settings of its published inference script. An answer holds the reasoning, then
/// <c>&lt;/think&gt;</c>, then the result.
/// </para>
/// <para>
/// Training is supervised and changes the projector alone, as the report's fine-tuning does; <see cref="SkyworkR1VOptions.TrainedParts"/>
/// adds other parts. The report's learning-rate schedule goes on your own optimizer, and its reinforcement learning is not part of
/// this class. The report names no optimizer; AdamW is the default here.
/// </para>
/// <para><b>References:</b>
/// <list type="bullet"><item>"Skywork R1V: Pioneering Multimodal Reasoning with Chain-of-Thought" (Peng et al., 2025),
/// https://arxiv.org/abs/2504.05599</item></list></para>
/// <para><b>For Beginners:</b> Use it for questions about a picture that need thought, such as a geometry problem or a chart. It thinks
/// aloud before it answers, so it takes its time. All of the 38 billion weights have to be in memory: about 76 GB at 16 bits per
/// weight. Load the published ones with <see cref="SkyworkR1VOptions.Pretrained"/>; without them the model knows nothing until it is
/// trained.</para>
/// </remarks>
/// <example>
/// <code>
/// var architecture = new NeuralNetworkArchitecture&lt;float&gt;(
///     inputType: InputType.ThreeDimensional,
///     taskType: NeuralNetworkTaskType.TextGeneration,
///     inputHeight: 448, inputWidth: 448, inputDepth: 3, outputSize: 152064);
///
/// var model = new SkyworkR1V&lt;float&gt;(architecture, new SkyworkR1VOptions
/// {
///     Pretrained = PretrainedSource.HuggingFace("Skywork/Skywork-R1V-38B"),
/// });
/// var image = Tensor&lt;float&gt;.CreateRandom(3, 480, 640);   // red, green and blue from 0 to 1
/// string reasoning = model.Answer(new[] { image }, "What is the value of the angle x?");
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
    "Skywork R1V: Pioneering Multimodal Reasoning with Chain-of-Thought",
    "https://arxiv.org/abs/2504.05599",
    Year = 2025,
    Authors = "Peng et al."
)]
public partial class SkyworkR1V<T> : VisualChatModelBase<T>, IVisualEncoder<T>
{
    private const string ImageToken = "<IMG_CONTEXT>";
    private const string Begin = "<｜begin▁of▁sentence｜>";

    // added_tokens.json, in the order Hugging Face adds them after the tokenizer's own tokens.
    private static readonly string[] ImageTokens = { "<img>", "</img>", ImageToken, "<quad>", "</quad>", "<ref>", "</ref>", "<box>", "</box>" };

    private readonly SkyworkR1VOptions _options;
    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _optimizer;
    private readonly bool _useNativeMode;
    private InternVLNetwork<T>? _network;

    /// <summary>Runs an exported ONNX graph. It predicts; it does not answer in text.</summary>
    /// <param name="architecture">The architecture.</param>
    /// <param name="modelPath">The path of the ONNX file.</param>
    /// <param name="options">The options; null for the defaults.</param>
    public SkyworkR1V(NeuralNetworkArchitecture<T> architecture, string modelPath, SkyworkR1VOptions? options = null)
        : base(architecture)
    {
        if (string.IsNullOrWhiteSpace(modelPath)) throw new ArgumentException("Model path cannot be null or empty.", nameof(modelPath));
        if (!File.Exists(modelPath)) throw new FileNotFoundException($"ONNX model not found: {modelPath}", modelPath);
        _options = new SkyworkR1VOptions(options ?? new SkyworkR1VOptions()) { ModelPath = modelPath };
        Options = _options;
        base.ImageSize = _options.ImageSize;
        base.EmbeddingDim = _options.DecoderDim;
        OnnxModel = new OnnxModel<T>(modelPath, _options.OnnxOptions);
    }

    /// <summary>Builds the network from its options, with the published weights when
    /// <see cref="SkyworkR1VOptions.Pretrained"/> names them.</summary>
    /// <param name="architecture">The architecture.</param>
    /// <param name="options">The options; null for the published model's sizes.</param>
    /// <param name="optimizer">The optimizer; null for AdamW with the options' learning rate and weight decay.</param>
    public SkyworkR1V(NeuralNetworkArchitecture<T> architecture, SkyworkR1VOptions? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null)
        : base(architecture)
    {
        _options = options ?? new SkyworkR1VOptions();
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

    internal InternVLNetwork<T> Network => _network ?? throw new NotSupportedException("Skywork R1V has no native network in ONNX mode.");

    /// <inheritdoc/>
    protected internal override IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? TrainingOptimizer => _optimizer;

    private protected override LlamaNetwork<T> Decoder => Network.Llm;
    private protected override ITokenizer? ConfiguredTokenizer => _options.Tokenizer;
    private protected override PretrainedSource? PretrainedSource => _options.Pretrained;
    private protected override int ContextLength => _options.MaxSequenceLength;

    // The published inference script's settings. The published code generates from embeddings, so the prompt does not count as repeated.
    private protected override TextGenerationOptions PublishedGeneration => new()
    {
        MaxNewTokens = _options.MaxGenerationLength, Sample = true, Temperature = 0.6, TopP = 0.95, RepetitionPenalty = 1.05,
    };
    private protected override bool RepetitionCountsPrompt => false;
    private protected override string EndToken => "<｜end▁of▁sentence｜>";

    // tokenizer.json lacks the image tokens; Hugging Face adds them from added_tokens.json, whose ids it does not use.
    private protected override ITokenizer AddOwnTokens(ITokenizer tokenizer) =>
        tokenizer is ExtendedTokenizer || tokenizer.Vocabulary.ContainsToken(ImageToken)
            ? tokenizer
            : new ExtendedTokenizer(tokenizer, ImageTokens, tokenizer.VocabularySize);

    private protected override IReadOnlyList<LayerBase<T>>? TrainableLayers
    {
        get
        {
            if (_network is null || _options.TrainedParts == SkyworkTrainedParts.All) return null;
            int projector = _network.VisionLayers, decoder = projector + InternVLNetwork<T>.ProjectorLayers;
            return Layers.OfType<LayerBase<T>>().Where((_, i) => (i >= projector && i < decoder)
                || (i < projector && TrainsVision(_options)) || (i >= decoder && _options.TrainedParts == SkyworkTrainedParts.ProjectorAndLanguageModel)).ToList();
        }
    }

    private static bool TrainsVision(SkyworkR1VOptions options) =>
        options.TrainedParts is SkyworkTrainedParts.ProjectorAndVision or SkyworkTrainedParts.All;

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

    private protected override void WritePrompt(VisualPrompt<T> prompt, IReadOnlyList<VisualChatTurn<T>> turns)
    {
        bool own = turns[0].Role == ChatRole.System;
        if (own) RequireNoImages(turns[0]);
        WriteSystem(prompt, own ? turns[0].Text : _options.SystemPrompt);
        foreach (var turn in own ? turns.Skip(1) : turns)
        {
            if (turn.Role == ChatRole.Assistant)
            {
                RequireNoImages(turn);
                prompt.Text(AssistantStart).Answer(turn.Text + MessageEnd);
                continue;
            }
            if (turn.Role != ChatRole.User)
                throw new NotSupportedException(turn.Role == ChatRole.System
                    ? "Skywork R1V reads a system message only at the start of a conversation."
                    : $"Skywork R1V has no messages of role {turn.Role}.");
            prompt.Text(UserStart);
            foreach (var part in turn.Parts)
            {
                if (part.Image is { } image) prompt.Text("<img>").Features(Network.Encode(image), ImageToken).Text("</img>\n");
                else prompt.Text(part.Text ?? string.Empty);
            }
            prompt.Text(MessageEnd);
        }
        prompt.Text(AssistantStart);
    }

    // The published template ends no message, so nothing in it teaches the model where an answer ends: training adds the end token.
    private protected override void WriteTrainingPrompt(VisualPrompt<T> prompt, IReadOnlyList<VisualChatTurn<T>> turns)
    {
        if (MessageEnd.Length > 0)
        {
            WritePrompt(prompt, turns);
            return;
        }
        WritePrompt(prompt, turns.Select(turn => turn.Role != ChatRole.Assistant ? turn
            : new VisualChatTurn<T>(turn.Role, turn.Parts.Append(new VisualChatPart<T>(EndToken, null)).ToList())).ToList());
    }

    private static void RequireNoImages(VisualChatTurn<T> turn)
    {
        if (turn.Images.Count > 0) throw new NotSupportedException("Skywork R1V reads images only in the user's messages.");
    }

    // The published template begins with the begin token, and the published tokenizer adds another one before it.
    private protected virtual void WriteSystem(VisualPrompt<T> prompt, string message) => prompt.Text(Begin + Begin + message);

    private protected virtual string UserStart => "<｜User｜>\n";

    private protected virtual string AssistantStart => "<｜Assistant｜><think>\n";

    private protected virtual string MessageEnd => string.Empty;

    /// <inheritdoc/>
    protected override void InitializeLayers()
    {
        if (_options is null || !_useNativeMode || _network is not null) return;
        if (Architecture.Layers is { Count: > 0 })
            throw new NotSupportedException("Skywork R1V builds the published network from its options; custom layers are not supported.");
        var layers = new List<LayerBase<T>>();
        int seed = _options.Seed ?? 42;
        var network = new InternVLNetwork<T>(Engine, layers, Configuration(_options), seed);
        if (_options.Pretrained is { } source) Load(network, source);
        else network.Initialize(Tensors.Helpers.RandomHelper.CreateSeededRandom(seed));
        _network = network;
        Layers.AddRange(layers);
    }

    private static InternVLConfiguration Configuration(SkyworkR1VOptions options)
    {
        var configuration = new InternVLConfiguration
        {
            ImageSize = options.ImageSize, ImageMean = options.ImageMean, ImageStd = options.ImageStd,
            Vision = new VisionTowerConfiguration
            {
                ImageHeight = options.ImageSize, ImageWidth = options.ImageSize, PatchSize = options.PatchSize, Hidden = options.VisionDim,
                Layers = options.NumVisionLayers, Heads = options.VisionNumHeads, Intermediate = options.VisionFfnDim,
                FinalNorm = false, Pooling = VisionPooling.None, Norm = VisionNorm.RmsNorm, QueryKeyNorm = true, QueryKeyValueBias = false,
                LayerScale = 0.1, DropPathRate = TrainsVision(options) ? options.DropPathRate : 0, DropPathIncreases = true,
            },
            Decoder = new LlamaConfiguration
            {
                VocabSize = options.VocabSize, Hidden = options.DecoderDim, Layers = options.NumDecoderLayers, Heads = options.DecoderNumHeads,
                KeyValueHeads = options.DecoderNumKeyValueHeads, Intermediate = options.DecoderFfnDim, RopeTheta = options.RoPETheta,
                RmsEpsilon = 1e-5, AttentionBias = true, AttentionDropout = options.DropoutRate,
            },
        };
        configuration.Validate();
        // As many tiles as fit, with room for the thumbnail that follows two or more.
        int fit = options.MaxVisualTokens / configuration.TileTokens;
        if (fit < 1)
            throw new ArgumentException($"MaxVisualTokens ({options.MaxVisualTokens}) must allow at least one tile of {configuration.TileTokens} tokens.", nameof(options));
        return configuration with { MaxTiles = Math.Max(1, fit - 1) };
    }

    private void Load(InternVLNetwork<T> network, PretrainedSource source)
    {
        var files = new PretrainedFiles(source);
        var config = files.ReadConfig();
        // R1V2's published files name InternVL's class.
        if ((string?)config["model_type"] is { } type && type is not ("skywork_chat" or "internvl_chat"))
            throw new NotSupportedException($"{source} is a '{type}' model, not Skywork R1V (skywork_chat).");
        var vision = network.Configuration.Vision;
        RequireConfig(config, source,
            ("force_image_size", _options.ImageSize, nameof(SkyworkR1VOptions.ImageSize)),
            ("downsample_ratio", network.Configuration.DownsampleRatio, "the model's downsampling ratio"),
            ("select_layer", network.Configuration.SelectLayer, "the vision layer this model reads"),
            ("vision_config.patch_size", _options.PatchSize, nameof(SkyworkR1VOptions.PatchSize)),
            ("vision_config.num_attention_heads", _options.VisionNumHeads, nameof(SkyworkR1VOptions.VisionNumHeads)),
            ("vision_config.num_hidden_layers", _options.NumVisionLayers, nameof(SkyworkR1VOptions.NumVisionLayers)),
            ("vision_config.layer_norm_eps", vision.NormEpsilon, "the vision transformer's epsilon"),
            ("llm_config.num_attention_heads", _options.DecoderNumHeads, nameof(SkyworkR1VOptions.DecoderNumHeads)),
            ("llm_config.num_key_value_heads", _options.DecoderNumKeyValueHeads, nameof(SkyworkR1VOptions.DecoderNumKeyValueHeads)),
            ("llm_config.num_hidden_layers", _options.NumDecoderLayers, nameof(SkyworkR1VOptions.NumDecoderLayers)),
            ("llm_config.rope_theta", _options.RoPETheta, nameof(SkyworkR1VOptions.RoPETheta)),
            ("llm_config.rms_norm_eps", network.Configuration.Decoder.RmsEpsilon, "the language model's epsilon"));
        if ((string?)config["ps_version"] is { } version && version != "v2")
            throw new NotSupportedException($"{source} joins patches in the order '{version}', not 'v2'.");
        if ((string?)config.SelectToken("vision_config.norm_type") is { } norm && norm != "rms_norm"
            || (bool?)config.SelectToken("vision_config.qk_normalization") == false || (bool?)config.SelectToken("vision_config.qkv_bias") == true)
            throw new NotSupportedException($"{source} has another vision transformer than InternViT-6B, which Skywork R1V reads images with.");
        var checkpoint = config["llm_config"] is Newtonsoft.Json.Linq.JObject decoder ? new LlamaCheckpoint(decoder) : null;
        if (checkpoint is not null && (checkpoint.ModelType != "qwen2" || checkpoint.Configuration.TieWordEmbeddings || checkpoint.Configuration.RotaryScaling is not null))
            throw new NotSupportedException($"{source} has another language model than Skywork R1V's Qwen2.5 (qwen2) with its own output weights.");
        using var opened = files.OpenWeights(PretrainedFiles.TransformersWeights, _ => true);
        network.LoadTorchWeights(opened.Weights, checkpoint);
        opened.RequireAllUsed();
    }

    private static void Validate(SkyworkR1VOptions options)
    {
        void Positive(double value, string name)
        {
            if (!(value > 0) || double.IsInfinity(value)) throw new ArgumentOutOfRangeException(name, value, $"{name} must be positive.");
        }
        Positive(options.ImageSize, nameof(options.ImageSize));
        Positive(options.PatchSize, nameof(options.PatchSize));
        Positive(options.VisionDim, nameof(options.VisionDim));
        Positive(options.VisionNumHeads, nameof(options.VisionNumHeads));
        Positive(options.VisionFfnDim, nameof(options.VisionFfnDim));
        Positive(options.NumVisionLayers, nameof(options.NumVisionLayers));
        Positive(options.DecoderDim, nameof(options.DecoderDim));
        Positive(options.DecoderNumHeads, nameof(options.DecoderNumHeads));
        Positive(options.DecoderNumKeyValueHeads, nameof(options.DecoderNumKeyValueHeads));
        Positive(options.DecoderFfnDim, nameof(options.DecoderFfnDim));
        Positive(options.NumDecoderLayers, nameof(options.NumDecoderLayers));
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
        if (!(options.DropPathRate >= 0 && options.DropPathRate < 1))
            throw new ArgumentOutOfRangeException(nameof(options.DropPathRate), options.DropPathRate, "DropPathRate must be at least 0 and below 1.");
        if (options.TrainedParts is < SkyworkTrainedParts.Projector or > SkyworkTrainedParts.All)
            throw new ArgumentOutOfRangeException(nameof(options.TrainedParts), options.TrainedParts, "TrainedParts is not one of the listed values.");
        if (options.DecoderDim % options.DecoderNumHeads != 0 || options.DecoderNumHeads % options.DecoderNumKeyValueHeads != 0)
            throw new ArgumentException($"DecoderDim ({options.DecoderDim}) must be a multiple of DecoderNumHeads ({options.DecoderNumHeads}), and that "
                + $"one of DecoderNumKeyValueHeads ({options.DecoderNumKeyValueHeads}).", nameof(options));
        var defaults = new SkyworkR1VOptions();
        if (options.NumHeads != defaults.NumHeads)
            throw new ArgumentException($"NumHeads is not used by Skywork R1V: set {nameof(options.VisionNumHeads)} and {nameof(options.DecoderNumHeads)}.", nameof(options));
        if (options.ProjectionDim != defaults.ProjectionDim)
            throw new ArgumentException("ProjectionDim is not used by Skywork R1V: its projector is as wide as the language model, DecoderDim.", nameof(options));
        if (options.ArchitectureType != defaults.ArchitectureType || options.InstructionArchitectureType != defaults.InstructionArchitectureType)
            throw new ArgumentException("The architecture type of Skywork R1V cannot be changed: it is a decoder behind an MLP projector.", nameof(options));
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
            Name = _useNativeMode ? "Skywork-R1V-Native" : "Skywork-R1V-ONNX",
            Description = "Skywork R1V: a reasoning language model taught to see (Peng et al., 2025)",
            FeatureCount = _options.DecoderDim,
            Complexity = _options.NumVisionLayers + _options.NumDecoderLayers,
        };
        m.AdditionalInfo["Architecture"] = "Skywork-R1V";
        m.AdditionalInfo["LanguageModel"] = _options.LanguageModelName;
        m.AdditionalInfo["TrainedParts"] = _options.TrainedParts.ToString();
        return m;
    }
}
