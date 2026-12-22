using AiDotNet.ComputerVision.Segmentation.Foundation;
using AiDotNet.ComputerVision.Segmentation;
using AiDotNet.Tokenization.Models;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.ModelLoading.Pretrained;
using AiDotNet.LearningRateSchedulers;
using AiDotNet.Enums;
using AiDotNet.Attributes;
using AiDotNet.Extensions;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Onnx;
using AiDotNet.Optimizers;
using AiDotNet.Tokenization;
using AiDotNet.Tokenization.Interfaces;
using AiDotNet.VisionLanguage.Interfaces;

namespace AiDotNet.VisionLanguage.VideoLanguage;

/// <summary>
/// VideoLLaMA 2: spatial-temporal convolution for video tokens.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// VideoLLaMA 2 (Alibaba, 2024) advances spatial-temporal modeling for video understanding
/// using convolution-based video token aggregation. It applies spatial-temporal convolutions
/// to compress frame-level visual tokens along both spatial and temporal dimensions, with
/// optional audio branch support for multi-modal video understanding.
/// </para>
/// <para><b>References:</b>
/// <list type="bullet"><item>Paper: "VideoLLaMA 2: Advancing Spatial-Temporal Modeling" (Alibaba, 2024)</item></list></para>
/// <para><b>For Beginners:</b> VideoLLaMA 2 is a video-language model with spatial-temporal
/// convolution for efficient video token processing. The defaults describe the published VideoLLaMA2-7B; set
/// <see cref="VideoLLaMA2Options.Pretrained"/> to load it, otherwise the weights are random.</para>
/// <para>Training is the authors' first stage: it teaches the connector to caption, from videos and caption token ids, and leaves
/// the vision tower and the language model as they are.</para>
/// </remarks>
/// <example>
/// <code>
/// // Create a VideoLLaMA 2 model for spatial-temporal video understanding
/// // with convolution-based video token aggregation and audio support
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.FourDimensional,
///     taskType: NeuralNetworkTaskType.TextGeneration,
///     inputHeight: 336, inputWidth: 336, inputDepth: 3, inputFrames: 8, outputSize: 32000);
///
/// var model = new VideoLLaMA2&lt;double&gt;(architecture, new VideoLLaMA2Options
/// {
///     Pretrained = PretrainedSource.HuggingFace("DAMO-NLP-SG/VideoLLaMA2-7B"),
/// });
/// var frames = new List&lt;Tensor&lt;double&gt;&gt;();
/// for (int i = 0; i &lt; 8; i++) frames.Add(Tensor&lt;double&gt;.CreateRandom(3, 336, 336));   // 8 frames, [3, H, W] each
/// string answer = model.Answer(frames, "What happens in this clip?");
/// </code>
/// </example>
[ModelDomain(ModelDomain.Vision)]
[ModelDomain(ModelDomain.Language)]
[ModelDomain(ModelDomain.Video)]
[ModelCategory(ModelCategory.Transformer)]
[ModelCategory(ModelCategory.FoundationModel)]
[ModelTask(ModelTask.Classification)]
[ModelTask(ModelTask.Generation)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper(
    "VideoLLaMA 2: Advancing Spatial-Temporal Modeling and Audio Understanding in Video-LLMs",
    "https://arxiv.org/abs/2406.07476",
    Year = 2024,
    Authors = "Cheng et al."
)]
[PaperOptimizer(OptimizerKind.Unspecified, LearningRate = 0.001,
                ReferenceBatchSize = 1024, Phase = TrainingPhase.PreTraining,
                Source = "Cheng et al. 2024, Sec. 4: the global batch size and learning rate are set "
                        + "empirically to 1,024 and 1e-3 for pre-training. The optimizer is left "
                        + "unspecified because the paper names none.")]
[PaperOptimizer(OptimizerKind.Unspecified, LearningRate = 2e-5,
                ReferenceBatchSize = 2048, Phase = TrainingPhase.FineTuning,
                Source = "Cheng et al. 2024, Sec. 4: fine-tuning uses a global batch size of 2,048 and "
                        + "a learning rate of 2e-5.")]
public partial class VideoLLaMA2<T> : VisionLanguageModelBase<T>, IVideoLanguageModel<T>
{
    private readonly VideoLLaMA2Options _options;

    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _optimizer;
    private ITokenizer? _tokenizer;
    private VideoLLaMA2Network<T>? _network;
    private bool _useNativeMode;
    private bool _disposed;

    // The STC connector contains a composite reshape/permute/Conv3D graph whose backward is not
    // currently safe to capture and replay as one fused training plan. The eager tape executes the
    // same paper architecture and optimizer without poisoning the model's parameters on step one.
    /// <inheritdoc />
    protected override bool SupportsFusedCompiledTraining => false;

    public VideoLLaMA2(
        NeuralNetworkArchitecture<T> architecture,
        string modelPath,
        VideoLLaMA2Options? options = null
    )
        : base(architecture)
    {
        _options = options ?? new VideoLLaMA2Options();
        Options = _options;
        ValidateOptions(_options);
        _useNativeMode = false;
        base.ImageSize = _options.ImageSize;
        base.ImageChannels = 3;
        base.EmbeddingDim = _options.DecoderDim;
        PromptVocabularySize = _options.VocabSize;
        if (string.IsNullOrWhiteSpace(modelPath))
            throw new ArgumentException("Model path cannot be null or empty.", nameof(modelPath));
        if (!File.Exists(modelPath))
            throw new FileNotFoundException($"ONNX model not found: {modelPath}", modelPath);
        _options.ModelPath = modelPath;
        OnnxModel = new OnnxModel<T>(modelPath, _options.OnnxOptions);
        InitializeLayers();
    }

    public VideoLLaMA2(
        NeuralNetworkArchitecture<T> architecture,
        VideoLLaMA2Options? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null
    )
        : base(architecture)
    {
        _options = options ?? new VideoLLaMA2Options();
        Options = _options;
        if (architecture.InputType == InputType.FourDimensional && architecture.InputHeight > 0)
        {
            if (architecture.InputWidth > 0 && architecture.InputWidth != architecture.InputHeight)
                throw new ArgumentException(
                    "VideoLLaMA2 native mode requires square frames (InputWidth must equal InputHeight).",
                    nameof(architecture)
                );
            if (architecture.InputDepth > 0 && architecture.InputDepth != 3)
                throw new ArgumentException(
                    "VideoLLaMA2 native mode requires 3-channel RGB frames (InputDepth must equal 3).",
                    nameof(architecture)
                );
            _options = new VideoLLaMA2Options(_options) { ImageSize = architecture.InputHeight };
            Options = _options;
        }
        ValidateOptions(_options);
        _useNativeMode = true;
        // The released first-stage connector training recipe uses AdamW at 1e-3 with zero weight decay.
        // Both values are options, and callers may still inject an entirely different optimizer.
        _optimizer = optimizer ?? CreateDefaultOptimizer();
        base.ImageSize = _options.ImageSize;
        base.ImageChannels = 3;
        base.EmbeddingDim = _options.DecoderDim;
        PromptVocabularySize = _options.VocabSize;
        InitializeLayers();
    }

    /// <inheritdoc />
    public int EmbeddingDimension => _options.DecoderDim;
    int IVisualEncoder<T>.ImageSize => _options.ImageSize;
    int IVisualEncoder<T>.ImageChannels => 3;
    /// <inheritdoc />
    public int MaxGenerationLength => _options.MaxGenerationLength;
    /// <inheritdoc />
    public int DecoderEmbeddingDim => _options.DecoderDim;
    /// <inheritdoc />
    public string LanguageModelName => _options.LanguageModelName;
    /// <inheritdoc />
    public int MaxFrames => _options.MaxFrames;

    internal VideoLLaMA2Network<T> Network => _network ?? throw new NotSupportedException("VideoLLaMA2 has no native network in ONNX mode.");

    // The published chat tokenizer, opened when a question is first asked.
    private ITokenizer Tokenizer => _tokenizer ??= OpenTokenizer();

    private ITokenizer OpenTokenizer()
    {
        var tokenizer = _options.Tokenizer
            ?? (_options.Pretrained is { } source ? PretrainedFiles.OpenTokenizer(source) : null)
            ?? throw new InvalidOperationException(
                $"VideoLLaMA2 needs a tokenizer to answer: set {nameof(VideoLLaMA2Options)}.{nameof(VideoLLaMA2Options.Pretrained)} or "
                + $"{nameof(VideoLLaMA2Options)}.{nameof(VideoLLaMA2Options.Tokenizer)}.");
        if (tokenizer.VocabularySize > _options.VocabSize)
            throw new InvalidOperationException($"The tokenizer has {tokenizer.VocabularySize} tokens, but the model reads {_options.VocabSize}.");
        return tokenizer;
    }

    private static int TokenId(ITokenizer tokenizer, string token, string role) =>
        !string.IsNullOrEmpty(token) && tokenizer.Vocabulary.ContainsToken(token)
            ? tokenizer.Vocabulary.GetTokenId(token)
            : throw new InvalidOperationException($"The tokenizer has no {role} token.");

    /// <inheritdoc />
    /// <remarks>The connector's visual tokens <c>[tokens, DecoderDim]</c> for the image, repeated as a still video of
    /// <see cref="MaxFrames"/> frames.</remarks>
    public Tensor<T> EncodeImage(Tensor<T> image)
    {
        ThrowIfDisposed();
        if (IsOnnxMode && OnnxModel is not null)
            return OnnxModel.Run(PreprocessImage(image));
        SetTrainingMode(false);
        using var _ = new Tensors.Engines.Autodiff.NoGradScope<T>();
        var tokens = Network.Encode(Videos(image));
        return Engine.Reshape(tokens, new[] { tokens.Shape[1], tokens.Shape[2] });
    }

    /// <summary>The token ids <c>[n]</c> of the model's answer to <paramref name="prompt"/> about an image, up to and including
    /// the end-of-sequence token.</summary>
    public Tensor<T> GenerateFromImage(Tensor<T> image, string? prompt = null)
    {
        ThrowIfDisposed();
        if (image is null) throw new ArgumentNullException(nameof(image));
        if (IsOnnxMode && OnnxModel is not null)
            return OnnxModel.Run(PreprocessImage(image));
        return TokenTensor(Generate(Videos(image), prompt));
    }

    /// <summary>The token ids <c>[n]</c> of the model's answer to <paramref name="prompt"/> about a video, up to and including
    /// the end-of-sequence token.</summary>
    /// <param name="frames">All frames of the video, <c>[3, height, width]</c> each with values in 0..1.
    /// <see cref="MaxFrames"/> of them, spread evenly, are read.</param>
    /// <param name="prompt">The question or instruction.</param>
    public Tensor<T> GenerateFromVideo(IReadOnlyList<Tensor<T>> frames, string? prompt = null)
    {
        ThrowIfDisposed();
        var video = Sampled(frames);
        if (IsOnnxMode && OnnxModel is not null)
            return OnnxModel.Run(PreprocessImage(video));
        return TokenTensor(Generate(Videos(video), prompt));
    }

    /// <summary>The model's answer to a question about a video, or about an image given as one frame.</summary>
    /// <param name="frames">All frames of the video, <c>[3, height, width]</c> each with values in 0..1.
    /// <see cref="MaxFrames"/> of them, spread evenly, are read.</param>
    /// <param name="prompt">The question or instruction.</param>
    /// <returns>The answer, decoded greedily.</returns>
    /// <exception cref="NotSupportedException">The model runs an ONNX file.</exception>
    /// <exception cref="InvalidOperationException">There is no tokenizer.</exception>
    public string Answer(IReadOnlyList<Tensor<T>> frames, string prompt)
    {
        ThrowIfDisposed();
        if (string.IsNullOrWhiteSpace(prompt)) throw new ArgumentException("A question is required.", nameof(prompt));
        _ = Network;
        var ids = Generate(Videos(Sampled(frames)), prompt);
        return Tokenizer.Decode(ids, skipSpecialTokens: true).Trim();
    }

    // The frames stacked to [frames, 3, height, width].
    private Tensor<T> Sampled(IReadOnlyList<Tensor<T>> frames)
    {
        if (frames is null) throw new ArgumentNullException(nameof(frames));
        if (frames.Count == 0) throw new ArgumentException("At least one frame is required.", nameof(frames));
        return Engine.TensorStack(FrameIndices(frames.Count).Select(i => frames[i]).ToArray(), axis: 0);
    }

    /// <summary>The authors' uniform <c>frame_sample</c>: the middle of each of <see cref="MaxFrames"/> equal parts. A shorter
    /// video repeats frames.</summary>
    internal int[] FrameIndices(int count)
    {
        double part = (count - 1) / (double)_options.MaxFrames;
        return Enumerable.Range(0, _options.MaxFrames)
            .Select(i => (int)Math.Round((part * i + part * (i + 1)) / 2 + 1e-6, MidpointRounding.ToEven))
            .ToArray();
    }

    // Normalized input [videos, MaxFrames, 3, side, side] of an image [3, H, W], a video [T, 3, H, W] or videos [B, T, 3, H, W].
    private Tensor<T> Videos(Tensor<T> input)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        int rank = input.Rank;
        if (rank is < 3 or > 5 || input.Shape[rank - 3] != 3 || input.Length == 0)
            throw new ArgumentException("VideoLLaMA2 reads an RGB image [3, H, W], a video [T, 3, H, W] or videos [B, T, 3, H, W]; got ["
                + string.Join(", ", input.Shape.ToArray()) + "].", nameof(input));
        int videos = rank == 5 ? input.Shape[0] : 1, frames = rank == 3 ? 1 : input.Shape[rank - 4];
        int height = input.Shape[rank - 2], width = input.Shape[rank - 1], side = _options.ImageSize;
        var indices = FrameIndices(frames);
        // Only the frames that are read are resized, each once.
        var used = indices.Distinct().ToArray();
        var rows = Enumerable.Range(0, videos).SelectMany(v => used.Select(f => v * frames + f)).ToArray();
        var all = Engine.Reshape(input, new[] { videos * frames, 3, height, width });
        var pixels = PreprocessImage(rows.Length == videos * frames ? all : Engine.TensorIndexSelect(all, new Tensor<int>(rows, new[] { rows.Length }), 0));
        var order = Enumerable.Range(0, videos)
            .SelectMany(v => indices.Select(f => v * used.Length + Array.IndexOf(used, f))).ToArray();
        if (used.Length != indices.Length) pixels = Engine.TensorIndexSelect(pixels, new Tensor<int>(order, new[] { order.Length }), 0);
        return Engine.Reshape(pixels, new[] { videos, indices.Length, 3, side, side });
    }

    /// <summary>
    /// The published chat prompt around the visual tokens. The text before and after the tag is encoded on its own, as the
    /// authors' <c>tokenizer_multimodal_token</c> does.
    /// </summary>
    internal (List<int> Before, List<int> After) Prompt(string? prompt)
    {
        var tokenizer = Tokenizer;
        var plain = new EncodingOptions { AddSpecialTokens = false };
        string system = string.IsNullOrEmpty(_options.SystemPrompt) ? string.Empty : _options.SystemPrompt + "\n\n";
        var before = new List<int> { TokenId(tokenizer, tokenizer.SpecialTokens.BosToken, "beginning-of-sequence") };
        before.AddRange(tokenizer.Encode(" [INST] " + system, plain).TokenIds);
        return (before, tokenizer.Encode("\n" + prompt + " [/INST]", plain).TokenIds.ToList());
    }

    private List<int> Generate(Tensor<T> video, string? prompt)
    {
        var network = Network;
        var (before, after) = Prompt(prompt);
        int end = TokenId(Tokenizer, Tokenizer.SpecialTokens.EosToken, "end-of-sequence");
        SetTrainingMode(false);
        using var _ = new Tensors.Engines.Autodiff.NoGradScope<T>();
        var input = network.Prompt(before, network.Encode(video), after);
        int limit = Math.Min(_options.MaxGenerationLength, _options.MaxSequenceLength - input.Shape[1]);
        if (limit <= 0)
            throw new ArgumentException($"The prompt's {input.Shape[1]} positions leave no room for an answer in MaxSequenceLength ({_options.MaxSequenceLength}).", nameof(prompt));
        var cache = new LlamaCache<T>();
        var answer = new List<int>();
        while (true)
        {
            var logits = network.Llm.Forward(input, attentionMask: null, positionIds: null, cache, lastLogitsOnly: true).Logits
                ?? throw new InvalidOperationException("The decoder has no language-model head.");
            int next = GreedyToken(Engine.Reshape(logits, new[] { 1, _options.VocabSize }), 0);
            answer.Add(next);
            if (next == end || answer.Count >= limit) return answer;
            input = network.Llm.Embed(VideoLLaMA2Network<T>.Row(new[] { next }));
        }
    }

    /// <inheritdoc />
    protected override void InitializeLayers()
    {
        if (_options is null || !_useNativeMode || _network is not null) return;
        if (Architecture.Layers is { Count: > 0 })
            throw new NotSupportedException("VideoLLaMA2 builds the published network from its options; custom layers are not supported.");
        var layers = new List<LayerBase<T>>();
        var network = new VideoLLaMA2Network<T>(Engine, layers, _options);
        if (_options.Pretrained is { } source) Load(network, source);
        else network.Initialize(Tensors.Helpers.RandomHelper.CreateSeededRandom(_options.Seed ?? 42));
        _network = network;
        Layers.AddRange(layers);
    }

    private void Load(VideoLLaMA2Network<T> network, PretrainedSource source)
    {
        var files = new PretrainedFiles(source);
        var config = files.ReadConfig();
        // What the tensors' shapes do not show. The shapes themselves are checked while loading.
        void Require(string name, double expected, string option)
        {
            if (config[name] is Newtonsoft.Json.Linq.JValue { Value: not null } value && (double)value != expected)
                throw new ArgumentException($"{source} has {name} {(double)value}, but {option} is {expected}.");
        }
        Require("num_attention_heads", _options.DecoderNumHeads, nameof(VideoLLaMA2Options.DecoderNumHeads));
        Require("num_key_value_heads", _options.DecoderNumKeyValueHeads, nameof(VideoLLaMA2Options.DecoderNumKeyValueHeads));
        Require("num_hidden_layers", _options.NumDecoderLayers, nameof(VideoLLaMA2Options.NumDecoderLayers));
        Require("rope_theta", _options.RoPETheta, nameof(VideoLLaMA2Options.RoPETheta));
        Require("rms_norm_eps", 1e-5, "the model's epsilon");
        Require("mm_vision_select_layer", -2, "the vision layer this model reads");
        string projector = _options.EnableSpatialTemporalConv ? "stc_connector" : $"mlp{_options.STCMlpDepth}x_gelu";
        if ((string?)config["mm_projector_type"] is { } published && published != projector)
            throw new NotSupportedException($"{source} has the connector '{published}', but the options describe '{projector}'.");
        using var opened = files.OpenWeights(PretrainedFiles.TransformersWeights, _ => true);
        network.LoadTorchWeights(opened.Weights);
        opened.RequireAllUsed();
    }

    /// <inheritdoc />
    /// <remarks>Training updates the connector, as the authors' first stage does; the vision tower and the language model stay as
    /// they are.</remarks>
    protected override IReadOnlyList<Tensor<T>> SelectTrainableParametersForTraining(IReadOnlyList<Tensor<T>> candidates)
    {
        if (_network is null) return candidates;
        var trained = new HashSet<Tensor<T>>(AiDotNet.Training.TapeTrainingStep<T>.CollectParameters(_network.TrainableLayers().ToList()),
            TensorReferenceComparer<Tensor<T>>.Instance);
        return candidates.Where(trained.Contains).ToList();
    }

    /// <inheritdoc />
    protected override AiDotNet.Models.Parameters.ParameterSlotRole ResolveLayerParameterRole(
        int layerIndex, AiDotNet.Models.Parameters.ParameterSlotRole declared) =>
        declared != AiDotNet.Models.Parameters.ParameterSlotRole.Trainable || _network is null
            || _network.TrainableLayers().Any(layer => ReferenceEquals(layer, Layers[layerIndex]))
            ? declared
            : AiDotNet.Models.Parameters.ParameterSlotRole.Frozen;

    /// <inheritdoc />
    public override void SetTrainingMode(bool isTraining)
    {
        base.SetTrainingMode(isTraining);
        if (_network is not null) _network.Llm.Training = isTraining;
    }

    /// <inheritdoc />
    private protected override bool NetworkDropoutActive
    {
        get => _network?.Llm.Training ?? false;
        set { if (_network is not null) _network.Llm.Training = value; }
    }

    /// <inheritdoc />
    protected override void ResolveLazyLayerShapes()
    {
    }

    /// <inheritdoc />
    public override Dictionary<string, Tensor<T>> GetNamedLayerActivations(Tensor<T> input) => ObservedLayerActivations(input);

    // The scores [videos, VocabSize] of the first token of each video's caption.
    private Tensor<T> FirstTokenLogits(Tensor<T> input)
    {
        var visual = Network.Encode(Videos(input));
        var logits = Network.Llm.Forward(visual, attentionMask: null, positionIds: null, cache: null, lastLogitsOnly: true).Logits
            ?? throw new InvalidOperationException("The decoder has no language-model head.");
        return Engine.Reshape(logits, new[] { visual.Shape[0], _options.VocabSize });
    }

    /// <inheritdoc />
    /// <remarks>The scores <c>[videos, VocabSize]</c> of the first token after the visual tokens, the input the authors'
    /// first training stage uses. To ask a question, use <see cref="Answer"/>.</remarks>
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        ThrowIfDisposed();
        if (IsOnnxMode && OnnxModel is not null)
            return OnnxModel.Run(input);
        SetTrainingMode(false);
        return FirstTokenLogits(input);
    }

    /// <inheritdoc />
    public override Tensor<T> ForwardForTraining(Tensor<T> input)
    {
        ThrowIfDisposed();
        return IsOnnxMode ? base.ForwardForTraining(PrepareInputForTraining(input)) : FirstTokenLogits(input);
    }

    /// <inheritdoc />
    /// <remarks>
    /// The authors' first stage: the input is a video (or a batch of them) and the target its caption's token ids, <c>[tokens]</c>
    /// or <c>[videos, tokens]</c> with -100 as padding. A target of <c>[videos, VocabSize]</c> with the scores' shape is read as
    /// probabilities of the first token.
    /// </remarks>
    protected override IReadOnlyList<Training.TrainingObjective<T>>? DefineTrainingObjectives(Tensor<T> input, Tensor<T> expected)
    {
        if (_network is not { } network) return null;
        var videos = Videos(input);
        return new[]
        {
            new Training.TrainingObjective<T>(new[] { videos, expected }, data =>
            {
                var visual = network.Encode(data[0]);
                int count = visual.Shape[0];
                var target = data[1];
                if (target.Rank == 2 && target.Shape[0] == count && target.Shape[1] == _options.VocabSize)
                {
                    var logits = network.Llm.Forward(visual, null, null, null, lastLogitsOnly: true).Logits
                        ?? throw new InvalidOperationException("The decoder has no language-model head.");
                    return SoftTargetCrossEntropy(Engine.Reshape(logits, new[] { count, _options.VocabSize }), target, 1.0 / count);
                }
                return network.CaptionLoss(visual, Captions(target, count, visual.Shape[1]));
            }),
        };
    }

    private int[,] Captions(Tensor<T> target, int videos, int visualTokens)
    {
        if (target.Rank > 2 || target.Length == 0 || target.Length % videos != 0 || (target.Rank == 2 && target.Shape[0] != videos))
            throw new ArgumentException($"The target must hold caption token ids for {videos} videos; got [{string.Join(", ", target.Shape.ToArray())}].", nameof(target));
        int length = target.Length / videos;
        if (visualTokens + length > _options.MaxSequenceLength)
            throw new ArgumentException($"The visual tokens and caption ({visualTokens + length}) exceed MaxSequenceLength ({_options.MaxSequenceLength}).", nameof(target));
        var ids = TokenIds(target, id => id == VideoLLaMA2Network<T>.Ignored || (id >= 0 && id < _options.VocabSize)
            ? id
            : throw new ArgumentException($"The caption token {id} is outside the vocabulary of {_options.VocabSize}.", nameof(target)));
        var captions = new int[videos, length];
        for (int i = 0; i < ids.Length; i++) captions[i / length, i % length] = ids[i];
        return captions;
    }

    /// <inheritdoc />
    /// <remarks>In this mode the weights belong to the loaded graph. The base refuses the
    /// write on every parameter surface, so the guard is stated once here instead of being
    /// repeated -- and cannot be applied to one surface and forgotten on another.</remarks>
    protected override bool SupportsParameterMutation => _useNativeMode;
    /// <inheritdoc />
    /// <remarks>As CLIPImageProcessor: the shorter side resized to ImageSize (bicubic), centre-cropped and normalized.</remarks>
    protected override Tensor<T> PreprocessImage(Tensor<T> image)
    {
        int side = _options.ImageSize, rank = image.Rank;
        if (rank is not (3 or 4)) throw new ArgumentException("Expected an image [3, H, W] or images [N, 3, H, W].", nameof(image));
        int height = image.Shape[rank - 2], width = image.Shape[rank - 1];
        if (height == side && width == side) return NormalizeImage(image, _options.ImageMean, _options.ImageStd);

        int count = rank == 4 ? image.Shape[0] : 1, channels = image.Shape[rank - 3];
        int newHeight = height <= width ? side : (int)(side * (double)height / width);
        int newWidth = height <= width ? (int)(side * (double)width / height) : side;
        var resized = SpatialResampling.ResizeBicubicAntialias(
            Engine, Engine.Reshape(image, new[] { count, channels, height, width }), newHeight, newWidth);
        var cropped = Engine.TensorSlice(resized, new[] { 0, 0, (newHeight - side) / 2, (newWidth - side) / 2 }, new[] { count, channels, side, side });
        return NormalizeImage(rank == 4 ? cropped : Engine.Reshape(cropped, new[] { channels, side, side }), _options.ImageMean, _options.ImageStd);
    }

    /// <inheritdoc />
    protected override Tensor<T> PostprocessOutput(Tensor<T> output) => output;

    /// <inheritdoc />
    public override ModelMetadata<T> GetModelMetadata()
    {
        var m = new ModelMetadata<T>
        {
            Name = _useNativeMode ? "VideoLLaMA2-Native" : "VideoLLaMA2-ONNX",
            Description = "VideoLLaMA 2: spatial-temporal convolution for video tokens.",
            FeatureCount = _options.DecoderDim,
            Complexity = _options.NumVisionLayers + _options.NumDecoderLayers,
        };
        m.AdditionalInfo["Architecture"] = "VideoLLaMA2";
        m.AdditionalInfo["LanguageModel"] = _options.LanguageModelName;
        m.AdditionalInfo["VisionEncoder"] = _options.VisionEncoderName;
        m.AdditionalInfo["SpatialTemporalConv"] = _options.EnableSpatialTemporalConv.ToString();
        m.AdditionalInfo["PatchSize"] = _options.PatchSize.ToString(System.Globalization.CultureInfo.InvariantCulture);
        m.AdditionalInfo["STCStageDepth"] = _options.STCStageDepth.ToString(System.Globalization.CultureInfo.InvariantCulture);
        return m;
    }





    private void ThrowIfDisposed()
    {
        if (_disposed)
            throw new ObjectDisposedException(GetType().FullName ?? nameof(VideoLLaMA2<T>));
    }

    private static void ValidateOptions(VideoLLaMA2Options options)
    {
        if (options.ImageSize <= 0) throw new ArgumentOutOfRangeException(nameof(options.ImageSize));
        if (options.PatchSize <= 0 || options.ImageSize % options.PatchSize != 0)
        {
            throw new ArgumentException(
                $"ImageSize ({options.ImageSize}) must be evenly divisible by PatchSize ({options.PatchSize}).",
                nameof(options));
        }
        var defaults = new VideoLLaMA2Options();
        if (options.NumHeads != defaults.NumHeads)
            throw new ArgumentException($"{nameof(options.NumHeads)} is not used by VideoLLaMA2: set {nameof(options.VisionNumHeads)} and {nameof(options.DecoderNumHeads)}.", nameof(options));
        if (options.ArchitectureType != defaults.ArchitectureType)
            throw new ArgumentException($"{nameof(options.ArchitectureType)} cannot be changed: VideoLLaMA2 is a decoder that reads visual tokens.", nameof(options));
        if (options.ProjectionDim != defaults.ProjectionDim)
            throw new ArgumentException($"{nameof(options.ProjectionDim)} is not used by VideoLLaMA2: its connector projects to {nameof(options.DecoderDim)}.", nameof(options));
        if (options.DropoutRate is < 0 or >= 1) throw new ArgumentOutOfRangeException(nameof(options.DropoutRate));
        if (options.VocabSize <= 0) throw new ArgumentOutOfRangeException(nameof(options.VocabSize));
        if (options.MaxSequenceLength <= 0) throw new ArgumentOutOfRangeException(nameof(options.MaxSequenceLength));
        if (options.MaxGenerationLength <= 0) throw new ArgumentOutOfRangeException(nameof(options.MaxGenerationLength));
        if (options.MaxFrames <= 0) throw new ArgumentOutOfRangeException(nameof(options.MaxFrames));
        if (options.STCKernelSize <= 0) throw new ArgumentOutOfRangeException(nameof(options.STCKernelSize));
        if (options.STCStride <= 0) throw new ArgumentOutOfRangeException(nameof(options.STCStride));
        if (options.STCPadding < 0) throw new ArgumentOutOfRangeException(nameof(options.STCPadding));
        if (options.STCStageDepth < 0) throw new ArgumentOutOfRangeException(nameof(options.STCStageDepth));
        if (options.STCMlpDepth <= 0) throw new ArgumentOutOfRangeException(nameof(options.STCMlpDepth));
        if (options.LearningRate <= 0 || double.IsNaN(options.LearningRate) || double.IsInfinity(options.LearningRate))
            throw new ArgumentOutOfRangeException(nameof(options.LearningRate));
        if (options.WeightDecay < 0 || double.IsNaN(options.WeightDecay) || double.IsInfinity(options.WeightDecay))
            throw new ArgumentOutOfRangeException(nameof(options.WeightDecay));
    }

    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> CreateDefaultOptimizer() =>
        new AdamWOptimizer<T, Tensor<T>, Tensor<T>>(
            this,
            new AdamWOptimizerOptions<T, Tensor<T>, Tensor<T>>
            {
                InitialLearningRate = _options.LearningRate,
                WeightDecay = _options.WeightDecay
            });

    /// <inheritdoc />
    protected override void Dispose(bool disposing)
    {
        if (_disposed)
            return;
        _disposed = true;
        base.Dispose(disposing);
    }
}
