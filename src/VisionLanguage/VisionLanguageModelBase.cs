using System.Collections.Generic;
// AiDotNet.Attributes is REQUIRED for [TensorLayout] to bind to the right type: two other Tensors
// namespaces declare a TensorLayout, and without this using the attribute silently resolves to one
// of those and the contract is never seen.
using AiDotNet.Attributes;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Onnx;

namespace AiDotNet.VisionLanguage;

/// <summary>
/// Base class for vision-language neural networks that can operate in both ONNX inference and native training modes.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// This class extends <see cref="NeuralNetworkBase{T}"/> to provide vision-language-specific functionality
/// while maintaining full integration with the AiDotNet neural network infrastructure.
/// </para>
/// <para>
/// <b>For Beginners:</b> Vision-language models process both images and text together. This base class provides:
///
/// - Support for pre-trained ONNX models (fast inference with existing models)
/// - Full training capability from scratch (like other neural networks)
/// - Image preprocessing utilities (normalization, resizing)
/// - Dual-encoder architecture support (separate image and text encoders)
///
/// You can use this class in two ways:
/// 1. Load a pre-trained ONNX model for quick inference
/// 2. Build and train a new model from scratch
/// </para>
/// </remarks>
[TensorLayout(TensorAxis.Batch, TensorAxis.Channels, TensorAxis.Height, TensorAxis.Width,
    Direction = TensorLayoutDirection.Input,
    Note = "An image batch. ImageChannels x ImageSize x ImageSize is the declared per-sample shape, "
         + "though probing showed the spatial axes are free rather than pinned to ImageSize.")]
[TensorLayout(TensorAxis.Batch, TensorAxis.Features,
    Direction = TensorLayoutDirection.Output,
    Note = "The pooled joint-embedding law: one EmbeddingDim-wide vector per sample. Two other "
         + "measured laws exist in this family - see PatchTokenContract and TrailingFeatureContract.")]
public abstract partial class VisionLanguageModelBase<T> : NeuralNetworkBase<T>, IShapeContract
{
    /// <summary>
    /// The family's default output law: one pooled <see cref="EmbeddingDim"/>-wide embedding per sample.
    /// </summary>
    /// <remarks>
    /// <para>
    /// MEASURED, not assumed. Probing this family found THREE distinct output laws, so a single
    /// declaration for all of it would have been wrong - which is exactly why this is virtual:
    /// </para>
    /// <list type="bullet">
    /// <item><description><b>Pooled</b> (this default) - ALIGN: <c>[1,3,8,8] -&gt; [1,640]</c>, and 640
    /// is its EmbeddingDim. The classic dual-encoder law.</description></item>
    /// <item><description><b>Patch tokens</b> - BiomedCLIP and CLIPA: <c>[1,3,8,8] -&gt; [1,64,512]</c>
    /// but <c>[1,3,12,8] -&gt; [1,96,512]</c>. That middle axis is the PRODUCT of the two spatial axes,
    /// not a constant - see <see cref="PatchTokenContract"/>.</description></item>
    /// <item><description><b>Trailing feature</b> - BASIC: <c>[1,3,8,8] -&gt; [1,3,8,1024]</c>. Every
    /// input axis is carried and only the LAST is replaced - see
    /// <see cref="TrailingFeatureContract"/>.</description></item>
    /// </list>
    /// <para>
    /// NONE of the three is the default, and that is the measurement talking. Two of the first FOUR
    /// models probed did not follow the pooled law, so defaulting to it would attach a wrong contract
    /// to an unknown fraction of 170 models. The conformance sweep that would settle the rest cannot
    /// finish: these are LLaVA-scale networks, and a full-family pass exceeded thirty minutes without
    /// reporting a single model. Declaring an unverified family law here to look complete is exactly
    /// the mistake that put a /32 stride on ten segmentation models that did not have it.
    /// </para>
    /// <para>
    /// So this declines, each MEASURED model states its own law in one line, and the remaining backlog
    /// stays visible in the sweep instead of being hidden behind a confident default.
    /// </para>
    /// </remarks>
    [ShapeContractUnavailable(
        "Vision-language models have several measured output laws, so an unmeasured derived model must decline rather than inherit a guessed family default.")]
    public virtual IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank) => null;

    /// <summary>The pooled law: <c>[Batch, EmbeddingDim]</c>, whatever the input rank above 1.</summary>
    protected IReadOnlyList<OutputAxisContract>? PooledEmbeddingContract(int inputRank)
    {
        if (inputRank < 2 || EmbeddingDim <= 0) return null;
        return
        [
            new OutputAxisContract(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)),
            new OutputAxisContract(TensorAxis.Features, AxisRelation.Fixed(EmbeddingDim)),
        ];
    }

    // The other two laws probing found are deliberately NOT offered as helpers, because the sweep
    // refuted the versions of them that seemed to fit:
    //
    //   PATCH TOKENS - BiomedCLIP and CLIPA looked like [Batch, Product(Height,Width), EmbeddingDim]
    //   from [1,3,8,8] -> [1,64,512] and [1,3,12,8] -> [1,96,512]. At extent 64 the real answer was
    //   [1,256,512], not [1,4096,768]: the token axis is a patch grid that does not track H*W, and the
    //   width is not EmbeddingDim.
    //
    //   TRAILING FEATURE - BASIC looked like [..., EmbeddingDim] from [1,3,8,8] -> [1,3,8,1024]. At
    //   extent 64 EmbeddingDim had moved to 1536 while the output width stayed 1024, so the two were
    //   never the same quantity.
    //
    // Leaving those as protected helpers would hand the next author a ready-made wrong answer with a
    // reassuring name. They come back when the real quantities are traced, not before.

    /// <summary>
    /// Gets the expected input image size (height = width in pixels).
    /// </summary>
    public int ImageSize { get; protected set; } = 224;

    /// <summary>
    /// Gets the number of image channels expected (typically 3 for RGB).
    /// </summary>
    public int ImageChannels { get; protected set; } = 3;

    /// <summary>
    /// Gets the embedding dimensionality for this model.
    /// </summary>
    public int EmbeddingDim { get; protected set; } = 512;

    /// <summary>
    /// The vocabulary size of the learned prompt-token embedding, or 0 for a model that does not fuse a text prompt
    /// with its visual tokens. A model that calls <see cref="FusePromptTokens"/> sets it in its constructor.
    /// </summary>
    /// <remarks>
    /// The embedding table is <c>[PromptVocabularySize, EmbeddingDim]</c>. It is part of the native model's
    /// parameters (training, <c>GetParameters</c>, checkpoints and clones), not a fixed function of the token ids.
    /// </remarks>
    private protected int PromptVocabularySize { get; set; }

    private EmbeddingLayer<T>? _promptEmbedding;

    /// <summary>
    /// The learned prompt-token embedding, created on first use (after the constructor has set
    /// <see cref="PromptVocabularySize"/> and <see cref="EmbeddingDim"/>); null for a model without prompt fusion or
    /// in ONNX mode, where the weights belong to the loaded graph.
    /// </summary>
    private EmbeddingLayer<T>? PromptEmbedding
    {
        get
        {
            if (PromptVocabularySize <= 0 || EmbeddingDim <= 0 || IsOnnxMode)
                return null;
            // Built after the constructor, so it takes its seed from the model's own sequence; otherwise it would differ
            // between two models with the same seed.
            if (_promptEmbedding is null)
            {
                BuildFromConstructionSequence(
                    "prompt-embedding",
                    () => _promptEmbedding = new EmbeddingLayer<T>(PromptVocabularySize, EmbeddingDim));
            }

            return _promptEmbedding;
        }
    }

    /// <summary>
    /// Joins a prompt to the visual token sequence as the decoder's input: each prompt token id goes through the
    /// learned prompt embedding to an <see cref="EmbeddingDim"/>-wide vector, and the text tokens follow the visual
    /// tokens along the sequence axis (the visual stream's second-to-last axis; leading axes are batch axes the
    /// prompt is shared across).
    /// </summary>
    /// <param name="visualTokens">The encoder's output, <c>[..., tokens, EmbeddingDim]</c>; a rank-1
    /// <c>[EmbeddingDim]</c> vector is one token.</param>
    /// <param name="promptTokenIds">The prompt's token ids, read flattened.</param>
    /// <returns><c>[..., tokens + promptLength, EmbeddingDim]</c>; the visual tokens unchanged for an empty
    /// prompt.</returns>
    /// <exception cref="InvalidOperationException">The model declared no prompt vocabulary, or the visual width is not
    /// <see cref="EmbeddingDim"/>.</exception>
    private protected Tensor<T> FusePromptTokens(Tensor<T> visualTokens, Tensor<T> promptTokenIds)
    {
        if (visualTokens is null) throw new ArgumentNullException(nameof(visualTokens));
        if (promptTokenIds is null) throw new ArgumentNullException(nameof(promptTokenIds));
        if (promptTokenIds.Length == 0)
            return visualTokens;
        var embedding = PromptEmbedding ?? throw new InvalidOperationException(
            $"{GetType().Name} has no prompt embedding: set PromptVocabularySize in its constructor (native mode).");

        var visual = visualTokens.Rank == 1 ? visualTokens.Reshape([1, visualTokens.Length]) : visualTokens;
        int width = visual.Shape[visual.Rank - 1];
        if (width != EmbeddingDim)
            throw new InvalidOperationException(
                $"{GetType().Name}'s visual tokens are {width} wide, but its prompt embedding is {EmbeddingDim} wide "
                + "(EmbeddingDim); the two streams cannot share the decoder's sequence.");

        int promptLength = promptTokenIds.Length;
        var text = embedding.Forward(promptTokenIds.Reshape([promptLength]));   // [promptLength, EmbeddingDim]
        return AppendSequenceTokens(visual, text);
    }


    /// <summary>
    /// Appends <paramref name="tokens"/> after a token sequence along its sequence axis (the second-to-last), sharing
    /// them across any leading batch axes.
    /// </summary>
    /// <param name="sequence">The sequence, <c>[..., length, width]</c>; a rank-1 <c>[width]</c> vector is one
    /// token.</param>
    /// <param name="tokens">The tokens to append, <c>[count, width]</c>; a rank-1 <c>[width]</c> vector is one
    /// token.</param>
    /// <returns><c>[..., length + count, width]</c>.</returns>
    /// <exception cref="ArgumentException">The widths differ.</exception>
    private protected Tensor<T> AppendSequenceTokens(Tensor<T> sequence, Tensor<T> tokens)
    {
        if (sequence is null) throw new ArgumentNullException(nameof(sequence));
        if (tokens is null) throw new ArgumentNullException(nameof(tokens));
        var seq = sequence.Rank == 1 ? sequence.Reshape([1, sequence.Length]) : sequence;
        var add = tokens.Rank == 1 ? tokens.Reshape([1, tokens.Length]) : tokens;
        if (add.Rank != 2)
            throw new ArgumentException($"Tokens to append must be [count, width], not rank {add.Rank}.", nameof(tokens));
        int width = seq.Shape[seq.Rank - 1];
        if (add.Shape[1] != width)
            throw new ArgumentException(
                $"The tokens are {add.Shape[1]} wide, but the sequence is {width} wide.", nameof(tokens));
        int count = add.Shape[0];
        if (seq.Rank > 2)
        {
            var fullShape = new int[seq.Rank];
            var viewShape = new int[seq.Rank];
            for (int axis = 0; axis < seq.Rank - 2; axis++)
            {
                fullShape[axis] = seq.Shape[axis];
                viewShape[axis] = 1;
            }
            fullShape[seq.Rank - 2] = viewShape[seq.Rank - 2] = count;
            fullShape[seq.Rank - 1] = viewShape[seq.Rank - 1] = width;
            add = Engine.TensorBroadcastTo(add.Reshape(viewShape), fullShape);
        }
        return Engine.TensorConcatenate([seq, add], seq.Rank - 2);
    }

    /// <summary>
    /// The error of a native text method whose network cannot write text: it has no vocabulary output layer, so its result
    /// would be hidden states, not words.
    /// </summary>
    private protected NotSupportedException TextUnavailable() => new(
        $"{GetType().Name} cannot generate text in native mode: its network has no vocabulary output layer. "
        + "Predict returns the network's hidden states; the ONNX constructor runs an exported model.");

    /// <summary>
    /// The error of a native text-to-image method whose model has no trained image decoder, so any image would be made up.
    /// </summary>
    private protected NotSupportedException ImageUnavailable() => new(
        $"{GetType().Name} cannot generate images in native mode: its published image decoder is not implemented. "
        + "The ONNX constructor runs an exported model.");

    /// <summary>
    /// The architecture type a model's metadata states: <paramref name="builtIn"/> for the layers the model builds itself,
    /// which no option changes, and the <paramref name="configured"/> option for a caller's own layers or ONNX graph, which
    /// only the caller can describe.
    /// </summary>
    private protected string ReportedArchitectureType<TArchitecture>(TArchitecture builtIn, TArchitecture configured)
        where TArchitecture : struct, Enum
        => (IsOnnxMode || CallerSuppliedLayers ? configured : builtIn).ToString();

    // A three-stream architecture keeps its layers beside Layers. A model that does not read it builds its own layers, so
    // the model's first layer tells which of the two happened.
    private bool CallerSuppliedLayers => Architecture.Layers is { Count: > 0 }
        || (Architecture is TripleStreamArchitecture<T> streams
            && (Layers.Count == 0 || (streams.VisionLayers.Count > 0 && ReferenceEquals(Layers[0], streams.VisionLayers[0]))));

    /// <summary>
    /// The options of a model with a two-layer MLP connector, whose <c>ProjectionDim</c> sets that connector's hidden width;
    /// null for every other model.
    /// </summary>
    private protected virtual InstructionTuned.InstructionTunedVLMOptions? ConnectorOptions => null;

    // These indices describe the layers actually built or loaded. Legacy files can carry
    // a boundary one layer short, so never restore the indices from model state.
    [Scratch] private int? _connectorLayer;
    [Scratch] private int _builtEncoderEnd;
    private bool _normalizePredictImages = true;

    /// <summary>The first layer after the vision encoder and connector, or halfway through caller-supplied layers.</summary>
    private protected int EncoderLayerEnd => _builtEncoderEnd;

    /// <summary>Records the image path once, before options can change or layers can be appended.</summary>
    private protected void CaptureEncoderBoundary()
    {
        _connectorLayer = null;
        _builtEncoderEnd = Layers.Count / 2;
        if (ConnectorOptions is null || Architecture.Layers is { Count: > 0 }) return;

        if (FindConnector(Layers.Select(layer => layer.GetType().Name).ToList()) is { } first)
        {
            _connectorLayer = first;
            _builtEncoderEnd = first + 3;
        }
    }

    /// <summary>The first layer of the MLP connector among layers with these type names, or null without a connector.</summary>
    private static int? FindConnector(IReadOnlyList<string> layers)
    {
        bool Is(int layer, string type) => layer < layers.Count && layers[layer] == type + "`1";

        // CreateDefaultLLaVAMLPProjectorLayers starts with the patch embedding and normalization.
        // Only the vision blocks start with attention before the connector's two dense layers.
        int first = 2;
        while (Is(first, nameof(MultiHeadAttentionLayer<T>)))
        {
            first += TransformerBlockLayerCount(0);
            if (Is(first, nameof(DropoutLayer<T>))) first++;
        }
        return Is(first, nameof(DenseLayer<T>)) && Is(first + 1, nameof(DenseLayer<T>))
            && Is(first + 2, nameof(LayerNormalizationLayer<T>)) ? first : null;
    }

    /// <inheritdoc/>
    /// <exception cref="InvalidDataException">The saved connector's hidden width is not the one this model was built with, or
    /// the saved connector's own layers disagree on it.</exception>
    private protected override void ValidateCheckpointBeforeRestore(Stream source)
    {
        base.ValidateCheckpointBeforeRestore(source);
        if (IsOnnxMode || ConnectorOptions is null) return;

        // A model the loader created itself takes the file's architecture, and with it whether a caller supplied the layers.
        var (architectureLayers, layers) = ReadSavedLayers(source);
        bool adopts = SerializedArchitectureAdoption.IsActive;
        if (adopts && architectureLayers >= 0 ? architectureLayers > 0 : Architecture.Layers is { Count: > 0 }) return;
        if (FindConnector(layers.Select(layer => layer.TypeName).ToList()) is not { } first) return;

        // The width sizes these two layers and no other. An input below 1 means the layer has no weights yet.
        int saved = layers[first].OutputShape[^1], read = layers[first + 1].InputShape[^1];
        if (read > 0 && read != saved)
            throw new InvalidDataException(
                $"The saved {GetType().Name} has a damaged connector: layer {first} ({layers[first].TypeName}) writes {saved} "
                + $"values, but layer {first + 1} ({layers[first + 1].TypeName}) reads {read}.");

        // The built connector counts, not the option: a caller can reuse the options with another ProjectionDim.
        if (adopts || _connectorLayer is not { } built) return;
        int wanted = Layers[built].GetOutputShape()[^1];
        if (saved != wanted)
            throw new InvalidDataException(
                $"The saved {GetType().Name} has a connector {saved} wide, but ProjectionDim is {wanted}. Create the model with "
                + $"ProjectionDim = {saved} and load the file into it. Models saved before that option set the width have 4 x VisionDim.");
    }

    /// <inheritdoc/>
    protected override void DeserializeNetworkSpecificData(BinaryReader reader)
    {
        base.DeserializeNetworkSpecificData(reader);
        if (IsOnnxMode || ConnectorOptions is not { } options) return;
        CaptureEncoderBoundary();
        if (_connectorLayer is not { } first) return;

        int saved = Layers[first].GetOutputShape()[^1];
        int stated = options.ProjectionDim;
        if (saved == stated) return;
        // A file from before the option was honored states another width than its connector has; the weights decide.
        options.ProjectionDim = saved;
        System.Diagnostics.Trace.TraceWarning(
            $"[AiDotNet] The saved {GetType().Name} states ProjectionDim = {stated}, but its connector is {saved} wide. "
            + $"ProjectionDim is now {saved}.");
    }

    /// <inheritdoc/>
    private protected override (Action Prepare, Action<bool> Finish)? BeginCheckpointGraphRebuild()
    {
        // Default _normalizePredictImages to false before ModelStateEnvelope.ReadOwned runs:
        // current checkpoints carry the serialized field and restore true during envelope read, while
        // pre-normalization legacy checkpoints (e.g., 0.236.1) lack the field and intentionally stay false
        // after Finish(true). Only a failed load (Finish(false)) rolls back to the pre-load value.
        bool previous = _normalizePredictImages;
        _normalizePredictImages = false;
        return (
            Prepare: static () => { },
            Finish: committed =>
            {
                if (!committed)
                    _normalizePredictImages = previous;
            });
    }

    /// <summary>
    /// The output of a loaded ONNX graph for an image, for models whose published language model is not implemented: they
    /// cannot answer in native mode, and a single-input graph never sees a prompt.
    /// </summary>
    /// <param name="image">The image.</param>
    /// <param name="prompt">The prompt the caller gave, or null.</param>
    /// <param name="method">The public method that was called, which the error names.</param>
    /// <exception cref="NotSupportedException">In native mode, or when a prompt is given in ONNX mode.</exception>
    private protected Tensor<T> RunAnswerGraph(Tensor<T> image, string? prompt,
        [System.Runtime.CompilerServices.CallerMemberName] string method = "")
    {
        if (image is null) throw new ArgumentNullException(nameof(image));
        if (OnnxModel is null)
            throw NotImplementedToPaper(method);
        if (!string.IsNullOrEmpty(prompt))
            throw new NotSupportedException(
                $"{ModelDisplayName} runs an ONNX graph that takes only the image, so the prompt would be ignored. "
                + "Pass no prompt to get the graph's output for the image.");
        return OnnxModel.Run(PreprocessImage(image));
    }

    /// <summary>The error of an answer method whose result would be made up, because the model's published architecture is
    /// not implemented.</summary>
    /// <param name="method">The method that was called.</param>
    private protected NotSupportedException NotImplementedToPaper(string method) => new(
        $"{ModelDisplayName}.{method} is not available: the model's published architecture is not implemented, so its result "
        + "would not be an answer of that model.");

    private string ModelDisplayName => GetType().Name.Split('`')[0];

    /// <inheritdoc/>
    protected override string? TrainingUnavailableReason =>
        IsOnnxMode ? OnnxTrainingUnavailableReason : base.TrainingUnavailableReason;

    /// <inheritdoc/>
    private protected override double? DefaultBaseOptimizerLearningRate =>
        Options is AiDotNet.Optimizers.IModelTrainingDefaults defaults ? defaults.LearningRate : null;

    /// <summary>
    /// Gets whether this model is running in ONNX inference mode.
    /// </summary>
    public bool IsOnnxMode =>
        OnnxImageEncoder is not null || OnnxTextEncoder is not null || OnnxModel is not null;

    /// <summary>
    /// Gets or sets the ONNX image encoder model (for dual-encoder architectures).
    /// </summary>
    protected OnnxModel<T>? OnnxImageEncoder { get; set; }

    /// <summary>
    /// Gets or sets the ONNX text encoder model (for dual-encoder architectures).
    /// </summary>
    protected OnnxModel<T>? OnnxTextEncoder { get; set; }

    /// <summary>
    /// Gets or sets the ONNX model (for single-model architectures).
    /// </summary>
    protected OnnxModel<T>? OnnxModel { get; set; }

    /// <summary>
    /// Initializes a new instance of the VisionLanguageModelBase class.
    /// </summary>
    /// <param name="architecture">The neural network architecture.</param>
    /// <param name="lossFunction">The loss function to use. If null, a classification task trains with the
    /// with-logits cross-entropy (the heads emit raw scores), and any other task with MSE.</param>
    /// <param name="maxGradNorm">Maximum gradient norm for gradient clipping.</param>
    protected VisionLanguageModelBase(
        NeuralNetworkArchitecture<T> architecture,
        ILossFunction<T>? lossFunction = null,
        double maxGradNorm = 1.0
    )
        : base(architecture, lossFunction ?? NeuralNetworkHelper<T>.GetDefaultLossForRawScoreHead(
            architecture, new MeanSquaredErrorLoss<T>()), maxGradNorm) { }

    /// <summary>
    /// Gets whether this network supports training.
    /// </summary>
    public override bool SupportsTraining => !IsOnnxMode;

    private protected override Tensor<T> PrepareDefaultTrainingForwardInput(Tensor<T> input)
    {
        if (!IsOnnxMode && TryGetImageNormalizationStats(out var mean, out var std))
        {
            return NormalizePredictInput(input, mean, std);
        }
        return input;
    }

    /// <summary>
    /// Preprocesses a raw image tensor for model input.
    /// </summary>
    /// <param name="image">Raw image tensor in [channels, height, width] or [height, width, channels] format.</param>
    /// <returns>Preprocessed image tensor suitable for model input.</returns>
    protected abstract Tensor<T> PreprocessImage(Tensor<T> image);

    /// <summary>
    /// Applies <see cref="PreprocessImage"/> during prediction when this model is configured for 3D image inputs
    /// and <paramref name="image"/> matches <c>[C,H,W]</c> or <c>[N,C,H,W]</c> with <c>C == ImageChannels</c>.
    /// Models whose native stack accepts post-patch-embedding token sequences forward non-image tensors unchanged.
    /// </summary>
    private protected Tensor<T> PreprocessPredictImage(Tensor<T> image)
    {
        if (image is null) throw new ArgumentNullException(nameof(image));
        if (Architecture.InputType == InputType.ThreeDimensional)
        {
            int channels = ImageChannels;
            if (channels > 0 && image.Length > 0 && (image.Rank == 3 || image.Rank == 4)
                && image.Shape[image.Rank == 4 ? 1 : 0] == channels)
            {
                return AdaptImageForTokenEncoder(PreprocessImage(image));
            }
        }

        if (TryGetImageNormalizationStats(out var mean, out var std)
            && !IsUntouchedDefaultNormalization(mean, std))
        {
            return NormalizePredictInput(image, mean, std);
        }

        return image;
    }

    private bool TryGetImageNormalizationStats(out double[]? mean, out double[]? std)
    {
        switch (Options)
        {
            case Generative.GenerativeVLMCoreOptions gen:
                mean = gen.ImageMean;
                std = gen.ImageStd;
                return true;
            case Foundational.FoundationalVLMOptions found:
                mean = found.ImageMean;
                std = found.ImageStd;
                return true;
            case Encoders.VisionEncoderOptions enc:
                mean = enc.ImageMean;
                std = enc.ImageStd;
                return true;
            case Encoders.ContrastiveEncoderOptions cont:
                mean = cont.ImageMean;
                std = cont.ImageStd;
                return true;
            default:
                mean = null;
                std = null;
                return false;
        }
    }

    /// <summary>
    /// Converts a 4D image tensor <c>[B, C, H, W]</c> to a 3D spatial token sequence <c>[B, H*W, C]</c>
    /// only when the model's own default stack (not caller-supplied <c>Architecture.Layers</c>) is
    /// configured for 3D image inputs and starts with a linear token projection (<see cref="DenseLayer{T}"/>)
    /// feeding transformer attention blocks (e.g. CoCa, GIT, PaLI), so <see cref="MultiHeadAttentionLayer{T}"/>
    /// receives <c>[B, seqLen, embedDim]</c> instead of a rank-4 image tensor.
    /// </summary>
    private protected Tensor<T> AdaptImageForTokenEncoder(Tensor<T> tensor)
    {
        if (Architecture.InputType == InputType.ThreeDimensional
            && Architecture.Layers is not { Count: > 0 }
            && tensor.Rank == 4 && ImageChannels > 0 && tensor._shape[1] == ImageChannels
            && Layers.Count > 1 && Layers[0] is DenseLayer<T>
            && Layers.Any(layer => layer is MultiHeadAttentionLayer<T>))
        {
            int batch = tensor._shape[0];
            int channels = tensor._shape[1];
            int height = tensor._shape[2];
            int width = tensor._shape[3];
            var nhwc = Engine.TensorPermute(tensor, new[] { 0, 2, 3, 1 });
            return Engine.Reshape(nhwc, new[] { batch, height * width, channels });
        }

        return tensor;
    }

    private static readonly double[] s_clipDefaultMean = [0.48145466, 0.4578275, 0.40821073];
    private static readonly double[] s_clipDefaultStd = [0.26862954, 0.26130258, 0.27577711];
    private static readonly double[] s_imageNetDefaultMean = [0.485, 0.456, 0.406];
    private static readonly double[] s_imageNetDefaultStd = [0.229, 0.224, 0.225];

    private static bool SequenceAlmostEqual(double[]? values, double[] expected)
    {
        if (values is null || values.Length != expected.Length)
            return false;
        for (int i = 0; i < expected.Length; i++)
        {
            if (Math.Abs(values[i] - expected[i]) > 1e-12)
                return false;
        }
        return true;
    }

    private static bool IsUntouchedDefaultNormalization(double[]? mean, double[]? std)
    {
        bool defaultClip = (mean is null || SequenceAlmostEqual(mean, s_clipDefaultMean))
            && (std is null || SequenceAlmostEqual(std, s_clipDefaultStd));
        bool defaultImageNet = (mean is null || SequenceAlmostEqual(mean, s_imageNetDefaultMean))
            && (std is null || SequenceAlmostEqual(std, s_imageNetDefaultStd));
        return defaultClip || defaultImageNet;
    }

    /// <summary>
    /// Normalizes image tensors channel-wise via <see cref="NormalizeImage"/> when this model is configured
    /// for 3D image inputs (<see cref="InputType.ThreeDimensional"/>) and <paramref name="input"/> matches
    /// <c>[C,H,W]</c> or <c>[N,C,H,W]</c> with <c>C == ImageChannels</c>. Non-image tensors (such as
    /// post-patch-embedding token sequences) are forwarded unchanged when <paramref name="mean"/> and
    /// <paramref name="std"/> carry untouched CLIP/ImageNet defaults, and normalized feature-wise along the
    /// last axis only when the caller explicitly configures custom statistics.
    /// </summary>
    private static readonly double[] s_clipMean = [0.48145466, 0.4578275, 0.40821073];
    private static readonly double[] s_clipStd = [0.26862954, 0.26130258, 0.27577711];
    private static readonly double[] s_imageNetMean = [0.485, 0.456, 0.406];
    private static readonly double[] s_imageNetStd = [0.229, 0.224, 0.225];

    private protected Tensor<T> NormalizePredictInput(
        Tensor<T> input,
        double[]? mean = null,
        double[]? std = null,
        bool featureOnly = false)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (input.Length == 0)
            return AdaptImageForTokenEncoder(input);

        int channels = ImageChannels;
        if (!featureOnly
            && (_normalizePredictImages || !IsUntouchedDefaultNormalization(mean, std))
            && Architecture.InputType == InputType.ThreeDimensional
            && channels > 0 && (input.Rank == 3 || input.Rank == 4)
            && input.Shape[input.Rank == 4 ? 1 : 0] == channels)
        {
            return AdaptImageForTokenEncoder(NormalizeImage(input, mean, std));
        }

        // Preserve exact historical Predict(image) parity when options carry untouched CLIP/ImageNet
        // defaults; apply feature-wise normalization when custom ImageMean / ImageStd are configured.
        if (IsUntouchedDefaultNormalization(mean, std))
            return featureOnly ? input : AdaptImageForTokenEncoder(input);

        var resolvedMean = mean ?? s_clipMean;
        var resolvedStd = std ?? s_clipStd;
        if (input.Rank >= 1 && resolvedMean.Length > 0 && resolvedStd.Length > 0)
        {
            for (int c = 0; c < resolvedMean.Length; c++)
            {
                if (double.IsNaN(resolvedMean[c]) || double.IsInfinity(resolvedMean[c]))
                    throw new ArgumentOutOfRangeException(nameof(mean), "Channel means must be finite.");
            }
            for (int c = 0; c < resolvedStd.Length; c++)
            {
                if (double.IsNaN(resolvedStd[c]) || double.IsInfinity(resolvedStd[c]) || resolvedStd[c] <= 0)
                    throw new ArgumentOutOfRangeException(nameof(std), "Channel standard deviations must be positive and finite.");
            }

            int lastDim = input.Shape[input.Rank - 1];
            if (lastDim > 0)
            {
                var expandedMean = new double[lastDim];
                var expandedStd = new double[lastDim];
                for (int d = 0; d < lastDim; d++)
                {
                    expandedMean[d] = resolvedMean[d % resolvedMean.Length];
                    expandedStd[d] = resolvedStd[d % resolvedStd.Length];
                }

                var featureShape = new int[input.Rank];
                for (int i = 0; i < input.Rank - 1; i++) featureShape[i] = 1;
                featureShape[input.Rank - 1] = lastDim;

                var meanTensor = Engine.TensorBroadcastTo(new Tensor<T>(ConversionsHelper.FromDoubles<T>(expandedMean), featureShape), input._shape);
                var stdTensor = Engine.TensorBroadcastTo(new Tensor<T>(ConversionsHelper.FromDoubles<T>(expandedStd), featureShape), input._shape);
                return Engine.TensorDivide(Engine.TensorSubtract(input, meanTensor), stdTensor);
            }
        }

        return input;
    }

    /// <summary>
    /// Postprocesses model output into the final result format.
    /// </summary>
    /// <param name="modelOutput">Raw output from the model.</param>
    /// <returns>Postprocessed output in the expected format.</returns>
    protected abstract Tensor<T> PostprocessOutput(Tensor<T> modelOutput);

    /// <summary>
    /// Normalizes each channel of each image using CLIP/OpenAI statistics by default.
    /// </summary>
    /// <param name="image">Image tensor in [C,H,W] or [N,C,H,W] layout with values in [0,1].</param>
    /// <param name="mean">Finite per-channel mean values.</param>
    /// <param name="std">Positive finite per-channel standard deviations.</param>
    /// <returns>Normalized image tensor.</returns>
    protected Tensor<T> NormalizeImage(Tensor<T> image, double[]? mean = null, double[]? std = null)
    {
        mean ??= [0.48145466, 0.4578275, 0.40821073]; // CLIP/OpenAI default
        std ??= [0.26862954, 0.26130258, 0.27577711];

        if (image is null) throw new ArgumentNullException(nameof(image));
        int channels = ImageChannels;
        if ((image.Rank != 3 && image.Rank != 4) || channels <= 0
            || image.Shape[image.Rank == 4 ? 1 : 0] != channels || image.Length == 0)
            throw new ArgumentException("Expected a nonempty [C,H,W] or [N,C,H,W] image with the model's channel count.", nameof(image));
        if (mean.Length != channels || std.Length != channels)
            throw new ArgumentException("Image normalization requires one mean and standard deviation per channel.");
        for (int c = 0; c < channels; c++)
        {
            if (double.IsNaN(mean[c]) || double.IsInfinity(mean[c]))
                throw new ArgumentOutOfRangeException(nameof(mean), "Channel means must be finite.");
            if (double.IsNaN(std[c]) || double.IsInfinity(std[c]) || std[c] <= 0)
                throw new ArgumentOutOfRangeException(nameof(std), "Channel standard deviations must be positive and finite.");
        }

        int[] channelShape = image.Rank == 4 ? [1, channels, 1, 1] : [channels, 1, 1];
        var meanTensor = Engine.TensorBroadcastTo(new Tensor<T>(ConversionsHelper.FromDoubles<T>(mean), channelShape), image._shape);
        var stdTensor = Engine.TensorBroadcastTo(new Tensor<T>(ConversionsHelper.FromDoubles<T>(std), channelShape), image._shape);
        return Engine.TensorDivide(Engine.TensorSubtract(image, meanTensor), stdTensor);
    }

    /// <summary>
    /// Computes cosine similarity between two embedding tensors.
    /// </summary>
    /// <param name="a">First embedding.</param>
    /// <param name="b">Second embedding.</param>
    /// <returns>Cosine similarity score in [-1, 1].</returns>
    protected T CosineSimilarity(Tensor<T> a, Tensor<T> b)
    {
        return NumOps.FromDouble(VectorHelper.CosineSimilarity(a.ToVector(), b.ToVector()));
    }

    /// <summary>
    /// Applies softmax to convert logits to probabilities.
    /// </summary>
    /// <param name="logits">Raw scores.</param>
    /// <returns>Probabilities that sum to 1.</returns>
    protected Tensor<T> Softmax(Tensor<T> logits)
    {
        if (logits.Length == 0)
            return new Tensor<T>(logits._shape);

        // Softmax over every element (not one axis). NaN logits are ignored when finding the max,
        // and when no finite or +inf logit exists the shift is zero, so exp(-inf) stays 0.
        var negInf = new Tensor<T>(logits._shape);
        negInf.Fill(NumOps.FromDouble(double.NegativeInfinity));
        T maxVal = Engine.TensorMaxValue(Engine.TensorWhere(Engine.TensorIsNan(logits), negInf, logits));
        if (!NumOps.GreaterThan(maxVal, NumOps.FromDouble(double.NegativeInfinity)))
            maxVal = NumOps.Zero;

        var result = Engine.TensorExp(Engine.TensorSubtractScalar(logits, maxVal));
        T sum = Engine.TensorSum(result);
        if (NumOps.GreaterThan(sum, NumOps.FromDouble(1e-8)))
            result = Engine.TensorDivideScalar(result, sum);

        return result;
    }

    /// <summary>
    /// L2-normalizes an embedding tensor.
    /// </summary>
    /// <param name="embedding">Embedding to normalize.</param>
    /// <returns>Unit-normalized embedding.</returns>
    protected Tensor<T> L2Normalize(Tensor<T> embedding)
    {
        T norm = NumOps.Sqrt(Engine.TensorSum(Engine.TensorMultiply(embedding, embedding)));
        if (NumOps.LessThan(norm, NumOps.FromDouble(1e-8)))
            return embedding;

        return Engine.TensorDivideScalar(embedding, norm);
    }

    /// <summary>
    /// Converts the first <paramref name="length"/> tokenizer ids into a rank-1 tensor of ids.
    /// </summary>
    /// <param name="tokenIds">Token ids produced by the tokenizer.</param>
    /// <param name="length">Number of leading ids to keep.</param>
    /// <returns>A [length] tensor holding the ids converted to <typeparamref name="T"/>.</returns>
    private protected static Tensor<T> TokenIdsToTensor(List<int> tokenIds, int length)
    {
        if (tokenIds is null) throw new ArgumentNullException(nameof(tokenIds));
        if (length <= 0)
            return new Tensor<T>([length]);

        return new Tensor<int>(new[] { length }, Vector<int>.FromList(tokenIds.GetRange(0, length))).Cast<T>();
    }

    /// <summary>
    /// Returns the position of the first maximum of <paramref name="values"/> (flattened), matching a
    /// scalar scan that starts at negative infinity and replaces the best only on a strictly greater value:
    /// NaN never wins, ties keep the lowest position, and -1 is returned when no value exceeds -infinity.
    /// </summary>
    /// <param name="values">Scores to search.</param>
    /// <returns>The first position holding the maximum, or -1 when there is none.</returns>
    private protected int FirstArgMax(Tensor<T> values)
    {
        int first = ArgExtremumSearch<T>.FirstIndex(Engine, values, largest: true, out T best);
        // Only a value strictly above -infinity wins.
        if (first < 0 || (NumOps.IsInfinity(best) && NumOps.LessThan(best, NumOps.Zero)))
            return -1;
        return first;
    }

    /// <summary>
    /// Reads a source cyclically: result[d] = source[d % source.Length] for d &lt; <paramref name="count"/>.
    /// </summary>
    /// <param name="source">Values to read (flattened).</param>
    /// <param name="count">Number of values to produce.</param>
    /// <returns>A [count] tensor.</returns>
    /// <exception cref="DivideByZeroException">The source is empty and <paramref name="count"/> is positive.</exception>
    private protected Tensor<T> CyclicTake(Tensor<T> source, int count)
    {
        if (count <= 0)
            return new Tensor<T>([count]);
        int n = source.Length;
        if (n == 0)
            throw new DivideByZeroException();
        var flat = source.Reshape([n]);
        if (count == n)
            return flat;
        int repeats = (count + n - 1) / n;
        var tiled = repeats == 1 ? flat : Engine.TensorTile(flat, [repeats]);
        return Engine.TensorSlice(tiled, [0], [count]);
    }


    /// <summary>
    /// Returns the flattened values truncated or zero-padded to exactly <paramref name="length"/> values.
    /// </summary>
    /// <param name="values">Values to fit.</param>
    /// <param name="length">Required length.</param>
    /// <returns>A [length] tensor.</returns>
    private protected Tensor<T> FitLength(Tensor<T> values, int length)
    {
        int n = values.Length;
        var flat = values.Reshape([n]);
        if (n == length)
            return flat;
        if (n > length)
            return Engine.TensorSlice(flat, [0], [length]);
        return Engine.TensorConcatenate([flat, new Tensor<T>([length - n])], 0);
    }


    /// <summary>
    /// Returns element <paramref name="index"/> of a sequence as a [1] tensor, so a per-step coefficient
    /// computed for all steps up front can scale a tensor through a broadcast multiply.
    /// </summary>
    /// <param name="values">Per-step values (read flattened).</param>
    /// <param name="index">Step index.</param>
    /// <returns>A [1] tensor.</returns>
    private protected Tensor<T> Pick(Tensor<T> values, int index) =>
        Engine.TensorSlice(values.Reshape([values.Length]), [index], [1]);

    /// <summary>
    /// Selects the <paramref name="k"/> highest-scoring eligible positions as a 1/0 mask: the same set a
    /// repeated "first strictly greater than -infinity" scan picks one at a time (higher scores first, ties
    /// broken by the lower position). NaN and -infinity scores are never selected.
    /// </summary>
    /// <param name="scores">Scores, shape [n].</param>
    /// <param name="eligible">Non-zero where a position may be selected, shape [n].</param>
    /// <param name="k">Maximum number of positions to select.</param>
    /// <returns>A [n] mask with 1 at selected positions.</returns>
    private protected Tensor<T> SelectTopKFirstIndex(Tensor<T> scores, Tensor<T> eligible, int k)
    {
        int n = scores.Length;
        var flat = scores.Reshape([n]);
        T negInfValue = NumOps.FromDouble(double.NegativeInfinity);
        var negInf = Tensor<T>.CreateDefault([n], negInfValue);
        var comparable = Engine.TensorWhere(Engine.TensorIsNan(flat), negInf, flat);
        comparable = Engine.TensorWhere(eligible.Reshape([n]), comparable, negInf);
        int available = Engine.TensorSum(Engine.TensorGreaterThan(comparable, negInfValue).Cast<int>());
        int take = Math.Min(k, available);
        if (take <= 0)
            return new Tensor<T>([n]);

        // tau = take-th largest score; everything above it is selected, then the lowest positions
        // holding exactly tau fill the remaining slots.
        T tau = Engine.TensorKthvalue(comparable, n - take + 1).Item1;
        var above = Engine.TensorGreaterThan(comparable, tau);
        int remaining = take - Engine.TensorSum(above.Cast<int>());
        var atTau = Engine.TensorEquals(comparable, tau);
        var tieRank = Engine.TensorCumSum(atTau, 0);
        var tiesTaken = Engine.TensorMultiply(atTau, Engine.TensorLessThan(tieRank, NumOps.FromDouble(remaining + 0.5)));
        return Engine.TensorAdd(above, tiesTaken);
    }

    /// <summary>
    /// Maps logits to token ids as <c>max(0, min(V - 1, (int)((tanh(x) + 1) / 2 * (V - 1))))</c>, with NaN
    /// mapping to 0 (the C# cast of NaN saturates below zero and is clamped up).
    /// </summary>
    /// <param name="logits">Logits.</param>
    /// <param name="vocabularySize">Number of visual tokens V.</param>
    /// <returns>Integer-valued token ids held as <typeparamref name="T"/>.</returns>
    private protected Tensor<T> QuantizeTanhTokens(Tensor<T> logits, int vocabularySize)
    {
        T half = NumOps.FromDouble(0.5);
        var unit = Engine.TensorAddScalar(Engine.TensorMultiplyScalar(Engine.TensorTanh(logits), half), half);
        var scaled = Engine.TensorMultiplyScalar(unit, NumOps.FromDouble(vocabularySize - 1));
        var sanitized = Engine.TensorWhere(
            Engine.TensorGreaterThan(AiDotNet.Helpers.TensorFiniteness.FiniteMask(Engine, scaled), NumOps.Zero),
            scaled,
            Engine.TensorZerosLike(scaled));
        var truncated = Engine.TensorTrunc(sanitized);
        return Engine.TensorClamp<T>(truncated, NumOps.Zero, NumOps.FromDouble(vocabularySize - 1));
    }

    /// <summary>
    /// Validates image/token settings used to derive patch sizes for native VLM layer factories.
    /// </summary>
    private protected static void ValidateVisualPatchOptions(int imageSize, int maxVisualTokens)
    {
        if (imageSize <= 0)
            throw new ArgumentOutOfRangeException(
                nameof(imageSize),
                imageSize,
                "ImageSize must be greater than 0."
            );
        if (maxVisualTokens <= 0)
            throw new ArgumentOutOfRangeException(
                nameof(maxVisualTokens),
                maxVisualTokens,
                "MaxVisualTokens must be greater than 0."
            );
    }

    /// <summary>
    /// Computes a patch size from an image size and target visual-token budget.
    /// </summary>
    private protected static int ComputeVisualPatchSize(
        int imageSize,
        int maxVisualTokens,
        bool roundUp = false
    )
    {
        ValidateVisualPatchOptions(imageSize, maxVisualTokens);
        double targetTokensPerSide = Math.Sqrt(maxVisualTokens);
        double patchSize = imageSize / targetTokensPerSide;
        return Math.Max(1, roundUp ? (int)Math.Ceiling(patchSize) : (int)patchSize);
    }

    /// <summary>
    /// Returns the layer count contributed by a standard transformer block.
    /// </summary>
    private protected static int TransformerBlockLayerCount(double dropoutRate) =>
        dropoutRate > 0 ? 6 : 5;

    /// <summary>
    /// Returns the layer count contributed by a cross-attention resampler block.
    /// </summary>
    private protected static int ResamplerBlockLayerCount(double dropoutRate) =>
        dropoutRate > 0 ? 8 : 7;

    /// <summary>
    /// Computes an encoder/decoder split boundary from repeated block counts.
    /// </summary>
    private protected static int ComputeVisionLanguageBoundary(
        int leadingLayerCount,
        int visionLayerCount,
        int visionBlockLayerCount,
        int auxiliaryBlockCount = 0,
        int auxiliaryBlockLayerCount = 0,
        int trailingLayerCount = 0
    )
    {
        if (leadingLayerCount < 0)
            throw new ArgumentOutOfRangeException(nameof(leadingLayerCount));
        if (visionLayerCount < 0)
            throw new ArgumentOutOfRangeException(nameof(visionLayerCount));
        if (visionBlockLayerCount < 0)
            throw new ArgumentOutOfRangeException(nameof(visionBlockLayerCount));
        if (auxiliaryBlockCount < 0)
            throw new ArgumentOutOfRangeException(nameof(auxiliaryBlockCount));
        if (auxiliaryBlockLayerCount < 0)
            throw new ArgumentOutOfRangeException(nameof(auxiliaryBlockLayerCount));
        if (trailingLayerCount < 0)
            throw new ArgumentOutOfRangeException(nameof(trailingLayerCount));

        return checked(
            leadingLayerCount
            + visionLayerCount * visionBlockLayerCount
            + auxiliaryBlockCount * auxiliaryBlockLayerCount
            + trailingLayerCount
        );
    }

    /// <summary>
    /// Verifies the computed encoder/decoder split is inside the current layer list.
    /// </summary>
    private protected void ValidateEncoderDecoderBoundary(int encoderLayerEnd)
    {
        if (encoderLayerEnd <= 0 || encoderLayerEnd > Layers.Count)
            throw new InvalidOperationException(
                $"Invalid encoder boundary {encoderLayerEnd} for {Layers.Count} layers."
            );
    }

    /// <summary>
    /// Gets the default loss function for this model.
    /// </summary>
    public override ILossFunction<T> DefaultLossFunction => LossFunction;

    // --- Dual-stream layer split (CLIP / SigLIP / BLIP / etc.) ---
    //
    // CLIP-style models concatenate vision-encoder + text-encoder layers into
    // a single LayerHelper.CreateDefaultOpenCLIPLayers() output. Walking that
    // sequentially is incorrect: visionEmbeddingDim ≠ textEmbeddingDim in the
    // OpenCLIP defaults, so vision-projection output mismatches text-encoder
    // input on the first text-encoder MultiHeadAttention. This base provides
    // the storage + accessors so subclasses' Predict / Train walk the vision
    // stack only, and EncodeText walks the text stack independently — mirrors
    // PyTorch / HuggingFace CLIPModel where vision_model and text_model are
    // separate nn.Modules instead of one concatenated list.

    /// <summary>
    /// Text-encoder layers, walked by <c>EncodeText</c> in subclasses.
    /// Lives outside <see cref="NeuralNetworkBase{T}.Layers"/> so the inherited
    /// forward / TrainWithTape paths operate on the vision-only stack.
    /// Surface to streaming-pool / weight-registry by overriding
    /// <see cref="NeuralNetworkBase{T}.GetExtraTrainableLayers"/> in the
    /// concrete subclass (e.g. via <see cref="EnumerateTextEncoderTrainableLayers"/>).
    /// </summary>
    protected readonly List<ILayer<T>> TextEncoderLayers = new List<ILayer<T>>();

    /// <summary>
    /// Splits an OpenCLIP-shaped layer factory output (vision pre-norm +
    /// N×vision-block + vision-projection + text pre-norm + N×text-block +
    /// text-projection) into the model's <see cref="NeuralNetworkBase{T}.Layers"/>
    /// list (vision portion) and <see cref="TextEncoderLayers"/> (text portion).
    /// </summary>
    /// <param name="allLayers">The combined factory output to split.</param>
    /// <param name="visionLayerCount">Count of vision-portion layers; for the
    /// standard OpenCLIP / SigLIP factory this is
    /// <c>2 + numVisionLayers × blockSize</c> where <c>blockSize = 5</c> at
    /// dropoutRate = 0 and <c>6</c> with dropout (the +2 is the pre-norm and
    /// the projection head).</param>
    protected void SplitDualStreamLayers(IEnumerable<ILayer<T>> allLayers, int visionLayerCount)
    {
        if (allLayers is null)
            throw new System.ArgumentNullException(nameof(allLayers));
        if (visionLayerCount < 0)
            throw new System.ArgumentOutOfRangeException(
                nameof(visionLayerCount),
                "visionLayerCount must be ≥ 0."
            );

        // Materialize once so we can validate before mutating Layers /
        // TextEncoderLayers. An oversized visionLayerCount that the
        // previous loop silently accepted (everything piles into Layers,
        // TextEncoderLayers stays empty) would surface as the same
        // class of "EncodeText silently degrades" bug the per-encoder
        // overrides try to prevent — fail fast here so a layer-factory
        // drift becomes an obvious construction error instead of a
        // runtime no-op.
        var layerList = allLayers as IList<ILayer<T>> ?? new List<ILayer<T>>(allLayers);
        if (visionLayerCount > layerList.Count)
            throw new System.ArgumentOutOfRangeException(
                nameof(visionLayerCount),
                $"visionLayerCount ({visionLayerCount}) exceeds the supplied layer sequence "
                    + $"({layerList.Count}). The supplied factory's layer count and the dual-stream "
                    + "split point have drifted apart — check the OpenCLIP-style block-size / layer-count "
                    + "math against the architecture's NumVisionLayers / DropoutRate."
            );

        for (int idx = 0; idx < layerList.Count; idx++)
        {
            if (idx < visionLayerCount)
                Layers.Add(layerList[idx]);
            else
                TextEncoderLayers.Add(layerList[idx]);
        }
    }

    /// <summary>
    /// Helper for subclasses overriding <see cref="NeuralNetworkBase{T}.GetExtraTrainableLayers"/>
    /// to surface their <see cref="TextEncoderLayers"/> to the base weight-registry walker.
    /// </summary>
    protected IEnumerable<LayerBase<T>?> EnumerateTextEncoderTrainableLayers()
    {
        foreach (var layer in TextEncoderLayers)
            if (layer is LayerBase<T> lb)
                yield return lb;
    }

    // --- Auxiliary-stream support (BLIP-2 / Q-Former / fusion VL models) ---
    //
    // Triple-stream architectures (vision encoder → Q-Former → decoder, or
    // vision + text + cross-modal fusion bridge) need MORE than the dual-stream
    // split. Subclasses register additional streams via
    // <see cref="RegisterAuxiliaryEncoderStream"/>; the base's auxiliary
    // enumerator walks them all so the inherited GetExtraTrainableLayers /
    // streaming-pool / weight-registry hooks stay correct without per-subclass
    // boilerplate.

    private readonly List<List<ILayer<T>>> _auxiliaryEncoderStreams = new List<List<ILayer<T>>>();

    /// <summary>
    /// Registers an auxiliary encoder stream that lives outside
    /// <see cref="NeuralNetworkBase{T}.Layers"/>. The base does NOT walk these
    /// in <c>Predict</c> / <c>TrainWithTape</c>; subclasses use them in their
    /// own forward methods (e.g. <c>GenerateFromImage</c> for Q-Former models,
    /// <c>FuseVisionAndText</c> for BridgeTower-style fusion). Registered
    /// streams are surfaced through
    /// <see cref="EnumerateAuxiliaryStreamTrainableLayers"/> so subclasses can
    /// override <see cref="NeuralNetworkBase{T}.GetExtraTrainableLayers"/>
    /// to yield from auxiliary + text streams in one call.
    /// </summary>
    /// <param name="stream">A non-null stream to register. Adds a reference,
    /// not a copy — subsequent mutations to <paramref name="stream"/> are
    /// visible.</param>
    protected void RegisterAuxiliaryEncoderStream(List<ILayer<T>> stream)
    {
        if (stream is null)
            throw new System.ArgumentNullException(nameof(stream));
        _auxiliaryEncoderStreams.Add(stream);
    }

    /// <summary>
    /// Iterates the registered auxiliary streams (Q-Former, decoder, fusion
    /// bridge, etc.) yielding each layer's <see cref="LayerBase{T}"/> view.
    /// Use alongside <see cref="EnumerateTextEncoderTrainableLayers"/> when
    /// the subclass owns BOTH a text encoder and additional streams.
    /// </summary>
    protected IEnumerable<LayerBase<T>?> EnumerateAuxiliaryStreamTrainableLayers()
    {
        foreach (var stream in _auxiliaryEncoderStreams)
        foreach (var layer in stream)
            if (layer is LayerBase<T> lb)
                yield return lb;
    }

    /// <summary>
    /// Combined helper that yields trainable-layer references for both the
    /// dual-stream <see cref="TextEncoderLayers"/> and any registered
    /// auxiliary streams. Most subclasses override
    /// <see cref="NeuralNetworkBase{T}.GetExtraTrainableLayers"/> to return
    /// this directly.
    /// </summary>
    protected IEnumerable<LayerBase<T>?> EnumerateAllAuxiliaryTrainableLayers()
    {
        foreach (var l in EnumerateTextEncoderTrainableLayers())
            yield return l;
        foreach (var l in EnumerateAuxiliaryStreamTrainableLayers())
            yield return l;
    }

    /// <summary>
    /// Surfaces the text-encoder and auxiliary streams to the parameter walk for EVERY subclass.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This used to be advice rather than behaviour: the helpers above existed and each subclass was
    /// expected to override <see cref="NeuralNetworkBase{T}.GetExtraTrainableLayers"/> itself to call
    /// one of them. Opt-in is the wrong default for this. A subclass that forgot kept working --
    /// nothing threw, nothing failed -- while its Q-Former, decoder, fusion bridge and text encoder
    /// were absent from ParameterCount, from GetParameters and from every checkpoint. That is the
    /// invisible failure this whole surface exists to make impossible.
    /// </para>
    /// <para>
    /// A subclass that already overrides this shadows it and is unaffected. One that needs a
    /// different set still overrides; it just no longer has to in order to be correct.
    /// </para>
    /// </remarks>
    protected override IEnumerable<LayerBase<T>?> GetExtraTrainableLayers()
        => EnumerateAllAuxiliaryTrainableLayers();

    /// <summary>
    /// Registers the learned prompt embedding of a model that fuses prompts (<see cref="PromptVocabularySize"/>), so
    /// it trains and is saved with the model. A subclass that overrides this calls the base first.
    /// </summary>
    protected override void RegisterComponents()
    {
        base.RegisterComponents();
        if (PromptEmbedding is { } promptEmbedding)
            RegisterParameterComponent("prompt-embedding", promptEmbedding);
    }

    /// <summary>
    /// Disposes of resources used by this model.
    /// </summary>
    /// <param name="disposing">True if disposing managed resources.</param>
    protected override void Dispose(bool disposing)
    {
        if (disposing)
        {
            OnnxImageEncoder?.Dispose();
            OnnxTextEncoder?.Dispose();
            OnnxModel?.Dispose();
        }
        base.Dispose(disposing);
    }
}
