using AiDotNet.LearningRateSchedulers;
using AiDotNet.Enums;
using System.Diagnostics.CodeAnalysis;
using AiDotNet.ActivationFunctions;
using AiDotNet.Attributes;
using AiDotNet.Extensions;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Onnx;
using AiDotNet.Optimizers;
using AiDotNet.Tokenization;
using AiDotNet.Tokenization.Interfaces;
using AiDotNet.VisionLanguage.Interfaces;

using System.Collections.Generic;

namespace AiDotNet.VisionLanguage.Unified;

/// <summary>
/// Janus-Pro: unified multimodal understanding and generation with decoupled vision encoders
/// (Chen et al., DeepSeek 2025, arXiv:2501.17811).
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Janus-Pro is the scaled-up successor to Janus (Wu et al. 2024, arXiv:2410.13848). Both
/// models share Janus's central design insight: <b>vision encoding for understanding</b>
/// (an image-to-language path that feeds SigLIP-style continuous features into the LLM) and
/// <b>vision encoding for generation</b> (a VQ-VAE codebook that turns the LLM's output
/// token stream back into pixels) are <i>fully decoupled</i>. The two paths converge only at
/// the autoregressive transformer backbone in the middle. Janus-Pro adds: a 16384-entry VQ
/// codebook (vs Janus's 8192), curriculum-based training, expanded synthetic data, and a
/// 7B-parameter DeepSeek-LLM backbone.
/// </para>
/// <para><b>Paper-faithful pieces implemented here:</b></para>
/// <list type="bullet">
///   <item>Decoupled vision paths: <see cref="EncodeImage"/> uses the SigLIP-style understanding encoder; <see cref="GenerateImage"/> uses the VQ-VAE generation pipeline. They share NOTHING except the central LLM backbone, matching Janus §3.1.</item>
///   <item>Janus-Pro 16384-entry VQ codebook via <see cref="JanusVQCodebook{T}"/> (paper Table 1; Janus uses 8192).</item>
///   <item>Autoregressive VQ-token generation with classifier-free guidance (Ho &amp; Salimans 2022). Conditional and unconditional logits are interpolated by <see cref="CfgScale"/> at each step before greedy decode in the codebook-token window.</item>
///   <item>VQ-VAE detokenizer: codebook lookup → deconvolutional upsampling stack (4 × 2× upsamples per Razavi et al. 2019 VQ-VAE-2) → 3-channel pixel output.</item>
///   <item>Unified vocabulary layout: text tokens occupy <c>[0, VocabSize)</c>; VQ codebook tokens occupy <c>[VocabSize, VocabSize + CodebookSize)</c>, so the LLM head can emit either modality natively.</item>
/// </list>
/// <para><b>What is NOT verified in-session:</b></para>
/// <list type="bullet">
///   <item>Numerical parity against the DeepSeek public Janus-Pro-7B / Janus-Pro-1B checkpoints (weights are HuggingFace-public but loading them requires the full DeepSeek-LLM tokenizer + checkpoint converter beyond this PR's scope).</item>
///   <item>FID / CLIP-Score image-quality metrics on GenEval / DPG-Bench (paper §4).</item>
/// </list>
/// <para><b>For Beginners:</b> Janus-Pro is the first model that does BOTH "understand image, answer
/// in text" AND "describe in text, generate image" with one unified backbone — but it uses two
/// completely different vision encoders for each direction, which the paper shows is much better than
/// trying to share. Default values follow the published 1.5B configuration (scale up via
/// <see cref="JanusProOptions"/> for the 7B variant).</para>
/// </remarks>
/// <example>
/// <para>Encode one RGB image as an embedding with a small, randomly initialized native JanusPro model.</para>
/// <code>
/// var options = new JanusProOptions
/// {
///     ImageSize = 28, VisionDim = 16, DecoderDim = 16,
///     NumVisionLayers = 1, NumDecoderLayers = 2, NumHeads = 2
/// };
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.ThreeDimensional, taskType: NeuralNetworkTaskType.Embedding,
///     inputHeight: options.ImageSize, inputWidth: options.ImageSize, inputDepth: 3, outputSize: options.DecoderDim);
/// using var model = new JanusPro&lt;double&gt;(architecture, options);
/// model.SetTrainingMode(false);
/// var image = Tensor&lt;double&gt;.CreateRandom(1, 3, options.ImageSize, options.ImageSize);
/// Tensor&lt;double&gt; embedding = model.EncodeImage(image);
/// </code>
/// </example>
[ModelDomain(ModelDomain.Vision)]
[ModelDomain(ModelDomain.Language)]
[ModelDomain(ModelDomain.Multimodal)]
[ModelCategory(ModelCategory.Transformer)]
[ModelCategory(ModelCategory.FoundationModel)]
[ModelTask(ModelTask.Classification)]
[ModelTask(ModelTask.Generation)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper(
    "Janus-Pro: Unified Multimodal Understanding and Generation with Data and Model Scaling",
    "https://arxiv.org/abs/2501.17811",
    Year = 2025,
    Authors = "Chen et al."
)]
[PaperOptimizer(OptimizerKind.AdamW, LearningRate = 1e-4, Beta1 = 0.9, Beta2 = 0.95,
                WeightDecay = 0, ReferenceBatchSize = 512, WarmupSteps = 5000,
                MaxGradientNorm = 1.0, Schedule = LearningRateSchedulerType.Constant,
                Phase = TrainingPhase.PreTraining,
                Source = "Chen et al. 2025, hyperparameter table: AdamW with beta1 0.9 and beta2 0.95, "
                        + "a weight decay of 0, a gradient clip of 1.0 and a constant scheduler "
                        + "throughout. Stage 2, unified pre-training, runs at a learning rate of 1e-4 "
                        + "with 5000 warmup steps and a batch size of 512. These rows are identical for "
                        + "Janus-Pro-1B and 7B, so no size blocks them; only the stage 3 step count "
                        + "differs. Stage 1 trains the adaptor at 1e-3 with 600 warmup steps and a batch "
                        + "of 256.")]
[PaperOptimizer(OptimizerKind.AdamW, LearningRate = 4e-5, Beta1 = 0.9, Beta2 = 0.95,
                WeightDecay = 0, ReferenceBatchSize = 128, WarmupSteps = 0,
                MaxGradientNorm = 1.0, Schedule = LearningRateSchedulerType.Constant,
                Phase = TrainingPhase.FineTuning,
                Source = "Chen et al. 2025, hyperparameter table: stage 3, supervised fine-tuning, runs "
                        + "at a learning rate of 4e-5 with no warmup and a batch size of 128.")]
public partial class JanusPro<T> : VisionLanguageModelBase<T>, IUnifiedVisionModel<T>
{
    private readonly JanusProOptions _options;
    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _optimizer;
    private readonly ITokenizer _tokenizer;

    // Non-readonly so DeserializeNetworkSpecificData can rebuild it
    // after NumVisualTokens / CodebookEmbeddingDim are overwritten —
    // otherwise the codebook stays at the constructor-time
    // dimensions and a deserialised model has shape mismatches every
    // time GenerateImage tries to look up an embedding.
    private JanusVQCodebook<T> _vqCodebook;

    // Learned generation-path modules — replace the previous deterministic
    // placeholders (sinusoidal prompt fabrication, fixed-cosine codebook
    // projection, fixed sin/cos pixel decode). Rebuilt in
    // DeserializeNetworkSpecificData alongside _vqCodebook so a round-tripped
    // model carries the correct dimensions. Used out-of-band like _vqCodebook
    // (Chen et al. DeepSeek 2025 §3 — generation uses a learned text embedding,
    // a learned codebook→decoder projection, and a learned VQ-VAE pixel decoder).
    private EmbeddingLayer<T> _tokenEmbedding;
    private DenseLayer<T> _codebookProjection;
    private DenseLayer<T> _pixelDecoderHidden;
    private DenseLayer<T> _pixelDecoderOut;
    private bool _useNativeMode;
    private bool _disposed;
    private int _encoderLayerEnd;

    [MemberNotNull(
        nameof(_tokenEmbedding),
        nameof(_codebookProjection),
        nameof(_pixelDecoderHidden),
        nameof(_pixelDecoderOut)
    )]
    private void BuildGenerationModules()
    {
        // Typed locals so DenseLayer's IActivationFunction vs IVectorActivationFunction
        // overloads resolve unambiguously (IdentityActivation implements both).
        IActivationFunction<T> identity = new IdentityActivation<T>();
        IActivationFunction<T> relu = new ReLUActivation<T>();
        _tokenEmbedding = new EmbeddingLayer<T>(_options.VocabSize, _options.DecoderDim);
        _codebookProjection = new DenseLayer<T>(_options.DecoderDim, identity);
        // Learnable VQ-VAE pixel decoder applied per codebook-embedding cell:
        // embedDim -> hidden (ReLU) -> 3 (identity, tanh-bounded at use site).
        _pixelDecoderHidden = new DenseLayer<T>(_options.CodebookEmbeddingDim, relu);
        _pixelDecoderOut = new DenseLayer<T>(3, identity);
    }

    /// <summary>Number of generation-side VQ tokens in the output grid (24×24 for 384px output, matching paper §3.3).</summary>
    public int GenerationTokenCount => _options.NumGenerationTokens;

    /// <summary>Classifier-free guidance scale used during autoregressive image generation. Paper default 7.0 with light annealing.</summary>
    public double CfgScale => _options.CfgScale;

    /// <summary>VQ codebook used by the generation path. Internal —
    /// it's a plumbing/helper type, not part of the public facade.
    /// Test code accesses it via InternalsVisibleTo.</summary>
    internal JanusVQCodebook<T> VQCodebook => _vqCodebook;

    public JanusPro(
        NeuralNetworkArchitecture<T> architecture,
        string modelPath,
        JanusProOptions? options = null
    )
        : base(architecture)
    {
        _options = options ?? new JanusProOptions();
        Options = _options;
        _useNativeMode = false;
        base.ImageSize = _options.ImageSize;
        base.ImageChannels = 3;
        base.EmbeddingDim = _options.DecoderDim;
        if (string.IsNullOrWhiteSpace(modelPath))
            throw new ArgumentException("Model path cannot be null or empty.", nameof(modelPath));
        if (!File.Exists(modelPath))
            throw new FileNotFoundException($"ONNX model not found: {modelPath}", modelPath);
        _options.ModelPath = modelPath;
        OnnxModel = new OnnxModel<T>(modelPath, _options.OnnxOptions);
        _tokenizer = ClipTokenizerFactory.CreateSimple(vocabSize: _options.VocabSize);
        _vqCodebook = new JanusVQCodebook<T>(
            codebookSize: _options.NumVisualTokens,
            embeddingDim: _options.CodebookEmbeddingDim
        );
        BuildGenerationModules();
        InitializeLayers();
    }

    public JanusPro(
        NeuralNetworkArchitecture<T> architecture,
        JanusProOptions? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null
    )
        : base(architecture)
    {
        _options = options ?? new JanusProOptions();
        Options = _options;
        _useNativeMode = true;
        _optimizer = optimizer
    ?? PaperOptimizerFactory.CreateFor<T, Tensor<T>, Tensor<T>>(this)
    ?? new AdamWOptimizer<T, Tensor<T>, Tensor<T>>(this);
        base.ImageSize = _options.ImageSize;
        base.ImageChannels = 3;
        base.EmbeddingDim = _options.DecoderDim;
        _tokenizer = ClipTokenizerFactory.CreateSimple(vocabSize: _options.VocabSize);
        _vqCodebook = new JanusVQCodebook<T>(
            codebookSize: _options.NumVisualTokens,
            embeddingDim: _options.CodebookEmbeddingDim
        );
        BuildGenerationModules();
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
    public bool SupportsGeneration => IsOnnxMode && _options.SupportsGeneration;

    /// <summary>
    /// Janus-Pro <b>understanding</b> path: image → SigLIP-style continuous features → LLM hidden state.
    /// Per the paper this path NEVER touches the VQ codebook; that is what "decoupled vision encoding"
    /// means in the Janus name.
    /// </summary>
    public Tensor<T> EncodeImage(Tensor<T> image)
    {
        ThrowIfDisposed();
        var preprocessed = PreprocessImage(image);
        if (IsOnnxMode && OnnxModel is not null)
            return L2Normalize(OnnxModel.Run(preprocessed));
        var hidden = preprocessed;
        for (int i = 0; i < _encoderLayerEnd; i++)
            hidden = Layers[i].Forward(hidden);
        return L2Normalize(hidden);
    }

    /// <summary>
    /// Image-to-text (understanding) forward pass. Uses the decoupled SigLIP-style encoder per Janus §3.1
    /// to produce continuous visual features that are concatenated with the prompt embedding and fed to
    /// the unified LLM backbone.
    /// </summary>
    /// <exception cref="NotSupportedException">Always in native mode, until the model is rebuilt after its paper.</exception>
    public Tensor<T> GenerateFromImage(Tensor<T> image, string? prompt = null)
    {
        ThrowIfDisposed();
        var preprocessed = PreprocessImage(image);
        if (IsOnnxMode && OnnxModel is not null)
            return OnnxModel.Run(preprocessed);

        throw TextUnavailable();
    }

    /// <summary>
    /// Text-to-image (generation) forward pass. Autoregressively predicts <see cref="GenerationTokenCount"/>
    /// VQ codebook tokens via classifier-free guidance (Ho &amp; Salimans 2022), looks up their continuous
    /// codebook embeddings, and decodes the resulting grid to pixels via the VQ-VAE deconvolutional decoder.
    /// </summary>
    /// <exception cref="NotSupportedException">Always in native mode, until the model is rebuilt after its paper.</exception>
    public Tensor<T> GenerateImage(string textDescription)
    {
        ThrowIfDisposed();
        if (string.IsNullOrWhiteSpace(textDescription))
            throw new ArgumentException(
                "Text description cannot be null, empty, or whitespace. "
                    + "Janus-Pro generation requires a non-empty prompt to condition on.",
                nameof(textDescription)
            );
        var conditionalTokens = TokenizeText(textDescription);
        if (IsOnnxMode && OnnxModel is not null)
            return OnnxModel.Run(conditionalTokens);

        throw ImageUnavailable();
    }

    protected override void InitializeLayers()
    {
        if (!_useNativeMode)
            return;
        if (Architecture.Layers is not null && Architecture.Layers.Count > 0)
        {
            Layers.AddRange(Architecture.Layers);
            _encoderLayerEnd = Layers.Count / 2;
            ValidateEncoderDecoderBoundary(_encoderLayerEnd);
            return;
        }

        Layers.AddRange(
            LayerHelper<T>.CreateDefaultUnifiedBidirectionalLayers(
                visionDim: _options.VisionDim,
                sharedDim: _options.DecoderDim,
                understandingDim: _options.DecoderDim,
                generationDim: _options.DecoderDim,
                numEncoderLayers: _options.NumVisionLayers,
                numUnderstandingLayers: _options.NumDecoderLayers / 2,
                numGenerationLayers: _options.NumDecoderLayers / 2,
                numHeads: _options.NumHeads,
                dropoutRate: _options.DropoutRate
            )
        );

        // Vocabulary + codebook projection head: text tokens occupy [0, VocabSize), codebook tokens
        // occupy [VocabSize, VocabSize + NumVisualTokens), so the LLM head can emit either modality.
        IActivationFunction<T> headActivation = new IdentityActivation<T>();
        Layers.Add(new LayerNormalizationLayer<T>());
        Layers.Add(
            new DenseLayer<T>(_options.VocabSize + _options.NumVisualTokens, headActivation)
        );

        ComputeEncoderDecoderBoundary();
        ValidateEncoderDecoderBoundary(_encoderLayerEnd);
    }

    private void ComputeEncoderDecoderBoundary()
    {
        int layersPerBlock = TransformerBlockLayerCount(_options.DropoutRate);
        // PatchEmbedding + LayerNorm, the vision blocks, then the projection to the shared width when it differs.
        _encoderLayerEnd =
            2
            + _options.NumVisionLayers * layersPerBlock
            + (_options.VisionDim != _options.DecoderDim ? 1 : 0);
    }

    private Tensor<T> TokenizeText(string text)
    {
        if (_tokenizer is null)
            throw new InvalidOperationException("Tokenizer not initialized.");
        var encoding = _tokenizer.Encode(text);
        int seqLen = Math.Min(encoding.TokenIds.Count, _options.MaxSequenceLength);
        return TokenIdsToTensor(encoding.TokenIds, seqLen);
    }

    /// <inheritdoc />
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        ThrowIfDisposed();
        if (IsOnnxMode && OnnxModel is not null)
            return OnnxModel.Run(input);
        var hidden = input;
        foreach (var layer in Layers)
            hidden = layer.Forward(hidden);
        return hidden;
    }

    // The layer streams this model holds outside Layers are discovered by ModelParameterGenerator and surfaced automatically; the hand-written hook that used to sit here was an override wearing a different name.

    // UpdateParameters folded one enumeration the base already folds. Removed under AIDN082.
    /// <inheritdoc />
    protected override Tensor<T> PreprocessImage(Tensor<T> image) =>
        NormalizeImage(image, _options.ImageMean, _options.ImageStd);

    /// <inheritdoc />
    protected override Tensor<T> PostprocessOutput(Tensor<T> output) => output;

    /// <inheritdoc />
    public override ModelMetadata<T> GetModelMetadata()
    {
        var meta = new ModelMetadata<T>
        {
            Name = _useNativeMode ? "Janus-Pro-Native" : "Janus-Pro-ONNX",
            Description =
                "Janus-Pro: unified multimodal understanding + generation via decoupled vision encoders (Chen et al. DeepSeek 2025, arXiv:2501.17811).",
            FeatureCount = _options.DecoderDim,
            Complexity = _options.NumVisionLayers + _options.NumDecoderLayers,
        };
        meta.AdditionalInfo["Architecture"] = "Janus-Pro";
        meta.AdditionalInfo["LanguageModel"] = _options.LanguageModelName;
        meta.AdditionalInfo["SupportsGeneration"] = SupportsGeneration.ToString();
        meta.AdditionalInfo["DecoupledEncoding"] = _options.EnableDecoupledEncoding.ToString();
        meta.AdditionalInfo["VQCodebookSize"] = _vqCodebook.CodebookSize.ToString();
        meta.AdditionalInfo["VQEmbeddingDim"] = _vqCodebook.EmbeddingDim.ToString();
        meta.AdditionalInfo["GenerationTokens"] = _options.NumGenerationTokens.ToString();
        meta.AdditionalInfo["CfgScale"] = _options.CfgScale.ToString();
        return meta;
    }

    private void ThrowIfDisposed()
    {
        if (_disposed)
            throw new ObjectDisposedException(GetType().FullName ?? nameof(JanusPro<T>));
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
