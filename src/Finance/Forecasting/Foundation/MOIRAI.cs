using AiDotNet.LearningRateSchedulers;
using System.IO;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Finance.Interfaces;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.Models;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Helpers;
using Microsoft.ML.OnnxRuntime;
using OnnxTensors = Microsoft.ML.OnnxRuntime.Tensors;

using AiDotNet.Finance.Base;
namespace AiDotNet.Finance.Forecasting.Foundation;

/// <summary>
/// MOIRAI (Masked EncOder-based UnIveRsAl TIme Series Foundation Model) implementation.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (typically double or float).</typeparam>
/// <remarks>
/// <para>
/// MOIRAI is Salesforce's universal time series foundation model that uses multi-scale
/// patching and masked encoder training for any-to-any forecasting. It can handle
/// different time series frequencies and domains without fine-tuning.
/// </para>
/// <para><b>For Beginners:</b> MOIRAI is designed to be truly universal:
///
/// <b>Multi-Scale Patching:</b>
/// Unlike single-patch models, MOIRAI uses multiple patch sizes simultaneously:
/// - Small patches (8 steps): Capture fine-grained, high-frequency patterns
/// - Medium patches (16, 32): Balance detail and context
/// - Large patches (64+): Capture long-term trends and seasonality
///
/// <b>Masked Encoder Architecture:</b>
/// During training, random patches are masked and the model learns to predict them.
/// This is similar to BERT's masked language modeling but for time series.
///
/// <b>Mixture of Distributions:</b>
/// For probabilistic forecasting, MOIRAI outputs a mixture of Gaussian distributions,
/// allowing it to model complex, multi-modal forecast uncertainties.
///
/// <b>Any-to-Any Forecasting:</b>
/// The same model can predict any horizon from any context length, making it
/// flexible for different forecasting scenarios.
/// </para>
/// <para>
/// <b>Reference:</b> Woo et al., "Unified Training of Universal Time Series Forecasting Transformers", 2024.
/// https://arxiv.org/abs/2402.02592
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a MOIRAI universal time series foundation model
/// // Multi-scale patching and masked encoder for any-to-any forecasting across domains
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.OneDimensional,
///     taskType: NeuralNetworkTaskType.Regression,
///     inputHeight: 512, inputWidth: 1, inputDepth: 1, outputSize: 24);
///
/// // Training mode with multi-scale masked encoder
/// var model = new MOIRAI&lt;double&gt;(architecture);
///
/// // ONNX inference mode with pre-trained model
/// var onnxModel = new MOIRAI&lt;double&gt;(architecture, "moirai_base.onnx");
/// </code>
/// </example>
[ModelDomain(ModelDomain.Finance)]
[ModelDomain(ModelDomain.TimeSeries)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.Transformer)]
[ModelCategory(ModelCategory.FoundationModel)]
[ModelTask(ModelTask.Forecasting)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Unified Training of Universal Time Series Forecasting Transformers", "https://arxiv.org/abs/2402.02592", Year = 2024, Authors = "Gerald Woo, Chenghao Liu, Akshat Kumar, Caiming Xiong, Silvio Savarese, Doyen Sahoo")]
[PaperOptimizer(OptimizerKind.AdamW, LearningRate = 1e-3, Beta1 = 0.9, Beta2 = 0.98,
                WeightDecay = 0.1, ReferenceBatchSize = 256, WarmupSteps = 10000,
                MinLearningRate = 0,
                Schedule = LearningRateSchedulerType.CosineAnnealing,
                Source = "Woo et al. 2024, Sec. 5: AdamW with a learning rate of 1e-3, weight decay "
                        + "1e-1, beta1 0.9 and beta2 0.98, warming up over the first 10,000 steps and "
                        + "cosine annealing thereafter, at a batch size of 256.")]
public partial class MOIRAI<T> : TimeSeriesFoundationModelBase<T>
{
    #region Execution Mode

    /// <summary>
    /// Indicates whether the model is running in native mode (true) or ONNX mode (false).
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> MOIRAI supports two execution modes:
    /// - Native mode: Full training and inference with gradients
    /// - ONNX mode: Inference-only using pretrained ONNX models
    /// </para>
    /// </remarks>
    private readonly bool _useNativeMode;

    #endregion

    
    #region Native Mode Fields

    /// <summary>
    /// Reference to the multi-scale embedding layer.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> The embedding layer converts multi-scale patches
    /// into a unified hidden representation that the transformer can process.
    /// </para>
    /// </remarks>
    private DenseLayer<T>? _embeddingLayer;

    /// <summary>
    /// References to the transformer attention layers.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> Each attention layer allows patches at different
    /// scales to exchange information, learning cross-scale dependencies.
    /// </para>
    /// </remarks>
    private List<MultiHeadAttentionLayer<T>>? _attentionLayers;

    /// <summary>
    /// Reference to the distribution output head.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> The output head produces mixture distribution
    /// parameters (weights, means, variances) for probabilistic forecasting.
    /// </para>
    /// </remarks>
    private DenseLayer<T>? _outputHead;

    #endregion

    #region Shared Fields

    /// <summary>
    /// The optimizer used for training the model.
    /// </summary>
    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _optimizer;

    /// <summary>
    /// The loss function used for training.
    /// </summary>
    private readonly ILossFunction<T> _lossFunction;
    private readonly MOIRAIOptions<T> _options;

    /// <summary>
    /// Context length for the input sequence.
    /// </summary>
    private int _contextLength;

    /// <summary>
    /// Forecast horizon for predictions.
    /// </summary>
    private int _forecastHorizon;

    /// <summary>
    /// Patch sizes for multi-scale patching.
    /// </summary>
    private int[] _patchSizes;

    /// <summary>
    /// Hidden dimension of the transformer.
    /// </summary>
    private int _hiddenDimension;

    /// <summary>
    /// Number of transformer layers.
    /// </summary>
    private int _numLayers;

    /// <summary>
    /// Number of attention heads.
    /// </summary>
    private int _numHeads;

    /// <summary>
    /// Intermediate size for FFN.
    /// </summary>
    private int _intermediateSize;

    /// <summary>
    /// Number of mixture components.
    /// </summary>
    private int _numMixtures;

    /// <summary>
    /// Dropout rate.
    /// </summary>
    private double _dropout;

    /// <summary>
    /// Mask ratio for training.
    /// </summary>
    private double _maskRatio;

    /// <summary>
    /// Number of input features.
    /// </summary>
    private int _numFeatures;

    /// <summary>
    /// Total number of patches across all scales.
    /// </summary>
    private int _totalPatches;

    /// <summary>
    /// Per-call counter that varies the masked-encoder pattern across training steps while keeping
    /// the sequence reproducible. See <see cref="ApplyRandomMasking"/>.
    /// </summary>
    private int _maskStepCounter;

    /// <summary>
    /// Model size variant.
    /// </summary>
    private FoundationModelSize _modelSize;

    // Moirai 2.0 fields
    private bool _useDecoderOnly;
    private int _numQuantiles;
    private int _multiTokenSteps;
    private int _v2PatchSize;

    #endregion

    #region IForecastingModel Properties

    /// <inheritdoc/>
    public override int SequenceLength => _contextLength;

    /// <inheritdoc/>
    public override int PredictionHorizon => _forecastHorizon;

    /// <inheritdoc/>
    public override int NumFeatures => _numFeatures;

    /// <inheritdoc/>
    public override int PatchSize => _patchSizes[0];

    /// <inheritdoc/>
    public override int Stride => _patchSizes[0];

    /// <inheritdoc/>
    public override bool IsChannelIndependent => true;

    /// <inheritdoc/>
    public override bool UseNativeMode => _useNativeMode;

    /// <summary>The published size this model is configured as.</summary>
    public FoundationModelSize ModelSize => _modelSize;

    /// <inheritdoc/>
    public override int MaxContextLength => _contextLength;

    /// <inheritdoc/>
    public override int MaxPredictionHorizon => _forecastHorizon;

    /// <summary>
    /// Gets the number of mixture components for distribution output.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> More mixture components can model more complex
    /// distributions but require more computation.
    /// </para>
    /// </remarks>
    public int NumMixtures => _numMixtures;

    /// <summary>
    /// Gets the array of patch sizes used for multi-scale patching.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> MOIRAI uses multiple patch sizes to capture
    /// patterns at different time scales.
    /// </para>
    /// </remarks>
    public int[] PatchSizes => _patchSizes;

    #endregion

    #region Constructors

    /// <summary>
    /// Initializes a new instance using an ONNX pretrained model.
    /// </summary>
    /// <param name="architecture">The neural network architecture configuration.</param>
    /// <param name="onnxModelPath">Path to the ONNX model file.</param>
    /// <param name="options">Configuration options for MOIRAI.</param>
    /// <param name="optimizer">Optional optimizer for fine-tuning.</param>
    /// <param name="lossFunction">Optional custom loss function.</param>
    /// <exception cref="ArgumentException">Thrown when onnxModelPath is null or empty.</exception>
    /// <exception cref="FileNotFoundException">Thrown when ONNX model file doesn't exist.</exception>
    /// <remarks>
    /// <para><b>For Beginners:</b> Use this constructor to load a pretrained MOIRAI model
    /// for fast inference. The model uses multi-scale patching for universal forecasting.
    /// </para>
    /// </remarks>
    public MOIRAI(
        NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath,
        MOIRAIOptions<T>? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture, lossFunction ?? new MeanSquaredErrorLoss<T>(), 1.0)
    {
        if (string.IsNullOrWhiteSpace(onnxModelPath))
            throw new ArgumentException("ONNX model path cannot be null or empty.", nameof(onnxModelPath));
        if (!File.Exists(onnxModelPath))
            throw new FileNotFoundException($"ONNX model not found: {onnxModelPath}");

        options ??= new MOIRAIOptions<T>();
        _options = options;
        Options = _options;

        _useNativeMode = false;
        OnnxModelPath = onnxModelPath;
        OnnxSession = new InferenceSession(onnxModelPath);

        _optimizer = optimizer
    ?? CreateRecipeOptimizer();
        _lossFunction = lossFunction ?? new MeanSquaredErrorLoss<T>();

        _contextLength = options.ContextLength;
        _forecastHorizon = options.ForecastHorizon;
        _patchSizes = options.PatchSizes;
        _hiddenDimension = options.HiddenDimension;
        _numLayers = options.NumLayers;
        _numHeads = options.NumHeads;
        _intermediateSize = options.IntermediateSize;
        _numMixtures = options.NumMixtures;
        _dropout = options.DropoutRate;
        _maskRatio = options.MaskRatio;
        _numFeatures = 1;
        _modelSize = options.ModelSize;
        _useDecoderOnly = options.UseDecoderOnly;
        _numQuantiles = options.NumQuantiles;
        _multiTokenSteps = options.MultiTokenSteps;
        _v2PatchSize = options.PatchSize;

        // Calculate total patches
        _totalPatches = 0;
        if (_useDecoderOnly)
        {
            // Moirai 2.0: single unified patch size
            _totalPatches = _contextLength / Math.Max(1, _v2PatchSize);
        }
        else
        {
            foreach (var patchSize in _patchSizes)
            {
                _totalPatches += _contextLength / Math.Max(1, patchSize);
            }
        }

        InitializeLayers();
    }

    /// <summary>
    /// Initializes a new instance in native mode for training.
    /// </summary>
    /// <param name="architecture">The neural network architecture configuration.</param>
    /// <param name="options">Configuration options for MOIRAI.</param>
    /// <param name="optimizer">Optional optimizer.</param>
    /// <param name="lossFunction">Optional custom loss function.</param>
    /// <exception cref="ArgumentNullException">Thrown when architecture is null.</exception>
    /// <remarks>
    /// <para><b>For Beginners:</b> Use this constructor to train MOIRAI from scratch
    /// or fine-tune on your specific time series data.
    /// </para>
    /// </remarks>
    public MOIRAI(NeuralNetworkArchitecture<T> architecture,
        MOIRAIOptions<T>? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture, lossFunction ?? new MeanSquaredErrorLoss<T>(), 1.0)
    {
        options ??= new MOIRAIOptions<T>();
        _options = options;
        Options = _options;

        _useNativeMode = true;

        // The paper recipe (Woo et al. 2024, Sec. 5): AdamW at 1e-3, betas 0.9/0.98, weight decay 0.1,
        // warmup then cosine, built from the [PaperOptimizer] declaration as the ONNX constructor already
        // does. This replaces a hand-built Adam pinned at 1e-6 with no schedule attached: its comment said
        // the schedule would ramp to 1e-3, but nothing ramped it, so the model barely trained (parameters
        // moved ~1e-4 in 20 steps and memorization stayed flat). The explosion that workaround guarded
        // against no longer reproduces: at 1e-3 the training loss falls 0.93 -> 0.55 over 20 steps.
        _optimizer = optimizer
            ?? CreateRecipeOptimizer();
        // Wire into the base train-optimizer slot so TrainWithTape uses our
        // configured Adam (initial lr=1e-6, ramping toward the paper's
        // headline lr=1e-3), not the framework default.
        SetBaseTrainOptimizer(_optimizer);
        _lossFunction = lossFunction ?? new MeanSquaredErrorLoss<T>();
        // Wire the loss into the base slot too. _lossFunction was assigned in both constructors
        // and never read, so a caller-supplied lossFunction was silently discarded and training
        // always used the framework default — the same dead-field shape as the optimizer above,
        // which IS wired. (This does not change the default objective: the fallback here and the
        // base default are both mean squared error.)
        SetLossFunction(_lossFunction);

        _contextLength = options.ContextLength;
        _forecastHorizon = options.ForecastHorizon;
        _patchSizes = options.PatchSizes;
        _hiddenDimension = options.HiddenDimension;
        _numLayers = options.NumLayers;
        _numHeads = options.NumHeads;
        _intermediateSize = options.IntermediateSize;
        _numMixtures = options.NumMixtures;
        _dropout = options.DropoutRate;
        _maskRatio = options.MaskRatio;
        _numFeatures = (options ??= new MOIRAIOptions<T>()).NumFeatures;
        _modelSize = options.ModelSize;
        _useDecoderOnly = options.UseDecoderOnly;
        _numQuantiles = options.NumQuantiles;
        _multiTokenSteps = options.MultiTokenSteps;
        _v2PatchSize = options.PatchSize;

        // Calculate total patches
        _totalPatches = 0;
        if (_useDecoderOnly)
        {
            _totalPatches = _contextLength / Math.Max(1, _v2PatchSize);
        }
        else
        {
            foreach (var patchSize in _patchSizes)
            {
                _totalPatches += _contextLength / Math.Max(1, patchSize);
            }
        }

        InitializeLayers();
    }

    #endregion

    #region Initialization

    /// <summary>
    /// Initializes the model layers based on configuration.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method sets up the multi-scale transformer
    /// architecture with all its components including embedding, attention,
    /// and distribution output layers.
    /// </para>
    /// </remarks>
    protected override void InitializeLayers()
    {
        if (Architecture.Layers is not null && Architecture.Layers.Count > 0)
        {
            Layers.AddRange(Architecture.Layers);
            ValidateCustomLayersWithOwnershipRollback(Layers);
        }
        else if (_useNativeMode)
        {
            Layers.AddRange(LayerHelper<T>.CreateDefaultMOIRAILayers(
                _contextLength, _forecastHorizon, _numFeatures,
                _patchSizes, _hiddenDimension, _numLayers, _numHeads,
                _intermediateSize, _numMixtures, _dropout));

            ExtractLayerReferences();
        }
    }

    /// <summary>
    /// Extracts references to key layers for efficient access during forward/backward pass.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> After creating all layers, we keep direct references
    /// to important ones so we can access them quickly during computation.
    /// </para>
    /// </remarks>
    private void ExtractLayerReferences()
    {
        _embeddingLayer = Layers.OfType<DenseLayer<T>>().FirstOrDefault();
        _attentionLayers = Layers.OfType<MultiHeadAttentionLayer<T>>().ToList();
        _outputHead = Layers.OfType<DenseLayer<T>>().LastOrDefault();
    }

    /// <summary>
    /// Validates that custom layers meet MOIRAI requirements.
    /// </summary>
    /// <param name="layers">The layers to validate.</param>
    /// <remarks>
    /// <para><b>For Beginners:</b> When using custom layers, we ensure they
    /// include the necessary components for multi-scale processing.
    /// </para>
    /// </remarks>
    protected override void ValidateCustomLayers(List<ILayer<T>> layers)
    {
        base.ValidateCustomLayers(layers);

        var attentionCount = layers.OfType<MultiHeadAttentionLayer<T>>().Count();
        if (attentionCount < 1)
        {
            throw new ArgumentException(
                "MOIRAI requires at least one MultiHeadAttentionLayer for cross-scale attention.");
        }
    }

    #endregion

    #region NeuralNetworkBase Overrides

    /// <inheritdoc/>
    public override bool SupportsTraining => _useNativeMode;

    /// <summary>
    /// Training-mode forward pass. Bypasses <see cref="Forecast"/>, which routes
    /// through <c>ExtractMedianFromQuantiles</c> / <c>ExpandToQuantiles</c> /
    /// <c>ExtractPointPredictions</c> — all of which build a fresh
    /// <c>new Tensor&lt;T&gt;</c> and write via <c>Data.Span[i]</c>, detaching
    /// the result from the gradient tape. The default
    /// <see cref="FinancialModelBase{T}.ForwardNativeForTraining"/> delegates to
    /// <c>Forecast</c>, which is correct for models whose Forecast IS a plain
    /// forward pass but wrong for MOIRAI: gradients couldn't flow back to any
    /// trainable parameter, so Adam saw all-zero grads, parameters stayed put,
    /// and every Training/Gradient/Memorization invariant failed
    /// (Training_ShouldChangeParameters, GradientFlow_ShouldBeNonZeroAndFinite,
    /// LossStrictlyDecreasesOnMemorizationTask — same root cause).
    /// </summary>
    /// <remarks>
    /// Per Woo et al. 2024 ("MOIRAI: A Time Series Foundation Model for
    /// Universal Forecasting"), the training objective is the loss on the raw
    /// quantile / mixture-distribution head output — NOT the extracted point
    /// median. The quantile-aware extraction is an inference-time projection
    /// for downstream consumers, not a training-loss target. So bypassing it
    /// for training is paper-correct too.
    /// </remarks>
    protected override Tensor<T> ForwardNativeForTraining(Tensor<T> input)
    {
        if (!_useNativeMode)
            throw new InvalidOperationException(
                "Training is only supported in native mode.");

        // The same per-series scaling as Forecast: the head sees the normalized window and its point forecast is
        // restored to the series' units, so the loss compares like with like.
        var normalized = NormalizeInstanceReversibly(input, out var mean, out var std);
        return DenormalizeInstance(ForwardHeadForTraining(normalized), mean, std);
    }

    private Tensor<T> ForwardHeadForTraining(Tensor<T> input)
    {
        // Decoder-only training mirrors the inference decoder-only path but
        // skips the non-tape-safe quantile expansion — Train computes loss
        // against point predictions, so the quantile spread (a learned offset
        // around the median in ExpandToQuantiles) doesn't affect the gradient
        // signal that reaches the mixture head's weight/mean parameters.
        if (_useDecoderOnly)
        {
            return ForwardDecoderOnlyForTraining(input);
        }

        // Tape-safe layer-stack forward. Mirrors ForwardDecoderOnly /
        // Forward but uses Engine.Reshape for rank adaptation so the
        // tape stays connected across each reshape (per
        // feedback_tensor_reshape_gradient memory: tensor.Reshape detaches,
        // Engine.Reshape preserves the gradient chain).
        Tensor<T> current = input;
        if (current.Rank == 1)
        {
            current = Engine.Reshape(current, new[] { 1, current.Length });
        }

        foreach (var layer in Layers)
        {
            current = layer.Forward(current);
        }

        // After the layer stack, `current` shape is either
        //   * [B, _numMixtures * 3]            — single per-batch mixture head, OR
        //   * [B, contextLength, _numMixtures * 3] — per-position mixture head
        //     (FeedForwardLayer applies on the last axis, so an [B, ctx, hiddenDim]
        //      tensor flows through the encoder stack and emerges as
        //      [B, ctx, numMixtures*3]).
        //
        // The training target shape is [B, forecastHorizon, 1] (Predict's output)
        // for the smoke-test contract. Bridge both ranks tape-safely:
        //   * Rank 3: the per-position mixture means of the latest horizon
        //     positions, the steps Forecast reads.
        //   * Rank 2: ExtractPointPredictionsTapeSafe — (1) reshape mixture
        //     params to (mixture, parameter) axes, (2) softmax the weight column
        //     so every weight stays on the tape, (3) weighted sum of means via
        //     ReduceSum / TensorMultiply (so every mean is a tape input too),
        //     (4) tile across horizon. Gradients flow through every mixture
        //     parameter the model emits.
        // A per-position head trains on the positions the forecast reads: its latest horizon steps, each with its own
        // mixture (ExtractPointPredictions and GenerateMixtureQuantiles read the same ones).
        if (current.Rank == 3)
        {
            return ExtractPerPositionPointPredictionsTapeSafe(current, _forecastHorizon);
        }
        if (current.Rank == 2)
        {
            current = ExtractPointPredictionsTapeSafe(current, _forecastHorizon);
        }

        return current;
    }

    /// <summary>
    /// Tape-safe equivalent of <see cref="ForwardDecoderOnly"/> used by
    /// <see cref="ForwardNativeForTraining"/> when <c>_useDecoderOnly</c> is true.
    /// Mirrors the inference layer-iteration but routes through
    /// <see cref="ExtractPointPredictionsTapeSafe"/> instead of the
    /// scalar-loop <see cref="ExpandToQuantiles"/> — quantile expansion
    /// isn't differentiable through scalar element access and isn't
    /// needed at training time since the loss is over point predictions.
    /// </summary>
    private Tensor<T> ForwardDecoderOnlyForTraining(Tensor<T> input)
    {
        Tensor<T> current = input;
        if (current.Rank == 1)
        {
            current = Engine.Reshape(current, new[] { 1, current.Length });
        }
        foreach (var layer in Layers)
        {
            current = layer.Forward(current);
        }
        // Mirror ForwardNativeForTraining's rank bridge: a per-position mixture
        // head emerges as rank-3 [B, seqLen, numMixtures*3]. Average the
        // per-position predictive distributions across the sequence axis to a
        // per-batch mixture summary (paper-faithful pooling, same as the encoder
        // training path) BEFORE extracting point predictions. Without this the
        // decoder-only path returned the raw [B, seqLen, numMixtures*3] head and
        // the MSE training loss threw a shape mismatch against the
        // [B, forecastHorizon, 1] target (e.g. [1,8,30] vs [1,4,1]).
        // Per-POSITION extraction. The previous body mean-pooled the sequence axis away and then
        // tiled a single scalar across the horizon, so the training output was identical at every
        // horizon step. That is not what MOIRAI does — Woo et al. 2024 emit a mixture distribution
        // PER timestep — and it makes the model structurally unable to fit horizon-varying targets:
        // a constant can only ever match the target's mean, so the loss floor is the target's
        // variance. That is exactly what the memorization probe saw (step-1 loss 0.0883 against a
        // uniform[0,1] target whose variance is 0.0833 — already at the floor on iteration one,
        // with nowhere to descend).
        if (current.Rank == 3)
        {
            return ExtractPerPositionPointPredictionsTapeSafe(current, _forecastHorizon);
        }
        if (current.Rank == 2)
        {
            current = ExtractPointPredictionsTapeSafe(current, _forecastHorizon);
        }
        return current;
    }

    /// <summary>
    /// Tape-safe per-position mixture-weighted-mean extraction: maps a rank-3
    /// <c>[B, seqLen, numMixtures*3]</c> head output to <c>[B, horizon, 1]</c> point predictions
    /// that VARY along the horizon, rather than one pooled scalar repeated.
    /// </summary>
    /// <remarks>
    /// Keeps the per-timestep predictive distributions the paper's head produces. When seqLen and
    /// the horizon differ the sequence is aligned by taking the most recent <c>horizon</c>
    /// positions (the forecast is anchored at the end of the context), or by repeating and
    /// trimming when the sequence is shorter than the horizon.
    /// </remarks>
    private Tensor<T> ExtractPerPositionPointPredictionsTapeSafe(Tensor<T> mixtureOutput, int horizon)
    {
        int b = mixtureOutput.Shape[0];
        int s = mixtureOutput.Shape[1];

        var reshaped = Engine.Reshape(mixtureOutput, new[] { b, s, _numMixtures, 3 });
        var weights = Engine.TensorSliceAxis(reshaped, 3, 0);            // [B, S, M]
        var means = Engine.TensorSliceAxis(reshaped, 3, 1);              // [B, S, M]
        var probs = Engine.Softmax(weights, axis: 2);                    // [B, S, M]
        var weighted = Engine.TensorMultiply(probs, means);              // [B, S, M]
        var perPosition = Engine.ReduceSum(weighted, new[] { 2 }, keepDims: true); // [B, S, 1]

        if (s == horizon)
            return perPosition;
        if (s > horizon)
            return Engine.TensorNarrow(perPosition, dim: 1, start: s - horizon, length: horizon);

        int repeats = (horizon + s - 1) / s;
        var tiled = Engine.TensorTile(perPosition, new[] { 1, repeats, 1 });
        return Engine.TensorNarrow(tiled, dim: 1, start: 0, length: horizon);
    }

    /// <summary>
    /// Tape-safe mixture-weighted-mean extraction of point predictions from a
    /// rank-2 mixture-head output. Differentiable replacement for the inference
    /// <see cref="ExtractPointPredictions"/> (which uses scalar
    /// <c>NumOps</c> + raw <c>tensor.Data.Span</c> indexing and so detaches
    /// from the autodiff tape).
    /// </summary>
    /// <param name="mixtureOutput">Layer-head output, shape <c>[B, _numMixtures * 3]</c>
    /// with interleaved (weight, mean, variance) triples per mixture.</param>
    /// <param name="horizon">Forecast horizon — the result is tiled along this axis.</param>
    /// <returns>Tensor of shape <c>[B, horizon, 1]</c>: the same weighted-mean point
    /// prediction repeated across every horizon step. Every mixture parameter on
    /// the tape participates in the result, so gradients reach the full head.</returns>
    private Tensor<T> ExtractPointPredictionsTapeSafe(Tensor<T> mixtureOutput, int horizon)
    {
        int b = mixtureOutput.Shape[0];

        // [B, _numMixtures * 3] → [B, _numMixtures, 3]
        var reshaped = Engine.Reshape(mixtureOutput, new[] { b, _numMixtures, 3 });

        // Split along the parameter axis (axis=2): weights @ index 0, means @ index 1.
        // Variance (index 2) intentionally unused — point prediction is mean only,
        // matching the inference ExtractPointPredictions semantics. Engine.TensorSliceAxis
        // SQUEEZES the indexed dim (codebase convention — see CRF /
        // DiTNoisePredictor usages), so [B, M, 3] sliced along axis 2 yields
        // rank-2 [B, M], not [B, M, 1].
        var weights = Engine.TensorSliceAxis(reshaped, 2, 0); // [B, _numMixtures]
        var means = Engine.TensorSliceAxis(reshaped, 2, 1);   // [B, _numMixtures]

        // Softmax over the mixture axis (axis=1 of the squeezed rank-2 tensor)
        // — turns the raw weight logits into mixture probabilities summing to 1.
        // Engine.Softmax preserves the tape (per
        // ActivationFunctions/SoftmaxActivation.cs).
        var probs = Engine.Softmax(weights, axis: 1); // [B, _numMixtures]

        // Weighted sum: ∑_m probs[m] * means[m] along the mixture axis.
        var weighted = Engine.TensorMultiply(probs, means);             // [B, _numMixtures]
        var pointPred = Engine.ReduceSum(weighted, new[] { 1 }, keepDims: true); // [B, 1]

        // Reintroduce the trailing feature dim and tile across horizon:
        // [B, 1] → [B, 1, 1] → [B, horizon, 1].
        var pointPredRank3 = Engine.Reshape(pointPred, new[] { b, 1, 1 });
        return Engine.TensorTile(pointPredRank3, new[] { 1, horizon, 1 });
    }

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the MOIRAI model, Predict produces predictions from input data. This is the main inference step of the MOIRAI architecture.
    /// </para>
    /// </remarks>
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        // Go through Forecast (which extracts point/median predictions from the
        // mixture/quantile head) so Predict's output shape matches what
        // FinancialModelBase.ForwardForTraining → Forecast produces during
        // tape training. Otherwise the smoke-test loss pair — Predict(input)
        // as target vs Forecast output as training forward — collides with
        // raw [1, horizon, numMixtures] vs extracted [horizon] shapes.
        // The native core reads its input as ONE series, so a [B, L, F] batch is forecast row by row (#2915). An ONNX
        // graph gets the whole batch, as before: it declares its own batch axis, which may be a fixed size.
        return _useNativeMode
            ? PredictEachRow(input, row => Forecast(row, quantiles: null))
            : Forecast(input, quantiles: null);
    }

    /// <inheritdoc/>
    /// <remarks>The masked-encoder variant trains on a randomly masked context; the decoder-only one on the raw context.</remarks>
    protected override (Tensor<T> Input, Tensor<T>? Target) PrepareTrainingPair(Tensor<T> input, Tensor<T>? target, long draw)
        => (_useDecoderOnly ? input : ApplyRandomMasking(input), target);
    // UpdateParameters restated the base verbatim; ModelBase routes it to SetParameters.
    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the MOIRAI model, GetModelMetadata performs a supporting step in the workflow. It keeps the MOIRAI architecture pipeline consistent.
    /// </para>
    /// </remarks>
    public override ModelMetadata<T> GetModelMetadata()
    {
        return new ModelMetadata<T>
        {
            AdditionalInfo = new Dictionary<string, object>
            {
                { "NetworkType", "MOIRAI" },
                { "ContextLength", _contextLength },
                { "ForecastHorizon", _forecastHorizon },
                { "PatchSizes", string.Join(",", _patchSizes) },
                { "TotalPatches", _totalPatches },
                { "HiddenDimension", _hiddenDimension },
                { "NumLayers", _numLayers },
                { "NumHeads", _numHeads },
                { "NumMixtures", _numMixtures },
                { "ModelSize", _modelSize.ToString() },
                { "UseNativeMode", _useNativeMode },
                { "ParameterCount", GetParameterCount() }
            },
            ModelDataProvider = () => _useNativeMode ? this.Serialize() : Array.Empty<byte>()
        };
    }

    /// <summary>
    /// Writes MOIRAI-specific configuration during serialization.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> Saves all the configuration needed to reconstruct this model.
    /// </para>
    /// </remarks>


    /// <summary>
    /// Reads MOIRAI-specific configuration during deserialization.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> Loads the configuration that was saved during serialization.
    /// </para>
    /// </remarks>


    #endregion

    #region IForecastingModel Implementation

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the MOIRAI model, Forecast produces predictions from input data. This is the main inference step of the MOIRAI architecture.
    /// </para>
    /// </remarks>
    protected override Tensor<T> ForecastCore(Tensor<T> historicalData, double[]? quantiles)
    {
        // The native core treats its input as ONE series, so a [B, L, F] batch is forecast row by row: one forecast
        // per row, each equal to that row's forecast alone (#3004 item 5).
        if (_useNativeMode && historicalData.Rank == 3 && historicalData.Shape[0] > 1)
            return PredictEachRow(historicalData, row => ForecastCore(row, quantiles));

        if (!_useNativeMode)
            return ForecastFromHead(ForecastOnnx(historicalData), quantiles);

        // Woo et al. 2024 (section 3.1) scale every series to zero mean and unit variance before patching and map the
        // forecast distribution back afterwards. The native head therefore works on the normalized window, and every
        // point forecast and quantile it yields is restored with the window's own mean and standard deviation (an
        // affine map with a positive scale carries quantiles to quantiles), so Forecast(a x + b) = a Forecast(x) + b.
        // The window is one series here (a batch was split into rows above), so it is scaled as one.
        var normalized = NormalizeSeriesReversibly(historicalData, out var mean, out var std);
        return DenormalizeInstance(ForecastFromHead(Forward(normalized), quantiles), mean, std);
    }

    private Tensor<T> ForecastFromHead(Tensor<T> output, double[]? quantiles)
    {
        if (_useDecoderOnly)
        {
            // Moirai 2.0: direct quantile output
            if (quantiles is not null && quantiles.Length > 0 && _numQuantiles > 1)
            {
                return ExtractRequestedQuantiles(output, _forecastHorizon, quantiles);
            }
            // Point forecast = median quantile (middle of the quantile output)
            return ExtractMedianFromQuantiles(output, _forecastHorizon);
        }

        // Moirai v1: mixture distribution output
        if (quantiles is not null && quantiles.Length > 0)
        {
            return GenerateMixtureQuantiles(output, _forecastHorizon, quantiles);
        }

        return ExtractPointPredictions(output, _forecastHorizon);
    }

    /// <summary>
    /// Extracts the median (point) forecast from the quantile output tensor.
    /// </summary>
    private Tensor<T> ExtractMedianFromQuantiles(Tensor<T> quantileOutput, int horizon)
    {
        var src = quantileOutput.ToArray();
        var dst = new T[horizon];
        T zero = NumOps.Zero;
        int medianIdx = _numQuantiles / 2; // Middle quantile ≈ median

        for (int t = 0; t < horizon; t++)
        {
            int idx = t * _numQuantiles + medianIdx;
            dst[t] = idx < src.Length ? src[idx] : zero;
        }

        return new Tensor<T>(new[] { 1, horizon, 1 }, new Vector<T>(dst));
    }

    /// <summary>
    /// Extracts specific quantile levels from the full quantile output.
    /// </summary>
    private Tensor<T> ExtractRequestedQuantiles(Tensor<T> quantileOutput, int horizon, double[] requestedQuantiles)
    {
        var bestIndices = new int[requestedQuantiles.Length];
        for (int rq = 0; rq < requestedQuantiles.Length; rq++)
        {
            double qLevel = requestedQuantiles[rq];
            int bestIdx = 0;
            double bestDist = double.MaxValue;
            for (int q = 0; q < _numQuantiles; q++)
            {
                double availableLevel = (q + 1.0) / (_numQuantiles + 1.0);
                double dist = Math.Abs(availableLevel - qLevel);
                if (dist < bestDist)
                {
                    bestDist = dist;
                    bestIdx = q;
                }
            }
            bestIndices[rq] = bestIdx;
        }

        var src = quantileOutput.ToArray();
        var dst = new T[horizon * requestedQuantiles.Length];
        T zero = NumOps.Zero;
        for (int t = 0; t < horizon; t++)
        {
            int rowBase = t * requestedQuantiles.Length;
            int srcBase = t * _numQuantiles;
            for (int rq = 0; rq < requestedQuantiles.Length; rq++)
            {
                int srcIdx = srcBase + bestIndices[rq];
                dst[rowBase + rq] = srcIdx < src.Length ? src[srcIdx] : zero;
            }
        }

        return new Tensor<T>(new[] { 1, horizon, requestedQuantiles.Length }, new Vector<T>(dst));
    }

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the MOIRAI model, AutoregressiveForecast produces predictions from input data. This is the main inference step of the MOIRAI architecture.
    /// </para>
    /// </remarks>
    public override Tensor<T> AutoregressiveForecast(Tensor<T> input, int steps)
    {
        var predictions = new List<Tensor<T>>();
        var currentInput = input;

        int stepsRemaining = steps;
        while (stepsRemaining > 0)
        {
            var prediction = Forecast(currentInput, null);
            predictions.Add(prediction);

            int stepsUsed = Math.Min(_forecastHorizon, stepsRemaining);
            stepsRemaining -= stepsUsed;

            if (stepsRemaining > 0)
            {
                currentInput = ShiftInputWithPredictions(currentInput, prediction, stepsUsed);
            }
        }

        return ConcatenatePredictions(predictions, steps);
    }

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the MOIRAI model, Evaluate performs a supporting step in the workflow. It keeps the MOIRAI architecture pipeline consistent.
    /// </para>
    /// </remarks>
    public override Dictionary<string, T> Evaluate(Tensor<T> predictions, Tensor<T> actuals)
    {
        var metrics = new Dictionary<string, T>();

        var (mse, mae, count) = MeanSquaredAndAbsoluteError(predictions, actuals);

        metrics["MSE"] = mse;
        metrics["MAE"] = mae;
        metrics["RMSE"] = NumOps.Sqrt(mse);

        return metrics;
    }

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the MOIRAI model, ApplyInstanceNormalization performs a supporting step in the workflow. It keeps the MOIRAI architecture pipeline consistent.
    /// </para>
    /// </remarks>
    public override Tensor<T> ApplyInstanceNormalization(Tensor<T> input)
        // Each series is scaled to zero mean and unit variance, (x - mean) / sqrt(var + 1e-5), as Forecast and the
        // training forward do (Woo et al. 2024, section 3.1). This returned its input unchanged.
        => NormalizeInstanceReversibly(input, out _, out _);

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the MOIRAI model, GetFinancialMetrics calculates evaluation metrics. This summarizes how the MOIRAI architecture is performing.
    /// </para>
    /// </remarks>
    public override Dictionary<string, T> GetFinancialMetrics()
    {
        T lastLoss = LastLoss is not null ? LastLoss : NumOps.Zero;

        return new Dictionary<string, T>
        {
            ["ContextLength"] = NumOps.FromDouble(_contextLength),
            ["ForecastHorizon"] = NumOps.FromDouble(_forecastHorizon),
            ["TotalPatches"] = NumOps.FromDouble(_totalPatches),
            ["HiddenDimension"] = NumOps.FromDouble(_hiddenDimension),
            ["NumLayers"] = NumOps.FromDouble(_numLayers),
            ["NumMixtures"] = NumOps.FromDouble(_numMixtures),
            ["LastLoss"] = lastLoss
        };
    }

    #endregion

    #region Forward/Backward Pass

    /// <summary>
    /// Performs the forward pass through the network.
    /// </summary>
    /// <param name="input">Input tensor.</param>
    /// <returns>Output tensor with distribution parameters (mixture for v1, quantiles for v2).</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> MOIRAI supports two architectures:
    /// - <b>v1 (masked encoder):</b> Multi-scale patches → masked transformer encoder → mixture distribution
    /// - <b>v2 (decoder-only):</b> Unified patches → causal decoder → quantile predictions with multi-token output
    /// The v2 decoder-only architecture uses causal attention (each position only sees previous
    /// positions) and predicts multiple future tokens at once.
    /// </para>
    /// </remarks>
    private Tensor<T> Forward(Tensor<T> input)
    {
        var current = input;

        if (_useDecoderOnly)
        {
            // Moirai 2.0: decoder-only with causal attention
            return ForwardDecoderOnly(current);
        }

        // Moirai v1: masked encoder
        foreach (var layer in Layers)
        {
            current = layer.Forward(current);
        }

        return current;
    }

    /// <summary>
    /// Decoder-only forward pass for Moirai 2.0.
    /// </summary>
    /// <remarks>
    /// <b>For Beginners:</b> The decoder-only architecture (like GPT) processes patches
    /// sequentially using causal attention. Each patch can only attend to earlier patches.
    /// After the transformer, a multi-token prediction head outputs multiple future steps
    /// per position, and a quantile head produces direct quantile forecasts.
    /// </remarks>
    private Tensor<T> ForwardDecoderOnly(Tensor<T> input)
    {
        var current = input;

        bool addedBatchDim = false;
        if (current.Rank == 1)
        {
            current = current.Reshape(new[] { 1, current.Length });
            addedBatchDim = true;
        }

        // Process through all layers (embedding + decoder transformer blocks + output head)
        foreach (var layer in Layers)
        {
            current = layer.Forward(current);
        }

        // For v2 with multi-token prediction: each position predicts _multiTokenSteps ahead
        // The output already has the right shape from the output head layers
        // Apply quantile expansion: replicate output for each quantile level
        if (_numQuantiles > 1)
        {
            var quantileOutput = ExpandToQuantiles(current);
            current = quantileOutput;
        }

        if (addedBatchDim && current.Rank == 2 && current.Shape[0] == 1)
            current = Engine.Reshape(current, new[] { current.Shape[1] });

        return current;
    }

    /// <summary>
    /// Expands point predictions to quantile forecasts by applying learned quantile offsets.
    /// </summary>
    private Tensor<T> ExpandToQuantiles(Tensor<T> pointOutput)
    {
        // For each forecast position, produce _numQuantiles quantile values
        // Quantile levels are evenly spaced: 1/(Q+1), 2/(Q+1), ..., Q/(Q+1)
        int forecastLen = Math.Min(pointOutput.Length, _forecastHorizon);
        if (forecastLen == 0 || _numQuantiles == 0)
            return new Tensor<T>(new[] { forecastLen * _numQuantiles });

        var pts = Engine.Reshape(
            Engine.TensorNarrow(pointOutput.Reshape(new[] { pointOutput.Length }), 0, 0, forecastLen),
            new[] { forecastLen, 1 });
        var spread = Engine.TensorMax(
            Engine.TensorMultiplyScalar(Engine.TensorAbs(pts), NumOps.FromDouble(0.1)),
            NumOps.FromDouble(0.01));
        var offsetsData = new double[_numQuantiles];
        for (int q = 0; q < _numQuantiles; q++)
        {
            double qLevel = (q + 1.0) / (_numQuantiles + 1.0);
            offsetsData[q] = (qLevel - 0.5) * 2.0;
        }
        var offsets = new Tensor<T>(new[] { 1, _numQuantiles }, new Vector<T>(Array.ConvertAll(offsetsData, NumOps.FromDouble)));
        return Engine.TensorAdd(pts, Engine.TensorMultiply(spread, offsets))
            .Reshape(new[] { forecastLen * _numQuantiles });
    }

    /// <summary>
    /// Performs ONNX-based inference for forecasting.
    /// </summary>
    /// <param name="input">Input tensor with historical data.</param>
    /// <returns>Forecast tensor with predictions.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> ONNX Runtime provides optimized inference
    /// for pretrained models. This method converts tensors to ONNX format,
    /// runs inference, and converts results back.
    /// </para>
    /// </remarks>
    protected override Tensor<T> ForecastOnnx(Tensor<T> input)
    {
        if (OnnxSession is null)
        {
            throw new InvalidOperationException("ONNX session not initialized.");
        }

        // Convert input to ONNX tensor format
        var inputData = ConvertToFloatArray(input);
        var onnxInput = new OnnxTensors.DenseTensor<float>(inputData, input._shape);

        // Get input name from model
        var inputMeta = OnnxSession.InputMetadata;
        var inputName = inputMeta.Keys.First();

        // Run inference
        var inputs = new List<NamedOnnxValue>
        {
            NamedOnnxValue.CreateFromTensor(inputName, onnxInput)
        };

        using var results = OnnxSession.Run(inputs);
        var outputTensor = results.First().AsTensor<float>();

        // Convert back to our tensor type
        return ConvertFromOnnxTensor(outputTensor);
    }

    #endregion

    #region Model-Specific Processing

    /// <summary>
    /// Applies random masking to input for masked encoder training.
    /// </summary>
    /// <param name="input">Input tensor.</param>
    /// <returns>Masked input tensor.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> During training, we randomly mask some patches
    /// and train the model to predict them. This self-supervised approach
    /// helps the model learn robust representations of time series patterns.
    /// </para>
    /// </remarks>
    private Tensor<T> ApplyRandomMasking(Tensor<T> input)
    {
        var masked = new Tensor<T>(input._shape);
        // Reproducible-but-varying mask per step: seed off the configured seed plus a per-call
        // counter, so the mask sequence is deterministic across runs yet still sweeps different
        // patches so the encoder learns the full masked objective. Mirrors MGTSD's train-step
        // seeding in this same folder.
        //
        // This previously called RandomHelper.CreateSecureRandom(), which is UNSEEDED — so MOIRAI
        // ignored its own Seed option entirely and no training run was reproducible. It also
        // constructed a fresh cryptographic RNG on every Train call. The non-determinism surfaced
        // on the J-M shard as LossStrictlyDecreasesOnMemorizationTask failing (step 1 = 0.088,
        // step 20 = 0.161): the memorization probe trains repeatedly on ONE fixed pair, but a
        // re-randomized mask each step means the model never sees the same input twice, so the
        // loss wanders instead of descending.
        int maskSeed = _options.Seed ?? Architecture?.RandomSeed ?? 12345;
        var rand = RandomHelper.CreateSeededRandom(maskSeed + _maskStepCounter);
        _maskStepCounter++;

        // Copy input data
        input.Data.Span.Slice(0, input.Length).CopyTo(masked.Data.Span);

        // Apply masking based on mask ratio
        int numPatches = _totalPatches;
        int numToMask = (int)(numPatches * _maskRatio);

        var patchIndices = Enumerable.Range(0, numPatches).ToList();
        for (int i = 0; i < numToMask && patchIndices.Count > 0; i++)
        {
            int idx = rand.Next(patchIndices.Count);
            int patchIdx = patchIndices[idx];
            patchIndices.RemoveAt(idx);

            // Mask this patch (set to zero or learned mask token)
            int patchStart = patchIdx * _hiddenDimension;
            for (int j = 0; j < _hiddenDimension && patchStart + j < masked.Length; j++)
            {
                masked.Data.Span[patchStart + j] = NumOps.Zero;
            }
        }

        return masked;
    }

    /// <summary>
    /// Extracts point predictions from mixture distribution parameters.
    /// </summary>
    /// <param name="mixtureOutput">Output tensor with mixture parameters.</param>
    /// <param name="horizon">Forecast horizon.</param>
    /// <returns>Point predictions tensor.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> The mixture output contains weights, means, and variances
    /// for each mixture component. The point prediction is the weighted average of means.
    /// </para>
    /// </remarks>
    private Tensor<T> ExtractPointPredictions(Tensor<T> mixtureOutput, int horizon)
    {
        var result = new Tensor<T>(new[] { 1, horizon, 1 });
        int paramsPerStep = _numMixtures * 3; // weight, mean, variance per mixture

        if (horizon > 0 && _numMixtures > 0 && mixtureOutput.Length >= horizon * paramsPerStep)
        {
            // Every step has all its mixtures: sum_m exp(w_m) mu_m / sum_m exp(w_m), left as the plain sum
            // where the total weight is not positive.
            using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
            var grid = Engine.Reshape(
                Engine.TensorNarrow(Engine.Reshape(mixtureOutput.Contiguous(), new[] { mixtureOutput.Length }), 0,
                    LatestMixtureStepsOffset(mixtureOutput.Length, horizon), horizon * paramsPerStep),
                new[] { horizon, _numMixtures, 3 });
            var expWeight = Engine.TensorExp(Engine.TensorNarrow(grid, 2, 0, 1).Contiguous());
            var means = Engine.TensorNarrow(grid, 2, 1, 1).Contiguous();
            var weightedSum = Engine.ReduceSum(Engine.TensorMultiply(expWeight, means), new[] { 1, 2 }, false);
            var totalWeight = Engine.ReduceSum(expWeight, new[] { 1, 2 }, false);
            var positive = Engine.TensorGreaterThan(totalWeight, NumOps.Zero);
            var normalized = Engine.TensorDivide(
                weightedSum, Engine.TensorWhere(positive, totalWeight, Engine.TensorFullLike(totalWeight, NumOps.One)));
            return Engine.Reshape(Engine.TensorWhere(positive, normalized, weightedSum), new[] { 1, horizon, 1 });
        }

        // Some steps lack mixture parameters: accumulate only the ones present, as before.
        var flat = Array.ConvertAll(mixtureOutput.ToArray(), NumOps.ToDouble);
        var outVals = new double[horizon];
        for (int t = 0; t < horizon; t++)
        {
            double weightedMean = 0.0;
            double totalWeight = 0.0;

            for (int m = 0; m < _numMixtures; m++)
            {
                int baseIdx = t * paramsPerStep + m * 3;
                if (baseIdx + 1 < flat.Length)
                {
                    double expWeight = Math.Exp(flat[baseIdx]);
                    weightedMean += expWeight * flat[baseIdx + 1];
                    totalWeight += expWeight;
                }
            }

            if (totalWeight > 0.0)
            {
                weightedMean /= totalWeight;
            }

            outVals[t] = weightedMean;
        }

        return new Tensor<T>(new[] { 1, horizon, 1 }, new Vector<T>(Array.ConvertAll(outVals, NumOps.FromDouble)));
    }

    /// <summary>
    /// The quantiles of each forecast step's Gaussian mixture.
    /// </summary>
    /// <param name="mixtureOutput">Output tensor with mixture parameters.</param>
    /// <param name="horizon">Forecast horizon.</param>
    /// <param name="quantiles">Quantile levels to compute.</param>
    /// <returns>Quantile predictions tensor.</returns>
    /// <remarks>
    /// <para>
    /// The q-quantile of sum_m w_m N(mu_m, s_m^2) is the root of sum_m w_m Phi((x - mu_m) / s_m) = q, found by bisection
    /// to the resolution of a double. That is a deterministic function of the mixture, so two identical calls agree.
    /// This used to take the empirical quantiles of 1,000 draws from an unseeded generator: two identical calls
    /// differed by up to 0.2 and missed the exact quantile by up to 0.1.
    /// </para>
    /// <para>The steps are the latest <paramref name="horizon"/> positions the head emits, the ones next to the
    /// forecast, as <see cref="ExtractPointPredictions"/> reads them.</para>
    /// </remarks>
    private Tensor<T> GenerateMixtureQuantiles(Tensor<T> mixtureOutput, int horizon, double[] quantiles)
    {
        var outVals = new double[horizon * quantiles.Length];
        int paramsPerStep = _numMixtures * 3;
        int offset = LatestMixtureStepsOffset(mixtureOutput.Length, horizon);
        var headFlat = Array.ConvertAll(mixtureOutput.Contiguous().ToArray(), NumOps.ToDouble);
        var weights = new double[_numMixtures];
        var means = new double[_numMixtures];
        var scales = new double[_numMixtures];

        for (int t = 0; t < horizon; t++)
        {
            int present = 0;
            for (int m = 0; m < _numMixtures; m++)
            {
                int baseIdx = offset + t * paramsPerStep + m * 3;
                if (baseIdx + 2 < headFlat.Length)
                {
                    weights[m] = headFlat[baseIdx];
                    means[m] = headFlat[baseIdx + 1];
                    scales[m] = Math.Sqrt(Math.Max(0.01, Math.Exp(headFlat[baseIdx + 2])));
                    present++;
                }
                else
                {
                    weights[m] = double.NegativeInfinity;
                    means[m] = 0.0;
                    scales[m] = 1.0;
                }
            }

            for (int q = 0; q < quantiles.Length; q++)
            {
                outVals[t * quantiles.Length + q] = present == 0 ? 0.0 : MixtureQuantile(weights, means, scales, quantiles[q]);
            }
        }

        return new Tensor<T>(new[] { 1, horizon, quantiles.Length }, new Vector<T>(Array.ConvertAll(outVals, NumOps.FromDouble)));
    }

    /// <summary>The q-quantile of the Gaussian mixture with softmax(<paramref name="logits"/>) weights.</summary>
    private static double MixtureQuantile(double[] logits, double[] means, double[] scales, double q)
    {
        if (double.IsNaN(q) || q < 0.0 || q > 1.0)
            throw new ArgumentOutOfRangeException(nameof(q), "Quantile levels must be in [0, 1].");
        if (q == 0.0) return double.NegativeInfinity;
        if (q == 1.0) return double.PositiveInfinity;

        double maxLogit = double.NegativeInfinity;
        for (int m = 0; m < logits.Length; m++) maxLogit = Math.Max(maxLogit, logits[m]);
        var weights = new double[logits.Length];
        double total = 0.0;
        for (int m = 0; m < logits.Length; m++)
        {
            weights[m] = double.IsNegativeInfinity(logits[m]) ? 0.0 : Math.Exp(logits[m] - maxLogit);
            total += weights[m];
        }

        double lo = double.PositiveInfinity, hi = double.NegativeInfinity;
        for (int m = 0; m < logits.Length; m++)
        {
            weights[m] /= total;
            if (weights[m] <= 0.0) continue;
            lo = Math.Min(lo, means[m] - (40.0 * scales[m]));
            hi = Math.Max(hi, means[m] + (40.0 * scales[m]));
        }

        for (int iteration = 0; iteration < 2000; iteration++)
        {
            double mid = 0.5 * (lo + hi);
            if (mid <= lo || mid >= hi) break;
            double cdf = 0.0;
            for (int m = 0; m < weights.Length; m++)
            {
                if (weights[m] > 0.0) cdf += weights[m] * StatisticalSpecialFunctions.NormalCdf((mid - means[m]) / scales[m]);
            }

            if (cdf < q) lo = mid;
            else hi = mid;
        }

        return 0.5 * (lo + hi);
    }

    /// <summary>
    /// Where the latest <paramref name="horizon"/> steps of a per-position mixture head start: a head that emits one
    /// mixture per context position is read at its last positions, the ones adjacent to the forecast, not its first.
    /// </summary>
    private int LatestMixtureStepsOffset(int headLength, int horizon)
    {
        int paramsPerStep = _numMixtures * 3;
        if (paramsPerStep <= 0) return 0;
        int positions = headLength / paramsPerStep;
        return positions > horizon ? (positions - horizon) * paramsPerStep : 0;
    }

    /// <summary>
    /// Shifts input tensor by appending predictions and removing oldest values.
    /// </summary>
    /// <param name="input">Original input tensor.</param>
    /// <param name="predictions">Predictions to append.</param>
    /// <param name="stepsUsed">Number of prediction steps to use.</param>
    /// <returns>Shifted input tensor.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> For autoregressive forecasting, we need to update
    /// the input with predictions so we can forecast further into the future.
    /// </para>
    /// </remarks>
    protected override Tensor<T> ShiftInputWithPredictions(Tensor<T> input, Tensor<T> predictions, int stepsUsed)
    {
        var result = new Tensor<T>(input._shape);
        int contextLen = _contextLength;

        // Shift old values left
        for (int i = 0; i < contextLen - stepsUsed; i++)
        {
            result.Data.Span[i] = input.Data.Span[i + stepsUsed];
        }

        // Append predictions
        for (int i = 0; i < stepsUsed && i < predictions.Length; i++)
        {
            result.Data.Span[contextLen - stepsUsed + i] = predictions.Data.Span[i];
        }

        return result;
    }

    /// <summary>
    /// Concatenates multiple prediction tensors into a single tensor.
    /// </summary>
    /// <param name="predictions">List of prediction tensors.</param>
    /// <param name="totalSteps">Total number of steps to include.</param>
    /// <returns>Concatenated predictions tensor.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> When doing autoregressive forecasting in chunks,
    /// we need to combine all the predictions into one final result.
    /// </para>
    /// </remarks>
    protected override Tensor<T> ConcatenatePredictions(List<Tensor<T>> predictions, int totalSteps)
    {
        var result = new Tensor<T>(new[] { 1, totalSteps, 1 });
        int position = 0;

        foreach (var pred in predictions)
        {
            int toCopy = Math.Min(pred.Length, totalSteps - position);
            if (toCopy > 0)
            {
                pred.Data.Span.Slice(0, toCopy).CopyTo(result.Data.Span.Slice(position, toCopy));
            }
            position += toCopy;
        }

        return result;
    }

    #endregion

    #region Helper Methods

    /// <summary>
    /// Converts tensor to float array for ONNX compatibility.
    /// </summary>
    /// <param name="tensor">Input tensor.</param>
    /// <returns>Float array.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> ONNX Runtime works with float arrays,
    /// so we need to convert our generic tensor data to floats.
    /// </para>
    /// </remarks>
    private float[] ConvertToFloatArray(Tensor<T> tensor)
    {
        var result = new float[tensor.Length];
        NumOps.ToFloatSpan(tensor.Data.Span.Slice(0, tensor.Length), result.AsSpan(0, tensor.Length));
        return result;
    }

    /// <summary>
    /// Converts ONNX tensor back to our tensor type.
    /// </summary>
    /// <param name="onnxTensor">ONNX tensor.</param>
    /// <returns>Converted tensor.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> After ONNX inference, we convert the results
    /// back to our tensor format for consistent API usage.
    /// </para>
    /// </remarks>
    private Tensor<T> ConvertFromOnnxTensor(OnnxTensors.Tensor<float> onnxTensor)
    {
        var shape = onnxTensor.Dimensions.ToArray();
        var result = new Tensor<T>(shape);
        var srcSpan = onnxTensor.ToDenseTensor().Buffer.Span;
        int copyLen = Math.Min(srcSpan.Length, result.Length);
        NumOps.FromFloatSpan(srcSpan.Slice(0, copyLen), result.Data.Span.Slice(0, copyLen));
        return result;
    }

    #endregion

    #region IDisposable

    /// <summary>
    /// Releases resources used by the model.
    /// </summary>
    /// <param name="disposing">True if called from Dispose method.</param>
    /// <remarks>
    /// <para><b>For Beginners:</b> This ensures proper cleanup of resources,
    /// especially the ONNX session which uses native memory.
    /// </para>
    /// </remarks>
    protected override void Dispose(bool disposing)
    {
        if (disposing)
        {
            OnnxSession?.Dispose();
        }
        base.Dispose(disposing);
    }

    #endregion
}

