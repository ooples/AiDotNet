using System.IO;
using AiDotNet.Attributes;
using AiDotNet.Finance.Interfaces;
using AiDotNet.Helpers;
using AiDotNet.LossFunctions;
using AiDotNet.Models;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using Microsoft.ML.OnnxRuntime;
using OnnxTensors = Microsoft.ML.OnnxRuntime.Tensors;

namespace AiDotNet.Finance.Base;

/// <summary>
/// Base class for all financial AI models, providing dual ONNX/native mode support.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (typically float or double).</typeparam>
/// <remarks>
/// <para>
/// This abstract class provides the core infrastructure for financial models, following the
/// BLIP-2/RealESRGAN dual-mode pattern from the broader AiDotNet library. It supports both:
/// </para>
/// <para>
/// <b>Native Mode:</b> Full training capabilities using pure C# neural network layers.
/// Use the native constructor when you need to train models from scratch or fine-tune.
/// </para>
/// <para>
/// <b>ONNX Mode:</b> Fast inference using pretrained ONNX models.
/// Use the ONNX constructor for production deployment with pretrained models.
/// </para>
/// <para>
/// <b>For Beginners:</b> Think of this as a "foundation" class that all financial models build upon.
///
/// It provides common functionality that every financial model needs:
/// - Making predictions (inference)
/// - Training on data (learning)
/// - Saving/loading models (persistence)
/// - Computing gradients (for optimization)
/// - Integration with the AiDotNet ecosystem
///
/// The dual-mode design means you can choose:
/// - Native mode: More control, can train, uses more memory
/// - ONNX mode: Faster inference, pretrained, read-only
/// </para>
/// </remarks>
[TensorPort("input", TensorPortDirection.Input, LayerInputDomainKind.Continuous,
    Role = TensorPortRole.Features,
    DomainResolver = nameof(ResolveFinancialInputDomain))]
public abstract partial class FinancialModelBase<T> : NeuralNetworkBase<T>, IFinancialModel<T>
{
    /// <summary>
    /// Resolves the public finance-input domain from the first semantic consumer in the canonical
    /// layer graph.
    /// </summary>
    /// <remarks>
    /// Most finance models consume continuous observations, while financial language models consume
    /// bounded token IDs. The graph already declares that distinction at its first transforming
    /// layer, so the generated family contract delegates to the base graph resolver instead of
    /// requiring each NLP model and each fixture to repeat a vocabulary-specific override.
    /// </remarks>
    protected virtual LayerInputDomain ResolveFinancialInputDomain(int[]? inputShape) =>
        base.GetInputDomain(inputShape);

    #region Execution Mode

    /// <summary>
    /// Indicates whether this model uses native layers (true) or ONNX model (false).
    /// </summary>
    protected readonly bool _baseUseNativeMode;

    #endregion

    #region ONNX Mode Fields

    /// <summary>
    /// The ONNX inference session for the model.
    /// </summary>
    protected InferenceSession? OnnxSession;

    /// <summary>
    /// Path to the ONNX model file.
    /// </summary>
    protected string? OnnxModelPath;

    #endregion

    #region Model Configuration

    /// <summary>
    /// The model's expected input sequence length.
    /// </summary>
    protected int _baseSequenceLength;

    /// <summary>
    /// The model's prediction horizon.
    /// </summary>
    protected int _basePredictionHorizon;

    /// <summary>
    /// The number of input features.
    /// </summary>
    protected int _baseNumFeatures;

    /// <summary>
    /// Loss history for training monitoring.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This list tracks recent training errors so you can
    /// see whether the model is improving over time.
    /// </para>
    /// </remarks>
    protected readonly List<T> _lossHistory = new();

    /// <summary>
    /// Stores the last training loss for diagnostics.
    /// </summary>
    protected T _lastTrainingLoss;

    #endregion

    #region Properties

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> True means the model is using trainable C# layers.
    /// False means it's using a pretrained ONNX model for fast inference only.
    /// </para>
    /// </remarks>
    public virtual bool UseNativeMode => _baseUseNativeMode;

    /// <inheritdoc/>
    protected override string? TrainingUnavailableReason =>
        UseNativeMode ? base.TrainingUnavailableReason : OnnxTrainingUnavailableReason;

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Training only works in native mode. ONNX mode is
    /// inference-only, so this returns false there.
    /// </para>
    /// </remarks>
    public override bool SupportsTraining => UseNativeMode;

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This is how many past time steps the model expects
    /// as input for each prediction.
    /// </para>
    /// </remarks>
    public virtual int SequenceLength => _baseSequenceLength;

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This is how far into the future the model predicts
    /// for each forecast.
    /// </para>
    /// </remarks>
    public virtual int PredictionHorizon => _basePredictionHorizon;

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This is how many variables (features) the model
    /// expects at each time step (e.g., price, volume, indicators).
    /// </para>
    /// </remarks>
    public virtual int NumFeatures => _baseNumFeatures;

    /// <summary>
    /// Declares the [batch, sequence, features] geometry this model actually accepts.
    /// </summary>
    /// <remarks>
    /// <para>
    /// A financial model is constructed with a sequence length and a feature count of its own -
    /// NeuralGARCH's lookback window, RealizedVolatilityTransformer's realized-variance horizon -
    /// and <c>ValidateInputShape</c> rejects anything else. The architecture it is handed carries
    /// only a flat <c>InputSize</c>, which says nothing about how that width splits across time and
    /// features, so a generic caller reading the architecture alone builds an input the model
    /// refuses. Publishing the split here is what lets serving, shape discovery and the family
    /// fixtures construct a conforming probe without knowing any individual model.
    /// </para>
    /// <para>
    /// Only stated when the sequence contract is known: the architecture-only constructor leaves
    /// <see cref="SequenceLength"/> at zero, and those models keep whatever contract their own
    /// ports declare.
    /// </para>
    /// </remarks>
    public override ModelInputShapeConstraint GetInputShapeConstraint()
    {
        int sequenceLength = SequenceLength;
        int featureCount = NumFeatures;
        if (sequenceLength < 1 || featureCount < 1)
            return base.GetInputShapeConstraint();

        // Axis 0 is the batch axis and is left free; the caller picks its own batch size.
        return new ModelInputShapeConstraint(
            MinimumRank: 0,
            MinimumElementCount: 0,
            ExactRank: 3,
            MaximumRank: 0,
            MinimumAxisSizes: null,
            AxisDivisors: null,
            ExactAxisSizes: new[] { 0, sequenceLength, featureCount });
    }

    /// <summary>
    /// The [batch, features] geometry a cross-sectional model accepts: one observation per row,
    /// rather than a window of observations over time.
    /// </summary>
    /// <remarks>
    /// <see cref="GetInputShapeConstraint"/> publishes the sequence split a forecasting model
    /// needs. A risk, factor or language model is handed a sequence length for unrelated reasons
    /// and never reads one - FactorVAE rejects a rank-3 input in as many words, NeuralStressTest
    /// raises a bare feature vector to [1, features] before predicting, and an NLP model is given
    /// token ids - so publishing that split for them handed every generic caller an axis the
    /// model itself refuses. Such a model states this instead.
    /// </remarks>
    protected static ModelInputShapeConstraint CrossSectionalInputConstraint { get; } =
        new(MinimumRank: 1, MinimumElementCount: 0, ExactRank: 0, MaximumRank: 2);

    /// <summary>
    /// Gets the value domain of this model's public output.
    /// </summary>
    /// <remarks>
    /// <para>
    /// A volatility model forecasts a standard deviation or a variance, which is non-negative by
    /// definition - Bollerslev 1986 states the GARCH conditional variance as a strictly positive
    /// quantity, and the native heads in this family end in an activation whose range matches.
    /// The base implementation reads the final layer's declared output port, which carries no
    /// opinion about the activation in front of it and so reports continuous values.
    /// </para>
    /// <para>
    /// The difference is not cosmetic. A caller that believes the output is continuous builds a
    /// target containing negative values; no parameter setting reaches it, training drives the
    /// head onto its lower bound, and every input then maps to the same saturated output. Stating
    /// the domain here lets a generic caller build a reachable objective instead.
    /// </para>
    /// </remarks>
    public override LayerInputDomain GetOutputDomain(int[]? outputShape)
    {
        if (this is IVolatilityModel<T>)
            return NonNegativeTensorDomain.Value;

        return base.GetOutputDomain(outputShape);
    }

    /// <summary>
    /// Gets the last recorded training loss.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This is the most recent "how wrong was the model?" number
    /// from training. Smaller values mean the model's predictions are closer to the
    /// expected output.
    /// </para>
    /// </remarks>
    public T LastTrainingLoss => _lastTrainingLoss;

    #endregion

    #region Constructors

    /// <summary>
    /// Initializes a new instance using native mode for training and inference.
    /// </summary>
    /// <param name="architecture">The neural network architecture configuration.</param>
    /// <param name="sequenceLength">The input sequence length.</param>
    /// <param name="predictionHorizon">The prediction horizon (future steps to forecast).</param>
    /// <param name="numFeatures">The number of input features.</param>
    /// <param name="lossFunction">Optional loss function. Defaults to MSE.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Use this constructor when you want to train a model from scratch:
    /// <code>
    /// var arch = new NeuralNetworkArchitecture&lt;double&gt;(
    ///     inputType: InputType.ThreeDimensional,
    ///     inputHeight: 96,    // sequence_length
    ///     inputWidth: 7,      // num_features
    ///     inputDepth: 1);
    ///
    /// var model = new PatchTST&lt;double&gt;(arch,
    ///     sequenceLength: 96,
    ///     predictionHorizon: 24,
    ///     numFeatures: 7);
    ///
    /// // Train the model
    /// model.Train(inputs, targets);
    /// </code>
    /// </para>
    /// </remarks>
    protected FinancialModelBase(
        NeuralNetworkArchitecture<T> architecture,
        int sequenceLength,
        int predictionHorizon,
        int numFeatures,
        ILossFunction<T>? lossFunction = null)
        : base(architecture, lossFunction ?? new MeanSquaredErrorLoss<T>())
    {
        ValidateConstructorArguments(sequenceLength, predictionHorizon, numFeatures);

        _baseUseNativeMode = true;
        _baseSequenceLength = sequenceLength;
        _basePredictionHorizon = predictionHorizon;
        _baseNumFeatures = numFeatures;
        _lastTrainingLoss = NumOps.Zero;
        Options = new FinancialNeuralNetworkOptions();
    }

    /// <summary>
    /// Initializes a new instance using a pretrained ONNX model for inference.
    /// </summary>
    /// <param name="architecture">The neural network architecture configuration.</param>
    /// <param name="onnxModelPath">Path to the pretrained ONNX model file.</param>
    /// <param name="sequenceLength">The input sequence length expected by the ONNX model.</param>
    /// <param name="predictionHorizon">The prediction horizon of the ONNX model.</param>
    /// <param name="numFeatures">The number of input features expected by the ONNX model.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Use this constructor when you have a pretrained ONNX model:
    /// <code>
    /// var model = new PatchTST&lt;float&gt;(arch, "patchtst_etth1.onnx",
    ///     sequenceLength: 96,
    ///     predictionHorizon: 24,
    ///     numFeatures: 7);
    ///
    /// // Make predictions (training not supported)
    /// var forecast = model.Forecast(historicalData);
    /// </code>
    ///
    /// Note: Training is not supported in ONNX mode. Use the native constructor for training.
    /// </para>
    /// </remarks>
    /// <exception cref="FileNotFoundException">Thrown if the ONNX model file is not found.</exception>
    protected FinancialModelBase(
        NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath,
        int sequenceLength,
        int predictionHorizon,
        int numFeatures)
        : base(architecture, new MeanSquaredErrorLoss<T>())
    {
        if (string.IsNullOrWhiteSpace(onnxModelPath))
            throw new ArgumentException("ONNX model path cannot be null or empty.", nameof(onnxModelPath));
        if (!File.Exists(onnxModelPath))
            throw new FileNotFoundException($"ONNX model not found: {onnxModelPath}");

        ValidateConstructorArguments(sequenceLength, predictionHorizon, numFeatures);

        _baseUseNativeMode = false;
        OnnxModelPath = onnxModelPath;
        _baseSequenceLength = sequenceLength;
        _basePredictionHorizon = predictionHorizon;
        _baseNumFeatures = numFeatures;
        _lastTrainingLoss = NumOps.Zero;

        Options = new FinancialNeuralNetworkOptions();

        // Load ONNX model
        try
        {
            OnnxSession = new InferenceSession(onnxModelPath);
        }
        catch (Exception ex)
        {
            throw new InvalidOperationException($"Failed to load ONNX model: {ex.Message}", ex);
        }

    }

    /// <summary>
    /// Initializes a new instance with deferred configuration.
    /// </summary>
    /// <param name="architecture">The neural network architecture configuration.</param>
    /// <param name="lossFunction">Optional loss function. Defaults to MSE.</param>
    /// <param name="maxGradNorm">Maximum gradient norm for clipping.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This constructor lets derived models set up their
    /// sequence length and other settings after the base class is created.
    /// It mirrors the legacy pattern used by earlier financial models.
    /// </para>
    /// </remarks>
    protected FinancialModelBase(
        NeuralNetworkArchitecture<T> architecture,
        ILossFunction<T>? lossFunction = null,
        double maxGradNorm = 1.0)
        : base(architecture, lossFunction ?? new MeanSquaredErrorLoss<T>(), maxGradNorm)
    {
        _baseUseNativeMode = true;
        _baseSequenceLength = 0;
        _basePredictionHorizon = 0;
        _baseNumFeatures = ArchitectureAgreement.SequenceFeatureCount(architecture);
        _lastTrainingLoss = NumOps.Zero;
        Options = new FinancialNeuralNetworkOptions();
    }

    /// <summary>
    /// Validates constructor arguments.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This is a safety check to make sure you do not accidentally
    /// build a model with impossible settings (like a sequence length of zero).
    /// Catching these early prevents confusing errors later.
    /// </para>
    /// </remarks>
    private static void ValidateConstructorArguments(int sequenceLength, int predictionHorizon, int numFeatures)
    {
        if (sequenceLength < 1)
            throw new ArgumentOutOfRangeException(nameof(sequenceLength), sequenceLength,
                "Sequence length must be at least 1.");
        if (predictionHorizon < 1)
            throw new ArgumentOutOfRangeException(nameof(predictionHorizon), predictionHorizon,
                "Prediction horizon must be at least 1.");
        if (numFeatures < 1)
            throw new ArgumentOutOfRangeException(nameof(numFeatures), numFeatures,
                "Number of features must be at least 1.");
    }

    #endregion

    #region Forecast Head

    /// <summary>
    /// Whether two neighboring layers fit in a model that runs its convolutions through <see cref="CausalConv1D"/>, or
    /// null when neither is a convolution. That method swaps the time and channel axes around the convolution, so the
    /// channels have to agree: the first axis of a convolution's shape and the last one of every other layer's.
    /// </summary>
    private protected static bool? CausalChannelsAgree(ILayer<T> previous, ILayer<T> current)
    {
        if (previous is not Conv1DLayer<T> && current is not Conv1DLayer<T>) return null;
        int given = Channels(previous, previous.GetOutputShape()), taken = Channels(current, current.GetInputShape());
        return given <= 0 || taken <= 0 || given == taken;

        // A layer that takes its size from the first input has no channel count yet.
        static int Channels(ILayer<T> layer, int[] shape) => shape.Length == 0 ? 0 : layer is Conv1DLayer<T> ? shape[0] : shape[shape.Length - 1];
    }

    /// <summary>
    /// Runs a <see cref="Conv1DLayer{T}"/> (built with zero padding) as a causal convolution over a
    /// <c>[batch, steps, channels]</c> sequence and returns <c>[batch, steps, outChannels]</c>.
    /// </summary>
    /// <param name="convolution">The convolution, constructed with <c>padding: 0</c>.</param>
    /// <param name="perStep">The sequence, <c>[batch, steps, channels]</c> or an unbatched <c>[steps, channels]</c>.</param>
    /// <param name="leftPadding">Zeros prepended on the time axis: <c>(kernelSize - 1) * dilation</c>.</param>
    /// <remarks>
    /// <para>
    /// A causal convolution (van den Oord et al. 2016, WaveNet; Bai et al. 2018, TCN) lets output step <c>t</c> see only
    /// inputs <c>t, t - d, ..., t - (k - 1)d</c>. The reference TCN pads <c>(k - 1)d</c> on both sides and chomps the
    /// trailing <c>(k - 1)d</c> outputs; padding only the left side gives the same outputs without computing the ones
    /// that are thrown away. The permutes, the padding and the convolution are engine ops, so the training forward
    /// records them on the gradient tape.
    /// </para>
    /// </remarks>
    private protected Tensor<T> CausalConv1D(ILayer<T> convolution, Tensor<T> perStep, int leftPadding)
    {
        if (convolution is null) throw new ArgumentNullException(nameof(convolution));
        if (perStep is null) throw new ArgumentNullException(nameof(perStep));
        if (leftPadding < 0) throw new ArgumentOutOfRangeException(nameof(leftPadding));

        bool unbatched = perStep.Rank == 2;
        var sequence = unbatched ? Engine.Reshape(perStep, new[] { 1, perStep.Shape[0], perStep.Shape[1] }) : perStep;
        if (sequence.Rank != 3)
            throw new ArgumentException(
                $"A causal convolution needs [batch, steps, channels] input; got [{string.Join(", ", perStep.Shape)}].",
                nameof(perStep));

        int batch = sequence.Shape[0], channels = sequence.Shape[2];
        var channelsFirst = Engine.TensorPermute(sequence, new[] { 0, 2, 1 });          // [B, C, T]
        if (leftPadding > 0)
        {
            var zeros = new Tensor<T>(new[] { batch, channels, leftPadding });
            channelsFirst = Engine.TensorConcatenate(new[] { zeros, channelsFirst.Contiguous() }, 2);
        }

        var convolved = convolution.Forward(channelsFirst.Contiguous());               // [B, C_out, T]
        var stepsLast = Engine.TensorPermute(convolved, new[] { 0, 2, 1 }).Contiguous(); // [B, T, C_out]
        return unbatched
            ? Engine.Reshape(stepsLast, new[] { stepsLast.Shape[1], stepsLast.Shape[2] })
            : stepsLast;
    }

    /// <summary>
    /// The forecast a per-step head made at the last input step: [..., steps, horizon] becomes [..., horizon].
    /// </summary>
    /// <remarks>
    /// <para>
    /// Several models end with a dense head that maps each step's representation to the whole forecast horizon, so the
    /// head runs at every input step and returns one forecast per step. The forecast is the one made at the last step,
    /// whose representation has seen the whole context (a causal convolution or recurrence ends there, and TS2Vec,
    /// Yue et al. 2022 Sec. 4.2, forecasts from the last timestamp's representation). Returning every step instead gave
    /// an output as long as the input rather than the horizon.
    /// </para>
    /// <para>The narrow is recorded on the gradient tape, so the training forward can use it too.</para>
    /// </remarks>
    protected Tensor<T> LastTimeStep(Tensor<T> perStep)
    {
        if (perStep is null) throw new ArgumentNullException(nameof(perStep));
        if (perStep.Rank < 2) return perStep;
        int axis = perStep.Rank - 2;
        var shape = perStep._shape;
        var last = Engine.TensorNarrow(perStep, axis, shape[axis] - 1, 1);
        var squeezed = new int[shape.Length - 1];
        for (int i = 0, j = 0; i < shape.Length; i++)
            if (i != axis) squeezed[j++] = shape[i];
        return Engine.Reshape(last, squeezed);
    }

    /// <summary>
    /// A univariate series in the published [batch, steps, 1] form as the [batch, steps] vector a model whose dense layers
    /// read the whole series at once expects; any other input is returned unchanged.
    /// </summary>
    /// <remarks>
    /// The base contract publishes [batch, SequenceLength, NumFeatures]. A model that projects the whole context in one
    /// dense layer, given that rank-3 form, would apply the layer to the one-wide feature axis at every step and return a
    /// forecast per step. The reshape is recorded on the gradient tape.
    /// </remarks>
    protected Tensor<T> SqueezeUnivariateFeatureAxis(Tensor<T> input)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        return input.Rank == 3 && input.Shape[2] == 1
            ? Engine.Reshape(input, new[] { input.Shape[0], input.Shape[1] })
            : input;
    }

    #endregion

    #region Architecture Agreement

    // 0 until the architecture has been checked against the model's own sizes; the check runs once.
    private int _architectureAgreementChecked;
    [ThreadStatic]
    private static bool s_inForecastPipeline;

    /// <inheritdoc/>
    /// <remarks>
    /// Checks the architecture against the model's sizes first (see <see cref="RequireArchitectureAgreesWithOptions"/>).
    /// </remarks>
    public override Tensor<T> Predict(Tensor<T> input)
    {
        RequireArchitectureAgreesWithOptions();
        if (s_inForecastPipeline)
            return base.Predict(input);

        s_inForecastPipeline = true;
        try
        {
            var preparedInput = PrepareForecastInput(input);
            var forecast = base.Predict(preparedInput);
            return PostProcessForecast(input, forecast, null);
        }
        finally
        {
            s_inForecastPipeline = false;
        }
    }

    /// <inheritdoc/>
    /// <remarks>A financial model sizes its layers from its options (#2147).</remarks>
    protected override bool SizesLayersFromOptions => true;

    /// <inheritdoc/>
    /// <remarks>A cross-sectional model's architecture may state its feature count (#2147).</remarks>
    protected override IReadOnlyCollection<int>? ArchitectureInputSizesFromOptions =>
        NumFeatures > 0 ? new[] { NumFeatures } : null;

    /// <inheritdoc/>
    /// <remarks>
    /// A sequence model is checked against its own sequence length and feature count (see
    /// <see cref="RequireArchitectureAgreesWithOptions"/>); a cross-sectional model, which publishes no sequence split,
    /// against the sizes it declares (<see cref="NeuralNetworkBase{T}.ArchitectureInputSizesFromOptions"/>).
    /// </remarks>
    protected override void RequireArchitectureAgreesWithInput()
    {
        if (GetInputShapeConstraint().ExactAxisSizes is { Count: 3 } && SequenceLength > 0 && NumFeatures > 0)
            RequireArchitectureAgreesWithOptions();
        else
            base.RequireArchitectureAgreesWithInput();
    }

    /// <summary>
    /// Throws when the architecture states an input size that disagrees with the sequence length and feature count
    /// this model was built from (#2147).
    /// </summary>
    /// <remarks>
    /// <para>
    /// A financial model sizes its layers from its options. The architecture it is handed was, until #2147, never
    /// read: one stating 32 features for a model whose options say 7 built the 7-feature network and said nothing,
    /// so the caller trained a model other than the one they described. Now a disagreement fails here, naming both
    /// values. An architecture that states no input size is never refused.
    /// </para>
    /// <para>
    /// The rule follows the contract <see cref="GetInputShapeConstraint"/> publishes, [batch, SequenceLength,
    /// NumFeatures]. A cross-sectional model publishes no sequence split and is not checked here. It runs on the
    /// first Predict, Forecast or Train rather than in the constructor, because the derived constructor sets the
    /// sizes after this base constructor has returned.
    /// </para>
    /// </remarks>
    /// <exception cref="ArgumentException">The architecture's input size disagrees with the model's own sizes.</exception>
    protected void RequireArchitectureAgreesWithOptions()
    {
        if (System.Threading.Volatile.Read(ref _architectureAgreementChecked) != 0) return;
        // A sequence model (one that publishes an exact rank-3 input) is checked against its own SequenceLength and
        // NumFeatures, not the contract's axes: those are [batch, steps, features] for the base contract, but a model
        // may lay its input out otherwise (DCRNN reads [nodes, steps, features per node], and its NumFeatures is
        // nodes x features per node). Cross-sectional models publish no exact axes and are not checked.
        if (GetInputShapeConstraint().ExactAxisSizes is { Count: 3 } && SequenceLength > 0 && NumFeatures > 0)
            ArchitectureAgreement.RequireSequenceInput(Architecture, GetType().Name, SequenceLength, NumFeatures);
        System.Threading.Volatile.Write(ref _architectureAgreementChecked, 1);
    }

    #endregion

    #region IFinancialModel Implementation

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This is the main prediction method.
    /// It decides whether to use the native C# model (trainable) or the ONNX model
    /// (fast inference) based on how the class was constructed.
    /// </para>
    /// </remarks>
    public Tensor<T> Forecast(Tensor<T> input, double[]? quantiles = null)
    {
        if (input is null)
            throw new ArgumentNullException(nameof(input));
        // A forecast is inference: dropout off, batch normalization on its running statistics. The models used to switch
        // to evaluation mode inside ForecastNative, which the training forward also reaches, so they trained in evaluation
        // mode (dropout never applied, batch-norm running statistics never updated). The switch lives here instead, and
        // the training forward calls ForecastChecked, which leaves the mode alone.
        return InInferenceMode(() => ForecastChecked(input, quantiles));
    }

    /// <summary>
    /// Computes the forecast <see cref="Forecast"/> returns, with the architecture checks, in whatever training mode the
    /// model is in. The training forward uses it so dropout and batch normalization keep their training behaviour.
    /// </summary>
    /// <param name="input">The history, already checked to be non-null.</param>
    /// <param name="quantiles">Quantiles to forecast, or null for a point forecast.</param>
    /// <returns>The forecast.</returns>
    protected Tensor<T> ForecastChecked(Tensor<T> input, double[]? quantiles)
    {
        // Every forecast passes this check, whichever model computes it: the models override ForecastCore, not
        // Forecast, so none can return without it (#2147).
        RequireArchitectureAgreesWithInput();
        Tensor<T> forecast;
        if (s_inForecastPipeline)
        {
            forecast = ForecastCore(input, quantiles);
        }
        else
        {
            s_inForecastPipeline = true;
            try
            {
                var preparedInput = PrepareForecastInput(input);
                forecast = ForecastCore(preparedInput, quantiles);
                forecast = PostProcessForecast(input, forecast, quantiles);
            }
            finally
            {
                s_inForecastPipeline = false;
            }
        }
        // A point forecast is what the architecture's OutputSize describes. A quantile forecast lays Q values out per
        // series, so its last axis is series x Q and would be refused against a correct architecture; the check waits
        // for the first point forecast instead.
        if (quantiles is null || quantiles.Length == 0)
            RequireArchitectureAgreesWithOutput(forecast);
        return forecast;
    }

    private protected virtual Tensor<T> PrepareForecastInput(Tensor<T> input) => input;

    private protected virtual Tensor<T> PostProcessForecast(Tensor<T> input, Tensor<T> forecast, double[]? quantiles) => forecast;

    /// <summary>
    /// Computes the forecast <see cref="Forecast"/> returns, after the architecture check. Models override this.
    /// </summary>
    /// <param name="input">The history, already checked to be non-null.</param>
    /// <param name="quantiles">Quantiles to forecast, or null for a point forecast.</param>
    /// <returns>The forecast.</returns>
    protected virtual Tensor<T> ForecastCore(Tensor<T> input, double[]? quantiles)
    {
        // Validate input shape
        ValidateInputShape(input);

        if (UseNativeMode)
        {
            return ForecastNative(input, quantiles);
        }
        else
        {
            return ForecastOnnx(input);
        }
    }

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Returns a simple report card for the model,
    /// including configuration (sequence length, features) and training loss history.
    /// </para>
    /// </remarks>
    public virtual Dictionary<string, T> GetFinancialMetrics()
    {
        var metrics = new Dictionary<string, T>();

        // Add basic training metrics
        if (_lossHistory.Count > 0)
        {
            // Calculate average loss from recent history
            int lookback = Math.Min(100, _lossHistory.Count);
            var recent = new Vector<T>(_lossHistory.GetRange(_lossHistory.Count - lookback, lookback).ToArray());
            T sum = Engine.TensorSum(Tensor<T>.FromVector(recent));
            metrics["AverageLoss"] = NumOps.Divide(sum, NumOps.FromDouble(lookback));
            metrics["LastLoss"] = _lastTrainingLoss;
        }

        // Add model configuration
        metrics["SequenceLength"] = NumOps.FromDouble(SequenceLength);
        metrics["PredictionHorizon"] = NumOps.FromDouble(PredictionHorizon);
        metrics["NumFeatures"] = NumOps.FromDouble(NumFeatures);

        return metrics;
    }

    #endregion

    #region Abstract Methods

    /// <summary>
    /// Performs forecasting using native layers.
    /// </summary>
    /// <param name="input">Input tensor.</param>
    /// <param name="quantiles">Optional quantiles for uncertainty estimation.</param>
    /// <returns>Forecast tensor.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This is the "native mode" prediction path.
    /// Derived models implement their own forward pass here using C# layers.
    /// </para>
    /// </remarks>
    protected virtual Tensor<T> ForecastNative(Tensor<T> input, double[]? quantiles)
    {
        throw new NotSupportedException("ForecastNative is not implemented for this model.");
    }

    /// <summary>
    /// Validates the input tensor shape.
    /// </summary>
    /// <param name="input">Input tensor to validate.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Ensures the input data has the right dimensions
    /// before the model tries to process it. This avoids shape mismatch errors.
    /// </para>
    /// </remarks>
    protected virtual void ValidateInputShape(Tensor<T> input)
    {
    }

    #endregion

    #region Analytics Helpers

    /// <summary>
    /// Runs an analytic with dropout and batch normalization in inference mode, restoring the
    /// previous mode afterwards.
    /// </summary>
    /// <typeparam name="TResult">Type the analytic produces.</typeparam>
    /// <param name="analytic">The analytic to run.</param>
    /// <returns>Whatever the analytic returns.</returns>
    /// <remarks>
    /// <para>
    /// An analytic that reports on a trained model - factor loadings, a factor covariance - has to
    /// read the same network a caller would predict with. Left in training mode, dropout would
    /// zero a different subset of units on every call and batch normalization would fold the
    /// probe's own statistics into the answer, so the reported number would move between calls
    /// without anything about the model having changed.
    /// </para>
    /// </remarks>
    protected TResult InInferenceMode<TResult>(Func<TResult> analytic)
    {
        bool wasTraining = IsTrainingMode;
        if (wasTraining)
        {
            SetTrainingMode(false);
        }

        try
        {
            return analytic();
        }
        finally
        {
            if (wasTraining)
            {
                SetTrainingMode(true);
            }
        }
    }

    /// <summary>Runs the layers in <c>[start, end)</c> sequentially.</summary>
    /// <param name="input">Tensor to feed to the first layer of the span.</param>
    /// <param name="start">Inclusive index of the first layer.</param>
    /// <param name="end">Exclusive index of the last layer.</param>
    /// <returns>The output of the final layer in the span.</returns>
    protected Tensor<T> RunLayerSpan(Tensor<T> input, int start, int end)
    {
        var current = input;
        for (int i = start; i < end; i++)
        {
            current = Layers[i].Forward(current);
        }

        return current;
    }

    /// <summary>
    /// Averages a head output over every leading observation axis, reshaping one observation's
    /// worth of values to <paramref name="perSampleShape"/>.
    /// </summary>
    /// <param name="head">Head output, whose trailing axis holds one observation's values.</param>
    /// <param name="perSampleShape">Shape of a single observation's result.</param>
    /// <returns>The averaged result, shaped as <paramref name="perSampleShape"/>.</returns>
    /// <remarks>
    /// <para>
    /// A head reads off the input, so it emits one answer per observation, while a reporting
    /// contract such as a loadings matrix asks for one answer for the whole panel. Averaging is
    /// the reduction that keeps a linear head's meaning intact: the mean of beta over the panel
    /// is the beta of the panel's mean exposure.
    /// </para>
    /// </remarks>
    protected Tensor<T> AverageHeadOverSamples(Tensor<T> head, int[] perSampleShape)
    {
        int width = 1;
        foreach (int size in perSampleShape)
        {
            width *= size;
        }

        int trailing = head.Shape[head.Shape.Length - 1];
        if (trailing != width)
        {
            throw new InvalidOperationException(
                $"Expected a head {width} values wide but got {trailing}; the layer layout and the "
                + "configured output counts disagree.");
        }

        int samples = Math.Max(1, head.Length / width);

        // A fresh, detached result, as before: the reduction is recorded on no tape.
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        var rows = Engine.Reshape(FlattenPrefix(head, samples * width), new[] { samples, width });
        var summed = Engine.ReduceSum(rows, new[] { 0 }, keepDims: false);
        var averaged = Engine.TensorMultiplyScalar(summed, NumOps.FromDouble(1.0 / samples));
        return Engine.Reshape(averaged, (int[])perSampleShape.Clone());
    }

    /// <summary>
    /// The first <paramref name="count"/> elements of <paramref name="tensor"/> in row-major order, as a rank-1 tensor.
    /// </summary>
    /// <param name="tensor">The tensor to read.</param>
    /// <param name="count">How many leading elements to keep; at most <c>tensor.Length</c>.</param>
    /// <returns>A rank-1 tensor of length <paramref name="count"/>.</returns>
    private protected Tensor<T> FlattenPrefix(Tensor<T> tensor, int count)
    {
        var flat = Engine.Reshape(tensor, new[] { tensor.Length });
        return count == tensor.Length ? flat : Engine.TensorSlice(flat, new[] { 0 }, new[] { count });
    }

    /// <summary>
    /// Sums of squared and absolute differences over the first <c>min(predictions.Length, actuals.Length)</c>
    /// elements of the two tensors in row-major order, reduced with engine ops off the tape.
    /// </summary>
    /// <param name="predictions">Predicted values.</param>
    /// <param name="actuals">Observed values.</param>
    /// <returns>The sum of squared errors, the sum of absolute errors and the number of pairs compared.</returns>
    /// <remarks>
    /// The sums are doubles: in Half a sum of 40 squared errors of 100 is 4e5, past Half's 65504, while the mean (1e4)
    /// fits. Divide them in double and round the result to <typeparamref name="T"/> once, as
    /// <see cref="MeanSquaredAndAbsoluteError"/> does.
    /// </remarks>
    private protected (double SumSquared, double SumAbsolute, int Count) SumSquaredAndAbsoluteError(Tensor<T> predictions, Tensor<T> actuals)
    {
        int count = Math.Min(predictions.Length, actuals.Length);
        if (count <= 0)
            return (0.0, 0.0, 0);

        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        var diff = Engine.TensorSubtract(FlattenPrefix(predictions, count), FlattenPrefix(actuals, count));
        return (TensorReductionHelper.SumOfSquaresAsDouble(Engine, diff), TensorReductionHelper.SumAbsoluteAsDouble(Engine, diff), count);
    }

    /// <summary>
    /// Mean squared and mean absolute error over the first <c>min(predictions.Length, actuals.Length)</c> elements:
    /// the sums of <see cref="SumSquaredAndAbsoluteError"/> divided in double and rounded to <typeparamref name="T"/>
    /// once. Both are zero when there is nothing to compare.
    /// </summary>
    /// <param name="predictions">Predicted values.</param>
    /// <param name="actuals">Observed values.</param>
    /// <returns>The mean squared error, the mean absolute error and the number of pairs compared.</returns>
    private protected (T MeanSquared, T MeanAbsolute, int Count) MeanSquaredAndAbsoluteError(Tensor<T> predictions, Tensor<T> actuals)
    {
        var (sumSquared, sumAbsolute, count) = SumSquaredAndAbsoluteError(predictions, actuals);
        return count > 0
            ? (NumOps.FromDouble(sumSquared / count), NumOps.FromDouble(sumAbsolute / count), count)
            : (NumOps.Zero, NumOps.Zero, 0);
    }

    #endregion

    #region ONNX Inference

    /// <summary>
    /// Performs inference using the ONNX model.
    /// </summary>
    /// <param name="input">Input tensor.</param>
    /// <returns>Output tensor from ONNX inference.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> ONNX mode is like running a pre-trained black box.
    /// This method converts your input to ONNX format, runs the model, and converts
    /// the output back to AiDotNet tensors.
    /// </para>
    /// </remarks>
    protected virtual Tensor<T> ForecastOnnx(Tensor<T> input)
    {
        if (OnnxSession is null)
            throw new InvalidOperationException("ONNX session is not initialized.");

        // Convert input tensor to ONNX tensor format (one bulk element-type conversion)
        var inputData = new float[input.Length];
        NumOps.ToFloatSpan(input.Data.Span.Slice(0, input.Length), inputData);

        // Create ONNX input tensor
        var onnxInput = new OnnxTensors.DenseTensor<float>(inputData, input._shape);

        // Get input name from model
        var inputMeta = OnnxSession.InputMetadata;
        if (inputMeta.Count == 0)
            throw new InvalidOperationException("ONNX model has no input metadata.");

        string inputName = inputMeta.Keys.First();

        // Run inference
        var inputs = new List<NamedOnnxValue>
        {
            NamedOnnxValue.CreateFromTensor(inputName, onnxInput)
        };

        using var results = OnnxSession.Run(inputs);
        var outputTensor = results.First().AsTensor<float>();

        // Convert back to our tensor format
        var outputShape = outputTensor.Dimensions.ToArray();
        var outputData = new T[outputTensor.Length];
        NumOps.FromFloatSpan(outputTensor.ToDenseTensor().Buffer.Span, outputData);

        return new Tensor<T>(outputShape, new Vector<T>(outputData));
    }

    #endregion

    #region Training

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Training only works in native mode.
    /// This method runs a forward pass, calculates the error (loss),
    /// and then lets derived classes update the model weights.
    /// </para>
    /// </remarks>
    public override void Train(Tensor<T> input, Tensor<T> expectedOutput)
    {
        if (!UseNativeMode)
            throw new InvalidOperationException("Training is not supported in ONNX mode. Use native mode for training.");

        if (input is null)
            throw new ArgumentNullException(nameof(input));
        if (expectedOutput is null)
            throw new ArgumentNullException(nameof(expectedOutput));
        RequireArchitectureAgreesWithInput();

        // Previously this method ran Predict() (NoGrad), computed an
        // eager loss value, and delegated to TrainCore() for the actual
        // backward + parameter update. TrainCore either threw
        // NotSupportedException (the base default) or, in the ~12 derived
        // overrides that implemented it, just called
        //     _optimizer.UpdateParameters(Layers);
        // WITHOUT running a backward pass first — which layers reject
        // with "Backward pass must be called before updating parameters."
        // The end result: Train() was 100% broken for every derived model
        // that didn't ship its own Train override.
        //
        // Route through NeuralNetworkBase.TrainWithTape instead. That
        // opens a GradientTape, runs a tape-connected forward via
        // ForwardForTraining, computes the loss, calls
        // tape.ComputeGradients, and hands the gradients to the
        // configured optimizer — i.e., the same flow every other
        // NeuralNetworkBase subclass uses. TrainWithTape sets LastLoss
        // itself; we read it back here to preserve the _lastTrainingLoss
        // / _lossHistory contract the rest of this base class exposes.
        //
        // TrainCore() remains for source compatibility but is now dead
        // code — none of the ~12 overrides are invoked. See the
        // "Backward pass must be called…" thread on PR #1177 for the
        // scope discussion on the further Foundation-model Train
        // overrides (CCDM, TimeMoE, etc.) which need model-specific
        // fixes (diffusion score matching, mixture-of-experts routing)
        // and are tracked as follow-up.
        SetTrainingMode(true);
        try
        {
            RunWithTrainingStepHooks(input, expectedOutput, () => RunTrainingStep(input, expectedOutput));
        }
        finally
        {
            SetTrainingMode(false);
        }

        // TrainWithTape populates LastLoss from the tape's scalar loss
        // tensor; mirror that into the legacy per-instance field + the
        // bounded history list that IFinancialModel consumers read.
        // LastLoss is T? on NeuralNetworkBase and remains null until the
        // first successful training step — fall back to NumOps.Zero so
        // callers reading _lastTrainingLoss never see the default(T).
        T currentLoss = LastLoss is null ? NumOps.Zero : LastLoss;
        _lastTrainingLoss = currentLoss;
        _lossHistory.Add(currentLoss);
        if (_lossHistory.Count > 1000)
            _lossHistory.RemoveAt(0);
    }

    /// <summary>
    /// Builds the optimizer a model trains with when the caller supplies none: the paper recipe the model declares with
    /// <c>[PaperOptimizer]</c>, run at <paramref name="learningRate"/>, or Adam at <paramref name="learningRate"/> when the
    /// model declares no recipe.
    /// </summary>
    /// <param name="learningRate">The model's configured learning rate (its options' <c>LearningRate</c>), or null when
    /// the model's options have none, in which case the recipe's rate (or Adam's default) applies.</param>
    /// <param name="warmupSteps">A warmup the model's options configure, applied to the recipe (0 for none).</param>
    /// <remarks>
    /// Every model's configured <c>LearningRate</c> reaches the optimizer through here. Asking the factory for the recipe
    /// without the rate returned the paper's optimizer at the paper's rate whenever a recipe was declared, so the fallback
    /// that read the option never ran and the option had no effect. The options' defaults are the paper rates, so a model
    /// left at its defaults still trains at the published rate.
    /// </remarks>
    private protected IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> CreateRecipeOptimizer(
        double? learningRate = null, int warmupSteps = 0)
    {
        try
        {
            if (learningRate is { } rate && (double.IsNaN(rate) || double.IsInfinity(rate) || rate <= 0))
                throw new ArgumentOutOfRangeException(nameof(learningRate), rate, "LearningRate must be finite and positive.");

            return AiDotNet.Optimizers.PaperOptimizerFactory.CreateFor<T, Tensor<T>, Tensor<T>>(
                       this, warmupStepsOverride: warmupSteps, learningRateOverride: learningRate)
                ?? (learningRate is { } configured
                    ? new AiDotNet.Optimizers.AdamOptimizer<T, Tensor<T>, Tensor<T>>(this,
                        new AiDotNet.Models.Options.AdamOptimizerOptions<T, Tensor<T>, Tensor<T>> { InitialLearningRate = configured })
                    : new AiDotNet.Optimizers.AdamOptimizer<T, Tensor<T>, Tensor<T>>(this));
        }
        catch
        {
            // Called from constructors, some after they opened an ONNX session: the half-built model is never returned,
            // so nothing else can dispose that session.
            OnnxSession?.Dispose();
            OnnxSession = null;
            throw;
        }
    }

    /// <summary>
    /// Runs one gradient step for this model.
    /// </summary>
    /// <param name="input">The training input.</param>
    /// <param name="expectedOutput">The supervised target.</param>
    /// <remarks>
    /// The default is ordinary supervised backpropagation of the configured loss against
    /// <paramref name="expectedOutput"/>. A model whose paper defines a different objective
    /// overrides this and routes to <c>TrainWithCustomLoss</c> instead - DeepAR, for one,
    /// maximizes the Gaussian log-likelihood of the observed series rather than minimizing
    /// squared error on the predicted mean. Overriding here rather than <see cref="Train"/>
    /// keeps the training-mode toggle and the loss history in one place.
    /// </remarks>
    protected virtual void RunTrainingStep(Tensor<T> input, Tensor<T> expectedOutput)
    {
        if (!TryTrainDeclaredObjectives(input, expectedOutput))
            TrainWithTape(input, expectedOutput, TrainingOptimizer);
    }

    /// <summary>
    /// Core training implementation for derived classes.
    /// </summary>
    /// <param name="input">Input tensor.</param>
    /// <param name="target">Target tensor.</param>
    /// <param name="output">Model output from forward pass.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Derived models implement their specific training logic here,
    /// including backward passes and optimizer updates.
    /// </para>
    /// </remarks>
    protected virtual void TrainCore(Tensor<T> input, Tensor<T> target, Tensor<T> output)
    {
        throw new NotSupportedException("TrainCore is not implemented for this model.");
    }

    #endregion

    #region Prediction

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Predict is an alias for Forecast so the model works with
    /// the broader AiDotNet interfaces. It forwards to the same logic.
    /// </para>
    /// </remarks>
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        return Forecast(input);
    }

    /// <summary>
    /// Tape-aware forward pass used by <c>NeuralNetworkBase.TrainWithTape</c>.
    /// Runs the forecast pipeline <see cref="Forecast(Tensor{T}, double[])"/> uses — the same
    /// one <see cref="Predict"/> reaches — so the training-path output
    /// shape matches the inference-path output shape by construction, at a
    /// single point in the Finance hierarchy.
    /// </summary>
    /// <remarks>
    /// <para>
    /// The base-class default
    /// (<see cref="AiDotNet.NeuralNetworks.NeuralNetworkBase{T}.ForwardForTraining"/>)
    /// iterates <c>Layers</c> in order. That is correct only for models
    /// whose <see cref="Forecast"/> pipeline IS just flat layer iteration.
    /// Every finance model with a custom forward (patching, channel split,
    /// hierarchical decode, pos-encoding projection, …) instead applies
    /// those steps inside its own <c>ForecastNative</c> / <c>ForwardNative</c>
    /// / <c>Forward</c> override, so flat iteration produces a wrong
    /// intermediate shape and the loss dies with <c>"Tensor shapes must
    /// match"</c>. Running the forecast pipeline (without <see cref="Forecast"/>'s switch to
    /// inference mode) uses the same dispatch each model has already wired up for inference.
    /// </para>
    /// <para>
    /// A model whose forward contains non-tape-aware ops (raw
    /// <c>.Data.Span</c> copies, <c>.ToArray</c>/<c>.ToVector</c>
    /// round-trips, <c>new Tensor&lt;T&gt;(data, shape)</c> wrappers that
    /// replace an Engine op) will break backward with a tape error when
    /// this path runs — that's the signal to convert those helpers to
    /// <see cref="IEngine"/> ops.
    /// </para>
    /// </remarks>
    public override Tensor<T> ForwardForTraining(Tensor<T> input)
    {
        if (!UseNativeMode)
            throw new InvalidOperationException(
                "Training is only supported in native mode.");

        // This override bypasses NeuralNetworkBase.ForwardForTraining, which is
        // where layer RandomSeeds are normally wired. Without this, stochastic
        // layers (DropoutLayer) train with order-dependent masks drawn from the
        // process-shared RNG, so memorization/loss-decrease invariants pass in
        // isolation but fail once earlier tests advance that RNG. Wire the seeds
        // here so the dropout stream is reproducible per (RandomSeed, forward).
        EnsureLayerRandomSeedsWired();

        return ForwardNativeForTraining(input);
    }

    /// <summary>
    /// Training-mode forward pass through the native (non-ONNX) model.
    /// </summary>
    /// <remarks>
    /// <para>
    /// The default implementation runs <see cref="ForecastChecked"/>, the forecast pipeline without
    /// <see cref="Forecast"/>'s switch to inference mode. That works for models whose forecast path is a
    /// plain forward pass. <c>ForecastNative</c> must not change the training mode itself:
    /// <see cref="Forecast"/> already runs it in inference mode.
    /// </para>
    /// <para>
    /// Subclasses whose inference path differs from the training forward (e.g. greedy
    /// decoding), or whose <c>Forecast</c> runs a reverse-diffusion sampler
    /// instead of the denoiser training target, MUST override this method
    /// and route through the model's genuine forward-in-training pass
    /// (typically <c>ForwardNative</c> / <c>Forward</c>). The bug this seam
    /// exists to prevent: <see cref="ForwardForTraining"/> silently flips
    /// the model back to inference mode mid-training-step, so parameters
    /// like dropout masks and training-time noise sampling stop firing and
    /// the model's generalization quietly regresses.
    /// </para>
    /// </remarks>
    /// <param name="input">The training-batch input tensor.</param>
    /// <returns>The model's output under training mode.</returns>
    protected virtual Tensor<T> ForwardNativeForTraining(Tensor<T> input)
    {
        // Not Forecast: that runs in inference mode, which would turn dropout off for the training step.
        return ForecastChecked(input, quantiles: null);
    }

    #endregion

    #region Serialization

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Metadata is how the library keeps track of what a model is,
    /// including its configuration and (for native mode) the serialized weights.
    /// </para>
    /// </remarks>
    public override ModelMetadata<T> GetModelMetadata()
    {
        var additionalInfo = new Dictionary<string, object>
        {
            { "SequenceLength", SequenceLength },
            { "PredictionHorizon", PredictionHorizon },
            { "NumFeatures", NumFeatures },
            { "UseNativeMode", UseNativeMode }
        };

        if (!UseNativeMode && OnnxModelPath is not null)
        {
            additionalInfo["OnnxModelPath"] = OnnxModelPath;
        }

        return new ModelMetadata<T>
        {
            AdditionalInfo = additionalInfo,
            ModelDataProvider = () => UseNativeMode ? this.Serialize() : Array.Empty<byte>()
        };
    }

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Saves the core configuration (sequence length, horizon, features)
    /// before allowing derived classes to store their own settings.
    /// </para>
    /// </remarks>


    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Loads the core configuration saved by SerializeNetworkSpecificData,
    /// then lets derived classes restore their extra settings.
    /// </para>
    /// </remarks>


    /// <summary>
    /// Serializes model-specific data. Override in derived classes.
    /// </summary>
    /// <param name="writer">Binary writer.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Derived models can save extra settings here
    /// (like the number of layers or hidden size).
    /// </para>
    /// </remarks>
    protected virtual void SerializeModelSpecificData(BinaryWriter writer)
    {
        // Default implementation does nothing
        // Derived classes override to add their specific data
    }

    /// <summary>
    /// Deserializes model-specific data. Override in derived classes.
    /// </summary>
    /// <param name="reader">Binary reader.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Derived models load their extra settings here
    /// to restore a saved model correctly.
    /// </para>
    /// </remarks>
    protected virtual void DeserializeModelSpecificData(BinaryReader reader)
    {
        // Default implementation does nothing
        // Derived classes override to read their specific data
    }

    #endregion

    #region IDisposable

    /// <summary>
    /// Disposes resources.
    /// </summary>
    /// <param name="disposing">Whether to dispose managed resources.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Frees memory and file handles (like ONNX sessions)
    /// when you're done with the model.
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
