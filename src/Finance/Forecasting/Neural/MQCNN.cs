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
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Helpers;
using Microsoft.ML.OnnxRuntime;
using OnnxTensors = Microsoft.ML.OnnxRuntime.Tensors;


using AiDotNet.Finance.Base;
namespace AiDotNet.Finance.Forecasting.Neural;

/// <summary>
/// MQCNN (Multi-Quantile Convolutional Neural Network) for probabilistic time series forecasting.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (typically float or double).</typeparam>
/// <remarks>
/// <para>
/// MQCNN is a probabilistic forecasting model that predicts multiple quantiles simultaneously,
/// providing uncertainty estimates along with point forecasts. It uses an encoder-decoder architecture
/// with dilated causal convolutions for temporal modeling.
/// </para>
/// <para>
/// <b>For Beginners:</b> MQCNN gives you confidence intervals with your predictions:
///
/// <b>What are Quantiles?</b>
/// Quantiles are percentiles of the predicted distribution:
/// - 10th percentile (P10): 10% of values fall below this
/// - 50th percentile (P50): The median (50% above, 50% below)
/// - 90th percentile (P90): 90% of values fall below this
///
/// <b>Why Predict Multiple Quantiles?</b>
/// Instead of just saying "tomorrow's price will be $100":
/// - P10: $95 (likely lower bound - 90% chance actual is above this)
/// - P50: $100 (median prediction)
/// - P90: $105 (likely upper bound - 90% chance actual is below this)
///
/// <b>The Architecture:</b>
/// 1. <b>Encoder:</b> Dilated convolutions extract temporal patterns from history
/// 2. <b>Context:</b> Compressed representation of the encoded sequence
/// 3. <b>Decoder:</b> Produces quantile predictions from the context
///
/// <b>Quantile Loss (Pinball Loss):</b>
/// Unlike MSE which penalizes all errors equally, quantile loss:
/// - For P90: Penalizes under-predictions more than over-predictions
/// - For P10: Penalizes over-predictions more than under-predictions
/// - For P50: Equal penalty (reduces to MAE)
///
/// <b>Example Use Cases:</b>
/// - Stock price prediction with confidence bounds
/// - Demand forecasting with safety stock levels
/// - Energy load forecasting with peak/valley estimates
/// </para>
/// <para>
/// <b>Reference:</b> Wen et al., "A Multi-Horizon Quantile Recurrent Forecaster", 2017.
/// https://arxiv.org/abs/1711.11053
/// </para>
/// </remarks>
/// <example>
/// <code>
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.OneDimensional,
///     taskType: NeuralNetworkTaskType.Regression,
///     inputHeight: 60, inputWidth: 1, inputDepth: 1, outputSize: 24);
/// var model = new MQCNN&lt;double&gt;(architecture);
/// var onnxModel = new MQCNN&lt;double&gt;(architecture, "mqcnn.onnx");
/// </code>
/// </example>
[ModelDomain(ModelDomain.Finance)]
[ModelDomain(ModelDomain.TimeSeries)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.ConvolutionalNetwork)]
[ModelTask(ModelTask.Forecasting)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("A Multi-Horizon Quantile Recurrent Forecaster", "https://arxiv.org/abs/1711.11053", Year = 2017, Authors = "Ruofeng Wen, Kari Torkkola, Balakrishnan Narayanaswamy, Dhruv Madeka")]
[PaperOptimizer(OptimizerKind.Adam, LearningRate = 1e-3, WeightDecay = 1e-8, Provenance = RecipeProvenance.ReleasedCode,
    Source = "The paper names no optimizer settings. MQCNNEstimator of GluonTS 0.14.4 trains with gluonts.mx.trainer.Trainer (trainer/_base.py), which "
        + "runs MXNet's Adam at 1e-3 with weight decay 1e-8 added to the gradient and each gradient value "
        + "clipped to 10, for 100 epochs of batches of 32.")]
public partial class MQCNN<T> : ForecastingModelBase<T>, ITrainingObjectiveProvider<T>
{
    #region Execution Mode

    /// <summary>
    /// Indicates whether this network uses native layers (true) or ONNX model (false).
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Native mode allows training from scratch, while ONNX mode
    /// runs a pretrained model for inference only.
    /// </para>
    /// </remarks>
    private readonly bool _useNativeMode;

    #endregion

    
    #region Native Mode Fields

    /// <summary>
    /// Encoder input projection layer.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The first layer that transforms raw input features
    /// into the encoder's internal representation space.
    /// </para>
    /// </remarks>
    private ILayer<T>? _encoderInputProjection;

    /// <summary>
    /// Encoder convolution layers for temporal pattern extraction.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> These layers process the sequence through dilated convolutions,
    /// each with increasing receptive field to capture patterns at different time scales.
    /// </para>
    /// </remarks>
    private readonly List<ILayer<T>> _encoderLayers = [];

    /// <summary>
    /// Context projection layer.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Compresses the encoder output into a fixed-size context
    /// representation that summarizes the historical patterns.
    /// </para>
    /// </remarks>
    private ILayer<T>? _contextLayer;
    private ILayer<T>? _aggregationLayer;

    /// <summary>
    /// Decoder layers for quantile prediction.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> These layers transform the context into predictions
    /// for each quantile at each future time step.
    /// </para>
    /// </remarks>
    private readonly List<ILayer<T>> _decoderLayers = [];

    /// <summary>
    /// Final output layer producing quantile predictions.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Outputs a tensor of shape [forecastHorizon * numQuantiles],
    /// where each time step has predictions for all quantiles (e.g., P10, P50, P90).
    /// </para>
    /// </remarks>
    private ILayer<T>? _outputLayer;

    #endregion

    #region Shared Fields

    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _optimizer;
    private readonly ILossFunction<T> _lossFunction;
    private readonly MQCNNOptions<T> _options;

    private int _lookbackWindow;
    private int _forecastHorizon;
    private int _numFeatures;
    private double[] _quantiles;
    private int _encoderChannels;
    private int _decoderChannels;
    private int _numEncoderLayers;
    private int _numDecoderLayers;
    private int _kernelSize = 3;
    private double _dropout;

    #endregion

    #region IForecastingModel Properties

    /// <inheritdoc/>
    public override int SequenceLength => _lookbackWindow;

    /// <inheritdoc/>
    public override int PredictionHorizon => _forecastHorizon;

    /// <inheritdoc/>
    public override int NumFeatures => _numFeatures;

    /// <inheritdoc/>
    public override int PatchSize => 1;

    /// <inheritdoc/>
    public override int Stride => 1;

    /// <inheritdoc/>
    public override bool IsChannelIndependent => false;

    /// <inheritdoc/>
    public override bool UseNativeMode => _useNativeMode;

    /// <summary>
    /// Gets the number of quantiles this model predicts.
    /// </summary>
    /// <value>The number of quantiles.</value>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> How many percentiles the model outputs. Default is 3
    /// (P10, P50, P90), but you can configure more for finer uncertainty estimation.
    /// </para>
    /// </remarks>
    public int NumQuantiles => _quantiles.Length;

    /// <summary>
    /// Gets the quantile levels being predicted.
    /// </summary>
    /// <value>Array of quantile levels (values between 0 and 1).</value>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The specific percentiles being predicted. Default [0.1, 0.5, 0.9]
    /// gives you the 10th, 50th, and 90th percentiles.
    /// </para>
    /// </remarks>
    public double[] Quantiles => _quantiles;

    #endregion

    #region Constructors

    /// <summary>
    /// Creates an MQCNN using pretrained ONNX model.
    /// </summary>
    /// <param name="architecture">The neural network architecture configuration.</param>
    /// <param name="onnxModelPath">Path to the ONNX model file.</param>
    /// <param name="options">Configuration options for the model.</param>
    /// <param name="optimizer">Optional optimizer for fine-tuning.</param>
    /// <param name="lossFunction">Optional loss function.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Use this constructor to load a pretrained MQCNN model
    /// for inference. The ONNX model should output [forecastHorizon * numQuantiles] values.
    /// </para>
    /// </remarks>
    public MQCNN(
        NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath,
        MQCNNOptions<T>? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture, lossFunction ?? new MeanSquaredErrorLoss<T>(), maxGradNorm: 0.0)
    {
        if (string.IsNullOrWhiteSpace(onnxModelPath))
            throw new ArgumentException("ONNX model path cannot be null or empty.", nameof(onnxModelPath));
        if (!File.Exists(onnxModelPath))
            throw new FileNotFoundException($"ONNX model not found: {onnxModelPath}");

        // A copy: changing the caller's options later must not change this model.
        options = options is null ? new MQCNNOptions<T>() : new MQCNNOptions<T>(options);
        _options = options;
        Options = _options;
        ValidateOptions(options);

        _useNativeMode = false;
        OnnxSession = new InferenceSession(onnxModelPath);
        OnnxModelPath = onnxModelPath;

        _optimizer = optimizer ?? CreateOptimizer();
        _lossFunction = lossFunction ?? new MeanSquaredErrorLoss<T>();

        _lookbackWindow = options.LookbackWindow;
        _forecastHorizon = options.ForecastHorizon;
        _numFeatures = ArchitectureAgreement.SequenceFeatureCount(architecture) is > 0 and var featureCount ? featureCount : 1;
        _quantiles = options.Quantiles;
        _encoderChannels = options.EncoderChannels;
        _decoderChannels = options.DecoderChannels;
        _numEncoderLayers = options.NumEncoderLayers;
        _kernelSize = options.KernelSize;
        _numDecoderLayers = options.NumDecoderLayers;
        _dropout = options.DropoutRate;
    }

    /// <summary>
    /// Creates an MQCNN in native mode for training from scratch.
    /// </summary>
    /// <param name="architecture">The neural network architecture configuration.</param>
    /// <param name="options">Configuration options for the model.</param>
    /// <param name="optimizer">Optional optimizer.</param>
    /// <param name="lossFunction">Optional loss function.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Use this constructor to train a new MQCNN model.
    /// MQCNN is ideal when you need:
    /// - Uncertainty estimates with your forecasts
    /// - Prediction intervals for risk management
    /// - Probabilistic forecasts for decision making under uncertainty
    /// </para>
    /// </remarks>
    public MQCNN(
        NeuralNetworkArchitecture<T> architecture,
        MQCNNOptions<T>? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture, lossFunction ?? new MeanSquaredErrorLoss<T>(), maxGradNorm: 0.0)
    {
        // A copy: changing the caller's options later must not change this model.
        options = options is null ? new MQCNNOptions<T>() : new MQCNNOptions<T>(options);
        _options = options;
        Options = _options;
        ValidateOptions(options);

        _useNativeMode = true;
        OnnxSession = null;
        OnnxModelPath = null;

        _optimizer = optimizer ?? CreateOptimizer();
        _lossFunction = lossFunction ?? new MeanSquaredErrorLoss<T>();

        _lookbackWindow = options.LookbackWindow;
        _forecastHorizon = options.ForecastHorizon;
        _numFeatures = ArchitectureAgreement.SequenceFeatureCount(architecture) is > 0 and var featureCount ? featureCount : 1;
        _quantiles = options.Quantiles;
        _encoderChannels = options.EncoderChannels;
        _decoderChannels = options.DecoderChannels;
        _numEncoderLayers = options.NumEncoderLayers;
        _kernelSize = options.KernelSize;
        _numDecoderLayers = options.NumDecoderLayers;
        _dropout = options.DropoutRate;

        InitializeLayers();
    }

    // GluonTS 0.14.4, mx/trainer/_base.py: Adam with weight decay 1e-8 added to the gradient, then each value clipped to 10.
    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> CreateOptimizer() =>
        new AdamOptimizer<T, Tensor<T>, Tensor<T>>(this, new AdamOptimizerOptions<T, Tensor<T>, Tensor<T>>
        {
            InitialLearningRate = _options.LearningRate,
            Seed = _options.Seed,
            UseAdaptiveBetas = false,
            MaxIterations = _options.Epochs,
            BatchSize = _options.BatchSize,
            Regularization = new AiDotNet.Regularization.L2Regularization<T, Tensor<T>, Tensor<T>>(
                new RegularizationOptions { Type = RegularizationType.L2, Strength = 1e-8 }),
            EnableGradientClipping = true,
            GradientClippingMethod = GradientClippingMethod.ByValue,
            MaxGradientValue = 10.0,
            RegularizationOrder = RegularizationOrder.RegularizeThenClip,
        });

    #endregion

    #region Initialization

    /// <summary>
    /// Initializes the neural network layers for MQCNN.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This sets up the MQCNN architecture:
    /// 1. Dilated causal convolutions over the history (the encoder)
    /// 2. Dense layers that turn the last encoder state into a code per forecast step (the decoder)
    /// 3. The lowest quantile of each step, and the non-negative increments between the quantiles
    /// </para>
    /// </remarks>
    protected override void InitializeLayers()
    {
        if (Architecture.Layers is not null && Architecture.Layers.Count > 0)
        {
            Layers.AddRange(Architecture.Layers);
            ValidateCustomLayersWithOwnershipRollback(Layers);
            if (!IsReferenceNetwork) ExtractLayerReferences();
        }
        else if (_useNativeMode)
        {
            Layers.AddRange(LayerHelper<T>.CreateDefaultMQCNNLayers(
                _lookbackWindow, _forecastHorizon, _numFeatures,
                _quantiles.Length, _encoderChannels, _decoderChannels,
                _numEncoderLayers, _numDecoderLayers, _dropout, _kernelSize));
            ResolveLayerShapes();
        }
    }

    // The reference network starts with a convolution. Layer lists passed in the architecture, and the networks of files
    // saved before this layout, are the chain input projection, encoder, context, decoder, output instead:
    // ForwardCustomLayers runs those, so an older file answers as it did.
    private bool IsReferenceNetwork => Layers.Count > 0 && Layers[0] is Conv1DLayer<T>;

    // Layers after the decoder: the lowest quantile and, with more than one quantile, the increments.
    private int HeadLayers => _quantiles.Length > 1 ? 2 : 1;

    // Gives every dense layer its input width, so the parameters exist before the first forward pass.
    private void ResolveLayerShapes()
    {
        int width = _encoderChannels + 1; // use_residual=True appends the last observed value.
        int decoderEnd = Layers.Count - HeadLayers;
        for (int i = 0; i < Layers.Count; i++)
        {
            if (Layers[i] is not DenseLayer<T> dense) continue;
            bool head = i >= decoderEnd;
            dense.ResolveFromShape(head ? new[] { 1, _forecastHorizon, _decoderChannels } : new[] { 1, width });
            if (!head) width = _forecastHorizon * _decoderChannels;
        }
    }

    /// <summary>
    /// Extracts references to specific layers from the layer collection.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Organizes layers into encoder, context, decoder, and output
    /// components for the forward pass. The encoder extracts patterns, the decoder
    /// produces quantile predictions.
    /// </para>
    /// </remarks>
    private void ExtractLayerReferences()
    {
        int idx = 0;
        _aggregationLayer = null;

        // Encoder input projection
        if (idx < Layers.Count)
            _encoderInputProjection = Layers[idx++];

        // Encoder layers (with optional dropout)
        // The default factory now inserts a GlobalPoolingLayer between the
        // encoder stack and the context dense (paper-faithful Wen et al. 2017
        // sequence-aggregation step), so the encoder-loop upper bound must
        // leave room for: pooling + context + decoder layers + output = 3 + decoder.
        _encoderLayers.Clear();
        int encoderLayersWithDropout = _dropout > 0 ? _numEncoderLayers * 2 : _numEncoderLayers;
        int decoderLayersWithDropoutBound = _dropout > 0 ? _numDecoderLayers * 2 : _numDecoderLayers;
        // Room after the encoder: [pooling (only in layer lists that have one)] + context + decoder + output.
        int pooling = Layers.Any(l => l is GlobalPoolingLayer<T>) ? 1 : 0;
        for (int i = 0; i < encoderLayersWithDropout && idx < Layers.Count - 2 - pooling - decoderLayersWithDropoutBound; i++)
        {
            _encoderLayers.Add(Layers[idx++]);
        }

        // Aggregation step (Wen et al. 2017 MQ-RNN/CNN encoder→context
        // sequence collapse). Capture as _aggregationLayer so the forward
        // pass can invoke it explicitly — MQCNN's private Forward walks
        // typed fields, not Layers[], so a Layers-only insertion would
        // be silently skipped.
        if (idx < Layers.Count && Layers[idx] is GlobalPoolingLayer<T>)
        {
            _aggregationLayer = Layers[idx++];
        }

        // Context layer
        if (idx < Layers.Count)
            _contextLayer = Layers[idx++];

        // Decoder layers (with optional dropout)
        _decoderLayers.Clear();
        int decoderLayersWithDropout = _dropout > 0 ? _numDecoderLayers * 2 : _numDecoderLayers;
        for (int i = 0; i < decoderLayersWithDropout && idx < Layers.Count - 1; i++)
        {
            _decoderLayers.Add(Layers[idx++]);
        }

        // Output layer
        if (idx < Layers.Count)
            _outputLayer = Layers[idx];
    }

    /// <summary>
    /// Validates that custom layers meet MQCNN architectural requirements.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Ensures you have at least encoder, context, decoder, and output layers.
    /// </para>
    /// </remarks>
    protected override void ValidateCustomLayers(List<ILayer<T>> layers)
    {
        base.ValidateCustomLayers(layers);
        if (layers.Count < 4)
        {
            throw new ArgumentException(
                "MQCNN requires at least 4 layers: encoder input, context, decoder, and output.",
                nameof(layers));
        }
    }

    /// <inheritdoc/>
    protected override bool AreLayersCompatible(ILayer<T> prevLayer, ILayer<T> currentLayer)
        => CausalChannelsAgree(prevLayer, currentLayer) ?? base.AreLayersCompatible(prevLayer, currentLayer);

    /// <summary>
    /// Validates the MQCNN options.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Checks that all configuration values are valid:
    /// - Window sizes must be positive
    /// - Quantiles must be between 0 and 1
    /// - Channel counts must be positive
    /// </para>
    /// </remarks>
    private static void ValidateOptions(MQCNNOptions<T> options)
    {
        var errors = new List<string>();

        if (options.LookbackWindow < 1)
            errors.Add("LookbackWindow must be at least 1.");
        if (options.ForecastHorizon < 1)
            errors.Add("ForecastHorizon must be at least 1.");
        if (options.Quantiles == null || options.Quantiles.Length == 0)
            errors.Add("Quantiles must have at least one value.");
        else
        {
            foreach (var q in options.Quantiles)
            {
                if (!(q > 0 && q < 1))
                {
                    errors.Add($"Quantile {q} must be between 0 and 1 (exclusive).");
                    break;
                }
            }
        }
        // The network adds non-negative increments from one quantile to the next, so the levels must rise.
        if (options.Quantiles is { } levels && Enumerable.Range(1, Math.Max(0, levels.Length - 1)).Any(i => levels[i] <= levels[i - 1]))
            errors.Add("Quantiles must be in increasing order without repeats.");

        if (options.KernelSize < 1)
            errors.Add("KernelSize must be at least 1.");
        if (options.NumEncoderLayers > 16)
            errors.Add("NumEncoderLayers must be at most 16, because each layer triples the dilation.");
        if (!(options.LearningRate > 0) || double.IsInfinity(options.LearningRate))
            errors.Add("LearningRate must be finite and positive.");
        if (options.Epochs < 1)
            errors.Add("Epochs must be at least 1.");
        if (options.BatchSize < 1)
            errors.Add("BatchSize must be at least 1.");
        if (options.EncoderChannels < 1)
            errors.Add("EncoderChannels must be at least 1.");
        if (options.DecoderChannels < 1)
            errors.Add("DecoderChannels must be at least 1.");
        if (options.NumEncoderLayers < 1)
            errors.Add("NumEncoderLayers must be at least 1.");
        if (options.NumDecoderLayers < 1)
            errors.Add("NumDecoderLayers must be at least 1.");
        if (!(options.DropoutRate >= 0 && options.DropoutRate < 1))
            errors.Add("DropoutRate must be at least 0 and below 1.");

        if (errors.Count > 0)
            throw new ArgumentException($"Invalid options: {string.Join(", ", errors)}");
    }

    #endregion

    #region NeuralNetworkBase Overrides

    /// <inheritdoc/>
    public override bool SupportsTraining => _useNativeMode;

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the MQCNN model, Predict produces predictions from input data. This is the main inference step of the MQCNN architecture.
    /// </para>
    /// </remarks>
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        return _useNativeMode ? InInferenceMode(() => ForecastNative(input)) : ForecastOnnx(input);
    }

    /// <inheritdoc/>
    /// <remarks>The multi-quantile pinball loss of the forecast against the target (Wen et al. 2017).</remarks>
    protected override IReadOnlyList<Training.TrainingObjective<T>>? DefineTrainingObjectives(Tensor<T> input, Tensor<T> target)
        => _useNativeMode
            ? new[]
            {
                new Training.TrainingObjective<T>(
                    new[] { input, target },
                    data => TrainingLoss(data[0], data[1]))
                {
                    Parameters = () => Training.TapeTrainingStep<T>.CollectParameters(Layers),
                    Optimizer = _optimizer,
                },
            }
            : null;

    /// <inheritdoc/>
    TrainingObjectiveKind ITrainingObjectiveProvider<T>.TrainingObjectiveKind => TrainingObjectiveKind.Supervised;

    /// <inheritdoc/>
    Tensor<T> ITrainingObjectiveProvider<T>.ResolveTrainingTarget(Tensor<T> input, Tensor<T> proposedTarget) => proposedTarget;

    /// <inheritdoc/>
    /// <remarks>
    /// The network answers [batch, horizon * quantiles] while the target has one value per step, so the forecast is
    /// scored with the training loss instead of value by value.
    /// </remarks>
    T ITrainingObjectiveProvider<T>.EvaluateTrainingObjective(Tensor<T> input, Tensor<T> target)
    {
        using var _ = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        return QuantileTrainingLoss(InInferenceMode(() => ForecastNative(input)), target).GetFlat(0);
    }

    /// <inheritdoc/>
    private protected override T HeldOutObjective(Tensor<T> input, Tensor<T> target, ILossFunction<T> loss)
        => EvaluateOnTrainingForward(input, forecast => QuantileTrainingLoss(forecast, target));

    /// <summary>The loss of one training step on a batch of windows.</summary>
    internal Tensor<T> TrainingLoss(Tensor<T> input, Tensor<T> target) => QuantileTrainingLoss(ForwardForTraining(input), target);

    /// <summary>
    /// The loss of GluonTS 0.14.4 (mx/block/quantile_output.py, IncrementalQuantileOutput and QuantileLoss):
    /// 2 * max(q * (y - f), (q - 1) * (y - f)), weighted by crps_weights_pwl and averaged over the quantiles. The trainer
    /// backpropagates the sum over the horizon and divides by the batch size.
    /// </summary>
    /// <param name="predictions">The forecasts of every window, laid out [window, step, quantile].</param>
    /// <param name="target">One value per window and step, or that value repeated for every quantile.</param>
    private Tensor<T> QuantileTrainingLoss(Tensor<T> predictions, Tensor<T> target)
    {
        int horizon = _forecastHorizon, levels = _quantiles.Length;
        int perWindow = horizon * levels, windows = predictions.Length / perWindow;
        if (windows < 1 || predictions.Length != windows * perWindow)
            throw new InvalidOperationException(
                $"MQCNN produced [{string.Join(",", predictions.Shape.ToArray())}]; its last layer must give {horizon} steps x " +
                $"{levels} quantiles = {perWindow} values per window.");

        int rows = windows * horizon;
        Tensor<T> observed;
        if (target.Length == rows)
            observed = Engine.Reshape(target, new[] { rows, 1 });
        else if (target.Length == rows * levels)
            // A target already repeated for every quantile: the mean over its equal columns is the observed value.
            observed = Engine.ReduceMean(Engine.Reshape(target, new[] { rows, levels }), new[] { 1 }, keepDims: true);
        else
            throw new ArgumentException(
                $"MQCNN target [{string.Join(",", target.Shape.ToArray())}] has {target.Length} values; {windows} window(s) of " +
                $"{horizon} steps need {rows}, one per step (or {rows * levels}, one per step and quantile).", nameof(target));

        // Quantiles that are not built from increments get equal weights (QuantileOutput in the same file).
        var weights = IsReferenceNetwork ? CrpsWeights(_quantiles) : Enumerable.Repeat(1.0 / levels, levels).ToArray();
        var under = Coefficients(q => 2.0 * weights[q] * _quantiles[q] / levels);
        var over = Coefficients(q => 2.0 * weights[q] * (_quantiles[q] - 1.0) / levels);
        var error = Engine.TensorSubtract(
            Engine.TensorBroadcastTo(observed, new[] { rows, levels }), Engine.Reshape(predictions, new[] { rows, levels }));
        var pinball = Engine.TensorMax(Engine.TensorMultiply(error, under), Engine.TensorMultiply(error, over));
        var total = Engine.ReduceSum(Engine.Reshape(pinball, new[] { 1, rows * levels }), new[] { 0, 1 }, keepDims: false);
        return Engine.TensorMultiplyScalar(total, NumOps.FromDouble(1.0 / windows));

        Tensor<T> Coefficients(Func<int, double> value)
        {
            var row = Enumerable.Range(0, levels).Select(value).ToArray();
            return Engine.TensorBroadcastTo(
                new Tensor<double>(new[] { 1, levels }, new Vector<double>(row)).Cast<T>(), new[] { rows, levels });
        }
    }

    // quantile_output.py, crps_weights_pwl: the weights that make the weighted loss the CRPS of the piecewise linear quantiles.
    private static double[] CrpsWeights(double[] levels)
    {
        int last = levels.Length - 1;
        return last < 1
            ? Enumerable.Repeat(1.0, levels.Length).ToArray()
            : Enumerable.Range(0, levels.Length)
                .Select(i => 0.5 * (levels[Math.Min(i + 1, last)] - levels[Math.Max(i - 1, 0)])).ToArray();
    }

    // UpdateParameters was an empty override, silently dropping every restore. The base
    // distributes the vector over the declared enumeration.
    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the MQCNN model, GetModelMetadata performs a supporting step in the workflow. It keeps the MQCNN architecture pipeline consistent.
    /// </para>
    /// </remarks>
    public override ModelMetadata<T> GetModelMetadata()
    {
        return new ModelMetadata<T>
        {
            AdditionalInfo = new Dictionary<string, object>
            {
                { "NetworkType", "MQCNN" },
                { "LookbackWindow", _lookbackWindow },
                { "ForecastHorizon", _forecastHorizon },
                { "Quantiles", _quantiles },
                { "NumQuantiles", _quantiles.Length },
                { "EncoderChannels", _encoderChannels },
                { "DecoderChannels", _decoderChannels },
                { "NumEncoderLayers", _numEncoderLayers },
                { "NumDecoderLayers", _numDecoderLayers },
                { "UseNativeMode", _useNativeMode },
                { "ParameterCount", GetParameterCount() }
            },
            ModelDataProvider = () => _useNativeMode ? this.Serialize() : Array.Empty<byte>()
        };
    }

    /// <summary>
    /// Writes MQCNN-specific configuration during serialization.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Saves all the configuration needed to reconstruct this model.
    /// </para>
    /// </remarks>


    /// <summary>
    /// Reads MQCNN-specific configuration during deserialization.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Loads the configuration that was saved during serialization.
    /// </para>
    /// </remarks>


    #endregion

    #region IForecastingModel Implementation

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the MQCNN model, Forecast produces predictions from input data. This is the main inference step of the MQCNN architecture.
    /// </para>
    /// </remarks>
    protected override Tensor<T> ForecastCore(Tensor<T> historicalData, double[]? quantiles)
    {
        var forecast = _useNativeMode ? ForecastNative(historicalData) : ForecastOnnx(historicalData);
        return quantiles is null || quantiles.Length == 0 ? forecast : SelectQuantiles(forecast, quantiles);
    }

    /// <inheritdoc/>
    internal override IReadOnlyList<double> ForecastQuantileLevels => _quantiles;

    // The columns of the requested levels, still laid out [window, step * level].
    private Tensor<T> SelectQuantiles(Tensor<T> forecast, double[] requested)
    {
        var columns = Array.ConvertAll(requested, level =>
        {
            int index = Array.FindIndex(_quantiles, trained => Math.Abs(trained - level) < 1e-9);
            return index >= 0
                ? index
                : throw new ArgumentException(
                    $"This MQCNN forecasts the quantiles {string.Join(", ", _quantiles)}, not {level}. Set MQCNNOptions.Quantiles before training.",
                    nameof(requested));
        });
        if (columns.Length == _quantiles.Length && !columns.Where((column, i) => column != i).Any()) return forecast;
        int rows = forecast.Length / _quantiles.Length;
        var grid = Engine.Reshape(forecast.Contiguous(), new[] { rows, _quantiles.Length });
        var picked = Engine.TensorIndexSelect(grid, new Tensor<int>(new[] { columns.Length }, new Vector<int>(columns)), 1).Contiguous();
        var shape = forecast.Shape.ToArray();
        shape[shape.Length - 1] = shape[shape.Length - 1] / _quantiles.Length * columns.Length;
        return Engine.Reshape(picked, shape);
    }

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> For multi-step forecasting beyond the horizon,
    /// MQCNN rolls forward using the median (P50) prediction as the "point forecast"
    /// for the next step's input.
    /// </para>
    /// </remarks>
    public override Tensor<T> AutoregressiveForecast(Tensor<T> input, int steps)
    {
        if (steps < 1)
            throw new ArgumentOutOfRangeException(nameof(steps), steps, "At least one step must be forecast.");
        var predictions = new List<Tensor<T>>();
        var currentInput = input;

        int stepsRemaining = steps;
        while (stepsRemaining > 0)
        {
            var prediction = Forecast(currentInput, null);

            // Extract median (P50) for rolling forward
            var medianPrediction = ExtractQuantilePrediction(prediction, 0.5);
            predictions.Add(prediction);

            int stepsUsed = Math.Min(_forecastHorizon, stepsRemaining);
            stepsRemaining -= stepsUsed;

            if (stepsRemaining > 0)
            {
                currentInput = ShiftInputWithPredictions(currentInput, medianPrediction, stepsUsed);
            }
        }

        return ConcatenatePredictions(predictions, steps);
    }

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the MQCNN model, Evaluate performs a supporting step in the workflow. It keeps the MQCNN architecture pipeline consistent.
    /// </para>
    /// </remarks>
    public override Dictionary<string, T> Evaluate(Tensor<T> predictions, Tensor<T> actuals)
    {
        var metrics = new Dictionary<string, T>();

        // Calculate overall quantile loss
        T totalQuantileLoss = CalculateQuantileLoss(predictions, actuals);
        metrics["QuantileLoss"] = totalQuantileLoss;

        // Calculate MSE and MAE for median prediction
        var medianPred = ExtractQuantilePrediction(predictions, 0.5);
        var (mse, mae, count) = MeanSquaredAndAbsoluteError(medianPred, actuals);

        metrics["MSE"] = mse;
        metrics["MAE"] = mae;
        metrics["RMSE"] = NumOps.Sqrt(mse);

        // Calculate coverage (percentage of actuals within P10-P90)
        metrics["Coverage"] = CalculateCoverage(predictions, actuals, 0.1, 0.9);

        return metrics;
    }

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the MQCNN model, ApplyInstanceNormalization performs a supporting step in the workflow. It keeps the MQCNN architecture pipeline consistent.
    /// </para>
    /// </remarks>
    public override Tensor<T> ApplyInstanceNormalization(Tensor<T> input)
    {
        return input;
    }

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the MQCNN model, GetFinancialMetrics calculates evaluation metrics. This summarizes how the MQCNN architecture is performing.
    /// </para>
    /// </remarks>
    public override Dictionary<string, T> GetFinancialMetrics()
    {
        T lastLoss = LastLoss is not null ? LastLoss : NumOps.Zero;

        return new Dictionary<string, T>
        {
            ["LookbackWindow"] = NumOps.FromDouble(_lookbackWindow),
            ["ForecastHorizon"] = NumOps.FromDouble(_forecastHorizon),
            ["NumQuantiles"] = NumOps.FromDouble(_quantiles.Length),
            ["EncoderChannels"] = NumOps.FromDouble(_encoderChannels),
            ["DecoderChannels"] = NumOps.FromDouble(_decoderChannels),
            ["LastLoss"] = lastLoss
        };
    }

    #endregion

    #region Forward/Backward Pass

    /// <summary>
    /// Performs the forward pass through MQCNN.
    /// </summary>
    /// <param name="input">A batch [batch, steps, features] or one window [steps, features]; feature 0 is the series itself.</param>
    /// <returns>The forecasts [batch, horizon * quantiles], arranged [t1_q1, t1_q2, t1_q3, t2_q1, ...].</returns>
    /// <remarks>
    /// <para>
    /// The network of MQCNNEstimator in GluonTS 0.14.4 without covariates known in the future and with num_forking = 1
    /// (forecasts start at the end of the window): HierarchicalCausalConv1DEncoder (mx/block/encoder.py), ForkingMLPDecoder
    /// (mx/block/decoder.py) and IncrementalDenseLayerProjection (mx/block/quantile_output.py).
    /// </para>
    /// <para>
    /// <b>For Beginners:</b>
    /// 1. <b>Encoder:</b> causal convolutions read the history; each layer looks three times as far back as the one before.
    /// 2. <b>Decoder:</b> dense layers turn the final encoder state and the last observed value into a code per future step.
    /// 3. <b>Quantiles:</b> each step gets its lowest quantile plus non-negative steps up to the next ones, so the
    ///    quantiles never cross.
    /// </para>
    /// </remarks>
    private Tensor<T> Forward(Tensor<T> input)
    {
        if (!_useNativeMode)
            return ForecastOnnx(input);
        if (!IsReferenceNetwork)
            return ForwardCustomLayers(input);

        var window = ToWindow(input);
        int batch = window.Shape[0], steps = window.Shape[1], levels = _quantiles.Length;
        int decoderEnd = Layers.Count - HeadLayers, index = 0, dilation = 1;

        var state = window;
        for (; Layers[index] is Conv1DLayer<T> or DropoutLayer<T>; index++)
        {
            if (Layers[index] is Conv1DLayer<T>)
            {
                // The first kernel is 2 * KernelSize + 1 wide, so its reach is 2 * KernelSize.
                state = CausalConv1D(Layers[index], state, (dilation == 1 ? 2 * _kernelSize : _kernelSize - 1) * dilation);
                dilation *= 3;
            }
            else
            {
                state = Layers[index].Forward(state);
            }
        }

        // The state at the last step, joined with the last observed value (encoder.py, use_residual).
        var code = Engine.TensorConcatenate(
            new[] { LastTimeStep(state), Engine.TensorNarrow(LastTimeStep(window), 1, 0, 1).Contiguous() }, axis: 1);
        for (; index < decoderEnd; index++) code = Layers[index].Forward(code);
        // decoder.py: ReLU between the decoder's layers, softplus after the last.
        code = Engine.Reshape(Engine.Softplus(code), new[] { batch, _forecastHorizon, _decoderChannels });

        var quantiles = Layers[decoderEnd].Forward(code);
        if (levels > 1)
        {
            // Quantile j is the lowest one plus the first j increments: a product with an upper triangle of ones.
            var increments = Engine.TensorConcatenate(new[] { quantiles, Layers[decoderEnd + 1].Forward(code) }, axis: 2);
            var ones = Enumerable.Range(0, levels * levels).Select(i => i / levels <= i % levels ? 1.0 : 0.0).ToArray();
            var accumulate = new Tensor<double>(new[] { levels, levels }, new Vector<double>(ones)).Cast<T>();
            quantiles = Engine.TensorMatMul(Engine.Reshape(increments, new[] { batch * _forecastHorizon, levels }), accumulate);
        }

        return Engine.Reshape(quantiles, new[] { batch, _forecastHorizon * levels });
    }

    // Reads [batch, steps, features], [steps, features], [batch, steps] of a single series, or one flat window.
    private Tensor<T> ToWindow(Tensor<T> input)
    {
        if (input.Rank == 3 && input.Shape[2] == _numFeatures) return input;
        if (input.Rank == 2 && input.Shape[1] == _numFeatures) return Engine.Reshape(input, new[] { 1, input.Shape[0], _numFeatures });
        if (input.Rank == 2 && _numFeatures == 1) return Engine.Reshape(input, new[] { input.Shape[0], input.Shape[1], 1 });
        if (input.Rank == 1 && input.Length % _numFeatures == 0)
            return Engine.Reshape(input, new[] { 1, input.Length / _numFeatures, _numFeatures });
        throw new ArgumentException(
            $"MQCNN expects a window [steps, {_numFeatures}] or a batch [batch, steps, {_numFeatures}] but got " +
            $"[{string.Join(", ", input.Shape.ToArray())}].", nameof(input));
    }

    // The chain input projection, encoder, context, decoder, output for layers passed in the architecture.
    private Tensor<T> ForwardCustomLayers(Tensor<T> input)
    {
        // Loading a file replaces the layers.
        if (!ReferenceEquals(_encoderInputProjection, Layers[0])) ExtractLayerReferences();
        var current = input;

        // Encoder input projection
        if (_encoderInputProjection is not null)
            current = _encoderInputProjection.Forward(current);

        // Encoder: dilated causal convolutions, layer i with dilation 2^i, over [B, seq, C].
        int convolution = 0;
        foreach (var layer in _encoderLayers)
        {
            if (layer is Conv1DLayer<T> && current.Rank >= 2)
            {
                int leftPadding = (_kernelSize - 1) * (1 << convolution);
                current = CausalConv1D(layer, current, leftPadding);
                convolution++;
            }
            else
            {
                current = layer.Forward(current);
            }
        }

        // Aggregation (Wen et al. 2017): the context is the encoder state at the last input step, [B, seq, C] -> [B, C].
        // Custom layer lists that include a pooling layer keep it.
        if (_aggregationLayer is not null && current.Shape.Length >= 3)
            current = _aggregationLayer.Forward(current);
        else if (convolution > 0 && current.Rank == 3)
            current = Engine.TensorSliceAxis(current, 1, current.Shape[1] - 1);
        else if (convolution > 0 && current.Rank == 2 && input.Rank == 2)
            current = Engine.Reshape(Engine.TensorSliceAxis(current, 0, current.Shape[0] - 1), new[] { 1, current.Shape[1] });

        // Context layer
        if (_contextLayer is not null)
            current = _contextLayer.Forward(current);

        // Decoder layers
        foreach (var layer in _decoderLayers)
        {
            current = layer.Forward(current);
        }

        // Output layer
        if (_outputLayer is not null)
            current = _outputLayer.Forward(current);

        return current;
    }

    #endregion

    #region Quantile Loss Methods

    /// <summary>
    /// Calculates the quantile loss (pinball loss) for the predictions.
    /// </summary>
    /// <param name="predictions">Predicted values arranged as [t1_q1, t1_q2, ..., t2_q1, t2_q2, ...].</param>
    /// <param name="actuals">Actual values (one per time step).</param>
    /// <returns>The average quantile loss across all time steps and quantiles.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Quantile loss (also called pinball loss) penalizes
    /// predictions differently based on the quantile level:
    ///
    /// For quantile q and error e = actual - predicted:
    /// - If e >= 0 (under-prediction): loss = q * e
    /// - If e &lt; 0 (over-prediction): loss = (q - 1) * e = (1 - q) * |e|
    ///
    /// Example for q = 0.9 (90th percentile):
    /// - Under-predict by 10: loss = 0.9 * 10 = 9
    /// - Over-predict by 10: loss = 0.1 * 10 = 1
    /// This makes the model prefer over-predicting for high quantiles.
    /// </para>
    /// </remarks>
    private T CalculateQuantileLoss(Tensor<T> predictions, Tensor<T> actuals)
    {
        // Pinball loss over the [step, quantile] entries that have both a prediction and an actual:
        // q * e when e = actual - predicted is not negative, (q - 1) * e otherwise.
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        var (error, count) = QuantileErrors(predictions, actuals);
        if (count == 0)
            return NumOps.Zero;
        var negative = Engine.TensorLessThan(error, NumOps.Zero);
        var loss = Engine.TensorWhere(
            negative,
            Engine.TensorMultiply(QuantileRow(QuantileCoefficient.LevelMinusOne, count), error),
            Engine.TensorMultiply(QuantileRow(QuantileCoefficient.Level, count), error));
        return NumOps.Divide(Engine.TensorSum(loss), NumOps.FromDouble(count));
    }

    /// <summary>
    /// actual[t] - predicted[t * Q + q] for the leading entries t &lt; min(horizon, actuals) whose
    /// prediction exists (a row-major prefix of the [step, quantile] grid), and how many there are.
    /// </summary>
    private (Tensor<T> Error, int Count) QuantileErrors(Tensor<T> predictions, Tensor<T> actuals)
    {
        int levels = _quantiles.Length;
        int steps = actuals.Length;
        int count = levels == 0 || steps <= 0 ? 0 : Math.Min(steps * levels, predictions.Length);
        if (count == 0)
            return (new Tensor<T>(new[] { 0 }), 0);
        int rows = (count + levels - 1) / levels;
        var actualColumn = Engine.Reshape(
            Engine.TensorNarrow(Engine.Reshape(actuals.Contiguous(), new[] { actuals.Length }), 0, 0, rows), new[] { rows, 1 });
        var repeated = Engine.Reshape(Engine.TensorBroadcastTo(actualColumn, new[] { rows, levels }).Contiguous(), new[] { rows * levels });
        var predicted = Engine.TensorNarrow(Engine.Reshape(predictions.Contiguous(), new[] { predictions.Length }), 0, 0, count);
        return (Engine.TensorSubtract(Engine.TensorNarrow(repeated, 0, 0, count).Contiguous(), predicted.Contiguous()), count);
    }

    /// <summary>The per-level pinball coefficients, one row per <see cref="QuantileCoefficient"/>.</summary>
    private Tensor<T>? _quantileCoefficients;

    /// <summary>The quantile levels <see cref="_quantileCoefficients"/> was built from.</summary>
    private double[] _quantileCoefficientLevels = Array.Empty<double>();

    /// <summary>Rows of the cached per-level coefficient table.</summary>
    private enum QuantileCoefficient
    {
        /// <summary>q</summary>
        Level = 0,
        /// <summary>q - 1</summary>
        LevelMinusOne = 1,
        /// <summary>-q</summary>
        NegativeLevel = 2,
        /// <summary>1 - q</summary>
        OneMinusLevel = 3
    }

    /// <summary>A per-level coefficient tiled over the first count entries of the [step, quantile] grid.</summary>
    private Tensor<T> QuantileRow(QuantileCoefficient coefficient, int count)
    {
        int levels = _quantiles.Length;
        // Quantiles exposes the level array itself, so a caller can change a level after the table is built:
        // rebuild whenever the levels differ from the ones it was built from.
        if (_quantileCoefficients is null || !_quantileCoefficientLevels.SequenceEqual(_quantiles))
        {
            // The configured levels are converted once, with the same double arithmetic master used per use
            // (q, q - 1, -q, 1 - q), and cast to T in one whole-table conversion.
            var table = _quantiles
                .Concat(_quantiles.Select(q => q - 1))
                .Concat(_quantiles.Select(q => -q))
                .Concat(_quantiles.Select(q => 1 - q))
                .ToArray();
            _quantileCoefficients = new Tensor<double>(new[] { 4, levels }, new Vector<double>(table)).Cast<T>();
            _quantileCoefficientLevels = (double[])_quantiles.Clone();
        }

        int rows = (count + levels - 1) / levels;
        var row = Engine.TensorNarrow(_quantileCoefficients, 0, (int)coefficient, 1);
        var tiled = Engine.TensorBroadcastTo(row.Contiguous(), new[] { rows, levels });
        return Engine.TensorNarrow(Engine.Reshape(tiled.Contiguous(), new[] { rows * levels }), 0, 0, count).Contiguous();
    }

    /// <summary>
    /// Extracts predictions for a specific quantile level.
    /// </summary>
    /// <param name="predictions">Full prediction tensor with all quantiles.</param>
    /// <param name="targetQuantile">The quantile level to extract (e.g., 0.5 for median).</param>
    /// <returns>Tensor containing only the predictions for the specified quantile.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Since MQCNN outputs all quantiles interleaved,
    /// this extracts just one quantile (like the median) for analysis or rolling forecasts.
    /// </para>
    /// </remarks>
    private Tensor<T> ExtractQuantilePrediction(Tensor<T> predictions, double targetQuantile)
    {
        // Find the index of the closest quantile
        int qIdx = 0;
        double minDiff = double.MaxValue;
        for (int q = 0; q < _quantiles.Length; q++)
        {
            double diff = Math.Abs(_quantiles[q] - targetQuantile);
            if (diff < minDiff)
            {
                minDiff = diff;
                qIdx = q;
            }
        }

        // Extract predictions for this quantile
        int rows = predictions.Length / _quantiles.Length;
        var result = new Tensor<T>(new[] { rows });
        for (int t = 0; t < rows; t++)
        {
            int predIdx = t * _quantiles.Length + qIdx;
            if (predIdx < predictions.Length)
            {
                result.Data.Span[t] = predictions.Data.Span[predIdx];
            }
        }

        return result;
    }

    /// <summary>
    /// Calculates the coverage percentage (fraction of actuals within prediction interval).
    /// </summary>
    /// <param name="predictions">Predicted quantiles.</param>
    /// <param name="actuals">Actual values.</param>
    /// <param name="lowerQuantile">Lower bound quantile (e.g., 0.1).</param>
    /// <param name="upperQuantile">Upper bound quantile (e.g., 0.9).</param>
    /// <returns>Fraction of actuals within the prediction interval.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Coverage measures how well the prediction intervals
    /// capture the actual values. For an 80% interval (P10 to P90), we expect
    /// about 80% of actuals to fall within this range.
    /// </para>
    /// </remarks>
    private T CalculateCoverage(Tensor<T> predictions, Tensor<T> actuals, double lowerQuantile, double upperQuantile)
    {
        var lowerPred = ExtractQuantilePrediction(predictions, lowerQuantile);
        var upperPred = ExtractQuantilePrediction(predictions, upperQuantile);

        int total = Math.Min(lowerPred.Length, actuals.Length);
        if (total == 0)
            return NumOps.Zero;

        // Share of steps whose actual lies in [lower, upper] (a NaN anywhere counts as not covered).
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        Tensor<T> Leading(Tensor<T> t) => Engine.TensorNarrow(Engine.Reshape(t.Contiguous(), new[] { t.Length }), 0, 0, total).Contiguous();
        var actual = Leading(actuals);
        var lower = Leading(lowerPred);
        var upper = Leading(upperPred);
        var aboveLower = Engine.TensorAdd(Engine.TensorGreaterThan(actual, lower), Engine.TensorEquals(actual, lower));
        var belowUpper = Engine.TensorAdd(Engine.TensorGreaterThan(upper, actual), Engine.TensorEquals(upper, actual));
        int covered = Engine.TensorCountNonzero(Engine.TensorMultiply(aboveLower, belowUpper));
        return NumOps.FromDouble((double)covered / total);
    }

    #endregion

    #region Inference Methods

    /// <inheritdoc />
    /// <remarks>MQCNN transposes channels and time around its causal convolutions.</remarks>
    private protected override bool ForwardIsLayerChain => false;

    /// <summary>
    /// Performs native mode forecasting.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Uses the trained neural network layers to produce
    /// quantile predictions from the input sequence.
    /// </para>
    /// </remarks>
    private Tensor<T> ForecastNative(Tensor<T> input)
    {
        // No training-mode switch here: Forecast, PredictCore and the sampling loops run this in inference mode,
        // and a training forward that reaches it must keep dropout and batch normalization in training mode.
        return Forward(input);
    }

    /// <summary>
    /// Performs ONNX mode forecasting.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Uses a pretrained ONNX model for fast inference.
    /// ONNX Runtime provides optimized execution on CPUs and GPUs.
    /// </para>
    /// </remarks>
    protected override Tensor<T> ForecastOnnx(Tensor<T> input)
    {
        if (OnnxSession is null)
            throw new InvalidOperationException("ONNX session is not initialized.");

        // Convert input to float array
        var inputData = new float[input.Length];
        NumOps.ToFloatSpan(input.Data.Span.Slice(0, input.Length), inputData.AsSpan(0, input.Length));

        // Create ONNX tensor using input shape
        var onnxInput = new OnnxTensors.DenseTensor<float>(inputData, input._shape);
        var inputMeta = OnnxSession.InputMetadata;
        string inputName = inputMeta.Keys.First();

        var inputs = new List<NamedOnnxValue>
        {
            NamedOnnxValue.CreateFromTensor(inputName, onnxInput)
        };

        // Run inference
        using var results = OnnxSession.Run(inputs);
        var outputTensor = results.First().AsTensor<float>();

        // Convert back to Tensor<T>
        var outputShape = outputTensor.Dimensions.ToArray();
        var outputData = new T[outputTensor.Length];
        NumOps.FromFloatSpan(outputTensor.ToDenseTensor().Buffer.Span.Slice(0, (int)outputTensor.Length), outputData.AsSpan(0, (int)outputTensor.Length));

        return new Tensor<T>(outputShape, new Vector<T>(outputData));
    }

    #endregion

    #region Helper Methods

    /// <summary>
    /// Shifts input tensor by incorporating predictions for autoregressive forecasting.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> For multi-step forecasting, we slide the input window forward
    /// and add our predictions as new "history" for the next forecast.
    /// </para>
    /// </remarks>
    protected override Tensor<T> ShiftInputWithPredictions(Tensor<T> input, Tensor<T> predictions, int stepsUsed)
    {
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        var window = ToWindow(input);
        int batch = window.Shape[0], steps = window.Shape[1];
        int predicted = Math.Min(stepsUsed, predictions.Length / batch), used = Math.Min(predicted, steps);
        // The newest `used` forecasts enter the window; the other features keep their last known values.
        var added = Engine.TensorNarrow(
            Engine.Reshape(predictions, new[] { batch, predictions.Length / batch, 1 }), 1, predicted - used, used);
        if (_numFeatures > 1)
        {
            var lastKnown = Engine.TensorNarrow(Engine.TensorNarrow(window, 1, steps - 1, 1), 2, 1, _numFeatures - 1);
            added = Engine.TensorConcatenate(
                new[] { added, Engine.TensorBroadcastTo(lastKnown, new[] { batch, used, _numFeatures - 1 }) }, axis: 2);
        }

        var shifted = used == steps
            ? added
            : Engine.TensorConcatenate(new[] { Engine.TensorNarrow(window, 1, used, steps - used), added }, axis: 1);
        return Engine.Reshape(shifted.Contiguous(), input.Shape.ToArray());
    }

    /// <summary>
    /// Concatenates multiple prediction tensors for extended horizons.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> When forecasting beyond the model's horizon,
    /// we combine multiple prediction batches into one result.
    /// </para>
    /// </remarks>
    protected override Tensor<T> ConcatenatePredictions(List<Tensor<T>> predictions, int totalSteps)
    {
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        int perWindow = _forecastHorizon * _quantiles.Length, batch = predictions[0].Length / perWindow;
        var rows = predictions.Select(p => Engine.Reshape(p.Contiguous(), new[] { batch, perWindow })).ToArray();
        var joined = rows.Length == 1 ? rows[0] : Engine.TensorConcatenate(rows, axis: 1);
        int wanted = totalSteps * _quantiles.Length;
        var forecast = Engine.TensorNarrow(joined, 1, 0, wanted).Contiguous();
        // One window keeps the flat layout this method has always returned.
        return batch == 1 ? Engine.Reshape(forecast, new[] { wanted }) : forecast;
    }

    #endregion

    #region IDisposable

    /// <summary>
    /// Disposes resources used by the MQCNN model.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Releases the ONNX session and other resources when the model
    /// is no longer needed.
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

