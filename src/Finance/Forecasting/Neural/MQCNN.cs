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
public partial class MQCNN<T> : ForecastingModelBase<T>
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
        : base(architecture, lossFunction ?? new MeanSquaredErrorLoss<T>(), 1.0)
    {
        if (string.IsNullOrWhiteSpace(onnxModelPath))
            throw new ArgumentException("ONNX model path cannot be null or empty.", nameof(onnxModelPath));
        if (!File.Exists(onnxModelPath))
            throw new FileNotFoundException($"ONNX model not found: {onnxModelPath}");

        options ??= new MQCNNOptions<T>();
        _options = options;
        Options = _options;
        ValidateOptions(options);

        _useNativeMode = false;
        OnnxSession = new InferenceSession(onnxModelPath);
        OnnxModelPath = onnxModelPath;

        _optimizer = optimizer ?? new AdamOptimizer<T, Tensor<T>, Tensor<T>>(this,
            new AdamOptimizerOptions<T, Tensor<T>, Tensor<T>>
            {
                MaxIterations = _options.Epochs,
                BatchSize = _options.BatchSize,
                InitialLearningRate = _options.LearningRate
            });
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
        : base(architecture, lossFunction ?? new MeanSquaredErrorLoss<T>(), 1.0)
    {
        options ??= new MQCNNOptions<T>();
        _options = options;
        Options = _options;
        ValidateOptions(options);

        _useNativeMode = true;
        OnnxSession = null;
        OnnxModelPath = null;

        _optimizer = optimizer ?? new AdamOptimizer<T, Tensor<T>, Tensor<T>>(this,
            new AdamOptimizerOptions<T, Tensor<T>, Tensor<T>>
            {
                MaxIterations = _options.Epochs,
                BatchSize = _options.BatchSize,
                InitialLearningRate = _options.LearningRate
            });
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

    #endregion

    #region Initialization

    /// <summary>
    /// Initializes the neural network layers for MQCNN.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This sets up the MQCNN architecture:
    /// 1. Encoder input projection
    /// 2. Encoder convolution layers (with dropout)
    /// 3. Context compression layer
    /// 4. Decoder layers (with dropout)
    /// 5. Output layer for quantile predictions
    /// </para>
    /// </remarks>
    protected override void InitializeLayers()
    {
        if (Architecture.Layers is not null && Architecture.Layers.Count > 0)
        {
            Layers.AddRange(Architecture.Layers);
            ValidateCustomLayersWithOwnershipRollback(Layers);
            ExtractLayerReferences();
        }
        else if (_useNativeMode)
        {
            Layers.AddRange(LayerHelper<T>.CreateDefaultMQCNNLayers(
                _lookbackWindow, _forecastHorizon, _numFeatures,
                _quantiles.Length, _encoderChannels, _decoderChannels,
                _numEncoderLayers, _numDecoderLayers, _dropout, _kernelSize));

            ExtractLayerReferences();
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
                if (q <= 0 || q >= 1)
                {
                    errors.Add($"Quantile {q} must be between 0 and 1 (exclusive).");
                    break;
                }
            }
        }
        if (options.EncoderChannels < 1)
            errors.Add("EncoderChannels must be at least 1.");
        if (options.DecoderChannels < 1)
            errors.Add("DecoderChannels must be at least 1.");
        if (options.NumEncoderLayers < 1)
            errors.Add("NumEncoderLayers must be at least 1.");
        if (options.NumDecoderLayers < 1)
            errors.Add("NumDecoderLayers must be at least 1.");
        if (options.DropoutRate < 0 || options.DropoutRate >= 1)
            errors.Add("DropoutRate must be between 0 and 1 (exclusive).");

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
        => new[]
        {
            new Training.TrainingObjective<T>(
                new[] { input, target },
                data => ComputeMultiQuantilePinballLossTape(ForwardForTraining(data[0]), data[1]))
            {
                Parameters = () => Training.TapeTrainingStep<T>.CollectParameters(Layers),
            },
        };

    /// <summary>
    /// Tape-aware multi-quantile pinball loss. The model's flat output
    /// layout [t1_q1, t1_q2, …, t2_q1, t2_q2, …] gets reshaped so each
    /// quantile can be sliced out with a tape-tracked op; each slice
    /// then feeds the standard pinball formula
    /// <c>max(q*(target-pred), (q-1)*(target-pred))</c>. The per-
    /// quantile losses are summed (equal-weight across the quantile
    /// grid) and then mean-reduced over the horizon dimension.
    /// </summary>
    private Tensor<T> ComputeMultiQuantilePinballLossTape(Tensor<T> predictions, Tensor<T> target)
    {
        int horizon = _forecastHorizon;
        int numQ = _quantiles.Length;

        // Reshape predictions to [horizon, numQ] so we can slice per
        // quantile. The flat-vs-batched shapes are normalized to the
        // simple rank-2 form the loss computation expects.
        var predFlat = predictions;
        if (predFlat.Rank != 2 || predFlat.Shape[0] != horizon || predFlat.Shape[1] != numQ)
        {
            int total = horizon * numQ;
            if (predFlat.Length < total)
                throw new InvalidOperationException(
                    $"MQCNN output length {predFlat.Length} is smaller than horizon*quantiles " +
                    $"({horizon}*{numQ}={total}); check _forecastHorizon / _quantiles.");
            // The network's head is expected to emit exactly horizon*numQ
            // elements (either rank-2 [horizon, numQ] or a rank-1 flat buffer
            // of that length). A longer output means the head is returning a
            // rank-3 [batch, seq, numQ] or similar and we have no
            // deterministic rule for which window to train against — slicing
            // the first elements would silently discard the forecast window
            // and train against the past. Fail loudly so the head shape gets
            // fixed upstream.
            if (predFlat.Length > total)
            {
                throw new InvalidOperationException(
                    $"MQCNN output length {predFlat.Length} exceeds horizon*quantiles "
                    + $"({horizon}*{numQ}={total}); shape=[{string.Join(",", predFlat.Shape.ToArray())}]. "
                    + "The output head must project to exactly horizon*numQuantiles elements — "
                    + "a larger tensor is ambiguous (which window is the forecast?) and would "
                    + "silently train against the wrong slice.");
            }
            predFlat = Engine.Reshape(predFlat, new[] { horizon, numQ });
        }

        // Align target to [horizon]. Accept three shapes:
        //   (a) [horizon]                — one ground-truth value per step (canonical)
        //   (b) [batch, horizon]         — single-batch wrapped scalar targets
        //   (c) [horizon * numQ] / [batch, horizon*numQ] — quantile-replicated
        //       targets (Wen et al. 2017's pinball loss compares each quantile
        //       prediction to the same per-step ground truth; a caller that
        //       pre-broadcasts the target to match the prediction shape is
        //       semantically equivalent — reduce to [horizon] before pinball).
        Tensor<T> targetVec;
        int hxQ = horizon * numQ;
        if (target.Rank == 1 && target.Length == horizon)
        {
            targetVec = target;
        }
        else if (target.Length == horizon)
        {
            targetVec = Engine.Reshape(target, new[] { horizon });
        }
        else if (target.Length == hxQ)
        {
            // Reshape to [horizon, numQ] and average across the quantile axis —
            // every column is identical when the caller broadcasts a single
            // ground-truth value across all quantiles, so the mean is the
            // original scalar per timestep.
            var reshaped = Engine.Reshape(target, new[] { horizon, numQ });
            targetVec = Engine.ReduceMean(reshaped, axes: new[] { 1 }, keepDims: false);
        }
        else
        {
            throw new InvalidOperationException(
                $"MQCNN target length {target.Length} (shape=[{string.Join(",", target.Shape.ToArray())}]) "
                + $"does not match horizon {horizon} (or horizon*numQuantiles {hxQ}). The caller must "
                + "pass exactly horizon elements (one ground-truth per step) — silently slicing would "
                + "train against the wrong window.");
        }

        // Accumulate per-quantile pinball losses.
        Tensor<T>? totalLoss = null;
        for (int q = 0; q < numQ; q++)
        {
            // predQ shape: [horizon]. Slice the q-th column.
            var predQ = Engine.TensorSliceAxis(predFlat, axis: 1, index: q);
            if (predQ.Rank != 1)
                predQ = Engine.Reshape(predQ, new[] { horizon });

            var diff = Engine.TensorSubtract(targetVec, predQ);
            T qVal = NumOps.FromDouble(_quantiles[q]);
            T qMinusOne = NumOps.Subtract(qVal, NumOps.One);

            var qDiff = Engine.TensorMultiplyScalar(diff, qVal);
            var qm1Diff = Engine.TensorMultiplyScalar(diff, qMinusOne);
            var pinballPerStep = Engine.TensorMax(qDiff, qm1Diff);

            var quantileLoss = Engine.ReduceMean(pinballPerStep, new[] { 0 }, keepDims: false);
            totalLoss = totalLoss is null ? quantileLoss : Engine.TensorAdd(totalLoss, quantileLoss);
        }

        if (totalLoss is null)
            throw new InvalidOperationException("MQCNN pinball loss: no quantiles were configured.");

        // Average across the quantile grid so the scalar magnitude is
        // comparable to single-quantile baselines.
        return Engine.TensorMultiplyScalar(totalLoss, NumOps.FromDouble(1.0 / numQ));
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

    /// <summary>
    /// Forecasts every step of the horizon at the trained quantile levels, or at the requested ones.
    /// </summary>
    /// <param name="historicalData">The history.</param>
    /// <param name="quantiles">
    /// The levels to return, each one of <see cref="Quantiles"/>; null returns every trained level.
    /// </param>
    /// <returns>The values [batch, horizon x levels], the levels of one step next to each other.</returns>
    /// <exception cref="ArgumentException">A requested level was not trained.</exception>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> MQCNN learns one output per quantile level, so it can only answer for the levels it was
    /// trained on. Set <c>MQCNNOptions.Quantiles</c> before training to the levels you need.
    /// </para>
    /// </remarks>
    protected override Tensor<T> ForecastCore(Tensor<T> historicalData, double[]? quantiles)
    {
        if (quantiles is { Length: > 0 })
            ForecastQuantiles<T>.ValidateLevels(quantiles);
        var prediction = _useNativeMode ? ForecastNative(historicalData) : ForecastOnnx(historicalData);
        return quantiles is { Length: > 0 } ? SelectQuantiles(prediction, quantiles) : prediction;
    }

    /// <summary>The columns of [batch, horizon x trained levels] that belong to the requested levels.</summary>
    private Tensor<T> SelectQuantiles(Tensor<T> prediction, double[] quantiles)
    {
        int perRow = _forecastHorizon * _quantiles.Length;
        if (prediction.Length == 0 || prediction.Length % perRow != 0)
            throw new InvalidOperationException(
                $"MQCNN produced {prediction.Length} values, which is not whole rows of {_forecastHorizon} steps x {_quantiles.Length} levels.");
        int rows = prediction.Length / perRow;
        var grid = Engine.Reshape(prediction.Contiguous(), new[] { rows, _forecastHorizon, _quantiles.Length });
        var selected = ForecastQuantiles<T>.SelectTrained(grid, _quantiles, quantiles).Contiguous();
        int width = _forecastHorizon * quantiles.Length;
        return Engine.Reshape(selected, prediction.Rank == 1 ? new[] { width } : new[] { rows, width });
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
        // [batch, steps, quantiles]; the median rolls the window forward.
        => RollForecast(input, steps, chunk => Engine.Reshape(
            ExtractQuantilePrediction(chunk, 0.5), new[] { chunk.Shape[0], _forecastHorizon, 1 }));

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the MQCNN model, Evaluate performs a supporting step in the workflow. It keeps the MQCNN architecture pipeline consistent.
    /// </para>
    /// </remarks>
    public override Dictionary<string, T> Evaluate(Tensor<T> predictions, Tensor<T> actuals)
    {
        if (predictions is null) throw new ArgumentNullException(nameof(predictions));
        if (actuals is null) throw new ArgumentNullException(nameof(actuals));
        var forecast = Forecast(predictions).Contiguous();
        actuals = actuals.Contiguous();
        if (forecast.Length != actuals.Length * _quantiles.Length)
            throw new ArgumentException(
                $"MQCNN forecast {forecast.Length / _quantiles.Length} values but got {actuals.Length} targets: pass one for " +
                "each forecast step of each row.", nameof(actuals));

        var metrics = new Dictionary<string, T>();

        // Calculate overall quantile loss
        T totalQuantileLoss = CalculateQuantileLoss(forecast, actuals);
        metrics["QuantileLoss"] = totalQuantileLoss;

        // Calculate MSE and MAE for median prediction
        var medianPred = ExtractQuantilePrediction(forecast, 0.5);
        var (mse, mae, count) = MeanSquaredAndAbsoluteError(medianPred, actuals);

        metrics["MSE"] = mse;
        metrics["MAE"] = mae;
        metrics["RMSE"] = NumOps.Sqrt(mse);

        // Calculate coverage (percentage of actuals within P10-P90)
        metrics["Coverage"] = CalculateCoverage(forecast, actuals, 0.1, 0.9);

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
    /// <param name="input">Input tensor of shape [batch, lookback_window * features].</param>
    /// <returns>Output tensor of shape [batch, forecast_horizon * num_quantiles].</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The MQCNN forward pass:
    ///
    /// 1. <b>Encoder Input</b>: Project raw features to encoder dimension
    ///
    /// 2. <b>Encoder Layers</b>: Apply dilated convolutions for temporal patterns
    ///
    /// 3. <b>Context</b>: Compress encoder output to context representation
    ///
    /// 4. <b>Decoder Layers</b>: Process context for quantile prediction
    ///
    /// 5. <b>Output</b>: Generate [forecastHorizon * numQuantiles] predictions
    ///
    /// The output is arranged as: [t1_q1, t1_q2, t1_q3, t2_q1, t2_q2, t2_q3, ...]
    /// where t=time step and q=quantile.
    /// </para>
    /// </remarks>
    private Tensor<T> Forward(Tensor<T> input)
    {
        if (!_useNativeMode)
            return ForecastOnnx(input);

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
    /// Calculates the gradient of quantile loss for backpropagation.
    /// </summary>
    /// <param name="predictions">Predicted values.</param>
    /// <param name="actuals">Actual values.</param>
    /// <returns>Gradient tensor for backpropagation.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The gradient of quantile loss is:
    /// - If actual >= predicted: gradient = -q (we should have predicted higher)
    /// - If actual &lt; predicted: gradient = 1-q (we should have predicted lower)
    ///
    /// This asymmetric gradient is what makes the model learn different quantiles.
    /// </para>
    /// </remarks>
    private Tensor<T> CalculateQuantileLossGradient(Tensor<T> predictions, Tensor<T> actuals)
    {
        int totalElements = _forecastHorizon * _quantiles.Length;
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        var (error, count) = QuantileErrors(predictions, actuals);
        if (count == 0)
            return new Tensor<T>(predictions._shape);

        // -q / N where actual - predicted >= 0 (under-prediction), (1 - q) / N otherwise (NaN included).
        var notNegative = Engine.TensorAdd(
            Engine.TensorGreaterThan(error, NumOps.Zero), Engine.TensorEquals(error, NumOps.Zero));
        var total = NumOps.FromDouble(totalElements);
        var grad = Engine.TensorWhere(
            notNegative,
            Engine.TensorDivideScalar(QuantileRow(QuantileCoefficient.NegativeLevel, count), total),
            Engine.TensorDivideScalar(QuantileRow(QuantileCoefficient.OneMinusLevel, count), total));
        var flat = count == predictions.Length
            ? grad
            : Engine.TensorConcatenate(new[] { grad, new Tensor<T>(new[] { predictions.Length - count }) }, 0);
        return Engine.Reshape(flat, predictions._shape);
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

        // Every row holds [step, quantile] pairs, so this is one column of the [rows * steps, quantiles] table.
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        int cells = predictions.Length / _quantiles.Length;
        var table = Engine.Reshape(predictions.Contiguous(), new[] { cells, _quantiles.Length });
        return Engine.Reshape(Engine.TensorNarrow(table, 1, qIdx, 1).Contiguous(), new[] { cells });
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

        int total = actuals.Length;
        if (total == 0)
            return NumOps.Zero;
        if (lowerPred.Length < total || upperPred.Length < total)
            throw new IndexOutOfRangeException("Index was outside the bounds of the array.");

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
        int totalElements = _lookbackWindow * _numFeatures;
        var newInput = new Tensor<T>(input._shape);

        // Shift old values left
        int shift = stepsUsed * _numFeatures;
        for (int i = 0; i < totalElements - shift; i++)
        {
            newInput.Data.Span[i] = input.Data.Span[i + shift];
        }

        // Add predictions at the end
        for (int i = 0; i < stepsUsed && i < predictions.Length; i++)
        {
            int targetIdx = totalElements - shift + i * _numFeatures;
            if (targetIdx < totalElements)
            {
                newInput.Data.Span[targetIdx] = predictions[i];
            }
        }

        return newInput;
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
        int totalOutputSize = totalSteps * _quantiles.Length;
        var result = new Tensor<T>(new[] { totalOutputSize });

        int resultIdx = 0;
        int stepsAdded = 0;

        foreach (var pred in predictions)
        {
            int stepsToAdd = Math.Min(_forecastHorizon, totalSteps - stepsAdded);
            int elementsToAdd = stepsToAdd * _quantiles.Length;

            for (int i = 0; i < elementsToAdd && resultIdx < totalOutputSize; i++)
            {
                if (i < pred.Length)
                    result.Data.Span[resultIdx++] = pred[i];
            }

            stepsAdded += stepsToAdd;
            if (stepsAdded >= totalSteps)
                break;
        }

        return result;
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

