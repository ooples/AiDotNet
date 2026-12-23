using AiDotNet.LearningRateSchedulers;
using System.IO;
using AiDotNet.ActivationFunctions;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Finance.Interfaces;
using AiDotNet.Models.Options;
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
namespace AiDotNet.Finance.Forecasting.Transformers;

/// <summary>
/// TSMixer: An all-MLP architecture for time series forecasting.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (typically float or double).</typeparam>
/// <remarks>
/// <para>
/// TSMixer achieves state-of-the-art results using only multilayer perceptrons (MLPs),
/// without attention mechanisms. It alternates between time-mixing and feature-mixing
/// operations to capture both temporal patterns and cross-variable relationships.
/// </para>
/// <para>
/// <b>For Beginners:</b> TSMixer is a simpler alternative to transformer-based models that:
/// - Uses only MLPs (fully connected layers)
/// - Alternates between mixing information across time and across features
/// - Is faster to train and more memory-efficient than attention-based models
///
/// The core idea is that mixing time and feature information separately but alternately
/// is sufficient for capturing complex patterns in multivariate time series.
/// </para>
/// <para>
/// <b>Reference:</b> Chen et al., "TSMixer: An All-MLP Architecture for Time Series
/// Forecasting", TMLR 2023. https://arxiv.org/abs/2303.06053
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a TSMixer for efficient time series forecasting using only MLPs
/// // Alternates time-mixing and feature-mixing without attention mechanisms
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.OneDimensional,
///     taskType: NeuralNetworkTaskType.Regression,
///     inputSize: 7, outputSize: 7); // 7 series in, the same 7 series forecast 24 steps ahead
///
/// // Input [batch, 96, 7]; Predict, Forecast and Train all use [batch, 24, 7]
///
/// // Training mode with alternating time/feature mixing layers
/// var model = new TSMixer&lt;double&gt;(architecture);
///
/// // ONNX inference mode with pre-trained model
/// var onnxModel = new TSMixer&lt;double&gt;(architecture, "tsmixer_weather.onnx");
/// </code>
/// </example>
[ModelDomain(ModelDomain.Finance)]
[ModelDomain(ModelDomain.TimeSeries)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.TimeSeriesModel)]
[ModelTask(ModelTask.Forecasting)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
// Forward mixes time and features by permuting [0, 2, 1], so the external tensor is always
// [batch, sequence, features]. Without this declaration a caller that only knows the architecture's
// flat inputSize hands the model a rank-1 or rank-2 tensor and Engine.TensorPermute throws
// "Axes length must match tensor rank". Only the rank is declared: the Dense layers resolve their
// input widths lazily on the first forward, so any positive sequence and feature count is accepted.
[ModelInputShapeConstraint(ExactRank = 3)]
[ResearchPaper("TSMixer: An All-MLP Architecture for Time Series Forecasting", "https://arxiv.org/abs/2303.06053", Year = 2023, Authors = "Si-An Chen, Chun-Liang Li, Nate Yoder, Sercan O. Arik, Tomas Pfister")]
[PaperOptimizer(OptimizerKind.Adam,
                Source = "Chen et al. 2023, Sec. 4: the Adam optimization algorithm minimizing a mean "
                        + "squared error objective. The paper states no learning rate, batch size or "
                        + "schedule for this model, so none is declared.")]
public partial class TSMixer<T> : ForecastingModelBase<T>
{
    #region Execution Mode

    /// <summary>
    /// Indicates whether this network uses native layers (true) or ONNX model (false).
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The model can run in two modes:
    /// - Native mode: Uses built-in layers for full training support
    /// - ONNX mode: Uses a pre-trained model for inference only
    /// </para>
    /// </remarks>
    private bool _useNativeMode;

    #endregion

    
    #region Native Mode Fields

    /// <summary>The layers of the mixer blocks, <see cref="LayersPerBlock"/> per block.</summary>
    private readonly List<ILayer<T>> _mixerBlocks = [];

    /// <summary>
    /// A block's layers in order: time norm, time dense, dropout, feature norm, feature dense (wide), dropout, feature
    /// dense (back), dropout.
    /// </summary>
    private const int LayersPerBlock = 8;

    /// <summary>RevIN's learned gain per feature, null without the learned affine map.</summary>
    [TrainableParameter]
    private Tensor<T>? _revInGain;

    /// <summary>RevIN's learned offset per feature, null without the learned affine map.</summary>
    [TrainableParameter]
    private Tensor<T>? _revInOffset;

    /// <summary>
    /// Temporal projection layer.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This layer maps from the input sequence length
    /// to the desired prediction horizon.
    /// </para>
    /// </remarks>
    private ILayer<T>? _temporalProjection;

    /// <summary>
    /// Instance mean for RevIN normalization.
    /// </summary>
    [Scratch]
    private Tensor<T>? _instanceMean;

    /// <summary>
    /// Instance standard deviation for RevIN normalization.
    /// </summary>
    [Scratch]
    private Tensor<T>? _instanceStd;

    #endregion

    #region Shared Fields

    /// <summary>
    /// The optimizer for training.
    /// </summary>
    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _optimizer;

    /// <summary>
    /// The loss function for training.
    /// </summary>
    private readonly ILossFunction<T> _lossFunction;
    private readonly TSMixerOptions<T> _options;

    /// <summary>
    /// The input sequence length (lookback window).
    /// </summary>
    private int _sequenceLength;

    /// <summary>
    /// The prediction horizon.
    /// </summary>
    private int _predictionHorizon;

    /// <summary>
    /// Number of input features.
    /// </summary>
    private int _numFeatures;

    /// <summary>The width of the feature-mixing layer.</summary>
    private int _feedForwardDimension;

    /// <summary>
    /// Number of mixer blocks.
    /// </summary>
    private int _numBlocks;

    /// <summary>Whether RevIN learns a gain and an offset per feature.</summary>
    private bool _useAffineRevIN;

    /// <summary>Whether the blocks use batch normalization instead of layer normalization.</summary>
    private bool _useBatchNorm;

    /// <summary>
    /// Whether to mix features before time.
    /// </summary>
    private bool _featuresFirst;

    /// <summary>
    /// Whether to use RevIN normalization.
    /// </summary>
    private bool _useRevIN;

    /// <summary>
    /// Whether the head outputs a negative binomial distribution instead of point forecasts.
    /// </summary>
    private bool _useNegativeBinomialOutput;

    /// <summary>
    /// Dropout rate.
    /// </summary>
    private double _dropout;

    #endregion

    #region Interface Properties

    /// <summary>
    /// Gets the patch size. TSMixer does not use patches (returns 1).
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Unlike PatchTST, TSMixer processes the entire sequence
    /// without dividing it into patches.
    /// </para>
    /// </remarks>
    public override int PatchSize => 1;

    /// <summary>
    /// Gets the stride. TSMixer does not use patches (returns 1).
    /// </summary>
    public override int Stride => 1;

    /// <summary>
    /// Gets whether the model processes channels independently.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> TSMixer processes all features together through
    /// feature-mixing operations to capture cross-variable relationships.
    /// </para>
    /// </remarks>
    public override bool IsChannelIndependent => false;

    /// <summary>
    /// Gets whether the model uses native mode (true) or ONNX mode (false).
    /// </summary>
    public override bool UseNativeMode => _useNativeMode;

    /// <summary>
    /// Gets the input sequence length.
    /// </summary>
    public override int SequenceLength => _sequenceLength;

    /// <summary>
    /// Gets the prediction horizon.
    /// </summary>
    public override int PredictionHorizon => _predictionHorizon;

    /// <summary>
    /// Gets the number of input features.
    /// </summary>
    public override int NumFeatures => _numFeatures;

    #endregion

    #region Constructors

    /// <summary>
    /// Creates a new TSMixer instance for ONNX inference mode.
    /// </summary>
    /// <param name="architecture">Neural network architecture configuration.</param>
    /// <param name="onnxModelPath">Path to the ONNX model file.</param>
    /// <param name="options">Model options for configuration.</param>
    /// <param name="optimizer">Optional optimizer for fine-tuning.</param>
    /// <param name="lossFunction">Optional loss function.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Use this constructor when you have a pre-trained ONNX model.
    /// This mode is for inference only - you cannot train the model.
    /// </para>
    /// </remarks>
    public TSMixer(
        NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath,
        TSMixerOptions<T>? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        // No clipping by the network: the optimizer's options alone decide, so a caller's own optimizer keeps its setting.
        : base(architecture, lossFunction ?? new MeanSquaredErrorLoss<T>(), maxGradNorm: 0.0)
    {
        if (string.IsNullOrWhiteSpace(onnxModelPath))
            throw new ArgumentNullException(nameof(onnxModelPath));
        if (!File.Exists(onnxModelPath))
            throw new FileNotFoundException($"ONNX model not found: {onnxModelPath}");

        var opts = options ?? new TSMixerOptions<T>();
        var errors = opts.Validate();
        if (errors.Count > 0)
            throw new ArgumentException($"Invalid options: {string.Join(", ", errors)}");

        _options = opts;
        Options = _options;

        _useNativeMode = false;
        OnnxSession = new InferenceSession(onnxModelPath);
        OnnxModelPath = onnxModelPath;

        _sequenceLength = opts.SequenceLength;
        _predictionHorizon = opts.PredictionHorizon;
        _numFeatures = opts.NumFeatures;
        _feedForwardDimension = opts.EffectiveFeedForwardDimension;
        _numBlocks = opts.NumBlocks;
        _useBatchNorm = opts.UseBatchNorm;
        _featuresFirst = opts.FeaturesFirst;
        _useNegativeBinomialOutput = opts.UseNegativeBinomialOutput;
        // The count distribution scales by the series mean instead: RevIN's shift would leave the counts' support.
        _useRevIN = opts.UseRevIN && !_useNegativeBinomialOutput;
        _useAffineRevIN = _useRevIN && opts.UseAffineRevIN;
        _dropout = opts.Dropout;

        // The rate this model publishes on its own options. Built bare, the optimizer
        // would use its own default instead and LearningRate would be configuration that
        // nothing reads — the defect that diverged MusicFlamingo's training.
        // The official run.py trains with plain Adam and no gradient clipping.
        _optimizer = optimizer ?? new AdamOptimizer<T, Tensor<T>, Tensor<T>>(this,
            new AiDotNet.Models.Options.AdamOptimizerOptions<T, Tensor<T>, Tensor<T>>
            { InitialLearningRate = _options.LearningRate, EnableGradientClipping = false });
        _lossFunction = lossFunction ?? new MeanSquaredErrorLoss<T>();
    }

    /// <summary>
    /// Creates a new TSMixer instance for native training mode.
    /// </summary>
    /// <param name="architecture">Neural network architecture configuration.</param>
    /// <param name="options">Model options for configuration.</param>
    /// <param name="optimizer">Optional optimizer for training.</param>
    /// <param name="lossFunction">Optional loss function.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Use this constructor when you want to train a model from scratch.
    /// This mode supports full training and inference.
    /// </para>
    /// </remarks>
    public TSMixer(
        NeuralNetworkArchitecture<T> architecture,
        TSMixerOptions<T>? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        // No clipping by the network: the optimizer's options alone decide, so a caller's own optimizer keeps its setting.
        : base(architecture, lossFunction ?? new MeanSquaredErrorLoss<T>(), maxGradNorm: 0.0)
    {
        var opts = options ?? new TSMixerOptions<T>();
        var errors = opts.Validate();
        if (errors.Count > 0)
            throw new ArgumentException($"Invalid options: {string.Join(", ", errors)}");

        _options = opts;
        Options = _options;

        _useNativeMode = true;

        _sequenceLength = opts.SequenceLength;
        _predictionHorizon = opts.PredictionHorizon;
        _numFeatures = opts.NumFeatures;
        _feedForwardDimension = opts.EffectiveFeedForwardDimension;
        _numBlocks = opts.NumBlocks;
        _useBatchNorm = opts.UseBatchNorm;
        _featuresFirst = opts.FeaturesFirst;
        _useNegativeBinomialOutput = opts.UseNegativeBinomialOutput;
        // The count distribution scales by the series mean instead: RevIN's shift would leave the counts' support.
        _useRevIN = opts.UseRevIN && !_useNegativeBinomialOutput;
        _useAffineRevIN = _useRevIN && opts.UseAffineRevIN;
        _dropout = opts.Dropout;

        // The rate this model publishes on its own options. Built bare, the optimizer
        // would use its own default instead and LearningRate would be configuration that
        // nothing reads — the defect that diverged MusicFlamingo's training.
        // The official run.py trains with plain Adam and no gradient clipping.
        _optimizer = optimizer ?? new AdamOptimizer<T, Tensor<T>, Tensor<T>>(this,
            new AiDotNet.Models.Options.AdamOptimizerOptions<T, Tensor<T>, Tensor<T>>
            { InitialLearningRate = _options.LearningRate, EnableGradientClipping = false });
        _lossFunction = lossFunction ?? new MeanSquaredErrorLoss<T>();

        InitializeLayers();
    }

    #endregion

    #region Initialization

    /// <summary>
    /// Initializes the neural network layers.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This method sets up all the layers that make up the
    /// TSMixer model. It either uses custom layers provided in the architecture
    /// or creates default layers using LayerHelper.
    /// </para>
    /// </remarks>
    protected override void InitializeLayers()
    {
        if (Architecture.Layers is not null && Architecture.Layers.Count > 0)
        {
            Layers.AddRange(Architecture.Layers);
            ValidateCustomLayersWithOwnershipRollback(Layers);
            // Always extract layer references even for custom layers
            ExtractLayerReferences();
        }
        else if (_useNativeMode)
        {
            Layers.AddRange(CreateLayers());
            ExtractLayerReferences();
        }

        if (_useAffineRevIN)
        {
            _revInGain = Engine.TensorOnesLike(new Tensor<T>(new[] { _numFeatures }));
            _revInOffset = new Tensor<T>(new[] { _numFeatures });
        }
    }

    /// <summary>
    /// The layers of the official model (google-research/tsmixer, tsmixer_basic): per block a time-mixing linear layer
    /// and a two-layer feature-mixing network, each after a normalization over time and features, then one linear layer
    /// from the window's length to the horizon.
    /// </summary>
    /// <remarks>
    /// Every shape is known here, so the lazy layers are resolved at once: the weights exist, and are counted, before the
    /// first forecast.
    /// </remarks>
    private IEnumerable<ILayer<T>> CreateLayers()
    {
        // Keras defaults: epsilon 1e-3 for both normalizations, momentum 0.99 for the running statistics.
        ILayer<T> Norm() => _useBatchNorm
            ? new BatchNormalizationLayer<T>(_sequenceLength * _numFeatures, 1e-3, 0.99)
            : new LayerNormalizationLayer<T>(_sequenceLength * _numFeatures, 1e-3);

        ILayer<T> Dense(int inputs, int outputs, IActivationFunction<T>? activation)
        {
            var layer = new DenseLayer<T>(outputs, activation);
            layer.ResolveFromShape(new[] { 1, inputs });
            return layer;
        }

        for (int block = 0; block < _numBlocks; block++)
        {
            yield return Norm();
            yield return Dense(_sequenceLength, _sequenceLength, new ReLUActivation<T>());
            yield return new DropoutLayer<T>(_dropout);
            yield return Norm();
            yield return Dense(_numFeatures, _feedForwardDimension, new ReLUActivation<T>());
            yield return new DropoutLayer<T>(_dropout);
            yield return Dense(_feedForwardDimension, _numFeatures, null);
            yield return new DropoutLayer<T>(_dropout);
        }

        // A count distribution has two parameters per step.
        yield return Dense(_sequenceLength, (_useNegativeBinomialOutput ? 2 : 1) * _predictionHorizon, null);
    }

    /// <summary>
    /// Opts out of the base linear lazy-shape pre-resolution (#1712). The base
    /// <c>ResolveLazyLayerShapes</c> walks <see cref="NeuralNetworkBase{T}.Layers"/> in order with no
    /// transpose, but <see cref="Forward"/> applies per-block time-mixing TRANSPOSES
    /// (<c>Engine.TensorPermute [0,2,1]</c> around the time-mixing Dense layers). The linear walk
    /// therefore runs the time-mixing <c>Dense(sequenceLength)</c> WITHOUT the transpose, so its output
    /// last dim becomes the sequence length, and the following feature-mixing lazy
    /// <c>LayerNormalizationLayer</c> binds its gamma to that value instead of the hidden dimension the
    /// real forward feeds it — "Gamma shape (8) does not match the last 1 dimensions of input shape
    /// (1, 8, 24)". Returning null skips the walk; <see cref="CreateLayers"/> already sized every layer it built, and
    /// custom layers resolve on the first real Forward.
    /// </summary>
    protected override int[]? TryGetArchitectureInputShape() => null;

    /// <summary>Binds the mixer blocks and the temporal projection to the layer list.</summary>
    private void ExtractLayerReferences()
    {
        _mixerBlocks.Clear();
        _temporalProjection = null;
        if (Layers.Count != _numBlocks * LayersPerBlock + 1)
            return;
        for (int i = 0; i < Layers.Count - 1; i++)
            _mixerBlocks.Add(Layers[i]);
        _temporalProjection = Layers[Layers.Count - 1];
    }

    /// <summary>
    /// Binds the restored layers with the restored sizes: the instance a saved model is loaded into may have been built
    /// with another number of them.
    /// </summary>
    private protected override void OnDeserialized()
    {
        base.OnDeserialized();
        if (Layers.Count > 0) ExtractLayerReferences();
    }

    /// <summary>
    /// Validates custom layers provided through the architecture.
    /// </summary>
    /// <param name="layers">List of custom layers to validate.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> When you provide custom layers instead of using defaults,
    /// this method ensures they are compatible with TSMixer requirements.
    /// </para>
    /// </remarks>
    protected override void ValidateCustomLayers(List<ILayer<T>> layers)
    {
        base.ValidateCustomLayers(layers);

        int needed = _numBlocks * LayersPerBlock + 1;
        if (layers.Count != needed)
            throw new ArgumentException(
                $"TSMixer with NumBlocks = {_numBlocks} needs {needed} layers, got {layers.Count}: for each block a norm, a dense "
                + "layer over time, dropout, a norm, a wide dense layer over the features, dropout, a dense layer back to the "
                + "features and dropout, then one dense layer from the window length to the horizon.",
                nameof(layers));
    }

    #endregion

    #region NeuralNetworkBase Overrides

    /// <summary>
    /// Gets whether this network supports training.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Training is only supported in native mode.
    /// ONNX mode is for inference (predictions) only.
    /// </para>
    /// </remarks>
    public override bool SupportsTraining => _useNativeMode;

    // Predict and the training forward are deliberately NOT overridden: the base routes Predict through Forecast and the
    // training forward through ForecastChecked, so all three reach ForecastCore -> Forward and produce the same
    // [batch, horizon, features] forecast, which is the shape a training target has.

    // UpdateParameters was an empty override, silently dropping every restore. The base
    // distributes the vector over the declared enumeration.
    /// <summary>
    /// Gets metadata about the model.
    /// </summary>
    /// <returns>Model metadata including architecture details.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Metadata provides information about the model's configuration
    /// that can be useful for saving, loading, or inspecting the model.
    /// </para>
    /// </remarks>
    public override ModelMetadata<T> GetModelMetadata()
    {
        return new ModelMetadata<T>
        {
            AdditionalInfo = new Dictionary<string, object>
            {
                ["NetworkType"] = "TSMixer",
                ["SequenceLength"] = _sequenceLength,
                ["PredictionHorizon"] = _predictionHorizon,
                ["NumFeatures"] = _numFeatures,
                ["FeedForwardDimension"] = _feedForwardDimension,
                ["NumBlocks"] = _numBlocks,
                ["FeaturesFirst"] = _featuresFirst,
                ["UseRevIN"] = _useRevIN,
                ["UseNegativeBinomialOutput"] = _useNegativeBinomialOutput,
                ["UseNativeMode"] = _useNativeMode
            }
        };
    }

    /// <summary>
    /// Serializes network-specific data for persistence.
    /// </summary>
    /// <param name="writer">Binary writer for output.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This method packages the model's learned parameters
    /// into a format that can be saved to disk and loaded later.
    /// </para>
    /// </remarks>

    /// <summary>
    /// Deserializes network-specific data from persistence.
    /// </summary>
    /// <param name="reader">Binary reader for input.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This method restores the model's learned parameters
    /// from a saved format. Called when loading a model from disk.
    /// </para>
    /// </remarks>

    #endregion

    #region IForecastingModel Implementation

    /// <summary>
    /// Generates forecasts for the given historical data.
    /// </summary>
    /// <param name="historicalData">Historical time series data.</param>
    /// <param name="quantiles">
    /// Optional quantile levels. They need <c>TSMixerOptions.UseNegativeBinomialOutput</c>.
    /// </param>
    /// <returns>
    /// [batch, horizon, features], or with quantiles [batch, horizon, features x levels] with the levels of one feature
    /// next to each other.
    /// </returns>
    /// <exception cref="NotSupportedException">Quantiles were requested from a point forecast model.</exception>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This is the main method for making predictions.
    /// You provide historical data, and it returns predictions for the future.
    /// </para>
    /// </remarks>
    protected override Tensor<T> ForecastCore(Tensor<T> historicalData, double[]? quantiles)
    {
        if (quantiles is { Length: > 0 })
            return ForecastCountQuantiles(historicalData, quantiles);

        // The native forward applies RevIN itself (normalize in, de-normalize out). Wrapping it again normalized twice:
        // the inner pass overwrote the stored statistics with those of the already-normalized input, so the outer
        // de-normalization restored the wrong scale. Only the ONNX graph needs RevIN around it here.
        if (_useNativeMode)
            return ForecastNative(historicalData);

        if (_useRevIN)
            historicalData = ApplyRevIN(historicalData, normalize: true);

        var forecast = ForecastOnnx(historicalData);

        if (_useRevIN)
            forecast = ApplyRevIN(forecast, normalize: false);

        return forecast;
    }

    /// <summary>
    /// Generates multi-step forecasts using autoregressive prediction.
    /// </summary>
    /// <param name="input">Input tensor.</param>
    /// <param name="steps">Number of steps to predict.</param>
    /// <returns>Autoregressive forecast tensor.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Autoregressive forecasting makes predictions step by step,
    /// feeding each prediction back as input for the next. This can be more accurate
    /// for long horizons but is slower.
    /// </para>
    /// </remarks>
    public override Tensor<T> AutoregressiveForecast(Tensor<T> input, int steps)
    {
        if (steps <= 0)
            throw new ArgumentOutOfRangeException(nameof(steps), "Steps must be positive.");

        var result = new Tensor<T>(new[] { 1, steps, _numFeatures });
        var currentInput = input;

        for (int i = 0; i < steps; i += _predictionHorizon)
        {
            var prediction = Predict(currentInput);
            int stepsToCopy = Math.Min(_predictionHorizon, steps - i);

            // Copy predictions to result
            for (int j = 0; j < stepsToCopy; j++)
            {
                for (int f = 0; f < _numFeatures; f++)
                {
                    int srcIdx = j * _numFeatures + f;
                    int dstIdx = (i + j) * _numFeatures + f;
                    if (srcIdx < prediction.Length && dstIdx < result.Length)
                    {
                        result.Data.Span[dstIdx] = prediction.Data.Span[srcIdx];
                    }
                }
            }

            // Update input for next iteration
            if (i + _predictionHorizon < steps)
            {
                currentInput = ShiftAndAppend(currentInput, prediction);
            }
        }

        return result;
    }

    /// <summary>
    /// Evaluates the model on a test dataset.
    /// </summary>
    /// <param name="testData">Test input data.</param>
    /// <param name="testLabels">Test target labels.</param>
    /// <returns>Dictionary of evaluation metrics.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Evaluation tells you how well your model performs on data
    /// it hasn't seen before. Common metrics include MSE (mean squared error) and MAE (mean absolute error).
    /// </para>
    /// </remarks>
    public override Dictionary<string, T> Evaluate(Tensor<T> testData, Tensor<T> testLabels)
    {
        var predictions = Predict(testData);
        var mse = _lossFunction.CalculateLoss(predictions.ToVector(), testLabels.ToVector());

        // Calculate MAE
        var (_, sumAbsolute, _) = SumSquaredAndAbsoluteError(predictions, testLabels);
        var mae = NumOps.FromDouble(sumAbsolute / predictions.Length);

        return new Dictionary<string, T>
        {
            ["MSE"] = mse,
            ["MAE"] = mae,
            ["RMSE"] = NumOps.Sqrt(mse)
        };
    }

    /// <summary>
    /// Applies instance normalization (RevIN) to the input.
    /// </summary>
    /// <param name="input">Input tensor to normalize.</param>
    /// <returns>Normalized tensor.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Instance normalization adjusts each sample to have zero mean
    /// and unit variance. This helps the model handle different scales in the data.
    /// </para>
    /// </remarks>
    public override Tensor<T> ApplyInstanceNormalization(Tensor<T> input)
    {
        return ApplyRevIN(input, normalize: true);
    }

    /// <summary>
    /// Gets financial metrics specific to the model.
    /// </summary>
    /// <returns>Dictionary of financial metrics.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Financial metrics provide additional information about
    /// the model's performance that's relevant to trading and forecasting applications.
    /// </para>
    /// </remarks>
    public override Dictionary<string, T> GetFinancialMetrics()
    {
        return new Dictionary<string, T>
        {
            ["LastTrainingLoss"] = LastLoss ?? NumOps.Zero,
            ["SequenceLength"] = NumOps.FromDouble(_sequenceLength),
            ["PredictionHorizon"] = NumOps.FromDouble(_predictionHorizon),
            ["FeedForwardDimension"] = NumOps.FromDouble(_feedForwardDimension),
            ["NumBlocks"] = NumOps.FromDouble(_numBlocks)
        };
    }

    #endregion

    #region Forward/Backward Pass

    /// <summary>
    /// Performs the forward pass through the network.
    /// </summary>
    /// <param name="input">Input tensor with shape [batch, sequence, features].</param>
    /// <returns>Output tensor with predictions.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The forward pass processes input data through all layers
    /// to produce predictions. For TSMixer, this includes:
    /// 1. Input projection
    /// 2. Alternating time-mixing and feature-mixing in each block
    /// 3. Temporal and output projection
    /// </para>
    /// </remarks>
    private Tensor<T> Forward(Tensor<T> input)
    {
        if (_useNegativeBinomialOutput)
            return CountDistribution(input).Mean;

        // Apply RevIN if enabled
        if (!_useRevIN)
            return RunNetwork(input);

        var normalized = ApplyRevIN(input, normalize: true);
        if (_revInGain is not null && _revInOffset is not null)
            normalized = Engine.TensorAdd(
                Engine.TensorMultiply(normalized, EveryStep(_revInGain, normalized)), EveryStep(_revInOffset, normalized));
        var output = RunNetwork(normalized);
        if (_revInGain is not null && _revInOffset is not null)
            output = Engine.TensorDivide(
                Engine.TensorSubtract(output, EveryStep(_revInOffset, output)), EveryStep(_revInGain, output));
        return ApplyRevIN(output, normalize: false);
    }

    /// <summary>One value per feature, repeated for every window and step of <paramref name="series"/> [.., steps, features].</summary>
    private Tensor<T> EveryStep(Tensor<T> perFeature, Tensor<T> series)
        => Engine.TensorBroadcastTo(perFeature, series.Shape.ToArray());

    /// <summary>
    /// The mixer network on input already scaled: [batch, lookback, features] to [batch, horizon, features], or
    /// [batch, horizon, 2 x features] with all first parameters before all second ones for the count distribution.
    /// </summary>
    /// <remarks>
    /// The official <c>res_block</c> (Chen et al. 2023, Fig. 1):
    /// time mixing x + Dropout(ReLU(Linear(Norm(x)^T)))^T, then feature mixing x + Dropout(Linear(Dropout(ReLU(Linear(Norm(x)))))).
    /// </remarks>
    private Tensor<T> RunNetwork(Tensor<T> normalized)
    {
        if (_temporalProjection is null || _mixerBlocks.Count != _numBlocks * LayersPerBlock)
            throw new InvalidOperationException("TSMixer's layers are not bound to its mixer blocks and temporal projection.");

        var current = normalized.Rank == 2
            ? Engine.Reshape(normalized.Contiguous(), new[] { 1, normalized.Shape[0], normalized.Shape[1] })
            : normalized;
        if (current.Rank != 3 || current.Shape[1] != _sequenceLength || current.Shape[2] != _numFeatures)
            throw new ArgumentException(
                $"TSMixer expects [batch, {_sequenceLength}, {_numFeatures}] input, got [{string.Join(", ", normalized.Shape.ToArray())}].",
                nameof(normalized));

        for (int block = 0; block < _mixerBlocks.Count; block += LayersPerBlock)
        {
            current = _featuresFirst
                ? MixTime(MixFeatures(current, block), block)
                : MixFeatures(MixTime(current, block), block);
        }

        // One linear layer from the window's length to the horizon, on the time axis. TensorPermute is recorded for
        // training; Tensor.Transpose is not (#1678).
        var byFeature = _temporalProjection.Forward(Engine.TensorPermute(current, new[] { 0, 2, 1 }).Contiguous());  // [B, F, H]
        if (!_useNegativeBinomialOutput)
            return Engine.TensorPermute(byFeature, new[] { 0, 2, 1 }).Contiguous();

        int batch = current.Shape[0];
        var byParameter = Engine.Reshape(byFeature, new[] { batch, _numFeatures, 2, _predictionHorizon });
        return Engine.Reshape(
            Engine.TensorPermute(byParameter, new[] { 0, 3, 2, 1 }).Contiguous(),
            new[] { batch, _predictionHorizon, 2 * _numFeatures });
    }

    /// <summary>x + Dropout(ReLU(Linear(Norm(x)^T)))^T: the linear layer mixes the time steps of each feature.</summary>
    private Tensor<T> MixTime(Tensor<T> x, int block)
    {
        var byFeature = Engine.TensorPermute(NormalizeWindow(_mixerBlocks[block], x), new[] { 0, 2, 1 }).Contiguous();
        var mixed = Engine.TensorPermute(_mixerBlocks[block + 1].Forward(byFeature), new[] { 0, 2, 1 }).Contiguous();
        return Engine.TensorAdd(_mixerBlocks[block + 2].Forward(mixed), x);
    }

    /// <summary>x + Dropout(Linear(Dropout(ReLU(Linear(Norm(x)))))): both linear layers mix the features of each step.</summary>
    private Tensor<T> MixFeatures(Tensor<T> x, int block)
    {
        var mixed = NormalizeWindow(_mixerBlocks[block + 3], x);
        for (int layer = 4; layer < LayersPerBlock; layer++)
            mixed = _mixerBlocks[block + layer].Forward(mixed);
        return Engine.TensorAdd(mixed, x);
    }

    /// <summary>
    /// The normalization over time and features together (<c>norm(axis=[-2, -1])</c>): one gain, offset and, for batch
    /// normalization, one mean and variance per (step, feature) pair.
    /// </summary>
    private Tensor<T> NormalizeWindow(ILayer<T> norm, Tensor<T> x)
    {
        var flat = Engine.Reshape(x.Contiguous(), new[] { x.Shape[0], x.Shape[1] * x.Shape[2] });
        return Engine.Reshape(norm.Forward(flat), x.Shape.ToArray());
    }

    /// <inheritdoc/>
    /// <remarks>
    /// Declares the layout of the mixer blocks. A model saved before they matched the official code (version 0) has
    /// other layers, so it is refused.
    /// </remarks>
    protected override void RegisterState(AiDotNet.Models.ModelStateRegistry<T> state)
    {
        base.RegisterState(state);
        state.DeclareLayoutVersion("TSMixer.$officialBlocks", 1,
            "This TSMixer model was saved by a version with a different network, so it cannot be loaded. Train the model again and "
            + "save it with this version.");
    }

    /// <summary>
    /// The negative binomial forecast distribution of each step and feature, [batch, horizon, features]: its mean and its
    /// dispersion alpha (variance mean + alpha x mean^2).
    /// </summary>
    /// <remarks>
    /// Chen et al. 2023 name the distribution and the scaling by each series' mean but not the parameter mapping. It is
    /// DeepAR's (Salinas et al. 2020, Section 3.3), which the paper builds on: mean = scale x softplus(first output) and
    /// alpha = softplus(second output) / sqrt(scale). A series whose window is all zeros keeps the scale 1.
    /// </remarks>
    private (Tensor<T> Mean, Tensor<T> Dispersion) CountDistribution(Tensor<T> input)
    {
        var window = input.Rank == 2 ? Engine.Reshape(input.Contiguous(), new[] { 1, input.Shape[0], input.Shape[1] }) : input;
        if (window.Rank != 3 || window.Shape[2] != _numFeatures)
            throw new ArgumentException(
                $"TSMixer expects [batch, time, {_numFeatures}] input, got [{string.Join(", ", input.Shape.ToArray())}].", nameof(input));

        Tensor<T> scale;
        using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>())
        {
            var mean = Engine.ReduceMean(Engine.TensorAbs(window), new[] { 1 }, keepDims: true);          // [B, 1, F]
            scale = Engine.TensorWhere(
                Engine.TensorGreaterThan(mean, NumOps.FromDouble(1e-10)), mean, Engine.TensorFullLike(mean, NumOps.One));
        }

        var head = RunNetwork(Engine.TensorDivide(window, Engine.TensorBroadcastTo(scale, window.Shape.ToArray())));
        if (head.Rank != 3 || head.Shape[2] != 2 * _numFeatures)
            throw new InvalidOperationException(
                $"TSMixer's negative binomial output needs {2 * _numFeatures} values per step (two per feature), but its output "
                + $"projection gives [{string.Join(", ", head.Shape.ToArray())}].");
        var grid = new[] { head.Shape[0], head.Shape[1], _numFeatures };
        var scales = Engine.TensorBroadcastTo(scale, grid);
        var rawMean = Engine.TensorNarrow(head, 2, 0, _numFeatures).Contiguous();
        var rawDispersion = Engine.TensorNarrow(head, 2, _numFeatures, _numFeatures).Contiguous();
        return (
            Engine.TensorMultiply(ForecastQuantiles<T>.PositiveScale(rawMean), scales),
            Engine.TensorDivide(ForecastQuantiles<T>.PositiveScale(rawDispersion), Engine.TensorSqrt(scales)));
    }

    /// <summary>The exact quantiles of the negative binomial forecast, [batch, horizon, features x levels].</summary>
    private Tensor<T> ForecastCountQuantiles(Tensor<T> input, double[] quantiles)
    {
        ForecastQuantiles<T>.ValidateLevels(quantiles);
        if (!_useNativeMode)
            throw new NotSupportedException(
                "TSMixer does not support quantile forecasting from an ONNX graph, which holds the point forecast only. "
                + "Pass null for a point forecast, or use the native model.");
        if (!_useNegativeBinomialOutput)
            throw new NotSupportedException(
                "TSMixer does not support quantile forecasting with a point forecast output. For count data, set "
                + "TSMixerOptions.UseNegativeBinomialOutput to true and train the model again. Pass null for a point forecast.");

        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        var (mean, dispersion) = CountDistribution(input);
        var (totalCount, logits) = NegativeBinomialForecast<T>.FromMeanAndDispersion(mean, dispersion);
        var values = NegativeBinomialForecast<T>.Quantiles(totalCount, logits, quantiles);                 // [B, H, F, Q]
        return Engine.Reshape(values, new[] { mean.Shape[0], mean.Shape[1], _numFeatures * quantiles.Length });
    }

    /// <inheritdoc/>
    /// <remarks>
    /// With <c>UseNegativeBinomialOutput</c>, the mean negative log-likelihood of the target counts (Chen et al. 2023,
    /// Section 5.2). Otherwise the configured loss of the point forecast.
    /// </remarks>
    protected override IReadOnlyList<Training.TrainingObjective<T>>? DefineTrainingObjectives(Tensor<T> input, Tensor<T> target)
    {
        if (!_useNativeMode || !_useNegativeBinomialOutput)
            return null;
        NegativeBinomialForecast<T>.RequireCounts(target, "TSMixer with UseNegativeBinomialOutput");
        return new[] { new Training.TrainingObjective<T>(new[] { input, target }, data => CountLoss(data[0], data[1])) };
    }

    private Tensor<T> CountLoss(Tensor<T> input, Tensor<T> target)
    {
        var (mean, dispersion) = CountDistribution(input);
        if (target.Length != mean.Length)
            throw new ArgumentException(
                $"The target holds {target.Length} values, but the forecast [{string.Join(", ", mean.Shape.ToArray())}] holds {mean.Length}.",
                nameof(target));
        var (totalCount, logits) = NegativeBinomialForecast<T>.FromMeanAndDispersion(mean, dispersion);
        var logProbability = ForecastQuantiles<T>.NegativeBinomialLogProbability(
            Engine.Reshape(target.Contiguous(), mean.Shape.ToArray()), totalCount, logits);
        return Engine.TensorNegate(Engine.TensorDivideScalar(
            Engine.ReduceSum(logProbability, null, keepDims: false), NumOps.FromDouble(mean.Length)));
    }

    /// <summary>
    /// Performs native forecasting using the built-in layers.
    /// </summary>
    /// <param name="historicalData">Historical data for context.</param>
    /// <returns>Forecast tensor.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This method handles the actual prediction when running
    /// in native mode. It processes the input through all layers and formats the output.
    /// </para>
    /// </remarks>
    private Tensor<T> ForecastNative(Tensor<T> historicalData)
    {
        // No training-mode switch here: Forecast, PredictCore and the sampling loops run this in inference mode,
        // and a training forward that reaches it must keep dropout and batch normalization in training mode.
        var output = Forward(historicalData);

        // [batch, steps, features], every instance kept: the forward forecasts each instance of the batch (and RevIN
        // de-normalized each with its own statistics), so returning only the first dropped the rest.
        int batch = historicalData.Rank >= 3 ? historicalData.Shape[0] : 1;
        int perInstance = batch * _numFeatures;
        if (perInstance <= 0 || output.Length % perInstance != 0)
        {
            throw new InvalidOperationException(
                $"TSMixer's forward produced {output.Length} values, which is not whole steps of {_numFeatures} " +
                $"feature(s) for each of {batch} instance(s).");
        }

        int steps = output.Length / perInstance;
        if (steps != _predictionHorizon)
        {
            throw new InvalidOperationException(
                $"TSMixer's forward produced {steps} steps, but its temporal projection maps to the prediction horizon " +
                $"of {_predictionHorizon}.");
        }

        return Engine.Reshape(output, new[] { batch, steps, _numFeatures });
    }

    /// <summary>
    /// Performs ONNX-based forecasting using the loaded model.
    /// </summary>
    /// <param name="input">Input tensor.</param>
    /// <returns>Forecast tensor.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> ONNX mode runs a pre-trained model for inference.
    /// This is typically faster than native mode but doesn't support training.
    /// </para>
    /// </remarks>
    protected override Tensor<T> ForecastOnnx(Tensor<T> input)
    {
        if (OnnxSession is null)
            throw new InvalidOperationException("ONNX session is not initialized.");

        var inputData = ConvertToFloatArray(input);
        var inputTensor = new OnnxTensors.DenseTensor<float>(
            inputData,
            new[] { 1, _sequenceLength, _numFeatures });

        var inputs = new List<NamedOnnxValue>
        {
            NamedOnnxValue.CreateFromTensor("input", inputTensor)
        };

        using var results = OnnxSession.Run(inputs);
        var outputTensor = results.First().AsTensor<float>();
        return ConvertFromOnnxTensor(outputTensor);
    }

    #endregion

    #region Model-Specific Processing

    /// <summary>
    /// Applies RevIN (Reversible Instance Normalization).
    /// </summary>
    /// <param name="input">Input tensor.</param>
    /// <param name="normalize">True to normalize, false to de-normalize.</param>
    /// <returns>Transformed tensor.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> RevIN normalizes each instance (sample) independently
    /// by subtracting mean and dividing by std. De-normalization reverses this
    /// to restore the original scale of predictions.
    /// </para>
    /// <para>
    /// The statistics are per instance and per channel, taken over the time axis, and detached from the
    /// gradient, as in the RevIN reference (Kim et al. 2022) that TSMixer (Chen et al. 2023) applies. They stay
    /// engine ops rather than scalars read out of the input, so a replayed training step recomputes them for
    /// the batch it runs on; a scalar captured once is replayed as a constant, and the de-normalization then
    /// scales every later batch by the statistics of the batch that was traced.
    /// </para>
    /// </remarks>
    private Tensor<T> ApplyRevIN(Tensor<T> input, bool normalize)
    {
        if (normalize)
        {
            if (input.Length == 0) return input;
            int steps = input.Rank >= 2 ? input.Shape[input.Rank - 2] : input.Length;
            var shape = RevInShape(input, steps);
            var x = Engine.Reshape(input, shape);

            // Mean and std per instance and channel over the time axis, detached: the stats are constants for the
            // affine map below. They stay tensors so a compiled plan recomputes them from each input.
            Tensor<T> mean;
            Tensor<T> std;
            using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>())
            {
                var timeAxis = new[] { 1 };
                if (typeof(T) != typeof(float) && typeof(T) != typeof(double))
                {
                    // Low-precision types: take the statistics in double (the squared deviations overflow Half).
                    var wide = x.Contiguous().Cast<double>();
                    var wideMean = Engine.TensorDivideScalar(Engine.ReduceSum(wide, timeAxis, keepDims: true), (double)steps);
                    var deviation = Engine.TensorSubtract(wide, Engine.TensorBroadcastTo(wideMean, shape));
                    var variance = Engine.TensorDivideScalar(
                        Engine.ReduceSum(Engine.TensorSquare(deviation), timeAxis, keepDims: true), (double)steps);
                    mean = wideMean.Cast<T>();
                    std = Engine.TensorSqrt(Engine.TensorAddScalar(variance, RevInEpsilon)).Cast<T>();
                }
                else
                {
                    var count = NumOps.FromDouble(steps);
                    mean = Engine.TensorDivideScalar(Engine.ReduceSum(x, timeAxis, keepDims: true), count);
                    var deviation = Engine.TensorSubtract(x, Engine.TensorBroadcastTo(mean, shape));
                    var variance = Engine.TensorDivideScalar(
                        Engine.ReduceSum(Engine.TensorSquare(deviation), timeAxis, keepDims: true), count);
                    std = Engine.TensorSqrt(Engine.TensorAddScalar(variance, NumOps.FromDouble(RevInEpsilon)));
                }
            }

            // Store for de-normalization: [instances, 1, channels].
            _instanceMean = mean;
            _instanceStd = std;

            var normalized = Engine.TensorDivide(
                Engine.TensorSubtract(x, Engine.TensorBroadcastTo(mean, shape)),
                Engine.TensorBroadcastTo(std, shape));
            return Engine.Reshape(normalized, input._shape);
        }
        else
        {
            // De-normalize using stored statistics
            if (_instanceMean is null || _instanceStd is null)
            {
                return input;
            }

            int instances = _instanceMean.Shape[0];
            int channels = _instanceMean.Shape[2];
            if (input.Length % (instances * channels) != 0)
            {
                throw new InvalidOperationException(
                    $"RevIN cannot de-normalize {input.Length} values with statistics of {instances} instance(s) x " +
                    $"{channels} channel(s).");
            }

            // input * std + mean, per instance and channel, broadcast over the forecast steps; on the tape so the
            // training loss reaches the network.
            var shape = new[] { instances, input.Length / (instances * channels), channels };
            var x = Engine.Reshape(input, shape);
            var restored = Engine.TensorAdd(
                Engine.TensorMultiply(x, Engine.TensorBroadcastTo(_instanceStd, shape)),
                Engine.TensorBroadcastTo(_instanceMean, shape));
            return Engine.Reshape(restored, input._shape);
        }
    }

    /// <summary>RevIN's variance floor (the reference's eps).</summary>
    private const double RevInEpsilon = 1e-5;

    /// <summary>The [instances, steps, channels] view RevIN reduces over, the channel being the trailing axis.</summary>
    private static int[] RevInShape(Tensor<T> input, int steps)
    {
        int channels = input.Rank >= 2 ? input.Shape[input.Rank - 1] : 1;
        if (steps <= 0 || channels <= 0 || input.Length % (steps * channels) != 0)
        {
            throw new ArgumentException(
                $"RevIN expects [..., steps, channels] input; got shape [{string.Join(", ", input._shape)}].",
                nameof(input));
        }

        return new[] { input.Length / (steps * channels), steps, channels };
    }

    /// <summary>
    /// Shifts the input window and appends new predictions for autoregressive forecasting.
    /// </summary>
    /// <param name="input">Current input tensor.</param>
    /// <param name="prediction">New prediction to append.</param>
    /// <returns>Updated input tensor for next iteration.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In autoregressive forecasting, we slide the input window
    /// forward in time, dropping old data and adding our predictions as new input.
    /// </para>
    /// </remarks>
    private Tensor<T> ShiftAndAppend(Tensor<T> input, Tensor<T> prediction)
    {
        var result = new Tensor<T>(input._shape);
        int seqLen = _sequenceLength;
        int predLen = Math.Min(_predictionHorizon, seqLen);

        // Shift existing data left
        for (int t = 0; t < seqLen - predLen; t++)
        {
            for (int f = 0; f < _numFeatures; f++)
            {
                int srcIdx = (t + predLen) * _numFeatures + f;
                int dstIdx = t * _numFeatures + f;
                if (srcIdx < input.Length && dstIdx < result.Length)
                {
                    result.Data.Span[dstIdx] = input.Data.Span[srcIdx];
                }
            }
        }

        // Append prediction
        for (int t = 0; t < predLen; t++)
        {
            for (int f = 0; f < _numFeatures; f++)
            {
                int srcIdx = t * _numFeatures + f;
                int dstIdx = (seqLen - predLen + t) * _numFeatures + f;
                if (srcIdx < prediction.Length && dstIdx < result.Length)
                {
                    result.Data.Span[dstIdx] = prediction.Data.Span[srcIdx];
                }
            }
        }

        return result;
    }

    #endregion

    #region Helper Methods

    /// <summary>
    /// Converts our tensor to a float array for ONNX.
    /// </summary>
    /// <param name="tensor">Input tensor.</param>
    /// <returns>Float array.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> ONNX models expect data in a specific format (float arrays).
    /// This method converts our generic tensor to that format.
    /// </para>
    /// </remarks>
    private float[] ConvertToFloatArray(Tensor<T> tensor)
    {
        var result = new float[tensor.Length];
        NumOps.ToFloatSpan(tensor.Data.Span.Slice(0, tensor.Length), result.AsSpan(0, tensor.Length));
        return result;
    }

    /// <summary>
    /// Converts an ONNX tensor back to our tensor type.
    /// </summary>
    /// <param name="onnxTensor">ONNX tensor.</param>
    /// <returns>Converted tensor.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> After ONNX inference, we need to convert the output
    /// back to our tensor format for further processing or returning to the user.
    /// </para>
    /// </remarks>
    private Tensor<T> ConvertFromOnnxTensor(OnnxTensors.Tensor<float> onnxTensor)
    {
        var shape = onnxTensor.Dimensions.ToArray();
        var result = new Tensor<T>(shape);
        var span = onnxTensor.ToArray();

        for (int i = 0; i < span.Length; i++)
        {
            result.Data.Span[i] = NumOps.FromDouble(span[i]);
        }

        return result;
    }

    #endregion

    #region IDisposable

    /// <summary>
    /// Disposes of managed resources.
    /// </summary>
    /// <param name="disposing">Whether this is a managed dispose.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Proper disposal frees up memory and resources.
    /// The ONNX session in particular holds unmanaged resources that need cleanup.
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
