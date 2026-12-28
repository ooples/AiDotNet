using AiDotNet.LearningRateSchedulers;
using System.IO;
using AiDotNet.ActivationFunctions;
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
namespace AiDotNet.Finance.Forecasting.Neural;

/// <summary>
/// Deep Factors with a recurrent noise model (DF-RNN) for forecasting many related time series.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (typically float or double).</typeparam>
/// <remarks>
/// <para>
/// Every value is drawn from N(f, sigma^2). The fixed effect f is a weighted sum of global factors, which one recurrent
/// network computes from the features of each time step; the weights (loadings) belong to the series and come from its
/// embedding. A second, small recurrent network reads the same features and the embedding and gives the noise scale
/// sigma of each step. The network and its training follow the official code in GluonTS.
/// </para>
/// <para>
/// The input is a window of features, <c>[batch, steps, features]</c>, whose last <c>ForecastHorizon</c> steps are the ones
/// to forecast. The features are what is known at each step (a time index, the weekday, a price), so the window reaches
/// into the future. With more than one series (<see cref="DeepFactorOptions{T}.NumSeries"/>) the last feature is the
/// index of the series.
/// </para>
/// <para><b>For Beginners:</b> Sales in a hundred shops go up and down for a few common reasons, such as the season or the
/// weekday. This model learns those reasons (the factors) from all shops together, and for each shop how strongly it
/// reacts to them. It also learns how uncertain each forecast is, so it can answer with a range.
/// </para>
/// <para>
/// <b>Reference:</b> Wang et al., "Deep Factors for Forecasting", ICML 2019, https://arxiv.org/abs/1905.12417.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.OneDimensional,
///     taskType: NeuralNetworkTaskType.Regression,
///     inputHeight: 60, inputWidth: 1, inputDepth: 1, outputSize: 24);
/// var model = new DeepFactor&lt;double&gt;(architecture);
/// var onnxModel = new DeepFactor&lt;double&gt;(architecture, "deepfactor.onnx");
/// </code>
/// </example>
[ModelDomain(ModelDomain.Finance)]
[ModelDomain(ModelDomain.TimeSeries)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.RecurrentNetwork)]
[ModelTask(ModelTask.Forecasting)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Deep Factors for Forecasting", "https://arxiv.org/abs/1905.12417", Year = 2019, Authors = "Yuyang Wang, Alex Smola, Danielle C. Maddix, Jan Gasthaus, Dean Foster, Tim Januschowski")]
[PaperOptimizer(OptimizerKind.Adam, LearningRate = 1e-3, WeightDecay = 1e-8, Provenance = RecipeProvenance.ReleasedCode,
                Source = "The paper names no optimizer. In its released code (GluonTS 0.11, trainer/_base.py), DeepFactorEstimator trains with gluonts.mx.trainer.Trainer, which "
                         + "runs MXNet's Adam at 1e-3 with weight decay 1e-8 added to the gradient and each gradient value "
                         + "clipped to 10, for 100 epochs of batches of 32.")]
public partial class DeepFactor<T> : ForecastingModelBase<T>, ITrainingObjectiveProvider<T>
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

    private ILayer<T>? _seriesEmbedding;
    private ILayer<T>? _loadings;
    private readonly List<ILayer<T>> _factorRnnLayers = [];
    private ILayer<T>? _factorOutput;
    private readonly List<ILayer<T>> _localLayers = [];
    private ILayer<T>? _localOutput;

    #endregion

    #region Shared Fields

    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _optimizer;
    private readonly DeepFactorOptions<T> _options;

    private int _lookbackWindow;
    private int _forecastHorizon;
    private int _numFeatures;
    private int _numFactors;
    private int _factorHiddenDim;
    private int _localHiddenDim;
    private int _numFactorLayers;
    private int _numLocalLayers;
    private int _numSeries;
    private int _seriesEmbeddingDim;
    private bool _exponentialFixedEffect;
    private double _minimumNoiseScale;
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
    /// Gets the number of latent factors in the model.
    /// </summary>
    /// <value>The number of factors.</value>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> How many global patterns the model learns.
    /// Each factor represents a shared dynamic that affects multiple series.
    /// </para>
    /// </remarks>
    public int NumFactors => _numFactors;

    #endregion

    #region Constructors

    /// <summary>
    /// Creates a DeepFactor model using pretrained ONNX model.
    /// </summary>
    /// <param name="architecture">The architecture may be a placeholder when opening the graph.
    /// Before prediction or forecasting, the financial model checks any stated input size against
    /// the configured window length and feature count.</param>
    /// <param name="onnxModelPath">Path to the ONNX model file.</param>
    /// <param name="options">Configuration options for the model.</param>
    /// <param name="optimizer">Optional optimizer for fine-tuning.</param>
    /// <param name="lossFunction">Optional loss function.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Use this constructor to load a pretrained DeepFactor model
    /// for inference.
    /// </para>
    /// </remarks>
    public DeepFactor(
        NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath,
        DeepFactorOptions<T>? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture, lossFunction ?? new MeanSquaredErrorLoss<T>(), maxGradNorm: 0.0)
    {
        if (string.IsNullOrWhiteSpace(onnxModelPath))
            throw new ArgumentException("ONNX model path cannot be null or empty.", nameof(onnxModelPath));
        if (!File.Exists(onnxModelPath))
            throw new FileNotFoundException($"ONNX model not found: {onnxModelPath}");

        _options = options is null ? new DeepFactorOptions<T>() : new DeepFactorOptions<T>(options);
        Options = _options;
        ValidateOptions(_options);

        _useNativeMode = false;
        CopyOptionsToFields();
        _optimizer = optimizer ?? CreateOptimizer();
        OnnxSession = new InferenceSession(onnxModelPath);
        OnnxModelPath = onnxModelPath;
    }

    /// <summary>
    /// Creates a DeepFactor model in native mode for training from scratch.
    /// </summary>
    /// <param name="architecture">The neural network architecture configuration.</param>
    /// <param name="options">Configuration options for the model.</param>
    /// <param name="optimizer">Optional optimizer.</param>
    /// <param name="lossFunction">Optional loss function.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Use this constructor to train a new DeepFactor model.
    /// DeepFactor is ideal when you have:
    /// - Multiple related time series to forecast
    /// - Shared patterns across series (e.g., market factors, seasonal effects)
    /// - Hierarchical data (stores in regions, products in categories)
    /// </para>
    /// </remarks>
    public DeepFactor(
        NeuralNetworkArchitecture<T> architecture,
        DeepFactorOptions<T>? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        // The optimizer clips by value after weight decay. An additional global norm clip
        // changes both moment histories even when the first Adam update looks similar.
        : base(architecture, lossFunction ?? new MeanSquaredErrorLoss<T>(), maxGradNorm: 0.0)
    {
        _options = options is null ? new DeepFactorOptions<T>() : new DeepFactorOptions<T>(options);
        Options = _options;
        ValidateOptions(_options);

        _useNativeMode = true;
        OnnxSession = null;
        OnnxModelPath = null;

        _optimizer = optimizer ?? CreateOptimizer();

        CopyOptionsToFields();
        ArchitectureAgreement.RequireSequenceInput(Architecture, nameof(DeepFactor<T>), _lookbackWindow, _numFeatures);
        InitializeLayers();
    }

    #endregion

    #region Initialization

    private void CopyOptionsToFields()
    {
        _lookbackWindow = _options.LookbackWindow;
        _forecastHorizon = _options.ForecastHorizon;
        // Existing callers state the feature count in the architecture. A non-default
        // option also lets the architecture name the step count or the whole window.
        _numFeatures = _options.NumFeatures == 1
            ? Math.Max(1, ArchitectureAgreement.SequenceFeatureCount(Architecture))
            : _options.NumFeatures;
        _options.NumFeatures = _numFeatures;
        _numFactors = _options.NumFactors;
        _factorHiddenDim = _options.FactorHiddenDimension;
        _localHiddenDim = _options.LocalHiddenDimension;
        _numFactorLayers = _options.NumFactorLayers;
        _numLocalLayers = _options.NumLocalLayers;
        _numSeries = _options.NumSeries;
        _seriesEmbeddingDim = _options.SeriesEmbeddingDimension;
        _exponentialFixedEffect = _options.ExponentialFixedEffect;
        _minimumNoiseScale = _options.MinimumNoiseScale;
        _dropout = _options.DropoutRate;
        if (_numSeries > 1 && _numFeatures < 2)
            throw new ArgumentException(
                "With more than one series the last input feature is the index of the series, so DeepFactor needs at least two input features.");
    }

    /// <summary>The official training recipe at this model's options.</summary>
    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> CreateOptimizer() =>
        new AdamOptimizer<T, Tensor<T>, Tensor<T>>(this, new AdamOptimizerOptions<T, Tensor<T>, Tensor<T>>
        {
            InitialLearningRate = _options.LearningRate,
            Seed = _options.Seed,
            UseAdaptiveBetas = false,
            MaxIterations = _options.Epochs,
            BatchSize = _options.BatchSize,
            Regularization = new AiDotNet.Regularization.L2Regularization<T, Tensor<T>, Tensor<T>>(
                new RegularizationOptions { Type = RegularizationType.L2, Strength = _options.WeightDecay }),
            EnableGradientClipping = _options.MaxGradientValue > 0,
            GradientClippingMethod = GradientClippingMethod.ByValue,
            MaxGradientValue = _options.MaxGradientValue,
            // MXNet adds the weight decay to the gradient before it clips.
            RegularizationOrder = RegularizationOrder.RegularizeThenClip,
        });

    /// <summary>Builds the series embedding, the loadings, the factor network and the noise network.</summary>
    protected override void InitializeLayers()
    {
        if (Architecture.Layers is not null && Architecture.Layers.Count > 0)
        {
            Layers.AddRange(Architecture.Layers);
            ValidateCustomLayersWithOwnershipRollback(Layers);
        }
        else if (_useNativeMode)
        {
            Layers.AddRange(LayerHelper<T>.CreateDefaultDeepFactorLayers(
                _numSeries, _seriesEmbeddingDim, _numFactors, _factorHiddenDim, _localHiddenDim,
                _numFactorLayers, _numLocalLayers, _options.CellType, _dropout));

            ExtractLayerReferences();
            ResolveLayerShapes();
        }
    }

    private int RecurrentLayersPerLevel => _dropout > 0 ? 2 : 1;

    /// <summary>
    /// Binds the layers to their roles, in the order <see cref="LayerHelper{T}"/> creates them. Safe to run again after the
    /// layers were replaced.
    /// </summary>
    private void ExtractLayerReferences()
    {
        _factorRnnLayers.Clear();
        _localLayers.Clear();
        int idx = 0;
        _seriesEmbedding = Layers[idx++];
        _loadings = Layers[idx++];
        for (int i = 0; i < RecurrentLayersPerLevel * _numFactorLayers; i++) _factorRnnLayers.Add(Layers[idx++]);
        _factorOutput = Layers[idx++];
        for (int i = 0; i < RecurrentLayersPerLevel * _numLocalLayers; i++) _localLayers.Add(Layers[idx++]);
        _localOutput = Layers[idx];
    }

    /// <summary>
    /// Gives every layer its input size. The two networks run side by side, so the sizes can't be found by passing one
    /// input through the layers in order.
    /// </summary>
    private void ResolveLayerShapes()
    {
        int covariates = _numSeries > 1 ? _numFeatures - 1 : _numFeatures;
        Resolve(_seriesEmbedding, [1], _seriesEmbeddingDim, "series embedding");
        Resolve(_loadings, [1, _seriesEmbeddingDim], _numFactors, "loadings");
        ResolveRecurrent(_factorRnnLayers, covariates, _factorHiddenDim);
        Resolve(_factorOutput, [1, _lookbackWindow, _factorHiddenDim], _numFactors, "factor output");
        ResolveRecurrent(_localLayers, _seriesEmbeddingDim + covariates, _localHiddenDim);
        Resolve(_localOutput, [1, _lookbackWindow, _localHiddenDim], 1, "noise scale");

        // Shape inference is implemented by LayerBase. Third-party ILayer implementations
        // supply their own shapes or initialize them on the first forward pass.
        static void Resolve(ILayer<T>? layer, int[] shape, int expectedWidth, string role)
        {
            if (layer is null) throw new ArgumentException($"The {role} layer is missing.");
            if (layer is LayerBase<T> concrete) concrete.ResolveFromShape(shape);
            var output = layer.GetOutputShape();
            if (output.Length > 0 && output[output.Length - 1] > 0 && output[output.Length - 1] != expectedWidth)
                throw new ArgumentException($"The {role} layer must output {expectedWidth} values per step.");
        }

        void ResolveRecurrent(List<ILayer<T>> layers, int inputSize, int hiddenSize)
        {
            for (int i = 0; i < layers.Count; i++)
                Resolve(layers[i], [1, _lookbackWindow, i == 0 ? inputSize : hiddenSize], hiddenSize, "recurrent");
        }
    }

    /// <summary>Checks that there is exactly one layer for every role.</summary>
    protected override void ValidateCustomLayers(List<ILayer<T>> layers)
    {
        // This is a branched graph. The final layer emits one noise scale per time step,
        // so a sequential stack check against the complete forecast horizon would reject it.
        // Fewer layers would leave a role empty; more would leave layers that never run.
        int required = 4 + RecurrentLayersPerLevel * (_numFactorLayers + _numLocalLayers);
        if (layers.Count != required)
        {
            throw new ArgumentException(
                $"DeepFactor with {_numFactorLayers} factor layer(s), {_numLocalLayers} local layer(s) and " +
                $"dropout {(_dropout > 0 ? "on" : "off")} requires exactly {required} layers: series embedding, loadings, " +
                "factor recurrent layers, factor output, local recurrent layers and noise-scale output; " +
                $"got {layers.Count}.",
                nameof(layers));
        }

        ExtractLayerReferences();
        ResolveLayerShapes();
    }

    private const int NetworkLayoutVersion = 1;

    /// <inheritdoc/>
    /// <remarks>Refuses a file from before the recurrent noise network: its layers have no counterpart here.</remarks>
    protected override void RegisterState(ModelStateRegistry<T> state)
    {
        base.RegisterState(state);
        state.DeclareLayoutVersion("DeepFactor.$networkLayout", NetworkLayoutVersion, saved =>
        {
            if (saved == 0)
                throw new InvalidDataException(
                    "This DeepFactor was saved by an older version, whose network differs from the paper's. "
                    + "These weights cannot be carried over. Train the model again.");
        });
    }

    /// <summary>
    /// Validates the DeepFactor options.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Checks that all configuration values are valid.
    /// </para>
    /// </remarks>
    private static void ValidateOptions(DeepFactorOptions<T> options)
    {
        var errors = new List<string>();

        if (options.LookbackWindow < 1)
            errors.Add("LookbackWindow must be at least 1.");
        if (options.ForecastHorizon < 1)
            errors.Add("ForecastHorizon must be at least 1.");
        if (options.NumFactors < 1)
            errors.Add("NumFactors must be at least 1.");
        if (options.FactorHiddenDimension < 1)
            errors.Add("FactorHiddenDimension must be at least 1.");
        if (options.LocalHiddenDimension < 1)
            errors.Add("LocalHiddenDimension must be at least 1.");
        if (options.NumFactorLayers < 1)
            errors.Add("NumFactorLayers must be at least 1.");
        if (options.NumLocalLayers < 1)
            errors.Add("NumLocalLayers must be at least 1.");
        if (options.ForecastHorizon > options.LookbackWindow)
            errors.Add("LookbackWindow must be at least ForecastHorizon, because the window ends with the steps to forecast.");
        if (options.NumSeries < 1)
            errors.Add("NumSeries must be at least 1.");
        if (options.NumFeatures < 1)
            errors.Add("NumFeatures must be at least 1.");
        if (options.SeriesEmbeddingDimension < 1)
            errors.Add("SeriesEmbeddingDimension must be at least 1.");
        if (!(options.DropoutRate >= 0 && options.DropoutRate < 1))
            errors.Add("DropoutRate must be at least 0 and below 1.");
        if (!(options.WeightDecay >= 0) || double.IsInfinity(options.WeightDecay))
            errors.Add("WeightDecay must be finite and not negative.");
        if (!(options.MaxGradientValue >= 0) || double.IsInfinity(options.MaxGradientValue))
            errors.Add("MaxGradientValue must be finite and not negative.");
        if (!(options.LearningRate > 0) || double.IsInfinity(options.LearningRate))
            errors.Add("LearningRate must be finite and positive.");
        if (options.CellType is not (RecurrentCellType.Lstm or RecurrentCellType.Gru))
            errors.Add("CellType must be Lstm or Gru.");
        if (!(options.MinimumNoiseScale >= 0) || double.IsInfinity(options.MinimumNoiseScale))
            errors.Add("MinimumNoiseScale must be finite and not negative.");
        if (options.Epochs < 1)
            errors.Add("Epochs must be at least 1.");
        if (options.BatchSize < 1)
            errors.Add("BatchSize must be at least 1.");

        if (errors.Count > 0)
            throw new ArgumentException($"Invalid options: {string.Join(", ", errors)}");
    }

    #endregion

    #region NeuralNetworkBase Overrides

    // Files of earlier releases also list the layers of Layers under these names. Reading past them lets the layout version
    // above refuse such a file with its own message.
    private protected override bool IsUnusedSavedLayerGroup(string stableId)
        => stableId is "AiDotNet.Finance.Forecasting.Neural.DeepFactor<T>::_factorInputProjection"
            or "AiDotNet.Finance.Forecasting.Neural.DeepFactor<T>::_factorGenerationLayer"
            or "AiDotNet.Finance.Forecasting.Neural.DeepFactor<T>::_factorLoadingLayer"
            or "AiDotNet.Finance.Forecasting.Neural.DeepFactor<T>::_localInputProjection"
            or "AiDotNet.Finance.Forecasting.Neural.DeepFactor<T>::_localPredictionLayer"
            || base.IsUnusedSavedLayerGroup(stableId);

    /// <inheritdoc/>
    /// <remarks>The input window contains real-valued covariates. Only the series
    /// index extracted inside the model goes through the embedding layer.</remarks>
    public override LayerInputDomain GetInputDomain(int[]? inputShape) => LayerInputDomain.Continuous;

    /// <inheritdoc/>
    public override bool SupportsTraining => _useNativeMode;

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the DeepFactor model, Predict produces predictions from input data. This is the main inference step of the DeepFactor architecture.
    /// </para>
    /// </remarks>
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        // A prediction is inference: dropout off, batch normalization on its running statistics.
        return _useNativeMode ? InInferenceMode(() => ForecastNative(input)) : ForecastOnnx(input);
    }

    // UpdateParameters was an empty override, silently dropping every restore. The base
    // distributes the vector over the declared enumeration.
    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the DeepFactor model, GetModelMetadata performs a supporting step in the workflow. It keeps the DeepFactor architecture pipeline consistent.
    /// </para>
    /// </remarks>
    public override ModelMetadata<T> GetModelMetadata()
    {
        return new ModelMetadata<T>
        {
            AdditionalInfo = new Dictionary<string, object>
            {
                { "NetworkType", "DeepFactor" },
                { "LookbackWindow", _lookbackWindow },
                { "ForecastHorizon", _forecastHorizon },
                { "NumFactors", _numFactors },
                { "FactorHiddenDimension", _factorHiddenDim },
                { "LocalHiddenDimension", _localHiddenDim },
                { "NumFactorLayers", _numFactorLayers },
                { "NumLocalLayers", _numLocalLayers },
                { "NumSeries", _numSeries },
                { "UseNativeMode", _useNativeMode },
                { "ParameterCount", GetParameterCount() }
            },
            ModelDataProvider = () => _useNativeMode ? this.Serialize() : Array.Empty<byte>()
        };
    }

    #endregion

    #region IForecastingModel Implementation

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the DeepFactor model, Forecast produces predictions from input data. This is the main inference step of the DeepFactor architecture.
    /// </para>
    /// <para>
    /// Without quantiles this is the point forecast, the fixed effect. With quantiles each value is
    /// mean + sigma * Phi^-1(q) of the Gaussian predictive distribution N(mean, sigma^2), on a new last axis
    /// (<c>[..., horizon, quantiles]</c>); sigma comes from the noise network.
    /// </para>
    /// </remarks>
    protected override Tensor<T> ForecastCore(Tensor<T> historicalData, double[]? quantiles)
    {
        if (!_useNativeMode)
        {
            if (quantiles is not null && quantiles.Length > 0)
                throw new NotSupportedException("DeepFactor ONNX models give point forecasts only. Pass null for quantiles.");
            return ForecastOnnx(historicalData);
        }

        if (quantiles is null || quantiles.Length == 0)
            return ForecastNative(historicalData);

        foreach (double q in quantiles)
        {
            if (!(q > 0.0 && q < 1.0))
                throw new ArgumentOutOfRangeException(nameof(quantiles), q, "Each quantile must lie strictly between 0 and 1.");
        }

        var (mean, scale) = Forward(historicalData);
        // The inverse CDF runs in double: a level such as 0.99999999 rounds to 1 in float, where the inverse CDF is
        // +infinity. Only the resulting z-score is converted to T.
        var standardNormal = new AiDotNet.Distributions.NormalDistribution<double>();
        var outputs = new Tensor<T>[quantiles.Length];
        var expandedShape = new int[mean.Rank + 1];
        for (int d = 0; d < mean.Rank; d++) expandedShape[d] = mean.Shape[d];
        expandedShape[mean.Rank] = 1;
        var zScores = new double[quantiles.Length];
        for (int k = 0; k < quantiles.Length; k++) zScores[k] = standardNormal.InverseCdf(quantiles[k]);
        // Convert the z-scores to T in one bulk cast rather than one numeric call per level.
        T[] levels = new Tensor<double>(new[] { zScores.Length }, new Vector<double>(zScores)).Cast<T>().ToArray();
        for (int k = 0; k < levels.Length; k++)
        {
            var z = levels[k];
            var quantile = Engine.TensorAdd(mean, Engine.TensorMultiplyScalar(scale, z));
            outputs[k] = Engine.Reshape(quantile, expandedShape);
        }

        return Engine.TensorConcatenate(outputs, axis: mean.Rank);
    }

    /// <inheritdoc/>
    /// <remarks>
    /// The features of steps after the window aren't known. Each forecast is written into the first feature of the new
    /// steps, and the other features keep their last known values. When the future features are known, call
    /// <c>Forecast</c> with a window that contains them instead.
    /// </remarks>
    public override Tensor<T> AutoregressiveForecast(Tensor<T> input, int steps)
    {
        if (steps < 1)
            throw new ArgumentOutOfRangeException(nameof(steps), steps, "At least one step must be forecast.");
        var predictions = new List<Tensor<T>>();
        var window = input;
        for (int done = 0; done < steps; done += _forecastHorizon)
        {
            if (done > 0) window = ShiftInputWithPredictions(window, predictions[predictions.Count - 1], _forecastHorizon);
            predictions.Add(Forecast(window, null));
        }

        return ConcatenatePredictions(predictions, steps);
    }

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the DeepFactor model, Evaluate performs a supporting step in the workflow. It keeps the DeepFactor architecture pipeline consistent.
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
    /// <b>For Beginners:</b> In the DeepFactor model, ApplyInstanceNormalization performs a supporting step in the workflow. It keeps the DeepFactor architecture pipeline consistent.
    /// </para>
    /// </remarks>
    public override Tensor<T> ApplyInstanceNormalization(Tensor<T> input)
    {
        return input;
    }

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the DeepFactor model, GetFinancialMetrics calculates evaluation metrics. This summarizes how the DeepFactor architecture is performing.
    /// </para>
    /// </remarks>
    public override Dictionary<string, T> GetFinancialMetrics()
    {
        T lastLoss = LastLoss is not null ? LastLoss : NumOps.Zero;

        return new Dictionary<string, T>
        {
            ["LookbackWindow"] = NumOps.FromDouble(_lookbackWindow),
            ["ForecastHorizon"] = NumOps.FromDouble(_forecastHorizon),
            ["NumFactors"] = NumOps.FromDouble(_numFactors),
            ["FactorHiddenDim"] = NumOps.FromDouble(_factorHiddenDim),
            ["LocalHiddenDim"] = NumOps.FromDouble(_localHiddenDim),
            ["LastLoss"] = lastLoss
        };
    }

    #endregion

    #region Forward/Backward Pass

    /// <summary>Reads a window as [batch, steps, features]; <c>Batched</c> is false when the input had no batch axis.</summary>
    private (Tensor<T> Window, bool Batched) ToWindow(Tensor<T> input)
    {
        if (input.Rank == 3)
        {
            if (input.Shape[2] != _numFeatures)
                throw new ArgumentException($"DeepFactor expects {_numFeatures} feature(s) per step but got {input.Shape[2]}.", nameof(input));
            return (input, true);
        }

        if (input.Rank == 2 && input.Shape[1] == _numFeatures) return (Engine.Reshape(input, [1, input.Shape[0], _numFeatures]), false);
        if (input.Rank == 2 && _numFeatures == 1) return (Engine.Reshape(input, [input.Shape[0], input.Shape[1], 1]), true);
        if (input.Rank == 1 && input.Length % _numFeatures == 0)
            return (Engine.Reshape(input, [1, input.Length / _numFeatures, _numFeatures]), false);
        throw new ArgumentException(
            $"DeepFactor expects a window [steps, {_numFeatures}] or a batch [batch, steps, {_numFeatures}].", nameof(input));
    }

    /// <summary>
    /// The mean and the noise scale of every step of the window, both <c>[batch, steps]</c>, as
    /// <c>DeepFactorNetworkBase.compute_global_local</c> of the official code computes them.
    /// </summary>
    private (Tensor<T> Mean, Tensor<T> Scale) ForwardWindow(Tensor<T> window)
    {
        if (_seriesEmbedding is null || _loadings is null || _factorOutput is null || _localOutput is null)
            throw new InvalidOperationException("DeepFactor's layers are not built.");

        int batch = window.Shape[0], steps = window.Shape[1];
        var covariates = _numSeries > 1 ? Engine.TensorNarrow(window, 2, 0, _numFeatures - 1) : window;
        var series = _numSeries > 1
            ? Engine.Reshape(Engine.TensorNarrow(Engine.TensorNarrow(window, 2, _numFeatures - 1, 1), 1, 0, 1), [batch])
            : new Tensor<T>([batch]);

        var embedding = Engine.Reshape(_seriesEmbedding.Forward(series), [batch, 1, _seriesEmbeddingDim]);
        var loadings = _loadings.Forward(Engine.Reshape(embedding, [batch, _seriesEmbeddingDim]));

        var factors = covariates;
        foreach (var layer in _factorRnnLayers) factors = layer.Forward(factors);
        factors = _factorOutput.Forward(factors);
        var mean = Engine.Reshape(Engine.BatchMatMul(factors, Engine.Reshape(loadings, [batch, _numFactors, 1])), [batch, steps]);
        if (_exponentialFixedEffect) mean = Engine.TensorExp(mean);

        var local = Engine.TensorConcatenate(
            [Engine.TensorBroadcastTo(embedding, [batch, steps, _seriesEmbeddingDim]), covariates], axis: 2);
        foreach (var layer in _localLayers) local = layer.Forward(local);
        var scale = Engine.Softplus(Engine.Reshape(_localOutput.Forward(local), [batch, steps]));
        if (_minimumNoiseScale > 0) scale = Engine.TensorAddScalar(scale, NumOps.FromDouble(_minimumNoiseScale));

        // Softplus can round to zero. Clamp after adding the caller's offset, keeping
        // ordinary scales and their gradients unchanged. Leave room for the inverse
        // cube in the likelihood gradient even for a reduced-precision element type.
        double epsilon = typeof(T) == typeof(double) ? NumericalStabilityHelper.SmallEpsilon : NumericalStabilityHelper.DefaultEpsilon;
        double floor = Math.Max(epsilon, 1.0 / Math.Sqrt(Math.Sqrt(NumOps.ToDouble(NumOps.MaxValue))));
        scale = Engine.TensorClamp(scale, NumOps.FromDouble(floor), NumOps.MaxValue);
        return (mean, scale);
    }

    /// <summary>
    /// The point forecast and the noise scale of the steps to forecast: <c>[batch, horizon]</c>, or <c>[horizon]</c> for a
    /// window without a batch axis.
    /// </summary>
    private (Tensor<T> Mean, Tensor<T> Scale) Forward(Tensor<T> input)
    {
        var (window, batched) = ToWindow(input);
        int steps = window.Shape[1];
        if (steps < _forecastHorizon)
            throw new ArgumentException($"The window has {steps} steps but must contain the {_forecastHorizon} steps to forecast.", nameof(input));
        var (mean, scale) = ForwardWindow(window);
        return (Last(mean), Last(scale));

        Tensor<T> Last(Tensor<T> values)
        {
            var last = Engine.TensorNarrow(values, 1, steps - _forecastHorizon, _forecastHorizon);
            return batched ? last : Engine.Reshape(last, [_forecastHorizon]);
        }
    }

    /// <summary>
    /// The training loss: the Gaussian negative log-likelihood summed over the steps and averaged over the batch, whose
    /// gradient the official trainer descends. The target holds either every step of the window, as there, or only the
    /// steps to forecast.
    /// </summary>
    internal Tensor<T> TrainingLoss(Tensor<T> input, Tensor<T> target)
    {
        var (window, _) = ToWindow(input);
        int batch = window.Shape[0], steps = window.Shape[1];
        Tensor<T> mean, scale;
        if (target.Length == batch * steps)
        {
            (mean, scale) = ForwardWindow(window);
        }
        else if (target.Length == batch * _forecastHorizon)
        {
            (mean, scale) = Forward(window);
            steps = _forecastHorizon;
        }
        else
        {
            throw new ArgumentException(
                $"The target has {target.Length} values; DeepFactor needs one for each of the {steps} steps of the {batch} window(s), "
                + $"or one for each of the {_forecastHorizon} steps to forecast.", nameof(target));
        }

        return Engine.TensorMultiplyScalar(GaussianNegativeLogLikelihood(mean, scale, target), NumOps.FromDouble(steps));
    }

    private static bool SameShape(Tensor<T> a, Tensor<T> b)
    {
        if (a.Rank != b.Rank) return false;
        for (int i = 0; i < a.Rank; i++)
            if (a.Shape[i] != b.Shape[i]) return false;
        return true;
    }

    /// <summary>
    /// The Gaussian negative log-likelihood of <paramref name="target"/> under N(mean, scale^2), averaged over every
    /// forecast step: log(scale) + (target - mean)^2 / (2 scale^2) + log(2 pi) / 2, as
    /// <c>-torch.distributions.Normal(mean, scale).log_prob(target).mean()</c>.
    /// </summary>
    internal Tensor<T> GaussianNegativeLogLikelihood(Tensor<T> mean, Tensor<T> scale, Tensor<T> target)
    {
        if (target.Length != mean.Length)
            throw new ArgumentException(
                $"The target has {target.Length} values but the forecast has {mean.Length}.", nameof(target));
        var y = SameShape(target, mean) ? target : Engine.Reshape(target, mean.Shape.ToArray());
        var standardized = Engine.TensorDivide(Engine.TensorSubtract(y, mean), scale);
        var perStep = Engine.TensorAdd(
            Engine.TensorLog(scale),
            Engine.TensorMultiplyScalar(Engine.TensorSquare(standardized), NumOps.FromDouble(0.5)));
        var flat = Engine.Reshape(perStep, new[] { 1, perStep.Length });
        var average = Engine.ReduceMean(flat, new[] { 0, 1 }, keepDims: false);
        return Engine.TensorAddScalar(average, NumOps.FromDouble(0.5 * Math.Log(2.0 * Math.PI)));
    }

    /// <inheritdoc />
    /// <remarks>The differentiable point forecast (the fixed effect).</remarks>
    protected override Tensor<T> ForwardNativeForTraining(Tensor<T> input) => Forward(input).Mean;

    /// <inheritdoc />
    /// <remarks>One optimizer step on the Gaussian negative log-likelihood, for both networks together.</remarks>
    protected override IReadOnlyList<AiDotNet.Training.TrainingObjective<T>>? DefineTrainingObjectives(Tensor<T> input, Tensor<T> target)
    {
        if (!_useNativeMode)
            return null;
        return new[]
        {
            new AiDotNet.Training.TrainingObjective<T>(new[] { input, target }, data => TrainingLoss(data[0], data[1]))
            { Optimizer = _optimizer }
        };
    }

    TrainingObjectiveKind ITrainingObjectiveProvider<T>.TrainingObjectiveKind => TrainingObjectiveKind.Supervised;

    Tensor<T> ITrainingObjectiveProvider<T>.ResolveTrainingTarget(Tensor<T> input, Tensor<T> proposedTarget) => proposedTarget;

    /// <inheritdoc />
    /// <remarks>The Gaussian negative log-likelihood that <see cref="DefineTrainingObjectives"/> minimizes.</remarks>
    T ITrainingObjectiveProvider<T>.EvaluateTrainingObjective(Tensor<T> input, Tensor<T> target)
    {
        using var _ = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        return TrainingLoss(input, target).GetFlat(0);
    }

    #endregion

    #region Inference Methods

    /// <summary>The point forecast: the factors weighted by the loadings of the series.</summary>
    private Tensor<T> ForecastNative(Tensor<T> input)
    {
        // No training-mode switch here: Forecast and PredictCore run this in inference mode, and the training
        // forward reaches it too, where dropout and batch normalization keep their training behaviour.
        return Forward(input).Mean;
    }

    /// <summary>
    /// Performs ONNX mode forecasting.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Uses a pretrained ONNX model for fast inference.
    /// </para>
    /// </remarks>
    protected override Tensor<T> ForecastOnnx(Tensor<T> input)
    {
        if (OnnxSession is null)
            throw new InvalidOperationException("ONNX session is not initialized.");

        var inputData = new float[input.Length];
        NumOps.ToFloatSpan(input.Data.Span.Slice(0, input.Length), inputData.AsSpan(0, input.Length));

        var onnxInput = new OnnxTensors.DenseTensor<float>(inputData, input._shape);
        var inputMeta = OnnxSession.InputMetadata;
        string inputName = inputMeta.Keys.First();

        var inputs = new List<NamedOnnxValue>
        {
            NamedOnnxValue.CreateFromTensor(inputName, onnxInput)
        };

        using var results = OnnxSession.Run(inputs);
        var outputTensor = results.First().AsTensor<float>();

        var outputShape = outputTensor.Dimensions.ToArray();
        var outputData = new T[outputTensor.Length];
        NumOps.FromFloatSpan(outputTensor.ToDenseTensor().Buffer.Span.Slice(0, (int)outputTensor.Length), outputData.AsSpan(0, (int)outputTensor.Length));

        return new Tensor<T>(outputShape, new Vector<T>(outputData));
    }

    #endregion

    #region Helper Methods

    /// <summary>
    /// Moves the window forward by <paramref name="stepsUsed"/> steps. The first feature of the new steps takes the
    /// predictions; the other features keep their last known values.
    /// </summary>
    protected override Tensor<T> ShiftInputWithPredictions(Tensor<T> input, Tensor<T> predictions, int stepsUsed)
    {
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        var (window, _) = ToWindow(input);
        int batch = window.Shape[0], steps = window.Shape[1];
        int used = Math.Min(Math.Min(stepsUsed, _forecastHorizon), steps);
        var values = Engine.Reshape(predictions, [batch, predictions.Length / batch, 1]);
        var added = Engine.TensorNarrow(values, 1, 0, used);
        if (_numFeatures > 1)
        {
            var lastKnown = Engine.TensorNarrow(Engine.TensorNarrow(window, 1, steps - 1, 1), 2, 1, _numFeatures - 1);
            added = Engine.TensorConcatenate([added, Engine.TensorBroadcastTo(lastKnown, [batch, used, _numFeatures - 1])], axis: 2);
        }

        var shifted = used == steps
            ? added
            : Engine.TensorConcatenate([Engine.TensorNarrow(window, 1, used, steps - used), added], axis: 1);
        return Engine.Reshape(shifted, input.Shape.ToArray());
    }

    /// <summary>Joins forecasts along their steps and keeps the first <paramref name="totalSteps"/>.</summary>
    protected override Tensor<T> ConcatenatePredictions(List<Tensor<T>> predictions, int totalSteps)
    {
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        var first = predictions[0];
        int axis = first.Rank == 3 && first.Shape[2] == 1 ? 1 : first.Rank - 1;
        var joined = predictions.Count == 1 ? predictions[0] : Engine.TensorConcatenate(predictions.ToArray(), axis);
        return joined.Shape[axis] == totalSteps ? joined : Engine.TensorNarrow(joined, axis, 0, totalSteps).Contiguous();
    }

    private protected override bool ForwardIsLayerChain => false;

    #endregion

    #region IDisposable

    /// <summary>
    /// Disposes resources used by the DeepFactor model.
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

