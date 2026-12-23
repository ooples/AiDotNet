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
namespace AiDotNet.Finance.Forecasting.Neural;

/// <summary>
/// DeepState (Deep State Space Model) for probabilistic time series forecasting.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (typically float or double).</typeparam>
/// <remarks>
/// <para>
/// DeepState combines the interpretability of classical state space models (SSM) with the
/// flexibility of deep learning. An RNN encoder learns to parameterize an SSM, which then
/// produces forecasts with natural uncertainty quantification.
/// </para>
/// <para>
/// <b>For Beginners:</b> DeepState is like having a statistical model that can learn:
///
/// <b>State Space Model Basics:</b>
/// SSMs assume your observations come from hidden "states" that evolve over time. DeepState uses the
/// innovation form (Rangapuram et al. 2018, Sec. 3):
/// - l_{t+1} = F l_t + g_t eps_t (state transition)
/// - z_t = a_t^T l_t + b_t + sigma_t eps'_t (observation)
/// F and a_t come from the structure options (level, UseTrend, UseSeasonality with SeasonalPeriods);
/// g_t, b_t, sigma_t and the prior over l_0 come from the RNN.
///
/// The states might represent:
/// - Level: The current baseline value
/// - Trend: The direction and rate of change
/// - Seasonality: Repeating patterns (daily, weekly, yearly)
///
/// <b>Why "Deep" State Space?</b>
/// Classical SSMs fit one set of parameters per series. DeepState shares one RNN across all series:
/// 1. The RNN reads what is known about every step of the window and the horizon: its place in each season, its age
///    and the covariates of NumKnownFutureFeatures. It never reads the series itself
/// 2. At every step it outputs that step's SSM parameters: the innovation strength, the observation
///    noise and a residual, plus the prior over the first state
/// 3. A Kalman filter turns those parameters into the exact likelihood of the observations, which training
///    maximizes, and into the filtered state the forecast starts from
///
/// <b>Advantages:</b>
/// - Natural decomposition into interpretable components
/// - Built-in uncertainty quantification
/// - Handles multiple time series with shared patterns
/// - Robust to missing data
///
/// <b>Example:</b>
/// For energy demand forecasting:
/// - The RNN learns that hot weather increases cooling demand
/// - The SSM captures daily patterns (peak at 6pm) and weekly patterns (less on weekends)
/// - Forecasts include uncertainty (wider intervals during unusual weather)
/// </para>
/// <para>
/// <b>Reference:</b> Rangapuram et al., "Deep State Space Models for Time Series Forecasting", 2018.
/// https://papers.nips.cc/paper/2018/hash/5cf68969fb67aa6082363a6d4e6468e2-Abstract.html
/// </para>
/// </remarks>
/// <example>
/// <code>
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.OneDimensional,
///     taskType: NeuralNetworkTaskType.Regression,
///     inputHeight: 60, inputWidth: 1, inputDepth: 1, outputSize: 24);
/// var model = new DeepState&lt;double&gt;(architecture);
/// var onnxModel = new DeepState&lt;double&gt;(architecture, "deepstate.onnx");
/// </code>
/// </example>
[ModelDomain(ModelDomain.Finance)]
[ModelDomain(ModelDomain.TimeSeries)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.RecurrentNetwork)]
[ModelTask(ModelTask.Forecasting)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
// Citation URL corrected. arXiv 1803.01271 is "An Empirical Evaluation of Generic Convolutional and
// Recurrent Networks for Sequence Modeling" (the TCN paper) — a real paper, but a different one. This
// work appeared at NeurIPS 2018 and is not on arXiv, so the canonical proceedings URL replaces it.
[ResearchPaper("Deep State Space Models for Time Series Forecasting",
    "https://proceedings.neurips.cc/paper/2018/hash/5cf68969fb67aa6082363a6d4e6468e2-Abstract.html",
    Year = 2018,
    Authors = "Syama Sundar Rangapuram, Matthias Seeger, Jan Gasthaus, Lorenzo Stella, Yuyang Wang, Tim Januschowski")]
public partial class DeepState<T> : ForecastingModelBase<T>
{
    #region Execution Mode

    /// <summary>
    /// Indicates whether the model uses native layers (true) or ONNX inference (false).
    /// </summary>
    private readonly bool _useNativeMode;

    #endregion

    #region Native Mode Fields

    /// <summary>
    /// The LSTM layers. Each has a dense layer for the input's part of the four gates, one for the hidden state's part and,
    /// with a dropout rate above 0, the zoneout mask.
    /// </summary>
    private readonly List<ILayer<T>> _rnnLayers = [];

    /// <summary>Head for the innovation strength, shared by the states the step observes (sigmoid).</summary>
    private ILayer<T>? _innovationHead;

    /// <summary>Head for the observation noise sigma_t (sigmoid).</summary>
    private ILayer<T>? _noiseHead;

    /// <summary>Head for the observation residual b_t.</summary>
    private ILayer<T>? _residualHead;

    /// <summary>Head for the mean of the prior over the first state.</summary>
    private ILayer<T>? _priorMeanHead;

    /// <summary>Head for the variances of the prior over the first state (sigmoid).</summary>
    private ILayer<T>? _priorVarianceHead;

    #endregion

    #region Shared Fields

    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _optimizer;
    private readonly ILossFunction<T> _lossFunction;
    private readonly DeepStateOptions<T> _options;

    private int _lookbackWindow;
    private int _forecastHorizon;
    private int _numFeatures;
    private int _hiddenDimension;
    private int _numRnnLayers;
    private int[] _seasonalPeriods;
    private bool _useTrend;
    private bool _useSeasonality;
    private double _dropout;

    private int[] _seasonalStepSizes;
    private double _maxNoiseStd;
    private double _maxPriorVariance;
    private double _maxInnovationStd;

    /// <summary>The number of input columns, after the targets, that are also known over the horizon.</summary>
    private int _numKnown;

    /// <summary>The lower bound of the noise, the innovation and the prior variance (GluonTS's ParameterBounds).</summary>
    private const double LowerBound = 1e-6;

    // The structure of the state: level, then trend, then one effect per season of every period.
    private int _latentDimension;

    private const double Log2Pi = 1.8378770664093453;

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
    /// <remarks>Each feature is its own series; the RNN is shared across them, as across series in the paper.</remarks>
    public override bool IsChannelIndependent => true;

    /// <inheritdoc/>
    public override bool UseNativeMode => _useNativeMode;

    #endregion

    #region Model-Specific Properties

    /// <summary>
    /// Gets the dimension of the latent state: 1 for the level, 1 for the trend when <see cref="DeepStateOptions{T}.UseTrend"/>
    /// is set, and period / step size per seasonal period when <see cref="DeepStateOptions{T}.UseSeasonality"/> is set.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The size of the hidden state vector: one number for the current level, one for the
    /// direction of change, and one for each season, such as each hour of the day.
    /// </para>
    /// </remarks>
    public int StateDimension => _latentDimension;

    #endregion

    #region Constructors

    /// <summary>
    /// Creates a DeepState model using pretrained ONNX model.
    /// </summary>
    /// <param name="architecture">The neural network architecture configuration.</param>
    /// <param name="onnxModelPath">Path to the ONNX model file.</param>
    /// <param name="options">Configuration options for the model.</param>
    /// <param name="optimizer">Optional optimizer for fine-tuning.</param>
    /// <param name="lossFunction">Optional loss function.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Use this constructor to load a pretrained DeepState model
    /// for inference.
    /// </para>
    /// </remarks>
    public DeepState(
        NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath,
        DeepStateOptions<T>? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        // No clipping by the network: the optimizer's options alone decide, so a caller's own optimizer keeps its setting.
        : base(architecture, lossFunction ?? new MeanSquaredErrorLoss<T>(), maxGradNorm: 0.0)
    {
        if (string.IsNullOrWhiteSpace(onnxModelPath))
            throw new ArgumentException("ONNX model path cannot be null or empty.", nameof(onnxModelPath));
        if (!File.Exists(onnxModelPath))
            throw new FileNotFoundException($"ONNX model not found: {onnxModelPath}");

        options ??= new DeepStateOptions<T>();
        _options = options;
        Options = _options;
        ValidateOptions(options);

        _useNativeMode = false;
        OnnxSession = new InferenceSession(onnxModelPath);
        OnnxModelPath = onnxModelPath;

        // The rate this model publishes on its own options. Built bare, the optimizer
        // would use its own default instead and LearningRate would be configuration that
        // nothing reads — the defect that diverged MusicFlamingo's training.
        // GluonTS's trainer limits every gradient element to 10. A norm of 10 keeps that bound and compiled training.
        _optimizer = optimizer ?? new AdamOptimizer<T, Tensor<T>, Tensor<T>>(this,
            new AiDotNet.Models.Options.AdamOptimizerOptions<T, Tensor<T>, Tensor<T>>
            { InitialLearningRate = _options.LearningRate, MaxGradientNorm = 10 });
        _lossFunction = lossFunction ?? new MeanSquaredErrorLoss<T>();

        _lookbackWindow = options.LookbackWindow;
        _forecastHorizon = options.ForecastHorizon;
        _numKnown = options.NumKnownFutureFeatures;
        _numFeatures = ArchitectureAgreement.TargetFeatureCount(architecture, _numKnown);
        _hiddenDimension = options.HiddenDimension;
        _numRnnLayers = options.NumRnnLayers;
        _seasonalPeriods = (int[])options.SeasonalPeriods.Clone();
        _seasonalStepSizes = (int[])options.SeasonalStepSizes.Clone();
        _maxNoiseStd = options.MaxNoiseStd;
        _maxPriorVariance = options.MaxPriorVariance;
        _maxInnovationStd = options.MaxInnovationStd;
        _useTrend = options.UseTrend;
        _useSeasonality = options.UseSeasonality;
        _dropout = options.DropoutRate;
        _latentDimension = 1 + (_useTrend ? 1 : 0) + Seasons().Sum(season => season.Count);
    }

    /// <summary>
    /// Creates a DeepState model in native mode for training from scratch.
    /// </summary>
    /// <param name="architecture">The neural network architecture configuration.</param>
    /// <param name="options">Configuration options for the model.</param>
    /// <param name="optimizer">Optional optimizer.</param>
    /// <param name="lossFunction">Accepted for symmetry; training maximizes the Kalman-filter likelihood, not this loss.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Use this constructor to train a new DeepState model.
    /// DeepState is ideal when you need:
    /// - Interpretable forecasts with level, trend and seasonal components
    /// - Natural uncertainty quantification
    /// - One model shared across many related series
    /// </para>
    /// </remarks>
    public DeepState(
        NeuralNetworkArchitecture<T> architecture,
        DeepStateOptions<T>? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        // No clipping by the network: the optimizer's options alone decide, so a caller's own optimizer keeps its setting.
        : base(architecture, lossFunction ?? new MeanSquaredErrorLoss<T>(), maxGradNorm: 0.0)
    {
        options ??= new DeepStateOptions<T>();
        _options = options;
        Options = _options;
        ValidateOptions(options);

        _useNativeMode = true;
        OnnxSession = null;
        OnnxModelPath = null;

        // The rate this model publishes on its own options. Built bare, the optimizer
        // would use its own default instead and LearningRate would be configuration that
        // nothing reads — the defect that diverged MusicFlamingo's training.
        // GluonTS's trainer limits every gradient element to 10. A norm of 10 keeps that bound and compiled training.
        _optimizer = optimizer ?? new AdamOptimizer<T, Tensor<T>, Tensor<T>>(this,
            new AiDotNet.Models.Options.AdamOptimizerOptions<T, Tensor<T>, Tensor<T>>
            { InitialLearningRate = _options.LearningRate, MaxGradientNorm = 10 });
        _lossFunction = lossFunction ?? new MeanSquaredErrorLoss<T>();

        _lookbackWindow = options.LookbackWindow;
        _forecastHorizon = options.ForecastHorizon;
        _numKnown = options.NumKnownFutureFeatures;
        _numFeatures = ArchitectureAgreement.TargetFeatureCount(architecture, _numKnown);
        _hiddenDimension = options.HiddenDimension;
        _numRnnLayers = options.NumRnnLayers;
        _seasonalPeriods = (int[])options.SeasonalPeriods.Clone();
        _seasonalStepSizes = (int[])options.SeasonalStepSizes.Clone();
        _maxNoiseStd = options.MaxNoiseStd;
        _maxPriorVariance = options.MaxPriorVariance;
        _maxInnovationStd = options.MaxInnovationStd;
        _useTrend = options.UseTrend;
        _useSeasonality = options.UseSeasonality;
        _dropout = options.DropoutRate;
        _latentDimension = 1 + (_useTrend ? 1 : 0) + Seasons().Sum(season => season.Count);

        InitializeLayers();
    }

    #endregion

    #region Initialization

    /// <summary>The seasonal components: how many seasons each has, and how many steps a season lasts.</summary>
    private IEnumerable<(int Count, int Step)> Seasons() => _useSeasonality
        ? _seasonalPeriods.Select((period, i) => (period / _seasonalStepSizes[i], _seasonalStepSizes[i]))
        : Enumerable.Empty<(int, int)>();

    /// <summary>
    /// Initializes the neural network layers for DeepState.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This sets up the DeepState architecture:
    /// 1. LSTM layers over the known features of the window and the horizon
    /// 2. Heads for the SSM parameters of every step (innovation, noise, residual)
    /// 3. Heads for the prior over the first state (mean and variance)
    /// </para>
    /// </remarks>
    protected override void InitializeLayers()
    {
        if (Architecture.Layers is not null && Architecture.Layers.Count > 0)
        {
            Layers.AddRange(Architecture.Layers);
            ValidateCustomLayersWithOwnershipRollback(Layers);
            // Wire layer references for custom layers too
            ExtractLayerReferences();
        }
        else if (_useNativeMode)
        {
            CreateLayers();

            ExtractLayerReferences();
        }
    }

    /// <summary>The number of layers of one LSTM layer.</summary>
    private int LayersPerRnn => _dropout > 0 ? 3 : 2;

    /// <summary>Adds the layers of GluonTS's DeepStateNetwork: LSTM cells, then five dense heads.</summary>
    private void CreateLayers()
    {
        void Dense(int inputs, int outputs, IActivationFunction<T>? activation = null)
        {
            var layer = new DenseLayer<T>(outputs, activation);
            layer.ResolveFromShape(new[] { 1, inputs });
            Layers.Add(layer);
        }

        for (int i = 0; i < _numRnnLayers; i++)
        {
            Dense(i == 0 ? StepFeatureCount : _hiddenDimension, 4 * _hiddenDimension);
            Dense(_hiddenDimension, 4 * _hiddenDimension);
            if (_dropout > 0)
                Layers.Add(new DropoutLayer<T>(_dropout));
        }

        Dense(_hiddenDimension, 1, new SigmoidActivation<T>());
        Dense(_hiddenDimension, 1, new SigmoidActivation<T>());
        Dense(_hiddenDimension, 1);
        Dense(_hiddenDimension, _latentDimension);
        Dense(_hiddenDimension, _latentDimension, new SigmoidActivation<T>());
    }

    /// <summary>
    /// Binds the layers by position: the LSTM layers, then the innovation, noise, residual, prior mean and prior variance
    /// heads.
    /// </summary>
    private void ExtractLayerReferences()
    {
        int recurrent = _numRnnLayers * LayersPerRnn;
        _rnnLayers.Clear();
        _rnnLayers.AddRange(Layers.Take(recurrent));
        _innovationHead = Layers[recurrent];
        _noiseHead = Layers[recurrent + 1];
        _residualHead = Layers[recurrent + 2];
        _priorMeanHead = Layers[recurrent + 3];
        _priorVarianceHead = Layers[recurrent + 4];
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
    /// Validates that custom layers meet DeepState architectural requirements.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Ensures you have the layers of every LSTM layer and the five SSM heads.
    /// </para>
    /// </remarks>
    protected override void ValidateCustomLayers(List<ILayer<T>> layers)
    {
        base.ValidateCustomLayers(layers);
        int needed = _numRnnLayers * LayersPerRnn + 5;
        if (layers.Count != needed)
            throw new ArgumentException(
                $"DeepState with these options needs {needed} layers, got {layers.Count}: for each of {_numRnnLayers} LSTM layer(s) a "
                + $"dense layer from the input and one from the hidden state to the four gates ({4 * _hiddenDimension} values), and "
                + "dropout with a DropoutRate above 0; then the innovation, noise, residual, prior mean and prior variance heads.",
                nameof(layers));
    }

    /// <summary>
    /// Validates the DeepState options.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Checks that all configuration values are valid.
    /// </para>
    /// </remarks>
    private static void ValidateOptions(DeepStateOptions<T> options)
    {
        var errors = new List<string>();

        if (options.LookbackWindow < 1)
            errors.Add("LookbackWindow must be at least 1.");
        if (options.ForecastHorizon < 1)
            errors.Add("ForecastHorizon must be at least 1.");
        if (options.HiddenDimension < 1)
            errors.Add("HiddenDimension must be at least 1.");
        if (options.NumRnnLayers < 1)
            errors.Add("NumRnnLayers must be at least 1.");
        if (options.DropoutRate < 0 || options.DropoutRate >= 1)
            errors.Add("DropoutRate must be between 0 and 1 (exclusive).");
        if (options.SeasonalPeriods is null)
            errors.Add("SeasonalPeriods must not be null.");
        else if (options.SeasonalPeriods.Any(p => p < 2))
            errors.Add("Every seasonal period must be at least 2.");
        else if (options.SeasonalStepSizes is null)
            errors.Add("SeasonalStepSizes must not be null.");
        else if (options.SeasonalStepSizes.Length < options.SeasonalPeriods.Length)
            errors.Add("SeasonalStepSizes needs one entry per seasonal period.");
        else
            for (int i = 0; i < options.SeasonalPeriods.Length; i++)
            {
                int period = options.SeasonalPeriods[i], step = options.SeasonalStepSizes[i];
                if (step < 1 || period % step != 0 || period / step < 2)
                    errors.Add(
                        $"SeasonalStepSizes[{i}] = {step} must divide SeasonalPeriods[{i}] = {period} into at least 2 seasons. "
                        + "Use 1 for one season per step.");
            }

        foreach (var (name, bound) in new[]
        {
            (nameof(options.MaxNoiseStd), options.MaxNoiseStd), (nameof(options.MaxPriorVariance), options.MaxPriorVariance),
            (nameof(options.MaxInnovationStd), options.MaxInnovationStd),
        })
            if (!(bound > LowerBound) || double.IsInfinity(bound))
                errors.Add($"{name} must be above {LowerBound} and finite.");
        if (options.NumKnownFutureFeatures < 0)
            errors.Add("NumKnownFutureFeatures must not be negative.");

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
    /// <b>For Beginners:</b> Predict returns the mean forecast of the filtered state space model.
    /// </para>
    /// </remarks>
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        return _useNativeMode ? InInferenceMode(() => ForecastNative(input)) : ForecastOnnx(input);
    }

    /// <summary>
    /// Training-mode forward: the mean forecast, built on the tape. Training itself maximizes the Kalman-filter
    /// likelihood (<see cref="DefineTrainingObjectives"/>).
    /// </summary>
    protected override Tensor<T> ForwardNativeForTraining(Tensor<T> input)
    {
        return ForecastNative(input);
    }

    /// <inheritdoc />
    /// <remarks>One optimizer step on the negative log-likelihood of the window (input, then target) under the
    /// state space model, computed by the Kalman filter (Rangapuram et al. 2018, Sec. 3).</remarks>
    protected override IReadOnlyList<AiDotNet.Training.TrainingObjective<T>>? DefineTrainingObjectives(Tensor<T> input, Tensor<T> target)
        => _useNativeMode
            ? new[] { new AiDotNet.Training.TrainingObjective<T>(new[] { input, target }, data => NegativeLogLikelihood(data[0], data[1])) { Optimizer = _optimizer } }
            : null;

    /// <inheritdoc/>
    /// <remarks>
    /// Declares the layout of the network and the state. A model saved before they matched GluonTS (version 0) has other
    /// layers, so it is refused.
    /// </remarks>
    protected override void RegisterState(AiDotNet.Models.ModelStateRegistry<T> state)
    {
        base.RegisterState(state);
        state.DeclareLayoutVersion("DeepState.$officialNetwork", 1,
            "This DeepState model was saved by a version with a different network, so it cannot be loaded. Train the model again and "
            + "save it with this version.");
    }

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the DeepState model, GetModelMetadata performs a supporting step in the workflow. It keeps the DeepState architecture pipeline consistent.
    /// </para>
    /// </remarks>
    public override ModelMetadata<T> GetModelMetadata()
    {
        return new ModelMetadata<T>
        {
            AdditionalInfo = new Dictionary<string, object>
            {
                { "NetworkType", "DeepState" },
                { "LookbackWindow", _lookbackWindow },
                { "ForecastHorizon", _forecastHorizon },
                { "StateDimension", _latentDimension },
                { "HiddenDimension", _hiddenDimension },
                { "NumRnnLayers", _numRnnLayers },
                { "SeasonalPeriods", _seasonalPeriods },
                { "SeasonalStepSizes", _seasonalStepSizes },
                { "MaxNoiseStd", _maxNoiseStd },
                { "MaxPriorVariance", _maxPriorVariance },
                { "MaxInnovationStd", _maxInnovationStd },
                { "NumKnownFutureFeatures", _numKnown },
                { "UseTrend", _useTrend },
                { "UseSeasonality", _useSeasonality },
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
    /// <b>For Beginners:</b> Forecast returns the mean of the state space model's predictive distribution for each
    /// future step. With quantile levels it returns the exact quantiles of that Gaussian distribution,
    /// [batch, horizon, features x levels], the levels of one feature next to each other. The 0.5 quantile equals the
    /// point forecast.
    /// </para>
    /// </remarks>
    protected override Tensor<T> ForecastCore(Tensor<T> historicalData, double[]? quantiles)
    {
        if (quantiles is not { Length: > 0 })
            return _useNativeMode ? ForecastNative(historicalData) : ForecastOnnx(historicalData);

        ForecastQuantiles<T>.ValidateLevels(quantiles);
        if (!_useNativeMode)
            throw new NotSupportedException(
                "DeepState does not support quantile forecasting from an ONNX graph, which holds the point forecast only. "
                + "Pass null for a point forecast, or use the native model.");
        return ForecastQuantilesNative(historicalData, quantiles);
    }

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The state space model runs forward over any number of steps, so a longer forecast is one run.
    /// An ONNX graph has a fixed horizon, so there the window slides over the forecasts and the graph is run again.
    /// </para>
    /// </remarks>
    public override Tensor<T> AutoregressiveForecast(Tensor<T> input, int steps)
    {
        if (_useNativeMode)
            return InInferenceMode(() => MeanForecast(input, steps));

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
    /// <b>For Beginners:</b> In the DeepState model, Evaluate performs a supporting step in the workflow. It keeps the DeepState architecture pipeline consistent.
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
    /// DeepState normalizes inside the model: each series is divided by its mean absolute value over the window
    /// (the mean scaling of the reference implementation), so this returns the input unchanged.
    /// </para>
    /// </remarks>
    public override Tensor<T> ApplyInstanceNormalization(Tensor<T> input)
    {
        return input;
    }

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the DeepState model, GetFinancialMetrics calculates evaluation metrics. This summarizes how the DeepState architecture is performing.
    /// </para>
    /// </remarks>
    public override Dictionary<string, T> GetFinancialMetrics()
    {
        T lastLoss = LastLoss is not null ? LastLoss : NumOps.Zero;

        return new Dictionary<string, T>
        {
            ["LookbackWindow"] = NumOps.FromDouble(_lookbackWindow),
            ["ForecastHorizon"] = NumOps.FromDouble(_forecastHorizon),
            ["StateDimension"] = NumOps.FromDouble(_latentDimension),
            ["HiddenDimension"] = NumOps.FromDouble(_hiddenDimension),
            ["NumRnnLayers"] = NumOps.FromDouble(_numRnnLayers),
            ["LastLoss"] = lastLoss
        };
    }

    #endregion

    #region State Space Model

    /// <summary>
    /// The window as rows [batch * features, steps], with the known covariates of the window and the horizon as
    /// [batch * features, steps + horizon, known] (null without any), the batch and the rank of the input.
    /// </summary>
    /// <remarks>
    /// Without covariates the input is [batch, steps, features], or [batch, steps] / [steps] for one feature, and a window
    /// longer or shorter than LookbackWindow is filtered over all of its steps. With covariates it is
    /// [batch, LookbackWindow + horizon, features + known]; the series' values in the horizon are never read.
    /// </remarks>
    private (Tensor<T> Rows, Tensor<T>? Known, int Batch, int Rank) SeriesRows(Tensor<T> values, int horizon, string paramName)
    {
        if (values is null) throw new ArgumentNullException(paramName);
        int columns = _numFeatures + _numKnown;
        int batch;
        if (values.Rank == 3 || (values.Rank == 2 && columns == 1))
            batch = values.Shape[0];
        else if (values.Rank == 1 || values.Rank == 2)
            batch = 1;
        else
            throw new ArgumentException($"Expected [batch, steps, {columns}], got rank {values.Rank}.", paramName);

        if (values.Rank == 3 && values.Shape[2] != columns)
            throw new ArgumentException($"Expected {columns} column(s), got {values.Shape[2]}.", paramName);
        int perStep = batch * columns;
        if (perStep <= 0 || values.Length == 0 || values.Length % perStep != 0)
            throw new ArgumentException(
                $"The input has {values.Length} values, which is not a whole number of steps for {batch} window(s) of {columns} column(s).",
                paramName);
        int steps = values.Length / perStep, rowCount = batch * _numFeatures;
        var series = Engine.Reshape(values.IsContiguous ? values : values.Contiguous(), new[] { batch, steps, columns });
        Tensor<T>? known = null;
        if (_numKnown > 0)
        {
            int all = _lookbackWindow + horizon;
            if (steps < all)
                throw new ArgumentException(
                    $"With NumKnownFutureFeatures = {_numKnown}, DeepState needs the known values of the horizon too: "
                    + $"{_lookbackWindow} + {horizon} time steps, got {steps}.", paramName);
            var covariates = Engine.TensorSlice(series, new[] { 0, 0, _numFeatures }, new[] { batch, all, _numKnown }).Contiguous();
            known = Engine.Reshape(
                Engine.TensorBroadcastTo(
                    Engine.Reshape(covariates, new[] { batch, 1, all, _numKnown }), new[] { batch, _numFeatures, all, _numKnown }).Contiguous(),
                new[] { rowCount, all, _numKnown });
            steps = _lookbackWindow;
            series = Engine.TensorSlice(series, new[] { 0, 0, 0 }, new[] { batch, steps, _numFeatures }).Contiguous();
        }

        var rows = Engine.Reshape(Engine.TensorPermute(series, new[] { 0, 2, 1 }).Contiguous(), new[] { rowCount, steps });
        return (rows, known, batch, values.Rank);
    }

    /// <summary>
    /// The per-series scale [rows, 1]: the mean absolute value of the lookback window, or 1 where that is not above
    /// 1e-10. A constant of the data, so it carries no gradient.
    /// </summary>
    private Tensor<T> SeriesScale(Tensor<T> rows)
    {
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        var meanAbs = Engine.ReduceMean(Engine.TensorAbs(rows), new[] { 1 }, keepDims: true);
        var positive = Engine.TensorGreaterThan(meanAbs, NumOps.FromDouble(1e-10));
        return Engine.TensorWhere(positive, meanAbs, Engine.TensorFullLike(meanAbs, NumOps.One));
    }

    /// <summary>The features of a step: its place in every seasonal component, its age, and the known covariates.</summary>
    private int StepFeatureCount => Seasons().Count() + 1 + _numKnown;

    /// <summary>
    /// The network input of every step, [rows, steps, features], with GluonTS's scaling: a season's index lies in
    /// [-0.5, 0.5], and the age of step t is log10(2 + t).
    /// </summary>
    private Tensor<T> StepFeatures(int rows, int steps, Tensor<T>? known)
    {
        var seasons = Seasons().ToArray();
        int width = seasons.Length + 1;
        var values = new double[steps * width];
        for (int t = 0; t < steps; t++)
        {
            for (int s = 0; s < seasons.Length; s++)
                values[t * width + s] = t / seasons[s].Step % seasons[s].Count / (seasons[s].Count - 1.0) - 0.5;
            values[t * width + width - 1] = Math.Log10(2.0 + t);
        }

        var features = Engine.TensorBroadcastTo(
            new Tensor<double>(values, new[] { 1, steps, width }).Cast<T>(), new[] { rows, steps, width }).Contiguous();
        return known is null ? features : Engine.TensorConcatenate(new[] { features, known }, 2);
    }

    /// <summary>
    /// The LSTM stack over [rows, steps, features]. Layers after the first add their input to their output, and in
    /// training zoneout keeps the old value of a random part of each layer's two states.
    /// </summary>
    private Tensor<T> RunRnn(Tensor<T> input)
    {
        int rows = input.Shape[0], steps = input.Shape[1], width = _hiddenDimension;
        var current = input;
        for (int layer = 0; layer < _numRnnLayers; layer++)
        {
            int first = layer * LayersPerRnn;
            var fromInput = _rnnLayers[first].Forward(current);                                         // [rows, steps, 4 x width]
            Tensor<T> hidden = new(new[] { rows, width }), cell = new(new[] { rows, width });
            var outputs = new Tensor<T>[steps];
            for (int t = 0; t < steps; t++)
            {
                var gates = Engine.TensorAdd(Step(fromInput, t), _rnnLayers[first + 1].Forward(hidden));
                Tensor<T> Gate(int index) => Engine.TensorNarrow(gates, 1, index * width, width).Contiguous();
                var nextCell = Engine.TensorAdd(
                    Engine.TensorMultiply(Engine.Sigmoid(Gate(1)), cell),
                    Engine.TensorMultiply(Engine.Sigmoid(Gate(0)), Engine.Tanh(Gate(2))));
                var nextHidden = Engine.TensorMultiply(Engine.Sigmoid(Gate(3)), Engine.Tanh(nextCell));
                outputs[t] = Engine.Reshape(nextHidden, new[] { rows, 1, width });
                hidden = Zoneout(first, hidden, nextHidden);
                cell = Zoneout(first, cell, nextCell);
            }

            var output = steps == 1 ? outputs[0] : Engine.TensorConcatenate(outputs, 1);
            current = layer == 0 ? output : Engine.TensorAdd(output, current);
        }

        return current;
    }

    /// <summary>The next state, with a random part kept at its old value in training.</summary>
    private Tensor<T> Zoneout(int firstLayer, Tensor<T> old, Tensor<T> next)
    {
        if (_dropout <= 0)
            return next;
        // Dropout of ones gives 0 where the old value stays and at least 1 elsewhere, and only ones in inference.
        var updated = Engine.TensorClampMax(_rnnLayers[firstLayer + 2].Forward(Engine.TensorOnesLike(old)), NumOps.One);
        return Engine.TensorAdd(old, Engine.TensorMultiply(updated, Engine.TensorSubtract(next, old)));
    }

    /// <summary>The state space parameters of the steps of the window and the horizon.</summary>
    /// <param name="rows">The number of series.</param>
    /// <param name="steps">The window's steps and the horizon's.</param>
    /// <param name="known">The known covariates [rows, steps, known], or null.</param>
    private StateSpaceParameters StepParameters(int rows, int steps, Tensor<T>? known)
    {
        if (_innovationHead is null || _noiseHead is null || _residualHead is null || _priorMeanHead is null || _priorVarianceHead is null)
            throw new InvalidOperationException("DeepState's layers are not initialized.");

        // The sigmoid of a head stretched to [1e-6, bound].
        Tensor<T> Bounded(Tensor<T> share, double bound) => Engine.TensorAddScalar(
            Engine.TensorMultiplyScalar(share, NumOps.FromDouble(bound - LowerBound)), NumOps.FromDouble(LowerBound));

        var current = RunRnn(StepFeatures(rows, steps, known));                                      // [rows, steps, H]
        var first = Step(current, 0);
        return new StateSpaceParameters(
            Bounded(_innovationHead.Forward(current), _maxInnovationStd),
            Bounded(_noiseHead.Forward(current), _maxNoiseStd),
            _residualHead.Forward(current),
            _priorMeanHead.Forward(first),
            Bounded(_priorVarianceHead.Forward(first), _maxPriorVariance));
    }

    /// <summary>The state space parameters the RNN gives for one window.</summary>
    private sealed class StateSpaceParameters
    {
        public StateSpaceParameters(Tensor<T> innovation, Tensor<T> noise, Tensor<T> residual, Tensor<T> priorMean, Tensor<T> priorVariance)
        {
            Innovation = innovation;
            Noise = noise;
            Residual = residual;
            PriorMean = priorMean;
            PriorVariance = priorVariance;
        }

        /// <summary>The innovation strength of every step, [rows, steps, 1]. The innovation vector g_t is this times a_t.</summary>
        public Tensor<T> Innovation { get; }

        /// <summary>The standard deviation sigma_t of the observation noise of every step, [rows, steps, 1].</summary>
        public Tensor<T> Noise { get; }

        /// <summary>The observation residual b_t of every step, [rows, steps, 1].</summary>
        public Tensor<T> Residual { get; }

        /// <summary>The mean of the prior over the first state, [rows, d].</summary>
        public Tensor<T> PriorMean { get; }

        /// <summary>The variances of the prior over the first state, [rows, d].</summary>
        public Tensor<T> PriorVariance { get; }
    }

    /// <summary>
    /// The transition F as F^T [d, d], so that a row-vector state maps as mu F^T: with a trend the level grows by it, and
    /// everything else stays the same.
    /// </summary>
    private Tensor<T> TransitionTransposed()
    {
        int d = _latentDimension;
        var transposed = new double[d * d];
        for (int i = 0; i < d; i++)
            transposed[i * d + i] = 1.0;
        if (_useTrend)
            transposed[d] = 1.0;                                                                        // F[level, trend]
        return new Tensor<double>(transposed, new[] { d, d }).Cast<T>();
    }

    /// <summary>
    /// The emission a_t as a column [d, 1]: the level, the trend, and of every seasonal component the effect of the season
    /// step <paramref name="t"/> lies in.
    /// </summary>
    private Tensor<T> Emission(int t)
    {
        var emission = new double[_latentDimension];
        int index = 0;
        emission[index++] = 1.0;
        if (_useTrend)
            emission[index++] = 1.0;
        foreach (var (count, step) in Seasons())
        {
            emission[index + t / step % count] = 1.0;
            index += count;
        }

        return new Tensor<double>(emission, new[] { _latentDimension, 1 }).Cast<T>();
    }

    /// <summary>The innovation vector g_t [rows, d] of a step: its strength at every state the step observes.</summary>
    private Tensor<T> InnovationVector(StateSpaceParameters parameters, int t, Tensor<T> emission)
        => Engine.TensorMatMul(Step(parameters.Innovation, t), Engine.Reshape(emission, new[] { 1, _latentDimension }));

    /// <summary>One step of the parameters [rows, steps, k] as [rows, k].</summary>
    private Tensor<T> Step(Tensor<T> parameters, int t)
        => Engine.Reshape(Engine.TensorNarrow(parameters, 1, t, 1).Contiguous(), new[] { parameters.Shape[0], parameters.Shape[2] });

    /// <summary>
    /// The prediction step of the Kalman filter: mu F^T and F P F^T + g g^T (P is symmetric, so F P F^T is
    /// (P F^T)^T F^T), symmetrized against rounding drift.
    /// </summary>
    private (Tensor<T> Mean, Tensor<T> Covariance) PredictState(Tensor<T> mean, Tensor<T> covariance, Tensor<T> innovation, Tensor<T> transitionT)
    {
        int rows = mean.Shape[0], d = _latentDimension;
        var nextMean = Engine.TensorMatMul(mean, transitionT);
        var pft = Engine.TensorBatchMatMul(covariance, transitionT);
        var fpft = Engine.TensorBatchMatMul(Engine.TensorPermute(pft, new[] { 0, 2, 1 }), transitionT);
        var gColumn = Engine.Reshape(innovation, new[] { rows, d, 1 });
        var gRow = Engine.Reshape(innovation, new[] { rows, 1, d });
        var next = Engine.TensorAdd(fpft, Engine.TensorBatchMatMul(gColumn, gRow));
        var symmetric = Engine.TensorMultiplyScalar(
            Engine.TensorAdd(next, Engine.TensorPermute(next, new[] { 0, 2, 1 })), NumOps.FromDouble(0.5));
        return (nextMean, symmetric);
    }

    /// <summary>
    /// Runs the Kalman filter over the scaled observations [rows, steps] and returns the negative log-likelihood
    /// summed over the steps [rows, 1], with the predicted state after the last step.
    /// </summary>
    /// <remarks>
    /// Step t: predicted observation m = a^T mu + b_t with variance v = a^T P a + sigma_t^2; the negative log-likelihood
    /// adds 0.5 (log 2 pi + log v + (z_t - m)^2 / v); the update is mu += K (z_t - m) and the Joseph form
    /// P = (I - K a^T) P (I - K a^T)^T + K sigma_t^2 K^T with K = P a / v, which equals P - K v K^T exactly but stays
    /// positive semidefinite under rounding (the subtractive form can go indefinite in float32 when sigma_t is tiny and
    /// a^T P a large, making v negative). a^T P a is also clamped at zero, so v is at least sigma_t^2 > 0 and the log
    /// and division stay finite; then the prediction step with the step's innovation g_t.
    /// </remarks>
    private (Tensor<T> Nll, Tensor<T> Mean, Tensor<T> Covariance) Filter(
        Tensor<T> observations,
        StateSpaceParameters parameters,
        Tensor<T> transitionT)
    {
        int rows = observations.Shape[0], steps = observations.Shape[1], d = _latentDimension;
        var mean = parameters.PriorMean;
        var covariance = Engine.TensorDiagEmbed(parameters.PriorVariance);                                     // [rows, d, d]
        var nll = new Tensor<T>(new[] { rows, 1 });
        T half = NumOps.FromDouble(0.5);
        T log2Pi = NumOps.FromDouble(Log2Pi);

        for (int t = 0; t < steps; t++)
        {
            var emission = Emission(t);
            var z = Engine.TensorNarrow(observations, 1, t, 1);                                      // [rows, 1]
            var noise = Step(parameters.Noise, t);
            var residual = Step(parameters.Residual, t);

            var pa = Engine.Reshape(Engine.TensorBatchMatMul(covariance, emission), new[] { rows, d });  // P a
            var predicted = Engine.TensorAdd(Engine.TensorMatMul(mean, emission), residual);           // a^T mu + b
            var noiseVariance = Engine.TensorMultiply(noise, noise);                                       // [rows, 1]
            var variance = Engine.TensorAdd(Engine.ReLU(Engine.TensorMatMul(pa, emission)), noiseVariance);
            var error = Engine.TensorSubtract(z, predicted);

            var term = Engine.TensorAdd(
                Engine.TensorLog(variance),
                Engine.TensorDivide(Engine.TensorMultiply(error, error), variance));
            nll = Engine.TensorAdd(nll, Engine.TensorMultiplyScalar(Engine.TensorAddScalar(term, log2Pi), half));

            var gain = Engine.TensorDivide(pa, variance);                                                // [rows, d]
            mean = Engine.TensorAdd(mean, Engine.TensorMultiply(gain, error));
            // Joseph form without forming I - K a^T: (I - K a^T) P = P - K (P a)^T, then times (I - K a^T)^T on the
            // right subtracts ((I - K a^T) P a) K^T; plus K sigma^2 K^T, and symmetrized against rounding.
            var gainColumn = Engine.Reshape(gain, new[] { rows, d, 1 });
            var gainRow = Engine.Reshape(gain, new[] { rows, 1, d });
            var left = Engine.TensorSubtract(covariance,
                Engine.TensorBatchMatMul(gainColumn, Engine.Reshape(pa, new[] { rows, 1, d })));         // (I - K a^T) P
            var leftA = Engine.TensorBatchMatMul(left, emission);                                        // [rows, d, 1]
            var noiseTerm = Engine.TensorBatchMatMul(
                Engine.TensorMultiply(gainColumn, Engine.Reshape(noiseVariance, new[] { rows, 1, 1 })), gainRow); // K sigma^2 K^T
            var joseph = Engine.TensorAdd(Engine.TensorSubtract(left, Engine.TensorBatchMatMul(leftA, gainRow)), noiseTerm);
            covariance = Engine.TensorMultiplyScalar(
                Engine.TensorAdd(joseph, Engine.TensorPermute(joseph, new[] { 0, 2, 1 })), half);

            (mean, covariance) = PredictState(mean, covariance, InnovationVector(parameters, t, emission), transitionT);
        }

        return (nll, mean, covariance);
    }

    /// <summary>
    /// The mean [rows, horizon] of the Gaussian forecast distribution of each step, in the scaled units of
    /// <paramref name="scaledRows"/>, and its variance when <paramref name="withVariance"/> is set.
    /// </summary>
    /// <remarks>
    /// The forecast distribution given the history is Gaussian (Rangapuram et al. 2018, Section 4.2). The RNN runs on over
    /// the horizon, so every future step has its own parameters.
    /// </remarks>
    private (Tensor<T> Mean, Tensor<T>? Variance) ForecastDistribution(Tensor<T> scaledRows, Tensor<T>? known, int horizon, bool withVariance)
    {
        int length = scaledRows.Shape[1];
        var parameters = StepParameters(scaledRows.Shape[0], length + horizon, known);
        var transitionT = TransitionTransposed();
        var (_, mean, covariance) = Filter(scaledRows, parameters, transitionT);
        return Project(mean, covariance, parameters, length, horizon, transitionT, withVariance);
    }

    /// <summary>
    /// The mean and variance [rows, horizon] of the observations from step <paramref name="start"/> on, where the state is
    /// N(mean, covariance): the observation has mean a_t^T m + b_t and variance a_t^T P a_t + sigma_t^2, and the state moves
    /// on by m = F m, P = F P F^T + g_t g_t^T.
    /// </summary>
    private (Tensor<T> Mean, Tensor<T>? Variance) Project(
        Tensor<T> mean, Tensor<T> covariance, StateSpaceParameters parameters, int start, int horizon, Tensor<T> transitionT, bool withVariance)
    {
        int rows = mean.Shape[0];
        var means = new Tensor<T>[horizon];
        var variances = new Tensor<T>[withVariance ? horizon : 0];
        for (int h = 0; h < horizon; h++)
        {
            int t = start + h;
            var emission = Emission(t);
            means[h] = Engine.TensorAdd(Engine.TensorMatMul(mean, emission), Step(parameters.Residual, t));   // [rows, 1]
            if (!withVariance)
            {
                mean = Engine.TensorMatMul(mean, transitionT);
                continue;
            }

            var noise = Step(parameters.Noise, t);
            var pa = Engine.Reshape(Engine.TensorBatchMatMul(covariance, emission), new[] { rows, _latentDimension });
            variances[h] = Engine.TensorAdd(Engine.ReLU(Engine.TensorMatMul(pa, emission)), Engine.TensorMultiply(noise, noise));
            (mean, covariance) = PredictState(mean, covariance, InnovationVector(parameters, t, emission), transitionT);
        }

        return (JoinSteps(means), withVariance ? JoinSteps(variances) : null);
    }

    private Tensor<T> JoinSteps(Tensor<T>[] steps)
        => steps.Length == 1 ? steps[0] : Engine.TensorConcatenate(steps, 1);

    /// <summary>
    /// The exact quantiles mean + z x standard deviation of the Gaussian forecast distribution, z being the standard
    /// normal quantile: [batch, horizon, features x levels] with the levels of one feature next to each other, laid out
    /// like the point forecast for a lower-rank input.
    /// </summary>
    private Tensor<T> ForecastQuantilesNative(Tensor<T> input, double[] quantiles)
    {
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        var (rows, known, batch, rank) = SeriesRows(input, _forecastHorizon, nameof(input));
        var scale = SeriesScale(rows);
        var (mean, variance) = ForecastDistribution(Engine.TensorDivide(rows, scale), known, _forecastHorizon, withVariance: true);
        if (variance is null)
            throw new InvalidOperationException("DeepState computed no forecast variance.");
        int count = mean.Shape[0];
        var grid = new[] { count, _forecastHorizon, quantiles.Length };
        Tensor<T> OnGrid(Tensor<T> source, int steps) => Engine.TensorBroadcastTo(
            Engine.Reshape(source.Contiguous(), new[] { count, steps, 1 }), grid);
        var normal = new Tensor<double>(
            quantiles.Select(StatisticalSpecialFunctions.InverseNormal).ToArray(), new[] { 1, 1, quantiles.Length }).Cast<T>();
        var offsets = Engine.TensorMultiply(
            OnGrid(Engine.TensorSqrt(variance), _forecastHorizon), Engine.TensorBroadcastTo(normal, grid));
        var values = Engine.TensorMultiply(Engine.TensorAdd(offsets, OnGrid(mean, _forecastHorizon)), OnGrid(scale, 1));

        // [batch x features, horizon, levels] -> [batch, features, horizon, levels] -> [batch, horizon, features, levels].
        var stacked = Engine.Reshape(
            values.Contiguous(), new[] { batch, _numFeatures, _forecastHorizon, quantiles.Length });
        var ordered = Engine.TensorPermute(stacked, new[] { 0, 2, 1, 3 }).Contiguous();
        int width = _numFeatures * quantiles.Length;
        return rank == 3
            ? Engine.Reshape(ordered, new[] { batch, _forecastHorizon, width })
            : rank == 2
                ? Engine.Reshape(ordered, new[] { batch, _forecastHorizon * width })
                : Engine.Reshape(ordered, new[] { _forecastHorizon * width });
    }

    private Tensor<T> ForecastNative(Tensor<T> input) => MeanForecast(input, _forecastHorizon);

    /// <summary>
    /// The mean forecast of a window as [batch, horizon, features] ([batch, horizon] for a rank-2 input and [horizon] for a
    /// rank-1 input of one feature).
    /// </summary>
    private Tensor<T> MeanForecast(Tensor<T> input, int horizon)
    {
        if (horizon < 1)
            throw new ArgumentOutOfRangeException(nameof(horizon), horizon, "At least one step must be forecast.");
        var (rows, known, batch, rank) = SeriesRows(input, horizon, nameof(input));
        var scale = SeriesScale(rows);
        var forecast = Engine.TensorMultiply(
            ForecastDistribution(Engine.TensorDivide(rows, scale), known, horizon, withVariance: false).Mean, scale);            // [B*F, H]
        var shaped = Engine.TensorPermute(
            Engine.Reshape(forecast, new[] { batch, _numFeatures, horizon }), new[] { 0, 2, 1 }); // [B, H, F]
        if (rank == 3)
            return shaped;
        return rank == 2
            ? Engine.Reshape(shaped, new[] { batch, horizon * _numFeatures })
            : Engine.Reshape(shaped, new[] { horizon * _numFeatures });
    }

    /// <summary>
    /// The mean negative log-likelihood per observation of the window (the lookback, then the target) under the
    /// state space model, in the series' original units.
    /// </summary>
    /// <remarks>
    /// The filter runs on the scaled series z / s; the likelihood of the original values adds log s per observation
    /// (the change-of-variables Jacobian), which is a constant of the data.
    /// </remarks>
    private Tensor<T> NegativeLogLikelihood(Tensor<T> input, Tensor<T> target)
    {
        var (rows, known, batch, _) = SeriesRows(input, _forecastHorizon, nameof(input));
        var targetRows = TargetRows(target, batch);
        if (known is not null && targetRows.Shape[1] != _forecastHorizon)
            throw new ArgumentException(
                $"The target has {targetRows.Shape[1]} steps, but the known features cover a horizon of {_forecastHorizon}.", nameof(target));
        var scale = SeriesScale(rows);
        var scaled = Engine.TensorDivide(rows, scale);
        var window = Engine.TensorConcatenate(new[] { scaled, Engine.TensorDivide(targetRows, scale) }, 1);

        var parameters = StepParameters(window.Shape[0], window.Shape[1], known);
        var (nll, _, _) = Filter(window, parameters, TransitionTransposed());
        int steps = window.Shape[1];
        var total = Engine.TensorAdd(nll, Engine.TensorMultiplyScalar(Engine.TensorLog(scale), NumOps.FromDouble(steps)));
        return Engine.TensorDivideScalar(Engine.ReduceSum(total, null, keepDims: false), NumOps.FromDouble(rows.Shape[0] * steps));
    }

    /// <summary>The target as series rows [batch * features, horizon].</summary>
    private Tensor<T> TargetRows(Tensor<T> target, int batch)
    {
        if (target is null) throw new ArgumentNullException(nameof(target));
        int perRow = batch * _numFeatures;
        if (perRow <= 0 || target.Length % perRow != 0)
            throw new ArgumentException(
                $"The target has {target.Length} values, which is not a whole number of steps for {batch} window(s) of {_numFeatures} feature(s).",
                nameof(target));
        int horizon = target.Length / perRow;
        var series = Engine.Reshape(target.IsContiguous ? target : target.Contiguous(), new[] { batch, horizon, _numFeatures });
        return Engine.Reshape(Engine.TensorPermute(series, new[] { 0, 2, 1 }), new[] { perRow, horizon });
    }

    #endregion

    #region Inference Methods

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

        // Defensive check: verify OnnxSession.InputMetadata is not null/empty
        var inputMeta = OnnxSession.InputMetadata;
        if (inputMeta is null || inputMeta.Count == 0)
        {
            throw new InvalidOperationException(
                "ForecastOnnx: OnnxSession.InputMetadata is null or empty. " +
                "The ONNX model appears to be malformed or missing input definitions.");
        }

        string inputName = inputMeta.Keys.First();
        if (string.IsNullOrEmpty(inputName))
        {
            throw new InvalidOperationException(
                "ForecastOnnx: inputName from OnnxSession.InputMetadata is null or empty. " +
                "The ONNX model has an invalid input name.");
        }

        var inputs = new List<NamedOnnxValue>
        {
            NamedOnnxValue.CreateFromTensor(inputName, onnxInput)
        };

        using var results = OnnxSession.Run(inputs);

        // Defensive check: verify results is not null/empty
        if (results is null || !results.Any())
        {
            throw new InvalidOperationException(
                "ForecastOnnx: OnnxSession.Run returned null or empty results. " +
                "The ONNX model did not produce any output.");
        }

        var firstResult = results.First();
        if (firstResult is null)
        {
            throw new InvalidOperationException(
                "ForecastOnnx: results.First() is null. " +
                "The ONNX model output is malformed.");
        }

        var outputTensor = firstResult.AsTensor<float>();
        if (outputTensor is null)
        {
            throw new InvalidOperationException(
                "ForecastOnnx: outputTensor from results.First().AsTensor<float>() is null. " +
                "The ONNX model output could not be converted to a float tensor.");
        }

        var outputShape = outputTensor.Dimensions.ToArray();
        var outputData = new T[outputTensor.Length];
        NumOps.FromFloatSpan(outputTensor.ToDenseTensor().Buffer.Span.Slice(0, (int)outputTensor.Length), outputData.AsSpan(0, (int)outputTensor.Length));

        return new Tensor<T>(outputShape, new Vector<T>(outputData));
    }

    #endregion

    #region Helper Methods

    /// <summary>
    /// Slides the window forward over the first <paramref name="stepsUsed"/> forecast steps.
    /// </summary>
    protected override Tensor<T> ShiftInputWithPredictions(Tensor<T> input, Tensor<T> predictions, int stepsUsed)
    {
        var (rows, _, batch, rank) = SeriesRows(input, 0, nameof(input));
        int length = rows.Shape[1];
        var window = Engine.TensorPermute(Engine.Reshape(rows, new[] { batch, _numFeatures, length }), new[] { 0, 2, 1 });
        var forecast = Engine.Reshape(predictions, new[] { batch, predictions.Length / (batch * _numFeatures), _numFeatures });
        var shifted = ForecastWindowOps.ShiftWindow(window.Contiguous(), forecast, length, Math.Min(stepsUsed, length));
        return rank == 3 ? shifted : Engine.Reshape(shifted, input._shape);
    }

    /// <summary>
    /// Concatenates the forecasts of an autoregressive run along the time axis and keeps the first
    /// <paramref name="totalSteps"/> steps, in the rank of the forecasts.
    /// </summary>
    protected override Tensor<T> ConcatenatePredictions(List<Tensor<T>> predictions, int totalSteps)
    {
        if (predictions.Count == 0)
            return new Tensor<T>(new[] { 1, totalSteps, _numFeatures });

        var first = predictions[0];
        int rank = first.Rank;
        int batch = rank >= 2 ? first.Shape[0] : 1;
        var shaped = predictions
            .Select(p => Engine.Reshape(p, new[] { batch, p.Length / (batch * _numFeatures), _numFeatures }))
            .ToList();
        var joined = ForecastWindowOps.ConcatenateLeadingSteps(shaped, totalSteps, _numFeatures);
        if (rank == 3)
            return joined;
        return rank == 2
            ? Engine.Reshape(joined, new[] { batch, totalSteps * _numFeatures })
            : Engine.Reshape(joined, new[] { totalSteps * _numFeatures });
    }

    #endregion

    #region IDisposable

    /// <summary>
    /// Disposes resources used by the DeepState model.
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
