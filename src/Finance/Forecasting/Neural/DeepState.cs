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
/// - z_t = a^T l_t + b_t + sigma_t eps'_t (observation)
/// F and a come from the structure options (level, UseTrend, UseSeasonality with SeasonalPeriods);
/// g_t, b_t, sigma_t and the prior over l_0 come from the RNN.
///
/// The states might represent:
/// - Level: The current baseline value
/// - Trend: The direction and rate of change
/// - Seasonality: Repeating patterns (daily, weekly, yearly)
///
/// <b>Why "Deep" State Space?</b>
/// Classical SSMs fit one set of parameters per series. DeepState shares one RNN across all series:
/// 1. The RNN reads the series' history (each step sees only the values before it)
/// 2. At every step it outputs that step's SSM parameters: the innovation vector, the observation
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

    /// <summary>Projects each step's (lagged, scaled) value to the RNN width.</summary>
    private ILayer<T>? _inputProjection;

    /// <summary>The RNN encoder stack (GRU layers, each followed by dropout when DropoutRate is positive).</summary>
    private readonly List<ILayer<T>> _rnnLayers = [];

    /// <summary>Head for the innovation vector g_t (one entry per latent state).</summary>
    private ILayer<T>? _innovationHead;

    /// <summary>Head for the observation noise scale sigma_t (softplus).</summary>
    private ILayer<T>? _noiseHead;

    /// <summary>Head for the observation residual b_t.</summary>
    private ILayer<T>? _residualHead;

    /// <summary>Head for the mean of the prior over the first state.</summary>
    private ILayer<T>? _priorMeanHead;

    /// <summary>Head for the standard deviations of the prior over the first state (softplus).</summary>
    private ILayer<T>? _priorScaleHead;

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

    // The structure of the state: level, then trend, then a (cos, sin) pair per seasonal period.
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
    /// is set, and 2 per seasonal period when <see cref="DeepStateOptions{T}.UseSeasonality"/> is set.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The size of the hidden state vector: one number for the current level, one for the
    /// direction of change, and a rotating pair of numbers for each repeating pattern.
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
        : base(architecture, lossFunction ?? new MeanSquaredErrorLoss<T>(), 1.0)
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
        _optimizer = optimizer ?? new AdamOptimizer<T, Tensor<T>, Tensor<T>>(this,
            new AiDotNet.Models.Options.AdamOptimizerOptions<T, Tensor<T>, Tensor<T>>
            { InitialLearningRate = _options.LearningRate });
        _lossFunction = lossFunction ?? new MeanSquaredErrorLoss<T>();

        _lookbackWindow = options.LookbackWindow;
        _forecastHorizon = options.ForecastHorizon;
        _numFeatures = ArchitectureAgreement.SequenceFeatureCount(architecture) is > 0 and var featureCount ? featureCount : 1;
        _hiddenDimension = options.HiddenDimension;
        _numRnnLayers = options.NumRnnLayers;
        _seasonalPeriods = (int[])options.SeasonalPeriods.Clone();
        _useTrend = options.UseTrend;
        _useSeasonality = options.UseSeasonality;
        _dropout = options.DropoutRate;
        _latentDimension = LatentDimension(_useTrend, _useSeasonality, _seasonalPeriods);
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
        : base(architecture, lossFunction ?? new MeanSquaredErrorLoss<T>(), 1.0)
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
        _optimizer = optimizer ?? new AdamOptimizer<T, Tensor<T>, Tensor<T>>(this,
            new AiDotNet.Models.Options.AdamOptimizerOptions<T, Tensor<T>, Tensor<T>>
            { InitialLearningRate = _options.LearningRate });
        _lossFunction = lossFunction ?? new MeanSquaredErrorLoss<T>();

        _lookbackWindow = options.LookbackWindow;
        _forecastHorizon = options.ForecastHorizon;
        _numFeatures = ArchitectureAgreement.SequenceFeatureCount(architecture) is > 0 and var featureCount ? featureCount : 1;
        _hiddenDimension = options.HiddenDimension;
        _numRnnLayers = options.NumRnnLayers;
        _seasonalPeriods = (int[])options.SeasonalPeriods.Clone();
        _useTrend = options.UseTrend;
        _useSeasonality = options.UseSeasonality;
        _dropout = options.DropoutRate;
        _latentDimension = LatentDimension(_useTrend, _useSeasonality, _seasonalPeriods);

        InitializeLayers();
    }

    #endregion

    #region Initialization

    /// <summary>The latent dimension of a structure: level, optional trend, a (cos, sin) pair per seasonal period.</summary>
    private static int LatentDimension(bool useTrend, bool useSeasonality, int[] seasonalPeriods)
        => 1 + (useTrend ? 1 : 0) + (useSeasonality ? 2 * seasonalPeriods.Length : 0);

    /// <summary>
    /// Initializes the neural network layers for DeepState.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This sets up the DeepState architecture:
    /// 1. Input projection of each step's previous value
    /// 2. RNN encoder (GRU layers) over the history
    /// 3. Heads for the SSM parameters of every step (innovation, noise, residual)
    /// 4. Heads for the prior over the first state (mean and scale)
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
            Layers.AddRange(LayerHelper<T>.CreateDefaultDeepStateLayers(
                _latentDimension, _hiddenDimension, _numRnnLayers, _dropout));

            ExtractLayerReferences();
        }
    }

    /// <summary>
    /// Binds the layers by position: the input projection first, the five SSM heads last
    /// (innovation, noise, residual, prior mean, prior scale), the RNN stack in between.
    /// </summary>
    private void ExtractLayerReferences()
    {
        // Idempotent: clear the RNN list first so a re-extract (after deserialize)
        // rebinds rather than appending a doubled stack.
        _rnnLayers.Clear();
        int count = Layers.Count;
        if (count < 7)
            return;

        _inputProjection = Layers[0];
        for (int i = 1; i < count - 5; i++)
            _rnnLayers.Add(Layers[i]);
        _innovationHead = Layers[count - 5];
        _noiseHead = Layers[count - 4];
        _residualHead = Layers[count - 3];
        _priorMeanHead = Layers[count - 2];
        _priorScaleHead = Layers[count - 1];
    }

    /// <summary>
    /// Validates that custom layers meet DeepState architectural requirements.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Ensures you have the input projection, at least one RNN layer and the five SSM heads.
    /// </para>
    /// </remarks>
    protected override void ValidateCustomLayers(List<ILayer<T>> layers)
    {
        base.ValidateCustomLayers(layers);
        if (layers.Count < 7)
        {
            throw new ArgumentException(
                "DeepState requires at least 7 layers: input projection, RNN, then the innovation, noise, residual, " +
                "prior-mean and prior-scale heads.",
                nameof(layers));
        }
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
    /// <b>For Beginners:</b> For forecasting beyond the horizon, the window slides forward over the
    /// forecasts and the model is run again.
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
    /// The series of a [batch, steps, features] (or [batch, steps] / [steps] for one feature) tensor as rows
    /// [batch * features, steps], with the batch and the rank of the input.
    /// </summary>
    /// <remarks>
    /// The RNN and the Kalman filter run over any number of steps, so a window longer or shorter than
    /// LookbackWindow is filtered over all of its steps.
    /// </remarks>
    private (Tensor<T> Rows, int Batch, int Rank) SeriesRows(Tensor<T> values, string paramName)
    {
        if (values is null) throw new ArgumentNullException(paramName);
        int features = _numFeatures;
        int batch;
        if (values.Rank == 3 || (values.Rank == 2 && features == 1))
            batch = values.Shape[0];
        else if (values.Rank == 1 || values.Rank == 2)
            batch = 1;
        else
            throw new ArgumentException($"Expected [batch, steps, {features}], got rank {values.Rank}.", paramName);

        if (values.Rank == 3 && values.Shape[2] != features)
            throw new ArgumentException($"Expected {features} feature(s), got {values.Shape[2]}.", paramName);
        int perStep = batch * features;
        if (perStep <= 0 || values.Length == 0 || values.Length % perStep != 0)
            throw new ArgumentException(
                $"The input has {values.Length} values, which is not a whole number of steps for {batch} window(s) of {features} feature(s).",
                paramName);
        int steps = values.Length / perStep;
        var series = Engine.Reshape(values.IsContiguous ? values : values.Contiguous(), new[] { batch, steps, features });
        var rows = Engine.Reshape(Engine.TensorPermute(series, new[] { 0, 2, 1 }), new[] { batch * features, steps });
        return (rows, batch, values.Rank);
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

    /// <summary>
    /// The SSM parameters of every step from the RNN. Step t reads the scaled value of step t - 1 (0 before the first),
    /// so the parameters that score z_t depend only on z_0 .. z_{t-1}.
    /// </summary>
    /// <param name="scaled">The scaled lookback rows [rows, L].</param>
    /// <returns>
    /// The innovation vectors [rows, L + 1, d], noise scales and residuals [rows, L + 1, 1] for steps 0 .. L (step L
    /// parameterizes every forecast step), and the prior mean and scale [rows, d] of the first state.
    /// </returns>
    private StateSpaceParameters StepParameters(Tensor<T> scaled)
    {
        if (_inputProjection is null || _innovationHead is null || _noiseHead is null || _residualHead is null
            || _priorMeanHead is null || _priorScaleHead is null)
            throw new InvalidOperationException("DeepState's layers are not initialized.");

        int rows = scaled.Shape[0], length = scaled.Shape[1];
        var lagged = Engine.TensorConcatenate(new[] { new Tensor<T>(new[] { rows, 1 }), scaled }, 1);   // [rows, L + 1]
        var current = _inputProjection.Forward(Engine.Reshape(lagged, new[] { rows, length + 1, 1 }));
        foreach (var layer in _rnnLayers)
            current = layer.Forward(current);                                                          // [rows, L + 1, H]

        var innovation = _innovationHead.Forward(current);
        var noise = Engine.TensorAddScalar(Engine.Softplus(_noiseHead.Forward(current)), NumOps.FromDouble(1e-6));
        var residual = _residualHead.Forward(current);

        // The prior over the first state comes from the first step's RNN output, as in the reference.
        var first = Engine.Reshape(Engine.TensorNarrow(current, 1, 0, 1), new[] { rows, current.Shape[2] });
        var priorMean = _priorMeanHead.Forward(first);
        var priorScale = Engine.TensorAddScalar(Engine.Softplus(_priorScaleHead.Forward(first)), NumOps.FromDouble(1e-6));
        return new StateSpaceParameters(innovation, noise, residual, priorMean, priorScale);
    }

    /// <summary>The SSM parameters the RNN emits for one window.</summary>
    private sealed class StateSpaceParameters
    {
        public StateSpaceParameters(Tensor<T> innovation, Tensor<T> noise, Tensor<T> residual, Tensor<T> priorMean, Tensor<T> priorScale)
        {
            Innovation = innovation;
            Noise = noise;
            Residual = residual;
            PriorMean = priorMean;
            PriorScale = priorScale;
        }

        /// <summary>The innovation vector g_t of every step, [rows, steps, d].</summary>
        public Tensor<T> Innovation { get; }

        /// <summary>The observation noise scale sigma_t of every step, [rows, steps, 1].</summary>
        public Tensor<T> Noise { get; }

        /// <summary>The observation residual b_t of every step, [rows, steps, 1].</summary>
        public Tensor<T> Residual { get; }

        /// <summary>The mean of the prior over the first state, [rows, d].</summary>
        public Tensor<T> PriorMean { get; }

        /// <summary>The standard deviations of the prior over the first state, [rows, d].</summary>
        public Tensor<T> PriorScale { get; }
    }

    /// <summary>
    /// The transition F (block diagonal) and emission a of the state, as constants: level 1; level-trend
    /// [[1, 1], [0, 1]]; each seasonal period p a rotation by 2 pi / p of its (cos, sin) pair (the trigonometric
    /// seasonality of Hyndman et al. 2008 and De Livera et al. 2011). The emission reads the level, the trend and the
    /// first entry of every seasonal pair.
    /// </summary>
    /// <returns>F^T [d, d], so that a row-vector state maps as mu F^T, and the emission column a [d, 1].</returns>
    private (Tensor<T> TransitionTransposed, Tensor<T> EmissionColumn) StructureMatrices()
    {
        int d = _latentDimension;
        var transition = new double[d * d];
        var emission = new double[d];
        transition[0] = 1.0;
        emission[0] = 1.0;
        int index = 1;
        if (_useTrend)
        {
            transition[0 * d + 1] = 1.0;     // level_{t+1} = level_t + trend_t
            transition[1 * d + 1] = 1.0;     // trend_{t+1} = trend_t
            emission[1] = 1.0;
            index = 2;
        }

        if (_useSeasonality)
        {
            foreach (int period in _seasonalPeriods)
            {
                double angle = 2.0 * Math.PI / period;
                double cos = Math.Cos(angle), sin = Math.Sin(angle);
                transition[index * d + index] = cos;
                transition[index * d + index + 1] = sin;
                transition[(index + 1) * d + index] = -sin;
                transition[(index + 1) * d + index + 1] = cos;
                emission[index] = 1.0;
                index += 2;
            }
        }

        var transposed = new double[d * d];
        for (int r = 0; r < d; r++)
            for (int c = 0; c < d; c++)
                transposed[c * d + r] = transition[r * d + c];

        return (
            new Tensor<double>(new[] { d, d }, new Vector<double>(transposed)).Cast<T>(),
            new Tensor<double>(new[] { d, 1 }, new Vector<double>(emission)).Cast<T>());
    }

    /// <summary>One step of the parameters [rows, steps, k] as [rows, k].</summary>
    private Tensor<T> Step(Tensor<T> parameters, int t)
        => Engine.Reshape(Engine.TensorNarrow(parameters, 1, t, 1), new[] { parameters.Shape[0], parameters.Shape[2] });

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
    /// and division stay finite; then the prediction step with the step's innovation g_t. Steps at or after <paramref name="paramSteps"/> - 1 use
    /// the last step's parameters.
    /// </remarks>
    private (Tensor<T> Nll, Tensor<T> Mean, Tensor<T> Covariance) Filter(
        Tensor<T> observations,
        StateSpaceParameters parameters,
        int paramSteps,
        Tensor<T> transitionT,
        Tensor<T> emission)
    {
        int rows = observations.Shape[0], steps = observations.Shape[1], d = _latentDimension;
        var mean = parameters.PriorMean;
        var priorVariance = Engine.TensorMultiply(parameters.PriorScale, parameters.PriorScale);
        var covariance = Engine.TensorDiagEmbed(priorVariance);                                     // [rows, d, d]
        var nll = new Tensor<T>(new[] { rows, 1 });
        T half = NumOps.FromDouble(0.5);
        T log2Pi = NumOps.FromDouble(Log2Pi);

        for (int t = 0; t < steps; t++)
        {
            int p = Math.Min(t, paramSteps - 1);
            var z = Engine.TensorNarrow(observations, 1, t, 1);                                      // [rows, 1]
            var noise = Step(parameters.Noise, p);
            var residual = Step(parameters.Residual, p);
            var innovation = Step(parameters.Innovation, p);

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

            (mean, covariance) = PredictState(mean, covariance, innovation, transitionT);
        }

        return (nll, mean, covariance);
    }

    /// <summary>
    /// The mean [rows, horizon] of the Gaussian forecast distribution of each step, in the scaled units of
    /// <paramref name="scaledRows"/>, and its variance when <paramref name="withVariance"/> is set.
    /// </summary>
    /// <remarks>
    /// The forecast distribution given the history is Gaussian (Rangapuram et al. 2018, Section 4.2). With the state
    /// filtered to N(m, P), the observation h steps ahead has mean a^T m + b and variance a^T P a + sigma^2, and the state
    /// moves on by m = F m, P = F P F^T + g g^T. The parameters after the last observation are held over the horizon, as in
    /// training.
    /// </remarks>
    private (Tensor<T> Mean, Tensor<T>? Variance) ForecastDistribution(Tensor<T> scaledRows, bool withVariance)
    {
        var parameters = StepParameters(scaledRows);
        var (transitionT, emission) = StructureMatrices();
        int length = scaledRows.Shape[1];
        var (_, mean, covariance) = Filter(scaledRows, parameters, length + 1, transitionT, emission);
        return Project(mean, covariance, Step(parameters.Residual, length), Step(parameters.Noise, length),
            Step(parameters.Innovation, length), transitionT, emission, withVariance);
    }

    /// <summary>
    /// The mean and variance [rows, horizon] of the observations that follow a state N(mean, covariance), with the
    /// parameters of one step held over the horizon.
    /// </summary>
    private (Tensor<T> Mean, Tensor<T>? Variance) Project(
        Tensor<T> mean, Tensor<T> covariance, Tensor<T> residual, Tensor<T> noise, Tensor<T> innovation,
        Tensor<T> transitionT, Tensor<T> emission, bool withVariance)
    {
        int rows = mean.Shape[0];
        var noiseVariance = Engine.TensorMultiply(noise, noise);

        var means = new Tensor<T>[_forecastHorizon];
        var variances = new Tensor<T>[withVariance ? _forecastHorizon : 0];
        for (int h = 0; h < _forecastHorizon; h++)
        {
            means[h] = Engine.TensorAdd(Engine.TensorMatMul(mean, emission), residual);                 // [rows, 1]
            if (!withVariance)
            {
                mean = Engine.TensorMatMul(mean, transitionT);
                continue;
            }

            var pa = Engine.Reshape(Engine.TensorBatchMatMul(covariance, emission), new[] { rows, _latentDimension });
            variances[h] = Engine.TensorAdd(Engine.ReLU(Engine.TensorMatMul(pa, emission)), noiseVariance);
            (mean, covariance) = PredictState(mean, covariance, innovation, transitionT);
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
        var (rows, batch, rank) = SeriesRows(input, nameof(input));
        var scale = SeriesScale(rows);
        var (mean, variance) = ForecastDistribution(Engine.TensorDivide(rows, scale), withVariance: true);
        if (variance is null)
            throw new InvalidOperationException("DeepState computed no forecast variance.");
        var deviation = Engine.TensorSqrt(variance);

        var levels = new Tensor<T>[quantiles.Length];
        for (int q = 0; q < quantiles.Length; q++)
        {
            T z = NumOps.FromDouble(StatisticalSpecialFunctions.InverseNormal(quantiles[q]));
            var values = Engine.TensorMultiply(Engine.TensorAdd(mean, Engine.TensorMultiplyScalar(deviation, z)), scale);
            levels[q] = Engine.Reshape(values.Contiguous(), new[] { values.Shape[0], _forecastHorizon, 1 });
        }

        // [batch x features, horizon] per level -> [batch, features, horizon, levels] -> [batch, horizon, features, levels].
        var stacked = Engine.Reshape(
            Engine.TensorConcatenate(levels, 2).Contiguous(), new[] { batch, _numFeatures, _forecastHorizon, quantiles.Length });
        var ordered = Engine.TensorPermute(stacked, new[] { 0, 2, 1, 3 }).Contiguous();
        int width = _numFeatures * quantiles.Length;
        return rank == 3
            ? Engine.Reshape(ordered, new[] { batch, _forecastHorizon, width })
            : rank == 2
                ? Engine.Reshape(ordered, new[] { batch, _forecastHorizon * width })
                : Engine.Reshape(ordered, new[] { _forecastHorizon * width });
    }

    /// <summary>
    /// The mean forecast of a [batch, L, features] window as [batch, horizon, features] ([batch, horizon] for a rank-2
    /// input and [horizon] for a rank-1 input of one feature).
    /// </summary>
    private Tensor<T> ForecastNative(Tensor<T> input)
    {
        var (rows, batch, rank) = SeriesRows(input, nameof(input));
        var scale = SeriesScale(rows);
        var forecast = Engine.TensorMultiply(ForecastDistribution(Engine.TensorDivide(rows, scale), withVariance: false).Mean, scale);   // [B*F, H]
        var shaped = Engine.TensorPermute(
            Engine.Reshape(forecast, new[] { batch, _numFeatures, _forecastHorizon }), new[] { 0, 2, 1 }); // [B, H, F]
        if (rank == 3)
            return shaped;
        return rank == 2
            ? Engine.Reshape(shaped, new[] { batch, _forecastHorizon * _numFeatures })
            : Engine.Reshape(shaped, new[] { _forecastHorizon * _numFeatures });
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
        var (rows, batch, _) = SeriesRows(input, nameof(input));
        var targetRows = TargetRows(target, batch);
        var scale = SeriesScale(rows);
        var scaled = Engine.TensorDivide(rows, scale);
        var window = Engine.TensorConcatenate(new[] { scaled, Engine.TensorDivide(targetRows, scale) }, 1);

        var parameters = StepParameters(scaled);
        var (transitionT, emission) = StructureMatrices();
        var (nll, _, _) = Filter(window, parameters, scaled.Shape[1] + 1, transitionT, emission);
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
        var (rows, batch, rank) = SeriesRows(input, nameof(input));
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
