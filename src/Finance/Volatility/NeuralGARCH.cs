using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Finance.Base;
using AiDotNet.Finance.Interfaces;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.Models;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.LinearAlgebra;

namespace AiDotNet.Finance.Volatility;

/// <summary>
/// Neural GARCH model for forecasting asset volatility.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// NeuralGARCH extends the classic GARCH idea with a neural network, allowing
/// non-linear relationships between recent returns and future volatility.
/// </para>
/// <para>
/// <b>For Beginners:</b> GARCH is a popular statistical model for volatility.
/// This neural version learns the same idea from data instead of fixed formulas.
/// It looks at recent returns and predicts how bouncy prices will be next.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a Neural GARCH model for volatility forecasting
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.OneDimensional,
///     taskType: NeuralNetworkTaskType.Regression,
///     inputHeight: 60, inputWidth: 1, inputDepth: 1, outputSize: 1);
/// var model = new NeuralGARCH&lt;double&gt;(architecture);
///
/// // Or load a pre-trained ONNX model for volatility prediction
/// var onnxModel = new NeuralGARCH&lt;double&gt;(architecture, "neuralgarch.onnx");
/// </code>
/// </example>
[ModelDomain(ModelDomain.Finance)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.TimeSeriesModel)]
[ModelTask(ModelTask.Forecasting)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Generalized Autoregressive Conditional Heteroskedasticity", "https://doi.org/10.1016/0304-4076(86)90063-1", Year = 1986, Authors = "Tim Bollerslev")]
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features,
    Direction = TensorLayoutDirection.Input, BatchOptional = true)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features,
    Direction = TensorLayoutDirection.Output, BatchOptional = true)]
public partial class NeuralGARCH<T> : FinancialModelBase<T>, IVolatilityModel<T>
{
    #region Native Mode Fields

    private ILayer<T>? _outputLayer;

    // True when the default layers (the GARCH(1,1) coefficient head) are in use; custom layers keep their own output.
    private bool _usesGarchHead;

    #endregion

    #region Shared Fields

    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _optimizer;
    private readonly ILossFunction<T> _lossFunction;
    /// <summary>
    /// The optimizer <see cref="FinancialModelBase{T}.Train"/> drives the parameter update with.
    /// </summary>
    /// <remarks>
    /// The constructor accepts an optimizer and stored it in <c>_optimizer</c>, but
    /// <see cref="FinancialModelBase{T}.Train"/> passes <c>TrainingOptimizer</c> to
    /// <c>TrainWithTape</c> and the base implementation of that property returns null, so
    /// without this override the caller-supplied optimizer was dropped on the floor and every
    /// step ran on a freshly allocated default Adam instead. Measured before the override: a
    /// configured rate of 1e-5, 1e-4, 1e-3, 0.05 and 1.0 all produced the same 1e-3 update.
    /// </remarks>
    protected internal override IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? TrainingOptimizer => _optimizer;
    private readonly NeuralGARCHOptions<T> _options;

    private readonly int _numAssets;
    private readonly int _lookbackWindow;
    private readonly int _hiddenSize;
    private readonly int _numLayers;
    private readonly double _dropoutRate;

    #endregion

    #region Constructors

    /// <summary>
    /// Creates a NeuralGARCH model using a pretrained ONNX model.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> Use this when you already have a trained ONNX file
    /// and only need fast volatility predictions.</para>
    /// </remarks>
    public NeuralGARCH(
        NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath,
        NeuralGARCHOptions<T>? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(
            architecture,
            onnxModelPath,
            options?.LookbackWindow ?? 60,
            options?.ForecastHorizon ?? 1,
            options?.NumAssets ?? 1)
    {
        _options = options ?? new NeuralGARCHOptions<T>();
        Options = _options;
        _options.Validate();

        _numAssets = _options.NumAssets;
        _lookbackWindow = _options.LookbackWindow;
        _hiddenSize = _options.HiddenSize;
        _numLayers = _options.NumLayers;
        _dropoutRate = _options.DropoutRate;

        _lossFunction = lossFunction ?? new MeanSquaredErrorLoss<T>();
        _optimizer = optimizer ?? new AdamOptimizer<T, Tensor<T>, Tensor<T>>(this);

        InitializeLayers();
    }

    /// <summary>
    /// Creates a NeuralGARCH model in native mode for training.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> Use this when you want to train volatility forecasting
    /// on your own returns data.</para>
    /// </remarks>
    public NeuralGARCH(
        NeuralNetworkArchitecture<T> architecture,
        NeuralGARCHOptions<T>? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(
            architecture,
            options?.LookbackWindow ?? 60,
            options?.ForecastHorizon ?? 1,
            options?.NumAssets ?? 1,
            lossFunction)
    {
        _options = options ?? new NeuralGARCHOptions<T>();
        Options = _options;
        _options.Validate();

        _numAssets = _options.NumAssets;
        _lookbackWindow = _options.LookbackWindow;
        _hiddenSize = _options.HiddenSize;
        _numLayers = _options.NumLayers;
        _dropoutRate = _options.DropoutRate;

        _lossFunction = lossFunction ?? new MeanSquaredErrorLoss<T>();
        _optimizer = optimizer ?? new AdamOptimizer<T, Tensor<T>, Tensor<T>>(this);

        InitializeLayers();
    }

    #endregion

    #region Initialization

    /// <summary>
    /// Initializes the NeuralGARCH layers.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> If you provide custom layers, those are used.
    /// Otherwise, a default multi-layer perceptron is created for volatility prediction.</para>
    /// </remarks>
    protected override void InitializeLayers()
    {
        if (Architecture.Layers is not null && Architecture.Layers.Count > 0)
        {
            Layers.AddRange(Architecture.Layers);
            ValidateCustomLayersWithOwnershipRollback(Layers);
        }
        else if (UseNativeMode)
        {
            _usesGarchHead = true;
            Layers.AddRange(LayerHelper<T>.CreateDefaultNeuralGARCHLayers(
                Architecture,
                _lookbackWindow,
                _numAssets,
                _hiddenSize,
                _numLayers,
                _dropoutRate));
        }

        _outputLayer = Layers.LastOrDefault();
    }

    /// <summary>
    /// Validates custom layers for the NeuralGARCH model.
    /// </summary>
    /// <param name="layers">Custom layer list.</param>
    /// <remarks>
    /// <para><b>For Beginners:</b> This ensures your custom architecture has at least
    /// one layer to produce a volatility output.</para>
    /// </remarks>
    protected override void ValidateCustomLayers(List<ILayer<T>> layers)
    {
        base.ValidateCustomLayers(layers);
        if (layers.Count < 1)
            throw new ArgumentException("NeuralGARCH requires at least one layer.");
    }

    #endregion

    #region NeuralNetworkBase Overrides

    /// <summary>
    /// Runs a forward pass through the network.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> This is how the model turns input returns into
    /// predicted volatility.</para>
    /// </remarks>
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        if (!_usesGarchHead)
        {
            var current = input;
            foreach (var layer in Layers)
            {
                current = layer.Forward(current);
            }
            return current;
        }

        // One-step-ahead volatility sigma_{T+1} per batch row and asset: [batch, assets].
        var path = VolatilityPath(input, 1);
        return Engine.Reshape(path, new[] { path.Shape[0], _numAssets });
    }

    /// <summary>
    /// The GARCH(1,1) volatility path sigma_{T+1..T+horizon} for each window: [batch, horizon, assets].
    /// </summary>
    /// <remarks>
    /// <para>
    /// The layers read the whole flattened window and emit three values per asset, mapped to the coefficients
    /// p = sigmoid(u_p) (persistence, below 1), alpha = p sigmoid(u_a), beta = p (1 - sigmoid(u_a)), and
    /// omega = softplus(u_w) v (1 - p), where v is the window's mean squared return, so the unconditional variance
    /// omega / (1 - alpha - beta) = softplus(u_w) v is on the scale of the data. The variance then follows the
    /// recursion sigma^2_t = omega + alpha eps^2_{t-1} + beta sigma^2_{t-1} from sigma^2 = v through the window,
    /// and beyond it E[eps^2] = sigma^2, so sigma^2_{T+k} = omega + (alpha + beta) sigma^2_{T+k-1}, which reverts
    /// toward the unconditional variance (Bollerslev 1986; Yin and Barucca 2022).
    /// </para>
    /// <para>
    /// The default layers used to run per time step and the forecast read the output for the OLDEST return,
    /// tiled over the horizon: a shock on the latest return did not move the forecast (#2999).
    /// </para>
    /// </remarks>
    private Tensor<T> VolatilityPath(Tensor<T> input, int horizon)
    {
        var x = input.Rank == 2 ? Engine.Reshape(input, new[] { 1, input.Shape[0], input.Shape[1] }) : input;
        if (!x.IsContiguous) x = x.Contiguous();
        int batch = x.Shape[0];
        int steps = x.Shape[1];

        var current = Engine.Reshape(x, new[] { batch, steps * _numAssets });
        foreach (var layer in Layers)
        {
            current = layer.Forward(current);
        }

        var raw = Engine.Reshape(current, new[] { batch, 3, _numAssets });
        var persistence = Engine.Sigmoid(Engine.TensorSliceAxis(raw, 1, 1));
        var archShare = Engine.Sigmoid(Engine.TensorSliceAxis(raw, 1, 2));
        var alpha = Engine.TensorMultiply(persistence, archShare);
        var beta = Engine.TensorSubtract(persistence, alpha);

        var squared = Engine.TensorMultiply(x, x);                                        // [batch, steps, assets]
        var meanSquare = Engine.TensorAddScalar(
            Engine.ReduceMean(squared, new[] { 1 }, false), NumOps.FromDouble(1e-12));    // [batch, assets]
        var omega = Engine.TensorMultiply(
            Engine.TensorMultiply(Engine.Softplus(Engine.TensorSliceAxis(raw, 1, 0)), meanSquare),
            Engine.TensorSubtractScalar(Engine.TensorNegate(persistence), NumOps.FromDouble(-1.0)));

        var variance = meanSquare;
        for (int t = 0; t < steps; t++)
        {
            var shock = Engine.TensorSliceAxis(squared, 1, t);
            variance = Engine.TensorAdd(omega,
                Engine.TensorAdd(Engine.TensorMultiply(alpha, shock), Engine.TensorMultiply(beta, variance)));
        }

        var path = new Tensor<T>[Math.Max(1, horizon)];
        path[0] = Engine.TensorSqrt(variance);
        for (int k = 1; k < path.Length; k++)
        {
            variance = Engine.TensorAdd(omega, Engine.TensorMultiply(persistence, variance));
            path[k] = Engine.TensorSqrt(variance);
        }

        return Engine.TensorStack(path, 1);
    }

    /// <summary>
    /// Forecasts volatility using native layers.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> This routes the input through the network to get a forecast.</para>
    /// </remarks>
    /// <remarks>
    /// <para>
    /// Runs the layer stack directly rather than through <c>Predict</c>. <c>Predict</c> wraps its
    /// forward in a <c>NoGradScope</c>, and training reaches this method through
    /// <c>ForwardNativeForTraining</c> -> <c>Forecast</c>, so routing through it detached the tape
    /// and every dense weight in the stack received a zero gradient. The caller has already run
    /// <see cref="ValidateInputShape"/>, which is the only other thing <c>Predict</c> added here.
    /// </para>
    /// </remarks>
    protected override Tensor<T> ForecastNative(Tensor<T> input, double[]? quantiles)
    {
        return PredictCore(input);
    }

    /// <summary>
    /// Validates input shape for the volatility model.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> Ensures the data has the expected sequence length and asset count.</para>
    /// </remarks>
    protected override void ValidateInputShape(Tensor<T> input)
    {
        if (input.Rank != 2 && input.Rank != 3)
            throw new ArgumentException("Input must be 2D [sequence, assets] or 3D [batch, sequence, assets].", nameof(input));

        int sequenceLength = input.Rank == 3 ? input.Shape[1] : input.Shape[0];
        int assetCount = input.Rank == 3 ? input.Shape[2] : input.Shape[1];

        if (sequenceLength != _lookbackWindow)
            throw new ArgumentException($"Sequence length {sequenceLength} does not match expected {_lookbackWindow}.", nameof(input));
        if (assetCount != _numAssets)
            throw new ArgumentException($"Asset count {assetCount} does not match expected {_numAssets}.", nameof(input));
    }

    /// <summary>
    /// Core training logic for NeuralGARCH.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> This computes gradients and updates weights
    /// so the model gets better at predicting volatility.</para>
    /// </remarks>
    protected override void TrainCore(Tensor<T> input, Tensor<T> target, Tensor<T> output)
    {
        SetTrainingMode(true);
        try
        {
            TrainWithTape(input, target, _optimizer);
        }
        finally
        {
            SetTrainingMode(false);
        }
    }

    // UpdateParameters re-sliced the flat vector across Layers by hand -- the base walks
    // exactly the same enumeration, so this said nothing the base does not already say.
    /// <summary>
    /// Returns metadata describing the model.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> Metadata helps track configuration like lookback
    /// size and number of assets.</para>
    /// </remarks>
    public override ModelMetadata<T> GetModelMetadata()
    {
        return new ModelMetadata<T>
        {
            AdditionalInfo = new Dictionary<string, object>
            {
                { "ModelType", "NeuralGARCH" },
                { "NumAssets", _numAssets },
                { "LookbackWindow", _lookbackWindow },
                { "ForecastHorizon", PredictionHorizon }
            }
        };
    }

    #endregion

    #region IVolatilityModel Implementation

    /// <summary>
    /// Forecasts future volatility.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> This produces the volatility estimate for the next
    /// few steps based on recent returns.</para>
    /// </remarks>
    public Tensor<T> ForecastVolatility(Tensor<T> historicalReturns, int horizon)
    {
        if (historicalReturns is null) throw new ArgumentNullException(nameof(historicalReturns));
        if (horizon < 1) throw new ArgumentOutOfRangeException(nameof(horizon), horizon, "Horizon must be at least 1.");
        if (!_usesGarchHead)
        {
            return EnsureHorizonShape(Forecast(historicalReturns), horizon);
        }

        // [horizon, assets] for one window (the documented shape), [batch, horizon, assets] for a batch.
        ValidateInputShape(historicalReturns);
        var path = InInferenceMode(() => VolatilityPath(historicalReturns, horizon));
        return path.Shape[0] == 1 ? Engine.Reshape(path, new[] { horizon, _numAssets }) : path;
    }

    /// <summary>
    /// Estimates the current volatility from recent returns.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> This is a quick "right now" volatility estimate.</para>
    /// </remarks>
    public Tensor<T> EstimateCurrentVolatility(Tensor<T> recentReturns)
    {
        return CalculateRealizedVolatility(recentReturns);
    }

    /// <summary>
    /// Computes the correlation matrix.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> Correlation tells you which assets move together.</para>
    /// </remarks>
    public Tensor<T> ComputeCorrelationMatrix(Tensor<T> returns)
    {
        return VolatilityStatistics<T>.Correlation(returns);
    }

    /// <summary>
    /// Computes the covariance matrix.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> Covariance measures how assets vary together in size.</para>
    /// </remarks>
    public Tensor<T> ComputeCovarianceMatrix(Tensor<T> returns)
    {
        return VolatilityStatistics<T>.Covariance(returns);
    }

    /// <summary>Column <paramref name="index"/> of a [samples, assets] matrix, as a contiguous rank-1 tensor.</summary>
    private static Tensor<T> Column(IEngine engine, Tensor<T> matrix, int index, int samples)
        => engine.Reshape(engine.TensorSlice(matrix, new[] { 0, index }, new[] { samples, 1 }).Contiguous(), new[] { samples });

    /// <summary>
    /// Calculates realized volatility from high-frequency returns.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> This is the square root of the average squared returns.</para>
    /// </remarks>
    public Tensor<T> CalculateRealizedVolatility(Tensor<T> highFrequencyReturns)
    {
        return VolatilityStatistics<T>.RealizedVolatility(highFrequencyReturns);
    }

    /// <summary>
    /// Gets volatility-specific metrics.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> Returns a small report card for the volatility model.</para>
    /// </remarks>
    public Dictionary<string, T> GetVolatilityMetrics()
    {
        // Build base metrics directly to avoid infinite recursion with GetFinancialMetrics
        var metrics = new Dictionary<string, T>
        {
            ["NumAssets"] = NumOps.FromDouble(_numAssets),
            ["LookbackWindow"] = NumOps.FromDouble(_lookbackWindow),
            ["ForecastHorizon"] = NumOps.FromDouble(PredictionHorizon),
            ["HiddenSize"] = NumOps.FromDouble(_hiddenSize),
            ["NumLayers"] = NumOps.FromDouble(_numLayers),
            ["ParameterCount"] = NumOps.FromDouble(ParameterCount)
        };

        return metrics;
    }

    /// <summary>
    /// Gets overall financial metrics for the model.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> This forwards to the volatility-specific metrics.</para>
    /// </remarks>
    public override Dictionary<string, T> GetFinancialMetrics() => GetVolatilityMetrics();

    #endregion

    #region Helper Methods

    /// <summary>
    /// Ensures the forecast tensor has the requested horizon.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> If the model predicts only one step, we repeat it
    /// to cover the requested horizon.</para>
    /// </remarks>
    private Tensor<T> EnsureHorizonShape(Tensor<T> forecast, int horizon)
    {
        return VolatilityStatistics<T>.TileToHorizon(forecast, horizon, _numAssets);
    }

    #endregion
}
