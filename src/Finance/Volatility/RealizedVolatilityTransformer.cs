using AiDotNet.LearningRateSchedulers;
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
/// Realized Volatility Transformer for attention-based volatility forecasting.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// This model applies transformer attention to recent returns to forecast volatility.
/// </para>
/// <para>
/// <b>For Beginners:</b> Transformers learn which past time points matter most.
/// This helps the model focus on recent shocks or patterns when predicting volatility.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a Realized Volatility Transformer for attention-based forecasting
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.OneDimensional,
///     taskType: NeuralNetworkTaskType.Regression,
///     inputSize: 1, outputSize: 1); // one asset in, that asset's volatility out
/// var model = new RealizedVolatilityTransformer&lt;double&gt;(architecture);
///
/// // Input [batch, 90, 1] (LookbackWindow returns); Predict and Forecast return [batch, 5, 1]
/// // (ForecastHorizon volatilities), and Train takes [batch, 5, 1] targets.
///
/// // Or load a pre-trained ONNX model for realized volatility prediction
/// var onnxModel = new RealizedVolatilityTransformer&lt;double&gt;(architecture, "realizedvol.onnx");
/// </code>
/// </example>
[ModelDomain(ModelDomain.Finance)]
[ModelCategory(ModelCategory.Transformer)]
[ModelCategory(ModelCategory.TimeSeriesModel)]
[ModelTask(ModelTask.Forecasting)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Attention Is All You Need", "https://arxiv.org/abs/1706.03762", Year = 2017, Authors = "Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N. Gomez, Lukasz Kaiser, Illia Polosukhin")]
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features,
    Direction = TensorLayoutDirection.Input, BatchOptional = true)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features,
    Direction = TensorLayoutDirection.Output, BatchOptional = true)]
[PaperOptimizer(OptimizerKind.Adam, Beta1 = 0.9, Beta2 = 0.98, Epsilon = 1e-9,
                Schedule = LearningRateSchedulerType.Noam, WarmupSteps = 4000,
                Source = "Vaswani et al. 2017, Sec. 5.3 (Optimizer): Adam with beta1 0.9, beta2 0.98, eps 1e-9 and the Eq. 3 schedule -- linear warmup over 4000 steps then inverse-square-root decay. No constant learning rate is declared because the paper states none; the rate is the schedule, and its peak is a function of the model dimension.")]
public partial class RealizedVolatilityTransformer<T> : FinancialModelBase<T>, IVolatilityModel<T>
{
    #region Native Mode Fields

    private ILayer<T>? _outputLayer;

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
    private readonly RealizedVolatilityTransformerOptions<T> _options;

    private readonly int _numAssets;
    private readonly int _lookbackWindow;
    private readonly int _hiddenSize;
    private readonly int _numHeads;
    private readonly int _numLayers;
    private readonly double _dropoutRate;

    #endregion

    #region Constructors

    /// <summary>
    /// Creates a RealizedVolatilityTransformer using a pretrained ONNX model.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> Use this when you want fast inference from an ONNX file.</para>
    /// </remarks>
    public RealizedVolatilityTransformer(
        NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath,
        RealizedVolatilityTransformerOptions<T>? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(
            architecture,
            onnxModelPath,
            options?.LookbackWindow ?? 90,
            options?.ForecastHorizon ?? 5,
            options?.NumAssets ?? 1)
    {
        _options = options ?? new RealizedVolatilityTransformerOptions<T>();
        Options = _options;
        _options.Validate();

        _numAssets = _options.NumAssets;
        _lookbackWindow = _options.LookbackWindow;
        _hiddenSize = _options.HiddenSize;
        _numHeads = _options.NumHeads;
        _numLayers = _options.NumLayers;
        _dropoutRate = _options.DropoutRate;

        _lossFunction = lossFunction ?? new MeanSquaredErrorLoss<T>();
        _optimizer = optimizer
            ?? PaperOptimizerFactory.CreateFor<T, Tensor<T>, Tensor<T>>(this)
            ?? new AdamOptimizer<T, Tensor<T>, Tensor<T>>(
            this,
            new AdamOptimizerOptions<T, Tensor<T>, Tensor<T>>
            {
                InitialLearningRate = _options.LearningRate,
                UseAMSGrad = false,
            });

        InitializeLayers();
    }

    /// <summary>
    /// Creates a RealizedVolatilityTransformer in native mode for training.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> Use this when you want to train the model on your own data.</para>
    /// </remarks>
    public RealizedVolatilityTransformer(
        NeuralNetworkArchitecture<T> architecture,
        RealizedVolatilityTransformerOptions<T>? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(
            architecture,
            options?.LookbackWindow ?? 90,
            options?.ForecastHorizon ?? 5,
            options?.NumAssets ?? 1,
            lossFunction)
    {
        _options = options ?? new RealizedVolatilityTransformerOptions<T>();
        Options = _options;
        _options.Validate();

        _numAssets = _options.NumAssets;
        _lookbackWindow = _options.LookbackWindow;
        _hiddenSize = _options.HiddenSize;
        _numHeads = _options.NumHeads;
        _numLayers = _options.NumLayers;
        _dropoutRate = _options.DropoutRate;

        _lossFunction = lossFunction ?? new MeanSquaredErrorLoss<T>();
        _optimizer = optimizer
            ?? PaperOptimizerFactory.CreateFor<T, Tensor<T>, Tensor<T>>(this)
            ?? new AdamOptimizer<T, Tensor<T>, Tensor<T>>(
            this,
            new AdamOptimizerOptions<T, Tensor<T>, Tensor<T>>
            {
                InitialLearningRate = _options.LearningRate,
                UseAMSGrad = false,
            });

        InitializeLayers();
    }

    #endregion

    #region Initialization

    /// <summary>
    /// Initializes transformer layers for volatility forecasting.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> If no custom layers are supplied, the model creates
    /// a default transformer stack with attention blocks.</para>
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
            Layers.AddRange(LayerHelper<T>.CreateDefaultRealizedVolatilityTransformerLayers(
                _lookbackWindow,
                _numAssets,
                _hiddenSize,
                _numHeads,
                _numLayers,
                _dropoutRate,
                PredictionHorizon));
        }

        _outputLayer = Layers.LastOrDefault();
    }

    /// <summary>
    /// Validates custom layers for the transformer.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> This ensures the architecture has at least one layer.</para>
    /// </remarks>
    protected override void ValidateCustomLayers(List<ILayer<T>> layers)
    {
        base.ValidateCustomLayers(layers);
        if (layers.Count < 1)
            throw new ArgumentException("RealizedVolatilityTransformer requires at least one layer.");
    }

    #endregion

    #region NeuralNetworkBase Overrides

    /// <summary>
    /// Runs a forward pass through the network.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> This turns historical returns into a volatility forecast.</para>
    /// <para>
    /// The encoder runs over the [batch, lookback, assets] window; its output is averaged over time into one
    /// [batch, hidden] summary per window, and the last layer, the horizon head, maps that to the next
    /// <see cref="FinancialModelBase{T}.PredictionHorizon"/> volatilities of every asset: [batch, horizon, assets]
    /// ([horizon, assets] for an unbatched [lookback, assets] window).
    /// </para>
    /// </remarks>
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        bool unbatched = input.Rank == 2;
        var current = unbatched ? Engine.Reshape(input, new[] { 1, input.Shape[0], input.Shape[1] }) : input;
        int batch = current.Shape[0];

        for (int i = 0; i < Layers.Count - 1; i++)
        {
            current = Layers[i].Forward(current);
        }

        // Pool the encoder sequence over time: [batch, lookback, hidden] -> [batch, hidden].
        if (current.Rank == 3)
            current = Engine.ReduceMean(current, new[] { 1 }, keepDims: false);

        current = Layers[Layers.Count - 1].Forward(current);

        int horizon = PredictionHorizon;
        if (current.Length != batch * horizon * _numAssets)
        {
            throw new InvalidOperationException(
                $"RealizedVolatilityTransformer's head produced {current.Length} values for {batch} window(s); it must " +
                $"produce ForecastHorizon x NumAssets = {horizon} x {_numAssets} per window.");
        }

        var forecast = Engine.Reshape(current, new[] { batch, horizon, _numAssets });
        return unbatched ? Engine.Reshape(forecast, new[] { horizon, _numAssets }) : forecast;
    }

    /// <summary>
    /// Forecasts volatility using native transformer layers.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> This calls the transformer to produce volatility predictions.</para>
    /// </remarks>
    /// <remarks>
    /// <para>
    /// Runs the layer stack directly rather than through <c>Predict</c>. <c>Predict</c> wraps its
    /// forward in a <c>NoGradScope</c>, and training reaches this method through
    /// <c>ForwardNativeForTraining</c> -> <c>Forecast</c>, so routing through it detached the tape
    /// and every trainable weight in the stack received a zero gradient. The caller has already run
    /// <see cref="ValidateInputShape"/>, which is the only other thing <c>Predict</c> added here.
    /// </para>
    /// </remarks>
    protected override Tensor<T> ForecastNative(Tensor<T> input, double[]? quantiles)
    {
        return PredictCore(input);
    }

    /// <summary>
    /// Validates input shape for the transformer.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> Ensures the returns tensor matches the expected size.</para>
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
    /// Core training logic for the transformer.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> This updates model weights based on prediction error.</para>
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
    /// <para><b>For Beginners:</b> Metadata records configuration like lookback and heads.</para>
    /// </remarks>
    public override ModelMetadata<T> GetModelMetadata()
    {
        return new ModelMetadata<T>
        {
            AdditionalInfo = new Dictionary<string, object>
            {
                { "ModelType", "RealizedVolatilityTransformer" },
                { "NumAssets", _numAssets },
                { "LookbackWindow", _lookbackWindow },
                { "ForecastHorizon", PredictionHorizon },
                { "NumHeads", _numHeads },
                { "NumLayers", _numLayers }
            }
        };
    }

    #endregion

    #region IVolatilityModel Implementation

    /// <summary>
    /// Forecasts future volatility.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> Produces the volatility estimate for the next horizon steps.</para>
    /// </remarks>
    public Tensor<T> ForecastVolatility(Tensor<T> historicalReturns, int horizon)
    {
        var forecast = Forecast(historicalReturns);
        return EnsureHorizonShape(forecast, horizon);
    }

    /// <summary>
    /// Estimates the current volatility from recent returns.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> This is a quick estimate based on the latest data.</para>
    /// </remarks>
    public Tensor<T> EstimateCurrentVolatility(Tensor<T> recentReturns)
    {
        return CalculateRealizedVolatility(recentReturns);
    }

    /// <summary>
    /// Computes the correlation matrix.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> Correlation shows which assets move together.</para>
    /// </remarks>
    public Tensor<T> ComputeCorrelationMatrix(Tensor<T> returns)
    {
        return VolatilityStatistics<T>.Correlation(returns);
    }

    /// <summary>
    /// Computes the covariance matrix.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> Covariance measures how returns move together in size.</para>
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
    /// <para><b>For Beginners:</b> This is the square root of average squared returns.</para>
    /// </remarks>
    public Tensor<T> CalculateRealizedVolatility(Tensor<T> highFrequencyReturns)
    {
        return VolatilityStatistics<T>.RealizedVolatility(highFrequencyReturns);
    }

    /// <summary>
    /// Gets volatility-specific metrics.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> Returns a summary of settings and current status.</para>
    /// </remarks>
    [ThreadStatic]
    private static bool _inGetVolatilityMetrics;

    /// <inheritdoc />
    public Dictionary<string, T> GetVolatilityMetrics()
    {
        // Guard against infinite recursion - return empty metrics if already in this method
        if (_inGetVolatilityMetrics)
        {
            return new Dictionary<string, T>();
        }

        try
        {
            _inGetVolatilityMetrics = true;

            // Build base metrics directly to avoid infinite recursion with GetFinancialMetrics
            var metrics = new Dictionary<string, T>
            {
                ["NumAssets"] = NumOps.FromDouble(_numAssets),
                ["LookbackWindow"] = NumOps.FromDouble(_lookbackWindow),
                ["ForecastHorizon"] = NumOps.FromDouble(PredictionHorizon),
                ["HiddenSize"] = NumOps.FromDouble(_hiddenSize),
                ["NumHeads"] = NumOps.FromDouble(_numHeads),
                ["NumLayers"] = NumOps.FromDouble(_numLayers),
                ["ParameterCount"] = NumOps.FromDouble(ParameterCount)
            };

            return metrics;
        }
        finally
        {
            _inGetVolatilityMetrics = false;
        }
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
    /// <para><b>For Beginners:</b> The model forecasts <see cref="FinancialModelBase{T}.PredictionHorizon"/> steps.
    /// A shorter horizon takes the first steps of the first window's path; a longer one holds the last forecast step.</para>
    /// </remarks>
    private Tensor<T> EnsureHorizonShape(Tensor<T> forecast, int horizon)
    {
        var path = forecast.Rank == 3
            ? Engine.Reshape(Engine.TensorNarrow(forecast, 0, 0, 1).Contiguous(), new[] { forecast.Shape[1], forecast.Shape[2] })
            : forecast;
        if (horizon < 1 || path.Rank != 2 || path.Shape[1] != _numAssets)
            return VolatilityStatistics<T>.TileToHorizon(forecast, horizon, _numAssets);

        int steps = path.Shape[0];
        if (horizon <= steps)
            return horizon == steps ? path : Engine.TensorNarrow(path, 0, 0, horizon).Contiguous();

        var last = Engine.TensorNarrow(path, 0, steps - 1, 1).Contiguous();
        var held = Engine.TensorTile(last, new[] { horizon - steps, 1 });
        return Engine.TensorConcatenate(new[] { path, held }, 0);
    }

    #endregion
}
