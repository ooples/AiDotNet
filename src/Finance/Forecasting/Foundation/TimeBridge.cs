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
using AiDotNet.TimeSeries;
using AiDotNet.Validation;
using Microsoft.ML.OnnxRuntime;
using OnnxTensors = Microsoft.ML.OnnxRuntime.Tensors;

using AiDotNet.Finance.Base;
namespace AiDotNet.Finance.Forecasting.Foundation;

/// <summary>
/// TimeBridge — Non-Stationarity Matters for Time Series Foundation Models.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// TimeBridge cuts every variable into patches and handles non-stationarity differently in its two kinds of attention.
/// Integrated Attention relates the patches of one variable; its queries and keys have their moving average taken out,
/// so a shared drift is not mistaken for a real dependency. Patch sampling then condenses the patches, and Cointegrated
/// Attention relates the variables with that drift left in, because it carries their long-term relation.
/// </para>
/// <para><b>For Beginners:</b> Two prices that both rise for years look related even when they are not. TimeBridge
/// ignores such drift when it studies short-term moves within one series, and uses it when it looks for series that
/// move together in the long run.</para>
/// <para>
/// <b>Reference:</b> "TimeBridge: Non-Stationarity Matters for Long-term Time Series Forecasting", 2024.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a TimeBridge model addressing non-stationarity in foundation models
/// // Preserves and restores trend/level shift information lost during normalization
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.OneDimensional,
///     taskType: NeuralNetworkTaskType.Regression,
///     inputHeight: 512, inputWidth: 1, inputDepth: 1, outputSize: 24);
///
/// // Training mode with bridge mechanism for non-stationary information
/// var model = new TimeBridge&lt;double&gt;(architecture);
///
/// // ONNX inference mode with pre-trained model
/// var onnxModel = new TimeBridge&lt;double&gt;(architecture, "timebridge.onnx");
/// </code>
/// </example>
[ModelDomain(ModelDomain.Finance)]
[ModelDomain(ModelDomain.TimeSeries)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.Transformer)]
[ModelCategory(ModelCategory.FoundationModel)]
[ModelTask(ModelTask.Forecasting)]
[ModelComplexity(ModelComplexity.High)]
[ResearchPaper("TimeBridge: Non-Stationarity Matters for Long-term Time Series Forecasting", "https://arxiv.org/abs/2410.04442", Year = 2024, Authors = "Peiyuan Liu, Beiliang Wu, Yifan Hu, Naiqi Li, Tao Dai, Jigang Bao, Shu-tao Xia")]
    [ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[PaperOptimizer(OptimizerKind.Adam, SearchedValues = [1e-3, 1e-4, 5e-4],
                Provenance = RecipeProvenance.Searched,
                Source = "Liu et al. 2024, Sec. 4: the Adam optimizer with a learning rate selected "
                        + "from {1e-3, 1e-4, 5e-4}. No single rate is declared because the paper states "
                        + "a search space rather than a value; the candidates are recorded instead.")]
public partial class TimeBridge<T> : TimeSeriesFoundationModelBase<T>
{
    #region Fields

    private readonly bool _useNativeMode;

    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _optimizer;
    private readonly ILossFunction<T> _lossFunction;
    private readonly TimeBridgeOptions<T> _options;

    private int _contextLength;
    private int _forecastHorizon;
    private int _numFeatures = 1;
    private int _patchLength;
    private int _hiddenDimension;
    private int _integratedLayers;
    private int _patchSamplingLayers;
    private int _cointegratedLayers;
    private int _numHeads;
    private int _intermediateSize;
    private double _dropout;
    private double _attentionDropout;
    private int _sampledPatches;
    private bool _useStationarityGating;

    // The moving average that Integrated Attention takes out of its queries and keys (stable_len in the official code).
    private const int StableLength = 6;

    #endregion

    #region Properties

    /// <inheritdoc/>
    public override int SequenceLength => _contextLength;
    /// <inheritdoc/>
    public override int PredictionHorizon => _forecastHorizon;
    /// <inheritdoc/>
    public override int NumFeatures => _numFeatures;
    /// <inheritdoc/>
    public override int PatchSize => _patchLength;
    /// <inheritdoc/>
    public override int Stride => _patchLength;
    /// <inheritdoc/>
    public override bool IsChannelIndependent => _numFeatures == 1 || _cointegratedLayers == 0;
    /// <inheritdoc/>
    public override bool UseNativeMode => _useNativeMode;
    /// <inheritdoc/>
    public override int MaxContextLength => _contextLength;
    /// <inheritdoc/>
    public override int MaxPredictionHorizon => _forecastHorizon;

    #endregion

    #region Constructors

    /// <summary>
    /// Creates a TimeBridge model using a pretrained ONNX model.
    /// </summary>
    public TimeBridge(
        NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath,
        TimeBridgeOptions<T>? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture, lossFunction ?? CreateDefaultLoss(options), 1.0)
    {
        if (string.IsNullOrWhiteSpace(onnxModelPath))
            throw new ArgumentException("ONNX model path cannot be null or empty.", nameof(onnxModelPath));
        if (!File.Exists(onnxModelPath))
            throw new FileNotFoundException($"ONNX model not found: {onnxModelPath}");

        options ??= new TimeBridgeOptions<T>();
        _options = options;
        Options = _options;

        _useNativeMode = false;
        OnnxModelPath = onnxModelPath;
        OnnxSession = new InferenceSession(onnxModelPath);

        _optimizer = optimizer ?? CreateDefaultOptimizer(options);
        _lossFunction = LossFunction;

        CopyOptionsToFields(options);
    }

    /// <summary>
    /// Creates a TimeBridge model in native mode for training or fine-tuning.
    /// </summary>
    public TimeBridge(
        NeuralNetworkArchitecture<T> architecture,
        TimeBridgeOptions<T>? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture, lossFunction ?? CreateDefaultLoss(options), 1.0)
    {
        options ??= new TimeBridgeOptions<T>();
        _options = options;
        Options = _options;

        _useNativeMode = true;
        OnnxSession = null;
        OnnxModelPath = null;

        _optimizer = optimizer ?? CreateDefaultOptimizer(options);
        _lossFunction = LossFunction;

        CopyOptionsToFields(options);
        InitializeLayers();
    }

    // The published loss. A loss given to the constructor takes its place entirely.
    private static ILossFunction<T> CreateDefaultLoss(TimeBridgeOptions<T>? options)
    {
        options ??= new TimeBridgeOptions<T>();
        Guard.Positive(options.ForecastHorizon, nameof(options.ForecastHorizon));
        Guard.Positive(options.NumFeatures, nameof(options.NumFeatures));
        Guard.InRange(options.FrequencyLossWeight, 0.0, 1.0, nameof(options.FrequencyLossWeight));
        return new TimeFrequencyLoss<T>(options.ForecastHorizon, options.NumFeatures, options.FrequencyLossWeight);
    }

    private void CopyOptionsToFields(TimeBridgeOptions<T> options)
    {
        Guard.Positive(options.ContextLength, nameof(options.ContextLength));
        Guard.Positive(options.ForecastHorizon, nameof(options.ForecastHorizon));
        Guard.Positive(options.NumFeatures, nameof(options.NumFeatures));
        Guard.Positive(options.PatchLength, nameof(options.PatchLength));
        Guard.Positive(options.HiddenDimension, nameof(options.HiddenDimension));
        Guard.NonNegative(options.IntegratedAttentionLayers, nameof(options.IntegratedAttentionLayers));
        Guard.NonNegative(options.PatchSamplingLayers, nameof(options.PatchSamplingLayers));
        Guard.NonNegative(options.CointegratedAttentionLayers, nameof(options.CointegratedAttentionLayers));
        Guard.InRange(options.FrequencyLossWeight, 0.0, 1.0, nameof(options.FrequencyLossWeight));
        if (!(options.AttentionDropoutRate >= 0 && options.AttentionDropoutRate < 1))
            throw new ArgumentOutOfRangeException(
                nameof(options), options.AttentionDropoutRate, "AttentionDropoutRate must be in [0, 1).");
        Guard.Positive(options.NumHeads, nameof(options.NumHeads));
        Guard.Positive(options.IntermediateSize, nameof(options.IntermediateSize));
        Guard.Positive(options.BridgeDimension, nameof(options.BridgeDimension));
        if (options.ContextLength % options.PatchLength != 0)
            throw new ArgumentException(
                $"ContextLength ({options.ContextLength}) must be a whole number of patches of PatchLength ({options.PatchLength}) steps.", nameof(options));
        if (options.HiddenDimension % options.NumHeads != 0)
            throw new ArgumentException(
                $"HiddenDimension ({options.HiddenDimension}) must be divisible by NumHeads ({options.NumHeads}).", nameof(options));
        _contextLength = options.ContextLength;
        _numFeatures = options.NumFeatures;
        _forecastHorizon = options.ForecastHorizon;
        _patchLength = options.PatchLength;
        _hiddenDimension = options.HiddenDimension;
        _integratedLayers = options.IntegratedAttentionLayers;
        _patchSamplingLayers = options.PatchSamplingLayers;
        _cointegratedLayers = options.CointegratedAttentionLayers;
        _numHeads = options.NumHeads;
        _intermediateSize = options.IntermediateSize;
        _dropout = options.DropoutRate;
        _attentionDropout = options.AttentionDropoutRate;
        _sampledPatches = options.BridgeDimension;
        _useStationarityGating = options.UseStationarityGating;
    }

    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> CreateDefaultOptimizer(
        TimeBridgeOptions<T> options)
    {
        return PaperOptimizerFactory.VerifyHandBuilt(this,
            new AdamOptimizer<T, Tensor<T>, Tensor<T>>(
                this,
                new AdamOptimizerOptions<T, Tensor<T>, Tensor<T>>
                {
                    InitialLearningRate = options.LearningRate,
                    EnableGradientClipping = true,
                    MaxGradientNorm = 1.0
                }));
    }

    #endregion

    #region Initialization

    private int NumPatches => _contextLength / _patchLength;

    // Patches per variable after the patch sampling: all of them when there is none.
    private int FinalPatches => _patchSamplingLayers > 0 ? _sampledPatches : NumPatches;

    /// <inheritdoc/>
    protected override void InitializeLayers()
    {
        if (!_useNativeMode) return;

        // The published layers in their order, handed out part by part.
        var published = LayerHelper<T>.CreateTimeBridgeLayers(
            _forecastHorizon, _hiddenDimension, _integratedLayers, _patchSamplingLayers, _cointegratedLayers,
            _intermediateSize, _sampledPatches, _dropout, _attentionDropout).ToArray();
        var widths = LayerInputWidths();
        int next = 0;
        (int, ILayer<T>)[] Take(int count)
        {
            int first = next;
            next += count;
            return Enumerable.Range(first, count).Select(i => (widths[i], published[i])).ToArray();
        }

        var options = _options;
        var allPatches = new[] { _numFeatures, NumPatches, _hiddenDimension };
        var sampledPatches = new[] { _numFeatures, _sampledPatches, _hiddenDimension };
        var acrossVariables = new[] { FinalPatches, _numFeatures, _hiddenDimension };
        var parts = new ForecastingLayerParts<T>(this, "TimeBridgeOptions");

        parts.Add(nameof(options.PatchEmbeddingFactory), options.PatchEmbeddingFactory,
            new[] { _numFeatures, NumPatches, _patchLength }, allPatches, Take(1));
        if (_dropout > 0) parts.Add(DropoutPart, Take(1));
        if (_attentionDropout > 0) parts.Add(AttentionDropoutPart, Take(1));

        if (_integratedLayers == 0)
            parts.RefuseUnused(nameof(options.IntegratedAttentionFactory), options.IntegratedAttentionFactory,
                $"{nameof(options.IntegratedAttentionLayers)} is 0");
        for (int i = 0; i < _integratedLayers; i++)
            parts.Add(nameof(options.IntegratedAttentionFactory), options.IntegratedAttentionFactory,
                allPatches, allPatches, Take(8));

        if (_patchSamplingLayers == 0)
            parts.RefuseUnused(nameof(options.PatchSamplingFactory), options.PatchSamplingFactory,
                $"{nameof(options.PatchSamplingLayers)} is 0");
        for (int i = 0; i < _patchSamplingLayers; i++)
            parts.Add(nameof(options.PatchSamplingFactory), options.PatchSamplingFactory,
                i == 0 ? allPatches : sampledPatches, sampledPatches, Take(10));

        if (_cointegratedLayers == 0)
            parts.RefuseUnused(nameof(options.CointegratedAttentionFactory), options.CointegratedAttentionFactory,
                $"{nameof(options.CointegratedAttentionLayers)} is 0");
        for (int i = 0; i < _cointegratedLayers; i++)
            parts.Add(nameof(options.CointegratedAttentionFactory), options.CointegratedAttentionFactory,
                acrossVariables, acrossVariables, Take(12));

        parts.Add(nameof(options.ForecastHeadFactory), options.ForecastHeadFactory,
            new[] { _numFeatures, FinalPatches * _hiddenDimension }, new[] { _numFeatures, _forecastHorizon }, Take(1));
        PublishLayerParts(parts);
    }

    // The parts no option replaces. The others are named after their option.
    private const string DropoutPart = "Dropout";
    private const string AttentionDropoutPart = "AttentionDropout";

    /// <summary>The width each published layer reads, in their order.</summary>
    private List<int> LayerInputWidths()
    {
        int h = _hiddenDimension;
        var attention = new[] { h, h, h, h };
        var feedForward = new[] { h, h, _intermediateSize, h };

        var widths = new List<int> { _patchLength };
        if (_dropout > 0) widths.Add(h);
        if (_attentionDropout > 0) widths.Add(h);
        for (int i = 0; i < _integratedLayers; i++) widths.AddRange(attention.Concat(feedForward));
        for (int i = 0; i < _patchSamplingLayers; i++)
            widths.AddRange(new[] { i == 0 ? NumPatches : _sampledPatches, _sampledPatches + 1 }.Concat(attention).Concat(feedForward));
        for (int i = 0; i < _cointegratedLayers; i++) widths.AddRange(attention.Concat(attention).Concat(feedForward));
        widths.Add(FinalPatches * h);
        return widths;
    }

    /// <inheritdoc/>
    protected override void ResolveLazyLayerShapes() => ResolveLayerPartShapes();

    /// <inheritdoc/>
    /// <remarks>TimeBridge's layers form attention blocks with residuals, over the patches and over the variables.</remarks>
    private protected override bool ForwardIsLayerChain => false;

    #endregion

    #region NeuralNetworkBase Overrides

    /// <inheritdoc/>
    public override bool SupportsTraining => _useNativeMode;

    /// <inheritdoc/>
    protected internal override IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? TrainingOptimizer => _optimizer;

    /// <inheritdoc/>
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        return _useNativeMode ? ForwardNative(input) : ForecastOnnx(input);
    }

    // UpdateParameters was an empty override, silently dropping every restore. The base
    // distributes the vector over the declared enumeration.
    /// <inheritdoc/>
    public override ModelMetadata<T> GetModelMetadata()
    {
        return new ModelMetadata<T>
        {
            AdditionalInfo = new Dictionary<string, object>
            {
                { "NetworkType", "TimeBridge" },
                { "ContextLength", _contextLength },
                { "ForecastHorizon", _forecastHorizon },
                { "NumFeatures", _numFeatures },
                { "PatchLength", _patchLength },
                { "HiddenDimension", _hiddenDimension },
                { "IntegratedAttentionLayers", _integratedLayers },
                { "PatchSamplingLayers", _patchSamplingLayers },
                { "CointegratedAttentionLayers", _cointegratedLayers },
                { "NumHeads", _numHeads },
                { "BridgeDimension", _sampledPatches },
                { "UseStationarityGating", _useStationarityGating },
                { "UseNativeMode", _useNativeMode },
                { "ParameterCount", GetParameterCount() }
            },
            ModelDataProvider = () => _useNativeMode ? this.Serialize() : Array.Empty<byte>()
        };
    }

    #endregion

    #region IForecastingModel Implementation

    /// <inheritdoc/>
    protected override Tensor<T> ForecastCore(Tensor<T> historicalData, double[]? quantiles)
    {
        RejectQuantiles(quantiles);
        return _useNativeMode ? ForwardNative(historicalData) : ForecastOnnx(historicalData);
    }

    /// <inheritdoc/>
    public override Tensor<T> AutoregressiveForecast(Tensor<T> input, int steps)
    {
        var predictions = new List<Tensor<T>>();
        var currentInput = _numFeatures > 1 ? AsSeriesBatch(input, _contextLength, _numFeatures) : input;
        int stepsRemaining = steps;

        while (stepsRemaining > 0)
        {
            var prediction = Forecast(currentInput, null);
            predictions.Add(prediction);
            int stepsUsed = Math.Min(_forecastHorizon, stepsRemaining);
            stepsRemaining -= stepsUsed;

            if (stepsRemaining > 0)
                currentInput = ShiftInputWithPredictions(currentInput, prediction, stepsUsed);
        }

        return ConcatenatePredictions(predictions, steps);
    }

    /// <inheritdoc/>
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
    public override Tensor<T> ApplyInstanceNormalization(Tensor<T> input)
        => NormalizePerInstanceFeatureOnTape(
            AsSeriesBatch(input, _contextLength, _numFeatures), _numFeatures, DefaultRevInEpsilon, out _, out _);

    /// <inheritdoc/>
    public override Dictionary<string, T> GetFinancialMetrics()
    {
        T lastLoss = LastLoss is not null ? LastLoss : NumOps.Zero;
        return new Dictionary<string, T>
        {
            ["ContextLength"] = NumOps.FromDouble(_contextLength),
            ["ForecastHorizon"] = NumOps.FromDouble(_forecastHorizon),
            ["PatchLength"] = NumOps.FromDouble(_patchLength),
            ["HiddenDimension"] = NumOps.FromDouble(_hiddenDimension),
            ["BridgeDimension"] = NumOps.FromDouble(_sampledPatches),
            ["LastLoss"] = lastLoss
        };
    }

    #endregion

    #region Forward/Backward Pass

    private Tensor<T> ForwardNative(Tensor<T> input)
    {
        var series = AsSeriesBatch(input, _contextLength, _numFeatures);
        int batch = series.Shape[0];
        var normalized = NormalizePerInstanceFeatureOnTape(series, _numFeatures, DefaultRevInEpsilon, out var mean, out var std);

        var parts = LayerParts;
        int variables = batch * _numFeatures;
        var dropout = _dropout > 0 ? parts.Layers(DropoutPart)[0] : null;
        var attentionDropout = _attentionDropout > 0 ? parts.Layers(AttentionDropoutPart)[0] : null;

        Tensor<T> Drop(Tensor<T> x) => dropout is null ? x : dropout.Forward(x);
        Tensor<T> DropScores(Tensor<T> x) => attentionDropout is null ? x : attentionDropout.Forward(x);

        // Every variable is cut into patches of its own: [batch * features, patches, hidden].
        var hidden = Drop(parts.Run(nameof(TimeBridgeOptions<T>.PatchEmbeddingFactory), 0,
            Engine.Reshape(SeriesToRows(normalized), new[] { variables, NumPatches, _patchLength }),
            new[] { variables, NumPatches, _hiddenDimension }));

        // Integrated Attention, over the patches of each variable (Sec. 3.3).
        var smoothing = _useStationarityGating ? SmoothingMatrix() : null;
        for (int i = 0; i < _integratedLayers; i++)
        {
            const string option = nameof(TimeBridgeOptions<T>.IntegratedAttentionFactory);
            if (parts.IsCustom(option))
            {
                hidden = parts.Run(option, i, hidden, hidden.Shape.ToArray()).Contiguous();
                continue;
            }

            var layers = parts.Layers(option, i);
            var queries = smoothing is null ? hidden : WithoutTrend(hidden, smoothing);
            var attended = Attend(Four(layers, 0), queries, queries, hidden, DropScores);
            hidden = FeedForward(Four(layers, 4), Engine.TensorAdd(hidden, Drop(attended)), Drop);
        }

        // Patch sampling: fewer patches, each attending to all of those before.
        for (int i = 0; i < _patchSamplingLayers; i++)
        {
            const string option = nameof(TimeBridgeOptions<T>.PatchSamplingFactory);
            if (parts.IsCustom(option))
            {
                hidden = parts.Run(option, i, hidden, new[] { variables, _sampledPatches, _hiddenDimension }).Contiguous();
                continue;
            }

            var layers = parts.Layers(option, i);
            var positionsLast = Engine.TensorPermute(hidden, new[] { 0, 2, 1 }).Contiguous();
            var sampled = layers[0].Forward(positionsLast);
            var withMean = Engine.TensorConcatenate(
                new[] { sampled, Engine.ReduceMean(positionsLast, new[] { 2 }, keepDims: true) }, 2);
            sampled = Engine.TensorPermute(
                Engine.TensorAdd(layers[1].Forward(withMean), sampled), new[] { 0, 2, 1 }).Contiguous();
            var condensed = Attend(Four(layers, 2), sampled, hidden, hidden, DropScores);
            hidden = FeedForward(Four(layers, 6), Engine.TensorAdd(condensed, Drop(sampled)), Drop);
        }

        // Cointegrated Attention, over the variables at each patch (Sec. 3.4).
        for (int i = 0; i < _cointegratedLayers; i++)
        {
            const string option = nameof(TimeBridgeOptions<T>.CointegratedAttentionFactory);
            if (parts.IsCustom(option))
            {
                var byPatch = VariablesOfEachPatch(hidden, batch);
                hidden = PatchesOfEachVariable(parts.Run(option, i, byPatch, byPatch.Shape.ToArray()).Contiguous(), batch);
                continue;
            }

            var layers = parts.Layers(option, i);
            var attended = AttendAcrossVariables(Four(layers, 0), Four(layers, 4), hidden, batch, DropScores);
            hidden = FeedForward(Four(layers, 8), Engine.TensorAdd(hidden, Drop(attended)), Drop);
        }

        var rows = parts.Run(nameof(TimeBridgeOptions<T>.ForecastHeadFactory), 0,
            Engine.Reshape(hidden, new[] { variables, FinalPatches * _hiddenDimension }),
            new[] { variables, _forecastHorizon });
        var forecast = DenormalizePerInstanceFeature(RowsToSeries(rows.Contiguous(), _numFeatures), mean, std);
        if (_numFeatures > 1) return forecast;
        return Engine.Reshape(forecast, input.Rank == 1 ? new[] { _forecastHorizon } : new[] { batch, _forecastHorizon });
    }

    private static ILayer<T>[] Four(ILayer<T>[] layers, int first) => layers.Skip(first).Take(4).ToArray();

    // [batch * features, patches, hidden] to one row of variables per patch: [batch * patches, features, hidden].
    private Tensor<T> VariablesOfEachPatch(Tensor<T> hidden, int batch)
    {
        int patches = hidden.Shape[1];
        return Engine.Reshape(
            Engine.TensorPermute(
                Engine.Reshape(hidden, new[] { batch, _numFeatures, patches, _hiddenDimension }), new[] { 0, 2, 1, 3 }).Contiguous(),
            new[] { batch * patches, _numFeatures, _hiddenDimension });
    }

    private Tensor<T> PatchesOfEachVariable(Tensor<T> byPatch, int batch)
    {
        int patches = byPatch.Shape[0] / batch;
        return Engine.Reshape(
            Engine.TensorPermute(
                Engine.Reshape(byPatch, new[] { batch, patches, _numFeatures, _hiddenDimension }), new[] { 0, 2, 1, 3 }).Contiguous(),
            new[] { batch * _numFeatures, patches, _hiddenDimension });
    }

    private Tensor<T> Attend(
        ILayer<T>[] projections, Tensor<T> queries, Tensor<T> keys, Tensor<T> values, Func<Tensor<T>, Tensor<T>> drop)
        => ProjectedAttention<T>.Attend(projections, queries, keys, values, _numHeads, drop);

    /// <summary>The post-norm feed-forward half of every block: a norm, two dense layers and a second norm.</summary>
    private Tensor<T> FeedForward(ILayer<T>[] layers, Tensor<T> x, Func<Tensor<T>, Tensor<T>> drop)
    {
        var normalized = layers[0].Forward(x);
        var output = drop(layers[2].Forward(drop(layers[1].Forward(normalized))));
        return layers[3].Forward(Engine.TensorAdd(normalized, output));
    }

    /// <summary>
    /// Attention over the variables of one patch. As in the official code, the variables fill a square grid (padded with
    /// zeros) and attend along its rows, then along its columns, so the cost stays low with many of them.
    /// </summary>
    private Tensor<T> AttendAcrossVariables(
        ILayer<T>[] alongRows, ILayer<T>[] alongColumns, Tensor<T> hidden, int batch, Func<Tensor<T>, Tensor<T>> drop)
    {
        int patches = hidden.Shape[1], width = _hiddenDimension, cells = batch * patches;
        int side = (int)Math.Ceiling(Math.Sqrt(_numFeatures));

        var variables = VariablesOfEachPatch(hidden, batch);
        int padding = side * side - _numFeatures;
        if (padding > 0)
            variables = Engine.TensorConcatenate(new[] { variables, new Tensor<T>(new[] { cells, padding, width }) }, 1);

        Tensor<T> SwapGridAxes(Tensor<T> grid) => Engine.TensorPermute(
            Engine.Reshape(grid, new[] { cells, side, side, width }), new[] { 0, 2, 1, 3 }).Contiguous();

        var grid = Engine.Reshape(variables, new[] { cells * side, side, width });
        grid = Attend(alongRows, grid, grid, grid, drop);
        grid = Engine.Reshape(SwapGridAxes(grid), new[] { cells * side, side, width });
        grid = Engine.TensorAdd(Attend(alongColumns, grid, grid, grid, drop), grid);

        var filled = Engine.TensorNarrow(
            Engine.Reshape(SwapGridAxes(grid), new[] { cells, side * side, width }), 1, 0, _numFeatures).Contiguous();
        return PatchesOfEachVariable(filled, batch);
    }

    /// <summary>
    /// The patches with the moving average of their own representation taken out, so that attention scores compare
    /// short-term shape and not level (the paper's defence against spurious regressions). No gradient flows through it.
    /// </summary>
    private Tensor<T> WithoutTrend(Tensor<T> hidden, Tensor<T> smoothing)
    {
        var flat = Engine.Reshape(Engine.StopGradient(hidden), new[] { hidden.Length / _hiddenDimension, _hiddenDimension });
        return Engine.Reshape(
            Engine.TensorSubtract(flat, Engine.TensorMatMul(flat, smoothing)), (int[])hidden._shape.Clone());
    }

    // Column j averages the StableLength values that end at j; the first columns repeat the first full average.
    private Tensor<T> SmoothingMatrix()
    {
        int width = _hiddenDimension, length = Math.Min(StableLength, width);
        var weights = new double[width * width];
        for (int j = 0; j < width; j++)
        {
            int last = Math.Max(j, length - 1);
            for (int i = last - length + 1; i <= last; i++) weights[i * width + j] = 1.0 / length;
        }

        return new Tensor<T>(new[] { width, width }, ArimaEstimation.ToVector<T>(weights));
    }

    /// <inheritdoc />
    protected override Tensor<T> ForecastOnnx(Tensor<T> input)
    {
        if (OnnxSession == null)
            throw new InvalidOperationException("ONNX session is not initialized.");

        int batchSize = input.Rank > 1 ? input.Shape[0] : 1;
        int seqLen = input.Rank > 1 ? input.Shape[1] : input.Length;
        int features = input.Rank > 2 ? input.Shape[2] : 1;

        var inputData = new float[batchSize * seqLen * features];
        NumOps.ToFloatSpan(input.AsSpan().Slice(0, Math.Min(input.Length, inputData.Length)), inputData.AsSpan(0, Math.Min(input.Length, inputData.Length)));

        var inputTensor = new OnnxTensors.DenseTensor<float>(
            inputData, new[] { batchSize, seqLen, features });

        string inputName = OnnxSession.InputMetadata.Keys.FirstOrDefault() ?? "input";
        var inputs = new List<NamedOnnxValue>
        {
            NamedOnnxValue.CreateFromTensor(inputName, inputTensor)
        };

        using var results = OnnxSession.Run(inputs);
        var outputTensor = results.First().AsTensor<float>();

        var outputShape = outputTensor.Dimensions.ToArray();
        var output = new Tensor<T>(outputShape);

        int totalElements = 1;
        foreach (var dim in outputShape) totalElements *= dim;

        NumOps.FromFloatSpan(outputTensor.ToDenseTensor().Buffer.Span.Slice(0, Math.Min(totalElements, output.Length)), output.Data.Span.Slice(0, Math.Min(totalElements, output.Length)));

        return output;
    }

    #endregion
}
