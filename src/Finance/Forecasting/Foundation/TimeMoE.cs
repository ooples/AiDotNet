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
using AiDotNet.Validation;
using Microsoft.ML.OnnxRuntime;
using OnnxTensors = Microsoft.ML.OnnxRuntime.Tensors;

using AiDotNet.Finance.Base;
namespace AiDotNet.Finance.Forecasting.Foundation;

/// <summary>
/// Time-MoE — Billion-Scale Time Series Foundation Models with Mixture of Experts.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Time-MoE is the first billion-scale time series foundation model, using sparse Mixture
/// of Experts for efficient scaling up to 2.4B total parameters (~300M active per token).
/// It uses a decoder-only transformer where each feed-forward layer is replaced by an
/// MoE layer with a learned router.
/// </para>
/// <para><b>For Beginners:</b> Time-MoE is the first time series model to reach billions of
/// parameters by using a Mixture of Experts approach. Instead of one giant network processing
/// every input, it has many specialized "expert" sub-networks and a router that picks the best
/// 2-3 experts for each data point. This means only a fraction of the parameters are active
/// at any time, making it efficient despite its massive total size.</para>
/// <para>
/// <b>Reference:</b> Shi et al., "Time-MoE: Billion-Scale Time Series Foundation Models
/// with Mixture of Experts", ICLR 2025. https://openreview.net/forum?id=e1wDDFmlVu
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a Time-MoE billion-scale foundation model with Mixture of Experts
/// // 2.4B total parameters with only ~300M active per token via sparse expert routing
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.OneDimensional,
///     taskType: NeuralNetworkTaskType.Regression,
///     inputHeight: 512, inputWidth: 1, inputDepth: 1, outputSize: 24);
///
/// // Training mode with MoE layers and learned expert routing
/// var model = new TimeMoE&lt;double&gt;(architecture);
///
/// // ONNX inference mode with pre-trained model
/// var onnxModel = new TimeMoE&lt;double&gt;(architecture, "time_moe.onnx");
/// </code>
/// </example>
[ModelDomain(ModelDomain.Finance)]
[ModelDomain(ModelDomain.TimeSeries)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.Transformer)]
[ModelCategory(ModelCategory.FoundationModel)]
[ModelTask(ModelTask.Forecasting)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Time-MoE: Billion-Scale Time Series Foundation Models with Mixture of Experts", "https://arxiv.org/abs/2409.16040", Year = 2025, Authors = "Xiaoming Shi, Shiyu Wang, Yuqi Nie, Dianqi Li, Zhou Ye, Qingsong Wen, Ming Jin")]
[PaperOptimizer(OptimizerKind.AdamW, LearningRate = 1e-3, Beta1 = 0.9, Beta2 = 0.95,
                WeightDecay = 0.1, ExcludeBiasAndNormFromWeightDecay = true, ReferenceBatchSize = 1024, WarmupSteps = 10000,
                MinLearningRate = 0,
                Schedule = LearningRateSchedulerType.CosineAnnealing,
                Source = "Shi et al. 2024, Sec. 4.1: AdamW with a learning rate of 1e-3, weight decay "
                        + "1e-1, beta1 0.9 and beta2 0.95, trained for 100,000 steps at a batch size of "
                        + "1024. Biases are not decayed (Hugging Face's Trainer, time_moe/trainer/hf_trainer.py).")]
public partial class TimeMoE<T> : TimeSeriesFoundationModelBase<T>, ITrainingObjectiveProvider<T>
{
    #region Fields

    private readonly bool _useNativeMode;
    // The published network (null when the architecture supplies its own layers).
    private TimeMoENetwork<T>? _network;

    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _optimizer;
    // The caller's loss, taken on the forecast in the input's scale; null trains on the published loss.
    private readonly ILossFunction<T>? _customLoss;
    private readonly TimeMoEOptions<T> _options;

    private int _contextLength;
    private int _forecastHorizon;
    private int _patchLength;
    private int _hiddenDimension;
    private int _numLayers;
    private int _numHeads;
    private int _intermediateSize;
    private double _dropout;
    private FoundationModelSize _modelSize;
    private int _numExperts;
    private int _numActiveExperts;
    private double _routerAuxLossWeight;

    #endregion

    #region Properties

    /// <inheritdoc/>
    public override int SequenceLength => _contextLength;
    /// <inheritdoc/>
    public override int PredictionHorizon => _forecastHorizon;
    /// <inheritdoc/>
    public override int NumFeatures => 1;
    /// <inheritdoc/>
    public override int PatchSize => _patchLength;
    /// <inheritdoc/>
    public override int Stride => _patchLength;
    /// <inheritdoc/>
    public override bool IsChannelIndependent => true;
    /// <inheritdoc/>
    public override bool UseNativeMode => _useNativeMode;
    /// <summary>The published size this model is configured as.</summary>
    public FoundationModelSize ModelSize => _modelSize;
    /// <inheritdoc/>
    public override int MaxContextLength => _contextLength;
    /// <inheritdoc/>
    public override int MaxPredictionHorizon => _forecastHorizon;

    #endregion

    #region Constructors

    /// <summary>
    /// Creates a Time-MoE model using a pretrained ONNX model.
    /// </summary>
    public TimeMoE(
        NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath,
        TimeMoEOptions<T>? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture, lossFunction ?? new MeanSquaredErrorLoss<T>(), 1.0)
    {
        if (string.IsNullOrWhiteSpace(onnxModelPath))
            throw new ArgumentException("ONNX model path cannot be null or empty.", nameof(onnxModelPath));
        if (!File.Exists(onnxModelPath))
            throw new FileNotFoundException($"ONNX model not found: {onnxModelPath}");

        options ??= new TimeMoEOptions<T>();
        _options = options;
        Options = _options;

        _useNativeMode = false;
        OnnxModelPath = onnxModelPath;
        OnnxSession = new InferenceSession(onnxModelPath);

        _optimizer = optimizer
    ?? CreateRecipeOptimizer();
        _customLoss = lossFunction;

        CopyOptionsToFields(options);
    }

    /// <summary>
    /// Creates a Time-MoE model in native mode.
    /// </summary>
    public TimeMoE(
        NeuralNetworkArchitecture<T> architecture,
        TimeMoEOptions<T>? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture, lossFunction ?? new MeanSquaredErrorLoss<T>(), 1.0)
    {
        options ??= new TimeMoEOptions<T>();
        _options = options;
        Options = _options;

        _useNativeMode = true;
        OnnxSession = null;
        OnnxModelPath = null;

        _optimizer = optimizer
    ?? CreateRecipeOptimizer();
        _customLoss = lossFunction;

        CopyOptionsToFields(options);
        InitializeLayers();
    }

    private void CopyOptionsToFields(TimeMoEOptions<T> options)
    {
        Guard.Positive(options.ContextLength, nameof(options.ContextLength));
        Guard.Positive(options.ForecastHorizon, nameof(options.ForecastHorizon));
        Guard.Positive(options.PatchLength, nameof(options.PatchLength));
        Guard.Positive(options.NumLayers, nameof(options.NumLayers));
        Guard.Positive(options.IntermediateSize, nameof(options.IntermediateSize));
        if (options.PatchLength > options.ContextLength)
            throw new ArgumentException(
                $"PatchLength ({options.PatchLength}) must not exceed ContextLength ({options.ContextLength}).", nameof(options));
        if (!(options.DropoutRate >= 0.0 && options.DropoutRate < 1.0))
            throw new ArgumentOutOfRangeException(nameof(options), options.DropoutRate, "DropoutRate must lie in [0, 1).");
        _contextLength = options.ContextLength;
        _forecastHorizon = options.ForecastHorizon;
        _patchLength = options.PatchLength;
        _hiddenDimension = options.HiddenDimension;
        _numLayers = options.NumLayers;
        _numHeads = options.NumHeads;
        _intermediateSize = options.IntermediateSize;
        _dropout = options.DropoutRate;
        _modelSize = options.ModelSize;
        _numExperts = options.NumExperts;
        _numActiveExperts = options.NumActiveExperts;
        _routerAuxLossWeight = options.RouterAuxLossWeight;
        if (double.IsNaN(_routerAuxLossWeight) || double.IsInfinity(_routerAuxLossWeight) || _routerAuxLossWeight < 0)
            throw new ArgumentOutOfRangeException(nameof(options), _routerAuxLossWeight,
                "RouterAuxLossWeight must be finite and not negative.");
    }

    /// <inheritdoc/>
    /// <remarks>
    /// For an architecture that supplies <see cref="TimeMoEBlockLayer{T}"/> blocks of its own; the published network adds
    /// the same term in <see cref="TrainingLoss"/>. The router load-balancing loss of the published code (<c>load_balancing_loss_func</c> in
    /// <c>modeling_time_moe.py</c>): over the tokens of all blocks together, N times the sum over the N experts of the
    /// share of tokens sent to the expert times its mean router probability, weighted by
    /// <see cref="TimeMoEOptions{T}.RouterAuxLossWeight"/>. It is smallest when the experts are used equally.
    /// </remarks>
    protected override Tensor<T>? ConsumeAuxiliaryTapeLoss()
    {
        var routing = TakeRoutingTotals(out double tokens);
        return routing is { } totals ? RouterBalance(totals.Probabilities, totals.Selections, tokens) : null;
    }

    // The global balance is the dot product of the two sums. Per-segment dot
    // products omit cross-block terms and give gradients the wrong scale.
    internal override Tensor<T>? ConsumeCheckpointAuxiliary(out double count)
    {
        var routing = TakeRoutingTotals(out count);
        return routing is { } totals
            ? Engine.TensorConcatenate(new[] { totals.Probabilities, totals.Selections }, 0)
            : null;
    }

    internal override Tensor<T> FinalizeCheckpointAuxiliary(Tensor<T> total, double count)
        => RouterBalance(Engine.TensorNarrow(total, 0, 0, _numExperts),
                         Engine.TensorNarrow(total, 0, _numExperts, _numExperts), count);

    private (Tensor<T> Probabilities, Tensor<T> Selections)? TakeRoutingTotals(out double tokens)
    {
        Tensor<T>? probabilities = null;
        Tensor<T>? selections = null;
        tokens = 0;
        foreach (var block in Layers.OfType<TimeMoEBlockLayer<T>>())
        {
            if (block.TakeRouting() is not { } routing) continue;
            tokens += routing.Probabilities.Shape[0];
            var probability = Engine.ReduceSum(routing.Probabilities, new[] { 0 }, keepDims: false);
            var selection = Engine.ReduceSum(routing.Selection, new[] { 0 }, keepDims: false);
            probabilities = probabilities is null ? probability : Engine.TensorAdd(probabilities, probability);
            selections = selections is null ? selection : Engine.TensorAdd(selections, selection);
        }

        if (probabilities is null || selections is null || tokens == 0 || _routerAuxLossWeight == 0) return null;
        return (probabilities, selections);
    }

    private Tensor<T> RouterBalance(Tensor<T> probabilities, Tensor<T> selections, double tokens)
    {
        var balance = Engine.ReduceSum(Engine.TensorMultiply(selections, probabilities), new[] { 0 }, keepDims: true);
        return Engine.TensorMultiplyScalar(
            Engine.Reshape(balance, new[] { 1 }), NumOps.FromDouble(_routerAuxLossWeight * _numExperts / (tokens * tokens)));
    }

    #endregion

    #region Initialization

    /// <inheritdoc/>
    protected override void InitializeLayers()
    {
        if (Architecture.Layers is not null && Architecture.Layers.Count > 0)
        {
            Layers.AddRange(Architecture.Layers);
        }
        else if (_useNativeMode)
        {
            Guard.Positive(_numExperts, nameof(_numExperts));
            Guard.Positive(_numActiveExperts, nameof(_numActiveExperts));
            Guard.Positive(_numHeads, nameof(_numHeads));
            Guard.Positive(_hiddenDimension, nameof(_hiddenDimension));
            if (_numActiveExperts > _numExperts)
                throw new ArgumentOutOfRangeException(
                    nameof(_numActiveExperts),
                    $"NumActiveExperts ({_numActiveExperts}) must be <= NumExperts ({_numExperts}).");
            if (_hiddenDimension % _numHeads != 0)
                throw new ArgumentException(
                    $"HiddenDimension ({_hiddenDimension}) must be divisible by NumHeads ({_numHeads}).");

            _network = new TimeMoENetwork<T>(_contextLength, _forecastHorizon, _patchLength, _hiddenDimension,
                _intermediateSize, _numHeads, _numLayers, _numExperts, _numActiveExperts, _dropout);
            Layers.Add(_network);
        }
    }

    // 1: the published network. 0: the patch encoder with one flattened head of earlier releases.
    private const int NetworkLayoutVersion = 1;

    /// <inheritdoc/>
    protected override void RegisterState(ModelStateRegistry<T> state)
    {
        base.RegisterState(state);
        state.DeclareLayoutVersion("TimeMoE.$networkLayout", NetworkLayoutVersion, saved =>
        {
            if (saved == 0 && _network is not null)
                throw new InvalidDataException(
                    "This TimeMoE was saved by an older version, whose network differs from the published one. "
                    + "These weights cannot be carried over. Train the model again.");
        });
    }

    #endregion

    #region NeuralNetworkBase Overrides

    /// <inheritdoc/>
    public override bool SupportsTraining => _useNativeMode;

    /// <inheritdoc/>
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        return _useNativeMode ? ForwardNative(input) : ForecastOnnx(input);
    }

    private protected override bool ForwardIsLayerChain => false;

    /// <summary>
    /// The loss of <c>TimeMoeForPrediction.forward</c> on context and target joined to one series, in the context's
    /// normalization: every position predicts the values after it with every head (Huber loss, delta 2), plus
    /// <see cref="TimeMoEOptions{T}.RouterAuxLossWeight"/> times the routers' load balance. A loss passed to the
    /// constructor is taken on the forecast in the input's scale instead, without the balance term.
    /// </summary>
    internal Tensor<T> TrainingLoss(Tensor<T> input, Tensor<T> target)
    {
        var network = _network ?? throw new InvalidOperationException("TimeMoE's published loss needs its published network.");
        EnsureLayerRandomSeedsWired();
        var context = ToContext(input);
        int batch = context.Shape[0];
        if (target.Length != batch * _forecastHorizon)
            throw new ArgumentException(
                $"The target has {target.Length} values; TimeMoE needs one for each of the {_forecastHorizon} steps of the {batch} series.", nameof(target));
        var future = Engine.Reshape(target.Contiguous(), new[] { batch, _forecastHorizon });
        if (_customLoss is { } custom) return custom.ComputeTapeLoss(Generate(context, _forecastHorizon), future);

        ComputeInstanceStats(context, out var means, out var stds);
        return network.Loss(NormalizeWithStats(context, means, stds), NormalizeWithStats(future, means, stds), _routerAuxLossWeight);
    }

    /// <inheritdoc />
    protected override IReadOnlyList<AiDotNet.Training.TrainingObjective<T>>? DefineTrainingObjectives(Tensor<T> input, Tensor<T> target)
        => _network is null ? null : new[]
        {
            new AiDotNet.Training.TrainingObjective<T>(new[] { input, target }, data => TrainingLoss(data[0], data[1]))
            {
                Optimizer = _optimizer,
                EagerReason = "Time-MoE's routers choose each token's experts anew at every step.",
            }
        };

    TrainingObjectiveKind ITrainingObjectiveProvider<T>.TrainingObjectiveKind => TrainingObjectiveKind.Supervised;

    Tensor<T> ITrainingObjectiveProvider<T>.ResolveTrainingTarget(Tensor<T> input, Tensor<T> proposedTarget) => proposedTarget;

    /// <inheritdoc />
    T ITrainingObjectiveProvider<T>.EvaluateTrainingObjective(Tensor<T> input, Tensor<T> target)
    {
        using var _ = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        if (_network is not null) return TrainingLoss(input, target).GetFlat(0);
        var forecast = ForwardNative(input);
        return LossFunction.ComputeTapeLoss(forecast, Engine.Reshape(target.Contiguous(), forecast.Shape.ToArray())).GetFlat(0);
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
                { "NetworkType", "TimeMoE" },
                { "ContextLength", _contextLength },
                { "ForecastHorizon", _forecastHorizon },
                { "HiddenDimension", _hiddenDimension },
                { "NumLayers", _numLayers },
                { "NumExperts", _numExperts },
                { "NumActiveExperts", _numActiveExperts },
                { "ModelSize", _modelSize.ToString() },
                { "UseNativeMode", _useNativeMode },
                { "ParameterCount", ParameterCount }
            },
            ModelDataProvider = () => _useNativeMode ? this.Serialize() : Array.Empty<byte>()
        };
    }

    #endregion

    #region IForecastingModel Implementation

    /// <inheritdoc/>
    /// <remarks>
    /// TimeMoE produces point forecasts only. The <paramref name="quantiles"/> parameter
    /// is accepted for interface compatibility but is not used.
    /// </remarks>
    protected override Tensor<T> ForecastCore(Tensor<T> historicalData, double[]? quantiles)
    {
        return _useNativeMode ? ForwardNative(historicalData) : ForecastOnnx(historicalData);
    }

    /// <inheritdoc/>
    public override Tensor<T> AutoregressiveForecast(Tensor<T> input, int steps)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (steps < 1) throw new ArgumentOutOfRangeException(nameof(steps), "The number of steps must be positive.");
        // The published generation keeps the whole context and its normalization, whatever the horizon.
        if (_network is not null)
            return InInferenceMode(() =>
            {
                using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
                var forecast = Generate(ToContext(input), steps);
                return input.Rank == 1 ? Engine.Reshape(forecast, new[] { steps }) : forecast;
            });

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
    {
        // Single source of truth for the per-instance statistics: ComputeInstanceStats. ForwardNative
        // computes the stats once and calls NormalizeWithStats directly, so the normalization pass does
        // not recompute mean/std a second time on large context lengths.
        ComputeInstanceStats(input, out var means, out var stds);
        return NormalizeWithStats(input, means, stds);
    }

    /// <summary>
    /// Normalizes each instance to zero mean / unit variance using the supplied per-instance statistics
    /// (as produced by <see cref="ComputeInstanceStats"/>), avoiding a redundant statistics pass when the
    /// caller has already computed them.
    /// </summary>
    private Tensor<T> NormalizeWithStats(Tensor<T> input, T[] means, T[] stds)
    {
        int batchSize = input.Rank > 1 ? input.Shape[0] : 1;
        int seqLen = input.Rank > 1 ? input.Shape[1] : input.Length;
        // Row b of the leading batchSize * seqLen values becomes (x - mean_b) / std_b (mean 0, std 1 past the
        // given statistics); anything after those rows stays zero.
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        int covered = Math.Min(batchSize * seqLen, input.Length);
        if (covered <= 0 || seqLen <= 0)
            return new Tensor<T>(input._shape);
        // covered is batchSize * seqLen or the whole input, so it is always a whole number of rows.
        int fullRows = covered / seqLen;
        var meanColumn = StatColumn(means, fullRows);
        var stdColumn = StatColumn(stds, fullRows);
        var flat = Engine.Reshape(input.Contiguous(), new[] { input.Length });
        var pieces = new List<Tensor<T>>(3);
        if (fullRows > 0)
        {
            var rows = Engine.Reshape(Engine.TensorNarrow(flat, 0, 0, fullRows * seqLen), new[] { fullRows, seqLen });
            var shape = rows._shape;
            var normalized = Engine.TensorDivide(
                Engine.TensorSubtract(rows, Engine.TensorBroadcastTo(Engine.TensorNarrow(meanColumn, 0, 0, fullRows), shape)),
                Engine.TensorBroadcastTo(Engine.TensorNarrow(stdColumn, 0, 0, fullRows), shape));
            pieces.Add(Engine.Reshape(normalized, new[] { normalized.Length }));
        }

        if (covered < input.Length)
            pieces.Add(new Tensor<T>(new[] { input.Length - covered }));

        var joined = pieces.Count == 1 ? pieces[0] : Engine.TensorConcatenate(pieces.ToArray(), 0);
        return Engine.Reshape(joined.Contiguous(), input._shape);
    }

    /// <summary>
    /// The statistics as a [rows, 1] column. Both callers take them from <see cref="ComputeInstanceStats"/>,
    /// which yields one value per row.
    /// </summary>
    private static Tensor<T> StatColumn(T[] values, int rows)
        => new Tensor<T>(new[] { rows, 1 }, new Vector<T>(values));

    /// <inheritdoc/>
    public override Dictionary<string, T> GetFinancialMetrics()
    {
        T lastLoss = LastLoss is not null ? LastLoss : NumOps.Zero;
        return new Dictionary<string, T>
        {
            ["ContextLength"] = NumOps.FromDouble(_contextLength),
            ["ForecastHorizon"] = NumOps.FromDouble(_forecastHorizon),
            ["NumExperts"] = NumOps.FromDouble(_numExperts),
            ["NumActiveExperts"] = NumOps.FromDouble(_numActiveExperts),
            ["LastLoss"] = lastLoss
        };
    }

    #endregion

    #region Forward/Backward

    /// <summary>The input as contexts [batch, length], keeping only the last <c>ContextLength</c> values.</summary>
    private Tensor<T> ToContext(Tensor<T> input)
    {
        if (input.Rank > 3 || (input.Rank == 3 && input.Shape[2] != 1) || input.Length == 0)
            throw new ArgumentException(
                $"TimeMoE reads one value per step: [length], [batch, length] or [batch, length, 1]; got [{string.Join(", ", input.Shape.ToArray())}].",
                nameof(input));
        int batch = input.Rank == 1 ? 1 : input.Shape[0], length = input.Length / batch;
        if (length < _patchLength)
            throw new ArgumentException($"TimeMoE needs at least {_patchLength} values of context; got {length}.", nameof(input));
        var context = Engine.Reshape(input.Contiguous(), new[] { batch, length });
        return length <= _contextLength
            ? context
            : Engine.TensorSlice(context, new[] { 0, length - _contextLength }, new[] { batch, _contextLength });
    }

    /// <summary>The published network's forecast of <paramref name="steps"/> values in the input's scale.</summary>
    private Tensor<T> Generate(Tensor<T> context, int steps)
    {
        var network = _network ?? throw new InvalidOperationException("TimeMoE's network is not built.");
        ComputeInstanceStats(context, out var means, out var stds);
        var normalized = NormalizeWithStats(context, means, stds);
        return DenormalizeForecast(steps == _forecastHorizon ? network.Forward(normalized) : network.Continue(normalized, steps), means, stds);
    }

    private Tensor<T> ForwardNative(Tensor<T> input)
    {
        if (_network is not null)
        {
            var forecast = Generate(ToContext(input), _forecastHorizon);
            return input.Rank == 1 ? Engine.Reshape(forecast, new[] { _forecastHorizon }) : forecast;
        }

        // The architecture's own layers run in order on the normalized context.
        ComputeInstanceStats(input, out var instanceMeans, out var instanceStds);
        // Reuse the stats just computed instead of ApplyInstanceNormalization(input), which would run
        // ComputeInstanceStats a second time — one statistics pass per forward, not two.
        var current = NormalizeWithStats(input, instanceMeans, instanceStds);
        bool addedBatchDim = false;
        if (current.Rank == 1)
        {
            current = current.Reshape(new[] { 1, current.Length });
            addedBatchDim = true;
        }

        if (IsTrainingMode)
        {
            // Preserve the forecast's normalization while allowing the shared stack to checkpoint each segment.
            current = ForwardForTrainingPrefix(current, Layers.Count);
        }
        else
        {
            foreach (var layer in Layers)
                current = layer.Forward(current);
        }

        if (addedBatchDim && current.Rank == 2 && current.Shape[0] == 1)
            current = Engine.Reshape(current, new[] { current.Shape[1] });

        return DenormalizeForecast(current, instanceMeans, instanceStds);
    }

    /// <summary>
    /// Computes the per-instance mean and standard deviation of the context
    /// series, matching <see cref="ApplyInstanceNormalization"/>'s statistics, so
    /// <see cref="DenormalizeForecast"/> can reverse the normalization (RevIN).
    /// </summary>
    private void ComputeInstanceStats(Tensor<T> input, out T[] means, out T[] stds)
    {
        int batchSize = input.Rank > 1 ? input.Shape[0] : 1;
        int seqLen = input.Rank > 1 ? input.Shape[1] : input.Length;
        // The released code's normalization (README.md): the mean and the unbiased standard deviation of the context. A
        // constant series is only centered, as in its training data (zero_scaler). Taken in double, so that Half holds.
        var centers = new double[batchSize];
        var scales = new double[batchSize];
        double[] values = input.Cast<double>().ToArray();
        for (int b = 0; b < batchSize; b++)
        {
            double mean = 0, squares = 0;
            for (int i = 0; i < seqLen; i++) mean += values[b * seqLen + i] / seqLen;
            for (int i = 0; i < seqLen; i++) squares += (values[b * seqLen + i] - mean) * (values[b * seqLen + i] - mean);
            double std = seqLen > 1 ? Math.Sqrt(squares / (seqLen - 1)) : 0;
            centers[b] = mean;
            // Below the rounding of the values themselves there is no scale to recover.
            scales[b] = std <= 1e-12 * Math.Abs(mean) ? 1.0 : std;
        }
        means = new Tensor<double>(centers, new[] { batchSize }).Cast<T>().ToArray();
        stds = new Tensor<double>(scales, new[] { batchSize }).Cast<T>().ToArray();
    }

    /// <summary>
    /// Reverses the instance normalization on the forecast: for each instance,
    /// <c>forecast[h] = forecast[h] * std + mean</c>. <see cref="ForwardNative"/>
    /// is on BOTH the training and the inference forward, so the affine is applied
    /// through the autograd engine (the per-instance std/mean are constant leaf
    /// tensors) — a raw element-wise write would sever the tape and zero the
    /// training gradient.
    /// </summary>
    private Tensor<T> DenormalizeForecast(Tensor<T> forecast, T[] means, T[] stds)
    {
        int batchSize = forecast.Rank > 1 ? forecast.Shape[0] : 1;
        if (batchSize <= 0 || forecast.Length % batchSize != 0)
            return forecast;

        // Broadcast the per-instance std/mean across the horizon with small [batch, 1] leaf tensors and
        // the tape-tracked broadcast engine ops (out = out*std + mean), instead of materializing two full
        // [batch, horizon] tensors + O(batch*horizon) host writes every forward. The [batch, 1] leaves are
        // allocated fresh per forward, so gradients flow back into the forecast head and gradient
        // accumulation / concurrent forwards stay correct (no shared, in-place-rewritten buffer). Mirrors
        // the sibling RevIN forecasters (FlowState / Kronos / LagLlama / TFC / TimeGPT).
        var stdT = new Tensor<T>(new[] { batchSize, 1 });
        var meanT = new Tensor<T>(new[] { batchSize, 1 });
        for (int b = 0; b < batchSize; b++)
        {
            meanT.Data.Span[b] = b < means.Length ? means[b] : NumOps.Zero;
            stdT.Data.Span[b] = b < stds.Length ? stds[b] : NumOps.One;
        }

        // Engine.Reshape has no autodiff GradFn (view-only), so only reshape when the forecast isn't
        // already [batch, horizon]; the batched training path is rank-2 and keeps the tape intact.
        bool reshaped = forecast.Rank != 2;
        var work = reshaped ? Engine.Reshape(forecast, new[] { batchSize, forecast.Length / batchSize }) : forecast;
        var scaled = Engine.TensorMultiply(work, stdT);
        var shifted = Engine.TensorAdd(scaled, meanT);
        return reshaped ? Engine.Reshape(shifted, forecast._shape) : shifted;
    }

    /// <inheritdoc/>
    /// <remarks>
    /// The default <see cref="NeuralNetworkBase{T}.GetNamedLayerActivations"/>
    /// feeds the raw input straight into <c>Layers[0]</c>, but TimeMoE's first
    /// layer is a <see cref="ReshapeLayer{T}"/> that expects the
    /// instance-normalized <c>[batch, contextLength]</c> tensor
    /// <see cref="ForwardNative"/> produces. A raw rank-1 <c>[contextLength]</c>
    /// input makes that ReshapeLayer read a per-sample element count of 1 against
    /// its contextLength-wide output and throw. Mirror ForwardNative's input
    /// preparation (instance normalization + rank-1 → <c>[1, contextLength]</c>
    /// batch axis) before running the layer stack so the captured activations are
    /// the ones the model actually computes. ONNX mode has no native
    /// <c>Layers</c>, so it defers to the base (empty) behavior.
    /// </remarks>
    public override Dictionary<string, Tensor<T>> GetNamedLayerActivations(Tensor<T> input)
    {
        if (!_useNativeMode || _network is not null)
            return base.GetNamedLayerActivations(input);

        // Snapshot and restore the training mode: introspection must run in inference mode (so Dropout/
        // BatchNorm behave deterministically), but forcing it without restoring would silently change the
        // next forward for a caller that was mid-training. Mirrors TimeMAE's finally-restore.
        bool wasTraining = IsTrainingMode;
        SetTrainingMode(false);
        try
        {
            var activations = new Dictionary<string, Tensor<T>>();
            var current = ApplyInstanceNormalization(input);
            if (current.Rank == 1)
                current = current.Reshape(new[] { 1, current.Length });

            for (int i = 0; i < Layers.Count; i++)
            {
                current = Layers[i].Forward(current);
                activations[$"Layer_{i}_{Layers[i].GetType().Name}"] = current.Clone();
            }

            return activations;
        }
        finally
        {
            SetTrainingMode(wasTraining);
        }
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
        // Use the first input name from the ONNX model, falling back to "input"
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
