using System.IO;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Finance.Base;
using AiDotNet.Interfaces;
using AiDotNet.LearningRateSchedulers;
using AiDotNet.LossFunctions;
using AiDotNet.Models;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Training;
using Microsoft.ML.OnnxRuntime;

namespace AiDotNet.Finance.Forecasting.Foundation;

/// <summary>What the training recipes of <see cref="Kronos{T}"/> share.</summary>
internal static class KronosRecipe
{
    /// <summary>The recipe of the first training stage.</summary>
    public const string Tokenizer = "tokenizer";

    /// <summary>The settings every size has in common, and where they come from.</summary>
    public const string Source =
        ", and Appendix C: AdamW, a linear warm-up over the first 15,000 steps and a cosine schedule. The gradient limit of 3.0 is "
        + "the released fine-tuning code's.";
}

/// <summary>
/// Kronos: a foundation model for candlestick (K-line) series (Shi et al. 2025).
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// A tokenizer turns each candle into a coarse and a fine code. A decoder-only transformer predicts the next coarse code, then
/// the fine code given the coarse one, and draws both. The drawn codes are decoded back into candles, so every run of draws is
/// one possible future.
/// </para>
/// <para>
/// The input holds candles, <c>[length, features]</c> or <c>[batch, length, features]</c>, of any length; the features are open,
/// high, low, close, volume and amount by default. To use the calendar embeddings, append the five columns of
/// <see cref="CalendarFeatures"/> and, below the history, one row per forecast candle with its time; the price columns of those
/// rows are ignored.
/// </para>
/// <para>
/// A forecast is the average of <see cref="KronosOptions{T}.NumSamples"/> sampled paths, <c>[horizon, features]</c> per series.
/// Quantiles are read from the same paths and add a last axis; the released code returns only the average. The draws are seeded
/// by the options' <c>Seed</c> (42 when unset), so a repeated call returns the same forecast.
/// </para>
/// <para>
/// Training has two stages, as in the paper: the tokenizer first, then the forecaster with the tokenizer frozen. See
/// <see cref="KronosOptions{T}.TokenizerTrainingSteps"/>.
/// </para>
/// <para>
/// The published training makes prediction intervals too narrow when the next candle is hard to predict.
/// <see cref="KronosOptions{T}.UseTeacherForcing"/> explains why and gives better ones to a model you train yourself.
/// </para>
/// <para><b>For Beginners:</b> Kronos treats a price chart like a text. Each candle becomes a "word", and the model writes
/// several possible continuations. Their average is the forecast, and their spread shows how uncertain it is.</para>
/// <para>
/// <b>Reference:</b> Shi et al., "Kronos: A Foundation Model for the Language of Financial Markets", 2025.
/// https://arxiv.org/abs/2508.02739
/// </para>
/// </remarks>
/// <example>
/// <code>
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.OneDimensional,
///     taskType: NeuralNetworkTaskType.Regression,
///     inputSize: 512 * 6, outputSize: 24 * 6);
/// var options = new KronosOptions&lt;double&gt;
/// {
///     ModelSize = FoundationModelSize.Small, ForecastHorizon = 24
/// };
/// var model = new Kronos&lt;double&gt;(architecture, options);
///
/// // candles is [512, 6]: open, high, low, close, volume, amount.
/// var forecast = model.Forecast(candles);
/// var interval = model.Forecast(candles, new[] { 0.1, 0.9 });
/// </code>
/// </example>
[ModelDomain(ModelDomain.Finance)]
[ModelDomain(ModelDomain.TimeSeries)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.Transformer)]
[ModelCategory(ModelCategory.FoundationModel)]
[ModelTask(ModelTask.Forecasting)]
[ModelComplexity(ModelComplexity.High)]
[ResearchPaper("Kronos: A Foundation Model for the Language of Financial Markets", "https://arxiv.org/abs/2508.02739", Year = 2025, Authors = "Yu Shi, Zongliang Fu, Shuo Chen, Bohan Zhao, Wei Xu, Changshui Zhang, Jian Li")]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[PaperOptimizer(OptimizerKind.AdamW, Variant = nameof(FoundationModelSize.Base), LearningRate = 5e-4, WeightDecay = 0.05,
                WarmupSteps = 15000, MaxGradientNorm = 3.0, MinLearningRate = 0,
                Schedule = LearningRateSchedulerType.CosineAnnealing, Source = "Shi et al. 2025, Table 5, base" + KronosRecipe.Source)]
[PaperOptimizer(OptimizerKind.AdamW, Variant = nameof(FoundationModelSize.Small), LearningRate = 1e-3, WeightDecay = 0.01,
                WarmupSteps = 15000, MaxGradientNorm = 3.0, MinLearningRate = 0,
                Schedule = LearningRateSchedulerType.CosineAnnealing, Source = "Shi et al. 2025, Table 5, small" + KronosRecipe.Source)]
[PaperOptimizer(OptimizerKind.AdamW, Variant = nameof(FoundationModelSize.Mini), LearningRate = 1e-3, WeightDecay = 0.01,
                WarmupSteps = 15000, MaxGradientNorm = 3.0, MinLearningRate = 0,
                Schedule = LearningRateSchedulerType.CosineAnnealing,
                Source = "Shi et al. 2025, Table 5, small: the paper gives no settings for the released mini size, so it uses those "
                        + "of the nearest size" + KronosRecipe.Source)]
[PaperOptimizer(OptimizerKind.AdamW, Component = KronosRecipe.Tokenizer, LearningRate = 2e-4, WeightDecay = 0.1,
                MaxGradientNorm = 2.0,
                Source = "The released finetune/config.py and train_tokenizer.py: AdamW at 2e-4 with weight decay 0.1 and a "
                        + "gradient limit of 2.0. The paper states no optimizer settings for the tokenizer.")]
public partial class Kronos<T> : TimeSeriesFoundationModelBase<T>, ITrainingObjectiveProvider<T>, IPaperOptimizerVariant
{
    private const int DefaultSeed = 42;

    // Added to the standard deviation, as in the released code.
    private const double DeviationOffset = 1e-5;

    // The released fine-tuning code's limit for the forecaster; the tokenizer's recipe states its own.
    private const double ForecasterGradientLimit = 3.0;

    private const int CalendarColumns = KronosTokenEmbeddingLayer<T>.CalendarColumns;

    // Exclusive upper bounds of minute, hour, weekday, day and month.
    private static readonly int[] CalendarLimits = { 60, 24, 7, 32, 13 };

    private readonly bool _useNativeMode;
    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _optimizer;
    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _tokenizerOptimizer;

    // As given: the tokenizer's reconstruction loss, mean squared error when null.
    private readonly ILossFunction<T>? _lossFunction;
    private readonly KronosOptions<T> _options;

    // Optimizer steps taken so far. Models saved before the tokenizer existed do not have this entry, so they are refused on load.
    [RequiredState]
    private long _tokenizerSteps;
    private long _forecasterSteps;

    // The forecaster's weights when the tokenizer started to train, to tell whether anything trained or loaded them since.
    private long _untrainedForecaster;

    private Random? _trainingRandom;

    #region Properties

    /// <inheritdoc/>
    public override int SequenceLength => _options.ContextLength;
    /// <inheritdoc/>
    public override int PredictionHorizon => _options.ForecastHorizon;
    /// <inheritdoc/>
    public override int NumFeatures => _options.NumCandlestickFeatures;
    /// <inheritdoc/>
    /// <remarks>One token per candle.</remarks>
    public override int PatchSize => 1;
    /// <inheritdoc/>
    public override int Stride => 1;
    /// <inheritdoc/>
    public override bool IsChannelIndependent => false;
    /// <inheritdoc/>
    public override bool UseNativeMode => _useNativeMode;
    /// <summary>The published size this model is configured as.</summary>
    public FoundationModelSize ModelSize => _options.ModelSize;
    /// <inheritdoc/>
    public override int MaxContextLength => _options.ContextLength;
    /// <inheritdoc/>
    public override int MaxPredictionHorizon => _options.ForecastHorizon;
    /// <inheritdoc/>
    public override bool SupportsTraining => _useNativeMode;

    /// <summary>The size whose row of the paper's Table 5 sets the default optimizer.</summary>
    string? IPaperOptimizerVariant.PaperOptimizerVariant => _options.ModelSize.ToString();

    private protected override bool ForwardIsLayerChain => false;

    private Random TrainingRandom => _trainingRandom ??= _options.Seed is int seed
        ? RandomHelper.CreateSeededRandom(seed)
        : RandomHelper.CreateSecureRandom();

    /// <summary>The K-line tokenizer.</summary>
    internal KronosTokenizerLayer<T> Tokenizer => LayerAt<KronosTokenizerLayer<T>>(0);

    private KronosTokenEmbeddingLayer<T> Embedding => LayerAt<KronosTokenEmbeddingLayer<T>>(1);

    private KronosOutputLayer<T> Output => LayerAt<KronosOutputLayer<T>>(Layers.Count - 1);

    private TLayer LayerAt<TLayer>(int index) where TLayer : class
        => index >= 0 && index < Layers.Count && Layers[index] is TLayer layer
            ? layer
            : throw new InvalidOperationException($"Kronos' layer {index} must be its {typeof(TLayer).Name.Split('`')[0]}.");

    #endregion

    #region Constructors

    /// <summary>
    /// Creates a Kronos model using a pretrained ONNX model.
    /// </summary>
    public Kronos(
        NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath,
        KronosOptions<T>? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture, lossFunction ?? new MeanSquaredErrorLoss<T>(), ForecasterGradientLimit)
    {
        if (string.IsNullOrWhiteSpace(onnxModelPath))
            throw new ArgumentException("ONNX model path cannot be null or empty.", nameof(onnxModelPath));
        if (!File.Exists(onnxModelPath))
            throw new FileNotFoundException($"ONNX model not found: {onnxModelPath}");

        _options = new KronosOptions<T>(options ?? new KronosOptions<T>());
        _options.Validate();
        Options = _options;
        _useNativeMode = false;
        _lossFunction = lossFunction;
        OnnxModelPath = onnxModelPath;
        OnnxSession = new InferenceSession(onnxModelPath);
        _optimizer = optimizer ?? CreateRecipeOptimizer();
        _tokenizerOptimizer = _optimizer;
    }

    /// <summary>
    /// Creates a Kronos model in native mode for training or fine-tuning.
    /// </summary>
    /// <param name="architecture">The architecture. Its <c>Layers</c>, when given, replace the transformer's blocks: they map
    /// <c>[batch, length, HiddenDimension]</c> to the same shape and must not look ahead.</param>
    /// <param name="options">The options; the released base model when null.</param>
    /// <param name="optimizer">The optimizer of both training stages; the paper's AdamW, one per stage, when null.</param>
    /// <param name="lossFunction">The tokenizer's reconstruction loss; mean squared error, as in the paper, when null. The
    /// forecaster always trains on the cross-entropy of the codes.</param>
    public Kronos(
        NeuralNetworkArchitecture<T> architecture,
        KronosOptions<T>? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture, lossFunction ?? new MeanSquaredErrorLoss<T>(), ForecasterGradientLimit)
    {
        _options = new KronosOptions<T>(options ?? new KronosOptions<T>());
        _options.Validate();
        Options = _options;
        _useNativeMode = true;
        _lossFunction = lossFunction;
        _optimizer = optimizer ?? CreateRecipeOptimizer();
        _tokenizerOptimizer = optimizer
            ?? PaperOptimizerFactory.CreateFor<T, Tensor<T>, Tensor<T>>(this, KronosRecipe.Tokenizer)
            ?? _optimizer;
        InitializeLayers();
    }

    /// <inheritdoc/>
    protected override void InitializeLayers()
    {
        if (!_useNativeMode) return;
        int width = _options.HiddenDimension, coarse = 1 << _options.CoarseBits, fine = 1 << _options.FineBits;
        Layers.Add(new KronosTokenizerLayer<T>(
            _options.NumCandlestickFeatures, _options.TokenizerHiddenDimension, _options.TokenizerNumHeads,
            _options.TokenizerIntermediateSize, _options.TokenizerEncoderLayers, _options.TokenizerDecoderLayers,
            _options.CoarseBits, _options.FineBits));
        Layers.Add(new KronosTokenEmbeddingLayer<T>(coarse, fine, width, _options.UseTimeFeatures, _options.TokenDropoutRate));
        if (Architecture.Layers is { Count: > 0 } custom)
        {
            Layers.AddRange(custom);
        }
        else
        {
            for (int i = 0; i < _options.NumLayers; i++)
                Layers.Add(new RotaryDecoderBlockLayer<T>(
                    width, _options.NumHeads, _options.IntermediateSize, rootMeanSquareNorm: true,
                    attentionDropout: _options.AttentionDropoutRate, residualDropout: _options.DropoutRate));
        }

        Layers.Add(new KronosOutputLayer<T>(width, coarse, fine));
    }

    /// <summary>Loads the released tokenizer and forecaster checkpoints, whose sizes the options must match.</summary>
    internal void LoadPublishedWeights(ModelLoading.TorchTensorSource tokenizer, ModelLoading.TorchTensorSource forecaster)
    {
        PublishedDecoderWeights.Load(tokenizer,
            PublishedDecoderWeights.KronosTokenizer(_options.TokenizerEncoderLayers, _options.TokenizerDecoderLayers),
            Tokenizer.ReferenceParameters());
        PublishedDecoderWeights.Load(forecaster,
            PublishedDecoderWeights.KronosForecaster(_options.NumLayers, _options.UseTimeFeatures),
            Embedding.ReferenceParameters()
                .Concat(Layers.OfType<RotaryDecoderBlockLayer<T>>().SelectMany(block => block.ReferenceParameters()))
                .Concat(Output.ReferenceParameters()));
    }

    #endregion

    #region Input

    /// <summary>
    /// The calendar columns of a series of times, <c>[times, 5]</c>: minute, hour, weekday (Monday is 0), day and month.
    /// </summary>
    /// <param name="times">The time of each candle.</param>
    /// <remarks>
    /// Append them to the candles' columns, with one more row for every candle to forecast.
    /// </remarks>
    public static Tensor<T> CalendarFeatures(IReadOnlyList<DateTime> times)
    {
        if (times is null) throw new ArgumentNullException(nameof(times));
        var ops = MathHelper.GetNumericOperations<T>();
        var values = times
            .SelectMany(time => new[] { time.Minute, time.Hour, ((int)time.DayOfWeek + 6) % 7, time.Day, time.Month })
            .Select(value => ops.FromDouble(value)).ToArray();
        return new Tensor<T>(new[] { times.Count, CalendarColumns }, new Vector<T>(values));
    }

    /// <inheritdoc/>
    /// <remarks>
    /// The history may have any length, and calendar columns may follow the candles' features.
    /// </remarks>
    public override ModelInputShapeConstraint GetInputShapeConstraint()
        => new(MinimumRank: 1, MinimumElementCount: 0, MaximumRank: 3,
            MinimumAxisSizes: new[] { 0, 0, _options.NumCandlestickFeatures }, ExactAxisSizes: new[] { 0, 0, 0 });

    /// <inheritdoc/>
    /// <remarks>Callers pass candles; the token embedding's index domain describes what the tokenizer makes of them.</remarks>
    public override LayerInputDomain GetInputDomain(int[]? inputShape) => LayerInputDomain.Continuous;

    /// <summary>Candles <c>[batch, length, features]</c> and, for dated input, the calendar of history and horizon.</summary>
    private (Tensor<T> Candles, Tensor<T>? Calendar) ReadInput(Tensor<T> input, int horizon)
    {
        int features = _options.NumCandlestickFeatures;
        bool fits = input.Length > 0 && (input.Rank == 1
            ? input.Length % features == 0
            : input.Rank is 2 or 3 && (input.Shape[input.Rank - 1] == features || input.Shape[input.Rank - 1] == features + CalendarColumns));
        if (!fits)
            throw new ArgumentException(
                $"Kronos reads candles of {features} features, [length, {features}] or [batch, length, {features}], with "
                + $"{CalendarColumns} more calendar columns when they are dated; got [{string.Join(", ", input.Shape.ToArray())}].", nameof(input));

        int width = input.Rank == 1 ? features : input.Shape[input.Rank - 1];
        int batch = input.Rank == 3 ? input.Shape[0] : 1;
        int length = input.Length / (batch * width);
        var rows = Engine.Reshape(input.Contiguous(), new[] { batch, length, width });
        if (width == features) return (rows, null);

        if (!_options.UseTimeFeatures)
            throw new ArgumentException($"The input has calendar columns, but {nameof(KronosOptions<T>.UseTimeFeatures)} is off.", nameof(input));
        if (length <= horizon)
            throw new ArgumentException(
                $"Dated input needs at least one candle of history and then {horizon} rows for the forecast; got {length} rows.", nameof(input));
        var calendar = Engine.TensorNarrow(rows, 2, features, CalendarColumns).Contiguous();
        RequireCalendar(calendar);
        var history = Engine.TensorNarrow(Engine.TensorNarrow(rows, 2, 0, features), 1, 0, length - horizon).Contiguous();
        return (history, calendar);
    }

    [AiDotNet.Attributes.ScalarKernel("Validates a few small integers per candle.")]
    private void RequireCalendar(Tensor<T> calendar)
    {
        var values = calendar.ToArray();
        for (int i = 0; i < values.Length; i++)
        {
            double value = NumOps.ToDouble(values[i]);
            if (!(value >= 0 && value < CalendarLimits[i % CalendarColumns]) || value != Math.Floor(value))
                throw new ArgumentException(
                    $"The calendar columns hold minute, hour, weekday, day and month; {value} is not a valid value of column {i % CalendarColumns}.",
                    nameof(calendar));
        }
    }

    // Constants for the gradient; one mean and deviation per series and feature, over the history.
    private (Tensor<T> Mean, Tensor<T> Deviation) Statistics(Tensor<T> candles)
    {
        using var noGrad = new NoGradScope<T>();
        var mean = Engine.ReduceMean(candles, new[] { 1 }, true);
        var variance = Engine.ReduceMean(Engine.TensorSquare(Engine.TensorSubtract(candles, mean)), new[] { 1 }, true);
        return (mean, Engine.TensorAddScalar(Engine.TensorSqrt(variance), NumOps.FromDouble(DeviationOffset)));
    }

    private Tensor<T> Normalize(Tensor<T> candles, Tensor<T> mean, Tensor<T> deviation)
        => Engine.TensorClamp(
            Engine.TensorDivide(Engine.TensorSubtract(candles, mean), deviation),
            NumOps.FromDouble(-_options.InputClip), NumOps.FromDouble(_options.InputClip));

    #endregion

    #region Forecasting

    /// <inheritdoc/>
    protected override Tensor<T> PredictCore(Tensor<T> input) => Forecast(input, null);

    /// <inheritdoc/>
    /// <remarks>
    /// The average of the sampled paths, or the requested quantiles of them. Each quantile must lie strictly between 0 and 1.
    /// </remarks>
    /// <exception cref="InvalidOperationException">Thrown when training ended during the tokenizer phase, so the forecaster was
    /// never trained.</exception>
    protected override Tensor<T> ForecastCore(Tensor<T> historicalData, double[]? quantiles)
        => Sample(historicalData, _options.ForecastHorizon, quantiles);

    /// <inheritdoc/>
    /// <remarks>
    /// The average path of the requested length. Dated input needs calendar rows for exactly that many forecast candles.
    /// </remarks>
    public override Tensor<T> AutoregressiveForecast(Tensor<T> input, int steps)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (steps <= 0) throw new ArgumentOutOfRangeException(nameof(steps), steps, "The number of steps must be positive.");
        return InInferenceMode(() => Sample(input, steps, null));
    }

    private Tensor<T> Sample(Tensor<T> input, int horizon, double[]? quantiles)
    {
        bool wantsQuantiles = quantiles is { Length: > 0 };
        if (!_useNativeMode)
        {
            if (wantsQuantiles)
                throw new NotSupportedException("An ONNX Kronos returns its point forecast only; build the model natively for quantiles.");
            if (horizon != _options.ForecastHorizon)
                throw new NotSupportedException($"This ONNX Kronos forecasts {_options.ForecastHorizon} steps.");
            return ForecastOnnx(input);
        }

        if (quantiles is not null) ForecastQuantiles<T>.ValidateLevels(quantiles);
        if (ForecasterIsUntrained && !PreparatoryTrainingPhase.ForecastsAllowed)
            throw new InvalidOperationException(
                $"This Kronos cannot forecast: training ended during the tokenizer phase, after {_tokenizerSteps} steps, so its forecaster "
                + $"was never trained. Train for more than {nameof(KronosOptions<T>.TokenizerTrainingSteps)} "
                + $"({_options.TokenizerTrainingSteps}) steps in total, or lower {nameof(KronosOptions<T>.TokenizerTrainingSteps)}.");

        using var noGrad = new NoGradScope<T>();
        // The caller's arena keeps every buffer until the call returns; sampling makes many that are dead after one step.
        using var noArena = AiDotNet.Tensors.Helpers.TensorArena.Suspend();
        var (candles, calendar) = ReadInput(input, horizon);
        var (mean, deviation) = Statistics(candles);
        int batch = candles.Shape[0], features = candles.Shape[2], samples = _options.NumSamples;
        var paths = SamplePaths(Normalize(candles, mean, deviation), calendar, horizon);
        // [batch, samples, horizon * features] on the candles' scale.
        var scaled = Engine.TensorAdd(
            Engine.TensorMultiply(paths, Engine.Reshape(deviation, new[] { batch, 1, 1, features })),
            Engine.Reshape(mean, new[] { batch, 1, 1, features }));
        var grid = Engine.Reshape(scaled, new[] { batch, samples, horizon * features });

        var shape = new List<int>();
        if (input.Rank == 3) shape.Add(batch);
        if (input.Rank == 1) shape.Add(horizon * features);
        else shape.AddRange(new[] { horizon, features });
        if (quantiles is not { Length: > 0 })
            return Engine.Reshape(Engine.ReduceMean(grid, new[] { 1 }, false), shape.ToArray());

        shape.Add(quantiles.Length);
        return Engine.Reshape(
            ForecastQuantiles<T>.OfSamples(Engine.TensorPermute(grid, new[] { 0, 2, 1 }), quantiles), shape.ToArray());
    }

    /// <summary>
    /// Normalized sampled continuations <c>[batch, samples, horizon, features]</c> of normalized candles. Every series uses the
    /// same stream of draws, so its forecast does not depend on the rest of its batch.
    /// </summary>
    internal Tensor<T> SamplePaths(Tensor<T> candles, Tensor<T>? calendar, int horizon)
    {
        int batch = candles.Shape[0], history = candles.Shape[1], features = candles.Shape[2];
        int samples = _options.NumSamples, rows = batch * samples, window = _options.ContextLength;
        var tokenizer = Tokenizer;
        var embedding = Embedding;
        var output = Output;

        // One row per series until the first draw: the paths share their history.
        var (coarse, fine) = tokenizer.Codes(tokenizer.Encode(candles));
        var random = Enumerable.Range(0, batch)
            .Select(_ => RandomHelper.CreateSeededRandom(_options.Seed ?? DefaultSeed)).ToArray();
        var blocks = Layers.Skip(2).Take(Layers.Count - 3).OfType<RotaryDecoderBlockLayer<T>>().ToArray();
        // Layers given by the caller have no cache; they run over the whole window at every step.
        var session = blocks.Length > 0 && blocks.Length == Layers.Count - 3
            ? new RotaryDecodeSession<T>(blocks, Math.Min(window, history + horizon))
            : null;
        var steps = new StepWindow(window, _options.ContextStride);
        var dependency = new AttentionCache<T>();
        for (int step = 0; step < horizon; step++)
        {
            int length = history + step;
            steps.Advance(length);
            bool onlyNew = session is not null && steps.Continues;
            int from = onlyNew ? length - 1 : steps.Start, count = length - from;
            if (!onlyNew) dependency = new AttentionCache<T>();
            var hidden = embedding.Embed(
                Window(coarse, from, count), Window(fine, from, count), calendar is null ? null : Window(calendar, from, count));
            if (session is not null)
            {
                hidden = session.Run(hidden, steps);
            }
            else
            {
                for (int i = 2; i < Layers.Count - 1; i++) hidden = Layers[i].Forward(hidden);
            }

            var states = output.Normalize(hidden);
            output.Remember(states, dependency);
            var last = Window(states, count - 1, 1);
            if (step == 0)
            {
                session?.Repeat(batch, samples);
                dependency.Repeat(batch, samples);
                last = PerSample(last, samples);
                coarse = PerSample(coarse, samples);
                fine = PerSample(fine, samples);
                if (calendar is not null) calendar = PerSample(calendar, samples);
            }

            var next = Draw(output.CoarseLogits(last), random);
            var nextFine = Draw(output.FineLogits(output.ConditionNext(last, embedding.EmbedCoarse(next), dependency)), random);
            coarse = Engine.TensorConcatenate(new[] { coarse, next }, 1);
            fine = Engine.TensorConcatenate(new[] { fine, nextFine }, 1);
        }

        // The released code decodes the last ContextLength candles; a longer horizon needs all of its own.
        int total = history + horizon, decoded = Math.Min(total, Math.Max(window, horizon));
        var rebuilt = tokenizer.Decode(tokenizer.BitsOf(
            Window(coarse, total - decoded, decoded), Window(fine, total - decoded, decoded)));
        return Engine.Reshape(
            Engine.TensorNarrow(rebuilt, 1, decoded - horizon, horizon).Contiguous(), new[] { batch, samples, horizon, features });
    }

    private Tensor<T> Window(Tensor<T> rows, int first, int length)
        => first == 0 && length == rows.Shape[1] ? rows : Engine.TensorNarrow(rows, 1, first, length).Contiguous();

    // Every series followed by its copies.
    private Tensor<T> PerSample(Tensor<T> rows, int samples)
    {
        if (samples == 1) return rows;
        int batch = rows.Shape[0], size = rows.Length / batch;
        var copies = Engine.TensorTile(Engine.Reshape(rows, new[] { batch, 1, size }), new[] { 1, samples, 1 });
        var shape = rows.Shape.ToArray();
        shape[0] = batch * samples;
        return Engine.Reshape(copies, shape);
    }

    /// <summary>The normalized transformer states <c>[batch, length, HiddenDimension]</c> of codes <c>[batch, length]</c>.</summary>
    internal Tensor<T> States(Tensor<T> coarse, Tensor<T> fine, Tensor<T>? calendar)
    {
        var hidden = Embedding.Embed(coarse, fine, calendar);
        for (int i = 2; i < Layers.Count - 1; i++) hidden = Layers[i].Forward(hidden);
        return Output.Normalize(hidden);
    }

    // One code per row of logits [rows, codes], as [rows, 1]. Rows of one series share its stream.
    [AiDotNet.Attributes.ScalarKernel("Draws one code per row on the host; sorting and sampling dominate.")]
    private Tensor<T> Draw(Tensor<T> logits, Random[] random)
    {
        int rows = logits.Shape[0], codes = logits.Shape[1], perStream = rows / random.Length;
        var values = logits.ToArray();
        var drawn = new T[rows];
        for (int row = 0; row < rows; row++)
        {
            var scores = new double[codes];
            for (int code = 0; code < codes; code++) scores[code] = NumOps.ToDouble(values[row * codes + code]);
            var probabilities = Probabilities(scores, _options.Temperature, _options.TopK, _options.TopP);
            drawn[row] = NumOps.FromDouble(Pick(probabilities, random[row / perStream].NextDouble()));
        }

        return new Tensor<T>(new[] { rows, 1 }, new Vector<T>(drawn));
    }

    /// <summary>
    /// The sampling distribution of one row of logits: divided by the temperature, cut to the most likely codes, and normalized.
    /// A positive <paramref name="topK"/> replaces <paramref name="topP"/>; codes that tie with the last kept one stay.
    /// </summary>
    internal static double[] Probabilities(double[] logits, double temperature, int topK, double topP)
    {
        var scores = logits.Select(logit => logit / temperature).ToArray();
        if (topK > 0)
        {
            double least = scores.OrderByDescending(score => score).ElementAt(Math.Min(topK, scores.Length) - 1);
            for (int i = 0; i < scores.Length; i++)
                if (scores[i] < least) scores[i] = double.NegativeInfinity;
            return Softmax(scores);
        }

        var probabilities = Softmax(scores);
        if (topP >= 1.0) return probabilities;
        var order = Enumerable.Range(0, scores.Length).OrderByDescending(i => scores[i]).ToArray();
        double mass = 0.0;
        foreach (int i in order)
        {
            // The code that crosses the limit is kept, and every one after it is dropped.
            bool dropped = mass > topP;
            mass += probabilities[i];
            if (dropped) scores[i] = double.NegativeInfinity;
        }

        return Softmax(scores);
    }

    private static double[] Softmax(double[] scores)
    {
        double largest = scores.Max();
        var weights = scores.Select(score => Math.Exp(score - largest)).ToArray();
        double total = weights.Sum();
        return weights.Select(weight => weight / total).ToArray();
    }

    private static int Pick(double[] probabilities, double uniform)
    {
        double mass = 0.0;
        int last = 0;
        for (int i = 0; i < probabilities.Length; i++)
        {
            if (!(probabilities[i] > 0.0)) continue;
            mass += probabilities[i];
            last = i;
            if (uniform < mass) return i;
        }

        return last;
    }

    #endregion

    #region Training

    private bool ForecasterIsUntrained
        => _useNativeMode && _tokenizerSteps > 0 && _forecasterSteps == 0 && ForecasterFingerprint() == _untrainedForecaster;

    /// <inheritdoc/>
    internal override bool IsInPreparatoryTrainingPhase
        => _useNativeMode && _options.TokenizerTrainingSteps > 0 && _forecasterSteps == 0;

    /// <inheritdoc/>
    internal override void RequireEnoughTrainingSteps(long plannedSteps)
    {
        if (_useNativeMode && _forecasterSteps == 0 && _options.TokenizerTrainingSteps is int steps && steps > 0
            && _tokenizerSteps + plannedSteps <= steps)
            throw new InvalidOperationException(
                $"This run plans {plannedSteps} training steps, but Kronos trains its tokenizer for the first "
                + $"{nameof(KronosOptions<T>.TokenizerTrainingSteps)} ({steps}) steps and its forecaster after them, so the forecaster would "
                + $"never train. Plan more epochs or lower {nameof(KronosOptions<T>.TokenizerTrainingSteps)}.");
    }

    // A hash of the coarse head's first weights: training or loading the forecaster changes it.
    [AiDotNet.Attributes.ScalarKernel("Hashes 64 values.")]
    private long ForecasterFingerprint()
    {
        var weights = Output.ReferenceParameters().ElementAt(1);
        long hash = 17;
        for (int i = 0; i < Math.Min(64, weights.Length); i++)
            hash = unchecked(hash * 1000003 + ((float)NumOps.ToDouble(weights[i])).GetHashCode());
        return hash;
    }

    /// <summary>
    /// One step of the paper's two training stages (Sec. 3): the tokenizer's reconstruction and code losses, or the
    /// cross-entropy of both codes with the tokenizer frozen. Both losses are added when
    /// <see cref="KronosOptions{T}.TokenizerTrainingSteps"/> is null.
    /// </summary>
    protected override IReadOnlyList<TrainingObjective<T>>? DefineTrainingObjectives(Tensor<T> input, Tensor<T> expectedOutput)
    {
        var (candles, calendar) = TrainingWindow(input, expectedOutput);
        int? tokenizerStage = _options.TokenizerTrainingSteps;
        if (tokenizerStage is int steps && _tokenizerSteps < steps)
        {
            if (_tokenizerSteps == 0) _untrainedForecaster = ForecasterFingerprint();
            return new[]
            {
                new TrainingObjective<T>(new[] { candles }, data => TokenizerLoss(data[0]))
                {
                    Optimizer = _tokenizerOptimizer,
                    Parameters = () => TapeTrainingStep<T>.CollectParameters(Layers.Take(1).ToList()),
                    OnLoss = _ => _tokenizerSteps++,
                },
            };
        }

        var codes = ForecasterBatch(candles, calendar, TrainingRandom);
        if (tokenizerStage is not null)
        {
            return new[]
            {
                new TrainingObjective<T>(codes, ForecasterLoss)
                {
                    Parameters = () => TapeTrainingStep<T>.CollectParameters(Layers.Skip(1).ToList()),
                    OnLoss = _ => _forecasterSteps++,
                },
            };
        }

        return new[]
        {
            new TrainingObjective<T>(
                codes.Concat(new[] { candles }).ToArray(),
                data => Engine.TensorAdd(ForecasterLoss(data.Take(data.Count - 1).ToArray()), TokenizerLoss(data[data.Count - 1])))
            {
                OnLoss = _ =>
                {
                    _tokenizerSteps++;
                    _forecasterSteps++;
                },
            },
        };
    }

    /// <summary>
    /// History and target as one normalized sequence, at most one candle longer than the context, with its calendar.
    /// </summary>
    internal (Tensor<T> Candles, Tensor<T>? Calendar) TrainingWindow(Tensor<T> input, Tensor<T> target)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (target is null) throw new ArgumentNullException(nameof(target));
        using var noGrad = new NoGradScope<T>();
        int batch = input.Rank == 3 ? input.Shape[0] : 1, features = _options.NumCandlestickFeatures;
        if (target.Length == 0 || target.Length % (batch * features) != 0)
            throw new ArgumentException(
                $"The target needs whole candles of {features} features for each of the {batch} series; got {target.Length} values.", nameof(target));
        int horizon = target.Length / (batch * features);
        var (history, calendar) = ReadInput(input, horizon);
        var (mean, deviation) = Statistics(history);
        var candles = Normalize(
            Engine.TensorConcatenate(new[] { history, Engine.Reshape(target.Contiguous(), new[] { batch, horizon, features }) }, 1),
            mean, deviation);
        int length = candles.Shape[1], kept = Math.Min(length, _options.ContextLength + 1);
        return (Window(candles, length - kept, kept), calendar is null ? null : Window(calendar, length - kept, kept));
    }

    /// <summary>
    /// The tokenizer's loss: both reconstructions and the code regularizer, halved as in the released code.
    /// </summary>
    internal Tensor<T> TokenizerLoss(Tensor<T> candles)
    {
        var tokenizer = Tokenizer;
        var latent = tokenizer.Encode(candles);
        var bits = tokenizer.Bits(latent);
        var regularizer = tokenizer.CodeLoss(
            latent, bits, _options.CommitmentWeight, _options.SampleEntropyWeight, _options.CodebookEntropyWeight, _options.EntropyScale);
        var scalar = regularizer.Shape.ToArray();
        var reconstruction = Engine.TensorAdd(
            Engine.Reshape(Reconstruction(tokenizer.DecodeCoarse(bits), candles), scalar),
            Engine.Reshape(Reconstruction(tokenizer.Decode(bits), candles), scalar));
        return Engine.TensorMultiplyScalar(Engine.TensorAdd(reconstruction, regularizer), NumOps.FromDouble(0.5));
    }

    private Tensor<T> Reconstruction(Tensor<T> rebuilt, Tensor<T> candles)
        => _lossFunction is { } chosen
            ? chosen.ComputeTapeLoss(rebuilt, candles)
            : Engine.ReduceMean(Engine.TensorSquare(Engine.TensorSubtract(rebuilt, candles)), new[] { 0, 1, 2 }, false);

    /// <summary>
    /// The forecaster's data for one step: the codes read, the codes to predict, the coarse codes the fine head is conditioned
    /// on, and the calendar when there is one.
    /// </summary>
    /// <remarks>
    /// The conditioning codes are drawn from the model's own prediction, not taken from the target, so training meets the same
    /// errors as sampling (Sec. 3.2). They are drawn in a forward pass of their own, before the step. With
    /// <see cref="KronosOptions{T}.UseTeacherForcing"/> they are the target's.
    /// </remarks>
    internal Tensor<T>[] ForecasterBatch(Tensor<T> candles, Tensor<T>? calendar, Random random)
    {
        using var noGrad = new NoGradScope<T>();
        var (coarse, fine) = Tokenizer.Codes(Tokenizer.Encode(candles));
        int length = coarse.Shape[1] - 1;
        if (length < 1) throw new ArgumentException("Training needs at least two candles, history and target together.", nameof(candles));
        var data = new List<Tensor<T>>
        {
            Window(coarse, 0, length), Window(fine, 0, length), Window(coarse, 1, length), Window(fine, 1, length),
        };
        var dates = calendar is null ? null : Window(calendar, 0, length);
        data.Add(_options.UseTeacherForcing
            ? data[2]
            : DrawPlain(Output.CoarseLogits(States(data[0], data[1], dates)), random, data[0].Shape.ToArray()));
        if (dates is not null) data.Add(dates);
        return data.ToArray();
    }

    // One code per row from the logits as they are, without temperature or cut-offs.
    [AiDotNet.Attributes.ScalarKernel("Draws one code per row on the host; the exponentials dominate.")]
    private Tensor<T> DrawPlain(Tensor<T> logits, Random random, int[] shape)
    {
        int rows = logits.Shape[0], codes = logits.Shape[1];
        var values = logits.ToArray();
        var drawn = new T[rows];
        for (int row = 0; row < rows; row++)
        {
            var scores = new double[codes];
            for (int code = 0; code < codes; code++) scores[code] = NumOps.ToDouble(values[row * codes + code]);
            drawn[row] = NumOps.FromDouble(Pick(Softmax(scores), random.NextDouble()));
        }

        return new Tensor<T>(shape, new Vector<T>(drawn));
    }

    /// <summary>The mean of both codes' cross-entropies, for the data of <see cref="ForecasterBatch"/>.</summary>
    internal Tensor<T> ForecasterLoss(IReadOnlyList<Tensor<T>> data)
    {
        var output = Output;
        var states = States(data[0], data[1], data.Count > 5 ? data[5] : null);
        var conditioned = output.Condition(states, Embedding.EmbedCoarse(data[4]));
        return Engine.TensorMultiplyScalar(
            Engine.TensorAdd(output.CoarseLoss(states, data[2]), output.FineLoss(conditioned, data[3])), NumOps.FromDouble(0.5));
    }

    /// <summary>
    /// The differentiable forward of the forecaster: both codes' logits for every candle of the input, joined on the last axis,
    /// with the fine code conditioned on the input's own next coarse code. Training uses the losses of the two stages instead.
    /// </summary>
    protected override Tensor<T> ForwardNativeForTraining(Tensor<T> input)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        var (history, calendar) = ReadInput(input, _options.ForecastHorizon);
        var (mean, deviation) = Statistics(history);
        int length = history.Shape[1], kept = Math.Min(length, _options.ContextLength);
        var candles = Window(Normalize(history, mean, deviation), length - kept, kept);
        var (coarse, fine) = Tokenizer.Codes(Tokenizer.Encode(candles));
        var states = States(coarse, fine, calendar is null ? null : Window(calendar, length - kept, kept));
        var conditioned = Output.Condition(states, Embedding.EmbedCoarse(coarse));
        var logits = Engine.TensorConcatenate(new[] { Output.CoarseLogits(states), Output.FineLogits(conditioned) }, 1);
        return Engine.Reshape(logits, new[] { coarse.Shape[0], kept, logits.Shape[1] });
    }

    /// <summary>Both stages train on the candles that follow the history.</summary>
    TrainingObjectiveKind ITrainingObjectiveProvider<T>.TrainingObjectiveKind => TrainingObjectiveKind.Supervised;

    /// <summary>The candles after the history are the target as given.</summary>
    Tensor<T> ITrainingObjectiveProvider<T>.ResolveTrainingTarget(Tensor<T> input, Tensor<T> proposedTarget) => proposedTarget;

    /// <summary>
    /// The loss of the stage the next step trains, without dropout and with fixed draws, so that two evaluations of the same
    /// weights agree.
    /// </summary>
    T ITrainingObjectiveProvider<T>.EvaluateTrainingObjective(Tensor<T> input, Tensor<T> target)
        => InInferenceMode(() =>
        {
            using var noGrad = new NoGradScope<T>();
            var (candles, calendar) = TrainingWindow(input, target);
            int? stage = _options.TokenizerTrainingSteps;
            if (stage is int steps && _tokenizerSteps < steps) return TokenizerLoss(candles)[0];
            T forecaster = ForecasterLoss(ForecasterBatch(candles, calendar, RandomHelper.CreateSeededRandom(DefaultSeed)))[0];
            return stage is null ? NumOps.Add(forecaster, TokenizerLoss(candles)[0]) : forecaster;
        });

    #endregion

    #region Metadata and metrics

    /// <inheritdoc/>
    public override ModelMetadata<T> GetModelMetadata() => new()
    {
        AdditionalInfo = new Dictionary<string, object>
        {
            { "NetworkType", "Kronos" },
            { "ContextLength", _options.ContextLength },
            { "ForecastHorizon", _options.ForecastHorizon },
            { "NumCandlestickFeatures", _options.NumCandlestickFeatures },
            { "HiddenDimension", _options.HiddenDimension },
            { "NumLayers", _options.NumLayers },
            { "NumHeads", _options.NumHeads },
            { "CoarseBits", _options.CoarseBits },
            { "FineBits", _options.FineBits },
            { "NumSamples", _options.NumSamples },
            { "ContextStride", _options.ContextStride },
            { "ModelSize", _options.ModelSize.ToString() },
            { "TokenizerSteps", _tokenizerSteps },
            { "ForecasterSteps", _forecasterSteps },
            { "UseNativeMode", _useNativeMode },
            { "ParameterCount", ParameterCount }
        },
        ModelDataProvider = () => _useNativeMode ? this.Serialize() : Array.Empty<byte>()
    };

    /// <inheritdoc/>
    public override Dictionary<string, T> Evaluate(Tensor<T> predictions, Tensor<T> actuals)
    {
        var (mse, mae, _) = MeanSquaredAndAbsoluteError(predictions, actuals);
        return new Dictionary<string, T> { ["MSE"] = mse, ["MAE"] = mae, ["RMSE"] = NumOps.Sqrt(mse) };
    }

    /// <inheritdoc/>
    /// <remarks>
    /// Each feature of each series less its mean, divided by its standard deviation plus 1e-5 and cut to
    /// <see cref="KronosOptions{T}.InputClip"/>, as the forecast normalizes it. Calendar columns are not part of this input.
    /// </remarks>
    public override Tensor<T> ApplyInstanceNormalization(Tensor<T> input)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        int features = input.Rank > 1 ? input.Shape[input.Rank - 1] : _options.NumCandlestickFeatures;
        int batch = input.Rank == 3 ? input.Shape[0] : 1;
        if (features != _options.NumCandlestickFeatures || input.Length == 0 || input.Length % (batch * features) != 0)
            throw new ArgumentException($"Expected whole candles of {_options.NumCandlestickFeatures} features.", nameof(input));
        var candles = Engine.Reshape(input.Contiguous(), new[] { batch, input.Length / (batch * features), features });
        var (mean, deviation) = Statistics(candles);
        return Engine.Reshape(Normalize(candles, mean, deviation), input.Shape.ToArray());
    }

    /// <inheritdoc/>
    public override Dictionary<string, T> GetFinancialMetrics()
    {
        T lastLoss = LastLoss is not null ? LastLoss : NumOps.Zero;
        return new Dictionary<string, T>
        {
            ["ContextLength"] = NumOps.FromDouble(_options.ContextLength),
            ["ForecastHorizon"] = NumOps.FromDouble(_options.ForecastHorizon),
            ["NumCandlestickFeatures"] = NumOps.FromDouble(_options.NumCandlestickFeatures),
            ["HiddenDimension"] = NumOps.FromDouble(_options.HiddenDimension),
            ["NumLayers"] = NumOps.FromDouble(_options.NumLayers),
            ["LastLoss"] = lastLoss
        };
    }

    #endregion
}
