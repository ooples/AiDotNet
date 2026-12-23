using System.IO;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Finance.Base;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.Models;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Engines.Autodiff;
using Microsoft.ML.OnnxRuntime;

namespace AiDotNet.Finance.Forecasting.Foundation;

/// <summary>
/// Timer: a generative pre-trained transformer for time series (Liu et al. 2024).
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// A decoder-only transformer reads the history in patches that do not overlap and predicts the values after every one of
/// them. Training minimizes the squared error of all these predictions at once. A forecast is generated patch by patch: each
/// predicted patch joins the history of the next step.
/// </para>
/// <para>
/// The network, its training loss and its generation follow the released model, thuml/timer-base-84m, whose sizes are the
/// defaults of <see cref="TimerOptions{T}"/>. As in the released code, every step after the first normalizes the newest
/// patches by their own mean and deviation; <see cref="TimerOptions{T}.RenormalizeWholeContext"/> normalizes everything
/// together instead.
/// </para>
/// <para>
/// Several series (<see cref="TimerOptions{T}.NumFeatures"/>) are forecast independently by the same network.
/// </para>
/// <para><b>For Beginners:</b> Timer works like a language model that writes numbers instead of words. It reads your series in
/// pieces and writes the next piece, again and again, until the forecast has the length you asked for.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.OneDimensional,
///     taskType: NeuralNetworkTaskType.Regression,
///     inputSize: 192, outputSize: 24);
/// var options = new TimerOptions&lt;double&gt;
/// {
///     ContextLength = 192, ForecastHorizon = 24, PatchLength = 24, OutputPatchLengths = new[] { 24 },
///     HiddenDimension = 128, IntermediateSize = 256, NumLayers = 2, NumHeads = 4
/// };
/// var model = new Timer&lt;double&gt;(architecture, options);
///
/// var forecast = model.Forecast(history);
/// var longer = model.AutoregressiveForecast(history, 96);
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
[ResearchPaper("Timer: Generative Pre-trained Transformers Are Large Time Series Models", "https://arxiv.org/abs/2402.02368", Year = 2024, Authors = "Yong Liu, Haoran Zhang, Chenyu Li, Xiangdong Huang, Jianmin Wang, Mingsheng Long")]
public partial class Timer<T> : TimeSeriesFoundationModelBase<T>, ITrainingObjectiveProvider<T>
{
    private readonly bool _useNativeMode;
    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _optimizer;

    // As given: null trains the published loss of every patch, anything else trains the forecast.
    private readonly ILossFunction<T>? _lossFunction;
    private readonly TimerOptions<T> _options;

    // Models saved before the released decoder was built do not have this entry, so they are refused on load.
    [RequiredState]
    private int _decoderLayoutVersion = 1;

    [Scratch]
    private int _maskDraws;

    #region Properties

    /// <inheritdoc/>
    public override int SequenceLength => _options.ContextLength;
    /// <inheritdoc/>
    public override int PredictionHorizon => _options.ForecastHorizon;
    /// <inheritdoc/>
    public override int NumFeatures => _options.NumFeatures;
    /// <inheritdoc/>
    public override int PatchSize => _options.PatchLength;
    /// <inheritdoc/>
    public override int Stride => _options.PatchLength;
    /// <inheritdoc/>
    public override bool IsChannelIndependent => true;
    /// <inheritdoc/>
    public override bool UseNativeMode => _useNativeMode;
    /// <summary>The share of values that <see cref="MaskedPretraining"/> hides.</summary>
    public double MaskRatio => _options.MaskRatio;
    /// <inheritdoc/>
    public override int MaxContextLength => _options.ContextLength;
    /// <inheritdoc/>
    public override int MaxPredictionHorizon => _options.ForecastHorizon;
    /// <inheritdoc/>
    public override bool SupportsTraining => _useNativeMode;

    private protected override bool ForwardIsLayerChain => false;

    // One output layer per length, after the decoder.
    private int DecoderLayers => Layers.Count - _options.OutputPatchLengths.Length;

    #endregion

    #region Constructors

    /// <summary>
    /// Creates a Timer model that runs an ONNX file.
    /// </summary>
    /// <param name="architecture">The architecture.</param>
    /// <param name="onnxModelPath">The ONNX file.</param>
    /// <param name="options">The options; the released model's when null.</param>
    /// <param name="optimizer">Unused by an ONNX model.</param>
    /// <param name="lossFunction">Unused by an ONNX model.</param>
    public Timer(
        NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath,
        TimerOptions<T>? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture, lossFunction ?? new MeanSquaredErrorLoss<T>(), 1.0)
    {
        if (string.IsNullOrWhiteSpace(onnxModelPath))
            throw new ArgumentException("ONNX model path cannot be null or empty.", nameof(onnxModelPath));
        if (!File.Exists(onnxModelPath))
            throw new FileNotFoundException($"ONNX model not found: {onnxModelPath}");

        _options = Checked(options);
        Options = _options;
        _useNativeMode = false;
        _lossFunction = lossFunction;
        OnnxModelPath = onnxModelPath;
        OnnxSession = new InferenceSession(onnxModelPath);
        _optimizer = optimizer ?? CreatePaperOptimizer();
    }

    /// <summary>
    /// Creates a Timer model that can be trained.
    /// </summary>
    /// <param name="architecture">The architecture. Its <c>Layers</c>, when given, replace the patch embedding and the
    /// transformer: they map patches <c>[batch, patches, PatchLength]</c> to states <c>[batch, patches, HiddenDimension]</c>.
    /// Without the library's decoder blocks nothing can be remembered between steps, so every step reads and normalizes the
    /// whole context.</param>
    /// <param name="options">The options; the released model's when null.</param>
    /// <param name="optimizer">The optimizer; AdamW with the options' rates when null.</param>
    /// <param name="lossFunction">Null trains the published loss: the squared error after every patch. A loss given here is
    /// minimized on the forecast instead.</param>
    public Timer(
        NeuralNetworkArchitecture<T> architecture,
        TimerOptions<T>? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture, lossFunction ?? new MeanSquaredErrorLoss<T>(), 1.0)
    {
        _options = Checked(options);
        Options = _options;
        _useNativeMode = true;
        _lossFunction = lossFunction;
        _optimizer = optimizer ?? CreatePaperOptimizer();
        InitializeLayers();
    }

    private static TimerOptions<T> Checked(TimerOptions<T>? options)
    {
        var copy = new TimerOptions<T>(options ?? new TimerOptions<T>());
        copy.Validate();
        PublishedDecoderWeights.RefuseSource(copy.Pretrained, "Timer");
        return copy;
    }

    /// <inheritdoc/>
    protected override void InitializeLayers()
    {
        if (!_useNativeMode) return;
        int width = _options.HiddenDimension;
        if (Architecture.Layers is { Count: > 0 } custom)
        {
            Layers.AddRange(custom);
        }
        else
        {
            Layers.Add(new DecoderProjectionLayer<T>(_options.PatchLength, width));
            for (int i = 0; i < _options.NumLayers; i++)
                Layers.Add(new RotaryDecoderBlockLayer<T>(
                    width, _options.NumHeads, _options.IntermediateSize, rootMeanSquareNorm: false,
                    attentionDropout: _options.DropoutRate, residualDropout: 0.0, normalizeAfter: true));
            Layers.Add(new DecoderNormLayer<T>(width));
        }

        foreach (int length in _options.OutputPatchLengths) Layers.Add(new DecoderProjectionLayer<T>(width, length));
    }

    /// <summary>
    /// The published settings for training on a forecasting task: AdamW whose rate is multiplied by
    /// <see cref="TimerOptions{T}.LearningRateDecay"/> after every epoch.
    /// </summary>
    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> CreatePaperOptimizer()
        => new AdamWOptimizer<T, Tensor<T>, Tensor<T>>(
            this,
            new AdamWOptimizerOptions<T, Tensor<T>, Tensor<T>>
            {
                InitialLearningRate = _options.LearningRate,
                WeightDecay = _options.WeightDecay,
                UseAMSGrad = false,
                UseAdaptiveBetas = false,
                EnableGradientClipping = false,
                LearningRateScheduler = new AiDotNet.LearningRateSchedulers.ExponentialLRScheduler(
                    _options.LearningRate, _options.LearningRateDecay),
                SchedulerStepMode = AiDotNet.LearningRateSchedulers.SchedulerStepMode.StepPerEpoch
            });

    /// <summary>Loads the released checkpoint, whose sizes the options must match.</summary>
    internal void LoadPublishedWeights(ModelLoading.TorchTensorSource source)
        => PublishedDecoderWeights.Load(source,
            PublishedDecoderWeights.Timer(_options.NumLayers, _options.OutputPatchLengths.Length),
            Layers.SelectMany(layer => layer switch
            {
                DecoderProjectionLayer<T> projection => projection.ReferenceParameters(),
                RotaryDecoderBlockLayer<T> block => block.ReferenceParameters(),
                DecoderNormLayer<T> norm => norm.ReferenceParameters(),
                _ => throw new InvalidOperationException("A Timer with layers given by the caller cannot load the released checkpoint."),
            }));

    #endregion

    #region Forecasting

    /// <inheritdoc/>
    protected override Tensor<T> PredictCore(Tensor<T> input) => ForecastCore(input, null);

    /// <inheritdoc/>
    /// <remarks>The history may have any length of at least one patch, so only the number of series is fixed.</remarks>
    public override ModelInputShapeConstraint GetInputShapeConstraint()
        => new(MinimumRank: 1, MinimumElementCount: 0, MaximumRank: 3, ExactAxisSizes: new[] { 0, 0, _options.NumFeatures });

    /// <inheritdoc/>
    protected override Tensor<T> ForecastCore(Tensor<T> historicalData, double[]? quantiles)
    {
        RejectQuantiles(quantiles);
        return Forecast(historicalData, _options.ForecastHorizon);
    }

    /// <inheritdoc/>
    public override Tensor<T> AutoregressiveForecast(Tensor<T> input, int steps)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (steps <= 0) throw new ArgumentOutOfRangeException(nameof(steps), steps, "The number of steps must be positive.");
        return InInferenceMode(() => Forecast(input, steps));
    }

    private Tensor<T> Forecast(Tensor<T> history, int horizon)
    {
        if (!_useNativeMode)
        {
            if (horizon != _options.ForecastHorizon)
                throw new NotSupportedException($"This ONNX Timer forecasts {_options.ForecastHorizon} steps.");
            return ForecastOnnx(history);
        }

        using var noGrad = new NoGradScope<T>();
        // The caller's arena keeps every buffer until the call returns; generation makes many that are dead after one step.
        using var noArena = AiDotNet.Tensors.Helpers.TensorArena.Suspend();
        return Generate(history, horizon);
    }

    /// <summary>
    /// The forecast in the layout of the history: <c>[horizon]</c> or <c>[batch, horizon]</c>, with a last axis of
    /// <c>NumFeatures</c> when the model reads several series.
    /// </summary>
    private Tensor<T> Generate(Tensor<T> history, int horizon)
    {
        var known = WholePatches(Rows(history, nameof(history)));
        int rows = known.Shape[0], patch = _options.PatchLength;
        var blocks = Layers.OfType<RotaryDecoderBlockLayer<T>>().ToArray();
        bool cached = !_options.RenormalizeWholeContext && blocks.Length == _options.NumLayers && DecoderLayers == blocks.Length + 2;
        var window = _options.ContextStride == 0
            ? new StepWindow(int.MaxValue, 1)
            : new StepWindow(_options.ContextLength / patch, _options.ContextStride / patch);
        int total = known.Shape[1] / patch + (horizon - 1) / patch;
        var session = new RotaryDecodeSession<T>(
            blocks, _options.ContextStride == 0 ? total : Math.Min(total, _options.ContextLength / patch));

        var parts = new List<Tensor<T>>();
        int read = 0;
        for (int done = 0; done < horizon;)
        {
            int patches = known.Shape[1] / patch;
            window.Advance(patches);
            int first = cached && window.Continues ? read : window.Start;
            read = patches;
            var values = Engine.TensorNarrow(known, 1, first * patch, (patches - first) * patch).Contiguous();
            // What a step reads is normalized by its own statistics, as in the released code.
            var (mean, deviation) = Statistics(values);
            var hidden = Patches(Normalize(values, mean, deviation));
            if (cached)
                hidden = Layers[DecoderLayers - 1].Forward(session.Run(Layers[0].Forward(hidden), window));
            else
                hidden = Encode(hidden);

            int head = HeadFor(horizon - done);
            int steps = Math.Min(_options.OutputPatchLengths[head], horizon - done);
            var last = Engine.TensorNarrow(hidden, 1, hidden.Shape[1] - 1, 1).Contiguous();
            var predicted = Engine.Reshape(
                Layers[DecoderLayers + head].Forward(last), new[] { rows, _options.OutputPatchLengths[head] });
            if (steps < predicted.Shape[1]) predicted = Engine.TensorNarrow(predicted, 1, 0, steps).Contiguous();
            predicted = Engine.TensorAdd(Engine.TensorMultiply(predicted, deviation), mean);
            parts.Add(predicted);
            done += steps;
            if (done < horizon) known = Engine.TensorConcatenate(new[] { known, predicted }, 1);
        }

        return InHistoryLayout(parts.Count == 1 ? parts[0] : Engine.TensorConcatenate(parts.ToArray(), 1), history);
    }

    // The longest output that still fits, or the shortest one, cut, when none does.
    private int HeadFor(int remaining)
    {
        int head = 0;
        while (head + 1 < _options.OutputPatchLengths.Length && _options.OutputPatchLengths[head + 1] <= remaining) head++;
        return head;
    }

    // Without a batch axis: [length], [length, 1] and, for several series, [length, NumFeatures].
    private bool IsSingle(Tensor<T> input)
        => input.Rank == 1 || (input.Rank == 2 && (_options.NumFeatures > 1 || input.Shape[1] == 1));

    /// <summary>One row per series: <c>[batch * NumFeatures, length]</c>.</summary>
    private Tensor<T> Rows(Tensor<T> input, string name)
    {
        int features = _options.NumFeatures;
        bool fits = input.Length > 0 && input.Rank switch
        {
            1 => features == 1,
            2 => features == 1 || input.Shape[1] == features,
            3 => input.Shape[2] == features,
            _ => false,
        };
        if (!fits)
            throw new ArgumentException(
                $"Timer reads [length, {features}] or [batch, length, {features}], and [length] or [batch, length] for one series; "
                + $"got [{string.Join(", ", input.Shape.ToArray())}].", name);
        int batch = IsSingle(input) ? 1 : input.Shape[0], length = input.Length / batch / features;
        if (features == 1) return Engine.Reshape(input.Contiguous(), new[] { batch, length });
        var bySeries = Engine.TensorPermute(Engine.Reshape(input.Contiguous(), new[] { batch, length, features }), new[] { 0, 2, 1 });
        return Engine.Reshape(bySeries.Contiguous(), new[] { batch * features, length });
    }

    private Tensor<T> InHistoryLayout(Tensor<T> rows, Tensor<T> history)
    {
        int features = _options.NumFeatures, steps = rows.Shape[1], batch = rows.Shape[0] / features;
        bool single = IsSingle(history);
        if (features == 1) return single ? Engine.Reshape(rows, new[] { steps }) : rows;
        var byStep = Engine.TensorPermute(Engine.Reshape(rows, new[] { batch, features, steps }), new[] { 0, 2, 1 }).Contiguous();
        return single ? Engine.Reshape(byStep, new[] { steps, features }) : byStep;
    }

    /// <summary>The newest values that fill whole patches within the context length.</summary>
    private Tensor<T> WholePatches(Tensor<T> rows)
    {
        int length = rows.Shape[1], patch = _options.PatchLength;
        int kept = Math.Min(length, _options.ContextLength) / patch * patch;
        if (kept == 0)
            throw new ArgumentException($"Timer needs a history of at least one patch of {patch} values; got {length}.");
        return kept == length ? rows : Engine.TensorNarrow(rows, 1, length - kept, kept).Contiguous();
    }

    private Tensor<T> Patches(Tensor<T> rows)
        => Engine.Reshape(rows, new[] { rows.Shape[0], rows.Shape[1] / _options.PatchLength, _options.PatchLength });

    /// <summary>The decoder's state at every patch of normalized values, <c>[rows, patches, HiddenDimension]</c>.</summary>
    internal Tensor<T> Encode(Tensor<T> patches)
    {
        var hidden = patches;
        for (int i = 0; i < DecoderLayers; i++) hidden = Layers[i].Forward(hidden);
        return hidden;
    }

    /// <summary>
    /// Mean and sample standard deviation of each row, constants for the gradient. A constant row, which the released code
    /// would divide by zero, has the deviation 1.
    /// </summary>
    [AiDotNet.Attributes.ScalarKernel("Replaces the zero deviations of a few rows; the reductions run on the engine.")]
    private (Tensor<T> Mean, Tensor<T> Deviation) Statistics(Tensor<T> rows)
    {
        using var noGrad = new NoGradScope<T>();
        int count = rows.Shape[1];
        var mean = Engine.ReduceMean(rows, new[] { 1 }, true);
        var variance = Engine.ReduceMean(Engine.TensorSquare(Engine.TensorSubtract(rows, mean)), new[] { 1 }, true);
        var deviation = Engine.TensorSqrt(
            Engine.TensorMultiplyScalar(variance, NumOps.FromDouble(count / (double)Math.Max(count - 1, 1)))).Clone();
        var values = deviation.AsWritableSpan();
        for (int i = 0; i < values.Length; i++)
            if (NumOps.Equals(values[i], NumOps.Zero)) values[i] = NumOps.One;
        return (mean, deviation);
    }

    private Tensor<T> Normalize(Tensor<T> rows, Tensor<T> mean, Tensor<T> deviation)
        => Engine.TensorDivide(Engine.TensorSubtract(rows, mean), deviation);

    #endregion

    #region Training

    /// <summary>
    /// The forecast with gradients. A loss given to the constructor trains it; the published training uses the loss of every
    /// patch instead.
    /// </summary>
    protected override Tensor<T> ForwardNativeForTraining(Tensor<T> input)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        return Generate(input, _options.ForecastHorizon);
    }

    /// <summary>
    /// The published loss: every patch predicts the values after it. History and target form one series, normalized by the
    /// history as when forecasting.
    /// </summary>
    protected override IReadOnlyList<Training.TrainingObjective<T>>? DefineTrainingObjectives(Tensor<T> input, Tensor<T> expectedOutput)
    {
        // A loss of the caller's choosing trains the forecast through the standard step.
        if (_lossFunction is not null) return null;
        return new[] { new Training.TrainingObjective<T>(PatchBatch(input, expectedOutput), PatchLoss) };
    }

    private Tensor<T>[] PatchBatch(Tensor<T> input, Tensor<T> target)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (target is null) throw new ArgumentNullException(nameof(target));
        using var noGrad = new NoGradScope<T>();
        var history = WholePatches(Rows(input, nameof(input)));
        // A single series may come with a target of any shape that has its values.
        var future = _options.NumFeatures == 1 && history.Shape[0] == 1 && target.Length > 0
            ? Engine.Reshape(target.Contiguous(), new[] { 1, target.Length })
            : Rows(target, nameof(target));
        if (future.Shape[0] != history.Shape[0])
            throw new ArgumentException(
                $"The target holds {future.Shape[0]} series and the history {history.Shape[0]}.", nameof(target));
        var (mean, deviation) = Statistics(history);
        return PatchBatch(Normalize(Engine.TensorConcatenate(new[] { history, future }, 1), mean, deviation));
    }

    /// <summary>
    /// The data of one step from normalized series <c>[rows, length]</c>: the patches that have a value after them, then for
    /// each output length the values after every patch and the weight of each, 0 past the end of the series.
    /// </summary>
    internal Tensor<T>[] PatchBatch(Tensor<T> known)
    {
        using var noGrad = new NoGradScope<T>();
        int rows = known.Shape[0], length = known.Shape[1], patch = _options.PatchLength;
        int patches = (length - 1) / patch;
        int longest = _options.OutputPatchLengths[_options.OutputPatchLengths.Length - 1];
        var extended = Engine.TensorConcatenate(new[] { known, new Tensor<T>(new[] { rows, longest }) }, 1);
        var data = new List<Tensor<T>> { Patches(Engine.TensorNarrow(known, 1, 0, patches * patch).Contiguous()) };
        foreach (int output in _options.OutputPatchLengths)
        {
            var positions = Enumerable.Range(1, patches).SelectMany(i => Enumerable.Range(i * patch, output)).ToArray();
            double share = 1.0 / (rows * (double)positions.Count(position => position < length));
            var index = new Tensor<int>(new[] { positions.Length }, new Vector<int>(positions));
            data.Add(Engine.Reshape(Engine.TensorIndexSelect(extended, index, 1), new[] { rows, patches, output }));
            var weights = new Tensor<T>(new[] { 1, patches, output }, new Vector<T>(positions
                .Select(position => NumOps.FromDouble(position < length ? share : 0.0)).ToArray()));
            data.Add(Engine.TensorTile(weights, new[] { rows, 1, 1 }));
        }

        return data.ToArray();
    }

    /// <summary>The mean squared error of every output length, averaged over the lengths.</summary>
    internal Tensor<T> PatchLoss(IReadOnlyList<Tensor<T>> data)
    {
        var hidden = Encode(data[0]);
        int heads = _options.OutputPatchLengths.Length;
        Tensor<T>? sum = null;
        for (int head = 0; head < heads; head++)
        {
            var error = Engine.TensorSubtract(Layers[DecoderLayers + head].Forward(hidden), data[1 + 2 * head]);
            var weighted = Engine.TensorMultiply(Engine.TensorSquare(error), data[2 + 2 * head]);
            var loss = Engine.ReduceSum(weighted, new[] { 0, 1, 2 }, false);
            sum = sum is null ? loss : Engine.TensorAdd(sum, loss);
        }

        if (sum is null) throw new InvalidOperationException("Timer has no output layer.");
        return heads == 1 ? sum : Engine.TensorMultiplyScalar(sum, NumOps.FromDouble(1.0 / heads));
    }

    /// <summary>Predicting later values from earlier ones is a supervised task, whichever loss trains it.</summary>
    TrainingObjectiveKind ITrainingObjectiveProvider<T>.TrainingObjectiveKind => TrainingObjectiveKind.Supervised;

    /// <summary>The values after the history are the target as given.</summary>
    Tensor<T> ITrainingObjectiveProvider<T>.ResolveTrainingTarget(Tensor<T> input, Tensor<T> proposedTarget) => proposedTarget;

    /// <summary>The loss that training minimizes, without dropout.</summary>
    T ITrainingObjectiveProvider<T>.EvaluateTrainingObjective(Tensor<T> input, Tensor<T> target)
        => InInferenceMode(() =>
        {
            using var noGrad = new NoGradScope<T>();
            return _lossFunction is { } chosen
                ? chosen.ComputeLoss(ForwardNativeForTraining(input), target)
                : PatchLoss(PatchBatch(input, target))[0];
        });

    /// <summary>
    /// The forecast from a history with hidden values.
    /// </summary>
    /// <param name="input">The history.</param>
    /// <param name="mask">1 for a value to keep and 0 for one to hide, in the shape of the history. When null, a random
    /// <see cref="TimerOptions{T}.MaskRatio"/> of the values is hidden, differently at every call.</param>
    /// <returns>The forecast, in the layout of <c>Predict</c>.</returns>
    public Tensor<T> MaskedPretraining(Tensor<T> input, Tensor<T>? mask = null)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (!_useNativeMode) throw new InvalidOperationException("Masked pre-training needs a native model, not an ONNX file.");
        if (mask is not null && mask.Length != input.Length)
            throw new ArgumentException($"The mask has {mask.Length} values and the input {input.Length}.", nameof(mask));
        var keep = mask is null ? RandomMask(input) : Engine.Reshape(mask.Contiguous(), input.Shape.ToArray());
        return ForwardNativeForTraining(Engine.TensorMultiply(input.Contiguous(), keep));
    }

    private Tensor<T> RandomMask(Tensor<T> input)
    {
        // With a seed the masks are reproducible but still differ from call to call.
        var random = _options.Seed is int seed
            ? RandomHelper.CreateSeededRandom(unchecked(seed + _maskDraws++))
            : RandomHelper.CreateSecureRandom();
        return new Tensor<T>(input.Shape.ToArray(), new Vector<T>(Enumerable.Range(0, input.Length)
            .Select(_ => random.NextDouble() >= _options.MaskRatio ? NumOps.One : NumOps.Zero).ToArray()));
    }

    #endregion

    #region Metadata and metrics

    /// <inheritdoc/>
    public override ModelMetadata<T> GetModelMetadata() => new()
    {
        AdditionalInfo = new Dictionary<string, object>
        {
            { "NetworkType", "Timer" },
            { "ContextLength", _options.ContextLength },
            { "ForecastHorizon", _options.ForecastHorizon },
            { "PatchLength", _options.PatchLength },
            { "OutputPatchLengths", string.Join(",", _options.OutputPatchLengths) },
            { "HiddenDimension", _options.HiddenDimension },
            { "IntermediateSize", _options.IntermediateSize },
            { "NumLayers", _options.NumLayers },
            { "NumHeads", _options.NumHeads },
            { "NumFeatures", _options.NumFeatures },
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
    /// <remarks>Each series less its mean, divided by its sample standard deviation, as a forecast normalizes it.</remarks>
    public override Tensor<T> ApplyInstanceNormalization(Tensor<T> input)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        var rows = Rows(input, nameof(input));
        var (mean, deviation) = Statistics(rows);
        return Engine.Reshape(InHistoryLayout(Normalize(rows, mean, deviation), input), input.Shape.ToArray());
    }

    /// <inheritdoc/>
    public override Dictionary<string, T> GetFinancialMetrics()
    {
        T lastLoss = LastLoss is not null ? LastLoss : NumOps.Zero;
        return new Dictionary<string, T>
        {
            ["ContextLength"] = NumOps.FromDouble(_options.ContextLength),
            ["ForecastHorizon"] = NumOps.FromDouble(_options.ForecastHorizon),
            ["PatchLength"] = NumOps.FromDouble(_options.PatchLength),
            ["HiddenDimension"] = NumOps.FromDouble(_options.HiddenDimension),
            ["NumLayers"] = NumOps.FromDouble(_options.NumLayers),
            ["MaskRatio"] = NumOps.FromDouble(_options.MaskRatio),
            ["LastLoss"] = lastLoss
        };
    }

    #endregion
}
