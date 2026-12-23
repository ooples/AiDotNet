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
using AiDotNet.Tensors.Engines.Autodiff;
using Microsoft.ML.OnnxRuntime;

namespace AiDotNet.Finance.Forecasting.Foundation;

/// <summary>
/// Sundial: a generative foundation model for time series (Liu et al. 2025).
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// A decoder-only transformer reads the history in patches. A small flow-matching network, conditioned on the last patch's
/// state, turns random noise into a possible future, so every draw is another path. Training minimizes the flow loss at
/// every patch.
/// </para>
/// <para>
/// A forecast is the median of <see cref="SundialOptions{T}.NumSamples"/> sampled paths, and the requested quantiles are read
/// from the same paths. The draws are seeded by the options' <c>Seed</c> (42 when unset), so a repeated call returns the same
/// forecast. A horizon longer than <see cref="SundialOptions{T}.PredictionLength"/> is reached by appending the median and
/// sampling again.
/// </para>
/// <para>
/// The input is one series: <c>[length]</c>, <c>[batch, length]</c> or <c>[batch, length, 1]</c>, of any length. Only the last
/// <see cref="SundialOptions{T}.ContextLength"/> values are read. The output is <c>[horizon]</c> or <c>[batch, horizon]</c>,
/// with a last axis of quantiles when they are requested.
/// </para>
/// <para><b>For Beginners:</b> Instead of a single answer, Sundial imagines several plausible futures and summarizes them.
/// Where they agree the forecast is certain; where they spread out it is not, and the quantiles show by how much.</para>
/// <para>
/// <b>Reference:</b> Liu et al., "Sundial: A Family of Highly Capable Time Series Foundation Models", 2025.
/// https://arxiv.org/abs/2502.00816
/// </para>
/// </remarks>
/// <example>
/// <code>
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.OneDimensional,
///     taskType: NeuralNetworkTaskType.Regression,
///     inputSize: 512, outputSize: 24);
/// var options = new SundialOptions&lt;double&gt;
/// {
///     ContextLength = 512, ForecastHorizon = 24, PredictionLength = 24,
///     HiddenDimension = 128, NumLayers = 2, NumHeads = 4, IntermediateSize = 256
/// };
/// var model = new Sundial&lt;double&gt;(architecture, options);
///
/// // The median path, then an 80 percent interval.
/// var forecast = model.Forecast(history);
/// var interval = model.Forecast(history, new[] { 0.1, 0.9 });
/// </code>
/// </example>
[ModelDomain(ModelDomain.Finance)]
[ModelDomain(ModelDomain.TimeSeries)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.Transformer)]
[ModelCategory(ModelCategory.FoundationModel)]
[ModelTask(ModelTask.Forecasting)]
[ModelComplexity(ModelComplexity.High)]
[ResearchPaper("Sundial: A Family of Highly Capable Time Series Foundation Models", "https://arxiv.org/abs/2502.00816", Year = 2025, Authors = "Yong Liu, Guo Qin, Zhiyuan Shi, Zhi Chen, Caiyin Yang, Xiangdong Huang, Jianmin Wang, Mingsheng Long")]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[PaperOptimizer(OptimizerKind.AdamW,
                Source = "Liu et al. 2025, Sec. 4: the AdamW optimizer is employed for model "
                        + "optimization. The paper states no learning rate, batch size or schedule in "
                        + "its training description, so none is declared.")]
public partial class Sundial<T> : TimeSeriesFoundationModelBase<T>, ITrainingObjectiveProvider<T>
{
    private const int DefaultSeed = 42;

    // Added to the standard deviation, as in the released generation code.
    private const double DeviationOffset = 1e-5;

    private readonly bool _useNativeMode;
    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _optimizer;

    // As given: null trains the published flow loss, anything else trains the point forecast.
    private readonly ILossFunction<T>? _lossFunction;
    private readonly SundialOptions<T> _options;

    // Models saved before the flow-matching network existed do not have this entry, so they are refused on load.
    [RequiredState]
    private int _flowLayoutVersion = 1;

    private Random? _trainingRandom;

    #region Properties

    /// <inheritdoc/>
    public override int SequenceLength => _options.ContextLength;
    /// <inheritdoc/>
    public override int PredictionHorizon => _options.ForecastHorizon;
    /// <inheritdoc/>
    public override int NumFeatures => 1;
    /// <inheritdoc/>
    public override int PatchSize => _options.PatchLength;
    /// <inheritdoc/>
    public override int Stride => _options.PatchLength;
    /// <inheritdoc/>
    public override bool IsChannelIndependent => true;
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

    private protected override bool ForwardIsLayerChain => false;

    private Random TrainingRandom => _trainingRandom ??= _options.Seed is int seed
        ? RandomHelper.CreateSeededRandom(seed)
        : RandomHelper.CreateSecureRandom();

    private SundialFlowNetworkLayer<T> FlowNetwork
        => Layers.Count > 0 && Layers[Layers.Count - 1] is SundialFlowNetworkLayer<T> network
            ? network
            : throw new InvalidOperationException("Sundial's last layer must be its flow-matching network.");

    #endregion

    #region Constructors

    /// <summary>
    /// Creates a Sundial model using a pretrained ONNX model.
    /// </summary>
    public Sundial(
        NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath,
        SundialOptions<T>? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture, lossFunction ?? new MeanSquaredErrorLoss<T>(), 1.0)
    {
        if (string.IsNullOrWhiteSpace(onnxModelPath))
            throw new ArgumentException("ONNX model path cannot be null or empty.", nameof(onnxModelPath));
        if (!File.Exists(onnxModelPath))
            throw new FileNotFoundException($"ONNX model not found: {onnxModelPath}");

        _options = new SundialOptions<T>(options ?? new SundialOptions<T>());
        _options.Validate();
        Options = _options;
        _useNativeMode = false;
        _lossFunction = lossFunction;
        OnnxModelPath = onnxModelPath;
        OnnxSession = new InferenceSession(onnxModelPath);
        _optimizer = optimizer ?? CreateRecipeOptimizer();
    }

    /// <summary>
    /// Creates a Sundial model in native mode for training or fine-tuning.
    /// </summary>
    /// <param name="architecture">The architecture. Its <c>Layers</c>, when given, replace the patch embedding and the
    /// transformer: they map patches with their masks <c>[batch, patches, 2 * PatchLength]</c> to states
    /// <c>[batch, patches, HiddenDimension]</c>.</param>
    /// <param name="options">The options; the published base model when null.</param>
    /// <param name="optimizer">The optimizer; AdamW, as in the paper, when null.</param>
    /// <param name="lossFunction">Null trains the published flow loss. A loss given here is minimized on the average of the
    /// sampled paths instead, which gives up the trained distribution.</param>
    public Sundial(
        NeuralNetworkArchitecture<T> architecture,
        SundialOptions<T>? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture, lossFunction ?? new MeanSquaredErrorLoss<T>(), 1.0)
    {
        _options = new SundialOptions<T>(options ?? new SundialOptions<T>());
        _options.Validate();
        Options = _options;
        _useNativeMode = true;
        _lossFunction = lossFunction;
        _optimizer = optimizer ?? CreateRecipeOptimizer();
        InitializeLayers();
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
            Layers.Add(new SundialPatchEmbeddingLayer<T>(_options.PatchLength, _options.IntermediateSize, width, _options.DropoutRate));
            for (int i = 0; i < _options.NumLayers; i++)
                Layers.Add(new RotaryDecoderBlockLayer<T>(
                    width, _options.NumHeads, _options.IntermediateSize, rootMeanSquareNorm: false,
                    attentionDropout: _options.DropoutRate, residualDropout: 0.0));
            Layers.Add(new DecoderNormLayer<T>(width));
        }

        Layers.Add(new SundialFlowNetworkLayer<T>(
            _options.PredictionLength, width, _options.FlowLossDimension ?? width, _options.FlowLossDepth));
    }

    /// <summary>Loads the released checkpoint, whose sizes the options must match.</summary>
    internal void LoadPublishedWeights(ModelLoading.TorchTensorSource source)
        => PublishedDecoderWeights.Load(source, PublishedDecoderWeights.Sundial(_options.NumLayers, _options.FlowLossDepth),
            Layers.SelectMany(layer => layer switch
            {
                SundialPatchEmbeddingLayer<T> embedding => embedding.ReferenceParameters(),
                RotaryDecoderBlockLayer<T> block => block.ReferenceParameters(),
                DecoderNormLayer<T> norm => norm.ReferenceParameters(),
                SundialFlowNetworkLayer<T> network => network.ReferenceParameters(),
                _ => throw new InvalidOperationException("A Sundial with layers given by the caller cannot load the released checkpoint."),
            }));

    #endregion

    #region Forecasting

    /// <inheritdoc/>
    protected override Tensor<T> PredictCore(Tensor<T> input) => Forecast(input, null);

    /// <inheritdoc/>
    /// <remarks>The history may have any length, so only the single value per step is fixed.</remarks>
    public override ModelInputShapeConstraint GetInputShapeConstraint()
        => new(MinimumRank: 1, MinimumElementCount: 0, MaximumRank: 3, ExactAxisSizes: new[] { 0, 0, 1 });

    /// <inheritdoc/>
    /// <remarks>
    /// The median of the sampled paths, or the requested quantiles of them. Each quantile must lie strictly between 0 and 1.
    /// </remarks>
    protected override Tensor<T> ForecastCore(Tensor<T> historicalData, double[]? quantiles)
        => Sample(historicalData, _options.ForecastHorizon, quantiles);

    /// <inheritdoc/>
    /// <remarks>The median path of the requested length, continued past the trained prediction length as needed.</remarks>
    public override Tensor<T> AutoregressiveForecast(Tensor<T> input, int steps)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (steps <= 0) throw new ArgumentOutOfRangeException(nameof(steps), steps, "The number of steps must be positive.");
        return InInferenceMode(() => Sample(input, steps, null));
    }

    private Tensor<T> Sample(Tensor<T> history, int horizon, double[]? quantiles)
    {
        // One stream for all rounds and the same draws for every series, so a row's forecast does not depend on its batch.
        var random = RandomHelper.CreateSeededRandom(_options.Seed ?? DefaultSeed);
        return Sample(history, horizon, quantiles, () => Noise(random));
    }

    /// <summary>The forecast from the given noise, <c>[NumSamples, PredictionLength]</c> per round.</summary>
    internal Tensor<T> Sample(Tensor<T> history, int horizon, double[]? quantiles, Func<Tensor<T>> nextNoise)
    {
        bool wantsQuantiles = quantiles is { Length: > 0 };
        if (!_useNativeMode)
        {
            if (wantsQuantiles)
                throw new NotSupportedException("An ONNX Sundial returns its point forecast only; build the model natively for quantiles.");
            var forecast = ForecastOnnx(history);
            if (horizon != _options.ForecastHorizon)
                throw new NotSupportedException($"This ONNX Sundial forecasts {_options.ForecastHorizon} steps.");
            return forecast;
        }

        double[] levels = quantiles is { Length: > 0 } ? quantiles : new[] { 0.5 };
        ForecastQuantiles<T>.ValidateLevels(levels);
        using var noGrad = new NoGradScope<T>();
        // The caller's arena keeps every buffer until the call returns; sampling makes many that are dead after one step.
        using var noArena = AiDotNet.Tensors.Helpers.TensorArena.Suspend();
        var series = SeriesRows(history, nameof(history));
        var (mean, deviation) = Statistics(series);
        // The released code continues from torch's median, which for an even number of paths is the lower of the middle two.
        int count = _options.NumSamples;
        var median = new[] { count > 1 ? (count - 1) / 2 / (double)(count - 1) : 0.5 };
        var parts = new List<Tensor<T>>();
        var context = Normalize(series, mean, deviation);
        for (int done = 0; done < horizon; done += _options.PredictionLength)
        {
            int steps = Math.Min(_options.PredictionLength, horizon - done);
            var paths = Engine.TensorNarrow(SamplePaths(context, nextNoise()), 1, 0, steps).Contiguous();
            parts.Add(ForecastQuantiles<T>.OfSamples(paths, levels));
            if (done + steps < horizon)
            {
                var continuation = Engine.Reshape(ForecastQuantiles<T>.OfSamples(paths, median), new[] { context.Shape[0], steps });
                context = LastValues(Engine.TensorConcatenate(new[] { context, continuation }, 1));
            }
        }

        var normalized = parts.Count == 1 ? parts[0] : Engine.TensorConcatenate(parts.ToArray(), 1);
        int batch = series.Shape[0];
        var result = Denormalize(
            Engine.Reshape(normalized, new[] { batch, horizon * levels.Length }), mean, deviation);
        return Engine.Reshape(result, OutputShape(history, batch, horizon, wantsQuantiles ? levels.Length : 0));
    }

    private static int[] OutputShape(Tensor<T> input, int batch, int horizon, int levels)
    {
        var shape = new List<int>();
        if (!IsSingleSeries(input)) shape.Add(batch);
        shape.Add(horizon);
        if (levels > 0) shape.Add(levels);
        return shape.ToArray();
    }

    // [length] and [length, 1] are one series.
    private static bool IsSingleSeries(Tensor<T> input) => input.Rank == 1 || (input.Rank == 2 && input.Shape[1] == 1);

    private Tensor<T> SeriesRows(Tensor<T> input, string name)
    {
        bool fits = input.Length > 0 && (input.Rank is 1 or 2 || (input.Rank == 3 && input.Shape[2] == 1));
        if (!fits)
            throw new ArgumentException(
                $"Sundial reads one series, [length], [batch, length] or [batch, length, 1]; got [{string.Join(", ", input.Shape.ToArray())}].", name);
        int batch = IsSingleSeries(input) ? 1 : input.Shape[0];
        return LastValues(Engine.Reshape(input.Contiguous(), new[] { batch, input.Length / batch }));
    }

    private Tensor<T> LastValues(Tensor<T> series)
    {
        int length = series.Shape[1], kept = _options.ContextLength;
        return length <= kept ? series : Engine.TensorNarrow(series, 1, length - kept, kept).Contiguous();
    }

    // Constants for the gradient, as in the released code.
    private (Tensor<T> Mean, Tensor<T> Deviation) Statistics(Tensor<T> series)
    {
        using var noGrad = new NoGradScope<T>();
        var mean = Engine.ReduceMean(series, new[] { 1 }, true);
        var variance = Engine.ReduceMean(Engine.TensorSquare(Engine.TensorSubtract(series, mean)), new[] { 1 }, true);
        return (mean, Engine.TensorAddScalar(Engine.TensorSqrt(variance), NumOps.FromDouble(DeviationOffset)));
    }

    private Tensor<T> Normalize(Tensor<T> rows, Tensor<T> mean, Tensor<T> deviation)
        => Engine.TensorDivide(Engine.TensorSubtract(rows, mean), deviation);

    private Tensor<T> Denormalize(Tensor<T> rows, Tensor<T> mean, Tensor<T> deviation)
        => Engine.TensorAdd(Engine.TensorMultiply(rows, deviation), mean);

    /// <summary>Patches with their masks <c>[batch, patches, 2 * PatchLength]</c>; a short first patch is filled on the left.</summary>
    private Tensor<T> Patches(Tensor<T> series)
    {
        int batch = series.Shape[0], length = series.Shape[1], patch = _options.PatchLength;
        int padding = (patch - length % patch) % patch;
        var observed = Engine.TensorOnesLike(series);
        if (padding > 0)
        {
            var filler = new Tensor<T>(new[] { batch, padding });
            series = Engine.TensorConcatenate(new[] { filler, series }, 1);
            observed = Engine.TensorConcatenate(new[] { filler, observed }, 1);
        }

        var shape = new[] { batch, (length + padding) / patch, patch };
        return Engine.TensorConcatenate(new[] { Engine.Reshape(series, shape), Engine.Reshape(observed, shape) }, 2);
    }

    /// <summary>The decoder's state at every patch, <c>[batch, patches, HiddenDimension]</c>.</summary>
    internal Tensor<T> Encode(Tensor<T> patches)
    {
        var hidden = patches;
        for (int i = 0; i < Layers.Count - 1; i++) hidden = Layers[i].Forward(hidden);
        return hidden;
    }

    private Tensor<T> Noise(Random random)
        => DecoderOps<T>.Normal(new[] { _options.NumSamples, _options.PredictionLength }, 1.0, random);

    /// <summary>
    /// Sampled continuations of normalized series <c>[batch, length]</c>: <c>[batch, PredictionLength, samples]</c>, by Euler
    /// steps from the noise <c>[samples, PredictionLength]</c> at time 0 to the forecast at time 1.
    /// </summary>
    internal Tensor<T> SamplePaths(Tensor<T> series, Tensor<T> noise)
    {
        int batch = series.Shape[0], count = noise.Shape[0], width = _options.PredictionLength;
        int rows = batch * count;
        var network = FlowNetwork;
        var hidden = Encode(Patches(series));
        int patches = hidden.Shape[1], modelWidth = _options.HiddenDimension;
        var condition = network.EmbedCondition(
            Engine.Reshape(Engine.TensorNarrow(hidden, 1, patches - 1, 1), new[] { batch, modelWidth }));
        int embedded = condition.Shape[1];
        condition = Engine.Reshape(
            Engine.TensorTile(Engine.Reshape(condition, new[] { batch, 1, embedded }), new[] { 1, count, 1 }), new[] { rows, embedded });

        var start = batch == 1 ? noise : Engine.TensorTile(noise, new[] { batch, 1 });
        var state = start;
        int steps = _options.NumSamplingSteps;
        bool predictsSample = _options.FlowPrediction == FlowPredictionTarget.Sample;
        for (int step = 0; step < steps; step++)
        {
            var time = DecoderOps<T>.Constant(new[] { rows, 1 }, (double)step / steps);
            var predicted = network.Evaluate(state, time, condition);
            // On the straight line to the predicted end, the direction from here is (end - state) / (1 - time). The released
            // sampler keeps (end - start), which is the same only while the predicted end does not move.
            var velocity = !predictsSample ? predicted
                : _options.UseExactFlowVelocity
                    ? Engine.TensorMultiplyScalar(Engine.TensorSubtract(predicted, state), NumOps.FromDouble((double)steps / (steps - step)))
                    : Engine.TensorSubtract(predicted, start);
            state = Engine.TensorAdd(state, Engine.TensorMultiplyScalar(velocity, NumOps.FromDouble(1.0 / steps)));
        }

        return Engine.TensorPermute(Engine.Reshape(state, new[] { batch, count, width }), new[] { 0, 2, 1 });
    }

    #endregion

    #region Training

    /// <summary>
    /// A differentiable point forecast: the average of the sampled paths, on the input's scale. It is what a loss given to the
    /// constructor trains; the published training uses the flow loss instead.
    /// </summary>
    protected override Tensor<T> ForwardNativeForTraining(Tensor<T> input)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        var series = SeriesRows(input, nameof(input));
        var (mean, deviation) = Statistics(series);
        var random = RandomHelper.CreateSeededRandom(_options.Seed ?? DefaultSeed);
        var context = Normalize(series, mean, deviation);
        int batch = series.Shape[0], horizon = _options.ForecastHorizon;
        var parts = new List<Tensor<T>>();
        for (int done = 0; done < horizon; done += _options.PredictionLength)
        {
            int steps = Math.Min(_options.PredictionLength, horizon - done);
            var average = Engine.ReduceMean(SamplePaths(context, Noise(random)), new[] { 2 }, false);
            if (steps < _options.PredictionLength) average = Engine.TensorNarrow(average, 1, 0, steps);
            parts.Add(average);
            if (done + steps < horizon) context = LastValues(Engine.TensorConcatenate(new[] { context, average }, 1));
        }

        var normalized = parts.Count == 1 ? parts[0] : Engine.TensorConcatenate(parts.ToArray(), 1);
        return Engine.Reshape(Denormalize(normalized, mean, deviation), OutputShape(input, batch, horizon, 0));
    }

    /// <summary>
    /// The flow loss (paper, equation 8): every patch with a known next value predicts the values after it, from noise mixed
    /// with them at a random time. The history and the target form one series on the history's scale.
    /// </summary>
    protected override IReadOnlyList<Training.TrainingObjective<T>>? DefineTrainingObjectives(Tensor<T> input, Tensor<T> expectedOutput)
    {
        // A loss of the caller's choosing trains the point forecast through the standard step.
        if (_lossFunction is not null) return null;
        return new[] { new Training.TrainingObjective<T>(FlowBatch(input, expectedOutput, TrainingRandom), FlowLoss) };
    }

    /// <summary>
    /// The data of one step: patches with masks, then per draw the noised values, the time, the regression target and the
    /// weight of each value.
    /// </summary>
    private Tensor<T>[] FlowBatch(Tensor<T> input, Tensor<T> target, Random random)
    {
        int tokens = TrainingTokens(input, target, out int batch);
        int rows = _options.FlowBatchMultiplier * batch * tokens, width = _options.PredictionLength;
        var noise = DecoderOps<T>.Normal(new[] { rows, width }, 1.0, random);
        var times = new Vector<T>(Enumerable.Range(0, rows).Select(_ => NumOps.FromDouble(random.NextDouble())).ToArray());
        return FlowBatch(input, target, noise, new Tensor<T>(new[] { rows, 1 }, times));
    }

    private int TrainingTokens(Tensor<T> input, Tensor<T> target, out int batch)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (target is null) throw new ArgumentNullException(nameof(target));
        var series = SeriesRows(input, nameof(input));
        batch = series.Shape[0];
        if (target.Length == 0 || target.Length % batch != 0)
            throw new ArgumentException($"The target needs the same number of values for each of the {batch} series.", nameof(target));
        int patch = _options.PatchLength;
        int contextPatches = (series.Shape[1] + patch - 1) / patch;
        // A patch of the target trains only when a value follows it.
        return contextPatches + (target.Length / batch - 1) / patch;
    }

    /// <summary>The step's data for given noise <c>[draws, PredictionLength]</c> and times <c>[draws, 1]</c> in [0, 1].</summary>
    internal Tensor<T>[] FlowBatch(Tensor<T> input, Tensor<T> target, Tensor<T> noise, Tensor<T> times)
    {
        using var noGrad = new NoGradScope<T>();
        int tokens = TrainingTokens(input, target, out int batch);
        int width = _options.PredictionLength, patch = _options.PatchLength, repeats = _options.FlowBatchMultiplier;
        var series = SeriesRows(input, nameof(input));
        var (mean, deviation) = Statistics(series);
        int future = target.Length / batch;
        var known = Normalize(
            Engine.TensorConcatenate(new[] { series, Engine.Reshape(target.Contiguous(), new[] { batch, future }) }, 1), mean, deviation);

        int length = known.Shape[1], padding = (patch - series.Shape[1] % patch) % patch;
        var patches = Patches(Engine.TensorNarrow(known, 1, 0, tokens * patch - padding).Contiguous());

        // The window after patch i starts at value (i + 1) * patch - padding; values past the end are masked.
        var positions = Enumerable.Range(1, tokens)
            .SelectMany(i => Enumerable.Range(i * patch - padding, width)).ToArray();
        var tail = new Tensor<T>(new[] { batch, width });
        var index = new Tensor<int>(new[] { positions.Length }, new Vector<int>(positions));
        var labels = Engine.Reshape(
            Engine.TensorIndexSelect(Engine.TensorConcatenate(new[] { known, tail }, 1), index, 1), new[] { batch * tokens, width });
        var weights = new Tensor<T>(new[] { tokens, width }, new Vector<T>(positions
            .Select((position, i) => NumOps.FromDouble(
                position >= length ? 0.0 : _options.UseStepWeights ? 1.0 / (i % width + 1) : 1.0)).ToArray()));

        labels = Engine.TensorTile(labels, new[] { repeats, 1 });
        weights = Engine.TensorTile(weights, new[] { repeats * batch, 1 });
        var share = Engine.TensorAddScalar(Engine.TensorNegate(times), NumOps.One);
        var noised = Engine.TensorAdd(Engine.TensorMultiply(labels, times), Engine.TensorMultiply(noise, share));
        var regression = _options.FlowPrediction == FlowPredictionTarget.Sample ? labels : Engine.TensorSubtract(labels, noise);
        return new[] { patches, noised, times, regression, weights };
    }

    /// <summary>The weighted squared error, summed over the predicted values and averaged over the draws.</summary>
    internal Tensor<T> FlowLoss(IReadOnlyList<Tensor<T>> data)
    {
        var network = FlowNetwork;
        var hidden = Encode(data[0]);
        int tokens = hidden.Shape[0] * hidden.Shape[1], rows = data[1].Shape[0];
        var condition = network.EmbedCondition(Engine.Reshape(hidden, new[] { tokens, _options.HiddenDimension }));
        condition = Engine.TensorTile(condition, new[] { rows / tokens, 1 });
        var error = Engine.TensorSubtract(network.Evaluate(data[1], data[2], condition), data[3]);
        var weighted = Engine.TensorMultiply(data[4], Engine.TensorSquare(error));
        return Engine.TensorMultiplyScalar(Engine.ReduceSum(weighted, new[] { 0, 1 }, false), NumOps.FromDouble(1.0 / rows));
    }

    /// <summary>The model learns to turn noise into forecasts, unless the caller chose a loss for the point forecast.</summary>
    TrainingObjectiveKind ITrainingObjectiveProvider<T>.TrainingObjectiveKind
        => _lossFunction is null ? TrainingObjectiveKind.DiffusionDenoising : TrainingObjectiveKind.Supervised;

    /// <summary>The values after the history are the target as given.</summary>
    Tensor<T> ITrainingObjectiveProvider<T>.ResolveTrainingTarget(Tensor<T> input, Tensor<T> proposedTarget) => proposedTarget;

    /// <summary>The training loss over fixed noise and times, so that two evaluations of the same weights agree.</summary>
    T ITrainingObjectiveProvider<T>.EvaluateTrainingObjective(Tensor<T> input, Tensor<T> target)
        => InInferenceMode(() =>
        {
            using var noGrad = new NoGradScope<T>();
            if (_lossFunction is { } chosen) return chosen.ComputeLoss(ForwardNativeForTraining(input), target);
            return FlowLoss(FlowBatch(input, target, RandomHelper.CreateSeededRandom(DefaultSeed)))[0];
        });

    #endregion

    #region Metadata and metrics

    /// <inheritdoc/>
    public override ModelMetadata<T> GetModelMetadata() => new()
    {
        AdditionalInfo = new Dictionary<string, object>
        {
            { "NetworkType", "Sundial" },
            { "ContextLength", _options.ContextLength },
            { "ForecastHorizon", _options.ForecastHorizon },
            { "PatchLength", _options.PatchLength },
            { "PredictionLength", _options.PredictionLength },
            { "HiddenDimension", _options.HiddenDimension },
            { "NumLayers", _options.NumLayers },
            { "NumHeads", _options.NumHeads },
            { "NumSamples", _options.NumSamples },
            { "NumSamplingSteps", _options.NumSamplingSteps },
            { "ModelSize", _options.ModelSize.ToString() },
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
    /// <remarks>Each series less its mean, divided by its standard deviation plus 1e-5, as the forecast normalizes it.</remarks>
    public override Tensor<T> ApplyInstanceNormalization(Tensor<T> input)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        int batch = IsSingleSeries(input) || input.Rank == 0 ? 1 : input.Shape[0];
        var rows = Engine.Reshape(input.Contiguous(), new[] { batch, input.Length / batch });
        var (mean, deviation) = Statistics(rows);
        return Engine.Reshape(Normalize(rows, mean, deviation), input.Shape.ToArray());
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
            ["LastLoss"] = lastLoss
        };
    }

    #endregion
}
