using AiDotNet.LearningRateSchedulers;
using System.IO;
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
using AiDotNet.Tensors.Helpers;
using AiDotNet.TimeSeries;
using Microsoft.ML.OnnxRuntime;
using OnnxTensors = Microsoft.ML.OnnxRuntime.Tensors;

namespace AiDotNet.Finance.Forecasting.Neural;

/// <summary>
/// DeepAR probabilistic autoregressive forecasting model using LSTM networks.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (typically float or double).</typeparam>
/// <remarks>
/// <para>
/// DeepAR is a probabilistic forecasting model that produces forecast distributions rather than
/// point predictions. It uses autoregressive recurrent neural networks to learn temporal patterns
/// and outputs distribution parameters (e.g., mean and standard deviation for Gaussian).
/// </para>
/// <para>
/// <b>For Beginners:</b> DeepAR is special because it doesn't just predict a single value - it
/// predicts a probability distribution. This means you get:
/// - A most likely value (the median of simulated futures)
/// - A measure of confidence (the spread of those futures)
/// - The ability to generate prediction intervals (e.g., 95% confidence bounds)
///
/// Key features:
/// - <b>Autoregressive:</b> Each prediction depends on previous predictions
/// - <b>Probabilistic:</b> Outputs full distributions, not just point forecasts
/// - <b>Multi-series:</b> Can learn patterns across many related time series
/// - <b>Covariates:</b> Can include additional features like holidays or promotions
/// </para>
/// <para>
/// <b>Reference:</b> Salinas et al., "DeepAR: Probabilistic Forecasting with Autoregressive
/// Recurrent Networks", International Journal of Forecasting 2020.
/// https://arxiv.org/abs/1704.04110
/// </para>
/// <para>
/// The network is the paper's (<see cref="AiDotNet.TimeSeries.DeepARNetwork{T}"/>, shared with
/// <see cref="AiDotNet.TimeSeries.DeepARModel{T}"/> and checked against a PyTorch transcription). Each input column is a
/// series; with several, a learned item embedding tells them apart (§3.4). Training maximizes the likelihood of the
/// whole window, input then target (§3.2); forecasts are medians or quantiles of ancestral sample paths.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.OneDimensional,
///     taskType: NeuralNetworkTaskType.Regression,
///     inputSize: 1, outputSize: 1);   // one series; [batch, LookbackWindow, 1] in, [batch, ForecastHorizon, 1] out
/// var model = new DeepAR&lt;double&gt;(architecture);
/// var onnxModel = new DeepAR&lt;double&gt;(architecture, "deepar.onnx");
/// </code>
/// </example>
[ModelDomain(ModelDomain.Finance)]
[ModelDomain(ModelDomain.TimeSeries)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.RecurrentNetwork)]
[ModelTask(ModelTask.Forecasting)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("DeepAR: Probabilistic Forecasting with Autoregressive Recurrent Networks", "https://arxiv.org/abs/1704.04110", Year = 2020, Authors = "David Salinas, Valentin Flunkert, Jan Gasthaus, Tim Januschowski")]
[PaperOptimizer(OptimizerKind.Adam, Provenance = RecipeProvenance.PerDataset,
                Source = "Salinas et al. 2020, Sec. 4: Adam with early stopping. The paper tunes the learning rate manually per dataset, so there is no single value to declare and the provenance says so rather than the omission being silent.")]
[TaskVariantOf(typeof(AiDotNet.TimeSeries.DeepARModel<>), "financial forecasting")]
public partial class DeepAR<T> : ForecastingModelBase<T>, ITrainingObjectiveProvider<T>
{
    private readonly DeepAROptions<T> _options;
    private DeepARLikelihood _likelihood;
    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _optimizer;
    private readonly Random _random;
    private DeepARNetwork<T>? _network;

    /// <inheritdoc/>
    public override int PatchSize => 1;

    /// <inheritdoc/>
    public override int Stride => 1;

    /// <summary>
    /// The history <c>[batch, LookbackWindow, series]</c>, or with <see cref="DeepAROptions{T}.CovariateSize"/> set the history
    /// and the forecast steps with the covariates after the series.
    /// </summary>
    public override ModelInputShapeConstraint GetInputShapeConstraint()
        => _options is { CovariateSize: > 0 }
            ? base.GetInputShapeConstraint() with
            {
                // With age enabled, Batched accepts either a supplied age column or a counted age.
                // Keep the time axis fixed and let Batched check those two feature widths.
                ExactAxisSizes = new[] { 0, SequenceLength + PredictionHorizon, _options.UseAgeFeature ? 0 : NumFeatures + _options.CovariateSize },
            }
            : base.GetInputShapeConstraint();

    /// <summary>Each input column is its own series: DeepAR is one global model over many series.</summary>
    public override bool IsChannelIndependent => true;

    // Counts have no additive trend to take out.
    internal override bool ReadsRawValues => _likelihood == DeepARLikelihood.NegativeBinomial;

    // Divides by the mean of each window (§3.3).
    internal override bool ScalesWindows => true;

    internal override int CovariateCount => _options.CovariateSize;

    internal override bool ReadsAge => _options.UseAgeFeature;

    internal override bool SamplesFutures => UseNativeMode;

    internal override IReadOnlyList<double> ForecastQuantileLevels
        => UseNativeMode ? new[] { 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9 } : Array.Empty<double>();

    private static DeepAROptions<T> OptionsOrDefault(DeepAROptions<T>? options) => options ?? new DeepAROptions<T>();

    /// <summary>
    /// Creates a DeepAR with the paper's defaults for a single series.
    /// </summary>
    public DeepAR()
        : this(new NeuralNetworkArchitecture<T>(
            inputType: InputType.OneDimensional,
            taskType: NeuralNetworkTaskType.Regression,
            inputSize: 1,
            outputSize: 1))
    {
    }

    /// <summary>
    /// Creates a DeepAR that runs a pre-trained ONNX model. Set CovariateSize to zero.
    /// Use the native model for covariates known over the forecast horizon.
    /// </summary>
    public DeepAR(
        NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath,
        DeepAROptions<T>? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture, ValidateOnnxPath(onnxModelPath, options),
               OptionsOrDefault(options).LookbackWindow,
               OptionsOrDefault(options).ForecastHorizon,
               ArchitectureAgreement.SequenceFeatureCount(architecture))
    {
        _options = OptionsOrDefault(options);
        Options = _options;
        _likelihood = Validate(_options);
        _random = RandomHelper.CreateSeededRandom((_options.Seed ?? 42) + 1);
        _optimizer = optimizer
            ?? CreateRecipeOptimizer(_options.LearningRate);
        SetBaseTrainOptimizer(_optimizer);
    }

    /// <summary>
    /// Creates a trainable DeepAR.
    /// </summary>
    /// <param name="architecture">The architecture; its input size is the number of series, each forecast by the one
    /// global model and, when there are several, told apart by a learned item embedding (§3.4).</param>
    /// <param name="options">The DeepAR options.</param>
    /// <param name="optimizer">The optimizer; Adam at <see cref="DeepAROptions{T}.LearningRate"/> when null.</param>
    /// <param name="lossFunction">Unused for training, which maximizes the likelihood; accepted for symmetry.</param>
    public DeepAR(
        NeuralNetworkArchitecture<T> architecture,
        DeepAROptions<T>? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture,
               OptionsOrDefault(options).LookbackWindow,
               OptionsOrDefault(options).ForecastHorizon,
               ArchitectureAgreement.SequenceFeatureCount(architecture),
               lossFunction)
    {
        _options = OptionsOrDefault(options);
        Options = _options;
        _likelihood = Validate(_options);
        _random = RandomHelper.CreateSeededRandom((_options.Seed ?? 42) + 1);
        _optimizer = optimizer
            ?? CreateRecipeOptimizer(_options.LearningRate);
        SetBaseTrainOptimizer(_optimizer);
        InitializeLayers();
    }

    // Reject unsupported input columns before opening an ONNX session.
    private static string ValidateOnnxPath(string path, DeepAROptions<T>? options)
    {
        ValidateOnnxCovariates(options);
        return path;
    }

    private static void ValidateOnnxCovariates(DeepAROptions<T>? options)
    {
        if (options is { CovariateSize: > 0 })
            throw new NotSupportedException("DeepAR ONNX models require CovariateSize = 0. Use native DeepAR with known covariates.");
    }

    private static DeepARLikelihood Validate(DeepAROptions<T> options)
    {
        if (options.HiddenSize <= 0) throw new ArgumentException("HiddenSize must be positive.");
        if (options.NumLayers <= 0) throw new ArgumentException("NumLayers must be positive.");
        if (options.NumSamples <= 0) throw new ArgumentException("NumSamples must be positive.");
        if (options.CovariateSize < 0) throw new ArgumentException("CovariateSize must not be negative.");
        return options.ResolveLikelihood();
    }

    /// <inheritdoc />
    /// <remarks>Builds the shared <see cref="DeepARNetwork{T}"/> (the paper's network); all of its layers are in
    /// <c>Layers</c>.</remarks>
    protected override void InitializeLayers()
    {
        if (!UseNativeMode) return;
        if (Architecture.Layers is not null && Architecture.Layers.Count > 0)
            throw new ArgumentException("DeepAR builds its own recurrent network; custom layers in the architecture are not supported.");
        var layers = new List<LayerBase<T>>();
        _network = new DeepARNetwork<T>(Engine, layers, NetworkConfiguration());
        _network.InitializeLikeReference(RandomHelper.CreateSeededRandom(_options.Seed ?? 42));
        Layers.AddRange(layers);
    }

    private DeepARConfiguration NetworkConfiguration()
    {
        int items = NumFeatures > 1 ? NumFeatures : 0;
        return new DeepARConfiguration(
            Covariates, _options.HiddenSize, _options.NumLayers, _options.DropoutRate, _likelihood, _options.ScaleHandling,
            items, items > 0 ? _options.EmbeddingDimension : 0);
    }

    /// <inheritdoc/>
    /// <remarks>Loading a saved architecture can replace the layers. Point the recurrence and likelihood
    /// head at those same restored layers, including when cloning a network.</remarks>
    protected override void OnMutableConstructorConfigurationRestored()
    {
        base.OnMutableConstructorConfigurationRestored();
        _likelihood = Validate(_options);
        if (UseNativeMode)
            BuildFromConstructionSequence(() => _network = DeepARNetwork<T>.FromLayers(Engine, NetworkConfiguration(), Layers));
    }

    /// <inheritdoc/>
    public override bool SupportsTraining => UseNativeMode;

    /// <inheritdoc />
    /// <remarks>The forward is a recurrence, not a fold of <c>Layers</c>; the activations are those the forecast
    /// computes.</remarks>
    public override Dictionary<string, Tensor<T>> GetNamedLayerActivations(Tensor<T> input)
        => UseNativeMode ? ObservedLayerActivations(input) : new Dictionary<string, Tensor<T>>();

    /// <inheritdoc/>
    protected override Tensor<T> PredictCore(Tensor<T> input) => Forecast(input);

    /// <inheritdoc/>
    public override ModelMetadata<T> GetModelMetadata()
    {
        var metadata = new ModelMetadata<T>
        {
            Name = "DeepAR",
            Description = $"DeepAR probabilistic forecasting ({_likelihood} likelihood)",
            Complexity = ParameterCount,
        };
        metadata.AdditionalInfo["SequenceLength"] = SequenceLength;
        metadata.AdditionalInfo["PredictionHorizon"] = PredictionHorizon;
        metadata.AdditionalInfo["NumFeatures"] = NumFeatures;
        metadata.AdditionalInfo["HiddenSize"] = _options.HiddenSize;
        metadata.AdditionalInfo["NumLayers"] = _options.NumLayers;
        metadata.AdditionalInfo["LikelihoodType"] = _likelihood.ToString();
        metadata.AdditionalInfo["NumSamples"] = _options.NumSamples;
        metadata.AdditionalInfo["UseNativeMode"] = UseNativeMode;
        return metadata;
    }

    // ------------------------------------------------------------------ data layout

    private DeepARNetwork<T> Network => _network ?? throw new InvalidOperationException("The native network is not initialized.");

    // What the network reads beside the series: the age, then the caller's covariates (§3.4).
    private int Covariates => (_options.UseAgeFeature ? 1 : 0) + _options.CovariateSize;

    private Tensor<T> Batched(Tensor<T> input)
    {
        var x = input.Rank == 2 ? Engine.Reshape(input, new[] { 1, input.Shape[0], input.Shape[1] }) : input;
        int extra = x.Rank == 3 ? x.Shape[2] - NumFeatures : -1;
        if (extra != _options.CovariateSize && !(_options.UseAgeFeature && extra == Covariates))
            throw new ArgumentException(
                $"DeepAR expects [batch, length, {NumFeatures + _options.CovariateSize}]: {NumFeatures} series, then {_options.CovariateSize} " +
                $"covariates. It got [{string.Join(", ", input.Shape.ToArray())}].", nameof(input));
        return x;
    }

    // The series [B, L, S] of an input and the network's covariates [B·S, L + horizon, K]. An input with covariate columns
    // also has rows for the forecast steps, and what those hold in the series columns is never read.
    private (Tensor<T> Series, Tensor<T>? Covariates) Split(Tensor<T> input, int horizon)
    {
        var x = Batched(input);
        int batch = x.Shape[0], series = NumFeatures, given = x.Shape[2] - series;
        int length = given > 0 ? x.Shape[1] - horizon : x.Shape[1], steps = length + horizon;
        if (length < 1)
            throw new ArgumentException(
                $"An input with covariates covers the history and the {horizon} steps to forecast, so it needs more than {horizon} " +
                $"rows; it has {x.Shape[1]}.", nameof(input));
        var values = given > 0 ? Engine.TensorSlice(x, new[] { 0, 0, 0 }, new[] { batch, length, series }) : x;
        if (Covariates == 0) return (values, null);

        var parts = new List<Tensor<T>>();
        if (_options.UseAgeFeature && given == _options.CovariateSize) parts.Add(Age(batch, steps));
        if (given > 0) parts.Add(Engine.TensorSlice(x, new[] { 0, 0, series }, new[] { batch, steps, given }));
        var covariates = parts.Count == 1 ? parts[0] : Engine.TensorConcatenate(parts.ToArray(), 2);
        if (series > 1)
            covariates = Engine.Reshape(
                Engine.TensorTile(Engine.Reshape(covariates, new[] { batch, 1, steps, Covariates }), new[] { 1, series, 1, 1 }),
                new[] { batch * series, steps, Covariates });
        return (values, covariates);
    }

    // The age of each step counted from the start of the window, standardized over a window of the trained length.
    private Tensor<T> Age(int batch, int steps)
    {
        double window = SequenceLength + PredictionHorizon, deviation = Math.Sqrt((window * window - 1) / 12.0);
        var age = new double[batch * steps];
        for (int i = 0; i < age.Length; i++) age[i] = (i % steps - (window - 1) / 2.0) / deviation;
        return Engine.Reshape(Tensor<T>.FromVector(AiDotNet.TimeSeries.ArimaEstimation.ToVector<T>(age)), new[] { batch, steps, 1 });
    }

    private static double[,,]? Steps(Tensor<T>? covariates, int from, int count)
    {
        if (covariates is null) return null;
        int rows = covariates.Shape[0], steps = covariates.Shape[1], width = covariates.Shape[2];
        double[] values = AiDotNet.TimeSeries.ArimaEstimation.ToDoubles(covariates.ToVector());
        var part = new double[rows, count, width];
        for (int r = 0; r < rows; r++)
            for (int t = 0; t < count; t++)
                for (int k = 0; k < width; k++) part[r, t, k] = values[(r * steps + from + t) * width + k];
        return part;
    }

    private double[][][] SamplePaths(Tensor<T> values, Tensor<T>? covariates, int horizon, ForecastSamplingOptions? sampling = null)
    {
        var (rows, items) = Series(values);
        int length = values.Shape[1], samples = sampling?.Samples ?? _options.NumSamples;
        int perBatch = Math.Min(samples, sampling?.MaxPathsPerBatch ?? samples);
        double[,,]? past = Steps(covariates, 0, length), future = Steps(covariates, length, horizon);
        var randoms = sampling?.Seed is int seed
            ? Enumerable.Range(0, rows.GetLength(0)).Select(_ => RandomHelper.CreateSeededRandom(seed)).ToArray()
            : RowRandoms(rows.GetLength(0));
        var paths = new List<double[]>[randoms.Length];
        for (int r = 0; r < paths.Length; r++) paths[r] = new List<double[]>(samples);
        for (int drawn = 0; drawn < samples; drawn += perBatch)
        {
            // With an explicit seed, each row consumes one seed per path in order across batches.
            var batch = Network.Sample(
                rows, past, future, horizon, Math.Min(perBatch, samples - drawn), InferenceRandom(), items, randoms,
                separatePathStreams: sampling?.Seed is not null);
            for (int r = 0; r < paths.Length; r++) paths[r].AddRange(batch[r]);
        }

        return Array.ConvertAll(paths, row => row.ToArray());
    }

    internal override Tensor<T> SampleQuantiles(Tensor<T> input, int steps, double[] levels, ForecastSamplingOptions? sampling)
    {
        if (sampling is { Interpolation: not null } or { LowerTail: not null } or { UpperTail: not null })
            throw new NotSupportedException(
                "DeepAR draws from its own distribution, so Interpolation, LowerTail and UpperTail have nothing to fill in. Leave them unset.");
        sampling?.Validate();
        return InInferenceMode(() =>
        {
            var (x, covariates) = Split(input, steps);
            var paths = SamplePaths(x, covariates, steps, sampling);
            var values = new double[paths.Length * steps * levels.Length];
            for (int r = 0, i = 0; r < paths.Length; r++)
                for (int h = 0; h < steps; h++)
                {
                    var step = Array.ConvertAll(paths[r], path => path[h]);
                    Array.Sort(step);
                    foreach (double level in levels) values[i++] = step[Math.Min((int)Math.Floor(level * step.Length), step.Length - 1)];
                }

            return Engine.Reshape(
                Tensor<T>.FromVector(AiDotNet.TimeSeries.ArimaEstimation.ToVector<T>(values)), new[] { paths.Length, steps, levels.Length });
        });
    }

    // [B, L, S] → series rows [B·S, L + 1] (z₀ = 0: the input starts the series) and their item ids.
    private (double[,] Rows, int[]? Items) Series(Tensor<T> x)
    {
        int batch = x.Shape[0], length = x.Shape[1], series = x.Shape[2];
        var flat = Array.ConvertAll(x.ToArray(), NumOps.ToDouble);
        var rows = new double[batch * series, length + 1];
        var items = series > 1 ? new int[batch * series] : null;
        for (int b = 0; b < batch; b++)
            for (int s = 0; s < series; s++)
            {
                int r = b * series + s;
                if (items is not null) items[r] = s;
                for (int t = 0; t < length; t++) rows[r, t + 1] = flat[(b * length + t) * series + s];
            }
        return (rows, items);
    }

    private Tensor<T> Unrows(Func<int, int, double> value, int batch, int horizon, int series)
    {
        var flat = new double[batch * horizon * series];
        for (int b = 0; b < batch; b++)
            for (int h = 0; h < horizon; h++)
                for (int s = 0; s < series; s++)
                    flat[(b * horizon + h) * series + s] = value(b * series + s, h);
        return new Tensor<T>(new[] { batch, horizon, series }, new Vector<T>(Array.ConvertAll(flat, NumOps.FromDouble)));
    }

    private static Random InferenceRandom() => DeepARNetwork<T>.ForecastRandom();

    // One generator per series row (as DeepARModel does), so a series' sample paths do not depend on the other
    // series in the batch: with one shared generator the draws of row 0 interleaved with those of the other rows.
    private static Random[] RowRandoms(int rows)
    {
        var randoms = new Random[rows];
        for (int r = 0; r < randoms.Length; r++) randoms[r] = InferenceRandom();
        return randoms;
    }

    // ------------------------------------------------------------------ forecasting

    /// <summary>
    /// Forecasts the PredictionHorizon steps after each series of the input <c>[B, L, S]</c>: the medians of
    /// NumSamples ancestral sample paths <c>[B, H, S]</c>, or with <paramref name="quantiles"/> the quantiles laid out
    /// as <c>[B, H, S·Q]</c> (series-major).
    /// </summary>
    protected override Tensor<T> ForecastCore(Tensor<T> historicalData, double[]? quantiles)
    {
        if (historicalData is null) throw new ArgumentNullException(nameof(historicalData));
        return UseNativeMode ? ForecastNative(historicalData, quantiles) : ForecastOnnx(historicalData);
    }

    /// <inheritdoc/>
    protected override Tensor<T> ForecastNative(Tensor<T> input, double[]? quantiles)
    {
        // No training-mode switch here: Forecast, PredictCore and the sampling loops run this in inference mode,
        // and a training forward that reaches it must keep dropout and batch normalization in training mode.
        var (x, covariates) = Split(input, PredictionHorizon);
        var paths = SamplePaths(x, covariates, PredictionHorizon);
        int batch = x.Shape[0], series = x.Shape[2], horizon = PredictionHorizon;
        double Q(int row, int h, double q)
        {
            var step = paths[row].Select(p => p[h]).OrderBy(v => v).ToArray();
            return step[Math.Max(0, Math.Min((int)Math.Floor(q * step.Length), step.Length - 1))];
        }
        if (quantiles is null || quantiles.Length == 0)
            return Unrows((row, h) => Q(row, h, 0.5), batch, horizon, series);
        int qCount = quantiles.Length;
        var flat = new double[batch * horizon * series * qCount];
        for (int b = 0; b < batch; b++)
            for (int h = 0; h < horizon; h++)
                for (int s = 0; s < series; s++)
                    for (int k = 0; k < qCount; k++)
                        flat[(b * horizon + h) * (series * qCount) + s * qCount + k] = Q(b * series + s, h, quantiles[k]);
        return new Tensor<T>(new[] { batch, horizon, series * qCount }, new Vector<T>(Array.ConvertAll(flat, NumOps.FromDouble)));
    }

    /// <inheritdoc />
    /// <remarks>The differentiable mean path (<see cref="DeepARNetwork{T}.MeanPath"/>), <c>[B, H, S]</c>.</remarks>
    protected override Tensor<T> ForwardNativeForTraining(Tensor<T> input)
    {
        var (x, covariates) = Split(input, PredictionHorizon);
        var (rows, items) = Series(x);
        var path = Network.MeanPath(rows, Steps(covariates, 0, x.Shape[1]), Steps(covariates, x.Shape[1], PredictionHorizon), PredictionHorizon, training: true, _random, items);   // [B·S, H]
        int batch = x.Shape[0], series = x.Shape[2];
        return Engine.TensorPermute(Engine.Reshape(path, new[] { batch, series, PredictionHorizon }), new[] { 0, 2, 1 });
    }

    // The window loss of an input [B, L, S] followed by its target [B, H, S]: the likelihood of every step (§3.2), the
    // input as the conditioning range.
    private Tensor<T> WindowLoss(Tensor<T> input, Tensor<T> target, bool training)
    {
        var y = target.Rank == 2
            ? input.Rank == 3 && NumFeatures == 1
                ? Engine.Reshape(target, new[] { target.Shape[0], target.Shape[1], 1 })
                : Engine.Reshape(target, new[] { 1, target.Shape[0], target.Shape[1] })
            : target;
        if (y.Rank != 3) throw new ArgumentException($"The target must be [batch, horizon, {NumFeatures}].", nameof(target));
        var (x, covariates) = Split(input, y.Shape[1]);
        int batch = x.Shape[0], length = x.Shape[1], series = x.Shape[2], horizon = y.Shape[1];
        if (y.Shape[0] != batch || y.Shape[2] != series)
            throw new ArgumentException($"The target must be [{batch}, horizon, {series}].", nameof(target));
        // Series rows [B·S, ·] of the input and the target, z₀ = 0 in front: the window [B·S, L + H + 1], in engine ops
        // so a compiled training plan builds every step's window from that step's data.
        Tensor<T> Rows(Tensor<T> values, int steps)
            => Engine.Reshape(Engine.TensorPermute(values, new[] { 0, 2, 1 }), new[] { batch * series, steps });
        var window = Engine.TensorConcatenate(
            new[] { new Tensor<T>(new[] { batch * series, 1 }), Rows(x, length), Rows(y, horizon) }, 1);
        int[]? items = null;
        if (series > 1)
        {
            items = new int[batch * series];
            for (int r = 0; r < items.Length; r++) items[r] = r % series;
        }
        return Network.Loss(window, covariates, length, training, _random, items);
    }

    /// <inheritdoc />
    /// <remarks>One Adam step on the negative log-likelihood of the window (input, then target), on the shared fused
    /// session: a compiled plan rebinds both on every replay.</remarks>
    protected override IReadOnlyList<AiDotNet.Training.TrainingObjective<T>>? DefineTrainingObjectives(Tensor<T> input, Tensor<T> target)
        => UseNativeMode
            ? new[] { new AiDotNet.Training.TrainingObjective<T>(new[] { input, target }, data => WindowLoss(data[0], data[1], training: true)) { Optimizer = _optimizer } }
            : null;

    TrainingObjectiveKind ITrainingObjectiveProvider<T>.TrainingObjectiveKind => TrainingObjectiveKind.Supervised;

    Tensor<T> ITrainingObjectiveProvider<T>.ResolveTrainingTarget(Tensor<T> input, Tensor<T> proposedTarget) => proposedTarget;

    /// <inheritdoc />
    /// <remarks>The negative log-likelihood training minimizes.</remarks>
    T ITrainingObjectiveProvider<T>.EvaluateTrainingObjective(Tensor<T> input, Tensor<T> target)
    {
        using var _ = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        return WindowLoss(input, target, training: false)[0];
    }

    /// <inheritdoc/>
    public override Tensor<T> AutoregressiveForecast(Tensor<T> input, int steps)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (steps < 1) throw new ArgumentOutOfRangeException(nameof(steps), "Steps must be at least 1.");
        var (x, covariates) = Split(input, steps);
        var paths = SamplePaths(x, covariates, steps);
        return Unrows((row, h) =>
        {
            var step = paths[row].Select(p => p[h]).OrderBy(v => v).ToArray();
            return step[step.Length / 2];
        }, x.Shape[0], steps, x.Shape[2]);
    }

    /// <inheritdoc/>
    public override Dictionary<string, T> Evaluate(Tensor<T> predictions, Tensor<T> actuals)
    {
        if (predictions is null) throw new ArgumentNullException(nameof(predictions));
        if (actuals is null) throw new ArgumentNullException(nameof(actuals));
        var (mse, mae, _) = MeanSquaredAndAbsoluteError(predictions, actuals);
        return new Dictionary<string, T>
        {
            ["MAE"] = mae,
            ["MSE"] = mse,
            ["RMSE"] = NumOps.Sqrt(mse),
        };
    }

    /// <inheritdoc />
    /// <remarks>Each series divided by the paper's scale ν of its own values (§3.3), as the network sees it.</remarks>
    public override Tensor<T> ApplyInstanceNormalization(Tensor<T> input)
    {
        if (!UseNativeMode) return input;
        var (x, _) = Split(input, PredictionHorizon);
        var (rows, _) = Series(x);
        int batch = x.Shape[0], length = x.Shape[1], series = x.Shape[2];
        var values = new double[rows.GetLength(0), length];
        for (int r = 0; r < values.GetLength(0); r++)
            for (int t = 0; t < length; t++) values[r, t] = rows[r, t + 1];
        var scale = Network.Scale(values);
        var flat = new double[batch * length * series];
        for (int b = 0; b < batch; b++)
            for (int t = 0; t < length; t++)
                for (int s = 0; s < series; s++)
                    flat[(b * length + t) * series + s] = values[b * series + s, t] / scale[b * series + s];
        return new Tensor<T>(new[] { batch, length, series }, new Vector<T>(Array.ConvertAll(flat, NumOps.FromDouble)));
    }

    /// <inheritdoc/>
    public override Dictionary<string, T> GetFinancialMetrics()
    {
        return new Dictionary<string, T>
        {
            ["SequenceLength"] = NumOps.FromDouble(SequenceLength),
            ["PredictionHorizon"] = NumOps.FromDouble(PredictionHorizon),
            ["NumFeatures"] = NumOps.FromDouble(NumFeatures),
            ["NumSamples"] = NumOps.FromDouble(_options.NumSamples),
            ["ParameterCount"] = NumOps.FromDouble(GetParameterCount()),
        };
    }

    /// <inheritdoc/>
    protected override Tensor<T> ForecastOnnx(Tensor<T> input)
    {
        ValidateOnnxCovariates(_options);
        if (OnnxSession is null)
            throw new InvalidOperationException("ONNX session is not initialized.");
        var inputName = OnnxSession.InputMetadata.Keys.First();
        var onnxInput = new OnnxTensors.DenseTensor<float>(
            input.ToArray().Select(v => Convert.ToSingle(v)).ToArray(), input._shape.ToArray());
        using var results = OnnxSession.Run(new List<NamedOnnxValue> { NamedOnnxValue.CreateFromTensor(inputName, onnxInput) });
        var output = results.First().AsTensor<float>();
        var outputShape = output.Dimensions.ToArray();
        var result = new Tensor<T>(outputShape);
        var srcSpan = output.ToDenseTensor().Buffer.Span;
        int copyLen = Math.Min(srcSpan.Length, result.Length);
        NumOps.FromFloatSpan(srcSpan.Slice(0, copyLen), result.Data.Span.Slice(0, copyLen));
        return result;
    }

    /// <inheritdoc/>
    protected override void Dispose(bool disposing)
    {
        if (disposing) OnnxSession?.Dispose();
        base.Dispose(disposing);
    }
}
