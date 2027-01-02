using System;
using System.Collections.Generic;
// AiDotNet.Attributes is REQUIRED for [TensorLayout] to bind to the right type: two other Tensors
// namespaces declare a TensorLayout, and without this using the attribute silently resolves to one
// of those and the contract is never seen.
using AiDotNet.Attributes;
using AiDotNet.Finance.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors;
using AiDotNet.Finance.Base;

namespace AiDotNet.Finance.Base;

/// <summary>
/// Base class for financial forecasting models, adding forecasting-specific behavior
/// on top of the core financial model infrastructure.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (typically float or double).</typeparam>
/// <remarks>
/// <para>
/// This base class layers forecasting-specific requirements (like multi-step prediction
/// and instance normalization) on top of the shared financial model base.
/// </para>
/// <para>
/// <b>For Beginners:</b> Think of this as the "forecasting toolkit" that all time series
/// models share. It defines what every forecasting model must expose so the rest of the
/// library can treat them consistently.
/// </para>
/// </remarks>
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features,
    Direction = TensorLayoutDirection.Input,
    Note = "A window of history: SequenceLength past steps, NumFeatures variables per step.")]
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features,
    Direction = TensorLayoutDirection.Output,
    Note = "The forecast: PredictionHorizon future steps, NumFeatures variables per step.")]
public abstract class ForecastingModelBase<T> : FinancialModelBase<T>, IForecastingModel<T>, IShapeContract
{
    /// <summary>
    /// The forecasting family's output law: <c>[Batch, PredictionHorizon, NumFeatures]</c>.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This is one declaration for the whole family because the two quantities it needs are already
    /// on the base - <see cref="FinancialModelBase{T}.PredictionHorizon"/> and
    /// <see cref="FinancialModelBase{T}.NumFeatures"/> - and 71 of the concrete finance models
    /// OVERRIDE them with their own option values (Chronos returns <c>_forecastHorizon</c> and a
    /// NumFeatures of 1; TFT, Informer, PatchTST and the rest do the same). So the same declaration
    /// resolves to a different, correct pair per model without any of them writing a contract.
    /// </para>
    /// <para>
    /// Evidence for the layout, from this class's own code rather than inference:
    /// <see cref="ConcatenatePredictions"/> builds
    /// <c>new Tensor&lt;T&gt;([batchSize, totalSteps, features])</c>, and
    /// <see cref="FinancialModelBase{T}.PredictCore"/> is a straight delegation to <c>Forecast</c>,
    /// so the inference path and that constructor are the same shape.
    /// </para>
    /// <para>
    /// IT IS NOT THE DEFAULT, because measurement says it cannot be. Sweeping all 71 finance models
    /// against it gave 3 agreed and <b>34 DISAGREED</b>, and the disagreements are not noise - the
    /// horizon is usually RIGHT and the RANK is wrong, four different ways:
    /// </para>
    /// <list type="bullet">
    /// <item><description><c>[1,24,1]</c> vs <c>[1,24]</c> - CCDM, LagLlama, MGTSD, NHiTSFinance,
    /// DeepState: the feature axis is dropped when NumFeatures is 1.</description></item>
    /// <item><description><c>[1,24,1]</c> vs <c>[24]</c> - DiffusionTS, Chronos, GraphWaveNet, MTGNN,
    /// STGNN: batch AND feature dropped.</description></item>
    /// <item><description><c>[1,96,7]</c> vs <c>[1,64,7]</c> - FEDformer returns SequenceLength steps,
    /// not PredictionHorizon steps.</description></item>
    /// <item><description><c>[1,96,1]</c> vs <c>[1,64,96]</c> - FlowState transposes the two.</description></item>
    /// </list>
    /// <para>
    /// Models in ONE family, all implementing <c>IForecastingModel</c>, answer the same question at
    /// four different ranks. That is a finding about the family, not about this contract, and the
    /// honest response is to decline by default and let each model that has been MEASURED opt in by
    /// overriding this with <see cref="ForecastHorizonContract"/>. Making the majority law the default
    /// would attach a false contract to 34 models to gain 3.
    /// </para>
    /// </remarks>
    public virtual IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank) => null;

    /// <summary>The family law, as a helper so a model with a different rank can still reuse it.</summary>
    protected IReadOnlyList<OutputAxisContract>? ForecastHorizonContract(int inputRank)
    {
        if (inputRank != 3 || PredictionHorizon <= 0 || NumFeatures <= 0) return null;
        return
        [
            new OutputAxisContract(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)),
            new OutputAxisContract(TensorAxis.Time, AxisRelation.Fixed(PredictionHorizon)),
            new OutputAxisContract(TensorAxis.Features, AxisRelation.Fixed(NumFeatures)),
        ];
    }

    /// <summary>
    /// Initializes a new forecasting model with deferred configuration.
    /// </summary>
    /// <param name="architecture">The neural network architecture configuration.</param>
    /// <param name="lossFunction">Optional loss function override.</param>
    /// <param name="maxGradNorm">Maximum gradient norm for clipping.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This constructor keeps the classic Finance model pattern
    /// where derived classes fill in the sequence length and other settings afterward.
    /// </para>
    /// </remarks>
    protected ForecastingModelBase(
        NeuralNetworkArchitecture<T> architecture,
        ILossFunction<T>? lossFunction = null,
        double maxGradNorm = 1.0)
        : base(architecture, lossFunction, maxGradNorm)
    {
        Options = new ForecastingModelOptions();
    }

    /// <summary>
    /// Initializes a new forecasting model in native mode.
    /// </summary>
    /// <param name="architecture">The neural network architecture configuration.</param>
    /// <param name="sequenceLength">Input sequence length.</param>
    /// <param name="predictionHorizon">Prediction horizon (future steps to forecast).</param>
    /// <param name="numFeatures">Number of input features.</param>
    /// <param name="lossFunction">Optional loss function override.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Use this when you want to train a forecasting model from scratch
    /// using native C# layers.
    /// </para>
    /// </remarks>
    protected ForecastingModelBase(
        NeuralNetworkArchitecture<T> architecture,
        int sequenceLength,
        int predictionHorizon,
        int numFeatures,
        ILossFunction<T>? lossFunction = null)
        : base(architecture, sequenceLength, predictionHorizon, numFeatures, lossFunction)
    {
        Options = new ForecastingModelOptions();
    }

    /// <summary>
    /// Initializes a new forecasting model in ONNX inference mode.
    /// </summary>
    /// <param name="architecture">The neural network architecture configuration.</param>
    /// <param name="onnxModelPath">Path to the ONNX model file.</param>
    /// <param name="sequenceLength">Input sequence length expected by the ONNX model.</param>
    /// <param name="predictionHorizon">Prediction horizon expected by the ONNX model.</param>
    /// <param name="numFeatures">Number of input features expected by the ONNX model.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Use this when you already have a pretrained ONNX model
    /// and only need fast inference.
    /// </para>
    /// </remarks>
    protected ForecastingModelBase(
        NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath,
        int sequenceLength,
        int predictionHorizon,
        int numFeatures)
        : base(architecture, onnxModelPath, sequenceLength, predictionHorizon, numFeatures)
    {
        Options = new ForecastingModelOptions();
    }

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Patch size tells the model how many time steps are grouped
    /// together into one chunk when using patch-based forecasting.
    /// </para>
    /// </remarks>
    public abstract int PatchSize { get; }

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Stride is how far the patch window moves each step.
    /// Smaller strides mean overlapping patches; larger strides mean fewer patches.
    /// </para>
    /// </remarks>
    public abstract int Stride { get; }

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Channel-independent models process each variable separately
    /// with shared weights, which can improve generalization on multivariate data.
    /// </para>
    /// </remarks>
    public abstract bool IsChannelIndependent { get; }

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This method lets the model predict further into the future
    /// by feeding its own predictions back as new input.
    /// </para>
    /// </remarks>
    public abstract Tensor<T> AutoregressiveForecast(Tensor<T> input, int steps);

    /// <summary>
    /// The quantile levels this model was trained on, ascending. A model that returns some answers
    /// <c>Forecast(input, levels)</c> with <c>[batch, horizon, levels]</c>.
    /// </summary>
    internal virtual IReadOnlyList<double> ForecastQuantileLevels => Array.Empty<double>();

    /// <summary>
    /// Whether this model forecasts a series it was not trained on, as one with loaded pretrained weights does. The table
    /// view then hands it raw histories until it is trained.
    /// </summary>
    internal virtual bool ForecastsWithoutTraining => false;

    /// <summary>
    /// Whether this model reads NaN as a missing value. The table view then fills a short history with NaN on the left,
    /// rather than with its first value.
    /// </summary>
    internal virtual bool ReadsMissingValues => false;

    /// <summary>
    /// Whether this model prepares each window itself. The table view then trains and forecasts on the raw values of the
    /// series, without taking its trend and scale out.
    /// </summary>
    internal virtual bool ReadsRawValues => false;

    /// <summary>
    /// Whether this model scales each window itself. The table view then takes out the trend of the series but not its scale.
    /// </summary>
    internal virtual bool ScalesWindows => false;

    /// <summary>
    /// The covariates this model reads per step, known for the steps to forecast too. With any, or with
    /// <see cref="ReadsAge"/>, the table view gives it <c>[batch, history + steps, 1 + age + covariates]</c>, the series zero
    /// over the steps to forecast. The forecast of a step must not depend on the covariates of later steps.
    /// </summary>
    internal virtual int CovariateCount => 0;

    /// <summary>Whether this model reads the standardized time since the start of the series, in the column after it.</summary>
    internal virtual bool ReadsAge => false;

    /// <summary>
    /// Whether this model draws whole futures from its own distribution, and so forecasts any quantile over any number of
    /// steps (<see cref="SampleQuantiles"/>). <see cref="ForecastQuantileLevels"/> are then the levels it gives by default.
    /// </summary>
    internal virtual bool SamplesFutures => false;

    /// <summary>
    /// The quantiles <c>[batch, steps, levels]</c> of futures drawn after each window; without <paramref name="sampling"/>,
    /// as many as the model's own options say.
    /// </summary>
    internal virtual Tensor<T> SampleQuantiles(Tensor<T> input, int steps, double[] levels, ForecastSamplingOptions? sampling)
        => throw new NotSupportedException($"{GetType().Name} does not draw futures.");

    /// <summary>What a series model made from this network learns when its options do not say.</summary>
    internal virtual AiDotNet.Enums.ForecastTarget SeriesTarget
        => (GetOptions() as TimeSeriesRegressionOptions<T>)?.Target ?? AiDotNet.Enums.ForecastTarget.Value;

    /// <summary>
    /// This model as a time-series model that trains on and forecasts one series in a table, for use with
    /// <c>AiModelBuilder&lt;T, Matrix&lt;T&gt;, Vector&lt;T&gt;&gt;</c>.
    /// </summary>
    /// <param name="options">
    /// Settings for the series: its trend and the seasonal period used to fit that trend, whether the network learns values or changes, the training time limit, early stopping, the seed of the shuffling and the
    /// largest prediction. Null takes those set on the network's own options, when it has them, or else the defaults. Settings of the network, such as its input length, stay on the network.
    /// </param>
    /// <returns>A view of this model: training it trains this network.</returns>
    /// <exception cref="NotSupportedException">The model is set up for more than one series.</exception>
    /// <remarks>
    /// The view standardizes the series and takes out its trend, and puts both back onto the forecasts. A history shorter
    /// than <see cref="FinancialModelBase{T}.SequenceLength"/> is filled on the left with its first value.
    /// <para><b>For Beginners:</b> Use this when your data is one column of numbers over time, such as daily sales. The
    /// model cuts it into training examples by itself.</para>
    /// </remarks>
    private int _activeTimeSeriesViewDepth;
    private double? _activeViewMaxPredictionAbsValueOverride;

    internal IDisposable EnterTimeSeriesViewScope(double? maxPredictionAbsValueOverride)
    {
        double? previousOverride = _activeViewMaxPredictionAbsValueOverride;
        _activeTimeSeriesViewDepth++;
        _activeViewMaxPredictionAbsValueOverride = maxPredictionAbsValueOverride;
        return new TimeSeriesViewScope(this, previousOverride);
    }

    private sealed class TimeSeriesViewScope : IDisposable
    {
        private readonly ForecastingModelBase<T> _owner;
        private readonly double? _previousOverride;
        private bool _disposed;

        public TimeSeriesViewScope(ForecastingModelBase<T> owner, double? previousOverride)
        {
            _owner = owner;
            _previousOverride = previousOverride;
        }

        public void Dispose()
        {
            if (_disposed) return;
            _disposed = true;
            _owner._activeTimeSeriesViewDepth--;
            _owner._activeViewMaxPredictionAbsValueOverride = _previousOverride;
        }
    }

    public IQuantileTimeSeriesModel<T> AsTimeSeriesModel(TimeSeriesRegressionOptions<T>? options = null)
    {
        return new ForecasterTimeSeriesView<T>(
            this, options is null ? OwnSeriesSettings() : new TimeSeriesRegressionOptions<T>(options));
    }

    // Many networks' options derive from the series settings, so those set there apply when the caller passes none. The
    // loss is the network's already, which trains with it.
    private TimeSeriesRegressionOptions<T> OwnSeriesSettings()
        => GetOptions() is TimeSeriesRegressionOptions<T> own
            ? new TimeSeriesRegressionOptions<T>(own) { LossFunction = null }
            : new TimeSeriesRegressionOptions<T>();

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This calculates common error metrics (like MAE and RMSE)
    /// so you can see how accurate the forecasts are.
    /// </para>
    /// </remarks>
    public abstract Dictionary<string, T> Evaluate(Tensor<T> inputs, Tensor<T> targets);

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This normalizes each input sequence so the model is less
    /// sensitive to shifts in scale or level over time.
    /// </para>
    /// </remarks>
    public abstract Tensor<T> ApplyInstanceNormalization(Tensor<T> input);

    /// <summary>
    /// The variance floor RevIN adds before taking a square root, so a constant (zero-variance)
    /// series cannot divide by zero. Kim et al. 2022 use 1e-5.
    /// </summary>
    /// <remarks>
    /// Models that expose the floor through their own options should pass it explicitly to the
    /// normalization helpers instead of relying on this fallback.
    /// </remarks>
    protected const double DefaultRevInEpsilon = 1e-5;

    /// <summary>
    /// RevIN forward (Kim et al. 2022) per instance, returning the statistics so <see cref="DenormalizeInstance"/> can put
    /// the forecast back on the input's scale. The statistics belong to the caller's own call: concurrent predictions on
    /// one model each restore their forecast with their own window's mean and std.
    /// </summary>
    private protected Tensor<T> NormalizeInstanceReversibly(Tensor<T> input, out Tensor<T> mean, out Tensor<T> std)
        => NormalizeInstanceReversibly(input, DefaultRevInEpsilon, out mean, out std);

    /// <summary><see cref="NormalizeInstanceReversibly(Tensor{T}, out Tensor{T}, out Tensor{T})"/> with the model's own variance floor.</summary>
    /// <remarks>
    /// The statistics are [batch, 1] tensors of the step, not copied numbers. A compiled training step runs this method
    /// once and replays what it recorded: numbers copied out of the first batch would restore the forecast of every
    /// later batch with the first batch's level and scale.
    /// </remarks>
    private protected Tensor<T> NormalizeInstanceReversibly(
        Tensor<T> input, double epsilon, out Tensor<T> mean, out Tensor<T> std)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        int batchSize = input.Rank > 1 ? input.Shape[0] : 1;
        if (batchSize <= 0 || input.Length < batchSize)
            throw new ArgumentException("The input has no values to normalize.", nameof(input));

        var flat = Engine.Reshape(input, new[] { batchSize, input.Length / batchSize });
        var normalized = NormalizeAlongLastAxis(flat, epsilon, out mean, out std);
        return Engine.Reshape(normalized, (int[])input._shape.Clone());
    }

    /// <summary>
    /// RevIN reverse (Kim et al. 2022): <c>forecast * std + mean</c> with the statistics returned by the same call's
    /// <see cref="NormalizeInstanceReversibly"/>, one pair per batch row. RevIN is reversible by construction; a model
    /// that normalizes without this step forecasts in normalized space, so <c>P(a x + b) = P(x)</c>.
    /// </summary>
    private protected Tensor<T> DenormalizeInstance(Tensor<T> forecast, Tensor<T> mean, Tensor<T> std)
    {
        if (forecast is null) throw new ArgumentNullException(nameof(forecast));
        if (mean is null) throw new ArgumentNullException(nameof(mean));
        if (std is null) throw new ArgumentNullException(nameof(std));
        int batch = forecast.Rank > 1 ? forecast.Shape[0] : 1;
        if (mean.Length != batch || std.Length != batch || forecast.Length % batch != 0)
            throw new InvalidOperationException(
                $"The forecast has {batch} rows but the instance normalization had {mean.Length}.");

        var work = Engine.Reshape(forecast, new[] { batch, forecast.Length / batch });
        var restored = Engine.TensorAdd(Engine.TensorMultiply(work, std), mean);
        return Engine.Reshape(restored, (int[])forecast._shape.Clone());
    }

    /// <summary>
    /// <see cref="NormalizeInstanceReversibly"/> for a model whose core reads its whole input as ONE series: every value
    /// of <paramref name="input"/> shares one mean and one std, and the result keeps the input's shape. Restore the
    /// single-series forecast with <see cref="DenormalizeInstance"/> and the same statistics.
    /// </summary>
    private protected Tensor<T> NormalizeSeriesReversibly(Tensor<T> input, out Tensor<T> mean, out Tensor<T> std)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        var series = Engine.Reshape(input, new[] { 1, input.Length });
        return Engine.Reshape(NormalizeInstanceReversibly(series, out mean, out std), (int[])input._shape.Clone());
    }

    /// <summary>
    /// <c>(values - mean) / std</c> with the statistics of a <see cref="NormalizeSeriesReversibly"/> window: a training
    /// target put on the scale its window was normalized to, so a model that forecasts in normalized units learns
    /// the normalized future and <see cref="DenormalizeInstance"/> maps its forecast back.
    /// </summary>
    private protected Tensor<T> NormalizeLikeSeries(Tensor<T> values, Tensor<T> mean, Tensor<T> std)
    {
        if (values is null) throw new ArgumentNullException(nameof(values));
        if (mean is null || mean.Length != 1) throw new ArgumentException("One series' mean is required.", nameof(mean));
        if (std is null || std.Length != 1) throw new ArgumentException("One series' std is required.", nameof(std));
        var work = Engine.Reshape(values, new[] { 1, values.Length });
        var normalized = Engine.TensorDivide(Engine.TensorSubtract(work, mean), std);
        return Engine.Reshape(normalized, (int[])values._shape.Clone());
    }

    /// <summary>
    /// RevIN forward over each INSTANCE: every non-batch element of a row is normalized together,
    /// giving one mean/std per batch row.
    /// </summary>
    /// <param name="input">The input series, whose leading dimension is the batch.</param>
    /// <param name="epsilon">Variance floor; see <see cref="DefaultRevInEpsilon"/>.</param>
    /// <param name="mean">Receives the per-instance means, for the reverse step.</param>
    /// <param name="std">Receives the per-instance standard deviations, for the reverse step.</param>
    /// <returns>The normalized tensor, still connected to the autodiff tape.</returns>
    /// <remarks>
    /// <para>
    /// Composed entirely from <c>Engine</c> ops so RevIN is DIFFERENTIABLE. The hand-rolled versions
    /// this replaces accumulated the statistics with scalar <c>NumOps</c> arithmetic and wrote the
    /// output through <c>result.Data.Span[...]</c>, which the tape cannot see -- the normalized tensor
    /// came back as a LEAF, so nothing downstream could differentiate through the normalization.
    /// RevIN is a layer in Kim et al. 2022, not a preprocessing step, and every model whose forward
    /// begins with it was silently training against a detached input.
    /// </para>
    /// <para>
    /// The statistics are returned as plain numbers of this call. Do not build a training forward's reverse step from
    /// them: a compiled training step would keep the first batch's numbers. Divide and multiply by tensors computed
    /// with <c>Engine</c> operations in the same forward instead.
    /// </para>
    /// </remarks>
    protected Tensor<T> NormalizeInstanceOnTape(
        Tensor<T> input, double epsilon, out Vector<T> mean, out Vector<T> std)
    {
        int batchSize = input.Shape.Length > 1 ? input.Shape[0] : 1;
        int instanceSize = batchSize > 0 ? input.Length / batchSize : input.Length;
        if (instanceSize <= 0)
        {
            mean = new Vector<T>(0);
            std = new Vector<T>(0);
            return input;
        }

        var flat = Engine.Reshape(input, new[] { batchSize, instanceSize });
        var normalized = NormalizeAlongLastAxis(flat, epsilon, out var meanT, out var stdT);
        mean = ToVectorOffTape(meanT, batchSize);
        std = ToVectorOffTape(stdT, batchSize);
        return Engine.Reshape(normalized, (int[])input._shape.Clone());
    }

    /// <summary>
    /// RevIN forward when the caller does not need host-copied mean/std vectors, avoiding host reads of traced
    /// statistics tensors during compiled training.
    /// </summary>
    private protected Tensor<T> NormalizeInstanceOnTape(Tensor<T> input, double epsilon)
    {
        int batchSize = input.Shape.Length > 1 ? input.Shape[0] : 1;
        int instanceSize = batchSize > 0 ? input.Length / batchSize : input.Length;
        if (instanceSize <= 0)
            return input;

        var flat = Engine.Reshape(input, new[] { batchSize, instanceSize });
        var normalized = NormalizeAlongLastAxis(flat, epsilon, out _, out _);
        return Engine.Reshape(normalized, (int[])input._shape.Clone());
    }

    /// <summary>
    /// RevIN forward per FEATURE: the trailing dimension is treated as the feature axis and each
    /// feature is normalized over the leading time axis, giving one mean/std per feature.
    /// </summary>
    /// <param name="input">The series, laid out row-major as [steps, features] (or flat).</param>
    /// <param name="epsilon">Variance floor; see <see cref="DefaultRevInEpsilon"/>.</param>
    /// <param name="mean">Receives the per-feature means, for the reverse step.</param>
    /// <param name="std">Receives the per-feature standard deviations, for the reverse step.</param>
    /// <returns>The normalized tensor, still connected to the autodiff tape.</returns>
    /// <remarks>
    /// Same tape rationale as <see cref="NormalizeInstanceOnTape"/>. This is the convention for
    /// multivariate models where the LEADING dimension is time rather than a batch, so statistics
    /// must be taken down the time axis for each channel independently.
    /// </remarks>
    protected Tensor<T> NormalizePerFeatureOnTape(
        Tensor<T> input, double epsilon, out Vector<T> mean, out Vector<T> std)
    {
        int features = input.Rank > 1 ? input.Shape[input.Rank - 1] : 1;
        int steps = features > 0 ? input.Length / features : input.Length;
        if (features <= 0 || steps <= 0)
        {
            mean = new Vector<T>(0);
            std = new Vector<T>(0);
            return input;
        }

        // Reduce down the TIME axis (axis 0) rather than the feature axis, then broadcast the
        // per-feature statistics back across time.
        var flat = Engine.Reshape(input, new[] { steps, features });
        var reduceAxis = new[] { 0 };

        var meanT = Engine.ReduceMean(flat, reduceAxis, keepDims: true);          // [1, features]
        var centered = Engine.TensorSubtract(flat, meanT);
        var varianceT = Engine.ReduceMean(
            Engine.TensorMultiply(centered, centered), reduceAxis, keepDims: true);
        var stdT = Engine.TensorSqrt(Engine.TensorAddScalar(varianceT, NumOps.FromDouble(epsilon)));
        var normalized = Engine.TensorDivide(centered, stdT);
        RescaleIfOverflowed(flat, reduceAxis, epsilon, ref normalized, ref meanT, ref stdT);

        mean = ToVectorOffTape(meanT, features);
        std = ToVectorOffTape(stdT, features);

        return Engine.Reshape(normalized, (int[])input._shape.Clone());
    }

    /// <summary>
    /// RevIN forward per (INSTANCE, FEATURE): a <c>[batch, steps, features]</c> input (a rank-1 or rank-2 input is one
    /// instance) is normalized over its time axis only, giving one mean/std per batch row and feature.
    /// </summary>
    /// <param name="input">The history, laid out row-major as [batch, steps, features], [steps, features] or flat.</param>
    /// <param name="numFeatures">The feature (channel) count, the trailing axis.</param>
    /// <param name="epsilon">Variance floor; see <see cref="DefaultRevInEpsilon"/>.</param>
    /// <param name="mean">Receives the statistics as a [batch, 1, features] tensor, for <see cref="DenormalizePerInstanceFeature"/>.</param>
    /// <param name="std">Receives sqrt(variance + epsilon) as a [batch, 1, features] tensor.</param>
    /// <returns>The normalized tensor, in the input's shape.</returns>
    /// <remarks>
    /// This is the reference RevIN (Kim et al. 2022; PatchTST's <c>x.mean(dim=1, keepdim=True)</c>): each series in a
    /// batch is normalized by its own statistics, so a row's forecast cannot depend on the other rows of its batch.
    /// Pooling the reduction over the batch axis as well made one series' forecast move from about 10 to over 1000 when
    /// a series near 1000 shared its batch (#2915), and normalized every training sample with its batch-mates' statistics.
    /// </remarks>
    private protected Tensor<T> NormalizePerInstanceFeatureOnTape(
        Tensor<T> input, int numFeatures, double epsilon, out Tensor<T> mean, out Tensor<T> std)
    {
        int batchSize = input.Rank == 3 ? input.Shape[0] : 1;
        int instanceSize = batchSize > 0 ? input.Length / batchSize : 0;
        if (numFeatures <= 0 || instanceSize < numFeatures)
            throw new ArgumentException(
                $"RevIN needs at least one time step for every feature: each of the {batchSize} instance(s) has {instanceSize} values for {numFeatures} features.",
                nameof(input));
        if (instanceSize % numFeatures != 0)
        {
            if (batchSize != 1)
                throw new ArgumentException(
                    $"RevIN needs whole time steps for every feature in a batch: each of the {batchSize} instances has {instanceSize} values for {numFeatures} features.",
                    nameof(input));
            return NormalizePartialStepInstance(input, numFeatures, epsilon, out mean, out std);
        }

        int steps = instanceSize / numFeatures;
        var series = Engine.Reshape(input.IsContiguous ? input : input.Contiguous(), new[] { batchSize, steps, numFeatures });
        var reduceAxis = new[] { 1 };

        var meanT = Engine.ReduceMean(series, reduceAxis, keepDims: true);        // [batch, 1, features]
        var centered = Engine.TensorSubtract(series, meanT);
        var varianceT = Engine.ReduceMean(
            Engine.TensorMultiply(centered, centered), reduceAxis, keepDims: true);
        var stdT = Engine.TensorSqrt(Engine.TensorAddScalar(varianceT, NumOps.FromDouble(epsilon)));
        var normalized = Engine.TensorDivide(centered, stdT);
        RescaleIfOverflowed(series, reduceAxis, epsilon, ref normalized, ref meanT, ref stdT);

        mean = meanT;
        std = stdT;
        return Engine.Reshape(normalized, (int[])input._shape.Clone());
    }

    /// <summary>
    /// <see cref="NormalizePerInstanceFeatureOnTape"/> for ONE flat instance whose trailing time step is partial: element i
    /// belongs to feature i % F, the last step reaches only some features, and each feature is normalized by its OWN
    /// sample count (one more for the features the partial step reaches).
    /// </summary>
    /// <remarks>
    /// The flat input is zero-padded to whole steps and a 0/1 mask of the same layout keeps the padding out of every
    /// sum, so the mean is sum(x) / count and the variance sum(mask (x - mean)^2) / count per feature. When a direct sum
    /// overflows (Half), the statistics are taken in units of c = max |x| + 1 instead, as the whole-step path does.
    /// </remarks>
    private Tensor<T> NormalizePartialStepInstance(
        Tensor<T> input, int numFeatures, double epsilon, out Tensor<T> mean, out Tensor<T> std)
    {
        int length = input.Length;
        int steps = (length + numFeatures - 1) / numFeatures;
        int padding = steps * numFeatures - length;
        var flat = Engine.Reshape(input.IsContiguous ? input : input.Contiguous(), new[] { length });

        Tensor<T> mask;
        using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>())
        {
            mask = Engine.Reshape(
                Engine.TensorConcatenate(new[]
                {
                    Engine.TensorFullLike(new Tensor<T>(new[] { length }), NumOps.One),
                    new Tensor<T>(new[] { padding }),
                }, 0),
                new[] { 1, steps, numFeatures });
        }

        var counts = Engine.ReduceSum(mask, new[] { 1 }, true);                       // [1, 1, features]

        Tensor<T> Normalize(Tensor<T> values, T eps, out Tensor<T> meanT, out Tensor<T> stdT)
        {
            var series = Engine.Reshape(
                Engine.TensorConcatenate(new[] { values, new Tensor<T>(new[] { padding }) }, 0),
                new[] { 1, steps, numFeatures });
            meanT = Engine.TensorDivide(Engine.ReduceSum(series, new[] { 1 }, true), counts);
            var centered = Engine.TensorMultiply(Engine.TensorSubtract(series, meanT), mask);
            var varianceT = Engine.TensorDivide(
                Engine.ReduceSum(Engine.TensorMultiply(centered, centered), new[] { 1 }, true), counts);
            stdT = Engine.TensorSqrt(Engine.TensorAddScalar(varianceT, eps));
            var normalized = Engine.Reshape(Engine.TensorDivide(centered, stdT), new[] { steps * numFeatures });
            return Engine.TensorNarrow(normalized, 0, 0, length).Contiguous();
        }

        Tensor<T> result;
        Tensor<T> directMean;
        Tensor<T> directStd;
        if (AiDotNet.Tensors.Engines.Compilation.GraphMode.IsActive || AiDotNet.NeuralNetworks.GraphCaptureCompatibility.IsActive)
        {
            var scaleT = Engine.TensorAddScalar(
                Engine.ReduceMax(Engine.TensorAbs(flat), new[] { 0 }, keepDims: false),
                NumOps.One);
            var scaledFlat = Engine.TensorDivide(flat, Engine.TensorBroadcastTo(scaleT, flat._shape));
            var scaledSeries = Engine.Reshape(
                Engine.TensorConcatenate(new[] { scaledFlat, new Tensor<T>(new[] { padding }) }, 0),
                new[] { 1, steps, numFeatures });
            var unitMean = Engine.TensorDivide(Engine.ReduceSum(scaledSeries, new[] { 1 }, true), counts);
            var centered = Engine.TensorMultiply(Engine.TensorSubtract(scaledSeries, unitMean), mask);
            var unitVar = Engine.TensorDivide(
                Engine.ReduceSum(Engine.TensorMultiply(centered, centered), new[] { 1 }, true), counts);
            var scaleSq = Engine.TensorMultiply(scaleT, scaleT);
            var epsTensor = Engine.TensorDivide(
                new Tensor<T>(new[] { NumOps.FromDouble(epsilon) }, scaleSq._shape),
                scaleSq);
            var unitStd = Engine.TensorSqrt(Engine.TensorAdd(unitVar, Engine.TensorBroadcastTo(epsTensor, unitVar._shape)));
            var normalized = Engine.Reshape(Engine.TensorDivide(centered, unitStd), new[] { steps * numFeatures });
            result = Engine.TensorNarrow(normalized, 0, 0, length).Contiguous();
            var scaleBroadcast = Engine.TensorBroadcastTo(scaleT, unitMean._shape);
            directMean = Engine.TensorMultiply(unitMean, scaleBroadcast);
            directStd = Engine.TensorMultiply(unitStd, scaleBroadcast);
        }
        else
        {
            result = Normalize(flat, NumOps.FromDouble(epsilon), out directMean, out directStd);
            bool finite;
            using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>())
            {
                finite = (TensorReductionHelper.AllFinite(Engine, directMean) && TensorReductionHelper.AllFinite(Engine, directStd))
                    || !TensorReductionHelper.AllFinite(Engine, flat);
            }

            if (!finite)
            {
                T scale;
                using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>())
                    scale = NumOps.Add(Engine.TensorMaxValue(Engine.TensorAbs(flat)), NumOps.One);
                T unitEpsilon = NumOps.Divide(NumOps.FromDouble(epsilon), NumOps.Multiply(scale, scale));
                result = Normalize(Engine.TensorDivideScalar(flat, scale), unitEpsilon, out var unitMean, out var unitStd);
                directMean = Engine.TensorMultiplyScalar(unitMean, scale);
                directStd = Engine.TensorMultiplyScalar(unitStd, scale);
            }
        }

        mean = directMean;
        std = directStd;
        return Engine.Reshape(result, (int[])input._shape.Clone());
    }

    /// <summary>
    /// <c>(input - mean) / std</c> on the tape, with statistics computed elsewhere (detached, as the RevIN reference
    /// takes them): the forward of <see cref="NormalizePerInstanceFeatureOnTape"/> for given statistics, for every layout
    /// it accepts, including one flat instance whose trailing time step is partial.
    /// </summary>
    /// <param name="input">The history, [batch, steps, features], [steps, features] or flat.</param>
    /// <param name="mean">The [batch, 1, features] means.</param>
    /// <param name="std">The [batch, 1, features] standard deviations.</param>
    /// <returns>The normalized tensor, in the input's shape, connected to <paramref name="input"/> on the tape.</returns>
    private protected Tensor<T> NormalizeByInstanceFeatureStatistics(Tensor<T> input, Tensor<T> mean, Tensor<T> std)
    {
        int batchSize = mean.Shape[0];
        int numFeatures = mean.Shape[mean.Rank - 1];
        int rowWidth = batchSize * numFeatures;
        int length = input.Length;
        if (rowWidth <= 0)
            throw new ArgumentException("The statistics describe no feature.", nameof(mean));
        // Element i of an instance belongs to feature i % numFeatures; a partial trailing step (one instance only, as
        // NormalizePerInstanceFeatureOnTape allows) is zero-padded to a whole step and the padding is dropped again.
        int padding = batchSize == 1 ? (numFeatures - length % numFeatures) % numFeatures : 0;
        if (batchSize != 1 && length % rowWidth != 0)
            throw new ArgumentException(
                $"The input has {length} values, which is not a whole number of steps for {batchSize} instances of {numFeatures} features.",
                nameof(input));
        var flat = Engine.Reshape(input.IsContiguous ? input : input.Contiguous(), new[] { length });
        if (padding > 0)
            flat = Engine.TensorConcatenate(new[] { flat, new Tensor<T>(new[] { padding }) }, 0);
        int padded = length + padding;
        var series = Engine.Reshape(flat, new[] { batchSize, padded / rowWidth, numFeatures });
        var normalized = Engine.Reshape(Engine.TensorDivide(Engine.TensorSubtract(series, mean), std), new[] { padded });
        if (padding > 0)
            normalized = Engine.TensorNarrow(normalized, 0, 0, length).Contiguous();
        return Engine.Reshape(normalized, (int[])input._shape.Clone());
    }

    /// <summary>
    /// RevIN reverse for <see cref="NormalizePerInstanceFeatureOnTape"/>: <c>output * std + mean</c>, with each batch
    /// row and feature restored by its own statistics.
    /// </summary>
    /// <param name="output">The normalized-domain output, [batch, horizon, features] or one instance's [horizon, features] / flat.</param>
    /// <param name="mean">The [batch, 1, features] means the forward produced.</param>
    /// <param name="std">The [batch, 1, features] standard deviations the forward produced.</param>
    /// <returns>The output in the input's units, in the output's shape.</returns>
    /// <remarks>The statistics are treated as constants, as in the paper's affine reverse.</remarks>
    private protected Tensor<T> DenormalizePerInstanceFeature(Tensor<T> output, Tensor<T> mean, Tensor<T> std)
    {
        int batchSize = mean.Shape[0];
        int numFeatures = mean.Shape[mean.Rank - 1];
        int rowWidth = batchSize * numFeatures;
        if (rowWidth <= 0 || output.Length % rowWidth != 0)
            throw new ArgumentException(
                $"The output has {output.Length} values, which is not a whole number of steps for {batchSize} instance(s) of {numFeatures} features.",
                nameof(output));

        var series = Engine.Reshape(
            output.IsContiguous ? output : output.Contiguous(), new[] { batchSize, output.Length / rowWidth, numFeatures });
        var restored = Engine.TensorAdd(Engine.TensorMultiply(series, std), mean);
        return Engine.Reshape(restored, (int[])output._shape.Clone());
    }

    /// <summary>
    /// Predicts a <c>[batch, steps, features]</c> input one row at a time and stacks the per-row results along a new
    /// leading batch axis, so each row's forecast is exactly what that row gets when predicted alone.
    /// </summary>
    /// <param name="input">The input; anything that is not rank 3 with more than one row goes straight to <paramref name="predictOne"/>.</param>
    /// <param name="predictOne">The model's single-series prediction.</param>
    /// <returns>The per-row predictions stacked as [batch, ...] (a row result with a leading axis of 1 keeps it as the batch axis).</returns>
    /// <remarks>
    /// For models whose core treats its whole input as ONE series (tokenizing the flat buffer, pooling lag features,
    /// or sampling a single diffusion chain). Without it a batch of B series silently came back as a single forecast:
    /// un-normalized, the two series merged, or only one row's (#2915).
    /// </remarks>
    private protected Tensor<T> PredictEachRow(Tensor<T> input, Func<Tensor<T>, Tensor<T>> predictOne)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (predictOne is null) throw new ArgumentNullException(nameof(predictOne));
        if (input.Rank != 3 || input.Shape[0] <= 1)
            return predictOne(input);

        int batchSize = input.Shape[0];
        var source = input.IsContiguous ? input : input.Contiguous();
        var rows = new Tensor<T>[batchSize];
        for (int b = 0; b < batchSize; b++)
        {
            var row = Engine.TensorNarrow(source, 0, b, 1).Contiguous();
            var predicted = predictOne(row);
            if (predicted.Rank < 2 || predicted.Shape[0] != 1)
            {
                var stacked = new int[predicted.Rank + 1];
                stacked[0] = 1;
                Array.Copy(predicted._shape, 0, stacked, 1, predicted.Rank);
                predicted = Engine.Reshape(predicted.IsContiguous ? predicted : predicted.Contiguous(), stacked);
            }

            if (b > 0 && !ShapesMatch(predicted._shape, rows[0]._shape))
                throw new InvalidOperationException(
                    $"Batch row {b} predicted shape [{string.Join(", ", predicted._shape)}] but row 0 predicted [{string.Join(", ", rows[0]._shape)}].");
            rows[b] = predicted;
        }

        return Engine.TensorConcatenate(rows, 0);
    }

    private static bool ShapesMatch(int[] a, int[] b)
    {
        if (a.Length != b.Length) return false;
        for (int i = 0; i < a.Length; i++)
            if (a[i] != b[i]) return false;
        return true;
    }

    /// <summary>
    /// Returns the number of independent graph samples in <paramref name="input"/>: its leading axis when that axis
    /// holds whole samples of <c>numNodes * SequenceLength * featuresPerNode</c> values and there is more than one,
    /// otherwise 1.
    /// </summary>
    private protected int GraphSampleCount(Tensor<T> input, int numNodes, int featuresPerNode)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        long perSample = (long)numNodes * SequenceLength * Math.Max(1, featuresPerNode);
        if (input.Rank < 2 || input.Shape[0] <= 1 || perSample <= 0)
            return 1;
        return input.Length == input.Shape[0] * perSample ? input.Shape[0] : 1;
    }

    /// <summary>
    /// Applies a single-graph spatial operator independently to each sample of a <c>[batch * numNodes, width]</c>
    /// node-feature matrix so graph mixing never leaks across batch rows.
    /// </summary>
    private protected Tensor<T> ApplyPerGraphSample(
        Tensor<T> nodeFeatures,
        int batch,
        int numNodes,
        Func<Tensor<T>, Tensor<T>> applySingleGraph)
    {
        if (batch <= 1)
            return applySingleGraph(nodeFeatures);

        int width = nodeFeatures.Length / (batch * numNodes);
        var nodes = Engine.Reshape(
            nodeFeatures.IsContiguous ? nodeFeatures : nodeFeatures.Contiguous(),
            new[] { batch * numNodes, width });
        var samples = new Tensor<T>[batch];
        for (int b = 0; b < batch; b++)
            samples[b] = applySingleGraph(Engine.TensorNarrow(nodes, 0, b * numNodes, numNodes));
        return Engine.TensorConcatenate(samples, 0);
    }

    /// <summary>
    /// Restores the leading batch axis on a stacked <c>[batch * numNodes, width]</c> graph output when
    /// <paramref name="batch"/> &gt; 1, while leaving single-sample outputs unchanged.
    /// </summary>
    private protected Tensor<T> ShapeGraphBatchOutput(Tensor<T> output, int batch, int numNodes)
    {
        if (batch <= 1)
            return output;

        int outputWidth = output.Length / (batch * numNodes);
        return Engine.Reshape(
            output.IsContiguous ? output : output.Contiguous(),
            numNodes == 1 ? new[] { batch, outputWidth } : new[] { batch, numNodes, outputWidth });
    }

    /// <summary>Normalizes each row of a [rows, cols] tensor over its columns, on the tape.</summary>
    private Tensor<T> NormalizeAlongLastAxis(
        Tensor<T> flat, double epsilon, out Tensor<T> mean, out Tensor<T> std)
    {
        var reduceAxis = new[] { 1 };

        var meanT = Engine.ReduceMean(flat, reduceAxis, keepDims: true);          // [rows, 1]
        var centered = Engine.TensorSubtract(flat, meanT);
        var varianceT = Engine.ReduceMean(
            Engine.TensorMultiply(centered, centered), reduceAxis, keepDims: true);
        var stdT = Engine.TensorSqrt(Engine.TensorAddScalar(varianceT, NumOps.FromDouble(epsilon)));
        var normalized = Engine.TensorDivide(centered, stdT);
        RescaleIfOverflowed(flat, reduceAxis, epsilon, ref normalized, ref meanT, ref stdT);

        mean = meanT;
        std = stdT;

        return normalized;
    }

    /// <summary>
    /// Replaces the normalization of <paramref name="flat"/> with its overflow-safe form when the direct statistics
    /// are not finite although the input is.
    /// </summary>
    /// <remarks>
    /// In Half the mean of 40 squared deviations near 150 (sum 9e5) passes 65504, so the variance and the std were
    /// infinite and every normalized value 0, although the std fits. The replacement is
    /// <see cref="TensorReductionHelper.StandardizeRescaled{T}"/>: the same values with each slice's max |x| factored
    /// out as a detached constant, built from engine ops, so it stays on the tape and its gradients are those of the
    /// direct form. Inputs whose statistics are finite (every double and float input in practice) are unchanged.
    /// </remarks>
    private void RescaleIfOverflowed(
        Tensor<T> flat, int[] reduceAxis, double epsilon, ref Tensor<T> normalized, ref Tensor<T> meanT, ref Tensor<T> stdT)
    {
        int count = 1;
        foreach (int axis in reduceAxis) count *= flat.Shape[axis];
        if (AiDotNet.Tensors.Engines.Compilation.GraphMode.IsActive)
        {
            // A compiled plan cannot branch on its own values: the finiteness test reads them on the host
            // (TensorCountNonzero), which a graph trace refuses, so the whole compiled training step was abandoned and
            // TimesFM trained on the eager tape (warm step 27 -> 55 ms, 148 -> 221 MB). The rescaled form equals the
            // direct one wherever the direct one is finite, so a trace takes it unconditionally.
            (normalized, meanT, stdT) = TensorReductionHelper.StandardizeRescaled(Engine, flat, reduceAxis, epsilon, count);
            return;
        }

        bool finite;
        using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>())
        {
            finite = TensorReductionHelper.AllFinite(Engine, meanT) && TensorReductionHelper.AllFinite(Engine, stdT);
            if (finite || !TensorReductionHelper.AllFinite(Engine, flat))
                return;
        }

        (normalized, meanT, stdT) = TensorReductionHelper.StandardizeRescaled(Engine, flat, reduceAxis, epsilon, count);
    }

    /// <summary>
    /// Copies a statistics tensor's values into a <see cref="Vector{T}"/> for the reverse step.
    /// </summary>
    /// <remarks>
    /// Reading the values out is deliberate and does NOT affect the forward's differentiability: the
    /// tensor returned to the caller stays on the tape, and only these copies are detached.
    /// </remarks>
    private static Vector<T> ToVectorOffTape(Tensor<T> stats, int count)
    {
        var v = new Vector<T>(count);
        int copied = Math.Min(count, stats.Length);
        if (copied > 0)
            stats.Data.Span.Slice(0, copied).CopyTo(v.AsWritableSpan());

        return v;
    }

    /// <summary>
    /// Shifts the input window forward by replacing the oldest steps with predictions.
    /// </summary>
    /// <param name="input">Original input tensor.</param>
    /// <param name="predictions">Predictions to append.</param>
    /// <param name="stepsToShift">Number of time steps to shift.</param>
    /// <returns>Shifted input tensor.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Autoregressive forecasting predicts a few steps, then slides
    /// the input window forward to predict more. This method performs that "slide" by
    /// dropping old data and adding new predictions.
    /// </para>
    /// </remarks>
    protected virtual Tensor<T> ShiftInputWithPredictions(Tensor<T> input, Tensor<T> predictions, int stepsToShift)
    {
        int batchSize = input.Shape[0];
        int seqLen = input.Shape[1];
        int features = input.Shape.Length > 2 ? input.Shape[2] : NumFeatures;

        int stepsUsed = Math.Min(stepsToShift, seqLen);
        if (stepsUsed <= 0)
            return input;

        int expectedInputLen = batchSize * seqLen * features;
        int expectedPredLen = batchSize * stepsUsed * features;
        if (input.Length == expectedInputLen && predictions.Length >= expectedPredLen)
        {
            var src3d = Engine.Reshape(input.IsContiguous ? input : input.Contiguous(), new[] { batchSize, seqLen, features });
            var predFlat = Engine.Reshape(predictions.IsContiguous ? predictions : predictions.Contiguous(), new[] { predictions.Length });
            var predSlice = predictions.Length == expectedPredLen
                ? predFlat
                : Engine.TensorNarrow(predFlat, 0, 0, expectedPredLen);
            var pred3d = Engine.Reshape(predSlice, new[] { batchSize, stepsUsed, features });
            int keepSteps = seqLen - stepsUsed;
            var combined = keepSteps == 0
                ? pred3d
                : Engine.TensorConcatenate(new[] { Engine.TensorNarrow(src3d, 1, stepsUsed, keepSteps), pred3d }, 1);
            return Engine.Reshape(combined, (int[])input._shape.Clone());
        }

        var shifted = new Tensor<T>(input._shape);

        for (int b = 0; b < batchSize; b++)
        {
            for (int f = 0; f < features; f++)
            {
                for (int t = 0; t < seqLen - stepsUsed; t++)
                {
                    int srcIdx = b * seqLen * features + (t + stepsUsed) * features + f;
                    int dstIdx = b * seqLen * features + t * features + f;
                    if (srcIdx < input.Length && dstIdx < shifted.Length)
                        shifted.Data.Span[dstIdx] = input.Data.Span[srcIdx];
                }

                for (int t = seqLen - stepsUsed; t < seqLen; t++)
                {
                    int predIdx = b * stepsUsed * features + (t - (seqLen - stepsUsed)) * features + f;
                    int dstIdx = b * seqLen * features + t * features + f;
                    if (predIdx < predictions.Length && dstIdx < shifted.Length)
                        shifted.Data.Span[dstIdx] = predictions.Data.Span[predIdx];
                }
            }
        }

        return shifted;
    }

    /// <summary>
    /// Combines multiple prediction chunks into a single long forecast tensor.
    /// </summary>
    /// <param name="predictions">List of prediction tensors.</param>
    /// <param name="totalSteps">Total number of steps requested.</param>
    /// <returns>Combined forecast tensor.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> When the model predicts in smaller chunks, we stitch those
    /// chunks together so you get one continuous forecast sequence.
    /// </para>
    /// </remarks>
    protected virtual Tensor<T> ConcatenatePredictions(List<Tensor<T>> predictions, int totalSteps)
    {
        if (predictions.Count == 0)
            return new Tensor<T>(new[] { 1, totalSteps, NumFeatures });

        int batchSize = predictions[0].Shape[0];
        int features = predictions[0].Shape.Length > 2 ? predictions[0].Shape[2] : NumFeatures;

        var chunks = new List<Tensor<T>>(predictions.Count + 1);
        int currentStep = 0;
        bool canUseTensorOps = true;

        foreach (var pred in predictions)
        {
            int predSteps = pred.Shape.Length > 1 ? pred.Shape[1] : 1;
            int stepsToCopy = Math.Min(predSteps, totalSteps - currentStep);
            if (stepsToCopy <= 0)
                break;

            if (pred.Length != batchSize * predSteps * features)
            {
                canUseTensorOps = false;
                break;
            }

            var pred3d = Engine.Reshape(pred.IsContiguous ? pred : pred.Contiguous(), new[] { batchSize, predSteps, features });
            chunks.Add(stepsToCopy == predSteps ? pred3d : Engine.TensorNarrow(pred3d, 1, 0, stepsToCopy));
            currentStep += stepsToCopy;
            if (currentStep >= totalSteps)
                break;
        }

        if (canUseTensorOps && chunks.Count > 0)
        {
            if (currentStep < totalSteps)
                chunks.Add(new Tensor<T>(new[] { batchSize, totalSteps - currentStep, features }));
            return chunks.Count == 1 ? chunks[0] : Engine.TensorConcatenate(chunks.ToArray(), 1);
        }

        var result = new Tensor<T>(new[] { batchSize, totalSteps, features });
        currentStep = 0;

        foreach (var pred in predictions)
        {
            int predSteps = pred.Shape.Length > 1 ? pred.Shape[1] : 1;
            int stepsToCopy = Math.Min(predSteps, totalSteps - currentStep);

            for (int b = 0; b < batchSize; b++)
            {
                for (int t = 0; t < stepsToCopy; t++)
                {
                    for (int f = 0; f < features; f++)
                    {
                        int srcIdx = b * predSteps * features + t * features + f;
                        int dstIdx = b * totalSteps * features + (currentStep + t) * features + f;
                        if (srcIdx < pred.Length && dstIdx < result.Length)
                            result.Data.Span[dstIdx] = pred.Data.Span[srcIdx];
                    }
                }
            }

            currentStep += stepsToCopy;
            if (currentStep >= totalSteps)
                break;
        }

        return result;
    }

    /// <summary>
    /// Shifts a flattened forecasting window forward by <paramref name="shiftElements"/> values and appends
    /// the leading values of <paramref name="prediction"/>, zero-padding any remainder when <paramref name="prediction"/>
    /// is shorter than the shift. Materializes contiguous buffers up front so non-contiguous tensor views work safely.
    /// </summary>
    private protected Tensor<T> ShiftFlatWindow(
        Tensor<T> input,
        Tensor<T> prediction,
        int shiftElements,
        bool preserveInputShape = false,
        int windowLength = -1)
    {
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        int targetLength = windowLength > 0 ? windowLength : input.Length;
        if (targetLength <= 0)
        {
            return preserveInputShape ? new Tensor<T>((int[])input._shape.Clone()) : new Tensor<T>(new[] { 0 });
        }

        int availableInput = Math.Min(input.Length, targetLength);
        int shift = Math.Max(0, Math.Min(shiftElements, availableInput));
        int keepLen = Math.Max(0, availableInput - shift);
        int fillLen = Math.Max(0, Math.Min(targetLength - keepLen, prediction.Length));
        int padLen = Math.Max(0, targetLength - keepLen - fillLen);

        var parts = new List<Tensor<T>>(3);
        if (keepLen > 0)
        {
            var flatInput = Engine.Reshape(input.Contiguous(), new[] { input.Length });
            parts.Add(Engine.TensorNarrow(flatInput, 0, shift, keepLen).Contiguous());
        }

        if (fillLen > 0)
        {
            var flatPred = Engine.Reshape(prediction.Contiguous(), new[] { prediction.Length });
            parts.Add(Engine.TensorNarrow(flatPred, 0, 0, fillLen).Contiguous());
        }

        if (padLen > 0)
        {
            parts.Add(new Tensor<T>(new[] { padLen }));
        }

        var combined = parts.Count == 0
            ? new Tensor<T>(new[] { targetLength })
            : parts.Count == 1
                ? parts[0]
                : Engine.TensorConcatenate(parts.ToArray(), 0);
        return preserveInputShape && combined.Length == input.Length
            ? Engine.Reshape(combined.Contiguous(), (int[])input._shape.Clone())
            : combined;
    }

    /// <summary>
    /// Concatenates autoregressive step predictions into a single 1-D forecast tensor using engine operations,
    /// materializing any non-contiguous views safely.
    /// </summary>
    private protected Tensor<T> ConcatenateFlatPredictions(List<Tensor<T>> predictions)
    {
        if (predictions is null || predictions.Count == 0)
        {
            return new Tensor<T>(new[] { 0 });
        }

        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        var parts = new List<Tensor<T>>(predictions.Count);
        for (int i = 0; i < predictions.Count; i++)
        {
            var pred = predictions[i];
            if (pred.Length > 0)
            {
                parts.Add(Engine.Reshape(pred.Contiguous(), new[] { pred.Length }));
            }
        }

        if (parts.Count == 0)
        {
            return new Tensor<T>(new[] { 0 });
        }

        return parts.Count == 1 ? parts[0] : Engine.TensorConcatenate(parts.ToArray(), 0);
    }

    /// <summary>
    /// Whether the forward pass applies <see cref="NeuralNetworkBase{T}.Layers"/> one after another. A model that
    /// reshapes or branches between layers returns false, and its activations are recorded from a real forecast.
    /// </summary>
    private protected virtual bool ForwardIsLayerChain => true;

    /// <summary>
    /// Walks the layer stack the way this family's forward passes do: instance-normalize the input and
    /// promote a bare rank-1 series to [1, N] before it reaches the first layer.
    /// </summary>
    /// <remarks>
    /// The generic implementation feeds the raw input straight into Layers[0]. Every forecasting model
    /// here normalizes first and lifts a rank-1 series to a batched one, so the leading ReshapeLayer
    /// received a rank-1 tensor and threw "ReshapeLayer per-sample input element count (1) does not
    /// match output element count". MOMENT, YingLong and TinyTimeMixers each carried a private copy of
    /// this override for exactly that reason and TOTO then hit it too, so it belongs here once rather
    /// than being re-added per model as each shard run surfaces the next one. Models whose forward
    /// differs still override it themselves.
    /// </remarks>
    public override Dictionary<string, Tensor<T>> GetNamedLayerActivations(Tensor<T> input)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));

        var activations = new Dictionary<string, Tensor<T>>();
        if (!UseNativeMode || Layers.Count == 0)
            return activations;
        if (!ForwardIsLayerChain)
            return ObservedLayerActivations(input, activations);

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

    /// <summary>
    /// [1, horizon, Q] quantiles of the first horizon values of every sample: level q reads sorted
    /// position min((int)(q * n), n - 1). False (leaving the element-wise path) when a sample is
    /// shorter than the horizon, a level maps below zero, or a value is NaN (its sort order differs).
    /// Shared by the Monte Carlo quantile forecasters.
    /// </summary>
    private protected bool TrySortedSampleQuantiles(List<Tensor<T>> samples, double[] quantiles, int horizon, out Tensor<T> result)
    {
        result = new Tensor<T>(new[] { 1, horizon, quantiles.Length });
        int n = samples.Count;
        if (n == 0 || horizon <= 0 || quantiles.Length == 0 || !samples.TrueForAll(s => s.Length >= horizon))
            return false;
        var picks = new int[quantiles.Length];
        for (int q = 0; q < quantiles.Length; q++)
        {
            picks[q] = Math.Min((int)(quantiles[q] * n), n - 1);
            if (picks[q] < 0)
                return false;
        }

        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        var rows = new Tensor<T>[n];
        for (int s = 0; s < n; s++)
            rows[s] = Engine.TensorNarrow(Engine.Reshape(samples[s].Contiguous(), new[] { samples[s].Length }), 0, 0, horizon);
        var grid = Engine.TensorStack(rows, 0);
        if (!AiDotNet.Tensors.Engines.Compilation.GraphMode.IsActive
            && !AiDotNet.NeuralNetworks.GraphCaptureCompatibility.IsActive
            && Engine.TensorCountNonzero(Engine.TensorIsNan(grid)) > 0)
            return false;
        var sorted = Engine.TensorSort(grid, 0, false).Values;
        var pickedRows = new Tensor<T>[picks.Length];
        for (int q = 0; q < picks.Length; q++)
            pickedRows[q] = Engine.TensorNarrow(sorted, 0, picks[q], 1);
        var chosen = Engine.TensorConcatenate(pickedRows, 0);
        result = Engine.Reshape(Engine.TensorTranspose(chosen).Contiguous(), new[] { 1, horizon, quantiles.Length });
        return true;
    }

    /// <summary>
    /// Computes sample quantiles using Engine tensor operations, falling back to bulk double-precision
    /// sorting when samples contain NaN, ragged lengths shorter than the horizon, or out-of-range levels.
    /// </summary>
    private protected Tensor<T> ComputeSortedSampleQuantiles(List<Tensor<T>> samples, double[] quantiles, int horizon)
    {
        if (TrySortedSampleQuantiles(samples, quantiles, horizon, out var sortedQuantiles))
            return sortedQuantiles;

        if (samples.Count == 0 || horizon <= 0 || quantiles.Length == 0)
            return new Tensor<T>(new[] { 1, horizon, quantiles.Length });

        var sampleArrays = new double[samples.Count][];
        for (int s = 0; s < samples.Count; s++)
        {
            var contiguous = samples[s].IsContiguous ? samples[s] : samples[s].Contiguous();
            sampleArrays[s] = AiDotNet.Helpers.ConversionsHelper.ToDoubles<T>(contiguous.AsSpan());
        }

        var resultDoubles = new double[horizon * quantiles.Length];
        var stepValues = new double[samples.Count];
        for (int t = 0; t < horizon; t++)
        {
            int count = 0;
            for (int s = 0; s < sampleArrays.Length; s++)
            {
                if (t < sampleArrays[s].Length)
                    stepValues[count++] = sampleArrays[s][t];
            }

            if (count == 0)
                continue;

            Array.Sort(stepValues, 0, count);
            for (int q = 0; q < quantiles.Length; q++)
            {
                int idx = Math.Max(0, Math.Min((int)(quantiles[q] * count), count - 1));
                resultDoubles[t * quantiles.Length + q] = stepValues[idx];
            }
        }

        return new Tensor<T>(
            AiDotNet.Helpers.ConversionsHelper.FromDoubles<T>(resultDoubles),
            new[] { 1, horizon, quantiles.Length });
    }

    /// <summary>
    /// Computes mean and symmetric confidence interval bounds across Monte Carlo forecast samples,
    /// using Engine tensor operations on the finite uniform fast path and falling back to bulk
    /// double-precision reduction/sorting for NaN values, Inf mean overflow, or ragged sample lengths.
    /// </summary>
    private protected (Tensor<T> Forecast, Tensor<T> Lower, Tensor<T> Upper) ComputeSamplePredictionIntervals(
        List<Tensor<T>> samples,
        double confidenceLevel)
    {
        if (samples.Count == 0)
        {
            var empty = new Tensor<T>(new[] { 0 });
            return (empty, empty, empty);
        }

        int horizonLength = samples[0].Length;
        if (horizonLength == 0)
        {
            var empty = new Tensor<T>(new[] { 0 });
            return (empty, empty, empty);
        }

        double alpha = 1.0 - confidenceLevel;
        int lowerIdx = Math.Max(0, Math.Min((int)(samples.Count * alpha / 2), samples.Count - 1));
        int upperIdx = Math.Max(0, Math.Min(samples.Count - 1 - lowerIdx, samples.Count - 1));

        if (samples.TrueForAll(s => s.Length >= horizonLength))
        {
            using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
            var rows = new Tensor<T>[samples.Count];
            for (int s = 0; s < samples.Count; s++)
                rows[s] = Engine.TensorNarrow(Engine.Reshape(samples[s].Contiguous(), new[] { samples[s].Length }), 0, 0, horizonLength);
            var grid = Engine.TensorStack(rows, 0);
            if (Engine.TensorCountNonzero(Engine.TensorIsNan(grid)) == 0)
            {
                var meanForecast = Engine.TensorDivideScalar(
                    Engine.ReduceSum(grid, new[] { 0 }, false),
                    NumOps.FromDouble(samples.Count));
                if (Engine.TensorCountNonzero(Engine.TensorIsInf(meanForecast)) == 0)
                {
                    var sorted = Engine.TensorSort(grid, 0, false).Values;
                    return (
                        meanForecast,
                        Engine.Reshape(Engine.TensorNarrow(sorted, 0, lowerIdx, 1).Contiguous(), new[] { horizonLength }),
                        Engine.Reshape(Engine.TensorNarrow(sorted, 0, upperIdx, 1).Contiguous(), new[] { horizonLength }));
                }
            }
        }

        // Fallback: NaN samples (sorted first under double ordering), Inf mean overflow (e.g. Half),
        // or ragged samples shorter than horizonLength.
        var sampleArrays = new double[samples.Count][];
        for (int s = 0; s < samples.Count; s++)
        {
            var contiguous = samples[s].IsContiguous ? samples[s] : samples[s].Contiguous();
            sampleArrays[s] = AiDotNet.Helpers.ConversionsHelper.ToDoubles<T>(contiguous.AsSpan());
        }

        var meanBuf = new double[horizonLength];
        var lowerBuf = new double[horizonLength];
        var upperBuf = new double[horizonLength];
        var stepValues = new double[samples.Count];

        for (int t = 0; t < horizonLength; t++)
        {
            int count = 0;
            double sum = 0.0;
            for (int s = 0; s < sampleArrays.Length; s++)
            {
                if (t < sampleArrays[s].Length)
                {
                    double val = sampleArrays[s][t];
                    stepValues[count++] = val;
                    sum += val;
                }
            }

            if (count == 0)
                continue;

            Array.Sort(stepValues, 0, count);
            int lIdx = Math.Max(0, Math.Min((int)(count * alpha / 2), count - 1));
            int uIdx = Math.Max(0, Math.Min(count - 1 - lIdx, count - 1));
            meanBuf[t] = sum / count;
            lowerBuf[t] = stepValues[lIdx];
            upperBuf[t] = stepValues[uIdx];
        }

        var shape = new[] { horizonLength };
        return (
            new Tensor<T>(AiDotNet.Helpers.ConversionsHelper.FromDoubles<T>(meanBuf), shape),
            new Tensor<T>(AiDotNet.Helpers.ConversionsHelper.FromDoubles<T>(lowerBuf), shape),
            new Tensor<T>(AiDotNet.Helpers.ConversionsHelper.FromDoubles<T>(upperBuf), shape));
    }

    /// <summary>Requires a numNodes x numNodes adjacency matrix when one is given (shared by the graph models).</summary>
    private protected static void RequireAdjacencyNodeCount(Tensor<T>? adjacency, int numNodes, string paramName)
    {
        if (adjacency is null) return;
        int rows = adjacency.Rank > 0 ? adjacency.Shape[0] : 0;
        int columns = adjacency.Rank > 1 ? adjacency.Shape[1] : 0;
        if (adjacency.Rank != 2 || rows != numNodes || columns != numNodes)
        {
            throw new ArgumentException(
                $"The adjacency matrix is {rows} x {columns}, but the model has {numNodes} " +
                $"nodes (NumNodes). Pass a {numNodes} x {numNodes} matrix, or set NumNodes to the node count of the graph.",
                paramName);
        }
    }

    /// <summary>
    /// The symmetrically normalized adjacency D^-1/2 A D^-1/2 of an [n, n] adjacency, with D the row sums (degrees) of
    /// <paramref name="adjacency"/>. A node whose degree is not positive keeps a zero row and column instead of a
    /// division by zero. Detached and owned by the caller, for graphs kept for the model's lifetime.
    /// </summary>
    /// <remarks>
    /// With A + I this is the renormalized propagation matrix of the first-order graph convolution
    /// (Kipf and Welling 2017; STGCN, Yu et al. 2018, eq. 7); its negation is the scaled Laplacian
    /// 2 L / lambda_max - I with lambda_max = 2 that Chebyshev convolutions use.
    /// </remarks>
    private protected Tensor<T> SymmetricNormalizedAdjacency(Tensor<T> adjacency)
    {
        using var noArena = AiDotNet.Tensors.Helpers.TensorArena.Suspend();
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        int n = adjacency.Shape[0];
        var square = new[] { n, n };
        var matrix = Engine.Reshape(adjacency.Contiguous(), square);
        var degree = Engine.ReduceSum(matrix, new[] { 1 }, false);
        var positive = Engine.TensorGreaterThan(degree, NumOps.Zero);
        var safeDegree = Engine.TensorWhere(positive, degree, Engine.TensorFullLike(degree, NumOps.One));
        var invSqrt = Engine.TensorWhere(
            positive,
            Engine.TensorDivide(Engine.TensorFullLike(degree, NumOps.One), Engine.TensorSqrt(safeDegree)),
            Engine.TensorZerosLike(degree));
        var rowScale = Engine.TensorBroadcastTo(Engine.Reshape(invSqrt, new[] { n, 1 }), square);
        var columnScale = Engine.TensorBroadcastTo(Engine.Reshape(invSqrt, new[] { 1, n }), square);
        return ArenaOwnership.Owned(Engine.TensorMultiply(Engine.TensorMultiply(matrix, rowScale), columnScale));
    }

    /// <summary>
    /// The graph models' default adjacency when none is given: weight 1 on the diagonal, exp(-|i - j| / range)
    /// for nodes within range = max(1, n / 10) of each other, 0 elsewhere; optionally divided by each row's sum.
    /// </summary>
    private protected Tensor<T> ProximityAdjacency(int numNodes, bool rowNormalize)
    {
        // Callers keep the graph for the model's lifetime: build it outside any caller's TensorArena, which would
        // reissue an engine result's buffer after Reset/Dispose, and return storage of its own.
        using var noArena = AiDotNet.Tensors.Helpers.TensorArena.Suspend();
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        int range = Math.Max(1, numNodes / 10);
        var distance = new int[numNodes * numNodes];
        var near = new int[numNodes * numNodes];
        for (int i = 0; i < numNodes; i++)
        {
            for (int j = 0; j < numNodes; j++)
            {
                int d = Math.Abs(i - j);
                distance[i * numNodes + j] = d;
                near[i * numNodes + j] = d <= range ? 1 : 0;
            }
        }

        var square = new[] { numNodes, numNodes };
        var distances = new Tensor<int>(square, new Vector<int>(distance)).Cast<T>();
        var weights = Engine.TensorExp(Engine.TensorDivideScalar(Engine.TensorNegate(distances), NumOps.FromDouble(range)));
        var connected = Engine.TensorWhere(
            new Tensor<int>(square, new Vector<int>(near)).Cast<T>(), weights, Engine.TensorZerosLike(weights));
        // The diagonal is set to exactly 1: a vectorized exp need not return exactly 1 for exp(0).
        var adjacency = Engine.TensorWhere(
            Engine.TensorEquals(distances, NumOps.Zero), Engine.TensorFullLike(weights, NumOps.One), connected);
        if (!rowNormalize || numNodes == 0)
            return ArenaOwnership.Owned(adjacency);

        // Every row holds its diagonal 1, so each row sum is positive.
        return ArenaOwnership.Owned(Engine.TensorDivide(
            adjacency, Engine.TensorBroadcastTo(Engine.ReduceSum(adjacency, new[] { 1 }, true), square)));
    }

    /// <summary>
    /// Applies time-series regression input options (<see cref="TimeSeriesRegressionOptions{T}.LagOrder"/>)
    /// when the model holds a <see cref="TimeSeriesRegressionOptions{T}"/> with non-default settings.
    /// </summary>
    private protected override Tensor<T> PrepareForecastInput(Tensor<T> input)
    {
        if (GetOptions() is not TimeSeriesRegressionOptions<T> tsOpts)
            return input;

        var current = input;

        if (tsOpts.LagOrder > 1 && current.Length > 1)
        {
            current = ApplyCausalLagSmoothing(current, tsOpts.LagOrder);
        }

        return current;
    }

    /// <summary>
    /// Applies time-series regression output options (<see cref="TimeSeriesRegressionOptions{T}.UseIntercept"/>,
    /// <see cref="TimeSeriesRegressionOptions{T}.IncludeTrend"/>,
    /// <see cref="TimeSeriesRegressionOptions{T}.SeasonalPeriod"/>,
    /// <see cref="TimeSeriesRegressionOptions{T}.AutocorrelationCorrection"/>, and
    /// <see cref="TimeSeriesRegressionOptions{T}.MaxPredictionAbsValue"/>) to the forecast tensor.
    /// </summary>
    private protected override Tensor<T> PostProcessForecast(Tensor<T> input, Tensor<T> forecast, double[]? quantiles)
    {
        if (GetOptions() is not TimeSeriesRegressionOptions<T> tsOpts)
            return forecast;

        if (forecast.Length == 0)
            return forecast;

        ResolveForecastLayout(input, forecast, quantiles,
            out int batch, out int horizon, out int features, out int quantileCount);
        var originalShape = (int[])forecast._shape.Clone();
        var work = Engine.Reshape(forecast, new[] { batch, horizon, features, quantileCount });

        if (!tsOpts.UseIntercept)
        {
            work = RemoveInterceptOffset(work);
        }

        if (!tsOpts.IncludeTrend && horizon >= 2)
        {
            work = RemoveLinearTrend(work, quantileCount);
        }

        if (_activeTimeSeriesViewDepth == 0 && tsOpts.SeasonalPeriod > 0 && input.Length > 0)
        {
            work = ApplySeasonalAdjustment(input, work, tsOpts.SeasonalPeriod, batch, horizon, features, quantileCount);
        }

        if (!tsOpts.AutocorrelationCorrection && horizon >= 2)
        {
            work = ApplyAutocorrelationCorrection(input, work, batch, horizon, features, quantileCount);
        }

        var result = Engine.Reshape(work, originalShape);

        double? effectiveMaxAbs = _activeTimeSeriesViewDepth > 0
            ? _activeViewMaxPredictionAbsValueOverride
            : tsOpts.MaxPredictionAbsValue;
        if (effectiveMaxAbs is double maxAbs && maxAbs > 0 && !double.IsNaN(maxAbs) && !double.IsInfinity(maxAbs))
        {
            var maxAbsT = NumOps.FromDouble(maxAbs);
            var scaled = Engine.TensorDivideScalar(result, maxAbsT);
            result = Engine.TensorMultiplyScalar(Engine.Tanh(scaled), maxAbsT);
        }

        return result;
    }

    private static void ResolveForecastLayout(
        Tensor<T> input,
        Tensor<T> forecast,
        double[]? quantiles,
        out int batch,
        out int horizon,
        out int features,
        out int quantileCount)
    {
        quantileCount = quantiles is { Length: > 0 } && forecast.Rank >= 2
            && forecast.Shape[forecast.Rank - 1] == quantiles.Length
            ? quantiles.Length
            : 1;

        if (forecast.Rank == 1)
        {
            batch = 1;
            horizon = forecast.Shape[0];
            features = 1;
            quantileCount = 1;
            return;
        }

        if (forecast.Rank == 2)
        {
            if (quantileCount > 1)
            {
                batch = 1;
                horizon = forecast.Shape[0];
                features = 1;
                return;
            }

            int inputBatch = input.Rank >= 3
                ? input.Shape[0]
                : (input.Rank == 2 && input.Shape[0] == forecast.Shape[0] ? input.Shape[0] : 1);
            if (inputBatch > 1 && forecast.Shape[0] == inputBatch)
            {
                batch = inputBatch;
                horizon = forecast.Shape[1];
                features = 1;
                return;
            }

            if (forecast.Shape[0] == 1)
            {
                batch = 1;
                horizon = forecast.Shape[1];
                features = 1;
                return;
            }

            batch = 1;
            horizon = forecast.Shape[0];
            features = forecast.Shape[1];
            return;
        }

        if (forecast.Rank == 3)
        {
            batch = forecast.Shape[0];
            if (quantileCount > 1)
            {
                horizon = forecast.Shape[1];
                features = 1;
                return;
            }

            horizon = forecast.Shape[1];
            features = forecast.Shape[2];
            return;
        }

        batch = forecast.Shape[0];
        horizon = forecast.Shape[1];
        int denom = Math.Max(1, batch * horizon * quantileCount);
        features = Math.Max(1, forecast.Length / denom);
    }

    [AiDotNet.Attributes.ScalarKernel("Causal lag-window weighted moving average over the time axis.")]
    private Tensor<T> ApplyCausalLagSmoothing(Tensor<T> input, int lagOrder)
    {
        int timeSteps = input.Rank >= 2 ? input.Shape[input.Rank - 2] : input.Shape[0];
        if (timeSteps <= 1)
            return input;

        int effectiveLag = Math.Min(lagOrder, timeSteps);
        int features = input.Rank >= 2 ? input.Shape[input.Rank - 1] : 1;
        int outer = input.Length / (timeSteps * features);
        var src = input.Contiguous().Data.Span;
        var dst = new T[input.Length];

        for (int b = 0; b < outer; b++)
        {
            int batchOffset = b * timeSteps * features;
            for (int t = 0; t < timeSteps; t++)
            {
                int window = Math.Min(effectiveLag, t + 1);
                double weightSum = 0.0;
                for (int k = 0; k < window; k++)
                    weightSum += 1.0 / (k + 1.0);

                for (int f = 0; f < features; f++)
                {
                    double acc = 0.0;
                    for (int k = 0; k < window; k++)
                    {
                        double w = (1.0 / (k + 1.0)) / weightSum;
                        acc += w * NumOps.ToDouble(src[batchOffset + (t - k) * features + f]);
                    }
                    dst[batchOffset + t * features + f] = NumOps.FromDouble(acc);
                }
            }
        }

        return new Tensor<T>(input._shape, new Vector<T>(dst));
    }

    private Tensor<T> RemoveInterceptOffset(Tensor<T> work)
    {
        var mean = Engine.ReduceMean(work, new[] { 1 }, keepDims: true);
        return Engine.TensorSubtract(work, Engine.TensorBroadcastTo(mean, work._shape));
    }

    private Tensor<T> RemoveLinearTrend(Tensor<T> work, int quantileCount)
    {
        int horizon = work.Shape[1];
        if (horizon < 2)
            return work;

        double meanT = 0.5 * (horizon - 1);
        double varT = (double)horizon * ((double)horizon * horizon - 1.0) / 12.0;
        if (varT <= 0.0)
            return work;

        Tensor<T> centeredVec;
        Tensor<T> weightVec;
        using (AiDotNet.Tensors.Engines.Compilation.GraphMode.SuspendRecording())
        {
            var centeredDouble = Engine.TensorAddScalar(Engine.TensorArange<double>(0, horizon, 1), -meanT);
            centeredVec = Engine.Reshape(centeredDouble.Cast<T>(), new[] { 1, horizon, 1, 1 });
            weightVec = Engine.Reshape(Engine.TensorMultiplyScalar(centeredDouble, 1.0 / varT).Cast<T>(), new[] { 1, horizon, 1, 1 });
        }

        var centeredGrid = Engine.TensorBroadcastTo(centeredVec, work._shape);
        var weightGrid = Engine.TensorBroadcastTo(weightVec, work._shape);

        var slope = Engine.ReduceSum(Engine.TensorMultiply(work, weightGrid), new[] { 1 }, keepDims: true);
        if (quantileCount > 1)
        {
            // Apply one common trend across all quantile levels so quantile ordering cannot invert.
            slope = Engine.ReduceMean(slope, new[] { 3 }, keepDims: true);
        }

        var trend = Engine.TensorMultiply(Engine.TensorBroadcastTo(slope, work._shape), centeredGrid);
        return Engine.TensorSubtract(work, trend);
    }

    private static void ResolveInputSeriesLayout(Tensor<T> input, int expectedBatch, out int inBatch, out int historySteps, out int inFeatures)
    {
        if (input.Rank == 1)
        {
            inBatch = 1;
            historySteps = input.Shape[0];
            inFeatures = 1;
            return;
        }

        if (input.Rank == 2)
        {
            if (expectedBatch > 1 && input.Shape[0] == expectedBatch)
            {
                inBatch = expectedBatch;
                historySteps = input.Shape[1];
                inFeatures = 1;
                return;
            }

            if (input.Shape[0] == 1)
            {
                inBatch = 1;
                historySteps = input.Shape[1];
                inFeatures = 1;
                return;
            }

            inBatch = 1;
            historySteps = input.Shape[0];
            inFeatures = input.Shape[1];
            return;
        }

        inBatch = input.Shape[0];
        historySteps = input.Shape[input.Rank - 2];
        inFeatures = input.Shape[input.Rank - 1];
    }

    [AiDotNet.Attributes.ScalarKernel("Per-series periodic seasonal profile accumulation modulo SeasonalPeriod.")]
    private Tensor<T> ApplySeasonalAdjustment(
        Tensor<T> input,
        Tensor<T> work,
        int seasonalPeriod,
        int batch,
        int horizon,
        int features,
        int quantileCount)
    {
        int period = Math.Max(1, seasonalPeriod);
        ResolveInputSeriesLayout(input, batch, out int inBatch, out int historySteps, out int inFeatures);
        if (historySteps <= 0)
            return work;

        var inSpan = input.Contiguous().Data.Span;
        var adjustData = new T[batch * horizon * features];

        for (int b = 0; b < batch; b++)
        {
            int srcBatch = Math.Min(b, inBatch - 1);
            int srcBatchOffset = srcBatch * historySteps * inFeatures;
            for (int f = 0; f < features; f++)
            {
                int srcFeature = Math.Min(f, inFeatures - 1);
                var profile = new double[period];
                var counts = new int[period];
                double seriesMean = 0.0;
                for (int t = 0; t < historySteps; t++)
                {
                    double v = NumOps.ToDouble(inSpan[srcBatchOffset + t * inFeatures + srcFeature]);
                    seriesMean += v;
                    int phase = t % period;
                    profile[phase] += v;
                    counts[phase]++;
                }
                seriesMean /= historySteps;
                for (int p = 0; p < period; p++)
                    profile[p] = counts[p] > 0 ? (profile[p] / counts[p]) - seriesMean : 0.0;

                for (int h = 0; h < horizon; h++)
                {
                    int phase = (historySteps + h) % period;
                    adjustData[(b * horizon + h) * features + f] = NumOps.FromDouble(0.1 * profile[phase]);
                }
            }
        }

        var adjustTensor = new Tensor<T>(new[] { batch, horizon, features, 1 }, new Vector<T>(adjustData));
        return Engine.TensorAdd(work, Engine.TensorBroadcastTo(adjustTensor, work._shape));
    }

    private Tensor<T> ApplyAutocorrelationCorrection(
        Tensor<T> input,
        Tensor<T> work,
        int batch,
        int horizon,
        int features,
        int quantileCount)
    {
        if (horizon < 2 || input.Length == 0)
            return work;

        ResolveInputSeriesLayout(input, batch, out int inBatch, out int historySteps, out int inFeatures);
        if (historySteps < 3 || inBatch <= 0 || inFeatures <= 0 || inBatch * historySteps * inFeatures != input.Length)
            return work;

        // Pure engine-op lag-1 sample autocorrelation so compiled training traces never read
        // traced inputs on the host. Normalize centered values by their per-series peak magnitude
        // before squaring so Half precision neither overflows on large series nor divides 0/0.
        var series = Engine.Reshape(input, new[] { inBatch, historySteps, inFeatures });
        var mean = Engine.ReduceMean(series, new[] { 1 }, keepDims: true);
        var centered = Engine.TensorSubtract(series, Engine.TensorBroadcastTo(mean, series._shape));
        double epsValue = typeof(T) == typeof(Half) ? 1e-4 : 1e-12;
        var eps = NumOps.FromDouble(epsValue);
        var peakAbs = Engine.ReduceMax(Engine.TensorAbs(centered), new[] { 1 }, keepDims: true);
        var safeScale = Engine.TensorAddScalar(peakAbs, eps);
        var normalized = Engine.TensorDivide(centered, Engine.TensorBroadcastTo(safeScale, centered._shape));
        var curr = Engine.TensorNarrow(normalized, 1, 1, historySteps - 1);
        var prev = Engine.TensorNarrow(normalized, 1, 0, historySteps - 1);
        var num = Engine.ReduceSum(Engine.TensorMultiply(curr, prev), new[] { 1 }, keepDims: true);
        var den = Engine.ReduceSum(Engine.TensorMultiply(prev, prev), new[] { 1 }, keepDims: true);

        // When den == 0 all prev entries are 0 so num == 0 and num / (den + eps) == 0.
        // If input contains NaN missing-value markers (ReadsMissingValues), rawRho is NaN; mask non-finite
        // entries to zero using pure engine ops so missing values never poison the forecast.
        var safeDen = Engine.TensorAddScalar(den, eps);
        var rawRho = Engine.TensorDivide(num, safeDen);
        var zeroRho = new Tensor<T>(rawRho._shape);
        var finiteMask = Engine.TensorEquals(rawRho, rawRho);
        var safeRho = Engine.TensorWhere(finiteMask, rawRho, zeroRho);
        var rho = Engine.TensorClamp(safeRho, NumOps.FromDouble(-0.5), NumOps.FromDouble(0.5));
        var coeff = Engine.TensorMultiplyScalar(rho, NumOps.FromDouble(0.05)); // [inBatch, 1, inFeatures]

        if (inBatch > batch)
        {
            coeff = Engine.TensorNarrow(coeff, 0, 0, batch);
        }
        else if (inBatch < batch)
        {
            if (inBatch == 1)
            {
                coeff = Engine.TensorBroadcastTo(coeff, new[] { batch, 1, inFeatures });
            }
            else
            {
                var lastBatch = Engine.TensorBroadcastTo(
                    Engine.TensorNarrow(coeff, 0, inBatch - 1, 1),
                    new[] { batch - inBatch, 1, inFeatures });
                coeff = Engine.TensorConcatenate(new[] { coeff, lastBatch }, 0);
            }
        }

        if (inFeatures > features)
        {
            coeff = Engine.TensorNarrow(coeff, 2, 0, features);
        }
        else if (inFeatures < features)
        {
            if (inFeatures == 1)
            {
                coeff = Engine.TensorBroadcastTo(coeff, new[] { batch, 1, features });
            }
            else
            {
                var lastFeature = Engine.TensorBroadcastTo(
                    Engine.TensorNarrow(coeff, 2, inFeatures - 1, 1),
                    new[] { batch, 1, features - inFeatures });
                coeff = Engine.TensorConcatenate(new[] { coeff, lastFeature }, 2);
            }
        }

        var coeff4D = Engine.Reshape(coeff, new[] { batch, 1, features, 1 });
        var coeffTensor = Engine.TensorBroadcastTo(coeff4D, work._shape);
        var firstSlice = Engine.TensorNarrow(work, 1, 0, 1);
        var zeros = Engine.TensorMultiplyScalar(firstSlice, NumOps.Zero);
        var previousSteps = Engine.TensorNarrow(work, 1, 0, horizon - 1);
        var lagged = Engine.TensorConcatenate(new[] { zeros, previousSteps }, 1);
        return Engine.TensorAdd(work, Engine.TensorMultiply(coeffTensor, lagged));
    }
}
