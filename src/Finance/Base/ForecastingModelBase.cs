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
using AiDotNet.NeuralNetworks.Layers;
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
    public virtual Tensor<T> AutoregressiveForecast(Tensor<T> input, int steps) => RollForecast(input, steps);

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

    /// <summary>
    /// This model as a time-series model that trains on and forecasts one series in a table, for use with
    /// <c>AiModelBuilder&lt;T, Matrix&lt;T&gt;, Vector&lt;T&gt;&gt;</c>.
    /// </summary>
    /// <param name="options">
    /// Settings for the series: its trend and the seasonal period used to fit that trend, the training time limit, early stopping, the seed of the shuffling and the
    /// largest prediction. Null for the defaults. Settings of the network, such as its input length, stay on the network.
    /// </param>
    /// <returns>A view of this model: training it trains this network.</returns>
    /// <exception cref="NotSupportedException">The model is set up for more than one series.</exception>
    /// <remarks>
    /// The view standardizes the series and takes out its trend, and puts both back onto the forecasts. A history shorter
    /// than <see cref="FinancialModelBase{T}.SequenceLength"/> is filled on the left with its first value.
    /// <para><b>For Beginners:</b> Use this when your data is one column of numbers over time, such as daily sales. The
    /// model cuts it into training examples by itself.</para>
    /// </remarks>
    public IQuantileTimeSeriesModel<T> AsTimeSeriesModel(TimeSeriesRegressionOptions<T>? options = null)
        => new ForecasterTimeSeriesView<T>(
            this, options is null ? new TimeSeriesRegressionOptions<T>() : new TimeSeriesRegressionOptions<T>(options));

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This calculates common error metrics (like MAE and RMSE)
    /// so you can see how accurate the forecasts are.
    /// </para>
    /// </remarks>
    public virtual Dictionary<string, T> Evaluate(Tensor<T> inputs, Tensor<T> targets) => ScoreForecast(inputs, targets);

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
    private protected Tensor<T> NormalizeInstanceReversibly(Tensor<T> input, out Vector<T> mean, out Vector<T> std)
        => NormalizeInstanceOnTape(input, DefaultRevInEpsilon, out mean, out std);

    /// <summary>
    /// RevIN reverse (Kim et al. 2022): <c>forecast * std + mean</c> with the statistics returned by the same call's
    /// <see cref="NormalizeInstanceReversibly"/>, one pair per batch row. RevIN is reversible by construction; a model
    /// that normalizes without this step forecasts in normalized space, so <c>P(a x + b) = P(x)</c>.
    /// </summary>
    private protected Tensor<T> DenormalizeInstance(Tensor<T> forecast, Vector<T> mean, Vector<T> std)
    {
        if (forecast is null) throw new ArgumentNullException(nameof(forecast));
        if (mean is null) throw new ArgumentNullException(nameof(mean));
        if (std is null) throw new ArgumentNullException(nameof(std));
        int batch = forecast.Rank > 1 ? forecast.Shape[0] : 1;
        if (mean.Length != batch || std.Length != batch || forecast.Length % batch != 0)
            throw new InvalidOperationException(
                $"The forecast has {batch} rows but the instance normalization had {mean.Length}.");

        var meanT = new Tensor<T>(new[] { batch, 1 }, mean);
        var stdT = new Tensor<T>(new[] { batch, 1 }, std);
        var work = Engine.Reshape(forecast, new[] { batch, forecast.Length / batch });
        var restored = Engine.TensorAdd(Engine.TensorMultiply(work, stdT), meanT);
        return Engine.Reshape(restored, (int[])forecast._shape.Clone());
    }

    /// <summary>
    /// <see cref="NormalizeInstanceReversibly"/> for a model whose core reads its whole input as ONE series: every value
    /// of <paramref name="input"/> shares one mean and one std, and the result keeps the input's shape. Restore the
    /// single-series forecast with <see cref="DenormalizeInstance"/> and the same statistics.
    /// </summary>
    private protected Tensor<T> NormalizeSeriesReversibly(Tensor<T> input, out Vector<T> mean, out Vector<T> std)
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
    private protected Tensor<T> NormalizeLikeSeries(Tensor<T> values, Vector<T> mean, Vector<T> std)
    {
        if (values is null) throw new ArgumentNullException(nameof(values));
        if (mean is null || mean.Length != 1) throw new ArgumentException("One series' mean is required.", nameof(mean));
        if (std is null || std.Length != 1) throw new ArgumentException("One series' std is required.", nameof(std));
        var meanT = new Tensor<T>(new[] { 1, 1 }, mean);
        var stdT = new Tensor<T>(new[] { 1, 1 }, std);
        var work = Engine.Reshape(values, new[] { 1, values.Length });
        var normalized = Engine.TensorDivide(Engine.TensorSubtract(work, meanT), stdT);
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
    /// The statistics are returned as <see cref="Vector{T}"/> because that is what the reverse
    /// (denormalize) step of each model already consumes; only the forward needed to become
    /// differentiable for gradients to reach the model's parameters.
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
        var normalized = NormalizeAlongLastAxis(flat, epsilon, out mean, out std);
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

        var result = Normalize(flat, NumOps.FromDouble(epsilon), out var directMean, out var directStd);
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

    /// <summary>Normalizes each row of a [rows, cols] tensor over its columns, on the tape.</summary>
    private Tensor<T> NormalizeAlongLastAxis(
        Tensor<T> flat, double epsilon, out Vector<T> mean, out Vector<T> std)
    {
        int rows = flat.Shape[0];
        var reduceAxis = new[] { 1 };

        var meanT = Engine.ReduceMean(flat, reduceAxis, keepDims: true);          // [rows, 1]
        var centered = Engine.TensorSubtract(flat, meanT);
        var varianceT = Engine.ReduceMean(
            Engine.TensorMultiply(centered, centered), reduceAxis, keepDims: true);
        var stdT = Engine.TensorSqrt(Engine.TensorAddScalar(varianceT, NumOps.FromDouble(epsilon)));
        var normalized = Engine.TensorDivide(centered, stdT);
        RescaleIfOverflowed(flat, reduceAxis, epsilon, ref normalized, ref meanT, ref stdT);

        mean = ToVectorOffTape(meanT, rows);
        std = ToVectorOffTape(stdT, rows);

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

        var result = new Tensor<T>(new[] { batchSize, totalSteps, features });
        int currentStep = 0;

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
    /// Forecasts <paramref name="steps"/> steps by feeding each forecast back as input: the shared implementation of
    /// <see cref="AutoregressiveForecast"/>.
    /// </summary>
    /// <param name="input">The history: <c>[batch, time, features]</c>, one series <c>[time, features]</c>, a batch of
    /// univariate series <c>[batch, time]</c>, or one flat series <c>[time * features]</c>.</param>
    /// <param name="steps">How many future steps to return.</param>
    /// <param name="pointForecast">Turns one forecast <c>[batch, horizon, outputs]</c> into the values fed back, for a
    /// model with several outputs per step (quantiles); null feeds the forecast itself back.</param>
    /// <returns><c>[batch, steps, outputs]</c>, whatever the rank of the input; a point forecaster has one output per
    /// forecast feature.</returns>
    /// <remarks>
    /// One forward pass covers <see cref="FinancialModelBase{T}.PredictionHorizon"/> steps, so ceil(steps / horizon)
    /// passes run. Every row of a batch rolls forward on its own predictions.
    /// </remarks>
    /// <exception cref="NotSupportedException">More than one horizon is asked of a model that forecasts fewer series than
    /// it reads: its forecast cannot fill the next input window.</exception>
    private protected Tensor<T> RollForecast(Tensor<T> input, int steps, Func<Tensor<T>, Tensor<T>>? pointForecast = null)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (steps < 1) throw new ArgumentOutOfRangeException(nameof(steps), steps, "Steps must be at least 1.");

        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        var window = AsForecastWindow(input);
        int batch = window.Shape[0], length = window.Shape[1], features = window.Shape[2], horizon = PredictionHorizon;
        var chunks = new List<Tensor<T>>();
        int outputFeatures = 0;
        for (int done = 0; done < steps; done += horizon)
        {
            if (done > 0)
            {
                var previous = pointForecast is null ? chunks[chunks.Count - 1] : pointForecast(chunks[chunks.Count - 1]);
                if (previous.Shape[2] != features)
                    throw new NotSupportedException(
                        $"{ModelDisplayName} reads {features} features but forecasts {previous.Shape[2]}, so its forecast cannot fill " +
                        $"the next input window. Ask for at most {horizon} steps (its prediction horizon), or train it with a longer one.");

                // A window shorter than the horizon keeps only the newest predictions.
                int used = Math.Min(horizon, length);
                var newest = used == horizon
                    ? previous
                    : Engine.TensorNarrow(previous, 1, horizon - used, used).Contiguous();
                window = ForecastWindowOps.ShiftWindow(window, newest, length, used);
            }

            var forecast = Forecast(window);
            int cells = batch * horizon;
            if (forecast.Length == 0 || forecast.Length % cells != 0)
                throw new InvalidOperationException(
                    $"{ModelDisplayName} returned [{string.Join(", ", forecast.Shape.ToArray())}] for {batch} series; " +
                    $"expected {horizon} steps for each.");
            outputFeatures = forecast.Length / cells;
            chunks.Add(Engine.Reshape(forecast.Contiguous(), new[] { batch, horizon, outputFeatures }));
        }

        return ForecastWindowOps.ConcatenateLeadingSteps(chunks, steps, outputFeatures);
    }

    /// <summary>
    /// Forecasts <paramref name="inputs"/> and scores the forecast against <paramref name="targets"/>: the shared
    /// implementation of <see cref="Evaluate"/>.
    /// </summary>
    /// <param name="inputs">The input windows.</param>
    /// <param name="targets">The observed future, one value for each forecast value.</param>
    /// <returns>MSE, MAE and RMSE.</returns>
    /// <remarks>
    /// The sums are doubles, divided once: a sum of squared errors passes Half's 65504 long before the mean does.
    /// </remarks>
    /// <exception cref="ArgumentException">The targets are not as many as the forecast values.</exception>
    private protected Dictionary<string, T> ScoreForecast(Tensor<T> inputs, Tensor<T> targets)
    {
        var predictions = ForecastForScoring(inputs, targets);
        var (sumSquared, sumAbsolute, count) = SumSquaredAndAbsoluteError(predictions, targets.Contiguous());
        double mse = sumSquared / count;
        return new Dictionary<string, T>
        {
            ["MSE"] = NumOps.FromDouble(mse),
            ["MAE"] = NumOps.FromDouble(sumAbsolute / count),
            ["RMSE"] = NumOps.FromDouble(Math.Sqrt(mse)),
        };
    }

    /// <summary>The point forecast of <paramref name="inputs"/>, checked to pair one to one with the targets.</summary>
    private protected Tensor<T> ForecastForScoring(Tensor<T> inputs, Tensor<T> targets)
    {
        if (inputs is null) throw new ArgumentNullException(nameof(inputs));
        if (targets is null) throw new ArgumentNullException(nameof(targets));
        var predictions = Forecast(inputs).Contiguous();
        if (targets.Length != predictions.Length || predictions.Length == 0)
            throw new ArgumentException(
                $"The targets [{string.Join(", ", targets.Shape.ToArray())}] do not match the forecast " +
                $"[{string.Join(", ", predictions.Shape.ToArray())}] of {ModelDisplayName}: pass one target for each forecast value.",
                nameof(targets));
        return predictions;
    }

    /// <summary>The input as <c>[batch, time, features]</c>; see <see cref="RollForecast"/> for the accepted layouts.</summary>
    private Tensor<T> AsForecastWindow(Tensor<T> input)
    {
        int features = Math.Max(1, NumFeatures);
        int[]? shape = input.Rank switch
        {
            3 => new[] { input.Shape[0], input.Shape[1], input.Shape[2] },
            2 when input.Shape[1] == features => new[] { 1, input.Shape[0], features },
            2 when features == 1 => new[] { input.Shape[0], input.Shape[1], 1 },
            1 when input.Length % features == 0 => new[] { 1, input.Length / features, features },
            _ => null,
        };
        if (shape is null || input.Length == 0)
            throw new ArgumentException(
                $"{ModelDisplayName} expects [batch, time, {features}] or [time, {features}], got " +
                $"[{string.Join(", ", input.Shape.ToArray())}].", nameof(input));
        return Engine.Reshape(input.Contiguous(), shape);
    }

    /// <summary>
    /// The optimizer a forecaster trains with when the caller supplies none: its declared recipe
    /// (<see cref="FinancialModelBase{T}.CreateRecipeOptimizer"/>) with the gradient clipping of the reference trainer.
    /// </summary>
    /// <param name="learningRate">The learning rate of the model's options.</param>
    /// <param name="gradientClipNorm">The reference trainer's gradient-norm bound, or 0 when it does not clip.</param>
    /// <param name="epochs">The epochs of the model's options, or null when they have none.</param>
    /// <param name="batchSize">The batch size of the model's options, or null when they have none.</param>
    /// <param name="warmupSteps">A warmup the model's options configure, applied to the recipe (0 for none).</param>
    /// <remarks>
    /// The optimizer options clip at norm 1 by default, so a trainer that does not clip has to say so. The model's own
    /// bound (the constructor's <c>maxGradNorm</c>) has to agree: a training step uses the smaller of the two.
    /// </remarks>
    private protected IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> CreateForecastOptimizer(
        double? learningRate, double gradientClipNorm = 0.0, int? epochs = null, int? batchSize = null, int warmupSteps = 0)
    {
        // CreateRecipeOptimizer releases an ONNX session opened before it when it rejects a value, so it runs first.
        var optimizer = CreateRecipeOptimizer(learningRate, warmupSteps);
        if (epochs is < 1 || batchSize is < 1)
        {
            OnnxSession?.Dispose();
            OnnxSession = null;
            throw epochs is < 1
                ? new ArgumentOutOfRangeException(nameof(epochs), epochs, "Epochs must be at least 1.")
                : new ArgumentOutOfRangeException(nameof(batchSize), batchSize, "BatchSize must be at least 1.");
        }

        var options = optimizer.GetOptions();
        if (epochs is { } maxIterations) options.MaxIterations = maxIterations;
        if (options is AiDotNet.Models.Options.GradientBasedOptimizerOptions<T, Tensor<T>, Tensor<T>> gradient)
        {
            gradient.EnableGradientClipping = gradientClipNorm > 0;
            if (gradientClipNorm > 0) gradient.MaxGradientNorm = gradientClipNorm;
        }

        if (batchSize is { } rows)
        {
            switch (options)
            {
                case AiDotNet.Models.Options.AdamOptimizerOptions<T, Tensor<T>, Tensor<T>> adam: adam.BatchSize = rows; break;
                case AiDotNet.Models.Options.AdamWOptimizerOptions<T, Tensor<T>, Tensor<T>> adamW: adamW.BatchSize = rows; break;
            }
        }

        return optimizer;
    }

    /// <summary>
    /// The seed a forecaster draws its first weights from: an explicit seed of the architecture, then
    /// <see cref="ModelOptions.Seed"/>, then 42.
    /// </summary>
    private protected int InitializationSeed
        => Architecture.HasExplicitRandomSeed && Architecture.RandomSeed is int own ? own : Options?.Seed ?? 42;

    /// <summary>
    /// Fills a dense layer with PyTorch's <c>nn.Linear</c> default, which the reference forecasters train from: weights
    /// and biases uniform in ±1/√<paramref name="inputs"/>. Any other layer keeps its own initialization.
    /// </summary>
    private protected void InitializeLikeTorchLinear(ILayer<T> layer, int inputs, int outputs, Random random)
    {
        if (layer is not DenseLayer<T> dense) return;
        double bound = 1.0 / Math.Sqrt(inputs);
        double Draw() => (2 * random.NextDouble() - 1) * bound;
        AiDotNet.TextToSpeech.CodecBased.TorchParameters.Linear(Engine, dense, inputs, outputs, Draw, Draw);
    }

    /// <summary>
    /// The version of this model's network, raised when saved weights no longer give the same forecast. Files with a lower
    /// version are refused.
    /// </summary>
    private protected virtual int NetworkVersion => 0;

    /// <inheritdoc/>
    /// <remarks>
    /// Also declares the version of the network. A file saved with an older one is refused before any of it is read, so the
    /// model stays as it was.
    /// </remarks>
    protected override void RegisterState(AiDotNet.Models.ModelStateRegistry<T> state)
    {
        base.RegisterState(state);
        if (NetworkVersion > 0)
            state.DeclareLayoutVersion($"{ModelDisplayName}.$network", NetworkVersion,
                $"This {ModelDisplayName} model was saved by a version with a different network, so it cannot be loaded. Train the model "
                + "again and save it with this version.");
    }

    private string ModelDisplayName
    {
        get
        {
            string name = GetType().Name;
            int arity = name.IndexOf('`');
            return arity < 0 ? name : name.Substring(0, arity);
        }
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
    /// Throws when quantiles are requested from a model whose published version gives point forecasts only.
    /// </summary>
    private protected void RejectQuantiles(double[]? quantiles)
    {
        if (quantiles is { Length: > 0 }) throw QuantilesNotSupported();
    }

    /// <summary>The error of a model whose published version gives point forecasts only.</summary>
    private protected NotSupportedException QuantilesNotSupported()
    {
        string name = GetType().Name;
        int arity = name.IndexOf('`');
        return new NotSupportedException(
            $"{(arity < 0 ? name : name.Substring(0, arity))} does not support quantile forecasting: the published model "
            + "gives point forecasts only. Pass null for a point forecast. For an interval of one width around it, build "
            + "with AiModelBuilder.ConfigureUncertaintyQuantification, the ConformalPrediction method and calibration data, "
            + "and call AiModelResult.PredictWithUncertainty.");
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
        if (Engine.TensorCountNonzero(Engine.TensorIsNan(grid)) > 0)
            return false;
        var sorted = Engine.TensorSort(grid, 0, false).Values;
        var chosen = Engine.TensorIndexSelect(sorted, new Tensor<int>(new[] { picks.Length }, new Vector<int>(picks)), 0);
        result = Engine.Reshape(Engine.TensorTranspose(chosen).Contiguous(), new[] { 1, horizon, quantiles.Length });
        return true;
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
}
