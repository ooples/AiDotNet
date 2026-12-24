using System;
using System.Collections.Generic;
using System.Threading;
using Newtonsoft.Json;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.DirectGpu;

namespace AiDotNet.TimeSeries;

/// <summary>
/// Provides a base class for all time series forecasting models in the library.
/// </summary>
/// <typeparam name="T">The numeric data type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// This abstract class defines the common interface and functionality that all time series models share,
/// including training, prediction, evaluation, and serialization/deserialization capabilities.
/// </para>
/// <para>
/// Time series models capture temporal dependencies in data and use patterns learned from historical
/// observations to predict future values. This base class provides the foundation for implementing
/// various time series forecasting algorithms like ARIMA, Exponential Smoothing, TBATS, and more complex
/// machine learning approaches.
/// </para>
/// <para>
/// <b>For Beginners:</b>
/// A time series model helps predict future values based on past observations.
///
/// Think of a time series like a sequence of measurements taken over time - for example,
/// daily temperatures, monthly sales, or hourly website visits. These models analyze the patterns
/// in historical data to make predictions about what will happen next.
///
/// This base class is like a blueprint that all specific time series models follow.
/// It ensures that every model can:
/// - Be trained on historical data to learn patterns
/// - Make predictions for future periods based on what it learned
/// - Evaluate how accurate its predictions are compared to actual values
/// - Be saved to disk and loaded later without retraining
///
/// Time series models are used in many real-world applications, including:
/// - Weather forecasting
/// - Stock market prediction
/// - Demand planning for retail
/// - Energy consumption forecasting
/// - Website traffic prediction
/// </para>
/// </remarks>
public abstract partial class TimeSeriesModelBase<T> : IRecordsUsedSeed, ITimeSeriesModel<T>, IConfigurableModel<T>, IModelShape,
    ITrainingEpochReporter<T>, AiDotNet.Models.Parameters.IParameterManifestProvider, AiDotNet.Models.Parameters.IParameterChunkSource<T>
{
    /// <summary>
    /// Gets the seed the last random draws came from, or null when nothing was drawn or no seed was recorded.
    /// </summary>
    /// <remarks>
    /// With no seed set, a random one is drawn and kept here. Setting the seed to this value repeats the run. It is saved and loaded with the rest of the state.
    /// </remarks>
    public int? UsedSeed { get; private protected set; }

    /// <summary>Exposes canonical registered state for device-side checkpoints.</summary>
    public virtual IEnumerable<AiDotNet.Models.Parameters.ParameterChunk<T>> GetParameterStateChunks()
    {
        _ = Components;
        return AiDotNet.Models.Parameters.ParameterChunkRestore<T>.Read(
            this, typeof(TimeSeriesModelBase<T>), _parameterRegistry, GetParameters);
    }

    /// <summary>Streams state in manifest order without flattening tensor-backed components.</summary>
    public virtual IEnumerable<Tensor<T>> GetParameterChunks()
        => GetParameterStateChunks().Select(chunk => chunk.Tensor);

    /// <summary>Restores canonical tensor chunks on their device, preserving custom setters and hooks.</summary>
    public virtual void SetParameterChunks(IEnumerable<Tensor<T>> chunks)
    {
        _ = Components;
        AiDotNet.Models.Parameters.ParameterChunkRestore<T>.Restore(
            this, typeof(TimeSeriesModelBase<T>), chunks, _parameterRegistry, SetParameters,
            () =>
            {
                // Canonical tensors stay authoritative until a caller requests the packed view.
                _modelParametersDirty = !_legacyModelParametersRegistered;
                OnParametersRestored();
            });
    }

    // --- declared state (ModelStateRegistry) ---
    // Identical in every model base because these bases are siblings over the same interfaces rather
    // than one hierarchy; the logic itself lives once in ModelStateRegistry/ModelStateEnvelope.

    /// <summary>State that is not a parameter vector, declared once and persisted by this base.</summary>
    private AiDotNet.Models.ModelStateRegistry<T> _declaredState = new();
    private bool _declaredStateRegistered;

    /// <summary>
    /// Declare state here that the parameter vector does not carry -- a retained training set,
    /// fitted knots, kernel centres, an ensemble's children. Both halves of the payload are driven
    /// by the declaration, so they cannot drift.
    /// </summary>
    /// <param name="state">The registry to declare into.</param>
    protected virtual void RegisterState(AiDotNet.Models.ModelStateRegistry<T> state)
    {
        AiDotNet.Helpers.FitSeed.Declare(state, nameof(UsedSeed), () => UsedSeed, seed => UsedSeed = seed);
        if (!ListSettings(Options).Any()) return;
        state.DeclareSetting(
            "TimeSeriesModelBase.ListSettings",
            () => ListSettings(Options).ToDictionary(
                property => property.Name, property => JsonConvert.SerializeObject(property.GetValue(Options))),
            values =>
            {
                foreach (var property in ListSettings(Options))
                {
                    if (values.TryGetValue(property.Name, out var json))
                        property.SetValue(Options, JsonConvert.DeserializeObject(json, property.PropertyType));
                }
            });
    }

    /// <summary>The settings that hold several numbers, names or enum values, such as the kernel size of every stack.</summary>
    private static IEnumerable<System.Reflection.PropertyInfo> ListSettings(object options)
        => options.GetType().GetProperties(System.Reflection.BindingFlags.Public | System.Reflection.BindingFlags.Instance)
            .Where(property => property.GetGetMethod() is not null && property.GetSetMethod() is not null
                && property.GetIndexParameters().Length == 0
                && (property.PropertyType.IsArray
                    ? property.PropertyType.GetElementType()
                    : property.PropertyType.IsGenericType && property.PropertyType.GetGenericTypeDefinition() == typeof(List<>)
                        ? property.PropertyType.GetGenericArguments()[0]
                        : null) is { } element
                && (element.IsPrimitive || element.IsEnum || element == typeof(string)));

    /// <summary>Generated state declarations for fields declared across this model's hierarchy.</summary>
    /// <param name="state">The registry to declare into.</param>
    /// <remarks>
    /// Emitted by ModelStateGenerator into the partial model, so a model author declares nothing. The
    /// hand-written <c>RegisterState</c> beside it exists only for state the classifier genuinely
    /// cannot place; anything it CAN place belongs here, where it cannot be forgotten.
    /// </remarks>
    protected virtual void RegisterGeneratedState(AiDotNet.Models.ModelStateRegistry<T> state)
    {
        RegisterGeneratedStateCore(state);
    }

    /// <summary>The declared state, registered once and lazily so it runs after the constructor.</summary>
    protected AiDotNet.Models.ModelStateRegistry<T> DeclaredState
    {
        get
        {
            if (!_declaredStateRegistered)
            {
                _declaredStateRegistered = true;
                RegisterGeneratedState(_declaredState);
                RegisterLegacyParameterVectorReaders(_declaredState);
                RegisterState(_declaredState);
            }
            return _declaredState;
        }
    }

    /// <summary>
    /// Payloads written before version 2 carried the packed parameter vector as declared state, and for an
    /// untrained model that was its only copy. Those entries are still read; they are no longer written,
    /// because the payload's parameter block now carries the same values.
    /// </summary>
    private void RegisterLegacyParameterVectorReaders(AiDotNet.Models.ModelStateRegistry<T> state)
    {
        foreach (var name in new[] { "TimeSeriesModelBase.ModelParameters", "TimeSeriesModelBase._modelParameters" })
        {
            state.Declare(name, () => ModelParameters, value =>
            {
                if (value is not null && value.Length > 0) ModelParameters = value;
            });
            state.ReadOnlyFromLegacyPayloads(name);
        }
    }
    /// <summary>
    /// Replaces the loss this model trains against, for the models that can accept one.
    /// </summary>
    /// <param name="lossFunction">The loss to adopt.</param>
    /// <remarks>
    /// <para>
    /// The base deliberately does <b>not</b> implement <see cref="ISupportsLossFunction{T}"/>: the
    /// TimeSeries family is split on whether an arbitrary loss is even meaningful. DeepAR trains a
    /// Gaussian likelihood over its own (mean, scale) head, the Temporal Fusion Transformer's
    /// quantile pinball loss defines the shape of its [B, H*Q] output, and DLinear fuses an analytic
    /// MSE gradient into its update — for those, a substituted loss trains the wrong objective, not
    /// merely a worse one.
    /// </para>
    /// <para>
    /// So the capability is declared per model: point forecasters (NBEATS, N-HiTS, Informer,
    /// Autoformer) implement <see cref="ISupportsLossFunction{T}"/> and delegate here; the intrinsic
    /// ones simply don't implement it, and the type system reports that rather than a runtime throw.
    /// </para>
    /// </remarks>
    protected void ApplyLossFunction(ILossFunction<T> lossFunction)
    {
        if (lossFunction is null)
        {
            throw new ArgumentNullException(nameof(lossFunction));
        }

        if (IsTrained)
        {
            throw new InvalidOperationException(
                "The loss function cannot be changed after training; construct a new model instead.");
        }

        _defaultLossFunction = lossFunction;

        // Mirror onto the options so a TrainCore that reads Options.LossFunction and the
        // DefaultLossFunction/ComputeGradients path cannot disagree about which loss is in use.
        Options.LossFunction = lossFunction;
    }

    /// <summary>
    /// The training loss, as the tape-capable type the gradient loops require.
    /// </summary>
    /// <remarks>
    /// The tape paths call <c>ComputeTapeLoss</c>, which lives on
    /// <see cref="LossFunctions.LossFunctionBase{T}"/> rather than on <see cref="ILossFunction{T}"/>.
    /// Resolving it here yields one legible error instead of an <see cref="InvalidCastException"/>
    /// surfacing from inside a backward pass. Defaults to the model's configured loss, which is
    /// mean squared error unless the caller supplied another.
    /// </remarks>
    protected ILossFunction<T> TrainingLoss => DefaultLossFunction;

    /// <inheritdoc />
    public Func<TrainingProgress<T>, bool>? TrainingEpochCallback { get; set; }

    /// <summary>Wall-clock start of the current training run, for progress snapshots.</summary>
    private DateTime _trainingStartedUtc;

    /// <summary>Best monitored loss seen so far in this run; drives the patience counter.</summary>
    private double _bestMonitoredLoss;

    /// <summary>Consecutive epochs without an improvement of at least EarlyStoppingMinDelta.</summary>
    private int _epochsWithoutImprovement;

    /// <summary>
    /// Why the current run stopped before exhausting its epoch budget, or null if it ran to
    /// completion. Useful for diagnostics and surfaced in tests.
    /// </summary>
    public string? TrainingStopReason { get; private set; }

    /// <summary>
    /// Configuration options for the time series model.
    /// </summary>
    /// <remarks>
    /// <para>
    /// These options control the core behavior of the time series model, including how much
    /// historical data is considered, whether trends or seasonality are modeled, and how errors
    /// are handled.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b>
    /// Think of these options as settings that determine how the model works:
    /// - LagOrder: How many past values to consider (like remembering the last 5 days to predict tomorrow)
    /// - IncludeTrend: Whether to account for ongoing trends (like sales steadily increasing over time)
    /// - SeasonalPeriod: Whether there are regular patterns (like retail sales spiking every December)
    /// - AutocorrelationCorrection: Whether to fix systematic errors in predictions
    /// </para>
    /// </remarks>
    protected TimeSeriesRegressionOptions<T> Options { get; set; }

    /// <summary>
    /// The seed for one of this model's random streams.
    /// </summary>
    /// <param name="fallback">The fixed seed the stream has always used.</param>
    /// <returns>A seed derived from the recorded root and this stream's identifier.</returns>
    /// <remarks>
    /// <para>Every deep time-series model used a hard-coded seed (42, 12345) and ignored <c>Options.Seed</c>, so two
    /// runs with different seeds were the same run. Seed-to-seed variance could not be measured, and an ensemble over
    /// seeds was a single model repeated.</para>
    /// <para>The derivation is a SplitMix64 finalizer over (seed, stream), so streams stay distinct from each other and
    /// from neighbouring seeds. It is deterministic across processes, unlike <see cref="HashCode"/>.</para>
    /// </remarks>
    protected int SeedOr(int fallback) => DeriveSeed(RunSeed, fallback);

    // Every stochastic component shares the root, including models that use a reference's seed directly.
    private protected int RunSeed => UsedSeed ??= _constructionSeed;

    private readonly int _constructionSeed;

    /// <summary>A reproducible seed for stream <paramref name="stream"/> of a run seeded with <paramref name="seed"/>.</summary>
    internal static int DeriveSeed(int seed, int stream)
    {
        unchecked
        {
            ulong z = ((ulong)(uint)seed << 32) | (uint)stream;
            z += 0x9E3779B97F4A7C15UL;
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9UL;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBUL;
            z ^= z >> 31;
            // 30 bits: callers add per-layer offsets (seed + i * 1000) and must not overflow.
            return (int)(z & 0x3FFFFFFF);
        }
    }

    /// <inheritdoc/>
    public virtual ModelOptions GetOptions() => Options;

    /// <summary>
    /// Provides numeric operations for the specific type T.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This property provides mathematical operations appropriate for the generic type T,
    /// allowing the algorithm to work consistently with different numeric types like
    /// float, double, or decimal.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b>
    /// This is a helper that knows how to do math (addition, multiplication, etc.) with
    /// your specific number type, whether that's a regular double, a precise decimal value,
    /// or something else. It allows the model to work with different types of numbers
    /// without changing its core logic.
    /// </para>
    /// </remarks>
    protected INumericOperations<T> NumOps { get; private set; }

    /// <summary>
    /// Gets the global execution engine for vector operations.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This property provides access to the execution engine (CPU or GPU) for performing
    /// vectorized operations. The engine is determined by the global AiDotNetEngine configuration
    /// and allows automatic fallback from GPU to CPU when GPU is not available.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b>
    /// This gives access to either CPU or GPU processing for faster computations.
    /// The system automatically chooses the best available option and falls back to CPU
    /// if GPU acceleration is not available.
    /// </para>
    /// </remarks>
    protected IEngine Engine => AiDotNetEngine.Current;

    /// <summary>
    /// The 0/1 mask (in T) of the finite entries: |x| &lt;= MaxValue holds for them only (NaN compares false and
    /// infinity is above it). Not <c>Engine.TensorIsFinite</c>, which converts each element through IConvertible
    /// and throws InvalidCastException for Half, which does not implement it.
    /// </summary>
    private protected Tensor<T> FiniteMask(Tensor<T> values)
    {
        var magnitude = Engine.TensorAbs(values);
        return Engine.TensorAdd(
            Engine.TensorLessThan(magnitude, NumOps.MaxValue), Engine.TensorEquals(magnitude, NumOps.MaxValue));
    }

    /// <summary>
    /// <paramref name="values"/> with NaN and both infinities replaced by zero (<c>nan_to_num(x, 0, 0, 0)</c>), for
    /// any T: <c>Engine.TensorNanToNum</c> has the IConvertible conversion of <see cref="FiniteMask"/>'s note.
    /// </summary>
    private protected Tensor<T> ZeroNonFinite(Tensor<T> values) =>
        Engine.TensorWhere(FiniteMask(values), values, Engine.TensorZerosLike(values));

    /// <summary>
    /// Copies <paramref name="parameters"/> into <paramref name="snapshot"/> (allocated on the first call and reused),
    /// on whichever device holds them: the best-epoch checkpoint a training loop restores at its end.
    /// </summary>
    /// <remarks>
    /// One engine copy per tensor. Cloning on the host instead downloaded every GPU-resident parameter at each
    /// improving epoch (96 MB for N-BEATS's 24M weights), and the element-by-element restore wrote each value through
    /// the indexer, so the checkpoint cost more than the epoch it protected (AiDotNet#1804).
    /// </remarks>
    private protected Tensor<T>[] SnapshotParameters(IReadOnlyList<Tensor<T>> parameters, Tensor<T>[]? snapshot)
        => AiDotNet.Training.TensorCheckpoint<T>.Capture(parameters, snapshot);

    /// <summary>Writes a <see cref="SnapshotParameters"/> checkpoint back into <paramref name="parameters"/>.</summary>
    private protected void RestoreParameters(IReadOnlyList<Tensor<T>> parameters, Tensor<T>[] snapshot)
        => AiDotNet.Training.TensorCheckpoint<T>.Restore(parameters, snapshot);

    /// <summary>
    /// Trains one batch on the gradient tape: the fused compiled plan (forward, backward and optimizer update as
    /// one plan, GPU-resident on a GPU engine, a fused CPU kernel otherwise) when it applies, the eager tape with
    /// <paramref name="optimizer"/> when it does not.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This is the one training-step entry point for every tape-trained forecaster: supply the trainable layers
    /// (or loose tensors through <paramref name="extraParameters"/>), a <c>[B, ...]</c> batch, the forward that
    /// runs the model's tape graph, and the loss. Nothing model-specific about fusion, residency or fallback lives
    /// in the model: <see cref="Training.TapeTrainingStepper{T}"/> owns it, the same code
    /// <c>NeuralNetworkBase</c> trains through.
    /// </para>
    /// <para>
    /// Keep the batch shape constant across steps where the data allows: each distinct shape is its own compiled
    /// plan, so a loop that drops invalid samples per batch (varying B) recompiles instead of replaying.
    /// </para>
    /// </remarks>
    /// <returns>The batch loss.</returns>
    private protected T TrainTapeBatch(
        IReadOnlyList<ITrainableLayer<T>> layers,
        Tensor<T> input,
        Tensor<T> target,
        Func<Tensor<T>, Tensor<T>> forward,
        Func<Tensor<T>, Tensor<T>, Tensor<T>> computeLoss,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> optimizer,
        IReadOnlyList<Tensor<T>>? extraParameters = null,
        double gradientClip = 0.0)
        => TapeStepper.Step(new Training.FusedTrainingStepRequest<T>
        {
            Layers = layers,
            Input = input,
            Target = target,
            Forward = forward,
            ComputeLoss = computeLoss,
            Optimizer = optimizer,
            ExtraParameters = extraParameters,
            ModelGradientClip = gradientClip,
        });

    /// <summary>The model's tape training stepper (fused session plus eager fallback).</summary>
    private protected Training.TapeTrainingStepper<T> TapeStepper => _tapeStepper ??= new Training.TapeTrainingStepper<T>(this);

    private Training.TapeTrainingStepper<T>? _tapeStepper;

    /// <summary>Whether the most recent training step ran on the fused compiled plan.</summary>
    internal bool LastTrainingStepFused => _tapeStepper?.LastStepFused ?? false;

    /// <summary>Training steps this model has run on the fused compiled plan.</summary>
    internal int FusedTrainingStepCount => _tapeStepper?.FusedStepCount ?? 0;

    /// <summary>Training steps this model has run on the eager tape.</summary>
    internal int EagerTrainingStepCount => _tapeStepper?.EagerStepCount ?? 0;

    /// <summary>
    /// Gets or sets the trained model parameters.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Contains the values that the model has learned during training, such as coefficients
    /// for different lags, trend components, and seasonal factors.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b>
    /// These are the numerical values the model learns during training that tell it exactly
    /// how much influence each past observation should have on the prediction. They're like
    /// the recipe ingredients with specific measurements that the model has figured out work best.
    /// </para>
    /// </remarks>
    // Not declared state: the parameter block of the payload carries these values (the registry, or this
    // vector itself for a model that registers nothing). Declaring the property and its field as well
    // wrote every weight twice more.
    [AiDotNet.Attributes.Scratch]
    protected Vector<T> ModelParameters
    {
        get
        {
            if (_modelParametersDirty)
            {
                _modelParameters = _parameterRegistry.GetParameters();
                _modelParametersDirty = false;
            }
            return _modelParameters;
        }
        set { _modelParameters = value; _modelParametersDirty = false; }
    }

    [AiDotNet.Attributes.Scratch]
    private Vector<T> _modelParameters = new(0);
    [AiDotNet.Attributes.Scratch]
    private bool _modelParametersDirty;

    /// <summary>
    /// Indicates whether the model has been trained.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This flag is set to true after the model has been successfully trained on data.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b>
    /// This is like a switch that gets turned on once the model has learned from your data.
    /// It helps prevent errors by making sure you don't try to use the model for predictions
    /// before it's ready.
    /// </para>
    /// </remarks>
    protected bool IsTrained { get; set; } = false;

    /// <summary>
    /// The default loss function used for gradient computation.
    /// </summary>
    /// <summary>
    /// The loss reported by <see cref="DefaultLossFunction"/> and used by <c>ComputeGradients</c>.
    /// Not readonly so <see cref="SetLossFunction"/> can replace it; see that method for why a
    /// model whose loss is intrinsic to its architecture must override and reject.
    /// </summary>
    private ILossFunction<T> _defaultLossFunction;

    /// <summary>
    /// Gets the last computed error metrics when the model was evaluated.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Contains accuracy metrics calculated during model evaluation, such as MAE, RMSE, and MAPE.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b>
    /// These numbers tell you how accurate the model's predictions are compared to actual values.
    /// Lower numbers mean better predictions. They're like a scorecard for the model's performance.
    /// </para>
    /// </remarks>
    protected Dictionary<string, T> LastEvaluationMetrics { get; private set; } = new Dictionary<string, T>();

    /// <summary>
    /// Initializes a new instance of the TimeSeriesModelBase class with the specified options.
    /// </summary>
    /// <param name="options">The configuration options for the time series model.</param>
    /// <exception cref="ArgumentNullException">Thrown when options is null.</exception>
    /// <exception cref="ArgumentException">Thrown when options contain invalid values.</exception>
    /// <remarks>
    /// <para>
    /// This constructor validates the provided options, initializes the model with the specified
    /// configuration, and sets up the numeric operations appropriate for the data type.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b>
    /// This constructor sets up the basic configuration for any time series model.
    ///
    /// It takes an options object that specifies important settings like:
    /// - How many past values to consider (lag order)
    /// - Whether to include a trend component (like steady growth or decline)
    /// - The length of seasonal patterns (e.g., 7 for weekly, 12 for monthly)
    /// - Whether to correct for autocorrelation in errors (systematic errors)
    ///
    /// It also checks that these settings make sense - for example, you can't have a negative
    /// number of past values or a seasonal period less than 2.
    /// </para>
    /// </remarks>
    protected TimeSeriesModelBase(TimeSeriesRegressionOptions<T> options)
    {
        // Validate options
        if (options == null)
        {
            throw new ArgumentNullException(nameof(options), "Time series options cannot be null.");
        }

        ValidateOptions(options);

        // Arm the per-layer initialization seed scope before any layer is built: this model is not a NeuralNetworkBase,
        // so its layers otherwise drew their seeds from whatever sequence the last model constructed on this thread left
        // armed, and equal seeds gave run-order-dependent weights. Report the root only when a stream is used.
        _constructionSeed = AiDotNet.Helpers.FitSeed.Choose(options.Seed
            ?? AiDotNet.NeuralNetworks.Layers.LayerInitializationSeedScope.AmbientFallbackSeed);
        AiDotNet.NeuralNetworks.Layers.LayerInitializationSeedScope.ResetForModelConstruction(_constructionSeed);
        Options = options;
        NumOps = MathHelper.GetNumericOperations<T>();
        ModelParameters = new Vector<T>(0); // Initialize with empty vector
        _defaultLossFunction = options.LossFunction ?? new MeanSquaredErrorLoss<T>();
    }

    /// <summary>
    /// Validates the provided time series options to ensure they are within acceptable ranges.
    /// </summary>
    /// <param name="options">The options to validate.</param>
    /// <exception cref="ArgumentException">Thrown when any option is invalid.</exception>
    /// <remarks>
    /// <para>
    /// Checks that LagOrder is non-negative, SeasonalPeriod is either 0 (no seasonality) or at least 2,
    /// and that other parameters have reasonable values.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b>
    /// This method makes sure the settings you've chosen for your model make logical sense.
    /// For example, you can't look back a negative number of time periods, and a seasonal
    /// pattern must repeat at least every 2 periods to be considered seasonal.
    /// </para>
    /// </remarks>
    protected virtual void ValidateOptions(TimeSeriesRegressionOptions<T> options)
    {
        if (options.LagOrder < 0)
        {
            throw new ArgumentException("Lag order must be non-negative.", nameof(options));
        }

        if (options.SeasonalPeriod < 0)
        {
            throw new ArgumentException("Seasonal period must be non-negative.", nameof(options));
        }

        if (options.SeasonalPeriod == 1)
        {
            throw new ArgumentException("Seasonal period must be at least 2 if seasonality is enabled.", nameof(options));
        }

        // Additional model-specific validation can be implemented in derived classes
    }

    /// <summary>
    /// Trains the time series model using the provided input data and target values.
    /// </summary>
    /// <param name="x">The input features matrix.</param>
    /// <param name="y">The target values vector.</param>
    /// <exception cref="ArgumentNullException">Thrown when x or y is null.</exception>
    /// <exception cref="ArgumentException">Thrown when the dimensions of x and y don't match or when the data is insufficient.</exception>
    /// <remarks>
    /// <para>
    /// This method validates the input data, prepares the model for training, performs the actual
    /// training algorithm, and sets the IsTrained flag once complete.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b>
    /// Training is the process where the model learns patterns from historical data.
    ///
    /// During training, the model analyzes the relationship between:
    /// - Input features (x): These might include past values, time indicators, or external factors
    /// - Target values (y): The actual observed values we want to predict
    ///
    /// After training, the model will have learned parameters that capture the patterns
    /// in your data, which it can then use to make predictions for new inputs.
    ///
    /// This is an abstract method, meaning each specific model type (ARIMA, TBATS, etc.)
    /// will implement its own training algorithm.
    /// </para>
    /// </remarks>
    /// <summary>
    /// Cancellation token that is active during training. Derived classes should check
    /// <c>TrainingCancellationToken.IsCancellationRequested</c> in their training loops
    /// to support both caller-initiated cancellation and wall-clock timeout from
    /// <see cref="TimeSeriesRegressionOptions{T}.MaxTrainingTimeSeconds"/>.
    /// </summary>
    protected CancellationToken TrainingCancellationToken { get; private set; } = CancellationToken.None;

    /// <summary>
    /// Auto-scaled guard threshold computed from training data.
    /// Set to 1000 * max(|y|) during training. Falls back to 1e15 if not trained.
    /// </summary>
    private double _autoGuardThreshold = 1e15;

    // The evenly spaced time index of the training rows (first value and step), when the first column of the
    // training matrix was one, and the number of training observations.
    private bool _timeAxisKnown;
    private double _timeAxisStart;
    private double _timeAxisStep;
    private int _timeAxisLength;

    // The number of columns of the feature matrix the model was trained on, or UnknownFeatureWidth when this instance
    // has not been trained (or was restored from a checkpoint that does not carry it). Zero is a real width.
    private const int UnknownFeatureWidth = -1;
    private int _trainedFeatureColumns = UnknownFeatureWidth;

    /// <summary>
    /// Checks a <see cref="PredictSingle"/> input of a model that reads it as one row of the feature matrix
    /// <see cref="Predict(Matrix{T})"/> takes (for a model trained on a time index, the one time to predict): it must
    /// have as many values as that matrix had columns when the model was trained. A history of values has another
    /// length and used to be read as a row whose first value is a time, answering for a different time silently.
    /// </summary>
    /// <exception cref="ArgumentNullException"><paramref name="input"/> is null.</exception>
    /// <exception cref="ArgumentException"><paramref name="input"/> is not one feature row.</exception>
    private protected void ValidateFeatureRow(Vector<T> input)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        int columns = _trainedFeatureColumns;
        if (columns != UnknownFeatureWidth && input.Length != columns)
        {
            throw new ArgumentException(
                $"Input length ({input.Length}) must equal the number of feature columns the model was trained on ({columns}): " +
                $"{GetType().Name}.PredictSingle takes one row of the feature matrix that Predict takes (for a model trained " +
                "on a time index, the time to predict). To forecast the values after a history, use Forecast(history, steps).",
                nameof(input));
        }
    }

    // The deterministic baseline a stationary model was fitted around: level + slope * t + seasonal[t mod period],
    // t counted from the first training observation. All zero when the model fits none.
    private double _baselineLevel;
    private double _baselineSlope;
    private double[] _baselineSeasonal = Array.Empty<double>();

    // The coefficients of the regressors fitted together with the baseline, in the order they were given.
    private double[] _baselineCoefficients = Array.Empty<double>();

    /// <summary>The coefficients of the regressors last fitted together with the baseline.</summary>
    private protected double[] BaselineRegressorCoefficients => _baselineCoefficients;

    /// <summary>
    /// Fits the deterministic baseline <see cref="TimeSeriesRegressionOptions{T}.Trend"/> asks for (a level, a
    /// linear trend, and seasonal levels when the series has a period) and returns the series less that baseline:
    /// the stationary part a model of movement around a level is fitted to.
    /// </summary>
    /// <param name="arOrder">The autoregressive order the candidates are compared with.</param>
    /// <param name="regressors">
    /// Columns the series is regressed on together with the baseline, each as long as the series. Their fitted
    /// effect is removed from the returned series too, and their coefficients are kept in
    /// <see cref="BaselineRegressorCoefficients"/>.
    /// </param>
    private protected double[] FitBaselineAndRemove(double[] series, int arOrder, double[][]? regressors = null)
    {
        int period = Options.SeasonalPeriod >= 2
            ? Options.SeasonalPeriod
            : Options.Trend == AiDotNet.Enums.AutoRegressiveTrend.Auto ? ArimaEstimation.DetectSeasonalPeriod(series) : 0;
        (_baselineLevel, _baselineSlope, _baselineSeasonal, _baselineCoefficients) =
            ArimaEstimation.ChooseBaseline(series, Options.Trend, period, arOrder, regressors);
        double[] deviations = WithoutBaseline(series);
        if (regressors is not null)
        {
            for (int k = 0; k < regressors.Length; k++)
            {
                for (int t = 0; t < deviations.Length; t++) deviations[t] -= _baselineCoefficients[k] * regressors[k][t];
            }
        }

        return deviations;
    }

    /// <summary>The quasi-Newton iterations a likelihood fit with no option of its own may take per start.</summary>
    private protected const int ArmaFitMaxIterations = 1000;

    /// <summary>
    /// The improvement of the log-likelihood below which a likelihood fit with no option of its own stops: 1e-8, the
    /// order of statsmodels' own stopping point, so the fit's forecast is within rounding of the maximum's.
    /// </summary>
    private protected const double ArmaFitTolerance = 1e-8;

    /// <summary>
    /// Fits the deterministic baseline <see cref="TimeSeriesRegressionOptions{T}.Trend"/> asks for (chosen as in
    /// <see cref="FitBaselineAndRemove"/>), the regressors, and ARMA(p, q) errors around them together by exact
    /// Gaussian maximum likelihood (<see cref="ArimaMaximumLikelihood.FitRegression"/>, the estimator of
    /// statsmodels' <c>SARIMAX(endog, exog, order=(p, 0, q), trend=...)</c>), and returns the series less the
    /// fitted baseline and regressor effects with the errors' coefficients. Least squares for the baseline and a
    /// separate fit of the errors, as <see cref="FitBaselineAndRemove"/> leaves to its caller, is a different
    /// estimator: the baseline it gives ignores the errors' correlation. When the likelihood cannot be evaluated
    /// (too few values, a perfect fit) the least-squares baseline and the Hannan-Rissanen fit of what it leaves are
    /// returned instead.
    /// </summary>
    private protected (double[] Deviations, double[] Ar, double[] Ma) FitBaselineWithArmaErrors(
        double[] series, int p, int q, double[][]? regressors, int maxIterations, double tolerance)
        => FitBaselineWithArmaErrors(series, p, q, regressors, maxIterations, tolerance, refineFallback: false, out _);

    /// <summary>
    /// <see cref="FitBaselineWithArmaErrors(double[], int, int, double[][], int, double)"/>, also reporting the
    /// innovation variance the exact likelihood concentrated out, and optionally refining the fallback.
    /// </summary>
    /// <param name="series">The series.</param>
    /// <param name="p">The autoregressive order of the errors.</param>
    /// <param name="q">The moving-average order of the errors.</param>
    /// <param name="regressors">Regressors fitted with the baseline, or null.</param>
    /// <param name="maxIterations">The most quasi-Newton iterations per start (and fallback refinement passes).</param>
    /// <param name="tolerance">The improvement of the log-likelihood below which the search stops.</param>
    /// <param name="refineFallback">
    /// When the likelihood cannot be evaluated, pass <paramref name="maxIterations"/> and <paramref name="tolerance"/>
    /// to the conditional (Hannan-Rissanen) fallback so it refines its first estimate, as a model whose options
    /// configured that refinement asks; otherwise the fallback keeps the unrefined first estimate.
    /// </param>
    /// <param name="innovationVariance">
    /// The concentrated σ² of the exact fit (the mean of the squared innovations, each scaled by its Kalman
    /// prediction variance), or null when the fallback was taken and the caller must estimate the variance from
    /// the fallback's own residuals.
    /// </param>
    private protected (double[] Deviations, double[] Ar, double[] Ma) FitBaselineWithArmaErrors(
        double[] series, int p, int q, double[][]? regressors, int maxIterations, double tolerance, bool refineFallback,
        out double? innovationVariance)
    {
        innovationVariance = null;
        int period = Options.SeasonalPeriod >= 2
            ? Options.SeasonalPeriod
            : Options.Trend == AiDotNet.Enums.AutoRegressiveTrend.Auto ? ArimaEstimation.DetectSeasonalPeriod(series) : 0;
        var terms = ArimaEstimation.ChooseBaselineTerms(series, Options.Trend, period, Math.Max(1, p), regressors);
        double[][] columns = ArimaEstimation.BaselineColumns(series.Length, terms.Constant, terms.Linear, terms.Period, regressors);
        var fit = ArimaMaximumLikelihood.FitRegression(series, columns, p, q, maxIterations, tolerance, TrainingCancellationToken);
        if (fit is null)
        {
            double[] fallback = FitBaselineAndRemove(series, Math.Max(1, p), regressors);
            var first = ArimaEstimation.FitArma(
                fallback, Enumerable.Range(1, p).ToArray(), Enumerable.Range(1, q).ToArray(), constant: false,
                refineFallback ? maxIterations : 0, refineFallback ? tolerance : 0.0);
            var ar = new double[p];
            var ma = new double[q];
            Array.Copy(first.Ar, ar, Math.Min(p, first.Ar.Length));
            Array.Copy(first.Ma, ma, Math.Min(q, first.Ma.Length));
            return (fallback, ar, ma);
        }

        if (fit.Variance > 0.0 && !double.IsInfinity(fit.Variance)) innovationVariance = fit.Variance;
        (_baselineLevel, _baselineSlope, _baselineSeasonal, _baselineCoefficients) = ArimaEstimation.BaselineFromCoefficients(
            fit.Beta, terms.Constant, terms.Linear, terms.Period, regressors?.Length ?? 0);
        double[] deviations = WithoutBaseline(series);
        if (regressors is not null)
        {
            for (int k = 0; k < regressors.Length; k++)
            {
                for (int t = 0; t < deviations.Length; t++) deviations[t] -= _baselineCoefficients[k] * regressors[k][t];
            }
        }

        return (deviations, fit.Ar, fit.Ma);
    }

    // The time at which TrendOffsetAt is zero: the last training observation.
    private double _trendAnchor;

    /// <summary>
    /// Fits the deterministic baseline and returns the series less its linear trend, at the level it ends on: what
    /// a model that reads windows of values (a network, mostly) is trained on, so that it need not carry a series
    /// past the range it has seen. The season stays in the series for the model to learn.
    /// <see cref="TrendOffsetAt"/> is what was taken out at each time; it is zero at the last observation, and
    /// zero everywhere when no trend is fitted (<see cref="AiDotNet.Enums.AutoRegressiveTrend.None"/>, a level
    /// alone, or a series the baseline finds no trend in), in which case the series is returned as it is.
    /// </summary>
    private protected double[] RemoveFittedTrend(double[] series)
    {
        FitBaselineAndRemove(series, 1);
        _trendAnchor = series.Length - 1;
        var kept = new double[series.Length];
        for (int t = 0; t < series.Length; t++) kept[t] = series[t] - TrendOffsetAt(t);
        return kept;
    }

    /// <summary>
    /// Declares that the model is trained on its series as it is (counts, for one, which have no additive
    /// trend to take out): <see cref="TrendOffsetAt"/> is then zero.
    /// </summary>
    private protected void KeepSeriesAsIs()
    {
        _baselineSlope = 0.0;
        _trendAnchor = 0.0;
    }

    /// <summary>The trend taken out at a time counted from the first training observation.</summary>
    private protected double TrendOffsetAt(int time) => _baselineSlope * (time - _trendAnchor);

    /// <summary>
    /// The time just past a series of <paramref name="length"/> values given without times: it is taken to end
    /// where training ended, or to run past that when it is longer than the training series.
    /// </summary>
    private protected int EndOf(int length) => Math.Max(_timeAxisLength, length);

    /// <summary>
    /// The time each row of a one-column input asks a windowed forecaster about, counted from the first training
    /// observation. With a time index learned in training, a row's own time index. Without one, or when the
    /// column is a placeholder (several rows of one value, which no time index is), as many rows as training
    /// observations are those observations and any other number of rows are the steps after them.
    /// </summary>
    private protected int[] ForecastPositions(Matrix<T> input, int trained)
    {
        if (_timeAxisKnown && !IsPlaceholder(ArimaEstimation.FirstColumn(input))) return TimePositions(input);
        var positions = new int[input.Rows];
        int first = input.Rows == trained ? 0 : trained;
        for (int i = 0; i < positions.Length; i++) positions[i] = first + i;
        return positions;
    }

    // Several rows that all carry one value: a column filled in to give a row count, not a time index.
    private static bool IsPlaceholder(double[] column)
    {
        if (column.Length < 2) return false;
        for (int i = 1; i < column.Length; i++)
        {
            if (column[i] != column[0]) return false;
        }

        return true;
    }

    /// <summary>The fitted baseline at a time counted from the first training observation.</summary>
    private protected double DeterministicBaselineAt(int time) =>
        ArimaEstimation.BaselineAt(_baselineLevel, _baselineSlope, _baselineSeasonal, time);

    /// <summary>A series that starts where training started, less the fitted baseline.</summary>
    private protected double[] WithoutBaseline(double[] series)
    {
        var deviations = new double[series.Length];
        for (int t = 0; t < series.Length; t++) deviations[t] = series[t] - DeterministicBaselineAt(t);
        return deviations;
    }

    /// <summary>
    /// The time each row of <paramref name="input"/> asks about, counted from the first training observation
    /// (the number of training observations is the first step past them). See <see cref="StepsAhead"/>.
    /// </summary>
    private protected int[] TimePositions(Matrix<T> input)
    {
        int[] positions = StepsAhead(input);
        for (int i = 0; i < positions.Length; i++) positions[i] += _timeAxisLength - 1;
        return positions;
    }

    /// <summary>The number of observations the model was last trained on.</summary>
    private protected int TrainedSeriesLength => _timeAxisLength;

    /// <summary>Whether the training rows were labelled with an evenly spaced time index in their first column.</summary>
    private protected bool HasTimeAxis => _timeAxisKnown;

    /// <summary>The time index a position (counted from the first training observation) is labelled with.</summary>
    private protected double TimeAxisValueAt(int position) => _timeAxisStart + _timeAxisStep * position;

    /// <summary>
    /// How many steps past the end of training each row of <paramref name="input"/> asks about: 1 is the first
    /// step after the last training observation, 0 and below are times inside training (0 the last observation).
    /// When training was given a time index in its first column, a row's own time index says which step it is;
    /// otherwise row <c>i</c> is the <c>i</c>-th time from the start of training, as it is for the autoregressive
    /// models.
    /// </summary>
    /// <exception cref="ArgumentException">A row's time index is before the start of training or is not a number.</exception>
    private protected int[] StepsAhead(Matrix<T> input)
    {
        int rows = input.Rows;
        var steps = new int[rows];
        double[] column = _timeAxisKnown ? ArimaEstimation.FirstColumn(input) : Array.Empty<double>();
        if (!_timeAxisKnown || column.Length != rows || IsPlaceholder(column))
        {
            for (int i = 0; i < rows; i++) steps[i] = i - _timeAxisLength + 1;
            return steps;
        }

        int[] positions = ArimaEstimation.ResolvePositions(column, rows, true, _timeAxisStart, _timeAxisStep, _timeAxisLength);
        for (int i = 0; i < rows; i++) steps[i] = positions[i] - _timeAxisLength + 1;
        return steps;
    }

    // A negative, model-specific marker cannot be confused with a valid legacy LagOrder. Version 1
    // introduced the stable-ID checkpoint layout between the parameter values and metric records.
    // Version 2 writes the parameter registry whenever its layout is resolved, trained or not, behind
    // an explicit flag; before it, an untrained model's components travelled only as declared state.
    private const int SerializationMagic = unchecked((int)0xA1D07E51);
    private const int CurrentSerializationVersion = 2;
    private const int MaxCheckpointTensorRank = 32;

    /// <inheritdoc />
    public void Train(Matrix<T> x, Vector<T> y) => Train(x, y, CancellationToken.None);

    public void Train(Matrix<T> x, Vector<T> y, CancellationToken callerToken)
    {
        // Fail fast if already cancelled — don't discard existing trained state
        callerToken.ThrowIfCancellationRequested();

        // Input validation
        ValidateTrainingInputs(x, y);

        // Reset model state before training
        Reset();

        // Auto-scale guard threshold from training data: 1000x max observed absolute value.
        // This adapts overflow protection to the dataset scale instead of a fixed magic number.
        double maxAbsY = 0;
        if (y.Length > 0)
        {
            // Largest finite |y| (NaN and infinite values are ignored)
            var absY = Tensor<T>.FromVector(Engine.Abs(y));
            var finiteAbsY = ZeroNonFinite(absY);
            maxAbsY = Math.Max(maxAbsY, NumOps.ToDouble(Engine.TensorMaxValue(finiteAbsY)));
        }
        _autoGuardThreshold = maxAbsY > 0 ? maxAbsY * 1000.0 : 1e15;

        // The time index the rows were labelled with, if the first column is one, and how many observations the
        // series held: what a later Predict needs to tell which times it is being asked about.
        _timeAxisKnown = ArimaEstimation.TryLearnTimeIndex(ArimaEstimation.FirstColumn(x), out _timeAxisStart, out _timeAxisStep);
        _timeAxisLength = y.Length;
        _trainedFeatureColumns = x.Columns;

        // Create a linked CancellationTokenSource that combines:
        // 1. The caller's token (for external cancellation)
        // 2. A wall-clock timeout from MaxTrainingTimeSeconds (safety net)
        // Whichever fires first wins.
        using var linkedCts = CancellationTokenSource.CreateLinkedTokenSource(callerToken);
        if (Options.MaxTrainingTimeSeconds > 0)
        {
            linkedCts.CancelAfter(TimeSpan.FromSeconds(Options.MaxTrainingTimeSeconds));
        }
        TrainingCancellationToken = linkedCts.Token;

        _trainingStartedUtc = DateTime.UtcNow;
        _bestMonitoredLoss = double.PositiveInfinity;
        _epochsWithoutImprovement = 0;
        TrainingStopReason = null;

        try
        {
            // Zero-alloc training after warmup (AiDotNet #1804): activate a
            // TensorArena for the whole TrainCore so every per-op forward /
            // backward temporary is served from a reused pool instead of a
            // fresh GC allocation — the PyTorch caching-allocator equivalent,
            // and the ~25% per-op allocation cost that made N-BEATS training
            // ~3x slower than PyTorch on CPU. Activation is BASE-CLASS level,
            // so EVERY TimeSeries model inherits it transparently (mirrors what
            // NeuralNetworkBase already does for neural-network models); the
            // per-step recycle is automatic via GradientTape.Dispose ->
            // TensorArena.Reset (Tensors), so models that run one tape per step
            // need no arena code of their own. Model weights and optimizer
            // moments are plain-heap Tensors (new Tensor<T>), so they persist
            // across the per-step reset; only Engine-op scratch comes from the
            // arena, and nothing arena-backed escapes TrainCore.
            using var trainingArena = AiDotNet.Tensors.Helpers.TensorArena.Create();

            // Perform model-specific training (implemented by derived classes)
            TrainCore(x, y);
        }
        catch (OperationCanceledException)
        {
            // Training was cancelled by MaxTrainingTimeSeconds timeout.
            // The model may have partial training — mark as trained with whatever
            // state was achieved. This is industry standard: early stopping produces
            // a usable (if suboptimal) model rather than failing completely.
        }
        finally
        {
            // A fit that is not an epoch loop (an exact likelihood search, say) never calls ReportEpoch, yet stops at
            // its best complete candidate when the token fires and returns a usable model. Record why here, before
            // the linked token is cleared, so TrainingStopReason keeps its "null only if it ran to completion"
            // contract; a more specific reason an epoch loop already recorded is kept.
            if (linkedCts.IsCancellationRequested)
            {
                TrainingStopReason ??=
                    "training stopped: cancellation requested (e.g. MaxTrainingTimeSeconds elapsed or caller " +
                    "cancellation); the model holds the best fit completed before it";
            }

            TrainingCancellationToken = CancellationToken.None;
            // The compiled training plan and its optimizer moments (GPU buffers on a GPU engine) serve only this
            // run: the next Train call brings a fresh optimizer, which starts a fresh plan anyway.
            _tapeStepper?.Session.Reset(stickyDisable: false);
        }

        // Mark the model as trained (even after early cancellation)
        IsTrained = true;
    }

    /// <summary>
    /// Reports a completed training epoch, and reports whether training should continue.
    /// </summary>
    /// <param name="epoch">The zero-based index of the epoch that just finished.</param>
    /// <param name="totalEpochs">The planned epoch budget, or 0 when unknown/unbounded.</param>
    /// <param name="monitoredLoss">
    /// The epoch's loss. Pass validation loss when a validation split is in use, otherwise the mean
    /// training loss — this is the quantity early stopping watches.
    /// </param>
    /// <returns><c>true</c> to keep training; <c>false</c> to stop after this epoch.</returns>
    /// <remarks>
    /// <para>
    /// Derived classes that own an epoch loop should call this once per epoch and <c>break</c> when
    /// it returns <c>false</c>. It deliberately does not cancel
    /// <see cref="TrainingCancellationToken"/>: loops throw on that token, which would skip the
    /// best-epoch-weights restore that runs after the loop and leave a diverged model behind. An
    /// early stop must leave the model in its best usable state, so it is reported as a return
    /// value for the loop to break on.
    /// </para>
    /// <para>
    /// A non-finite loss (NaN/Infinity) never counts as an improvement, so a diverged run exhausts
    /// its patience and stops rather than training on to the epoch budget.
    /// </para>
    /// </remarks>
    protected bool ReportEpoch(int epoch, int totalEpochs, T monitoredLoss)
    {
        string? stopReason = null;

        // (a) Let anything observing the build (the facade's ConfigureTrainingCallback chain) see
        //     the epoch and veto further training.
        var callback = TrainingEpochCallback;
        if (callback is not null)
        {
            var progress = new TrainingProgress<T>(
                epoch: epoch,
                totalEpochs: totalEpochs,
                loss: monitoredLoss,
                metrics: null,
                elapsed: DateTime.UtcNow - _trainingStartedUtc);

            if (!callback(progress))
            {
                stopReason = $"training callback requested abort at epoch {epoch}";
            }
        }

        // (b) Apply patience-based early stopping to the monitored loss. A NaN/Infinity loss fails
        //     this comparison, so it counts as a non-improving epoch.
        if (Options.UseEarlyStopping)
        {
            double loss = NumOps.ToDouble(monitoredLoss);
            if (loss < _bestMonitoredLoss - Options.EarlyStoppingMinDelta)
            {
                _bestMonitoredLoss = loss;
                _epochsWithoutImprovement = 0;
            }
            else if (++_epochsWithoutImprovement >= Options.EarlyStoppingPatience)
            {
                stopReason ??=
                    $"early stopping at epoch {epoch}: no improvement greater than " +
                    $"{Options.EarlyStoppingMinDelta} for {Options.EarlyStoppingPatience} epochs";
            }
        }

        if (stopReason is not null)
        {
            TrainingStopReason ??= stopReason;
            return false;
        }

        // A wall-clock/caller cancellation also stops the run before its epoch budget; record why so
        // TrainingStopReason honours its "null only if it ran to completion" contract.
        if (TrainingCancellationToken.IsCancellationRequested)
        {
            TrainingStopReason ??=
                $"training stopped at epoch {epoch}: cancellation requested (e.g. MaxTrainingTimeSeconds " +
                "elapsed or caller cancellation)";
            return false;
        }

        return true;
    }

    /// <summary>
    /// Performs the model-specific training algorithm.
    /// </summary>
    /// <param name="x">The input features matrix.</param>
    /// <param name="y">The target values vector.</param>
    /// <remarks>
    /// <para>
    /// This abstract method must be implemented by derived classes to perform the actual model training.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b>
    /// This is where the specific math and algorithms for each type of time series model are implemented.
    /// Different models (like ARIMA, Exponential Smoothing, etc.) will have their own unique ways of
    /// finding patterns in the data.
    /// </para>
    /// </remarks>
    protected virtual void TrainCore(Matrix<T> x, Vector<T> y)
    {
        // Default: tape-based training handles parameter updates
    }

    /// <summary>
    /// Validates the training input data before proceeding with training.
    /// </summary>
    /// <param name="x">The input features matrix.</param>
    /// <param name="y">The target values vector.</param>
    /// <exception cref="ArgumentNullException">Thrown when x or y is null.</exception>
    /// <exception cref="ArgumentException">Thrown when the dimensions of x and y don't match or when the data is insufficient.</exception>
    /// <remarks>
    /// <para>
    /// This method verifies that the input data meets the requirements for model training,
    /// including checking dimensions, sample size, and consistency.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b>
    /// Before the model starts learning, this method checks that your data is valid and properly formatted.
    /// It ensures that:
    /// - You have provided both input features and target values
    /// - The number of examples matches the number of target values
    /// - You have enough data points to train the model effectively
    /// - There are no obvious inconsistencies in your data structure
    /// </para>
    /// </remarks>
    protected virtual void ValidateTrainingInputs(Matrix<T> x, Vector<T> y)
    {
        if (x == null)
        {
            throw new ArgumentNullException(nameof(x), "Input features matrix cannot be null.");
        }

        if (y == null)
        {
            throw new ArgumentNullException(nameof(y), "Target values vector cannot be null.");
        }

        if (x.Rows != y.Length)
        {
            throw new ArgumentException(
                $"Number of rows in input matrix ({x.Rows}) must match the length of target vector ({y.Length}).");
        }

        if (x.Rows <= Options.LagOrder)
        {
            throw new ArgumentException(
                $"Number of samples ({x.Rows}) must be greater than lag order ({Options.LagOrder}).");
        }

        // Check for sufficient data to handle seasonality
        if (Options.SeasonalPeriod > 0 && x.Rows < 2L * Options.SeasonalPeriod)
        {
            throw new ArgumentException(
                $"For seasonal models, the number of samples ({x.Rows}) should be at least twice the seasonal period ({Options.SeasonalPeriod}).");
        }

        // Additional validation can be added in derived classes
    }

    /// <summary>
    /// Generates forecasts using the trained time series model.
    /// </summary>
    /// <param name="input">The input features matrix.</param>
    /// <returns>A vector of forecasted values.</returns>
    /// <exception cref="InvalidOperationException">Thrown when the model has not been trained.</exception>
    /// <exception cref="ArgumentNullException">Thrown when input is null.</exception>
    /// <exception cref="ArgumentException">Thrown when input has incorrect dimensions.</exception>
    /// <remarks>
    /// <para>
    /// This method validates that the model is trained and the input data is valid, then
    /// generates predictions for each row in the input matrix using the model-specific
    /// prediction algorithm.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b>
    /// This method uses the patterns learned during training to predict future values.
    ///
    /// The input matrix typically contains:
    /// - Past values of the time series
    /// - Time indicators (e.g., month, day of week)
    /// - Any external factors that might influence the forecast
    ///
    /// The output is a vector of predicted values, one for each row in the input matrix.
    /// Each prediction represents what the model thinks will happen at that future time point.
    /// </para>
    /// </remarks>
    public virtual Vector<T> Predict(Matrix<T> input)
    {
        // Suppress tape recording during inference
        using var _noGrad = new NoGradScope<T>();

        // Check if model is trained
        if (!IsTrained)
        {
            throw new InvalidOperationException("The model must be trained before making predictions.");
        }

        // Validate input
        ValidatePredictionInput(input);

        // Generate predictions for each input row
        return TimeSeriesEngineOps<T>.PredictRows(input, PredictSingle);
    }

    /// <summary>
    /// Validates the input data for prediction.
    /// </summary>
    /// <param name="input">The input features matrix.</param>
    /// <exception cref="ArgumentNullException">Thrown when input is null.</exception>
    /// <exception cref="ArgumentException">Thrown when input has incorrect dimensions.</exception>
    /// <remarks>
    /// <para>
    /// This method verifies that the input data for prediction is valid and has the correct dimensions.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b>
    /// Before making predictions, this method checks that your input data is properly formatted.
    /// It ensures that:
    /// - You have provided input features
    /// - The input has the correct structure (number of features/columns)
    /// - The data meets any model-specific requirements
    /// </para>
    /// </remarks>
    /// <summary>
    /// Guards a prediction value against NaN, Infinity, and extreme overflow.
    /// Returns a clamped finite value. All time series models should call this
    /// before storing predictions to prevent cascading numerical instability
    /// in recursive/autoregressive forecasting loops.
    /// </summary>
    /// <param name="value">The raw prediction value.</param>
    /// <param name="maxAbsValue">
    /// Maximum allowed absolute value. If not specified, uses the priority chain:
    /// (1) user-configured <see cref="TimeSeriesRegressionOptions{T}.MaxPredictionAbsValue"/>,
    /// (2) auto-scaled from training data (1000x max |y|),
    /// (3) fallback to 1e15.
    /// </param>
    /// <returns>A finite, clamped value.</returns>
    protected T GuardPrediction(T value, double maxAbsValue = -1)
    {
        // Priority chain: explicit parameter > user option > auto-scaled > 1e15 fallback
        double threshold = GuardThreshold(maxAbsValue);

        var d = NumOps.ToDouble(value);
        if (double.IsNaN(d) || double.IsInfinity(d) || Math.Abs(d) > threshold)
        {
            var safe = double.IsNaN(d) ? 0.0 : d;
            var clamped = MathPolyfill.Clamp(safe, -threshold, threshold);
            return NumOps.FromDouble(clamped);
        }
        return value;
    }

    /// <summary>
    /// Set when this model is a component whose output is combined with other terms before the user-facing cap is
    /// applied (TimeSeriesRegression's error model): the component then keeps only its numerical guard, since capping
    /// it to <see cref="TimeSeriesRegressionOptions{T}.MaxPredictionAbsValue"/> first could change the sign of the sum.
    /// </summary>
    internal bool IsCombinedComponent { get; set; }

    private double GuardThreshold(double maxAbsValue)
        => maxAbsValue > 0
            ? maxAbsValue
            : (IsCombinedComponent ? null : Options.MaxPredictionAbsValue) ?? _autoGuardThreshold;

    /// <summary>
    /// <see cref="GuardPrediction"/> applied to every element of <paramref name="values"/> as whole-tensor ops:
    /// NaN becomes zero and anything beyond the threshold, infinities included, is clamped to it.
    /// </summary>
    /// <returns>The guarded values, flattened in row-major order.</returns>
    protected Vector<T> GuardPredictions(Tensor<T> values, double maxAbsValue = -1)
    {
        double threshold = GuardThreshold(maxAbsValue);
        var finite = AiDotNet.Helpers.NanToNumHelper.Apply(Engine, values, 0.0, threshold, -threshold);
        return Engine.TensorClamp(finite, NumOps.FromDouble(-threshold), NumOps.FromDouble(threshold)).ToVector();
    }

    /// <summary>
    /// Answers a one-column time-index input (the public supervised calling convention) with the model's own forecasts,
    /// for models that read a lookback window of <paramref name="window"/> values (more than one, so a one-column input
    /// cannot itself be a window). Each row asks about a time (<see cref="ForecastPositions"/>). A time inside
    /// training gets the one-step forecast from the observations before it (the first, which has none, gets the
    /// training mean), and a time past the end the forecast that many steps ahead, each appended to the history
    /// for the next. A history shorter than the window is extended to the left by
    /// repeating its first value.
    /// A model whose multi-step forecast is not that recursion (Chronos holds the context's scale over the horizon)
    /// passes it as <paramref name="forecastSteps"/>, which then gives the times past the training series. A model that
    /// reads a shorter history as it is (Chronos masks what is missing) passes <paramref name="extendShortHistory"/>
    /// false.
    /// </summary>
    /// <remarks>
    /// The fitted trend is handled here: <paramref name="forecastNext"/> and <paramref name="forecastSteps"/> are
    /// given values with <see cref="TrendOffsetAt"/> taken out and answer in the same terms, and the offset of
    /// each answer's own time is put back. For a model that fitted none the offset is zero.
    /// </remarks>
    /// <returns>False when the input is a matrix of windows rather than a time index; the caller then reads its rows.</returns>
    protected bool TryForecastTimeIndex(Matrix<T> input, Vector<T> trainingSeries, int window, Func<Vector<T>, T> forecastNext,
        out Vector<T> predictions, Func<Vector<T>, int, Vector<T>>? forecastSteps = null, bool extendShortHistory = true)
    {
        if (input == null) throw new ArgumentNullException(nameof(input), "Input features matrix cannot be null.");
        if (forecastNext == null) throw new ArgumentNullException(nameof(forecastNext));
        predictions = new Vector<T>(0);
        if (input.Columns != 1 || window <= 1) return false;
        if (trainingSeries.Length == 0) throw new InvalidOperationException("The model must be trained before predicting.");
        if (input.Rows == 0) return true;

        int trained = trainingSeries.Length;
        int[] positions = ForecastPositions(input, trained);
        int beyond = Math.Max(positions.Max() - trained + 1, 0);
        Vector<T> detrended = WithoutTrend(trainingSeries, trained);
        T[] observed = detrended.ToArray();

        // The answers in the model's own terms, by time: those inside training that were asked for, then the
        // steps past it.
        var answers = new T[trained + beyond];
        var asked = new bool[trained + beyond];
        T level = NumOps.FromDouble(ArimaEstimation.ToDoubles(trainingSeries).Average());
        foreach (int position in positions)
        {
            if (position >= trained || asked[position]) continue;
            asked[position] = true;
            answers[position] = position == 0
                ? level
                : forecastNext(LookbackWindow(observed, position, window, extendShortHistory));
        }

        if (beyond > 0 && forecastSteps != null)
        {
            T[] steps = forecastSteps(detrended, beyond).ToArray();
            Array.Copy(steps, 0, answers, trained, beyond);
        }
        else if (beyond > 0)
        {
            var history = new List<T>(observed);
            for (int h = 0; h < beyond; h++)
            {
                T value = GuardPrediction(forecastNext(LookbackWindow(history, history.Count, window, extendShortHistory)));
                answers[trained + h] = value;
                history.Add(value);
            }
        }

        var picked = new T[positions.Length];
        var offsets = new double[positions.Length];
        for (int i = 0; i < positions.Length; i++)
        {
            picked[i] = answers[positions[i]];
            offsets[i] = positions[i] == 0 ? 0.0 : TrendOffsetAt(positions[i]);
        }

        predictions = GuardPredictions(Engine.TensorAdd(
            Tensor<T>.FromVector(new Vector<T>(picked)), Tensor<T>.FromVector(ArimaEstimation.ToVector<T>(offsets))));
        return true;
    }

    /// <summary>
    /// Values at the times <c>end - count</c> to <c>end - 1</c>, counted from the first training observation, less
    /// the fitted trend of those times: what a model trained on <see cref="RemoveFittedTrend"/>'s series is
    /// shown.
    /// </summary>
    private protected Vector<T> WithoutTrend(Vector<T> values, int end)
    {
        var offsets = new double[values.Length];
        for (int i = 0; i < offsets.Length; i++) offsets[i] = TrendOffsetAt(end - offsets.Length + i);
        return (Vector<T>)Engine.Subtract(values, ArimaEstimation.ToVector<T>(offsets));
    }

    /// <summary>
    /// A forecast of the times <paramref name="start"/> onward in the model's own terms, with the fitted trend
    /// of those times put back.
    /// </summary>
    private protected Vector<T> WithTrend(Vector<T> forecast, int start)
    {
        var offsets = new double[forecast.Length];
        for (int i = 0; i < offsets.Length; i++) offsets[i] = TrendOffsetAt(start + i);
        return (Vector<T>)Engine.Add(forecast, ArimaEstimation.ToVector<T>(offsets));
    }

    /// <summary>
    /// Answers a one-column input for a model that scores windows rather than forecasting (an anomaly score of each
    /// window): the column is the series to score, and row i scores its window of values ending at i (extended to the
    /// left by repeating the first). Passing the training series gives the score of each training observation.
    /// </summary>
    /// <returns>False when the input is a matrix of windows; the caller then scores its rows.</returns>
    protected bool TryScoreSeries(Matrix<T> input, int window, Func<Vector<T>, T> score, out Vector<T> predictions)
    {
        if (input == null) throw new ArgumentNullException(nameof(input), "Input features matrix cannot be null.");
        if (score == null) throw new ArgumentNullException(nameof(score));
        predictions = new Vector<T>(0);
        if (input.Columns != 1 || window <= 1) return false;
        var series = input.GetColumn(0).ToArray();
        predictions = new Vector<T>(input.Rows);
        for (int i = 0; i < input.Rows; i++) predictions[i] = score(LookbackWindow(series, i + 1, window));
        return true;
    }

    /// <summary>The <paramref name="window"/> values of <paramref name="history"/> before index <paramref name="end"/>;
    /// when fewer precede it, those, extended to the left by repeating the first value unless <paramref name="extend"/>
    /// is false.</summary>
    private static Vector<T> LookbackWindow(IReadOnlyList<T> history, int end, int window, bool extend = true)
    {
        if (!extend && end < window) window = end;
        var result = new Vector<T>(window);
        for (int t = 0; t < window; t++) result[t] = history[Math.Max(0, end - window + t)];
        return result;
    }

    // The series a model that is fitted on rows of lookback windows was trained on, when training gave it a time
    // index rather than windows; empty when it was given windows.
    private Vector<T> _windowSeries = Vector<T>.Empty();

    /// <summary>
    /// The training rows of a model that is fitted on rows of lookback windows, each row the
    /// <paramref name="window"/> values before its target. A matrix of windows is returned as it is. A one-column
    /// input cannot be a window of more than one value: it is a time index (the public supervised calling
    /// convention), and the windows are then cut from the series itself, less its fitted trend, row <c>t</c>
    /// holding the values before observation <c>t</c> (extended to the left by repeating the first, as prediction
    /// extends a short history).
    /// </summary>
    /// <remarks>
    /// Without this the model regressed the series on its time index padded with zeros and was then asked to
    /// continue a history of values, which it had never seen in that place.
    /// </remarks>
    private protected (Matrix<T> Windows, Vector<T> Targets) SeriesWindows(Matrix<T> x, Vector<T> y, int window)
    {
        if (x.Columns != 1 || window <= 1 || y.Length < 2)
        {
            _windowSeries = Vector<T>.Empty();
            KeepSeriesAsIs();
            return (x, y);
        }

        _windowSeries = y.Clone();
        Vector<T> kept = ArimaEstimation.ToVector<T>(RemoveFittedTrend(ArimaEstimation.ToDoubles(y)));
        T[] values = kept.ToArray();
        var rows = new List<Vector<T>>(y.Length - 1);
        for (int t = 1; t < y.Length; t++) rows.Add(LookbackWindow(values, t, window));
        return (Matrix<T>.FromRowVectors(rows), kept.GetSubVector(1, y.Length - 1));
    }

    /// <summary>
    /// Answers a time-index input for a model trained through <see cref="SeriesWindows"/> on its own series; see
    /// <see cref="TryForecastTimeIndex"/>.
    /// </summary>
    /// <returns>False when the model was trained on a matrix of windows, or the input is one; the caller then reads the rows.</returns>
    /// <param name="input">The time-index or window matrix.</param>
    /// <param name="window">The lookback window length.</param>
    /// <param name="forecastNext">The next value after a detrended window.</param>
    /// <param name="predictions">The answers.</param>
    /// <param name="forecastBlock">For a direct multi-horizon model: the next several values after a detrended window.
    /// Times past training are then answered a block at a time, as <c>Forecast</c> does, instead of by repeating the
    /// one-step forecast.</param>
    private protected bool TryForecastSeriesWindows(Matrix<T> input, int window, Func<Vector<T>, T> forecastNext, out Vector<T> predictions,
        Func<Vector<T>, Vector<T>>? forecastBlock = null)
    {
        predictions = new Vector<T>(0);
        Func<Vector<T>, int, Vector<T>>? forecastSteps = forecastBlock is null
            ? null
            : (detrended, steps) => DetrendedBlocks(detrended, steps, window, forecastBlock);
        return _windowSeries.Length > 0 && TryForecastTimeIndex(input, _windowSeries, window, forecastNext, out predictions, forecastSteps);
    }

    /// <summary>The <paramref name="steps"/> detrended values after <paramref name="detrended"/>, one block at a time.</summary>
    private Vector<T> DetrendedBlocks(Vector<T> detrended, int steps, int window, Func<Vector<T>, Vector<T>> forecastBlock)
    {
        var history = new List<T>(detrended.ToArray());
        var result = new List<T>(steps);
        while (result.Count < steps)
        {
            T[] block = forecastBlock(LookbackWindow(history, history.Count, window)).ToArray();
            if (block.Length == 0) throw new InvalidOperationException("A block forecast returned no values.");
            foreach (T value in block.Take(steps - result.Count).Select(v => GuardPrediction(v)))
            {
                result.Add(value);
                history.Add(value);
            }
        }

        return new Vector<T>(result.ToArray());
    }

    /// <summary>
    /// The <paramref name="steps"/> values after <paramref name="history"/> from a model that predicts the next value
    /// from a lookback window: each forecast joins the history the next one reads. A history shorter than the window
    /// is extended to the left by repeating its first value, and the fitted trend, when there is one, is taken out
    /// of the history and put back into the forecast.
    /// </summary>
    private protected Vector<T> ForecastFromWindows(Vector<T> history, int steps, int window, Func<Vector<T>, T> forecastNext)
    {
        if (!IsTrained) throw new InvalidOperationException("The model must be trained before forecasting.");
        if (history == null) throw new ArgumentNullException(nameof(history), "History cannot be null.");
        if (history.Length == 0) throw new ArgumentException("History cannot be empty.", nameof(history));
        if (steps <= 0) throw new ArgumentException("Number of forecast steps must be positive.", nameof(steps));

        int end = EndOf(history.Length);
        var extended = new List<T>(WithoutTrend(history, end).ToArray());
        var forecast = new T[steps];
        for (int h = 0; h < steps; h++)
        {
            forecast[h] = GuardPrediction(forecastNext(LookbackWindow(extended, extended.Count, window)));
            extended.Add(forecast[h]);
        }

        return WithTrend(new Vector<T>(forecast), end);
    }

    /// <summary>
    /// The <paramref name="steps"/> values after <paramref name="history"/> from a direct multi-horizon model, which
    /// forecasts a block of values from one lookback window (TiDE's H-step decoder): each block joins the history the
    /// next one reads, so a forecast longer than the block continues from the model's own forecasts. The history is
    /// treated as <see cref="ForecastFromWindows"/> treats it (extended to the left, fitted trend out and back in).
    /// </summary>
    private protected Vector<T> ForecastBlocksFromWindows(Vector<T> history, int steps, int window, Func<Vector<T>, Vector<T>> forecastBlock)
    {
        if (!IsTrained) throw new InvalidOperationException("The model must be trained before forecasting.");
        if (history == null) throw new ArgumentNullException(nameof(history), "History cannot be null.");
        if (forecastBlock == null) throw new ArgumentNullException(nameof(forecastBlock));
        if (history.Length == 0) throw new ArgumentException("History cannot be empty.", nameof(history));
        if (steps <= 0) throw new ArgumentException("Number of forecast steps must be positive.", nameof(steps));

        int end = EndOf(history.Length);
        var extended = new List<T>(WithoutTrend(history, end).ToArray());
        var forecast = new List<T>(steps);
        while (forecast.Count < steps)
        {
            var block = forecastBlock(LookbackWindow(extended, extended.Count, window));
            if (block.Length == 0) throw new InvalidOperationException("A forecast block must hold at least one value.");
            var kept = GuardPredictions(Tensor<T>.FromVector(block.GetSubVector(0, Math.Min(block.Length, steps - forecast.Count))));
            forecast.AddRange(kept.ToArray());
            extended.AddRange(kept.ToArray());
        }

        return WithTrend(new Vector<T>(forecast.ToArray()), end);
    }

    /// <summary>
    /// The value after <paramref name="window"/> from a model that reads windows with the fitted trend taken out
    /// (one trained through <see cref="SeriesWindows"/>): the window, given without times, is taken to end where
    /// training ended (or where it ends itself, when it is longer), as <see cref="ForecastFromWindows"/> takes a
    /// history; the trend of the times it covers comes out, <paramref name="forecastNext"/> answers in the model's
    /// own terms, and the trend of the next time goes back. So it is the first step of the model's
    /// <c>Forecast</c> of the same values. For a model that fitted no trend the offsets are zero and the window
    /// reaches <paramref name="forecastNext"/> as it is.
    /// </summary>
    private protected T NextAfterWindow(Vector<T> window, Func<Vector<T>, T> forecastNext)
    {
        if (window is null) throw new ArgumentNullException(nameof(window), "Input window cannot be null.");
        if (forecastNext is null) throw new ArgumentNullException(nameof(forecastNext));
        if (window.Length == 0) throw new ArgumentException("Input window cannot be empty.", nameof(window));
        int end = EndOf(window.Length);
        // Guarded in the model's own terms before the trend goes back, as ForecastFromWindows guards each step.
        return NumOps.Add(GuardPrediction(forecastNext(WithoutTrend(window, end))), NumOps.FromDouble(TrendOffsetAt(end)));
    }

    /// <summary>
    /// True for a model whose <c>Forecast(history, steps)</c> already continues a window of recent values the way
    /// <see cref="Predict(Vector{T}, int)"/> is meant to (with its fitted trend, or its direct multi-step head), or
    /// whose <see cref="PredictSingle"/> does not take a history at all (lags newest first, one feature row):
    /// <see cref="Predict(Vector{T}, int)"/> then returns that forecast rather than the generic recursion over
    /// <see cref="PredictSingle"/>, which would read every slid window as ending where training ended, or hand a
    /// history to an input that rejects it.
    /// </summary>
    private protected virtual bool LookbackPredictIsForecast => false;

    /// <summary>
    /// The lookback of a model whose network forecasts a whole horizon directly from one window of the most recent
    /// values (N-BEATS, N-HiTS), or zero for any other. When it is positive, <see cref="Forecast"/> runs
    /// <see cref="ForecastWindowDirect"/> on the last that many values of the history, and past the model's horizon
    /// continues from its own forecasts.
    /// </summary>
    private protected virtual int DirectForecastLookback => 0;

    /// <summary>The direct horizon forecast after one window of <see cref="DirectForecastLookback"/> values.</summary>
    private protected virtual Vector<T> ForecastWindowDirect(Vector<T> window) =>
        throw new NotSupportedException("This model does not forecast a horizon directly from a window.");

    // Forecast for a model with a direct multi-step head: the last `lookback` values of the history, then its
    // horizon forecasts, each block of them joining the window the next block reads.
    private Vector<T> ForecastDirectFromHistory(Vector<T> history, int steps, int lookback)
    {
        if (history.Length < lookback)
        {
            throw new ArgumentException(
                $"History length ({history.Length}) must be at least the lookback window ({lookback}): the model forecasts from the last {lookback} values.",
                nameof(history));
        }

        Vector<T> window = history.GetSubVector(history.Length - lookback, lookback);
        var blocks = new List<Vector<T>>();
        int produced = 0;
        while (produced < steps)
        {
            Vector<T> block = GuardPredictions(Tensor<T>.FromVector(ForecastWindowDirect(window)));
            int taken = Math.Min(block.Length, steps - produced);
            if (taken <= 0) throw new InvalidOperationException("The model produced no forecast to continue from.");
            Vector<T> kept = block.GetSubVector(0, taken);
            blocks.Add(kept);
            produced += taken;
            window = taken >= lookback
                ? kept.GetSubVector(taken - lookback, lookback)
                : Vector<T>.Concatenate(window.GetSubVector(taken, lookback - taken), kept);
        }

        return Vector<T>.Concatenate(blocks.ToArray());
    }

    protected virtual void ValidatePredictionInput(Matrix<T> input)
    {
        if (input == null)
        {
            throw new ArgumentNullException(nameof(input), "Input features matrix cannot be null.");
        }

        // Additional validation can be added in derived classes
    }

    /// <summary>
    /// Generates a prediction for a single input vector.
    /// </summary>
    /// <param name="input">The input vector, in the layout the implementing model documents (see
    /// <see cref="ITimeSeriesModel{T}.PredictSingle"/>).</param>
    /// <returns>The predicted value.</returns>
    /// <remarks>
    /// <para>
    /// This abstract method must be implemented by derived classes to generate a prediction
    /// for a single input vector using the model-specific algorithm. The meaning of <paramref name="input"/> is
    /// model-specific and each implementation documents it and rejects an input of the wrong length with an
    /// <see cref="ArgumentException"/>. To forecast the values after a history, use
    /// <see cref="Forecast(Vector{T}, int)"/>.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b>
    /// This method takes a single row of input data (representing one time point) and
    /// calculates what the model predicts will happen at that point. Each type of
    /// time series model will have its own way of calculating this prediction based
    /// on the patterns it learned during training.
    /// </para>
    /// </remarks>
    public abstract T PredictSingle(Vector<T> input);

    /// <summary>
    /// Predicts several future steps at once from a single lookback window — the multi-horizon overload of
    /// <see cref="Predict(Matrix{T})"/>.
    /// </summary>
    /// <param name="lookback">The most recent history the model attends to (length = the model's lookback window).</param>
    /// <param name="horizon">Number of future steps to forecast (must be positive).</param>
    /// <returns>A length-<paramref name="horizon"/> vector; element h is the forecast h+1 steps ahead.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> this is just <c>Predict</c> for more than one step ahead. Give it the recent
    /// history and how many steps you want, and it returns the whole path of future values (1, 2, 3, … ahead) —
    /// no extra concepts to learn beyond the normal <c>Predict</c>.</para>
    /// <para>The base implementation is the standard RECURSIVE (iterated one-step) strategy: predict the next
    /// value, append it to the window, drop the oldest, and repeat. Models with a native DIRECT multi-step head
    /// (e.g. N-BEATS, DeepAR, Informer, TFT) override this to emit all steps at once, which avoids recursive error
    /// accumulation. Overriding is optional — every time-series model gets correct multi-horizon output for free.</para>
    /// </remarks>
    /// <exception cref="ArgumentNullException">Thrown when <paramref name="lookback"/> is null.</exception>
    /// <exception cref="ArgumentException">Thrown when <paramref name="horizon"/> is not positive, or <paramref name="lookback"/> is empty.</exception>
    /// <exception cref="InvalidOperationException">Thrown when the model has not been trained.</exception>
    public virtual Vector<T> Predict(Vector<T> lookback, int horizon)
    {
        // Match the safeguards of the sibling Predict(Matrix<T>): suppress the autodiff tape during this
        // recursive inference loop, and validate inputs / trained-state up front.
        using var _noGrad = new NoGradScope<T>();

        if (lookback is null)
        {
            throw new ArgumentNullException(nameof(lookback), "Lookback window cannot be null.");
        }

        if (horizon <= 0)
        {
            throw new ArgumentException("Horizon must be positive.", nameof(horizon));
        }

        if (lookback.Length == 0)
        {
            throw new ArgumentException("Lookback window cannot be empty.", nameof(lookback));
        }

        if (!IsTrained)
        {
            throw new InvalidOperationException("The model must be trained before making predictions.");
        }

        if (LookbackPredictIsForecast)
        {
            return Forecast(lookback, horizon);
        }

        var window = lookback.Clone();

        var forecast = new List<T>(Math.Max(horizon, 0));
        for (int h = 0; h < horizon; h++)
        {
            T next = PredictSingle(window);
            forecast.Add(next);

            // Slide the window forward by one, appending the just-predicted value (recursive strategy).
            window = Vector<T>.Concatenate(window.GetSubVector(1, window.Length - 1), new Vector<T>(new[] { next }));
        }

        return new Vector<T>(forecast.ToArray());
    }

    /// <summary>
    /// Evaluates the performance of the trained model on test data.
    /// </summary>
    /// <param name="xTest">The input features matrix for testing.</param>
    /// <param name="yTest">The actual target values for testing.</param>
    /// <returns>A dictionary containing evaluation metrics.</returns>
    /// <exception cref="InvalidOperationException">Thrown when the model has not been trained.</exception>
    /// <exception cref="ArgumentNullException">Thrown when xTest or yTest is null.</exception>
    /// <exception cref="ArgumentException">Thrown when the dimensions of xTest and yTest don't match.</exception>
    /// <remarks>
    /// <para>
    /// This method calculates various error metrics by comparing the model's predictions
    /// on the test data to the actual values, providing a quantitative assessment of
    /// model performance.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b>
    /// This method tests how well the model performs by comparing its predictions to actual values.
    ///
    /// It works by:
    /// 1. Using the model to make predictions based on the test inputs
    /// 2. Comparing these predictions to the actual test values
    /// 3. Calculating various error metrics to quantify the accuracy
    ///
    /// Common metrics include:
    /// - Mean Absolute Error (MAE): Average of absolute differences between predictions and actual values
    /// - Root Mean Squared Error (RMSE): Square root of the average squared differences
    /// - Mean Absolute Percentage Error (MAPE): Average percentage differences
    ///
    /// These metrics help you understand how accurate your model is and compare different models.
    /// Lower values indicate better performance for all these metrics.
    /// </para>
    /// </remarks>
    public virtual Dictionary<string, T> EvaluateModel(Matrix<T> xTest, Vector<T> yTest)
    {
        // Check if model is trained
        if (!IsTrained)
        {
            throw new InvalidOperationException("The model must be trained before evaluation.");
        }

        // Validate inputs
        if (xTest == null)
        {
            throw new ArgumentNullException(nameof(xTest), "Test features matrix cannot be null.");
        }

        if (yTest == null)
        {
            throw new ArgumentNullException(nameof(yTest), "Test target vector cannot be null.");
        }

        if (xTest.Rows != yTest.Length)
        {
            throw new ArgumentException(
                $"Number of rows in test matrix ({xTest.Rows}) must match the length of test vector ({yTest.Length}).");
        }

        // Generate predictions
        Vector<T> predictions = Predict(xTest);

        // Calculate error metrics
        Dictionary<string, T> metrics = CalculateErrorMetrics(predictions, yTest);

        // Store metrics for later reference
        LastEvaluationMetrics = metrics;

        return metrics;
    }

    /// <summary>
    /// Calculates error metrics by comparing predictions to actual values.
    /// </summary>
    /// <param name="predictions">The predicted values.</param>
    /// <param name="actuals">The actual values.</param>
    /// <returns>A dictionary containing error metrics.</returns>
    /// <remarks>
    /// <para>
    /// This method computes standard error metrics for time series forecasting, including
    /// MAE, RMSE, MAPE, and others as appropriate for the model type.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b>
    /// This method calculates how far off the model's predictions are from the actual values.
    /// It computes several different ways of measuring the prediction errors:
    ///
    /// - MAE (Mean Absolute Error): The average magnitude of errors, ignoring whether they're positive or negative
    /// - RMSE (Root Mean Squared Error): Emphasizes larger errors by squaring them before averaging
    /// - MAPE (Mean Absolute Percentage Error): Shows errors as percentages of the actual values
    ///
    /// These metrics help you understand not just how accurate the model is overall,
    /// but also what kinds of errors it tends to make.
    /// </para>
    /// </remarks>
    protected virtual Dictionary<string, T> CalculateErrorMetrics(Vector<T> predictions, Vector<T> actuals)
    {
        if (predictions is null) throw new ArgumentNullException(nameof(predictions));
        if (actuals is null) throw new ArgumentNullException(nameof(actuals));

        int n = predictions.Length;
        var metrics = new Dictionary<string, T>();

        // The error sums are taken in double and divided once: in Half a sum of squared (or absolute) errors passes
        // 65504 long before the mean does. The first n actuals pair with the n predictions.
        var observed = actuals.Length == n ? actuals : actuals.Slice(0, n);
        var errors = n > 0 ? Engine.TensorSubtract(predictions.AsTensor(), observed.AsTensor()) : new Tensor<T>(new[] { 0 });

        // Calculate MAE (Mean Absolute Error)
        metrics["MAE"] = NumOps.FromDouble(TensorReductionHelper.SumAbsoluteAsDouble(Engine, errors) / n);
        double mse = TensorReductionHelper.SumOfSquaresAsDouble(Engine, errors) / n;
        metrics["MSE"] = NumOps.FromDouble(mse);
        metrics["RMSE"] = NumOps.FromDouble(Math.Sqrt(mse));

        var absoluteActuals = observed.AsTensor().Cast<double>();
        absoluteActuals = Engine.TensorAbs(absoluteActuals);
        bool canCalculateMape = Engine.TensorCountNonzero(Engine.TensorLessThan(absoluteActuals, 1e-10)) == 0;
        if (canCalculateMape)
        {
            double sumAbsolutePercentageError = n > 0
                ? Engine.TensorSum(Engine.TensorDivide(Engine.TensorAbs(errors.Cast<double>()), absoluteActuals))
                : 0.0;
            metrics["MAPE"] = NumOps.FromDouble(sumAbsolutePercentageError / n * 100.0);
        }

        return metrics;
    }

    /// <summary>
    /// The mean and population standard deviation of |r| over <paramref name="residuals"/>, the statistics the
    /// residual-based anomaly thresholds are built from.
    /// </summary>
    /// <remarks>
    /// Both are taken in double and rounded once: in Half the sum of |r| (or of the squared deviations from its mean)
    /// passes 65504 long before the mean or the standard deviation does, and the infinite sum made the threshold
    /// infinite, so no point was ever flagged. The centring is in double too: centring Half |r| of 2048 and 2050 at
    /// their mean rounded to Half (2048) gave a standard deviation of 1.41 for 1.
    /// </remarks>
    /// <param name="residuals">The residuals, at least one.</param>
    /// <returns>The mean and the standard deviation of the absolute residuals.</returns>
    private protected (T Mean, T StdDev) AbsoluteResidualStatistics(Vector<T> residuals)
    {
        if (residuals is null) throw new ArgumentNullException(nameof(residuals));
        int n = residuals.Length;
        if (n == 0) throw new ArgumentException("At least one residual is required.", nameof(residuals));

        // |r| is exact in T; the mean and the variance are then taken on the values widened to double.
        var (mean, variance) = TensorReductionHelper.MeanAndPopulationVarianceAsDouble(Engine, Engine.TensorAbs(residuals.AsTensor()));
        return (NumOps.FromDouble(mean), NumOps.FromDouble(Math.Sqrt(variance)));
    }

    /// <summary>
    /// Serializes the model to a byte array for storage or transmission.
    /// </summary>
    /// <returns>A byte array containing the serialized model.</returns>
    /// <remarks>
    /// <para>
    /// This method serializes the common components of the model (options, trained status, parameters)
    /// and then calls the model-specific serialization method to handle specialized data.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b>
    /// Serialization converts the model's state into a format that can be saved to disk
    /// or transmitted over a network.
    ///
    /// This method:
    /// 1. Creates a memory stream to hold the serialized data
    /// 2. Writes the common configuration options shared by all models
    /// 3. Writes whether the model has been trained
    /// 4. Writes the model parameters learned during training
    /// 5. Calls the model-specific serialization method to write specialized data
    /// 6. Returns everything as a byte array
    ///
    /// This allows you to save a trained model and load it later without having to retrain it,
    /// which can save significant time for complex models trained on large datasets.
    /// </para>
    /// </remarks>
    /// <summary>
    /// Serializes the model for embedding in <c>ModelMetadata.ModelData</c>, degrading to an EMPTY payload
    /// when persistence is not licensed — GetModelMetadata() is a descriptive call (invoked by the facade
    /// result constructor on every build) and must not require a license; explicit saves still enforce it.
    /// </summary>
    protected byte[] SerializeForMetadata()
    {
        try
        {
            return this.Serialize();
        }
        catch (AiDotNet.Exceptions.LicenseRequiredException)
        {
            return [];
        }
    }

    /// <inheritdoc />
    public virtual byte[] Serialize()
    {
        ModelPersistenceGuard.EnforceBeforeSerialize();
        using var ms = new MemoryStream();
        using var writer = new BinaryWriter(ms);

        writer.Write(SerializationMagic);
        writer.Write(CurrentSerializationVersion);

        // Serialize common options
        writer.Write(Options.LagOrder);
        writer.Write(Options.IncludeTrend);
        writer.Write(Options.SeasonalPeriod);
        writer.Write(Options.AutocorrelationCorrection);
        writer.Write((int)Options.ModelType);

        // Serialize trained state
        writer.Write(IsTrained);

        // Nested network serializers materialize lazy weights. Do that before capturing this
        // model's manifest so SerializeCore cannot grow the layout after the snapshot is saved.
        if (Components.Count > 0)
            _parameterRegistry.MaterializeCheckpointSources();

        // The registry is the one owner of the components' weights, so it is written whenever its
        // layout is resolved -- not only once trained. An untrained model's layers used to travel
        // only as declared state, and a trained one's travelled twice.
        bool writeParameters = Components.Count > 0
            ? IsTrained || _parameterRegistry.ParameterLayout.ParameterCount.HasValue
            : IsTrained || ModelParameters.Length > 0;
        writer.Write(writeParameters);
        if (writeParameters)
        {
            // The manifest-backed registry is the source of truth. ModelParameters remains the
            // fallback for legacy models that have not migrated a concrete storage surface yet.
            var parameterSnapshot = Components.Count > 0
                ? _parameterRegistry.GetParameters()
                : ModelParameters;
            var parameterLayout = Components.Count > 0
                ? _parameterRegistry.ParameterLayout
                : ParameterLayout;
            // Convert each numeric payload as a batch before the scalar binary-I/O loop.
            using var parameterBuffer = Engine.TensorCast<T, double>(
                new Tensor<T>(parameterSnapshot.ToArray(), new[] { parameterSnapshot.Length }));
            var parameterValues = parameterBuffer.ToArray();
            writer.Write(parameterValues.Length);
            foreach (double value in parameterValues)
            {
                writer.Write(value);
            }
            WriteParameterCheckpointLayout(writer, parameterLayout);
        }

        if (IsTrained)
        {
            var metrics = LastEvaluationMetrics.ToArray();
            using var metricBuffer = Engine.TensorCast<T, double>(new Tensor<T>(
                metrics.Select(metric => metric.Value).ToArray(), new[] { metrics.Length }));
            var metricValues = metricBuffer.ToArray();
            writer.Write(metrics.Length);
            for (int i = 0; i < metrics.Length; i++)
            {
                writer.Write(metrics[i].Key);
                writer.Write(metricValues[i]);
            }
        }

        // Serialize auto-scaled guard threshold (persists training-data-aware overflow protection)
        writer.Write(_autoGuardThreshold);

        // Let derived classes serialize their specific data
        SerializeCore(writer);

        return AiDotNet.Models.ModelStateEnvelope.AppendOwned(DeclaredState, ms.ToArray());
    }

    /// <summary>
    /// Deserializes the model from a byte array.
    /// </summary>
    /// <param name="data">The byte array containing the serialized model.</param>
    /// <exception cref="ArgumentNullException">Thrown when data is null.</exception>
    /// <exception cref="InvalidOperationException">Thrown when the serialized data is corrupted or incompatible.</exception>
    /// <remarks>
    /// <para>
    /// This method deserializes the common components of the model (options, trained status, parameters)
    /// and then calls the model-specific deserialization method to handle specialized data.
    /// </para>
    /// <para>
    /// The settings in the file win: when they differ from the options this model was created with, they replace them, and a
    /// network that the options describe is rebuilt in the saved size. The model stays the same object. What the file does
    /// not contain, such as callbacks, the loss function or an optimizer, is kept. When loading fails, the model stays as it
    /// was.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b>
    /// Deserialization is the process of loading a previously saved model from a byte array.
    ///
    /// This method:
    /// 1. Creates a memory stream from the provided byte array
    /// 2. Reads the common configuration options shared by all models
    /// 3. Reads whether the model has been trained
    /// 4. Reads the model parameters learned during training
    /// 5. Calls the model-specific deserialization method to read specialized data
    ///
    /// After deserialization, the model is restored to the same state it was in when serialized,
    /// allowing you to make predictions without retraining the model.
    ///
    /// This is particularly useful for:
    /// - Deploying models to production environments
    /// - Sharing models between different applications
    /// - Saving computation time by not having to retrain complex models
    /// </para>
    /// </remarks>
    public virtual void Deserialize(byte[] data)
    {
        if (data is null) throw new ArgumentNullException(nameof(data), "Serialized data cannot be null.");
        ModelPersistenceGuard.EnforceBeforeDeserialize();
        // One load, counted above; the instance built below is not a further one.
        using var loading = ModelPersistenceGuard.InternalOperation();

        byte[] settingsBefore = DeclaredState.WriteSettings();
        try
        {
            bool hasSettings = AiDotNet.Models.ModelStateEnvelope.RestoreSettings(DeclaredState, data);
            // The file goes into a new instance of the saved size, which this model takes over only once it is complete.
            var loaded = CreateFromSettings();
            if (loaded.GetType() != GetType())
            {
                // CreateInstance is not overridden in this type, so the instance lacks the type's own state.
                Restore(data);
                return;
            }

            loaded.Restore(data);
            if (!hasSettings && loaded.IsTrained && BuildsNetworkFromOptions)
            {
                throw new InvalidOperationException(
                    $"This {GetType().Name} checkpoint does not say which settings its network was built with. It was probably " +
                    "saved by an earlier version. Retrain the model and save it again.");
            }

            TakeOver(loaded);
        }
        catch
        {
            using var settings = new BinaryReader(new MemoryStream(settingsBefore), System.Text.Encoding.UTF8);
            DeclaredState.ReadSettings(settings);
            throw;
        }
    }

    /// <summary>
    /// Whether the constructor builds a network from the options. A file whose network differs from the one its settings
    /// describe is then refused instead of leaving part of the network at its random start.
    /// </summary>
    private protected virtual bool BuildsNetworkFromOptions => false;

    private TimeSeriesModelBase<T> CreateFromSettings()
    {
        try
        {
            var created = (TimeSeriesModelBase<T>)CreateInstance();
            // Some models hand only part of their options to a new instance.
            AiDotNet.Models.ModelStateRegistry<T>.CopySettings(Options, created.Options);
            return created;
        }
        catch (Exception ex)
        {
            throw new InvalidOperationException(
                $"This {GetType().Name} checkpoint cannot be loaded: no model can be built with its settings. {ex.Message}", ex);
        }
    }

    /// <summary>Makes everything <paramref name="loaded"/> holds this model's own, except for what the caller supplied.</summary>
    private void TakeOver(TimeSeriesModelBase<T> loaded)
    {
        const System.Reflection.BindingFlags Declared = System.Reflection.BindingFlags.Instance
            | System.Reflection.BindingFlags.Public | System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.DeclaredOnly;
        bool disposed = _disposed;
        for (Type? type = GetType(); type is not null && type != typeof(object); type = type.BaseType)
        {
            foreach (var field in type.GetFields(Declared))
            {
                object? own = field.GetValue(this);
                object? other = field.GetValue(loaded);
                if (own is ModelOptions options)
                {
                    // The caller may hold the options object, so it stays and only its settings change.
                    if (other is not null) AiDotNet.Models.ModelStateRegistry<T>.CopySettings(other, options);
                }
                else if (own is null || !IsSuppliedByCaller(own))
                {
                    field.SetValue(this, other);
                }
            }
        }

        _disposed = disposed;
        // These refer to the parts of the instance they were made for; both are filled again on first use.
        _declaredState = new();
        _declaredStateRegistered = false;
        _parameterRegistry = new();
        _componentsRegistered = false;
        _legacyModelParametersRegistered = false;
        _ = Components;
        Training.CompiledTapeTrainingStep<T>.Forget(this);
    }

    private static bool IsSuppliedByCaller(object value)
        => value is Delegate or ILossFunction<T> or CancellationToken
            || value.GetType().GetInterfaces().Any(type => type.IsGenericType && type.GetGenericTypeDefinition() == typeof(IOptimizer<,,>));

    private void Restore(byte[] data)
    {
        // Strips and applies any declared-state trailer, so the body below reads the payload
        // exactly as it did before this existed.
        byte[] envelopedData = data;
        ClearStateBeforeRestore();
        // A checkpoint that does not carry the feature width (one saved before it existed) leaves it unknown rather
        // than this instance's previous fit; one that carries it restores it below.
        _trainedFeatureColumns = UnknownFeatureWidth;
        data = AiDotNet.Models.ModelStateEnvelope.ExtractOwnedBeforeParameters(DeclaredState, data);

        try
        {
            using var ms = new MemoryStream(data);
            using var reader = new BinaryReader(ms);

            // Versioned streams begin with a marker that cannot be a valid lag order. A legacy
            // stream begins directly with LagOrder and remains readable without probing later
            // metric/core bytes as though they were a newly inserted field.
            int firstValue = reader.ReadInt32();
            int serializationVersion = 0;
            if (firstValue == SerializationMagic)
            {
                serializationVersion = reader.ReadInt32();
                if (serializationVersion <= 0 || serializationVersion > CurrentSerializationVersion)
                {
                    throw new InvalidDataException(
                        $"Unsupported time-series serialization version {serializationVersion}.");
                }
                Options.LagOrder = reader.ReadInt32();
            }
            else
            {
                Options.LagOrder = firstValue;
            }

            // Deserialize common options
            Options.IncludeTrend = reader.ReadBoolean();
            Options.SeasonalPeriod = reader.ReadInt32();
            Options.AutocorrelationCorrection = reader.ReadBoolean();
            Options.ModelType = (TimeSeriesModelType)reader.ReadInt32();

            // Deserialize trained state
            IsTrained = reader.ReadBoolean();
            Vector<T>? parameterSnapshot = null;
            AiDotNet.Models.Parameters.ParameterLayoutSnapshot? checkpointLayout = null;
            bool restoreParametersAfterCore = false;

            // Version 2 flags the parameter block; before it, the block was present exactly when trained.
            bool hasParameters = serializationVersion >= 2 ? reader.ReadBoolean() : IsTrained;
            if (hasParameters)
            {
                int parameterCount = reader.ReadInt32();
                long remainingValueBytes = reader.BaseStream.Length - reader.BaseStream.Position;
                if (parameterCount < 0 || parameterCount > remainingValueBytes / sizeof(double))
                {
                    throw new InvalidDataException(
                        $"Time-series checkpoint declares invalid parameter count {parameterCount}.");
                }
                parameterSnapshot = new Vector<T>(parameterCount);
                for (int i = 0; i < parameterCount; i++)
                {
                    parameterSnapshot[i] = NumOps.FromDouble(reader.ReadDouble());
                }
                if (serializationVersion >= 1)
                    checkpointLayout = ReadParameterCheckpointLayout(reader, parameterCount);
            }

            if (IsTrained)
            {
                // Deserialize evaluation metrics
                int metricsCount = reader.ReadInt32();
                LastEvaluationMetrics.Clear();
                for (int i = 0; i < metricsCount; i++)
                {
                    string key = reader.ReadString();
                    T value = NumOps.FromDouble(reader.ReadDouble());
                    LastEvaluationMetrics[key] = value;
                }
            }

            // Deserialize auto-scaled guard threshold (backwards-compatible)
            try
            {
                _autoGuardThreshold = reader.ReadDouble();
            }
            catch (EndOfStreamException)
            {
                _autoGuardThreshold = 1e15; // Pre-patch model
            }

            // Validate and restore the manifest before model-specific state. Specialized serializers
            // may retain higher-precision internal storage (for example double fields in a float
            // model), so their exact values intentionally win when DeserializeCore runs next.
            if (parameterSnapshot is not null)
            {
                var components = Components;
                if (components.Count == 0)
                {
                    ModelParameters = parameterSnapshot.Clone();
                }
                else
                {
                    // A migrated manifest may keep ModelParameters as an auxiliary packed view.
                    // The compatibility tail, however, points AT ModelParameters; preloading that
                    // tail with the entire flat checkpoint would count every generated buffer a
                    // second time after DeserializeCore materializes it.
                    // An untrained model's ModelParameters is not a fitted vector; only the registry
                    // slots are restored for it.
                    if (!_legacyModelParametersRegistered && IsTrained)
                        ModelParameters = parameterSnapshot.Clone();
                    else
                        _modelParametersDirty = !_legacyModelParametersRegistered;

                    var currentLayout = _parameterRegistry.ParameterLayout;
                    if (checkpointLayout is null)
                    {
                        // Legacy checkpoints predate stable IDs. Preserve their positional restore
                        // when the construction-time width is already exact; otherwise defer until
                        // DeserializeCore materializes its fitted state.
                        if (currentLayout.ParameterCount == parameterSnapshot.Length)
                            _parameterRegistry.SetParameters(parameterSnapshot);
                        else
                            restoreParametersAfterCore = true;
                    }
                    else if (!LayoutsMatch(currentLayout, checkpointLayout))
                    {
                        restoreParametersAfterCore = true;
                    }
                    else
                    {
                        // A modern checkpoint names every slot. Use that identity-preserving path
                        // even when its aggregate layout already matches construction state: a
                        // model such as Prophet owns several independently resizable fitted fields,
                        // which is intentionally ambiguous to the legacy positional API but exact
                        // in the persisted stable-ID manifest.
                        _parameterRegistry.SetMatchingParameters(parameterSnapshot, checkpointLayout, RequiresEveryParameterSlotOnRestore);
                    }
                }
            }

            // Let derived classes deserialize their specific data
            DeserializeCore(reader);

            // Deferred sources and layouts whose construction-time size differs from the saved
            // manifest cannot accept one positional vector. Restore only the fields whose stable
            // identity and shape still match; model-specific deserialization owns the rest.
            if (restoreParametersAfterCore && parameterSnapshot is not null)
            {
                if (checkpointLayout is null)
                {
                    // The fitted state is restored by now, so the parameter count is the model's own. Without names, a
                    // vector that also held the fitted statistics cannot be told apart, and an empty coefficient field
                    // would take them in.
                    long? expected = _parameterRegistry.ParameterLayout.ParameterCount;
                    if (expected != parameterSnapshot.Length && KeepsFittedStateOutsideParameters())
                    {
                        throw new InvalidDataException(
                            $"it holds {parameterSnapshot.Length} unnamed parameter values where this version expects " +
                            $"{expected?.ToString() ?? "a different number"}. It was saved by an earlier version that kept fitted " +
                            "statistics among the parameters. Retrain the model and save it again.");
                    }

                    _parameterRegistry.SetParameters(parameterSnapshot);
                }
                else
                {
                    if (BuildsNetworkFromOptions) RequireSameNetwork(checkpointLayout);
                    _parameterRegistry.SetMatchingParameters(parameterSnapshot, checkpointLayout, RequiresEveryParameterSlotOnRestore);
                }
            }

            // The generator marks only trainable CLR storage whose precision can exceed T for this
            // phase (for example double[] working weights in a float model). Restore those exact
            // values after the public flat vector so cloning and persistence remain bit-identical
            // without any per-model serialization override.
            _ = AiDotNet.Models.ModelStateEnvelope.ExtractOwnedAfterParameters(
                DeclaredState, envelopedData);
        }
        catch (Exception ex)
        {
            // The restore stopped part-way, so whatever this instance now holds is not a fitted model.
            IsTrained = false;
            throw new InvalidOperationException($"This {GetType().Name} checkpoint cannot be loaded: {ex.Message}", ex);
        }

        // The stable-ID restore loads every slot the checkpoint names and leaves the rest at their construction
        // values, so a checkpoint from an earlier version can load "successfully" while lacking fitted state the
        // model now forecasts from. Such a model is refused here rather than returned trained and unusable.
        if (IsTrained && MissingFittedState() is string missing)
        {
            IsTrained = false;
            throw new InvalidOperationException(
                $"This {GetType().Name} checkpoint is marked trained but lacks {missing}, which the model needs to " +
                "predict; it was probably saved by an earlier version. Retrain the model and save it again.");
        }
    }

    /// <summary>Refuses a file that lacks weights of this model's network, or holds weights the network has no place for.</summary>
    /// <remarks>Only weights count: earlier versions kept some fitted statistics in the parameter vector too.</remarks>
    private void RequireSameNetwork(AiDotNet.Models.Parameters.ParameterLayoutSnapshot saved)
    {
        static Dictionary<string, AiDotNet.Models.Parameters.ParameterSlotDescriptor> Weights(
            AiDotNet.Models.Parameters.ParameterLayoutSnapshot layout)
            => layout.Slots
                .Where(slot => slot.Role == AiDotNet.Models.Parameters.ParameterSlotRole.Trainable
                    && slot.ParameterCount != 0 && slot.StableId != PackedParametersId)
                .ToDictionary(slot => slot.StableId, StringComparer.Ordinal);

        var own = Weights(_parameterRegistry.ParameterLayout);
        var found = Weights(saved);
        var different = own.Where(slot => !found.TryGetValue(slot.Key, out var other)
                || (slot.Value.ParameterCount.HasValue && (slot.Value.ParameterCount != other.ParameterCount
                    || !AiDotNet.Models.Parameters.ParameterShapeComparer.AreEqual(slot.Value.Shape, other.Shape))))
            .Select(slot => slot.Key)
            .Concat(found.Keys.Where(id => !own.ContainsKey(id)))
            .ToList();
        if (different.Count > 0)
        {
            throw new InvalidDataException(
                $"its weights do not fit the network that its settings describe ({string.Join(", ", different)}). " +
                "Retrain the model and save it again.");
        }
    }

    /// <summary>Whether this model saves fitted statistics by name only, outside its parameter vector.</summary>
    private bool KeepsFittedStateOutsideParameters()
    {
        const System.Reflection.BindingFlags Declared = System.Reflection.BindingFlags.Instance
            | System.Reflection.BindingFlags.Public | System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.DeclaredOnly;
        for (Type? type = GetType(); type is not null; type = type.BaseType)
        {
            if (type.GetFields(Declared).Any(field => Attribute.GetCustomAttribute(
                    field, typeof(AiDotNet.Attributes.FittedParameterAttribute)) is AiDotNet.Attributes.FittedParameterAttribute { InputSized: true }))
            {
                return true;
            }
        }

        return false;
    }

    /// <summary>
    /// Describes fitted state a trained model needs but a just-loaded checkpoint did not supply, or returns null when
    /// nothing is missing. <see cref="Deserialize"/> calls it after every slot has been restored and, on a non-null
    /// answer, clears the trained flag and throws an <see cref="InvalidOperationException"/> asking for retraining.
    /// </summary>
    /// <returns>A short noun phrase naming the missing state (for example "the training series"), or null.</returns>
    private protected virtual string? MissingFittedState() => null;

    /// <summary>
    /// Whether a stable-ID checkpoint must supply every parameter slot this model declares. When true, a checkpoint
    /// that leaves any slot unmatched (one saved by a version with a different architecture) is refused with an error
    /// naming those slots instead of loading with them at their initialization. Off by default because some models
    /// rebuild part of their parameter topology in their own deserialization.
    /// </summary>
    private protected virtual bool RequiresEveryParameterSlotOnRestore => false;

    /// <summary>
    /// Clears optional fitted state before <see cref="Deserialize"/> restores a checkpoint, so state a checkpoint does
    /// not carry (one saved before that state existed) ends up as it is in a fresh model rather than keeping this
    /// instance's previous fit. Slots the checkpoint does carry are restored over it.
    /// </summary>
    private protected virtual void ClearStateBeforeRestore()
    {
    }

    private static void WriteParameterCheckpointLayout(
        BinaryWriter writer,
        AiDotNet.Models.Parameters.ParameterLayoutSnapshot layout)
    {
        writer.Write(layout.Slots.Count);
        for (int i = 0; i < layout.Slots.Count; i++)
        {
            var slot = layout.Slots[i];
            if (!slot.ParameterCount.HasValue || !slot.Offset.HasValue)
            {
                throw new InvalidOperationException(
                    $"Cannot serialize unresolved parameter slot '{slot.StableId}'.");
            }

            writer.Write(slot.StableId);
            writer.Write((int)slot.Role);
            writer.Write(slot.ParameterCount.Value);
            writer.Write(slot.Offset.Value);
            if (slot.Shape is null)
            {
                writer.Write(-1);
            }
            else
            {
                writer.Write(slot.Shape.Count);
                for (int axis = 0; axis < slot.Shape.Count; axis++) writer.Write(slot.Shape[axis]);
            }
        }
    }

    private static AiDotNet.Models.Parameters.ParameterLayoutSnapshot ReadParameterCheckpointLayout(
        BinaryReader reader,
        int payloadLength)
    {
        int slotCount = reader.ReadInt32();
        if (slotCount < 0)
            throw new InvalidDataException("A parameter checkpoint cannot contain a negative slot count.");

        const int minimumSlotBytes = 1 + sizeof(int) + sizeof(long) + sizeof(long) + sizeof(int);
        long remainingBytes = reader.BaseStream.Length - reader.BaseStream.Position;
        if (slotCount > remainingBytes / minimumSlotBytes)
        {
            throw new InvalidDataException(
                $"Parameter checkpoint declares {slotCount} slots, which cannot fit in " +
                $"the remaining {remainingBytes} bytes.");
        }

        var slots = new List<AiDotNet.Models.Parameters.ParameterSlotDescriptor>(slotCount);
        for (int i = 0; i < slotCount; i++)
        {
            string stableId = reader.ReadString();
            int rawRole = reader.ReadInt32();
            if (!Enum.IsDefined(typeof(AiDotNet.Models.Parameters.ParameterSlotRole), rawRole))
                throw new InvalidDataException($"Parameter slot '{stableId}' has unknown role {rawRole}.");
            var role = (AiDotNet.Models.Parameters.ParameterSlotRole)rawRole;
            long count = reader.ReadInt64();
            if (count < 0)
                throw new InvalidDataException($"Parameter slot '{stableId}' has a negative size.");
            long offset = reader.ReadInt64();
            if (offset < 0 || offset > payloadLength || count > payloadLength - offset)
            {
                throw new InvalidDataException(
                    $"Parameter slot '{stableId}' has offset {offset} and count {count}, which do " +
                    $"not fit a {payloadLength}-value payload.");
            }
            int rank = reader.ReadInt32();
            if (rank < -1 || rank > MaxCheckpointTensorRank
                || rank > (reader.BaseStream.Length - reader.BaseStream.Position) / sizeof(int))
            {
                throw new InvalidDataException(
                    $"Parameter slot '{stableId}' has invalid tensor rank {rank}.");
            }
            int[]? shape = null;
            if (rank >= 0)
            {
                shape = new int[rank];
                for (int axis = 0; axis < rank; axis++) shape[axis] = reader.ReadInt32();
            }

            slots.Add(new AiDotNet.Models.Parameters.ParameterSlotDescriptor(
                stableId,
                role,
                count == 0
                    ? AiDotNet.Models.Parameters.ParameterReadiness.ParameterFree
                    : AiDotNet.Models.Parameters.ParameterReadiness.Materialized,
                count,
                offset,
                shape));
        }
        var snapshot = new AiDotNet.Models.Parameters.ParameterLayoutSnapshot(slots);
        if (snapshot.ParameterCount != payloadLength)
        {
            throw new InvalidDataException(
                $"Parameter layout describes {snapshot.ParameterCount?.ToString() ?? "an unresolved count"} " +
                $"values, but the payload contains {payloadLength}.");
        }
        return snapshot;
    }

    private static bool LayoutsMatch(
        AiDotNet.Models.Parameters.ParameterLayoutSnapshot current,
        AiDotNet.Models.Parameters.ParameterLayoutSnapshot checkpoint)
    {
        if (current.Slots.Count != checkpoint.Slots.Count) return false;
        for (int i = 0; i < current.Slots.Count; i++)
        {
            var left = current.Slots[i];
            var right = checkpoint.Slots[i];
            if (!string.Equals(left.StableId, right.StableId, StringComparison.Ordinal)
                || left.Role != right.Role
                || left.ParameterCount != right.ParameterCount
                || !AiDotNet.Models.Parameters.ParameterShapeComparer.AreEqual(left.Shape, right.Shape))
                return false;
        }
        return true;
    }

    /// <summary>
    /// Serializes model-specific data to the binary writer.
    /// </summary>
    /// <param name="writer">The binary writer to write to.</param>
    /// <remarks>
    /// <para>
    /// This abstract method must be implemented by each specific model type to save
    /// its unique parameters and state.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b>
    /// This method is responsible for saving the specific details that make each type of
    /// time series model unique. Different models have different internal structures and parameters
    /// that need to be saved separately from the common elements.
    ///
    /// For example:
    /// - An ARIMA model would save its AR, I, and MA coefficients
    /// - A TBATS model would save its level, trend, and seasonal components
    /// - A neural network model would save its weights and biases
    ///
    /// This separation allows the base class to handle common serialization tasks
    /// while each model type handles its specialized data.
    /// </para>
    /// </remarks>
    /// <remarks>
    /// VIRTUAL, NOT ABSTRACT, AND EMPTY BY DEFAULT. Declared state already round-trips without this
    /// method: <see cref="Serialize"/> ends with
    /// <c>ModelStateEnvelope.AppendOwned(DeclaredState, ...)</c> and <see cref="Deserialize"/> begins with
    /// <c>ModelStateEnvelope.ExtractOwned(DeclaredState, ...)</c>, so every member the model declares --
    /// by hand in <c>RegisterState</c> or via the generated <c>RegisterGeneratedState</c> -- is
    /// written and read by the base.
    /// <para>
    /// While this pair was ABSTRACT every time series model was FORCED to hand-write both halves,
    /// which is the population ADN0060 exists to eliminate and could not report: the analyzer
    /// deliberately exempts an override of an abstract method, because deleting an override the base
    /// demands is impossible. The models were not choosing to hand-write serialization; the base was
    /// requiring it. Most of those bodies now duplicate what the envelope already carries, and a
    /// duplicate is two places to forget the same field.
    /// </para>
    /// <para>
    /// Override this ONLY for state that genuinely cannot be declared. Prefer declaring it: a
    /// declared member is carried by name, tolerates reordering, and cannot desynchronise a reader
    /// from a writer.
    /// </para>
    /// </remarks>
    protected virtual void SerializeCore(BinaryWriter writer)
    {
    }

    /// <summary>
    /// Deserializes model-specific data from the binary reader.
    /// </summary>
    /// <param name="reader">The binary reader to read from.</param>
    /// <remarks>
    /// <para>
    /// This abstract method must be implemented by each specific model type to load
    /// its unique parameters and state.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b>
    /// This method is responsible for loading the specific details that make each type of
    /// time series model unique. It reads exactly what was written by SerializeCore, in the
    /// same order, reconstructing the specialized parts of the model.
    ///
    /// It's the counterpart to SerializeCore and should read data in exactly the same
    /// order and format that it was written.
    ///
    /// This separation allows the base class to handle common deserialization tasks
    /// while each model type handles its specialized data.
    /// </para>
    /// </remarks>
    /// <remarks>
    /// Virtual and empty by default, for the reason given on <see cref="SerializeCore"/>: declared
    /// state is restored by <c>ModelStateEnvelope.ExtractOwned(DeclaredState, ...)</c> before this runs,
    /// so a model that declares its members needs no body here at all. Override only for state that
    /// cannot be declared, and keep it in exact lockstep with <see cref="SerializeCore"/>.
    /// </remarks>
    protected virtual void DeserializeCore(BinaryReader reader)
    {
    }

    /// <summary>
    /// Gets metadata about the time series model.
    /// </summary>
    /// <returns>A ModelMetaData object containing information about the model.</returns>
    /// <remarks>
    /// <para>
    /// This method provides comprehensive metadata about the model, including its type,
    /// configuration options, training status, evaluation metrics, and information about
    /// which features/lags are most important.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b>
    /// This method provides important information about the model that can help you understand
    /// its characteristics and performance.
    ///
    /// The metadata includes:
    /// - The type of model (e.g., ARIMA, TBATS, Neural Network)
    /// - Configuration details (e.g., lag order, seasonality period)
    /// - Whether the model has been trained
    /// - Performance metrics from the last evaluation
    /// - Information about which features (time periods) are most influential
    ///
    /// This information is useful for documentation, model comparison, and debugging.
    /// It's like a complete summary of everything important about the model.
    /// </para>
    /// </remarks>
    public abstract ModelMetadata<T> GetModelMetadata();

    /// <summary>
    /// Gets the trainable parameters of the model as a vector.
    /// </summary>
    /// <returns>A vector containing all trainable parameters of the model.</returns>
    /// <exception cref="InvalidOperationException">Thrown when the model has not been trained.</exception>
    /// <remarks>
    /// <para>
    /// This method returns all the parameters learned during training, combined into a single vector.
    /// These parameters determine how the model makes predictions based on input data.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b>
    /// This method returns all the numerical values that the model has learned during training.
    ///
    /// For time series models, these parameters typically include:
    /// - Coefficients for each lag (how much each past value influences the prediction)
    /// - Trend coefficients (if trend is included)
    /// - Seasonal coefficients (if seasonality is included)
    /// - Error correction terms (if autocorrelation correction is enabled)
    ///
    /// These parameters can be:
    /// - Analyzed to understand what the model has learned
    /// - Saved for later use
    /// - Modified to adjust the model's behavior
    /// - Transferred to another model with the same structure
    /// </para>
    /// </remarks>
    /// <summary>
    /// Time series models do not support random parameter initialization from the optimizer.
    /// They must be trained on sequential data to learn meaningful coefficients.
    /// </summary>
    public virtual bool SupportsParameterInitialization => false;
    /// <inheritdoc/>
    public virtual Vector<T> SanitizeParameters(Vector<T> parameters) => parameters;


    // --- Parameter component registry -------------------------------------------------------
    //
    // A time series model's coefficients live in its own fields -- _arCoefficients, _maCoefficients,
    // _seasonalComponents. ModelParameters is a PACKED COPY that training writes and nothing reads
    // back: no derived class overrides SetParameters to redistribute it, and the base's own version
    // only ever wrote into the packed copy. Restoring a checkpoint into ARIMA, SARIMA, TBATS,
    // STLDecomposition, SpectralAnalysisModel, InterventionAnalysisModel or TransferFunctionModel
    // therefore left Predict running on the coefficients it was already holding -- the vector
    // round-tripped and the model ignored it.
    //
    // Registering the fields makes the surface describe the LIVE coefficients, so a restore reaches
    // what Predict reads. Registration order is serialization order.
    //
    // ModelParameters stays for the feature-index and importance machinery that indexes into it,
    // and remains the surface for any model that registers nothing -- so an unconverted model
    // behaves exactly as it did.

    private AiDotNet.Models.Parameters.ParameterComponentRegistry<T> _parameterRegistry = new();
    private const string PackedParametersId = "AiDotNet.TimeSeries.TimeSeriesModelBase::model-parameters";
    private bool _componentsRegistered;
    private bool _legacyModelParametersRegistered;

    /// <summary>
    /// Declares a component whose parameters belong to this model's surface. Caller metadata gives
    /// legacy declarations a deterministic compatibility identity. Null is tolerated and
    /// registration is idempotent by reference.
    /// </summary>
    protected void RegisterParameterComponent(
        IParameterSource<T>? component,
        [System.Runtime.CompilerServices.CallerArgumentExpression(nameof(component))] string? componentExpression = null,
        [System.Runtime.CompilerServices.CallerMemberName] string? memberName = null)
    {
        _parameterRegistry.RegisterLegacy(GetType().FullName ?? GetType().Name,
            memberName, componentExpression, component);
    }

    /// <summary>
    /// Declares a parameter component with a stable, serialization-safe identifier.
    /// </summary>
    protected void RegisterParameterComponent(
        string stableId,
        IParameterSource<T>? component,
        AiDotNet.Models.Parameters.ParameterSlotRole role = AiDotNet.Models.Parameters.ParameterSlotRole.Trainable,
        AiDotNet.Models.Parameters.ParameterAvailability availability =
            AiDotNet.Models.Parameters.ParameterAvailability.Construction)
    {
        _parameterRegistry.Register(stableId, component, role, availability);
    }

    /// <summary>
    /// Declare this model's trainable components here with <see cref="RegisterParameterComponent"/>.
    /// Called once, lazily, so it runs after the constructor has built them.
    /// </summary>
    protected virtual void RegisterComponents()
    {
    }

    /// <summary>Generated override chain for fields declared across the model hierarchy.</summary>
    protected virtual void RegisterGeneratedParameterComponents(
        AiDotNet.Models.Parameters.ParameterComponentRegistry<T> registry)
    {
    }

    /// <summary>
    /// Runs after <see cref="SetParameters"/> has distributed values into the components. Override
    /// to refresh anything DERIVED from them.
    /// </summary>
    protected virtual void OnParametersRestored()
    {
    }

    private IReadOnlyList<IParameterSource<T>> Components
    {
        get
        {
            if (!_componentsRegistered)
            {
                RegisterGeneratedParameterComponents(_parameterRegistry);
                RegisterComponents();

                // During the pre-1.0 migration, some time-series models still keep their learned
                // coefficients in ModelParameters while the generator already discovered an
                // auxiliary buffer. The presence of that buffer must not hide the live legacy
                // coefficients. Register one centrally managed deferred tail until those models
                // acquire semantic field declarations of their own.
                if (_parameterRegistry.HasComponents
                    && !_parameterRegistry.HasPrimaryParameterComponents)
                {
                    _parameterRegistry.Register(
                        PackedParametersId,
                        new AiDotNet.Models.Parameters.VectorFieldParameterSource<T>(
                            () => ModelParameters,
                            value => ModelParameters = value),
                        AiDotNet.Models.Parameters.ParameterSlotRole.Trainable,
                        AiDotNet.Models.Parameters.ParameterAvailability.ShapeResolution);
                    _legacyModelParametersRegistered = true;
                }
                _componentsRegistered = true;
            }
            return _parameterRegistry.Components;
        }
    }

    /// <inheritdoc />
    public AiDotNet.Models.Parameters.ParameterLayoutSnapshot ParameterLayout
    {
        get
        {
            _ = Components;
            if (_parameterRegistry.HasComponents)
                return _parameterRegistry.ParameterLayout;

            long count = ModelParameters?.Length ?? 0;
            var readiness = count == 0 && !IsTrained
                ? AiDotNet.Models.Parameters.ParameterReadiness.ShapeDeferred
                : count == 0
                    ? AiDotNet.Models.Parameters.ParameterReadiness.ParameterFree
                    : AiDotNet.Models.Parameters.ParameterReadiness.Materialized;
            return new AiDotNet.Models.Parameters.ParameterLayoutSnapshot(
                new[]
                {
                    new AiDotNet.Models.Parameters.ParameterSlotDescriptor(
                        $"{GetType().FullName}::model-parameters",
                        AiDotNet.Models.Parameters.ParameterSlotRole.Trainable,
                        readiness,
                        readiness == AiDotNet.Models.Parameters.ParameterReadiness.ShapeDeferred ? null : count,
                        readiness == AiDotNet.Models.Parameters.ParameterReadiness.ShapeDeferred ? null : 0)
                });
        }
    }

    /// <inheritdoc />
    public virtual Vector<T> GetParameters()
    {
        var components = Components;
        if (components.Count > 0)
            return _parameterRegistry.GetParameters();

        if (!IsTrained && (ModelParameters == null || ModelParameters.Length == 0))
        {
            throw new InvalidOperationException("Cannot get parameters for an untrained model.");
        }

        if (ModelParameters == null || ModelParameters.Length == 0)
        {
            throw new InvalidOperationException("Model parameters have not been initialized.");
        }

        return ModelParameters.Clone();
    }

    /// <summary>
    /// Creates a new model with the specified parameters.
    /// </summary>
    /// <param name="parameters">The vector of parameters to use for the new model.</param>
    /// <returns>A new model instance with the specified parameters.</returns>
    /// <exception cref="ArgumentNullException">Thrown when parameters is null.</exception>
    /// <exception cref="ArgumentException">Thrown when the parameters vector has incorrect length.</exception>
    /// <remarks>
    /// <para>
    /// This method creates a clone of the current model but replaces its parameters with the
    /// provided values. This allows for creating variations of a model without retraining.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b>
    /// This method creates a copy of the current model but with different parameter values.
    ///
    /// This allows you to:
    /// - Create a model with manually specified parameters (e.g., from expert knowledge)
    /// - Make small adjustments to a trained model without full retraining
    /// - Implement ensemble models that combine multiple parameter sets
    /// - Perform what-if analysis by changing specific parameters
    ///
    /// The parameters must be in the same order and have the same meaning as those
    /// returned by the GetParameters method.
    /// </para>
    /// </remarks>
    public virtual IFullModel<T, Matrix<T>, Vector<T>> WithParameters(Vector<T> parameters)
    {
        if (parameters == null)
        {
            throw new ArgumentNullException(nameof(parameters), "Parameters vector cannot be null.");
        }

        // Create a clone of the current model
        var newModel = (TimeSeriesModelBase<T>)this.Clone();

        // Apply the new parameters to the cloned model
        newModel.SetParameters(parameters);

        // Mark as trained since parameters have been specified
        newModel.IsTrained = true;

        return newModel;
    }

    /// <summary>
    /// Applies the provided parameters to the model.
    /// </summary>
    /// <param name="parameters">The vector of parameters to apply.</param>
    /// <exception cref="ArgumentException">Thrown when the parameters vector is invalid.</exception>
    /// <remarks>
    /// <para>
    /// This method applies the provided parameter values to the model, updating its internal state
    /// to reflect the new parameters. The implementation is model-specific and should be overridden
    /// by derived classes as needed.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b>
    /// This method updates the model's internal parameters with new values.
    /// It's the counterpart to GetParameters and should understand the parameter
    /// vector in exactly the same way.
    ///
    /// For example, if the first 5 elements of the parameters vector represent
    /// lag coefficients, this method should apply them as lag coefficients in
    /// the model's internal structure.
    /// </para>
    /// </remarks>
    protected virtual void ApplyParameters(Vector<T> parameters)
    {
        if (parameters == null)
        {
            throw new ArgumentNullException(nameof(parameters), "Parameters vector cannot be null.");
        }

        // Store the parameters
        ModelParameters = parameters.Clone();

        // Derived classes should override this to apply parameters to their specific structures
    }

    /// <summary>
    /// Gets the indices of features (lags/time periods) actively used by the model.
    /// </summary>
    /// <returns>A collection of indices representing the active features.</returns>
    /// <exception cref="InvalidOperationException">Thrown when the model has not been trained.</exception>
    /// <remarks>
    /// <para>
    /// This method identifies which input features (lags) have significant impact on the model's
    /// predictions, based on their corresponding parameter values.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b>
    /// This method tells you which past time periods (lags) are most important for predictions.
    ///
    /// For example, if the result includes indices [1, 7, 12], this means:
    /// - The value from 1 period ago strongly influences the prediction
    /// - The value from 7 periods ago strongly influences the prediction (could be weekly seasonality)
    /// - The value from 12 periods ago strongly influences the prediction (could be yearly for monthly data)
    ///
    /// These active features are determined by the model's structure and learned parameters.
    /// For instance, in an ARIMA model, non-zero AR coefficients indicate active features.
    ///
    /// Understanding active features helps interpret how the model works and which
    /// historical points matter most for forecasting.
    /// </para>
    /// </remarks>
    public virtual IEnumerable<int> GetActiveFeatureIndices()
    {
        if (!IsTrained)
        {
            throw new InvalidOperationException("The model must be trained before getting active feature indices.");
        }

        List<int> activeIndices = new List<int>();

        // Consider common lag patterns based on model configuration
        for (int lag = 1; lag <= Options.LagOrder; lag++)
        {
            if (IsFeatureUsed(lag))
            {
                activeIndices.Add(lag);
            }
        }

        // If seasonal, also include seasonal lags
        if (Options.SeasonalPeriod > 0)
        {
            for (int s = 1; s <= 4; s++) // Consider up to 4 seasonal lags
            {
                int seasonalLag = s * Options.SeasonalPeriod;
                if (seasonalLag <= Options.LagOrder && IsFeatureUsed(seasonalLag))
                {
                    activeIndices.Add(seasonalLag);
                }
            }
        }

        return activeIndices;
    }

    /// <summary>
    /// Determines if a specific feature (lag) is actively used by the model.
    /// </summary>
    /// <param name="featureIndex">The index of the feature to check.</param>
    /// <returns>True if the feature is actively used; otherwise, false.</returns>
    /// <exception cref="InvalidOperationException">Thrown when the model has not been trained.</exception>
    /// <exception cref="ArgumentOutOfRangeException">Thrown when featureIndex is negative or exceeds the maximum lag order.</exception>
    /// <remarks>
    /// <para>
    /// This method determines whether a specific lag has a significant impact on the model's predictions,
    /// based on its corresponding parameter value. The threshold for significance is model-specific.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b>
    /// This method checks if a specific past time period (lag) has a significant
    /// influence on the model's predictions.
    ///
    /// For example:
    /// - IsFeatureUsed(1) checks if the value from 1 period ago matters
    /// - IsFeatureUsed(7) checks if the value from 7 periods ago matters
    /// - IsFeatureUsed(12) checks if the value from 12 periods ago matters
    ///
    /// A feature is typically considered "used" if its coefficient or weight
    /// in the model is significantly different from zero.
    ///
    /// This information helps understand which historical points the model
    /// considers important when making predictions.
    /// </para>
    /// </remarks>
    public virtual bool IsFeatureUsed(int featureIndex)
    {
        if (!IsTrained)
        {
            throw new InvalidOperationException("The model must be trained before checking feature usage.");
        }

        if (featureIndex < 0)
        {
            throw new ArgumentOutOfRangeException(nameof(featureIndex), "Feature index cannot be negative.");
        }

        if (featureIndex > Options.LagOrder)
        {
            // For indices beyond the lag order, check if it's a valid seasonal lag
            if (Options.SeasonalPeriod > 0 && featureIndex % Options.SeasonalPeriod == 0)
            {
                return NumOps.GreaterThan(GetFeatureImportance(featureIndex), NumOps.FromDouble(0.01));
            }

            return false;
        }

        // For standard lags, check if the feature importance exceeds a threshold
        T importance = GetFeatureImportance(featureIndex);
        return NumOps.GreaterThan(importance, NumOps.FromDouble(0.01));
    }

    /// <summary>
    /// Gets the importance of a specific feature (lag).
    /// </summary>
    /// <param name="featureIndex">The index of the feature.</param>
    /// <returns>A value indicating the feature's importance.</returns>
    /// <exception cref="InvalidOperationException">Thrown when the model has not been trained.</exception>
    /// <exception cref="ArgumentOutOfRangeException">Thrown when featureIndex is negative.</exception>
    /// <remarks>
    /// <para>
    /// This method calculates the importance of a specific lag in the model's predictions,
    /// based on its parameter value and the model's structure. The implementation is model-specific.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b>
    /// This method estimates how important a specific past time period is
    /// for making predictions. Higher values indicate more influential features.
    ///
    /// For example, in many time series models:
    /// - Recent lags (like lag 1) often have higher importance
    /// - Seasonal lags (like lag 7 for weekly data) often have higher importance
    /// - Some lags may have near-zero importance, meaning they don't affect predictions much
    ///
    /// This information helps understand the model's internal logic and which past
    /// time periods it considers most predictive of future values.
    /// </para>
    /// </remarks>
    protected virtual T GetFeatureImportance(int featureIndex)
    {
        if (!IsTrained)
        {
            throw new InvalidOperationException("The model must be trained before getting feature importance.");
        }

        if (featureIndex < 0)
        {
            throw new ArgumentOutOfRangeException(nameof(featureIndex), "Feature index cannot be negative.");
        }

        // Default implementation - derived classes should override with model-specific logic
        // For time series models, standard importance calculation might consider:
        // 1. The magnitude of coefficients for each lag
        // 2. The recency of the lag (more recent lags may be more important)
        // 3. Seasonal patterns (lags at seasonal intervals may be more important)

        // As a simple default, if the feature index is within the parameter range, use its absolute value
        if (featureIndex < ModelParameters.Length)
        {
            return NumOps.Abs(ModelParameters[featureIndex]);
        }

        // Otherwise, define some heuristic defaults
        if (featureIndex == 1)
        {
            // The most recent lag is usually important
            return NumOps.FromDouble(0.5);
        }
        else if (Options.SeasonalPeriod > 0 && featureIndex % Options.SeasonalPeriod == 0)
        {
            // Seasonal lags are usually important
            return NumOps.FromDouble(0.3);
        }
        else if (featureIndex <= 3)
        {
            // Recent lags are moderately important
            return NumOps.FromDouble(0.2);
        }

        // Default to very low importance for other lags
        return NumOps.FromDouble(0.01);
    }

    /// <summary>
    /// Sets the parameters for this model.
    /// </summary>
    /// <param name="parameters">A vector containing the model parameters.</param>
    /// <remarks>
    /// If the model is untrained (ModelParameters is empty), this method will
    /// resize ModelParameters to accept the incoming parameters. This allows
    /// optimizers to initialize untrained models with random parameters.
    /// </remarks>
    public virtual void SetParameters(Vector<T> parameters)
    {
        // Components first, when the model has any. This is the half that was missing: the block
        // below writes the packed ModelParameters copy, which no derived model reads back, so a
        // restore never reached the coefficients Predict actually uses.
        var components = Components;
        if (components.Count > 0)
        {
            _parameterRegistry.SetParameters(parameters);
            // Keep the packed copy consistent for the feature-index machinery that indexes it.
            ModelParameters = parameters.Clone();
            OnParametersRestored();
            return;
        }

        ApplyParameters(parameters);
        OnParametersRestored();
    }

    /// <summary>
    /// Sets the active feature indices for this model.
    /// </summary>
    /// <param name="featureIndices">The indices of features to activate.</param>
    public virtual void SetActiveFeatureIndices(IEnumerable<int> featureIndices)
    {
        var activeSet = new HashSet<int>(featureIndices);
        int count = ModelParameters.Length;
        if (count == 0)
        {
            return;
        }

        // Zero every parameter whose index is not active, in place
        T one = NumOps.One;
        T zero = NumOps.Zero;
        var parameters = Tensor<T>.FromVector(ModelParameters);
        var active = Tensor<T>.FromVector(new Vector<T>(Enumerable.Range(0, count).Select(i => activeSet.Contains(i) ? one : zero).ToArray()));
        Engine.TensorWhere(active, parameters, Engine.TensorZerosLike(parameters)).ToVector()
            .CopyTo(ModelParameters.AsWritableSpan());
    }

    /// <summary>
    /// Gets the feature importance scores as a dictionary.
    /// </summary>
    /// <returns>A dictionary mapping feature names to their importance scores.</returns>
    public virtual Dictionary<string, T> GetFeatureImportance()
    {
        var result = new Dictionary<string, T>();

        foreach (var (importance, i) in Engine.Abs(ModelParameters).Select((importance, i) => (importance, i)))
        {
            string featureName = $"Lag_{i + 1}";
            result[featureName] = importance;
        }

        return result;
    }

    /// <summary>
    /// Creates a deep copy of the time series model.
    /// </summary>
    /// <returns>A new instance that is a deep copy of this model.</returns>
    /// <remarks>
    /// <para>
    /// This method creates a completely independent copy of the model, with all parameters,
    /// options, and internal state duplicated. Modifications to the copy will not affect the
    /// original, and vice versa.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b>
    /// This method creates a completely independent copy of the current model.
    ///
    /// A deep copy means that all components of the model are duplicated,
    /// including:
    /// - Configuration options
    /// - Learned parameters
    /// - Internal state variables
    ///
    /// This is useful when you need to:
    /// - Create multiple variations of a model for experimentation
    /// - Save a model at a specific point during training
    /// - Use the same model structure for different datasets
    ///
    /// Changes to the copy won't affect the original model and vice versa.
    /// </para>
    /// </remarks>
    public virtual IFullModel<T, Matrix<T>, Vector<T>> DeepCopy()
    {
        // Create a new instance through serialization/deserialization for a true deep copy
        byte[] serialized = this.Serialize();
        var newModel = (TimeSeriesModelBase<T>)CreateInstance();
        newModel.Deserialize(serialized);

        return newModel;
    }

    /// <summary>
    /// Creates a clone of the time series model.
    /// </summary>
    /// <returns>A new instance that is a clone of this model.</returns>
    /// <remarks>
    /// <para>
    /// This method creates a copy of the model that shares the same options but has independent
    /// parameter values. It's a lighter-weight alternative to DeepCopy for cases where a complete
    /// independent copy is not needed.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b>
    /// This method creates a copy of the current model with the same configuration
    /// and parameters.
    ///
    /// While DeepCopy creates a fully independent duplicate of everything in the model,
    /// Clone sometimes creates a more lightweight copy that might share some non-essential
    /// components with the original (depending on the specific model implementation).
    ///
    /// This is useful for:
    /// - Creating variations of a model for ensemble methods
    /// - Saving a snapshot of the model before making changes
    /// - Creating multiple instances for parallel training
    /// </para>
    /// </remarks>
    public virtual IFullModel<T, Matrix<T>, Vector<T>> Clone()
    {
        // Use DeepCopy (serialize/deserialize) to ensure all internal state is preserved.
        // The lighter Clone approach only copies ModelParameters but misses subclass-specific
        // state (e.g. _arCoefficients, _trainedSeries) that Predict actually uses.
        return DeepCopy();
    }

    /// <summary>
    /// Creates a new instance of the derived model class.
    /// </summary>
    /// <returns>A new instance of the same model type.</returns>
    /// <remarks>
    /// <para>
    /// This abstract factory method must be implemented by derived classes to create a new
    /// instance of their specific type. It's used by Clone and DeepCopy to ensure that
    /// the correct derived type is instantiated.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b>
    /// This method creates a new, empty instance of the specific model type.
    /// It's used during cloning and deep copying to ensure that the copy
    /// is of the same specific type as the original.
    ///
    /// For example, if the original model is an ARIMA model, this method
    /// would create a new ARIMA model. If it's a TBATS model, it would
    /// create a new TBATS model.
    /// </para>
    /// </remarks>
    protected abstract IFullModel<T, Matrix<T>, Vector<T>> CreateInstance();

    /// <summary>
    /// Resets the model to its untrained state.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This method clears all trained parameters and returns the model to its initial untrained state.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b>
    /// This method erases all the patterns the model has learned.
    ///
    /// After calling this method:
    /// - All coefficients and learned parameters are cleared
    /// - The model behaves as if it was never trained
    /// - You would need to train it again before making predictions
    ///
    /// This is useful when you want to:
    /// - Experiment with different training data on the same model
    /// - Retrain a model from scratch with new parameters
    /// - Reset a model that might have been trained incorrectly
    /// </para>
    /// </remarks>
    public virtual void Reset()
    {
        // Clear model parameters
        ModelParameters = new Vector<T>(0);

        // Reset trained flag
        IsTrained = false;
        _trainedFeatureColumns = UnknownFeatureWidth;

        _baselineLevel = 0.0;
        _baselineSlope = 0.0;
        _baselineSeasonal = Array.Empty<double>();
        _baselineCoefficients = Array.Empty<double>();
        _trendAnchor = 0.0;

        // Clear evaluation metrics
        LastEvaluationMetrics.Clear();

        // Derived classes should override this to reset any additional state
    }

    /// <summary>
    /// Clips a value to be within the specified range.
    /// </summary>
    /// <param name="value">The value to clip.</param>
    /// <param name="min">The minimum allowed value.</param>
    /// <param name="max">The maximum allowed value.</param>
    /// <returns>The clipped value.</returns>
    /// <remarks>
    /// <para>
    /// This utility method constrains a value to be within the specified range.
    /// If the value is less than the minimum, the minimum is returned.
    /// If the value is greater than the maximum, the maximum is returned.
    /// Otherwise, the original value is returned.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b>
    /// This method ensures a value stays within a specified range (between min and max).
    /// It's like setting boundaries that a value cannot cross.
    ///
    /// For example, if you clip a value with min=0 and max=1:
    /// - If the value is -0.5, it returns 0 (the minimum)
    /// - If the value is 1.5, it returns 1 (the maximum)
    /// - If the value is 0.7, it returns 0.7 (unchanged, as it's within range)
    ///
    /// This is useful for:
    /// - Preventing parameters from taking extreme values
    /// - Constraining predictions to reasonable ranges
    /// - Implementing optimization algorithms that require bounded parameters
    /// </para>
    /// </remarks>
    protected T Clip(T value, T min, T max)
    {
        if (NumOps.LessThan(value, min))
        {
            return min;
        }

        if (NumOps.GreaterThan(value, max))
        {
            return max;
        }

        return value;
    }

    /// <summary>
    /// Generates a forecast for multiple steps ahead.
    /// </summary>
    /// <param name="history">The historical time series data.</param>
    /// <param name="steps">The number of steps to forecast.</param>
    /// <returns>A vector containing the forecasted values.</returns>
    /// <exception cref="InvalidOperationException">Thrown when the model has not been trained.</exception>
    /// <exception cref="ArgumentNullException">Thrown when history is null.</exception>
    /// <exception cref="ArgumentException">Thrown when steps is not positive or history is insufficient.</exception>
    /// <remarks>
    /// <para>
    /// This method generates a multi-step forecast using the history data as the starting point.
    /// For each step, it makes a prediction and then updates the history with the predicted value
    /// to generate the next prediction.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b>
    /// This method predicts multiple future values in sequence.
    ///
    /// For example, if you have daily data and want to forecast the next 7 days:
    /// 1. It first predicts day 1 using your historical data
    /// 2. Then it adds that prediction to the history
    /// 3. Then it predicts day 2 using the updated history (including the day 1 prediction)
    /// 4. And so on, until it has predicted all 7 days
    ///
    /// This approach lets you make predictions further into the future,
    /// but be aware that errors tend to accumulate with each step (predictions
    /// become less accurate the further ahead you forecast).
    /// </para>
    /// </remarks>
    public virtual Vector<T> Forecast(Vector<T> history, int steps)
    {
        if (!IsTrained)
        {
            throw new InvalidOperationException("The model must be trained before forecasting.");
        }

        if (history == null)
        {
            throw new ArgumentNullException(nameof(history), "History cannot be null.");
        }

        if (steps <= 0)
        {
            throw new ArgumentException("Number of forecast steps must be positive.", nameof(steps));
        }

        int directLookback = DirectForecastLookback;
        if (directLookback > 0)
        {
            return ForecastDirectFromHistory(history, steps, directLookback);
        }

        if (history.Length < Options.LagOrder)
        {
            throw new ArgumentException(
                $"History length ({history.Length}) must be at least equal to lag order ({Options.LagOrder}).",
                nameof(history));
        }

        // Create a working copy of the history that we can extend
        List<T> extendedHistory = new List<T>(history.Length + steps);
        extendedHistory.AddRange(history);

        // Generate forecasts one step at a time
        var forecasts = new List<T>(steps);
        for (int step = 0; step < steps; step++)
        {
            // Prepare input features for this forecast step
            Vector<T> features = PrepareForecastFeatures(extendedHistory, step);

            // Make prediction
            T forecast = PredictSingle(features);

            // Store forecast
            forecasts.Add(forecast);

            // Add forecast to extended history for next step
            extendedHistory.Add(forecast);
        }

        return new Vector<T>(forecasts.ToArray());
    }

    /// <summary>
    /// Prepares input features for a forecast step using the extended history.
    /// </summary>
    /// <param name="extendedHistory">The historical data including any previous forecasts.</param>
    /// <param name="step">The current forecast step (0-based).</param>
    /// <returns>A vector of input features for the forecast.</returns>
    /// <remarks>
    /// <para>
    /// This method extracts the appropriate lags and constructs any additional features
    /// needed for the forecast, such as trend indicators or seasonal dummies.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b>
    /// This method prepares the input data needed to make a forecast for a specific step.
    /// It typically extracts recent values, seasonal patterns, and trend indicators from
    /// the history (which may include previous predictions for multi-step forecasts).
    /// </para>
    /// </remarks>
    protected virtual Vector<T> PrepareForecastFeatures(List<T> extendedHistory, int step)
    {
        // This is a basic implementation that derived classes should override
        // to include model-specific feature preparation

        // For a simple AR model, we would just include the last LagOrder values
        int historyLength = extendedHistory.Count;
        int featureCount = Options.LagOrder;

        // Add space for trend if included
        if (Options.IncludeTrend)
        {
            featureCount += 1;
        }

        // Add space for seasonal dummies if seasonal
        if (Options.SeasonalPeriod > 0)
        {
            featureCount += Options.SeasonalPeriod;
        }

        // Lag features: the last LagOrder values, newest first (zero where there is not enough history)
        int lagOrder = Math.Max(0, Options.LagOrder);
        int available = Math.Min(lagOrder, historyLength);
        var recent = new Vector<T>(extendedHistory.GetRange(historyLength - available, available).ToArray());
        var parts = new List<Vector<T>> { TimeSeriesEngineOps<T>.NewestFirst(recent, lagOrder) };

        // Add trend feature if included
        if (Options.IncludeTrend)
        {
            parts.Add(new Vector<T>(new[] { NumOps.FromDouble(step + 1) }));
        }

        // Add seasonal dummies if seasonal: one-hot of the current season
        if (Options.SeasonalPeriod > 0)
        {
            int season = (historyLength + step) % Options.SeasonalPeriod;
            parts.Add(Vector<T>.CreateStandardBasis(Options.SeasonalPeriod, season));
        }

        Vector<T> features = Vector<T>.Concatenate(parts.ToArray());
        return features;
    }

    /// <inheritdoc />
    public virtual long ParameterCount
    {
        get
        {
            var components = Components;
            if (components.Count == 0) return GetParameters().Length;
            return _parameterRegistry.ParameterCount;
        }
    }

    /// <inheritdoc/>
    public virtual int[] GetInputShape()
    {
        // LagOrder defines the lookback window. Exogenous features are handled
        // as additional columns in the input matrix, so effective input width
        // equals LagOrder * (1 + exogenousFeatureCount). Since the exogenous
        // count varies per dataset, we report the lag dimension here; subclasses
        // with known exogenous counts should override.
        return Options.LagOrder > 0 ? new[] { Options.LagOrder } : Array.Empty<int>();
    }

    /// <inheritdoc/>
    public virtual int[] GetOutputShape()
    {
        // Forecasts one value per step; multi-horizon models should override
        return new[] { 1 };
    }

    /// <inheritdoc/>
    public virtual DynamicShapeInfo GetDynamicShapeInfo()
    {
        return DynamicShapeInfo.None;
    }


    /// <inheritdoc />
    public virtual void SaveModel(string filePath)
    {
        if (string.IsNullOrWhiteSpace(filePath))
            throw new ArgumentException("File path must not be null or empty.", nameof(filePath));

        try
        {
            var data = Serialize();
            var directory = Path.GetDirectoryName(filePath);
            if (!string.IsNullOrEmpty(directory) && !Directory.Exists(directory))
                Directory.CreateDirectory(directory);
            byte[] envelopedData = ModelFileHeader.WrapWithHeader(
                data, this, GetInputShape(), GetOutputShape(), SerializationFormat.Binary,
                GetDynamicShapeInfo());
            File.WriteAllBytes(filePath, envelopedData);
        }
        catch (IOException ex) { throw new InvalidOperationException($"Failed to save model to '{filePath}': {ex.Message}", ex); }
        catch (UnauthorizedAccessException ex) { throw new InvalidOperationException($"Access denied when saving model to '{filePath}': {ex.Message}", ex); }
        catch (System.Security.SecurityException ex) { throw new InvalidOperationException($"Security error when saving model to '{filePath}': {ex.Message}", ex); }
    }

    /// <inheritdoc />
    public virtual void LoadModel(string filePath)
    {
        if (string.IsNullOrWhiteSpace(filePath))
            throw new ArgumentException("File path must not be null or empty.", nameof(filePath));

        try
        {
            var data = File.ReadAllBytes(filePath);

            // Extract payload from AIMF envelope if present; use raw bytes for legacy files
            if (ModelFileHeader.HasHeader(data))
            {
                data = ModelFileHeader.ExtractPayload(data);
            }

            Deserialize(data);
        }
        catch (FileNotFoundException ex) { throw new FileNotFoundException($"The specified model file does not exist: {filePath}", filePath, ex); }
        catch (IOException ex) { throw new InvalidOperationException($"File I/O error while loading model from '{filePath}': {ex.Message}", ex); }
        catch (UnauthorizedAccessException ex) { throw new InvalidOperationException($"Access denied when loading model from '{filePath}': {ex.Message}", ex); }
        catch (System.Security.SecurityException ex) { throw new InvalidOperationException($"Security error when loading model from '{filePath}': {ex.Message}", ex); }
        catch (Exception ex) { throw new InvalidOperationException($"Failed to deserialize model from file '{filePath}'. The file may be corrupted or incompatible: {ex.Message}", ex); }
    }

    /// <inheritdoc />
    public virtual ILossFunction<T> DefaultLossFunction => _defaultLossFunction;

    public virtual Vector<T> ComputeGradients(Matrix<T> input, Vector<T> target, ILossFunction<T>? lossFunction = null)
    {
        var loss = lossFunction ?? DefaultLossFunction;

        // Primary path: layer-level backpropagation for exact gradients.
        // Available for NeuralNetworkBase-derived time series models (Autoformer, Informer, etc.).
        try
        {
            var predicted = Predict(input);

            var lossGrad = loss.ComputeGradient(predicted, target);
            var lossGradTensor = Tensor<T>.FromVector(lossGrad);

            BackpropagateLayers(lossGradTensor);

            var gradients = GetLayerParameterGradients();

            bool hasValidGradients = false;
            for (int i = 0; i < Math.Min(gradients.Length, 100); i++)
            {
                if (!NumOps.Equals(gradients[i], NumOps.Zero))
                {
                    hasValidGradients = true;
                    break;
                }
            }

            if (hasValidGradients)
                return gradients;
        }
        catch (NotSupportedException)
        {
            // Expected for models without layer-level backprop — fall through to SPSA
        }
        catch (Exception ex)
        {
            System.Diagnostics.Trace.TraceWarning(
                $"Layer backpropagation failed for {GetType().Name}, falling back to SPSA: {ex.Message}");
        }

        // Fallback: SPSA gradient approximation — estimates ALL N gradients with just 2 forward
        // passes per sample (vs 2N for per-parameter finite differences).
        // Reference: Spall, J.C., IEEE TAC, 1992.
        var parameters = GetParameters();
        var gradients_spsa = new Vector<T>(parameters.Length);
        T epsilon = NumOps.FromDouble(1e-3);
        T twoEpsilon = NumOps.Multiply(epsilon, NumOps.FromDouble(2.0));
        var rng = Tensors.Helpers.RandomHelper.CreateSeededRandom(SeedOr(42));
        int numSamples = 3;

        var delta = new Vector<T>(parameters.Length);

        for (int s = 0; s < numSamples; s++)
        {
            for (int i = 0; i < parameters.Length; i++)
                delta[i] = rng.NextDouble() < 0.5 ? NumOps.FromDouble(-1.0) : NumOps.FromDouble(1.0);

            var eDelta = Engine.Multiply(delta, epsilon);

            var modelPlus = (TimeSeriesModelBase<T>)WithParameters(Engine.Add(parameters, eDelta));
            var lossPlus = loss.CalculateLoss(modelPlus.Predict(input), target);

            var modelMinus = (TimeSeriesModelBase<T>)WithParameters(Engine.Subtract(parameters, eDelta));
            var lossMinus = loss.CalculateLoss(modelMinus.Predict(input), target);

            T lossDiff = NumOps.Subtract(lossPlus, lossMinus);
            var scaledDelta = Engine.Multiply(delta, twoEpsilon);
            gradients_spsa = Engine.Add(gradients_spsa, Engine.Divide(
                Engine.Fill(parameters.Length, lossDiff), scaledDelta));
        }

        gradients_spsa = Engine.Multiply(gradients_spsa, NumOps.FromDouble(1.0 / numSamples));

        return gradients_spsa;
    }

    /// <summary>
    /// Backpropagates the loss gradient through the model's neural network layers.
    /// Override in NeuralNetworkBase-derived time series models to enable exact gradients.
    /// </summary>
    /// <param name="lossGradient">Gradient of the loss w.r.t. the model output.</param>
    protected virtual void BackpropagateLayers(Tensor<T> lossGradient)
    {
        throw new NotSupportedException(
            $"{GetType().Name} does not implement BackpropagateLayers. " +
            "Override this method in NeuralNetworkBase-derived models.");
    }

    /// <summary>
    /// Extracts accumulated parameter gradients from all layers after backpropagation.
    /// </summary>
    protected virtual Vector<T> GetLayerParameterGradients()
    {
        throw new NotSupportedException(
            $"{GetType().Name} does not implement GetLayerParameterGradients. " +
            "Override this method to extract layer-level gradients.");
    }

    public virtual void ApplyGradients(Vector<T> gradients, T learningRate)
    {
        if (gradients == null)
            throw new ArgumentNullException(nameof(gradients));

        var parameters = GetParameters();

        if (gradients.Length != parameters.Length)
            throw new ArgumentException($"Gradient vector length ({gradients.Length}) must match parameter count ({parameters.Length}).");

        parameters = Engine.Subtract(parameters, Engine.Multiply(gradients, learningRate));

        SetParameters(parameters);
    }

    /// <summary>
    /// Saves the time series model's current state to a stream.
    /// </summary>
    /// <param name="stream">The stream to write the model state to.</param>
    /// <remarks>
    /// <para>
    /// This method serializes the time series model's parameters and configuration.
    /// It uses the existing Serialize method and writes the data to the provided stream.
    /// </para>
    /// <para><b>For Beginners:</b> This is like creating a snapshot of your trained time series model.
    ///
    /// When you call SaveState:
    /// - All learned parameters and trends are written to the stream
    /// - Model configuration and internal state are preserved
    ///
    /// This is particularly useful for:
    /// - Checkpointing during long training sessions
    /// - Saving the best model for forecasting
    /// - Knowledge distillation from time series models
    /// - Deploying forecasting models to production
    ///
    /// You can later use LoadState to restore the model.
    /// </para>
    /// </remarks>
    /// <exception cref="ArgumentNullException">Thrown when stream is null.</exception>
    /// <exception cref="IOException">Thrown when there's an error writing to the stream.</exception>
    public virtual void SaveState(Stream stream)
    {
        if (stream == null)
            throw new ArgumentNullException(nameof(stream));

        if (!stream.CanWrite)
            throw new ArgumentException("Stream must be writable.", nameof(stream));

        try
        {
            var data = this.Serialize();
            stream.Write(data, 0, data.Length);
            stream.Flush();
        }
        catch (IOException ex)
        {
            throw new IOException($"Failed to save time series model state to stream: {ex.Message}", ex);
        }
        catch (Exception ex)
        {
            throw new InvalidOperationException($"Unexpected error while saving time series model state: {ex.Message}", ex);
        }
    }

    /// <summary>
    /// Loads the time series model's state from a stream.
    /// </summary>
    /// <param name="stream">The stream to read the model state from.</param>
    /// <remarks>
    /// <para>
    /// This method deserializes a time series model that was previously saved with SaveState.
    /// It uses the existing Deserialize method after reading data from the stream.
    /// </para>
    /// <para><b>For Beginners:</b> This is like loading a saved snapshot of your time series model.
    ///
    /// When you call LoadState:
    /// - All parameters and trends are read from the stream
    /// - Model configuration and state are restored
    ///
    /// After loading, the model can:
    /// - Make forecasts using the restored parameters
    /// - Continue training from where it left off
    /// - Be deployed to production for time series prediction
    ///
    /// This is essential for:
    /// - Resuming interrupted training sessions
    /// - Loading the best model for forecasting
    /// - Deploying trained models to production
    /// - Knowledge distillation workflows
    /// </para>
    /// </remarks>
    /// <exception cref="ArgumentNullException">Thrown when stream is null.</exception>
    /// <exception cref="IOException">Thrown when there's an error reading from the stream.</exception>
    /// <exception cref="InvalidOperationException">Thrown when the stream contains invalid or incompatible data.</exception>
    public virtual void LoadState(Stream stream)
    {
        if (stream == null)
            throw new ArgumentNullException(nameof(stream));

        if (!stream.CanRead)
            throw new ArgumentException("Stream must be readable.", nameof(stream));

        try
        {
            using var ms = new MemoryStream();
            stream.CopyTo(ms);
            var data = ms.ToArray();

            if (data.Length == 0)
                throw new InvalidOperationException("Stream contains no data.");

            this.Deserialize(data);
        }
        catch (IOException ex)
        {
            throw new IOException($"Failed to read time series model state from stream: {ex.Message}", ex);
        }
        catch (InvalidOperationException)
        {
            // Re-throw InvalidOperationException from Deserialize
            throw;
        }
        catch (Exception ex)
        {
            throw new InvalidOperationException(
                $"Failed to deserialize time series model state. The stream may contain corrupted or incompatible data: {ex.Message}", ex);
        }
    }

    // --- IDisposable (issue #1136 plan part 3) ---

    private bool _disposed;

    /// <inheritdoc/>
    public void Dispose()
    {
        // A repeated call must not re-enter a derived Dispose(bool) override: overrides do their
        // own teardown before calling base, so only this entry point can keep that teardown to one run.
        if (_disposed) return;
        Dispose(disposing: true);
        System.GC.SuppressFinalize(this);
    }

    /// <summary>Releases resources held by this time-series model. Override + call base for layer/tensor cleanup.</summary>
    protected virtual void Dispose(bool disposing)
    {
        if (_disposed) return;
        _disposed = true;
        // Drop any compiled training state still keyed by this model, as NeuralNetworkBase does.
        Training.CompiledTapeTrainingStep<T>.Forget(this);
    }
}
