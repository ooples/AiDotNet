using System.Text;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.LossFunctions;
using AiDotNet.Models.Options;
using Newtonsoft.Json;

using AiDotNet.Models.Parameters;
namespace AiDotNet.SurvivalAnalysis;

/// <summary>
/// Abstract base class for survival analysis models.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// This base class provides common functionality for survival models including
/// data validation, concordance index calculation, and baseline survival estimation.
/// </para>
/// <para>
/// <b>For Beginners:</b> This class contains shared code that all survival models need,
/// so each specific model (like Cox or Kaplan-Meier) doesn't have to reimplement it.
///
/// Key shared functionality:
/// - Validating input data (times must be positive, events must be 0 or 1)
/// - Calculating the concordance index (how well the model predicts)
/// - Finding median survival times from survival curves
/// - Managing trained model state
/// </para>
/// </remarks>
public abstract partial class SurvivalModelBase<T> : ISurvivalModel<T>, IConfigurableModel<T>, IModelShape, IParameterizable<T, Matrix<T>, Vector<T>>, IParameterManifestProvider, AiDotNet.Models.Parameters.IParameterChunkSource<T>
{
    /// <summary>Enumerates canonical persistent state without flattening tensor-backed components.</summary>
    public virtual IEnumerable<AiDotNet.Models.Parameters.ParameterChunk<T>> GetParameterStateChunks()
        => AiDotNet.Models.Parameters.ParameterChunkRestore<T>.Read(this, typeof(SurvivalModelBase<T>), Registry, GetParameters);

    /// <summary>Streams state in the same order as the parameter manifest.</summary>
    public virtual IEnumerable<Tensor<T>> GetParameterChunks()
        => GetParameterStateChunks().Select(chunk => chunk.Tensor);

    /// <summary>Restores tensor-backed chunks on their device and retains custom-setter semantics.</summary>
    public virtual void SetParameterChunks(IEnumerable<Tensor<T>> chunks)
    {
        AiDotNet.Models.Parameters.ParameterChunkRestore<T>.Restore(
            this, typeof(SurvivalModelBase<T>), chunks, Registry, SetParameters, AfterParametersRestored);
    }

    // --- declared state (ModelStateRegistry) ---
    // Identical in every model base because these bases are siblings over the same interfaces rather
    // than one hierarchy; the logic itself lives once in ModelStateRegistry/ModelStateEnvelope.

    /// <summary>State that is not a parameter vector, declared once and persisted by this base.</summary>
    private readonly AiDotNet.Models.ModelStateRegistry<T> _declaredState = new();
    private bool _declaredStateRegistered;

    /// <summary>
    /// Declare state here that the parameter vector does not carry -- a retained training set,
    /// fitted knots, kernel centres, an ensemble's children. Both halves of the payload are driven
    /// by the declaration, so they cannot drift.
    /// </summary>
    /// <param name="state">The registry to declare into.</param>
    protected virtual void RegisterState(AiDotNet.Models.ModelStateRegistry<T> state)
    {
        // Common storage is emitted into RegisterGeneratedStateCore by ModelStateGenerator. This
        // hook remains only for state whose shape the registry cannot express declaratively.
    }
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
                RegisterState(_declaredState);
            }
            return _declaredState;
        }
    }
    /// <summary>
    /// Numeric operations helper for generic math.
    /// </summary>
    protected readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();

    /// <summary>
    /// The default loss function for gradient computation.
    /// </summary>
    private readonly ILossFunction<T> _defaultLossFunction;

    /// <summary>
    /// Stores the unique sorted event times from training data.
    /// </summary>
    protected Vector<T>? TrainedEventTimes;

    /// <summary>
    /// Stores the baseline survival function at each event time.
    /// </summary>
    protected Vector<T>? BaselineSurvivalFunction;

    /// <summary>
    /// Gets the unique event times from the training data.
    /// </summary>
    public Vector<T>? EventTimes => TrainedEventTimes;

    /// <summary>
    /// Gets the baseline survival function values at event times.
    /// </summary>
    public Vector<T>? BaselineSurvival => BaselineSurvivalFunction;

    /// <summary>
    /// Indicates whether the model has been fitted.
    /// </summary>
    protected bool IsFitted;

    /// <summary>
    /// Gets the number of features the model was trained on.
    /// </summary>
    protected int NumFeatures { get; set; }

    /// <summary>
    /// Gets or sets the names of the features, or of every column of the training data including the event column.
    /// </summary>
    public string[]? FeatureNames { get; set; }

    /// <summary>
    /// Gets whether the model is trained.
    /// </summary>
    public bool IsTrained => IsFitted;

    /// <summary>
    /// Gets the default loss function.
    /// </summary>
    public ILossFunction<T> DefaultLossFunction => _defaultLossFunction;

    /// <summary>
    /// The components the parameters of this model live in. Empty until the model registers
    /// some, in which case the surfaces below fall back to what they always did.
    /// </summary>
    private readonly ParameterComponentRegistry<T> _parameterRegistry = new();
    private bool _componentsRegistered;

    /// <summary>
    /// Declares a component whose parameters belong to the surface of this model.
    /// Registration
    /// order is serialization order, so keep it stable.
    /// </summary>
    protected void RegisterParameterComponent(
        IParameterSource<T>? component,
        [System.Runtime.CompilerServices.CallerArgumentExpression(nameof(component))] string? componentExpression = null,
        [System.Runtime.CompilerServices.CallerMemberName] string? memberName = null)
        => _parameterRegistry.RegisterLegacy(GetType().FullName ?? GetType().Name,
            memberName, componentExpression, component);

    protected void RegisterParameterComponent(string stableId, IParameterSource<T>? component,
        ParameterSlotRole role = ParameterSlotRole.Trainable,
        ParameterAvailability availability = ParameterAvailability.Construction)
        => _parameterRegistry.Register(stableId, component, role, availability);

    /// <summary>
    /// Declare the trainable components of this model here with
    /// <see cref="RegisterParameterComponent"/>. Called once, lazily, so it runs after the
    /// constructor has built them.
    /// </summary>
    protected virtual void RegisterComponents()
    {
    }

    protected virtual void RegisterGeneratedParameterComponents(ParameterComponentRegistry<T> registry)
    {
    }

    /// <summary>
    /// Runs after <see cref="SetParameters"/> has distributed values into the components.
    /// </summary>
    protected virtual void OnParametersRestored()
    {
    }

    private ParameterComponentRegistry<T> Registry
    {
        get
        {
            if (!_componentsRegistered)
            {
                RegisterGeneratedParameterComponents(_parameterRegistry);
                RegisterComponents();
                _componentsRegistered = true;
            }
            return _parameterRegistry;
        }
    }

    /// <inheritdoc />
    public ParameterLayoutSnapshot ParameterLayout => Registry.ParameterLayout;

    /// <inheritdoc/>
    /// <remarks>
    /// Virtual rather than abstract: a model that registers its components inherits all
    /// three surfaces and writes no parameter plumbing. It was abstract, which FORCED every
    /// descendant to hand-write the triple -- the same defect ModelBase and LayerBase had.
    /// </remarks>
    public virtual Vector<T> GetParameters()
        => Registry.HasComponents ? Registry.GetParameters() : new Vector<T>(0);

    /// <inheritdoc/>
    public virtual void SetParameters(Vector<T> parameters)
    {
        if (parameters is null) throw new ArgumentNullException(nameof(parameters));
        if (!Registry.HasComponents) return;
        Registry.SetParameters(parameters);
        AfterParametersRestored();
    }

    private void AfterParametersRestored()
    {
        // The scores were measured with the parameters just replaced.
        _measuredImportance = null;
        OnParametersRestored();
    }

    /// <inheritdoc/>
    /// <remarks>
    /// Folds the same enumeration the vector does once components are registered. Models still
    /// awaiting manifest conversion fall back to their concrete vector length, so the count cannot
    /// invent values that their read/write surface does not own.
    /// </remarks>
    public virtual long ParameterCount
        => Registry.HasComponents ? Registry.ParameterCount : GetParameters().Length;
    /// <inheritdoc/>
    public virtual bool SupportsParameterInitialization => Registry.CanInitializeOptimizerParameters;
    /// <inheritdoc/>
    public virtual Vector<T> SanitizeParameters(Vector<T> parameters) => parameters;


    /// <summary>
    /// Initializes a new instance of the SurvivalModelBase class.
    /// </summary>
    /// <param name="options">The model's settings. The model keeps this object; null means the defaults.</param>
    /// <exception cref="ArgumentException">A setting is out of range.</exception>
    protected SurvivalModelBase(SurvivalModelOptions? options = null)
    {
        SurvivalOptions = options ?? new SurvivalModelOptions();
        SurvivalOptions.Validate();
        _defaultLossFunction = new MeanSquaredErrorLoss<T>();
        _lastTrainingTime = NumOps.Zero;
    }

    /// <summary>The one place the settings live: <see cref="EventColumn"/> and the options can't differ.</summary>
    private protected SurvivalModelOptions SurvivalOptions { get; }

    /// <summary>
    /// The column of x that the last training read the events from, or -1 if it read none. Kept apart from the setting,
    /// which can change after training, because prediction drops this column.
    /// </summary>
    private int _trainedEventColumn;

    /// <summary>
    /// The standard deviation of each covariate in the last training. A coefficient is per unit of its column, so only
    /// the coefficient times this spread can be compared between columns.
    /// </summary>
    private Vector<T>? _covariateSpread;

    // The Kaplan-Meier curve of the censoring in the last training, and where that training ended.
    private Vector<T>? _censoringTimes;
    private Vector<T>? _censoringSurvival;
    private T _lastTrainingTime;

    // Readonly, so that the generated state leaves the training rows out of saved files.
    private readonly ImportanceSample _importanceSample = new();

    // The measured importance of each covariate, kept so that a saved file can hold it instead of the rows.
    private Vector<T>? _measuredImportance;

    // The rows the importance is measured on, and how often each column is shuffled.
    private const int ImportanceRows = 1000;
    private const int ImportanceShuffles = 5;

    // The rows trained with separately supplied events. Readonly, so that saved files leave them out.
    private readonly SuppliedRows _suppliedRows = new();

    /// <summary>The last training's times and events when the events were not a column of x.</summary>
    private sealed class SuppliedRows
    {
        public Vector<T>? Times;
        public Vector<int>? Events;
    }

    /// <summary>The training rows kept in memory to measure the feature importance on.</summary>
    private sealed class ImportanceSample
    {
        public Matrix<T>? X;
        public Vector<T>? Times;
        public Vector<int>? Events;
    }

    /// <summary>
    /// Gets the model's settings.
    /// </summary>
    /// <returns>The settings object the model uses.</returns>
    public virtual ModelOptions GetOptions() => SurvivalOptions;

    /// <summary>
    /// Gets or sets the column of <c>x</c> that <see cref="Train(Matrix{T}, Vector{T})"/> reads the events from.
    /// </summary>
    /// <value>0, the first column, by default. Null means that every event happened, so no column is read.</value>
    /// <remarks>The same setting as <see cref="SurvivalModelOptions.EventColumn"/>.</remarks>
    public int? EventColumn
    {
        get => SurvivalOptions.EventColumn;
        set => SurvivalOptions.EventColumn = value;
    }

    /// <summary>
    /// Gets or sets the name of the column of <c>x</c> that <see cref="Train(Matrix{T}, Vector{T})"/> reads the events
    /// from. It is looked up in <see cref="FeatureNames"/>, which must then name every column of <c>x</c>.
    /// </summary>
    /// <value>Null by default: <see cref="EventColumn"/> decides.</value>
    /// <remarks>The same setting as <see cref="SurvivalModelOptions.EventColumnName"/>.</remarks>
    public string? EventColumnName
    {
        get => SurvivalOptions.EventColumnName;
        set => SurvivalOptions.EventColumnName = value;
    }

    #region ISurvivalModel Interface Implementation

    /// <summary>
    /// Fits the survival model to time-to-event data (interface method).
    /// </summary>
    /// <param name="times">Observed times (event or censoring times).</param>
    /// <param name="events">Event indicators (1 = event occurred, 0 = censored).</param>
    /// <param name="features">Optional feature matrix for regression models.</param>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method trains the survival model on your data.
    /// Times are how long each subject was observed. Events indicates whether the actual
    /// event occurred (1) or if we lost track of the subject (censored, 0).</para>
    /// </remarks>
    public virtual void Fit(Vector<T> times, Vector<T> events, Matrix<T>? features = null)
    {
        // Convert Vector<T> events to Vector<int>
        var eventInts = AiDotNetEngine.Current
            .TensorGreaterThan(events.AsTensor(), NumOps.FromDouble(0.5))
            .Cast<int>()
            .ToVector();

        // Create dummy features if not provided
        if (features is null)
        {
            features = Matrix<T>.CreateDefault(times.Length, 1, NumOps.One);
        }

        FitSurvival(features, times, eventInts);
    }

    /// <summary>
    /// Predicts survival probability at specified times (interface method).
    /// </summary>
    /// <param name="times">Times at which to predict survival.</param>
    /// <param name="features">Features for new subjects (for regression models).</param>
    /// <returns>Survival probabilities S(t) for each time point.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> S(t) is the probability of surviving beyond time t.
    /// It starts at 1.0 (everyone starts alive) and decreases over time.</para>
    /// </remarks>
    public virtual Matrix<T> PredictSurvival(Vector<T> times, Matrix<T>? features = null)
    {
        EnsureFitted();

        // Create dummy features if not provided
        if (features is null)
        {
            features = new Matrix<T>(1, NumFeatures > 0 ? NumFeatures : 1);
        }

        return PredictSurvivalProbability(features, times);
    }

    /// <summary>
    /// Predicts cumulative hazard at specified times (interface method).
    /// </summary>
    /// <param name="times">Times at which to predict cumulative hazard.</param>
    /// <param name="features">Features for new subjects (for regression models).</param>
    /// <returns>Cumulative hazard H(t) for each time point.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> H(t) represents the accumulated risk up to time t.
    /// It's related to survival by S(t) = exp(-H(t)).</para>
    /// </remarks>
    public virtual Matrix<T> PredictCumulativeHazard(Vector<T> times, Matrix<T>? features = null)
    {
        // H(t) = -ln(S(t))
        var survival = PredictSurvival(times, features);
        var engine = AiDotNetEngine.Current;

        return engine.TensorNegate(engine.TensorLog(
            engine.TensorClampMin(Tensor<T>.FromMatrix(survival), NumOps.FromDouble(1e-10)))).ToMatrix();
    }

    /// <summary>
    /// Predicts risk scores for subjects (interface method).
    /// </summary>
    /// <param name="features">Feature matrix for subjects.</param>
    /// <returns>Risk scores for each subject (higher = higher risk).</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> Risk scores indicate relative hazard compared to baseline.
    /// A score of 2.0 means twice the baseline hazard.</para>
    /// </remarks>
    public virtual Vector<T> PredictRisk(Matrix<T> features)
    {
        EnsureFitted();
        return RiskScores(features);
    }

    /// <summary>
    /// Gets the estimated median survival time (interface method).
    /// </summary>
    /// <param name="features">Features for subjects (for regression models).</param>
    /// <returns>Median survival times.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> Median survival time is the time at which 50% of subjects
    /// are expected to have experienced the event.</para>
    /// <para>
    /// <b>Never reached:</b> if the survival curve stays above 0.5, the median is positive infinity, as in lifelines:
    /// the data don't show when half of the subjects would have had the event.
    /// </para>
    /// <para>
    /// Models with a formula for the survival curve (<see cref="WeibullAFT{T}"/>, <see cref="LogNormalAFT{T}"/>) give the
    /// exact median of that formula, which may lie beyond the last training time. The others give the first event time at
    /// which the curve is at or below 0.5.
    /// </para>
    /// </remarks>
    /// <exception cref="InvalidOperationException">
    /// The model is not fitted, or a median is infinite and the number type, such as <see cref="decimal"/>, has no infinity.
    /// </exception>
    public virtual Vector<T> PredictMedianSurvivalTime(Matrix<T>? features = null)
    {
        EnsureFitted();

        // Create dummy features if not provided
        if (features is null)
        {
            features = new Matrix<T>(1, NumFeatures > 0 ? NumFeatures : 1);
        }

        return SurvivalTimes(features, 0.5);
    }

    /// <summary>
    /// Returns the time at which each subject's survival curve comes down to a share, or infinity if it never does.
    /// </summary>
    /// <param name="features">The subjects, in either layout that a prediction accepts.</param>
    /// <param name="share">The part that has not had the event yet: 0.5 for the median.</param>
    private Vector<T> SurvivalTimes(Matrix<T> features, double share)
    {
        if (TimeFromFormula(features, share) is Vector<T> exact)
        {
            return exact;
        }

        if (TrainedEventTimes is null)
        {
            throw new InvalidOperationException("Model has no event times stored.");
        }

        if (TrainedEventTimes.Length == 0)
        {
            // No event was observed, so the curve stays at 1.
            return Vector<T>.CreateDefault(features.Rows, NeverReached(share));
        }

        var survivalProbs = PredictSurvivalProbability(features, TrainedEventTimes);
        var engine = AiDotNetEngine.Current;
        int n = survivalProbs.Rows;
        int m = TrainedEventTimes.Length;

        // The time as lifelines defines it (qth_survival_time with q = share): the first event time at which
        // S(t) <= share, with no interpolation, and +infinity when the curve never gets there. The survival curve is
        // non-increasing, so the number of leading points with S(t) > share indexes that time; summing the matching time
        // steps reads it off per subject. The tolerance is for a curve that reaches the share exactly, such as 12 events
        // among 24 subjects: its product of fractions can end at 0.5000000000000001, which would give the event after it.
        var above = engine.TensorGreaterThan(Tensor<T>.FromMatrix(survivalProbs), NumOps.FromDouble(share + 1e-9));
        var times = TrainedEventTimes.AsTensor();
        var median = Tensor<T>.CreateDefault(new[] { n }, TrainedEventTimes[0]);
        if (m > 1)
        {
            var steps = engine.TensorSubtract(
                engine.TensorSlice(times, new[] { 1 }, new[] { m - 1 }),
                engine.TensorSlice(times, new[] { 0 }, new[] { m - 1 }));
            var advance = engine.TensorMatMul(
                engine.TensorSlice(above, new[] { 0, 0 }, new[] { n, m - 1 }),
                steps.Reshape(new[] { m - 1, 1 }));
            median = engine.TensorAdd(median, advance.Reshape(new[] { n }));
        }

        var neverReached = engine.TensorSlice(above, new[] { 0, m - 1 }, new[] { n, 1 }).Reshape(new[] { n });

        if (!NumOps.GreaterThan(engine.TensorSum(neverReached), NumOps.Zero))
        {
            return median.ToVector();
        }

        return engine.TensorWhere(neverReached, Tensor<T>.CreateDefault(new[] { n }, NeverReached(share)), median)
            .ToVector();
    }

    /// <summary>
    /// Returns the exact survival times of a model that has a formula for them, or null to read them off the survival curve.
    /// </summary>
    /// <param name="features">The subjects, in either layout that a prediction accepts.</param>
    /// <param name="share">The part that has not had the event yet: 0.5 for the median.</param>
    private protected virtual Vector<T>? TimeFromFormula(Matrix<T> features, double share) => null;

    /// <summary>
    /// The coefficients of a model that is linear in its covariates, or null for a model that has none.
    /// </summary>
    private protected virtual Vector<T>? LinearCoefficients => null;

    /// <summary>The name of the model for messages, without the generic suffix.</summary>
    private string ModelName => GetType().Name.Split('`')[0];

    /// <summary>
    /// Whether the covariates change the predictions. False for the estimates of one curve for all subjects.
    /// </summary>
    private protected virtual bool UsesCovariates => true;

    /// <summary>
    /// The scores behind <see cref="PredictRisk"/> and <see cref="CalculateConcordanceIndex"/>: higher means an earlier event.
    /// </summary>
    private protected virtual Vector<T> RiskScores(Matrix<T> x) => PredictHazardRatio(x);

    /// <summary>
    /// The time of an event that the survival curve never reaches: infinity.
    /// </summary>
    private protected T NeverReached(double share)
    {
        try
        {
            T infinity = NumOps.FromDouble(double.PositiveInfinity);
            if (NumOps.IsInfinity(infinity))
            {
                return infinity;
            }
        }
        catch (OverflowException)
        {
            // The type can't hold it: the error below says so.
        }

        throw new InvalidOperationException(
            $"A survival curve never comes down to {share}, so its survival time is infinite, and {typeof(T).Name} has no " +
            "infinity. Use a model of double or float, or read the curve with PredictSurvivalProbability.");
    }

    /// <summary>Returns the standard deviation of each column of the training covariates.</summary>
    private static Vector<T> ColumnSpread(Matrix<T> x)
    {
        var engine = AiDotNetEngine.Current;
        var values = Tensor<T>.FromMatrix(x).Cast<double>();
        var means = engine.TensorBroadcastTo(
            engine.ReduceMean(values, new[] { 0 }, keepDims: true), new[] { x.Rows, x.Columns });
        var centered = engine.TensorSubtract(values, means);
        var variance = engine.ReduceMean(engine.TensorMultiply(centered, centered), new[] { 0 }, keepDims: false);
        return engine.TensorSqrt(variance).Cast<T>().ToVector();
    }

    #endregion

    #region Survival-Specific Methods

    /// <summary>
    /// Fits the survival model to time-to-event data.
    /// </summary>
    /// <param name="x">The feature matrix (covariates).</param>
    /// <param name="times">The observed times (event time or censoring time).</param>
    /// <param name="events">Event indicators (1 = event occurred, 0 = censored).</param>
    public virtual void FitSurvival(Matrix<T> x, Vector<T> times, Vector<int> events)
    {
        SurvivalOptions.Validate();
        ValidateSurvivalData(x, times, events);
        NumFeatures = x.Columns;

        FitSurvivalCore(x, times, events);
        _covariateSpread = LinearCoefficients is null ? null : ColumnSpread(x);
        KeepImportanceSample(x, times, events);
        KeepCensoringCurve(times, events);

        // Events that came separately were never in x. A matrix with one column more is then read in the default layout.
        _trainedEventColumn = 0;
        IsFitted = true;
    }

    /// <summary>
    /// Core fitting logic to be implemented by derived classes.
    /// </summary>
    protected abstract void FitSurvivalCore(Matrix<T> x, Vector<T> times, Vector<int> events);

    /// <summary>
    /// Predicts survival probabilities at specified time points.
    /// </summary>
    public abstract Matrix<T> PredictSurvivalProbability(Matrix<T> x, Vector<T> times);

    /// <summary>
    /// Predicts hazard ratios relative to a baseline.
    /// </summary>
    public abstract Vector<T> PredictHazardRatio(Matrix<T> x);

    /// <summary>
    /// Gets the hazard ratio of each subject at one time.
    /// </summary>
    /// <param name="x">The subjects, in either layout that a prediction accepts.</param>
    /// <param name="time">The time, above 0.</param>
    /// <param name="reference">
    /// The covariates of the subject to compare with, without the event column. Null means all covariates are 0, the same
    /// reference as <see cref="PredictHazardRatio"/>.
    /// </param>
    /// <returns>Each subject's hazard at that time divided by the hazard of the reference subject.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The hazard is the rate at which the event happens to those who haven't had it yet. A ratio of 2
    /// means twice the rate of the reference subject at that moment.
    /// </para>
    /// <para>
    /// In <see cref="CoxProportionalHazards{T}"/> and <see cref="WeibullAFT{T}"/> the ratio is the same at every time. In
    /// <see cref="LogNormalAFT{T}"/> it changes with time.
    /// </para>
    /// </remarks>
    /// <exception cref="ArgumentOutOfRangeException"><paramref name="time"/> is not a positive finite number.</exception>
    /// <exception cref="ArgumentException">
    /// <paramref name="reference"/> has another length than the number of covariates, or a value that is not finite.
    /// </exception>
    /// <exception cref="NotSupportedException">
    /// The model has no hazard ratio at a time: <see cref="KaplanMeierEstimator{T}"/> and
    /// <see cref="NelsonAalenEstimator{T}"/> don't use the covariates, and the curves of
    /// <see cref="RandomSurvivalForest{T}"/> are steps.
    /// </exception>
    public Vector<T> PredictHazardRatioAtTime(Matrix<T> x, T time, Vector<T>? reference = null)
    {
        EnsureFitted();

        double at = NumOps.ToDouble(time);
        if (!(at > 0.0) || double.IsInfinity(at))
        {
            throw new ArgumentOutOfRangeException(nameof(time), at, "The time must be a positive finite number.");
        }

        x = ExtractCovariates(x);
        if (reference is null)
        {
            return HazardRatioAtTime(x, null, at);
        }

        if (reference.Length != NumFeatures)
        {
            throw new ArgumentException(
                $"The reference has {reference.Length} values, but the model was fit with {NumFeatures} covariates.",
                nameof(reference));
        }

        if (reference.AsTensor().Cast<double>().ToArray().Any(value => double.IsNaN(value) || double.IsInfinity(value)))
        {
            throw new ArgumentException("Every value of the reference must be a finite number.", nameof(reference));
        }

        // The model is linear in the covariates, so the differences carry the ratio; equal subjects give exactly 1.
        var engine = AiDotNetEngine.Current;
        var row = engine.TensorBroadcastTo(
            reference.AsTensor().Reshape(new[] { 1, NumFeatures }), new[] { x.Rows, NumFeatures });
        return HazardRatioAtTime(engine.TensorSubtract(Tensor<T>.FromMatrix(x), row).ToMatrix(), reference, at);
    }

    /// <summary>Computes <see cref="PredictHazardRatioAtTime"/> for valid arguments; an error for a model without one.</summary>
    /// <param name="differences">The covariates minus those of the reference subject.</param>
    /// <param name="reference">The covariates of the reference subject; null means all 0.</param>
    /// <param name="time">The time.</param>
    private protected virtual Vector<T> HazardRatioAtTime(Matrix<T> differences, Vector<T>? reference, double time)
        => throw new NotSupportedException(UsesCovariates
            ? $"{ModelName} has no formula for the hazard, so it has no hazard ratio at a single time. Compare the " +
              "subjects with PredictSurvivalProbability or PredictCumulativeHazard."
            : $"{ModelName} gives every subject the same curve and doesn't use the covariates, so it has no hazard ratio.");

    /// <summary>
    /// Gets the baseline survival function.
    /// </summary>
    public abstract Vector<T> GetBaselineSurvival(Vector<T> times);

    /// <summary>
    /// Returns the covariates of a matrix given to a prediction, without the event column if it is still there.
    /// </summary>
    /// <param name="input">Either the covariates alone, or a matrix with the columns the model was trained on.</param>
    /// <returns>The covariate columns.</returns>
    /// <remarks>
    /// <see cref="Train(Matrix{T}, Vector{T})"/> takes the events out of x before learning, so the model has
    /// <see cref="NumFeatures"/> features where x had one column more. The two widths tell the layouts apart. The column
    /// dropped is the one the training read, even if <see cref="EventColumn"/> was changed since.
    /// </remarks>
    /// <exception cref="ArgumentException"><paramref name="input"/> has another number of columns.</exception>
    protected Matrix<T> ExtractCovariates(Matrix<T> input)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));

        if (input.Columns == NumFeatures)
        {
            return input;
        }

        if (_trainedEventColumn < 0)
        {
            throw new ArgumentException(
                $"Predict input has {input.Columns} columns but the model was fit with {NumFeatures} covariates. " +
                "It was trained with every event taken to have happened (EventColumn = null), so there is no event " +
                "column to drop.",
                nameof(input));
        }

        if (input.Columns == NumFeatures + 1)
        {
            return WithoutColumn(input, _trainedEventColumn);
        }

        throw new ArgumentException(
            $"Predict input has {input.Columns} columns but the model was fit with {NumFeatures} " +
            $"covariates; expected {NumFeatures} (covariates only) or {NumFeatures + 1} " +
            $"(with the events in column {_trainedEventColumn}, matching Train).",
            nameof(input));
    }

    private static Matrix<T> WithoutColumn(Matrix<T> x, int column)
    {
        var kept = Enumerable.Range(0, x.Columns).Where(c => c != column).ToArray();
        return AiDotNetEngine.Current
            .TensorIndexSelect(Tensor<T>.FromMatrix(x), new Tensor<int>(kept, new[] { kept.Length }), 1)
            .ToMatrix();
    }

    /// <summary>The column of x that holds the events, or null if every event happened.</summary>
    private int? FindEventColumn(int columns)
    {
        SurvivalOptions.Validate();
        if (EventColumnName is not string name)
        {
            if (EventColumn >= columns)
            {
                throw new ArgumentException(
                    $"EventColumn = {EventColumn}, but x has {columns} columns, numbered from 0. Set EventColumn to the " +
                    "column that holds the events, or to null if every event happened.");
            }

            return EventColumn;
        }

        if (FeatureNames is not { } names || names.Length != columns)
        {
            throw new ArgumentException(
                $"EventColumnName = '{name}' is looked up in FeatureNames, which must name all {columns} columns of x, " +
                $"the event column included. It holds {(FeatureNames is null ? "no" : FeatureNames.Length.ToString())} names.");
        }

        var matches = Enumerable.Range(0, columns).Where(c => string.Equals(names[c], name, StringComparison.Ordinal)).ToArray();
        if (matches.Length != 1)
        {
            throw new ArgumentException(
                $"EventColumnName = '{name}' matches {(matches.Length == 0 ? "no column" : $"{matches.Length} columns")} of x. " +
                $"The names in FeatureNames are: {string.Join(", ", names)}.");
        }

        if (SurvivalOptions.EventColumnSpecified && EventColumn != matches[0])
        {
            throw new ArgumentException(
                $"EventColumnName = '{name}' is column {matches[0]}, but EventColumn = {EventColumn}. " +
                "Set only one of them, or make both mean the same column.");
        }

        return matches[0];
    }

    /// <summary>The name of a covariate, whether or not <see cref="FeatureNames"/> also names the event column.</summary>
    private protected string CovariateName(int covariate)
    {
        bool eventColumnNamed = _trainedEventColumn >= 0 && FeatureNames is not null && FeatureNames.Length == NumFeatures + 1;
        int position = eventColumnNamed && covariate >= _trainedEventColumn ? covariate + 1 : covariate;
        return FeatureNames is not null && position < FeatureNames.Length ? FeatureNames[position] : $"Feature_{covariate}";
    }

    /// <summary>
    /// Predicts one number per subject: what <see cref="SurvivalModelOptions.PredictionType"/> asks for, the median
    /// survival time by default.
    /// </summary>
    public abstract Vector<T> Predict(Matrix<T> input);

    /// <summary>Returns what <see cref="SurvivalModelOptions.PredictionType"/> asks for.</summary>
    private protected Vector<T> PredictAsConfigured(Matrix<T> input)
    {
        EnsureFitted();
        SurvivalOptions.Validate();

        if (SurvivalOptions.PredictionType == SurvivalPredictionType.Risk)
        {
            return RiskScores(input);
        }

        if (SurvivalOptions.PredictionTime is double time)
        {
            return PredictSurvivalProbability(input, new Vector<T>(1) { [0] = NumOps.FromDouble(time) }).GetColumn(0);
        }

        return SurvivalTimes(input, SurvivalOptions.PredictionSurvivalShare);
    }

    /// <summary>
    /// Calculates the concordance index (C-index) for model evaluation.
    /// </summary>
    public virtual T CalculateConcordanceIndex(Matrix<T> x, Vector<T> times, Vector<int> events)
    {
        EnsureFitted();

        var (comparable, concordant) = CountConcordantPairs(x, times, events);
        return NumOps.FromDouble(comparable == 0 ? 0.5 : concordant / comparable);
    }

    private (double Comparable, double Concordant) CountConcordantPairs(Matrix<T> x, Vector<T> times, Vector<int> events)
    {
        var riskScores = RiskScores(x);
        var engine = AiDotNetEngine.Current;
        int n = x.Rows;

        // Any nonzero event indicator anchors comparable pairs, preserving the scalar implementation.
        var hadEvent = engine.TensorGreaterThan(
            engine.TensorAbs(engine.TensorSlice(events.AsTensor().Cast<double>(), new[] { 0 }, new[] { n })), 0.0);
        var timesTensor = engine.TensorSlice(times.AsTensor().Cast<double>(), new[] { 0 }, new[] { n });
        return CountPairs(
            hadEvent, hadEvent, timesTensor, riskScores.AsTensor().Cast<double>());
    }

    /// <summary>The comparable and the concordant pairs of Harrell's concordance index, for risks already computed.</summary>
    private protected static (double Comparable, double Concordant) CountPairs(
        Tensor<double> times, Tensor<double> hadEvent, Tensor<double> risks) => CountPairs(hadEvent, hadEvent, times, risks);

    /// <summary>
    /// Scores rows as they are passed to <see cref="Train"/>: with the event column, if the model was trained with one.
    /// </summary>
    internal SurvivalStats Score(Matrix<T> x, Vector<T> times)
    {
        if (!IsFitted)
        {
            return new SurvivalStats("The model has not been trained.");
        }

        if (x.Rows == 0 || x.Rows != times.Length || EventsOf(x, times) is not Vector<int> events)
        {
            return new SurvivalStats(
                "It is not known which of these rows had the event: they have no event column with 0 and 1 in it, and they are " +
                "not the rows the model was trained on.");
        }

        var covariates = ExtractCovariates(x);
        return new SurvivalStats(metric => metric switch
        {
            MetricType.ConcordanceIndex => ConcordanceOf(covariates, times, events),
            MetricType.IntegratedBrierScore => NumOps.ToDouble(CalculateIntegratedBrierScore(covariates, times, events)),
            MetricType.UnoConcordanceIndex => NumOps.ToDouble(CalculateUnoConcordanceIndex(covariates, times, events)),
            _ => NumOps.ToDouble(CalculateTimeDependentAUC(covariates, times, events)),
        });
    }

    private double ConcordanceOf(Matrix<T> x, Vector<T> times, Vector<int> events)
    {
        var (comparable, concordant) = CountConcordantPairs(x, times, events);
        return comparable > 0.0
            ? concordant / comparable
            : throw new InvalidOperationException(
                "No two rows can be compared: that needs a row with the event, and another one followed for longer.");
    }

    /// <summary>
    /// The events of rows as they are passed to <see cref="Train"/>, or null when they are not known.
    /// </summary>
    private Vector<int>? EventsOf(Matrix<T> x, Vector<T> times)
    {
        if (x.Columns == NumFeatures + 1 && _trainedEventColumn >= 0)
        {
            double[] column = AiDotNetEngine.Current
                .TensorSlice(Tensor<T>.FromMatrix(x), new[] { 0, _trainedEventColumn }, new[] { x.Rows, 1 })
                .Cast<double>().ToArray();
            return column.All(value => value is 0.0 or 1.0) ? new Vector<int>(column.Select(value => (int)value).ToArray()) : null;
        }

        if (x.Columns != NumFeatures)
        {
            return null;
        }

        if (_trainedEventColumn < 0)
        {
            return new Vector<int>(Enumerable.Repeat(1, x.Rows).ToArray());
        }

        return _suppliedRows.Times is Vector<T> trained && _suppliedRows.Events is Vector<int> events
            && trained.Length == times.Length && trained.ToArray().SequenceEqual(times.ToArray())
            ? events
            : null;
    }

    /// <summary>
    /// Calculates Uno's concordance index: how often the subject with the higher risk has the event first, weighted so that
    /// the result doesn't depend on how many subjects were censored. Higher is better; 0.5 is chance.
    /// </summary>
    /// <param name="x">The subjects, in either layout that a prediction accepts.</param>
    /// <param name="times">Their observed times.</param>
    /// <param name="events">Their events: 0 for censored, anything else for an event.</param>
    /// <param name="truncationTime">
    /// Only events before this time count. Null takes <see cref="SurvivalModelOptions.ScoringTruncationTime"/>. If that is
    /// null too, every event counts, except that events beyond the training data are cut off at the last training time.
    /// </param>
    /// <returns>The index, from 0 to 1.</returns>
    /// <remarks>
    /// <para>
    /// The same as <c>concordance_index_ipcw</c> of scikit-survival (Uno et al., 2011), with the training data of this model
    /// for the weights: every pair counts by the inverse squared probability of not being censored by the earlier event.
    /// Two differences: without a truncation time, scikit-survival throws if an event has no weight, while this leaves the
    /// event out; and risks count as equal within 1e-10 here and 1e-8 there.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> With heavy censoring, <see cref="CalculateConcordanceIndex"/> mostly sees early events. This
    /// index makes up for that.
    /// </para>
    /// </remarks>
    /// <exception cref="ArgumentException">
    /// The lengths differ, or the truncation time is not positive or allows events that the training data give no weight for.
    /// </exception>
    /// <exception cref="InvalidOperationException">
    /// The model is not fitted, it was loaded from a file of an earlier version, or no two rows can be compared.
    /// </exception>
    public T CalculateUnoConcordanceIndex(
        Matrix<T> x, Vector<T> times, Vector<int> events, double? truncationTime = null)
    {
        CheckScoredRows(x, times, events);
        double? limit = truncationTime ?? SurvivalOptions.ScoringTruncationTime;
        if (limit is double given && !(given > 0.0 && given <= double.MaxValue))
        {
            throw new ArgumentOutOfRangeException(nameof(truncationTime), given, "The truncation time must be positive and finite.");
        }

        var engine = AiDotNetEngine.Current;
        var rowTimes = times.AsTensor().Cast<double>();
        var hadEvent = HadEvent(events);
        var counted = limit is double end ? engine.TensorMultiply(hadEvent, engine.TensorLessThan(rowTimes, end)) : hadEvent;

        // Beyond the training data the chance of being censored is unknown.
        var known = engine.TensorSubtract(engine.TensorOnesLike(rowTimes),
            engine.TensorGreaterThan(rowTimes, NumOps.ToDouble(_lastTrainingTime)));
        var weights = engine.TensorMultiply(engine.TensorMultiply(counted, known), CensoringWeights(times));
        if (limit is not null
            && engine.TensorSum(engine.TensorGreaterThan(weights, 0.0)) < engine.TensorSum(counted))
        {
            throw new ArgumentException(
                $"The truncation time {limit} is too late: an event before it lies where the training data, which end at " +
                $"{_lastTrainingTime}, leave no uncensored subject to weight it by. Choose an earlier time.",
                nameof(truncationTime));
        }

        var (comparable, concordant) = CountPairs(
            engine.TensorMultiply(weights, weights), hadEvent, rowTimes, RiskScores(x).AsTensor().Cast<double>());
        if (comparable == 0)
        {
            throw new InvalidOperationException(
                "No two rows can be compared: that needs an event with a weight, and a subject followed for longer.");
        }

        return NumOps.FromDouble(concordant / comparable);
    }

    /// <summary>
    /// Calculates the time-dependent AUC: at each time, how often a subject that has had the event has a higher risk than one
    /// that hasn't. Higher is better; 0.5 is chance.
    /// </summary>
    /// <param name="x">The subjects, in either layout that a prediction accepts.</param>
    /// <param name="times">Their observed times.</param>
    /// <param name="events">Their events: 0 for censored, anything else for an event.</param>
    /// <param name="evaluationTimes">
    /// The times to look at, not before the first of <paramref name="times"/> and before the last. Pass one time to get its
    /// AUC. Null takes <see cref="SurvivalModelOptions.ScoringTimes"/>, or the event times of the training data in that range
    /// if that is null too.
    /// </param>
    /// <returns>The mean of the AUC over the times, weighted by how many events happen up to each time.</returns>
    /// <remarks>
    /// <para>
    /// The same as the mean AUC of <c>cumulative_dynamic_auc</c> in scikit-survival, with the training data of this model for
    /// the censoring weights. The risk at each time is the predicted probability of having had the event by then. A time
    /// before the first event of the scored rows doesn't count, where scikit-survival returns NaN.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> Use it to see how well the model tells apart who has the event by a certain time, for example
    /// within one year.
    /// </para>
    /// </remarks>
    /// <exception cref="ArgumentException">The lengths differ, or the evaluation times are out of range.</exception>
    /// <exception cref="InvalidOperationException">
    /// The model is not fitted, it was loaded from a file of an earlier version, or no event of these rows has happened by
    /// the evaluation times.
    /// </exception>
    public T CalculateTimeDependentAUC(
        Matrix<T> x, Vector<T> times, Vector<int> events, Vector<T>? evaluationTimes = null)
    {
        CheckScoredRows(x, times, events);
        var engine = AiDotNetEngine.Current;
        var grid = ScoringGrid(times, evaluationTimes, 1);
        double[] gridTimes = grid.AsTensor().Cast<double>().ToArray();
        double[] rowTimes = times.AsTensor().Cast<double>().ToArray();
        double[] weights = engine.TensorMultiply(HadEvent(events), CensoringWeights(times)).ToArray();

        // The share of the scored rows without the event at each time: the mean gives a time the events since the last one.
        var happened = HadEvent(events).Cast<int>().ToVector();
        var steps = GetUniqueEventTimes(times, happened);
        double[] eventFree = Enumerable.Repeat(1.0, gridTimes.Length).ToArray();
        if (steps.Length > 0)
        {
            var (atRisk, deaths) = CountAtRiskAndEvents(times, happened, steps);
            eventFree = EvaluateStepFunction(grid, steps, ProductLimit(atRisk, deaths), NumOps.One).Cast<double>().ToArray();
        }

        int n = x.Rows;
        int blockSize = Math.Max(1, (1 << 22) / n);
        double total = 0.0;
        double totalWeight = 0.0;
        double before = 1.0;
        for (int start = 0; start < gridTimes.Length; start += blockSize)
        {
            int length = Math.Min(blockSize, gridTimes.Length - start);
            var blockTimes = engine.TensorSlice(grid.AsTensor(), new[] { start }, new[] { length }).ToVector();
            double[] survival = Tensor<T>.FromMatrix(PredictSurvivalProbability(x, blockTimes)).Cast<double>().ToArray();
            for (int k = 0; k < length; k++)
            {
                double share = eventFree[start + k];
                double weight = gridTimes.Length == 1 ? 1.0 : before - share;
                before = share;
                if (weight > 0.0 && AucAt(survival, k, length, rowTimes, weights, gridTimes[start + k]) is double auc)
                {
                    total += weight * auc;
                    totalWeight += weight;
                }
            }
        }

        if (totalWeight == 0.0)
        {
            throw new InvalidOperationException(
                "No event of these rows has happened by the evaluation times, so there is nothing to tell apart. Score more " +
                "rows, or pass later evaluationTimes.");
        }

        return NumOps.FromDouble(total / totalWeight);
    }

    /// <summary>The AUC at one time from the survival probabilities in one column, or null if no event has a weight.</summary>
    private static double? AucAt(
        double[] survival, int column, int columns, double[] times, double[] weights, double time)
    {
        // Lowest survival probability, so highest risk, first.
        var probabilities = new double[times.Length];
        var rows = new int[times.Length];
        for (int i = 0; i < rows.Length; i++)
        {
            probabilities[i] = survival[(i * columns) + column];
            rows[i] = i;
        }

        Array.Sort(probabilities, rows);
        double cases = 0.0;
        double controls = 0.0;
        double concordant = 0.0;
        int position = 0;
        while (position < rows.Length)
        {
            double tiedCases = 0.0;
            double tiedControls = 0.0;
            do
            {
                int row = rows[position];
                if (times[row] > time) tiedControls++;
                else tiedCases += weights[row];
                position++;
            }
            while (position < rows.Length && probabilities[position] - probabilities[position - 1] < 1e-10);

            concordant += tiedControls * (cases + (0.5 * tiedCases));
            cases += tiedCases;
            controls += tiedControls;
        }

        return cases > 0.0 && controls > 0.0 ? concordant / (cases * controls) : null;
    }

    private void CheckScoredRows(Matrix<T> x, Vector<T> times, Vector<int> events)
    {
        EnsureFitted();
        if (x is null) throw new ArgumentNullException(nameof(x));
        if (times is null) throw new ArgumentNullException(nameof(times));
        if (events is null) throw new ArgumentNullException(nameof(events));
        if (x.Rows == 0 || times.Length != x.Rows || events.Length != x.Rows)
        {
            throw new ArgumentException(
                $"One time and one event per row are needed: {x.Rows} rows, {times.Length} times and {events.Length} events.",
                nameof(times));
        }
    }

    private static Tensor<double> HadEvent(Vector<int> events)
    {
        var engine = AiDotNetEngine.Current;
        return engine.TensorGreaterThan(engine.TensorAbs(events.AsTensor().Cast<double>()), 0.0);
    }

    /// <summary>The Kaplan-Meier curve: the product of the shares that remain at each step.</summary>
    private static Vector<T> ProductLimit(Tensor<double> atRisk, Tensor<double> happened)
    {
        var engine = AiDotNetEngine.Current;
        var kept = engine.TensorDivide(engine.TensorSubtract(atRisk, happened), atRisk);
        return engine.TensorCumProd(kept, 0).Cast<T>().ToVector();
    }

    /// <summary>
    /// Adds up the weights of the comparable pairs and of the concordant ones.
    /// </summary>
    /// <param name="weights">What a pair counts for when this row has the earlier event; 0 leaves the row out.</param>
    /// <param name="hadEvent">1 for an event, 0 for a censored row.</param>
    /// <param name="timesTensor">The observed times.</param>
    /// <param name="riskTensor">The risks: higher means an earlier event.</param>
    private static (double Comparable, double Concordant) CountPairs(
        Tensor<double> weights, Tensor<double> hadEvent, Tensor<double> timesTensor, Tensor<double> riskTensor)
    {
        var engine = AiDotNetEngine.Current;
        int n = timesTensor.Length;

        // Rows are processed in blocks so the pairwise tensors stay at [blockSize, n] (about 4M entries)
        // instead of [n, n].
        int blockSize = Math.Max(1, (1 << 22) / Math.Max(1, n));
        var blocks = new List<(double Comparable, double Concordant)>();
        for (int start = 0; start < n; start += blockSize)
        {
            blocks.Add(ConcordanceBlock(weights, hadEvent, timesTensor, riskTensor, start, Math.Min(blockSize, n - start)));
        }

        return (engine.Sum(new Vector<double>(blocks.Select(block => block.Comparable))),
            engine.Sum(new Vector<double>(blocks.Select(block => block.Concordant))));
    }

    /// <summary>
    /// Calculates the integrated Brier score: the mean squared error of the predicted survival probabilities, weighted for
    /// censoring and averaged over time. Lower is better.
    /// </summary>
    /// <param name="x">The subjects, in either layout that a prediction accepts.</param>
    /// <param name="times">Their observed times.</param>
    /// <param name="events">Their events: 0 for censored, anything else for an event.</param>
    /// <param name="evaluationTimes">
    /// The times to compare the probabilities at. At least two, not before the first of <paramref name="times"/> and before
    /// the last. Null takes <see cref="SurvivalModelOptions.ScoringTimes"/>, or the event times of the training data in that
    /// range if that is null too.
    /// </param>
    /// <returns>The score, 0 for perfect predictions. Always predicting 0.5 gives about 0.25.</returns>
    /// <remarks>
    /// <para>
    /// The same as <c>integrated_brier_score</c> of scikit-survival, with the training data of this model for the weights:
    /// each row counts by the inverse of the probability of not being censored by then (Graf et al., 1999), estimated by
    /// Kaplan-Meier. A row whose probability is 0 doesn't count.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> The concordance index only looks at the order of the subjects. This score also punishes
    /// probabilities that are too high or too low.
    /// </para>
    /// </remarks>
    /// <exception cref="ArgumentException">The lengths differ, or the evaluation times are too few or out of range.</exception>
    /// <exception cref="InvalidOperationException">
    /// The model is not fitted, it was loaded from a file of an earlier version, or fewer than two training event times lie
    /// in the range of <paramref name="times"/>.
    /// </exception>
    public T CalculateIntegratedBrierScore(
        Matrix<T> x, Vector<T> times, Vector<int> events, Vector<T>? evaluationTimes = null)
    {
        CheckScoredRows(x, times, events);
        var engine = AiDotNetEngine.Current;
        var grid = ScoringGrid(times, evaluationTimes, 2);
        int n = x.Rows;
        var rowTimes = times.AsTensor().Cast<double>().Reshape(n, 1);
        var caseWeights = engine.TensorMultiply(HadEvent(events), CensoringWeights(times)).Reshape(n, 1);
        var controlWeights = CensoringWeights(grid);

        // Times are processed in blocks so that the tensors stay at about 4M entries.
        int blockSize = Math.Max(1, (1 << 22) / n);
        var scores = new List<Tensor<double>>();
        for (int start = 0; start < grid.Length; start += blockSize)
        {
            int length = Math.Min(blockSize, grid.Length - start);
            var block = new[] { n, length };
            var blockTimes = engine.TensorSlice(grid.AsTensor(), new[] { start }, new[] { length });
            var survival = Tensor<T>.FromMatrix(PredictSurvivalProbability(x, blockTimes.ToVector())).Cast<double>();
            var happened = engine.TensorLessEqual(
                engine.TensorBroadcastTo(rowTimes, block),
                engine.TensorBroadcastTo(blockTimes.Cast<double>().Reshape(1, length), block));
            var ones = engine.TensorOnesLike(happened);
            var missed = engine.TensorSubtract(ones, survival);

            // The event has happened: the probability should be 0. It hasn't yet: it should be 1. Censored before: unknown.
            var cases = engine.TensorMultiply(engine.TensorMultiply(survival, survival),
                engine.TensorMultiply(happened, engine.TensorBroadcastTo(caseWeights, block)));
            var controls = engine.TensorMultiply(engine.TensorMultiply(missed, missed),
                engine.TensorMultiply(engine.TensorSubtract(ones, happened), engine.TensorBroadcastTo(
                    engine.TensorSlice(controlWeights, new[] { start }, new[] { length }).Reshape(1, length), block)));
            scores.Add(engine.TensorDivideScalar(
                engine.ReduceSum(engine.TensorAdd(cases, controls), new[] { 0 }, keepDims: false), (double)n));
        }

        return NumOps.FromDouble(MeanOverTime(engine.TensorConcatenate(scores.ToArray(), 0), grid.AsTensor().Cast<double>()));
    }

    /// <summary>The mean of a curve over time, by the trapezoidal rule.</summary>
    private static double MeanOverTime(Tensor<double> values, Tensor<double> times)
    {
        var engine = AiDotNetEngine.Current;
        int steps = times.Length - 1;
        var first = new[] { 0 };
        var second = new[] { 1 };
        var length = new[] { steps };
        var widths = engine.TensorSubtract(engine.TensorSlice(times, second, length), engine.TensorSlice(times, first, length));
        var heights = engine.TensorAdd(engine.TensorSlice(values, second, length), engine.TensorSlice(values, first, length));
        return engine.TensorSum(engine.TensorMultiply(widths, heights)) / (2.0 * engine.TensorSum(widths));
    }

    /// <summary>The sorted times a score is calculated at, inside the follow-up of the scored rows and of the training data.</summary>
    private Vector<T> ScoringGrid(Vector<T> times, Vector<T>? evaluationTimes, int needed)
    {
        var engine = AiDotNetEngine.Current;
        double first = NumOps.ToDouble(engine.TensorMinValue(times.AsTensor()));
        double last = NumOps.ToDouble(engine.TensorMaxValue(times.AsTensor()));
        double[]? chosen = evaluationTimes is null
            ? SurvivalOptions.ScoringTimes
            : evaluationTimes.AsTensor().Cast<double>().ToArray();
        if (chosen is null)
        {
            var trained = TrainedEventTimes ?? throw new InvalidOperationException("Model has no event times stored.");
            double[] inside = trained.AsTensor().Cast<double>().ToArray().Where(time => time >= first && time < last).ToArray();
            if (inside.Length < needed)
            {
                throw new InvalidOperationException(
                    $"This score needs {needed} or more event times of the training data in the follow-up of these rows, and " +
                    $"there are {inside.Length}. Score more rows, or pass evaluationTimes.");
            }

            return new Tensor<double>(inside, new[] { inside.Length }).Cast<T>().ToVector();
        }

        double[] grid = chosen.Distinct().OrderBy(time => time).ToArray();
        if (grid.Length < needed)
        {
            throw new ArgumentException(
                $"This score needs {needed} or more different evaluation times, and there are {grid.Length}.",
                nameof(evaluationTimes));
        }

        double final = grid[grid.Length - 1];
        if (!(grid[0] >= first && final < last && final <= NumOps.ToDouble(_lastTrainingTime)))
        {
            throw new ArgumentException(
                $"The evaluation times must lie in the follow-up of the scored rows, from {first} up to but not including " +
                $"{last}, and not after the last training time, {_lastTrainingTime}.", nameof(evaluationTimes));
        }

        return new Tensor<double>(grid, new[] { grid.Length }).Cast<T>().ToVector();
    }

    /// <summary>
    /// Keeps the Kaplan-Meier estimate of not being censored: the weights of the scores for censored data.
    /// </summary>
    private void KeepCensoringCurve(Vector<T> times, Vector<int> events)
    {
        // At equal times events come before censorings, as in scikit-survival, so those events are no longer at risk.
        var engine = AiDotNetEngine.Current;
        _lastTrainingTime = engine.TensorMaxValue(times.AsTensor());
        var censorings = engine.TensorEquals(events.AsTensor().Cast<double>(), 0.0).Cast<int>().ToVector();
        var steps = GetUniqueEventTimes(times, censorings);
        _censoringTimes = steps;
        if (steps.Length == 0)
        {
            _censoringSurvival = new Vector<T>(0);
            return;
        }

        var (atRisk, censored) = CountAtRiskAndEvents(times, censorings, steps);
        var (_, happened) = CountAtRiskAndEvents(times, events, steps);
        _censoringSurvival = ProductLimit(engine.TensorSubtract(atRisk, happened), censored);
    }

    /// <summary>The inverse of the probability of not being censored by each time, or 0 where that probability is 0.</summary>
    private Tensor<double> CensoringWeights(Vector<T> times)
    {
        if (_censoringTimes is not Vector<T> steps || _censoringSurvival is not Vector<T> survival)
        {
            throw new InvalidOperationException(
                "This score needs the censoring of the training data, which files of earlier versions don't hold. " +
                "Fit the model again to get it.");
        }

        var engine = AiDotNetEngine.Current;
        var probability = EvaluateStepFunction(times, steps, survival, NumOps.One).Cast<double>();
        var usable = engine.TensorGreaterThan(probability, 0.0);
        var divisor = engine.TensorWhere(usable, probability, engine.TensorOnesLike(probability));
        return engine.TensorDivide(usable, divisor);
    }

    /// <summary>
    /// Comparable and concordant pair counts for anchor rows [start, start + length): pair (i, j) is
    /// comparable when subject i had the event and either t_i &lt; t_j, or t_i = t_j with subject j censored;
    /// it scores 1 when r_i &gt; r_j and
    /// otherwise 1/2 when |r_i - r_j| &lt; 1e-10 (Harrell's C-index).
    /// </summary>
    private static (double Comparable, double Concordant) ConcordanceBlock(
        Tensor<double> weights, Tensor<double> hadEvent, Tensor<double> times, Tensor<double> risk, int start, int length)
    {
        var engine = AiDotNetEngine.Current;
        int n = times.Length;
        var block = new[] { length, n };
        var anchorColumn = new[] { length, 1 };
        var otherRow = new[] { 1, n };

        var anchorWeight = engine.TensorSlice(weights, new[] { start }, new[] { length }).Reshape(anchorColumn);
        var anchorTimes = engine.TensorSlice(times, new[] { start }, new[] { length }).Reshape(anchorColumn);
        var anchorTimeGrid = engine.TensorBroadcastTo(anchorTimes, block);
        var otherTimeGrid = engine.TensorBroadcastTo(times.Reshape(otherRow), block);
        var earlier = engine.TensorLessThan(anchorTimeGrid, otherTimeGrid);

        // A subject censored at the anchor's event time is known to have outlived that event, so the pair is
        // comparable as well (Harrell; lifelines concordance_index, scikit-survival). Two events at the same
        // time stay excluded.
        var sameTime = engine.TensorEquals(anchorTimeGrid, otherTimeGrid);
        var otherCensored = engine.TensorBroadcastTo(
            engine.TensorSubtract(engine.TensorOnesLike(hadEvent), hadEvent).Reshape(otherRow), block);
        var tiedWithCensored = engine.TensorMultiply(sameTime, otherCensored);
        var comparablePairs = engine.TensorMultiply(
            engine.TensorBroadcastTo(anchorWeight, block), engine.TensorAdd(earlier, tiedWithCensored));

        var anchorRisk = engine.TensorSlice(risk, new[] { start }, new[] { length }).Reshape(anchorColumn);
        var riskDiff = engine.TensorSubtract(
            engine.TensorBroadcastTo(anchorRisk, block),
            engine.TensorBroadcastTo(risk.Reshape(otherRow), block));
        var higher = engine.TensorGreaterThan(riskDiff, 0.0);
        var tied = engine.TensorLessThan(engine.TensorAbs(riskDiff), 1e-10);
        var credit = engine.TensorAdd(higher,
            engine.TensorMultiplyScalar(engine.TensorSubtract(tied, engine.TensorMultiply(tied, higher)), 0.5));

        return (engine.TensorSum(comparablePairs), engine.TensorSum(engine.TensorMultiply(comparablePairs, credit)));
    }

    /// <summary>
    /// Event indicators handed over by the builder's three-argument Build, consumed by the next
    /// <see cref="Train(Matrix{T}, Vector{T})"/> and cleared, so a reused model cannot pick up a stale set.
    /// </summary>
    private Vector<int>? _suppliedEvents;

    /// <summary>
    /// Hands the next <see cref="Train(Matrix{T}, Vector{T})"/> its event indicators, so X can stay the
    /// covariate matrix. Internal because it is the builder's way of passing a third input through a
    /// two-argument contract, not a step a caller should have to know about.
    /// </summary>
    /// <param name="events">1 where the event was observed, 0 where the subject was censored.</param>
    internal void SupplyEvents(Vector<int>? events) => _suppliedEvents = events;

    /// <summary>
    /// Whether indicators are waiting to be consumed, which the build pipeline reads to decide that this
    /// model must see every row in the order it was given.
    /// </summary>
    internal bool HasSuppliedEvents => _suppliedEvents is not null;

    /// <summary>
    /// Trains the model on a matrix that holds the events in one of its columns.
    /// </summary>
    /// <param name="x">
    /// The covariates and one column that says whether the event was observed (1) or the subject was censored (0).
    /// That column is the first unless <see cref="EventColumn"/> or <see cref="EventColumnName"/> says otherwise. With
    /// <see cref="EventColumn"/> set to null, every column is a covariate and every event happened.
    /// </param>
    /// <param name="y">The observed time for each subject: time to event, or time to censoring.</param>
    /// <remarks>
    /// <para>
    /// Survival data is a time, whether the event happened, and the covariates, but <c>IFullModel</c> has a single
    /// <c>Train(x, y)</c>. Counting censored subjects as though they had the event biases every estimate downward, so
    /// the model doesn't assume it: say so with <see cref="EventColumn"/> if it is true of your data.
    /// </para>
    /// <para>
    /// A 0/1 covariate in the event column looks like valid events and can't be detected.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> Say you follow 100 patients for a year. Some have the event you are measuring; others are
    /// still fine when the year ends, or stop being followed. For that second group you only know that the event had
    /// not happened yet. That is "censored", and the event column is where you say which is which.
    /// </para>
    /// </remarks>
    /// <exception cref="ArgumentException">
    /// The rows of x don't match <paramref name="y"/>, the event column can't be found, it holds something other than 0
    /// and 1, or no covariate is left beside it.
    /// </exception>
    public virtual void Train(Matrix<T> x, Vector<T> y)
    {
        if (x is null) throw new ArgumentNullException(nameof(x));
        if (y is null) throw new ArgumentNullException(nameof(y));

        // Supplied by AiModelBuilder.Build(features, times, events), which has the three signals as
        // three arguments and no reason to fold one into the other two. Taking that path keeps X the
        // covariate matrix, which matters after training as much as during it: prediction takes
        // covariates, and whether the event occurred is the thing being predicted, so a design matrix
        // is not something a caller can produce at predict time.
        var supplied = System.Threading.Interlocked.Exchange(ref _suppliedEvents, null);
        _suppliedRows.Times = null;
        _suppliedRows.Events = null;
        if (supplied is not null && supplied.Length == y.Length && x.Rows == y.Length)
        {
            FitSurvival(x, y, supplied);
            _suppliedRows.Times = y;
            _suppliedRows.Events = supplied;
            return;
        }

        if (x.Rows != y.Length)
        {
            throw new ArgumentException(
                $"Sample count mismatch: X has {x.Rows} rows but Y has {y.Length} times.",
                nameof(y));
        }

        if (FindEventColumn(x.Columns) is not int eventColumn)
        {
            FitSurvival(x, y, new Vector<int>(Enumerable.Repeat(1, y.Length).ToArray()));
            _trainedEventColumn = -1;
            return;
        }

        if (x.Columns < 2)
        {
            throw new ArgumentException(
                "Survival models require at least 2 columns in X: one is the event indicator (1 = the event was observed, " +
                "0 = the subject was censored) and the others are the covariates. If every event happened, set EventColumn " +
                "to null. Y is the observed time for each subject.",
                nameof(x));
        }

        var engine = AiDotNetEngine.Current;
        var indicators = engine.TensorSlice(Tensor<T>.FromMatrix(x), new[] { 0, eventColumn }, new[] { x.Rows, 1 })
            .Reshape(new[] { x.Rows });

        // Read strictly rather than rounded: a covariate in this column would otherwise be read as censoring and
        // silently change the answer.
        var valid = engine.TensorAdd(
            engine.TensorEquals(indicators, NumOps.Zero),
            engine.TensorEquals(indicators, NumOps.One));
        int firstInvalid = valid.ToVector().IndexOf(NumOps.Zero);
        if (firstInvalid >= 0)
        {
            string setting = EventColumnName is null ? $"EventColumn = {eventColumn}" : $"EventColumnName = '{EventColumnName}'";
            throw new ArgumentException(
                $"Column {eventColumn} of x is read as the event indicator ({setting}) and must hold 0 or 1; found " +
                $"{indicators.GetFlatIndexValue(firstInvalid)} at row {firstInvalid}. Set EventColumn to the column that " +
                "holds the events, or to null if every event happened.",
                nameof(x));
        }

        FitSurvival(WithoutColumn(x, eventColumn), y, indicators.Cast<int>().ToVector());
        _trainedEventColumn = eventColumn;
    }

    #endregion

    #region Validation

    /// <summary>
    /// Validates survival data inputs.
    /// </summary>
    protected void ValidateSurvivalData(Matrix<T> x, Vector<T> times, Vector<int> events)
    {
        if (x.Rows != times.Length)
        {
            throw new ArgumentException(
                $"Number of samples in X ({x.Rows}) must match number of times ({times.Length}).");
        }

        if (x.Rows != events.Length)
        {
            throw new ArgumentException(
                $"Number of samples in X ({x.Rows}) must match number of events ({events.Length}).");
        }

        int firstNonPositive = AiDotNetEngine.Current
            .TensorGreaterThan(times.AsTensor(), NumOps.Zero)
            .ToVector()
            .IndexOf(NumOps.Zero);
        if (firstNonPositive >= 0)
        {
            throw new ArgumentException(
                $"All times must be positive. Found non-positive time at index {firstNonPositive}.");
        }

        var eventValues = events.ToArray();
        int firstInvalid = Array.FindIndex(eventValues, e => e != 0 && e != 1);
        if (firstInvalid >= 0)
        {
            throw new ArgumentException(
                $"Event indicators must be 0 or 1. Found {eventValues[firstInvalid]} at index {firstInvalid}.");
        }
    }

    /// <summary>
    /// Ensures the model has been fitted before prediction.
    /// </summary>
    protected void EnsureFitted()
    {
        if (!IsFitted)
        {
            throw new InvalidOperationException(
                "Model must be fitted before making predictions. Call FitSurvival first.");
        }
    }

    /// <summary>
    /// Gets unique sorted event times from the data.
    /// </summary>
    protected Vector<T> GetUniqueEventTimes(Vector<T> times, Vector<int> events)
    {
        var eventFlags = events.ToArray();
        var eventTimes = times.GetElements(Enumerable.Range(0, eventFlags.Length).Where(i => eventFlags[i] == 1));
        if (eventTimes.Length == 0)
        {
            return new Vector<T>(0);
        }

        return AiDotNetEngine.Current.TensorUnique(eventTimes.AsTensor(), sorted: true).ToVector();
    }

    /// <summary>
    /// Computes intercept + X beta for every row of the design matrix.
    /// </summary>
    /// <param name="design">The [n, p] covariate matrix.</param>
    /// <param name="coefficients">The p coefficients.</param>
    /// <param name="intercept">The intercept added to every row.</param>
    /// <returns>The n linear predictors.</returns>
    private protected Tensor<T> LinearPredictor(Tensor<T> design, Vector<T> coefficients, T intercept)
    {
        var engine = AiDotNetEngine.Current;
        int n = design.Shape[0];
        var product = engine.TensorMatMul(design, coefficients.AsTensor().Reshape(new[] { coefficients.Length, 1 }))
            .Reshape(new[] { n });

        return engine.TensorAddScalar(product, intercept);
    }

    /// <summary>
    /// Groups the observed times by exact value: the sorted unique times and, per subject, the index of
    /// its time among them.
    /// </summary>
    private static (Tensor<T> Unique, Tensor<int> Group) GroupTimes(Vector<T> times)
    {
        var engine = AiDotNetEngine.Current;
        var unique = engine.TensorUnique(times.AsTensor(), sorted: true);
        return (unique, engine.TensorSearchSorted(unique, times.AsTensor()));
    }

    /// <summary>
    /// Sums the rows of <paramref name="weights"/> per time group, with one zero row appended for query
    /// positions past the last group.
    /// </summary>
    private static Tensor<T> GroupedSumsWithZeroRow(Tensor<T> weights, Tensor<int> group, int groupCount, bool suffix)
    {
        var engine = AiDotNetEngine.Current;
        var shape = weights.Shape.ToArray();
        shape[0] = groupCount;
        var grouped = engine.TensorIndexAdd(new Tensor<T>(shape), 0, group, weights);
        if (suffix)
        {
            // Σ over every group at or after this one (reverse cumulative sum).
            grouped = engine.TensorFlip(engine.TensorCumSum(engine.TensorFlip(grouped, new[] { 0 }), 0), new[] { 0 });
        }

        shape[0] = 1;
        return engine.TensorConcatenate(new[] { grouped, new Tensor<T>(shape) }, 0);
    }

    /// <summary>
    /// For each query time t, sums the rows of <paramref name="weights"/> over the subjects still at risk
    /// (observed time &gt;= t).
    /// </summary>
    /// <remarks>
    /// One sort and a reverse cumulative sum over the time groups: O(n log n) time and O(n) memory, rather
    /// than a dense [queries, subjects] comparison grid.
    /// </remarks>
    /// <param name="times">The observed times.</param>
    /// <param name="weights">One row per subject ([n] or [n, p]).</param>
    /// <param name="queryTimes">The times to form risk sets at.</param>
    /// <returns>One row of at-risk sums per query time.</returns>
    private protected Tensor<T> AtRiskSums(Vector<T> times, Tensor<T> weights, Vector<T> queryTimes)
    {
        var engine = AiDotNetEngine.Current;
        var (unique, group) = GroupTimes(times);
        var suffixSums = GroupedSumsWithZeroRow(weights, group, unique.Length, suffix: true);

        // First unique time >= t; past the last time the appended zero row is selected.
        var position = engine.TensorSearchSorted(unique, queryTimes.AsTensor());
        return engine.TensorIndexSelect(suffixSums, position, 0);
    }

    /// <summary>
    /// Counts, for each sorted event time, the subjects at risk (observed time &gt;= event time) and
    /// the events observed at exactly that time.
    /// </summary>
    /// <param name="times">The observed times.</param>
    /// <param name="events">Event indicators (1 = event occurred, 0 = censored).</param>
    /// <param name="eventTimes">The sorted unique event times.</param>
    /// <returns>The at-risk counts and event counts, one per event time.</returns>
    private protected (Tensor<double> AtRisk, Tensor<double> Events) CountAtRiskAndEvents(
        Vector<T> times, Vector<int> events, Vector<T> eventTimes)
    {
        var engine = AiDotNetEngine.Current;
        var (unique, group) = GroupTimes(times);
        var position = engine.TensorSearchSorted(unique, eventTimes.AsTensor());
        var suffixCounts = SurvivalModelBase<double>.GroupedSumsWithZeroRow(
            Tensor<double>.CreateDefault(new[] { times.Length }, 1.0), group, unique.Length, suffix: true);
        var atRisk = engine.TensorIndexSelect(suffixCounts, position, 0);
        var eventIndicator = engine.TensorEquals(events.AsTensor().Cast<double>(), 1.0);
        var groupedEvents = SurvivalModelBase<double>.GroupedSumsWithZeroRow(
            eventIndicator, group, unique.Length, suffix: false);
        var paddedUnique = engine.TensorConcatenate(new[] { unique,
            Tensor<T>.CreateDefault(new[] { 1 }, NumOps.MaxValue) }, 0);
        var matches = engine.TensorEquals(engine.TensorIndexSelect(paddedUnique, position, 0), eventTimes.AsTensor()).Cast<double>();
        var eventsAtTime = engine.TensorWhere(matches, engine.TensorIndexSelect(groupedEvents, position, 0),
            new Tensor<double>(new[] { eventTimes.Length }));
        return (atRisk, eventsAtTime);
    }

    /// <summary>
    /// Evaluates a right-continuous step function at each query time: the value at the last step time
    /// &lt;= t, or <paramref name="before"/> when t precedes the first step time.
    /// </summary>
    /// <param name="queryTimes">The times to evaluate at.</param>
    /// <param name="stepTimes">The sorted step times.</param>
    /// <param name="values">The function value from each step time on.</param>
    /// <param name="before">The value before the first step time.</param>
    /// <returns>The step function value at each query time.</returns>
    private protected Tensor<T> EvaluateStepFunction(Vector<T> queryTimes, Vector<T> stepTimes, Vector<T> values, T before)
    {
        if (stepTimes.Length == 0)
        {
            return Tensor<T>.CreateDefault(new[] { queryTimes.Length }, before);
        }

        var engine = AiDotNetEngine.Current;

        // The count of sorted step times <= t (a right-side binary search) indexes [before, v_0, v_1, ...].
        var stepIndex = engine.TensorSearchSorted(stepTimes.AsTensor(), queryTimes.AsTensor(), right: true);
        var padded = engine.TensorConcatenate(new[]
        {
            Tensor<T>.CreateDefault(new[] { 1 }, before),
            values.AsTensor()
        });

        return engine.TensorGather(padded, stepIndex, 0);
    }

    #endregion

    #region IFullModel Implementation

    /// <summary>
    /// Gets the model type.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Derived classes should override this to return their specific
    /// model type (e.g., KaplanMeierEstimator, CoxProportionalHazards).
    /// </para>
    /// </remarks>

    /// <summary>
    /// Gets metadata about the model.
    /// </summary>
    public virtual ModelMetadata<T> GetModelMetadata()
    {
        return new ModelMetadata<T>
        {
            FeatureCount = NumFeatures,
            Complexity = NumFeatures,
            Description = $"{GetType().Name} survival model with {NumFeatures} features",
            AdditionalInfo = new Dictionary<string, object>
            {
                { "IsFitted", IsFitted },
                { "NumEventTimes", TrainedEventTimes?.Length ?? 0 }
            }
        };
    }

    /// <summary>
    /// Serializes the model to a byte array.
    /// </summary>
    public virtual byte[] Serialize()
    {
        ModelPersistenceGuard.EnforceBeforeSerialize();
        if (_importanceSample.X is not null)
        {
            // The file leaves the training rows out, so it gets the scores measured on them.
            MeasuredImportance();
        }

        return AiDotNet.Models.ModelStateEnvelope.AppendOwned(DeclaredState, SerializeInternalUnchecked());
    }

    /// <summary>
    /// Internal, non-virtual, no-guard serialization used by trusted framework
    /// call sites such as <see cref="DeepCopy"/>. Subclasses cannot override
    /// this method, so a subclass override of <see cref="Serialize"/> cannot
    /// intercept the clone path.
    /// </summary>
    private byte[] SerializeInternalUnchecked()
    {
        var modelData = new Dictionary<string, object>
        {
            { "NumFeatures", NumFeatures },
            { "IsFitted", IsFitted },
            { nameof(SurvivalModelOptions.EventColumnSpecified), SurvivalOptions.EventColumnSpecified },
            // The fitted coefficients and curves are the parameter vector. Nothing wrote it, so a model loaded into a
            // fresh instance came back "fitted" with no coefficients (Cox) or no survival curve (Kaplan-Meier).
            // Stored as doubles, as the clustering payload is: Newtonsoft.Json has no converter for Half.
            { "Parameters", GetParameters().AsTensor().Cast<double>().ToArray() }
        };

        var modelMetadata = GetModelMetadata();
        modelMetadata.ModelData = Encoding.UTF8.GetBytes(JsonConvert.SerializeObject(modelData));

        return Encoding.UTF8.GetBytes(JsonConvert.SerializeObject(modelMetadata));
    }

    /// <summary>
    /// Deserializes the model from a byte array.
    /// </summary>
    public virtual void Deserialize(byte[] modelData)
    {
        // Strips and applies any declared-state trailer, so the body below reads the payload
        // exactly as it did before this existed.
        ModelPersistenceGuard.EnforceBeforeDeserialize();
        ClearImportance();
        modelData = AiDotNet.Models.ModelStateEnvelope.ExtractOwned(DeclaredState, modelData);
        DeserializeInternalUnchecked(modelData);
    }

    /// <summary>
    /// Internal, non-virtual, no-guard deserialization used by trusted framework
    /// call sites such as <see cref="DeepCopy"/>. Subclasses cannot override
    /// this method, so a subclass override of <see cref="Deserialize"/> cannot
    /// intercept the clone path.
    /// </summary>
    private void DeserializeInternalUnchecked(byte[] modelData)
    {
        var jsonString = Encoding.UTF8.GetString(modelData);
        var modelMetadata = JsonConvert.DeserializeObject<ModelMetadata<T>>(jsonString);

        if (modelMetadata?.ModelData is null)
        {
            throw new InvalidOperationException("Deserialization failed: Invalid model data.");
        }

        var modelDataString = Encoding.UTF8.GetString(modelMetadata.ModelData);
        var modelDataObj = JsonConvert.DeserializeObject<Newtonsoft.Json.Linq.JObject>(modelDataString);

        if (modelDataObj is null)
        {
            throw new InvalidOperationException("Deserialization failed: Invalid model data.");
        }

        NumFeatures = modelDataObj["NumFeatures"]?.ToObject<int>() ?? 0;
        IsFitted = modelDataObj["IsFitted"]?.ToObject<bool>() ?? false;

        // The declared state restored the settings through their setters, which marks EventColumn as set.
        if (modelDataObj[nameof(SurvivalModelOptions.EventColumnSpecified)]?.ToObject<bool>() is bool specified)
        {
            SurvivalOptions.EventColumnSpecified = specified;
        }

        var parameterValues = modelDataObj["Parameters"]?.ToObject<double[]>();
        if (parameterValues is not null && parameterValues.Length > 0)
        {
            var measured = _measuredImportance;
            SetParameters(new Tensor<double>(parameterValues, new[] { parameterValues.Length }).Cast<T>().ToVector());
            _measuredImportance = measured;
        }
    }

    /// <summary>
    /// Creates a new instance of the model with specified parameters.
    /// </summary>
    public abstract IFullModel<T, Matrix<T>, Vector<T>> WithParameters(Vector<T> parameters);

    /// <summary>
    /// Gets the indices of features that are actively used in the model.
    /// </summary>
    public virtual IEnumerable<int> GetActiveFeatureIndices()
    {
        for (int i = 0; i < NumFeatures; i++)
        {
            yield return i;
        }
    }

    /// <summary>
    /// Sets the active feature indices for this model.
    /// </summary>
    public virtual void SetActiveFeatureIndices(IEnumerable<int> featureIndices)
    {
        // Default: no-op
    }

    /// <summary>
    /// Determines whether a specific feature is used in the model.
    /// </summary>
    public virtual bool IsFeatureUsed(int featureIndex)
    {
        if (featureIndex < 0 || featureIndex >= NumFeatures)
        {
            throw new ArgumentOutOfRangeException(nameof(featureIndex));
        }
        return true;
    }

    /// <summary>
    /// Gets the feature importance scores.
    /// </summary>
    /// <returns>One score per covariate; a higher score means more influence.</returns>
    /// <remarks>
    /// For <see cref="CoxProportionalHazards{T}"/>, <see cref="WeibullAFT{T}"/> and <see cref="LogNormalAFT{T}"/> the score
    /// is the size of the coefficient times the standard deviation of its column in the training data: how far a typical
    /// difference in that column moves the logarithm of the hazard (Cox) or of the survival time. It doesn't depend on the
    /// units of the column.
    /// <para>
    /// For models without coefficients, such as <see cref="RandomSurvivalForest{T}"/>, the score is measured when you ask for
    /// it: how much the concordance index falls, on up to 1000 training rows, when the values of that column are shuffled
    /// (the mean of 5 shuffles). About 0, or slightly below, means the model doesn't need the column. Saving the model
    /// measures the scores first and stores them, so that a loaded model gives the same ones. The file holds no training rows.
    /// </para>
    /// </remarks>
    /// <exception cref="InvalidOperationException">
    /// The model is not fitted, its parameters were replaced after loading it, or it was loaded from a file of an earlier
    /// version, which lacks what the scores need.
    /// </exception>
    /// <exception cref="NotSupportedException">
    /// The model gives every subject the same curve (<see cref="KaplanMeierEstimator{T}"/>,
    /// <see cref="NelsonAalenEstimator{T}"/>), so no covariate has any influence.
    /// </exception>
    public virtual Dictionary<string, T> GetFeatureImportance()
    {
        if (!UsesCovariates)
        {
            throw new NotSupportedException(
                $"{ModelName} gives every subject the same curve and doesn't use the covariates, so they have no importance.");
        }

        EnsureFitted();
        var result = new Dictionary<string, T>();
        if (LinearCoefficients is Vector<T> coefficients)
        {
            var spread = _covariateSpread ?? throw new InvalidOperationException(
                "Feature importance needs the spread of each training column, which the file this model was loaded from " +
                "does not hold. Fit the model again to get it.");
            var engine = AiDotNetEngine.Current;
            var scores = engine.TensorMultiply(engine.TensorAbs(coefficients.AsTensor()), spread.AsTensor()).ToArray();
            for (int i = 0; i < scores.Length; i++)
            {
                result[CovariateName(i)] = scores[i];
            }

            return result;
        }

        var measured = MeasuredImportance().ToArray();
        for (int i = 0; i < measured.Length; i++)
        {
            result[CovariateName(i)] = measured[i];
        }

        return result;
    }

    /// <summary>
    /// Keeps the rows <see cref="GetFeatureImportance"/> measures on: all, or a random part of a larger training set.
    /// </summary>
    private void KeepImportanceSample(Matrix<T> x, Vector<T> times, Vector<int> events)
    {
        ClearImportance();
        if (!UsesCovariates || LinearCoefficients is not null)
        {
            return;
        }

        var engine = AiDotNetEngine.Current;
        var order = ShuffledRows(x.Rows, RandomHelper.CreateSeededRandom(SurvivalOptions.Seed ?? 0));
        var rows = x.Rows <= ImportanceRows ? order : engine.TensorSlice(order, new[] { 0 }, new[] { ImportanceRows });
        _importanceSample.X = engine.TensorIndexSelect(Tensor<T>.FromMatrix(x), rows, 0).ToMatrix();
        _importanceSample.Times = engine.TensorIndexSelect(times.AsTensor(), rows, 0).ToVector();
        _importanceSample.Events = engine.TensorIndexSelect(events.AsTensor(), rows, 0).ToVector();
    }

    /// <summary>Forgets the scores and rows of an earlier training.</summary>
    private void ClearImportance()
    {
        _importanceSample.X = null;
        _importanceSample.Times = null;
        _importanceSample.Events = null;
        _measuredImportance = null;
    }

    /// <summary>Returns the measured importance of every covariate, measuring it the first time.</summary>
    private Vector<T> MeasuredImportance()
    {
        if (_measuredImportance is null)
        {
            double[] falls = Enumerable.Range(0, NumFeatures).Select(MeasureImportance).ToArray();
            _measuredImportance = new Tensor<double>(falls, new[] { falls.Length }).Cast<T>().ToVector();
        }

        return _measuredImportance;
    }

    /// <summary>Returns how much the concordance index falls when one covariate is shuffled.</summary>
    private double MeasureImportance(int covariate)
    {
        if (_importanceSample.X is not Matrix<T> x || _importanceSample.Times is not Vector<T> times
            || _importanceSample.Events is not Vector<int> events)
        {
            throw new InvalidOperationException(
                "Feature importance is measured on training rows, and this model has none: it was loaded from a file of an " +
                "earlier version, or its parameters were replaced after loading. Fit the model again to get it.");
        }

        var engine = AiDotNetEngine.Current;
        var values = Tensor<T>.FromMatrix(x);
        var chosen = new T[x.Columns];
        chosen[covariate] = NumOps.One;
        var column = engine.TensorBroadcastTo(new Tensor<T>(chosen, new[] { 1, x.Columns }), new[] { x.Rows, x.Columns });
        var random = RandomHelper.CreateSeededRandom(SurvivalOptions.Seed ?? 0);

        double before = NumOps.ToDouble(CalculateConcordanceIndex(x, times, events));
        double fall = 0.0;
        for (int shuffle = 0; shuffle < ImportanceShuffles; shuffle++)
        {
            var moved = engine.TensorIndexSelect(values, ShuffledRows(x.Rows, random), 0);
            var shuffled = engine.TensorWhere(column, moved, values).ToMatrix();
            fall += before - NumOps.ToDouble(CalculateConcordanceIndex(shuffled, times, events));
        }

        return fall / ImportanceShuffles;
    }

    /// <summary>Returns the row numbers in random order.</summary>
    private static Tensor<int> ShuffledRows(int count, Random random)
        => new(Enumerable.Range(0, count).OrderBy(_ => random.Next()).ToArray(), new[] { count });

    /// <summary>
    /// Creates a deep copy of the model.
    /// </summary>
    public virtual IFullModel<T, Matrix<T>, Vector<T>> DeepCopy()
    {
        // In-memory clone, not a user save/load — wrap in InternalOperation
        // so the persistence guard does not treat this as a billable op, AND
        // route through the private non-virtual SerializeInternalUnchecked /
        // DeserializeInternalUnchecked helpers so a subclass override of the
        // public virtual Serialize / Deserialize methods cannot intercept the
        // clone path (closes the subclass-override bypass surface).
        using (ModelPersistenceGuard.InternalOperation())
        {
            byte[] serialized = AiDotNet.Models.ModelStateEnvelope.AppendOwned(
                DeclaredState, SerializeInternalUnchecked());
            var copy = CreateNewInstance();
            if (copy is SurvivalModelBase<T> copyBase)
            {
                byte[] inner = AiDotNet.Models.ModelStateEnvelope.ExtractOwned(
                    copyBase.DeclaredState, serialized);
                copyBase.DeserializeInternalUnchecked(inner);
                copyBase._importanceSample.X = _importanceSample.X;
                copyBase._importanceSample.Times = _importanceSample.Times;
                copyBase._importanceSample.Events = _importanceSample.Events;

                // Declared state is restored first because it materializes fitted vector lengths;
                // the flat parameter vector then remains authoritative for every registered value.
                if (IsFitted)
                {
                    AiDotNet.Models.Parameters.ParameterTransfer.Copy(this, copyBase);
                }

                copyBase._measuredImportance = _measuredImportance;
            }
            else
            {
                copy.Deserialize(serialized);
            }
            return copy;
        }
    }

    /// <summary>
    /// Creates a new instance of the same type.
    /// </summary>
    /// <remarks>
    /// <para>
    /// No longer abstract. Every concrete model used to be forced to write this, and 1147 of them
    /// did -- each one a hand-copied list of constructor arguments that a new option could fall out
    /// of without anything failing. The clone plan records that constructor at compile time instead,
    /// so the base can rebuild the type and a model only overrides this when the generator says it
    /// cannot: a constructor parameter with nothing holding its value, which the build reports by
    /// name rather than leaving to be discovered by a clone that comes back subtly different.
    /// </para>
    /// </remarks>
    protected virtual IFullModel<T, Matrix<T>, Vector<T>> CreateNewInstance()
        => (IFullModel<T, Matrix<T>, Vector<T>>)AiDotNet.Models.CloneEngine.CopyConfiguration(this);

    /// <summary>
    /// Creates a clone of the model.
    /// </summary>
    public virtual IFullModel<T, Matrix<T>, Vector<T>> Clone()
    {
        return DeepCopy();
    }

    /// <summary>
    /// Computes gradients for the given input and target.
    /// </summary>
    /// <remarks>
    /// Many survival models (Kaplan-Meier, Cox PH on cached log-likelihood
    /// factorizations, RandomSurvivalForest) genuinely don't expose standard
    /// gradients. The base method previously returned a zero vector, which
    /// silently let gradient-based optimizers and gradient-norm metrics
    /// proceed as if the model were trainable while applying zero updates.
    /// Derived classes that DO produce gradients (e.g., Deep Cox networks)
    /// must override this; classes that legitimately don't should override
    /// it to throw a more specific NotSupportedException naming the
    /// constraint, rather than relying on the silent-zero default.
    /// </remarks>
    public virtual Vector<T> ComputeGradients(Matrix<T> input, Vector<T> target, ILossFunction<T>? lossFunction = null)
    {
        throw new NotSupportedException(
            $"{GetType().Name}.ComputeGradients was not overridden. Survival models that " +
            "expose gradients must provide an implementation here. Models that don't expose " +
            "gradients (e.g., Kaplan-Meier, Cox-PH cached likelihood, survival forests) " +
            "should override this with a NotSupportedException describing why, rather than " +
            "leaving the default that previously returned a zero vector and silently let " +
            "gradient-based optimizers proceed with no real signal.");
    }

    /// <summary>
    /// Applies gradients to update model parameters.
    /// </summary>
    public virtual void ApplyGradients(Vector<T> gradients, T learningRate)
    {
        // Default: no-op for non-parametric models
    }

    /// <summary>
    /// Saves the model to a file.
    /// </summary>
    /// <inheritdoc/>
    public virtual int[] GetInputShape()
    {
        return new[] { NumFeatures };
    }

    /// <inheritdoc/>
    public virtual int[] GetOutputShape()
    {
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
        {
            throw new ArgumentException("File path cannot be null or empty.", nameof(filePath));
        }

        var fullPath = Path.GetFullPath(filePath);
        var directory = Path.GetDirectoryName(fullPath);
        if (!string.IsNullOrEmpty(directory) && !Directory.Exists(directory))
        {
            Directory.CreateDirectory(directory);
        }

        byte[] serializedData = Serialize();
        byte[] envelopedData = ModelFileHeader.WrapWithHeader(
            serializedData, this, GetInputShape(), GetOutputShape(), SerializationFormat.Json,
            GetDynamicShapeInfo());
        File.WriteAllBytes(fullPath, envelopedData);
    }

    /// <summary>
    /// Loads the model from a file.
    /// </summary>
    public virtual void LoadModel(string filePath)
    {
        if (string.IsNullOrWhiteSpace(filePath))
        {
            throw new ArgumentException("File path cannot be null or empty.", nameof(filePath));
        }

        byte[] serializedData = File.ReadAllBytes(filePath);

        // Extract payload from AIMF envelope if present; use raw bytes for legacy files
        if (ModelFileHeader.HasHeader(serializedData))
        {
            serializedData = ModelFileHeader.ExtractPayload(serializedData);
        }

        Deserialize(serializedData);
    }

    /// <summary>
    /// Saves the model's state to a stream.
    /// </summary>
    public virtual void SaveState(Stream stream)
    {
        byte[] serializedData = Serialize();
        stream.Write(serializedData, 0, serializedData.Length);
    }

    /// <summary>
    /// Loads the model's state from a stream.
    /// </summary>
    public virtual void LoadState(Stream stream)
    {
        using var memoryStream = new MemoryStream();
        stream.CopyTo(memoryStream);
        byte[] serializedData = memoryStream.ToArray();
        Deserialize(serializedData);
    }

    #endregion

    // --- IDisposable (issue #1136 plan part 3) ---

    private bool _disposed;

    /// <inheritdoc/>
    public void Dispose()
    {
        Dispose(disposing: true);
        System.GC.SuppressFinalize(this);
    }

    /// <summary>Releases resources held by this survival model. Override + call base for layer/tensor cleanup.</summary>
    protected virtual void Dispose(bool disposing)
    {
        if (_disposed) return;
        _disposed = true;
    }
}
