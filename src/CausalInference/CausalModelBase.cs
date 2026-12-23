using System.Text;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.Engines;
using AiDotNet.LinearAlgebra;
using AiDotNet.LossFunctions;
using Newtonsoft.Json;

using AiDotNet.Models.Parameters;
namespace AiDotNet.CausalInference;

/// <summary>
/// Abstract base class for causal inference models.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// This base class provides common functionality for causal inference models including
/// propensity score estimation, treatment effect calculation, and overlap checking.
/// </para>
/// <para>
/// <b>For Beginners:</b> This class contains shared code that all causal inference models need,
/// so each specific model (like PropensityScoreMatching) doesn't have to reimplement it.
///
/// Key shared functionality:
/// - Estimating propensity scores (probability of treatment)
/// - Calculating treatment effects
/// - Checking overlap assumptions
/// - Managing fitted model state
/// </para>
/// </remarks>
public abstract partial class CausalModelBase<T> : ICausalModel<T>, IModelShape, IParameterManifestProvider, AiDotNet.Models.Parameters.IParameterChunkSource<T>
{
    /// <summary>Enumerates canonical persistent state without flattening tensor-backed components.</summary>
    public virtual IEnumerable<AiDotNet.Models.Parameters.ParameterChunk<T>> GetParameterStateChunks()
        => AiDotNet.Models.Parameters.ParameterChunkRestore<T>.Read(this, typeof(CausalModelBase<T>), Registry, GetParameters);

    /// <summary>Streams state in the same order as the parameter manifest.</summary>
    public virtual IEnumerable<Tensor<T>> GetParameterChunks()
        => GetParameterStateChunks().Select(chunk => chunk.Tensor);

    /// <summary>Restores tensor-backed chunks on their device and retains custom-setter semantics.</summary>
    public virtual void SetParameterChunks(IEnumerable<Tensor<T>> chunks)
    {
        AiDotNet.Models.Parameters.ParameterChunkRestore<T>.Restore(
            this, typeof(CausalModelBase<T>), chunks, Registry, SetParameters, OnParametersRestored);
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
    /// Gets the hardware-accelerated computation engine for vectorized operations.
    /// </summary>
    protected IEngine Engine => AiDotNetEngine.Current;

    /// <summary>
    /// Numeric operations helper for generic math.
    /// </summary>
    protected readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();

    /// <summary>
    /// The default loss function for gradient computation.
    /// </summary>
    private readonly ILossFunction<T> _defaultLossFunction;

    /// <summary>
    /// Indicates whether the model has been fitted.
    /// </summary>
    protected bool IsFitted;

    /// <summary>
    /// Gets the number of features the model was trained on.
    /// </summary>
    protected int NumFeatures { get; set; }

    /// <summary>
    /// Gets or sets the feature names.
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
        ParameterSlotRole role = ParameterSlotRole.Trainable)
        => _parameterRegistry.Register(stableId, component, role);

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
    public virtual Vector<T> SanitizeParameters(Vector<T> parameters) => parameters;

    /// <inheritdoc/>
    /// <remarks>
    /// Asks the registry rather than counting parameters, because the count is not an answer to this
    /// question and throws when it cannot be one: a causal model whose coefficient shape is only known
    /// after fitting has a FitDeferred layout, and reading <see cref="ParameterCount"/> on it raises
    /// <c>ParameterLayoutNotReadyException</c>. That made SLearner, XLearner,
    /// InverseProbabilityWeighting and DoublyRobustEstimator impossible to build through the facade at
    /// all — the builder probes this property to choose a training path, so the throw escaped before
    /// training began. <c>CanInitializeOptimizerParameters</c> folds in lifecycle readiness, which is
    /// what the question actually means, and is what ModelBase, ClassifierBase and SurvivalModelBase
    /// already use.
    /// </remarks>
    public virtual bool SupportsParameterInitialization => Registry.CanInitializeOptimizerParameters;

    /// <summary>
    /// The seed the bootstrap resampler draws from, or <c>null</c> to draw unseeded.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Standard errors come from resampling, so without a seed the same fitted model returns a different
    /// standard error on every call — which means a published confidence interval cannot be reproduced,
    /// and a regression test cannot assert one. Setting this makes the interval a function of the data
    /// and the seed alone.
    /// </para>
    /// </remarks>
    protected int? RandomSeed { get; private set; }

    /// <summary>
    /// Initializes a new instance of the CausalModelBase class.
    /// </summary>
    /// <param name="randomSeed">
    /// Seed for the bootstrap resampling behind every standard error. Leave null for unseeded draws.
    /// </param>
    protected CausalModelBase(int? randomSeed = null)
    {
        _defaultLossFunction = new MeanSquaredErrorLoss<T>();
        RandomSeed = randomSeed;
    }

    /// <summary>
    /// Restores the bootstrap seed after deserialization, so a round-tripped model still reproduces its
    /// standard errors.
    /// </summary>
    protected void RestoreRandomSeed(int? randomSeed) => RandomSeed = randomSeed;

    /// <summary>
    /// Ensures the model has been fitted before making predictions.
    /// </summary>
    protected void EnsureFitted()
    {
        if (!IsFitted)
        {
            throw new InvalidOperationException(
                "Model must be fitted before making predictions. Call Fit first.");
        }
    }

    #region ICausalModel Interface Implementation

    /// <summary>
    /// Fits the causal model to observational data.
    /// </summary>
    /// <param name="features">Feature matrix [n_samples, n_features].</param>
    /// <param name="treatment">Binary treatment indicator (1 = treated, 0 = control).</param>
    /// <param name="outcome">Observed outcomes.</param>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method trains the causal model on your data.
    /// It learns how treatment affects outcomes while accounting for confounding variables.</para>
    /// </remarks>
    public abstract void Fit(Matrix<T> features, Vector<T> treatment, Vector<T> outcome);

    /// <summary>
    /// Estimates the Conditional Average Treatment Effect (CATE) for subjects.
    /// </summary>
    /// <param name="features">Feature matrix for subjects.</param>
    /// <returns>Estimated treatment effect for each subject.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> CATE tells you how much treatment would help each individual.
    /// A positive value means treatment is beneficial for that person.</para>
    /// </remarks>
    public abstract Vector<T> EstimateTreatmentEffect(Matrix<T> features);

    /// <summary>
    /// Estimates the Average Treatment Effect (ATE) across the population.
    /// </summary>
    /// <param name="features">Feature matrix for the population.</param>
    /// <returns>The average treatment effect.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> ATE is the average effect of treatment across all subjects.
    /// It's computed as the mean of individual treatment effects.</para>
    /// </remarks>
    public virtual T EstimateAverageTreatmentEffect(Matrix<T> features)
    {
        ThrowIfDisposed();
        if (features.Rows == 0)
            throw new ArgumentException("Feature matrix cannot be empty (0 rows).", nameof(features));

        var effects = EstimateTreatmentEffect(features);
        if (effects.Length == 0)
            throw new InvalidOperationException("Treatment effect estimation returned empty results.");

        return Engine.Mean(effects);
    }

    /// <summary>
    /// Predicts the outcome under treatment.
    /// </summary>
    /// <param name="features">Feature matrix for subjects.</param>
    /// <returns>Predicted outcomes if treated.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> This predicts what outcome each person would have
    /// if they received the treatment (counterfactual prediction).</para>
    /// </remarks>
    public abstract Vector<T> PredictTreated(Matrix<T> features);

    /// <summary>
    /// Predicts the outcome under control.
    /// </summary>
    /// <param name="features">Feature matrix for subjects.</param>
    /// <returns>Predicted outcomes if not treated.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> This predicts what outcome each person would have
    /// if they did NOT receive the treatment (counterfactual prediction).</para>
    /// </remarks>
    public abstract Vector<T> PredictControl(Matrix<T> features);

    #endregion

    #region Additional Causal Methods

    /// <summary>
    /// Estimates the Average Treatment Effect (ATE) from the data with standard error.
    /// </summary>
    public abstract (T estimate, T standardError) EstimateATE(
        Matrix<T> x, Vector<int> treatment, Vector<T> outcome);

    /// <summary>
    /// Estimates the Average Treatment Effect on the Treated (ATT).
    /// </summary>
    public abstract (T estimate, T standardError) EstimateATT(
        Matrix<T> x, Vector<int> treatment, Vector<T> outcome);

    /// <summary>
    /// Estimates the Conditional Average Treatment Effect (CATE) for each individual.
    /// </summary>
    public abstract Vector<T> EstimateCATEPerIndividual(
        Matrix<T> x, Vector<int> treatment, Vector<T> outcome);

    /// <summary>
    /// Predicts the treatment effect for new individuals.
    /// </summary>
    public abstract Vector<T> PredictTreatmentEffect(Matrix<T> x);

    /// <summary>
    /// Estimates propensity scores for each individual.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Propensity scores estimate how likely each person was to
    /// receive treatment based on their characteristics. This uses logistic regression
    /// by default, but subclasses can override with other methods.
    /// </para>
    /// </remarks>
    public virtual Vector<T> EstimatePropensityScores(Matrix<T> x)
    {
        EnsureFitted();
        return EstimatePropensityScoresCore(x);
    }

    /// <summary>
    /// Core propensity score estimation to be implemented by derived classes.
    /// </summary>
    protected abstract Vector<T> EstimatePropensityScoresCore(Matrix<T> x);

    /// <summary>
    /// Checks the overlap/positivity assumption.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Overlap means that both treated and control groups have
    /// individuals at all levels of propensity scores. Without overlap, we can't
    /// make valid comparisons.
    /// </para>
    /// </remarks>
    public virtual (T treatmentMin, T treatmentMax, T controlMin, T controlMax) CheckOverlap(
        Matrix<T> x, Vector<int> treatment)
    {
        if (x.Rows != treatment.Length)
        {
            throw new ArgumentException(
                $"Number of samples in X ({x.Rows}) must match number of treatments ({treatment.Length}).");
        }

        var scores = EstimatePropensityScores(x).AsTensor();

        // An empty group keeps the sentinels (MaxValue for its min, MinValue for its max), as before.
        var treated = Engine.TensorEquals(treatment.AsTensor(), 1).Cast<T>();
        var control = Engine.TensorSubtract(Engine.TensorOnesLike(treated), treated);
        var lowFill = Tensor<T>.CreateDefault(scores._shape, NumOps.MinValue);
        var highFill = Tensor<T>.CreateDefault(scores._shape, NumOps.MaxValue);

        return (
            Engine.TensorMinValue(Engine.TensorWhere(treated, scores, highFill)),
            Engine.TensorMaxValue(Engine.TensorWhere(treated, scores, lowFill)),
            Engine.TensorMinValue(Engine.TensorWhere(control, scores, highFill)),
            Engine.TensorMaxValue(Engine.TensorWhere(control, scores, lowFill)));
    }

    #endregion

    #region Data Validation

    /// <summary>
    /// Validates causal inference data inputs.
    /// </summary>
    protected void ValidateCausalData(Matrix<T> x, Vector<int> treatment, Vector<T> outcome)
    {
        if (x.Rows != outcome.Length)
        {
            throw new ArgumentException(
                $"Number of samples in X ({x.Rows}) must match number of outcomes ({outcome.Length}).");
        }

        ValidateAssignment(x, treatment);
        CheckFinite(outcome.ToArray(), index => $"the outcome of row {index}", nameof(outcome));
    }

    /// <summary>Checks the covariates and the treatment, which is all that a propensity model is fitted on.</summary>
    private protected void ValidateAssignment(Matrix<T> x, Vector<int> treatment)
    {
        if (x.Rows != treatment.Length)
        {
            throw new ArgumentException(
                $"Number of samples in X ({x.Rows}) must match number of treatments ({treatment.Length}).");
        }

        // Check treatment is binary
        int numTreated = CountTreatedRequiringBinary(treatment);

        // Check that both treatment groups have data
        if (numTreated == 0)
        {
            throw new ArgumentException("No treated individuals in the data.");
        }

        if (numTreated == treatment.Length)
        {
            throw new ArgumentException("No control individuals in the data.");
        }

        CheckFinite(Tensor<T>.FromMatrix(x).ToArray(), index => $"covariate {index % x.Columns} of row {index / x.Columns}", nameof(x));
    }

    private void CheckFinite(T[] values, Func<int, string> describe, string name)
    {
        int bad = Array.FindIndex(values, value => NumOps.IsNaN(value) || NumOps.IsInfinity(value));
        if (bad >= 0) throw new ArgumentException($"The data must be finite, but {describe(bad)} is {values[bad]}.", name);
    }

    /// <summary>
    /// A random fold for each row, with the treated and the untreated rows each spread evenly over the folds.
    /// </summary>
    private protected int[] StratifiedFolds(Vector<int> treatment, int count, Random random)
    {
        var folds = new int[treatment.Length];
        for (int group = 0; group < 2; group++)
        {
            var members = GroupIndices(treatment, group).ToArray().OrderBy(_ => random.Next()).ToArray();
            if (members.Length < count)
            {
                throw new ArgumentException(
                    $"{count} folds need at least {count} {(group == 1 ? "treated" : "untreated")} rows, but there are "
                    + $"{members.Length}. Use fewer folds or more rows.", nameof(treatment));
            }

            for (int k = 0; k < members.Length; k++) folds[members[k]] = k % count;
        }

        return folds;
    }

    /// <summary>The rows for which <paramref name="chosen"/> holds, in order.</summary>
    private protected static Tensor<int> RowsWhere(int count, Func<int, bool> chosen)
    {
        var rows = Enumerable.Range(0, count).Where(chosen).ToArray();
        return new Tensor<int>(rows, new[] { rows.Length });
    }

    /// <summary>
    /// The number of treated subjects, after checking every indicator is 0 or 1 (the first offending index is
    /// reported otherwise).
    /// </summary>
    private protected int CountTreatedRequiringBinary(Vector<int> treatment)
    {
        var assignment = treatment.AsTensor();
        var isTreated = Engine.TensorEquals(assignment, 1);
        var isControl = Engine.TensorEquals(assignment, 0);
        int numTreated = Engine.TensorCountNonzero(isTreated);
        if (numTreated + Engine.TensorCountNonzero(isControl) != treatment.Length)
        {
            var invalid = Engine.TensorNonzero(Engine.TensorEquals(Engine.TensorAdd(isTreated, isControl), 0));
            int i = invalid[0, 0];
            throw new ArgumentException(
                $"Treatment indicators must be 0 or 1. Found {treatment[i]} at index {i}.");
        }

        return numTreated;
    }

    #endregion

    #region IFullModel Implementation

    /// <summary>
    /// Gets the model type.
    /// </summary>

    /// <summary>
    /// Gets metadata about the model.
    /// </summary>
    public virtual ModelMetadata<T> GetModelMetadata()
    {
        return new ModelMetadata<T>
        {
            FeatureCount = NumFeatures,
            Complexity = NumFeatures,
            Description = $"{GetType().Name} causal inference model with {NumFeatures} features",
            AdditionalInfo = new Dictionary<string, object>
            {
                { "IsFitted", IsFitted }
            }
        };
    }

    /// <summary>
    /// Serializes the model to a byte array.
    /// </summary>
    public virtual byte[] Serialize()
    {
        ThrowIfDisposed();
        ModelPersistenceGuard.EnforceBeforeSerialize();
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
            { "IsFitted", IsFitted }
        };

        // Allow derived classes to contribute additional model data
        foreach (var kvp in GetAdditionalModelData())
        {
            modelData[kvp.Key] = kvp.Value;
        }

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
        ThrowIfDisposed();
        ModelPersistenceGuard.EnforceBeforeDeserialize();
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

        // Allow derived classes to load additional model data
        LoadAdditionalModelData(modelDataObj);
    }

    /// <summary>
    /// Standard model training - fits the causal model.
    /// </summary>
    /// <summary>
    /// Treatment assignment handed over by the builder's three-argument Build, consumed by the next
    /// <see cref="Train(Matrix{T}, Vector{T})"/> and cleared, so a reused model cannot pick up a stale set.
    /// </summary>
    private Vector<int>? _suppliedTreatment;

    /// <summary>
    /// Hands the next <see cref="Train(Matrix{T}, Vector{T})"/> its treatment assignment, so X can stay
    /// the covariate matrix. Internal because it is the builder's way of passing a third input through a
    /// two-argument contract, not a step a caller should have to know about.
    /// </summary>
    /// <param name="treatment">1 for the subjects who were treated, 0 for the controls.</param>
    internal void SupplyTreatment(Vector<int>? treatment) => _suppliedTreatment = treatment;

    /// <summary>
    /// Whether an assignment is waiting to be consumed, which the build pipeline reads to decide that
    /// this model must see every row in the order it was given.
    /// </summary>
    internal bool HasSuppliedTreatment => _suppliedTreatment is not null;

    /// <inheritdoc />
    public virtual void Train(Matrix<T> x, Vector<T> y)
    {
        ThrowIfDisposed();

        // Supplied by AiModelBuilder.Build(covariates, treatment, outcome), which has the three signals
        // as three arguments and no reason to fold one into the other two. Taking that path keeps X the
        // covariate matrix, which matters after training as much as during it: the effect estimators
        // take covariates, and so does prediction.
        var supplied = System.Threading.Interlocked.Exchange(ref _suppliedTreatment, null);
        if (supplied is not null && supplied.Length == y.Length && x.Rows == y.Length)
        {
            Fit(x, supplied.AsTensor().Cast<T>().ToVector(), y);
            return;
        }

        // Causal-inference models from the meta-learner family
        // (Künzel et al. 2019 "Metalearners for estimating heterogeneous
        // treatment effects") are usually trained from three signals
        // (features, treatment indicator, outcome), but the IFullModel
        // contract this base inherits exposes a single Train(X, Y).
        //
        // Convention used by the unit-test harness and by every existing
        // CausalModelBase consumer: the first column of X is the binary
        // treatment indicator, columns 1.. are the covariates, Y is the
        // observed outcome. Split X here and dispatch to the specialised
        // Fit(features, treatment, outcome) that subclasses (TLearner,
        // SLearner, XLearner, etc.) implement so the model actually
        // trains. The previous default just flipped IsFitted = true
        // without learning anything, leaving downstream Predict to
        // throw on uninitialised coefficient vectors.
        if (x.Columns < 2)
        {
            throw new ArgumentException(
                "Causal models require at least 2 columns in X: column 0 is the binary " +
                "treatment indicator and columns 1.. are the covariates. The previous " +
                "permissive code path silently flipped IsFitted=true without learning " +
                "anything, which left Predict throwing on uninitialised coefficients.",
                nameof(x));
        }
        if (x.Rows != y.Length)
        {
            throw new ArgumentException(
                $"Sample count mismatch: X has {x.Rows} rows but Y has {y.Length} outcomes.",
                nameof(y));
        }

        var layout = Tensor<T>.FromMatrix(x);
        var treatment = Engine.Reshape(Engine.TensorNarrow(layout, 1, 0, 1), new[] { x.Rows }).ToVector();
        var features = Engine.TensorNarrow(layout, 1, 1, x.Columns - 1).ToMatrix();

        Fit(features, treatment, y);
    }

    /// <summary>
    /// Reconciles a Predict-time feature matrix with the [treatment | covariates] layout that
    /// <see cref="Train(Matrix{T}, Vector{T})"/> consumes. Models fit through Train drop column 0
    /// (the treatment indicator) before learning, so a later Predict handed the same matrix must
    /// drop it too — otherwise the covariate count no longer matches the fitted parameters (the
    /// #1713 InverseProbabilityWeighting coefficient-overrun). If <paramref name="input"/> already
    /// has <see cref="NumFeatures"/> columns it is returned unchanged, so the covariate-only API
    /// surface (e.g. EstimatePropensityScores called directly) keeps working.
    /// </summary>
    protected Matrix<T> ExtractCovariates(Matrix<T> input)
    {
        EnsureFitted();

        if (input.Columns == NumFeatures)
        {
            return input;
        }

        if (input.Columns == NumFeatures + 1)
        {
            return DropLeadingColumn(input);
        }

        throw new ArgumentException(
            $"Predict input has {input.Columns} columns but the model was fit with {NumFeatures} " +
            $"covariates; expected {NumFeatures} (covariates only) or {NumFeatures + 1} " +
            $"([treatment | covariates], matching Train).",
            nameof(input));
    }

    /// <summary>
    /// Standard prediction - returns predicted outcomes.
    /// </summary>
    public abstract Vector<T> Predict(Matrix<T> input);

    /// <summary>
    /// Creates a new instance of the model with specified parameters.
    /// </summary>
    public abstract IFullModel<T, Matrix<T>, Vector<T>> WithParameters(Vector<T> parameters);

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
    public virtual Dictionary<string, T> GetFeatureImportance()
    {
        var result = new Dictionary<string, T>();
        for (int i = 0; i < NumFeatures; i++)
        {
            string name = FeatureNames is not null && i < FeatureNames.Length
                ? FeatureNames[i]
                : $"Feature_{i}";
            result[name] = NumOps.One;
        }
        return result;
    }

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
            if (copy is CausalModelBase<T> copyBase)
            {
                byte[] inner = AiDotNet.Models.ModelStateEnvelope.ExtractOwned(
                    copyBase.DeclaredState, serialized);
                copyBase.DeserializeInternalUnchecked(inner);
                if (IsFitted)
                {
                    AiDotNet.Models.Parameters.ParameterTransfer.Copy(this, copyBase);
                }
            }
            else
            {
                copy.Deserialize(serialized);
            }
            return copy;
        }
    }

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
    public virtual Vector<T> ComputeGradients(Matrix<T> input, Vector<T> target, ILossFunction<T>? lossFunction = null)
    {
        // Causal models typically don't use standard gradient computation
        return new Vector<T>(ParameterCountHelper.ToFlatVectorSize(ParameterCount));
    }

    /// <summary>
    /// Applies gradients to update model parameters.
    /// </summary>
    public virtual void ApplyGradients(Vector<T> gradients, T learningRate)
    {
        // Default: no-op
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
        ThrowIfDisposed();
        byte[] serializedData = Serialize();
        byte[] envelopedData = ModelFileHeader.WrapWithHeader(
            serializedData, this, GetInputShape(), GetOutputShape(), SerializationFormat.Json);
        File.WriteAllBytes(filePath, envelopedData);
    }

    /// <summary>
    /// Loads the model from a file.
    /// </summary>
    public virtual void LoadModel(string filePath)
    {
        ThrowIfDisposed();
        byte[] serializedData = File.ReadAllBytes(filePath);

        // Extract payload from AIMF envelope
        serializedData = ModelFileHeader.ExtractPayload(serializedData);

        Deserialize(serializedData);
    }

    /// <summary>
    /// Saves the model's state to a stream.
    /// </summary>
    public virtual void SaveState(Stream stream)
    {
        ThrowIfDisposed();
        byte[] serializedData = Serialize();
        stream.Write(serializedData, 0, serializedData.Length);
    }

    /// <summary>
    /// Loads the model's state from a stream.
    /// </summary>
    public virtual void LoadState(Stream stream)
    {
        ThrowIfDisposed();
        using var memoryStream = new MemoryStream();
        stream.CopyTo(memoryStream);
        byte[] serializedData = memoryStream.ToArray();
        Deserialize(serializedData);
    }

    /// <summary>
    /// Gets additional model data to include in serialization.
    /// Override in derived classes to persist class-specific state.
    /// </summary>
    /// <returns>A dictionary of additional key-value pairs to serialize.</returns>
    protected virtual Dictionary<string, object> GetAdditionalModelData() => new();

    /// <summary>
    /// Loads additional model data from deserialization.
    /// Override in derived classes to restore class-specific state.
    /// </summary>
    /// <param name="modelDataObj">The deserialized model data object.</param>
    protected virtual void LoadAdditionalModelData(Newtonsoft.Json.Linq.JObject modelDataObj) { }

    /// <summary>
    /// Adds the rows a model was fitted on to its saved data. A model that predicts by comparing with those rows needs them
    /// after loading, as a nearest-neighbour model does; they are not parameters, so they are saved by name.
    /// </summary>
    private protected static void SaveTrainingRows(
        Dictionary<string, object> data, Matrix<T>? features, Vector<int>? treatment, Vector<T>? outcome)
    {
        if (features is null || treatment is null) return;

        data["TrainingRowCount"] = features.Rows;
        data["TrainingFeatures"] = Tensor<T>.FromMatrix(features).ToArray();
        data["TrainingTreatment"] = treatment.ToArray();
        if (outcome is not null) data["TrainingOutcome"] = outcome.ToArray();
    }

    /// <summary>Reads what <see cref="SaveTrainingRows"/> wrote; every part is null when the saved model has none.</summary>
    private protected static (Matrix<T>? Features, Vector<int>? Treatment, Vector<T>? Outcome) LoadTrainingRows(
        Newtonsoft.Json.Linq.JObject modelDataObj)
    {
        if (modelDataObj["TrainingRowCount"] is not { } count
            || modelDataObj["TrainingFeatures"]?.ToObject<T[]>() is not { } features
            || modelDataObj["TrainingTreatment"]?.ToObject<int[]>() is not { } treatment)
        {
            return (null, null, null);
        }

        int rows = count.ToObject<int>();
        if (rows < 1 || features.Length % rows != 0 || treatment.Length != rows)
            throw new InvalidOperationException("Deserialization failed: the saved training rows do not fit together.");

        var outcome = modelDataObj["TrainingOutcome"]?.ToObject<T[]>();
        if (outcome is not null && outcome.Length != rows)
            throw new InvalidOperationException("Deserialization failed: the saved training rows do not fit together.");

        return (new Tensor<T>(features, new[] { rows, features.Length / rows }).ToMatrix(), new Vector<int>(treatment),
            outcome is null ? null : new Vector<T>(outcome));
    }

    #endregion

    #region Helper Methods

    /// <summary>
    /// Calculates the standard error using bootstrap resampling.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Bootstrap is a way to estimate uncertainty by repeatedly
    /// resampling the data with replacement and recalculating the estimate.
    /// </para>
    /// </remarks>
    protected T CalculateBootstrapStandardError(
        Func<Matrix<T>, Vector<int>, Vector<T>, T> estimator,
        Matrix<T> x,
        Vector<int> treatment,
        Vector<T> outcome,
        int numBootstraps = 100)
    {
        if (numBootstraps < 2)
            throw new ArgumentOutOfRangeException(nameof(numBootstraps),
                "numBootstraps must be at least 2 to compute variance.");

        // A fresh generator per call, not one shared across calls: the point of a seed here is that
        // asking the same fitted model for the same standard error twice gives the same number, and a
        // generator carried between calls would advance its sequence and quietly break that.
        var random = RandomSeed.HasValue
            ? Tensors.Helpers.RandomHelper.CreateSeededRandom(RandomSeed.Value)
            : Tensors.Helpers.RandomHelper.CreateSecureRandom();
        var estimates = new List<T>();
        var failures = new BootstrapFailures(1);
        int n = x.Rows;
        var rows = Tensor<T>.FromMatrix(x);
        var assignment = treatment.AsTensor();
        var outcomes = outcome.AsTensor();

        int attempts = 0;
        int maxAttempts = numBootstraps * 5;
        while (estimates.Count < numBootstraps && attempts < maxAttempts)
        {
            attempts++;

            // Bootstrap sample, drawn in the same order as before so a seed reproduces it.
            var indices = new int[n];
            for (int i = 0; i < n; i++)
            {
                indices[i] = random.Next(n);
            }

            // Create bootstrapped data
            var draw = new Tensor<int>(indices, new[] { n });
            var xBoot = Engine.TensorIndexSelect(rows, draw, 0).ToMatrix();
            var treatmentBoot = Engine.TensorIndexSelect(assignment, draw, 0).ToVector();
            var outcomeBoot = Engine.TensorIndexSelect(outcomes, draw, 0).ToVector();

            try
            {
                estimates.Add(estimator(xBoot, treatmentBoot, outcomeBoot));
            }
            catch (Exception ex) when (ex is InvalidOperationException or ArgumentException)
            {
                // Some bootstrap resamples are not estimable, e.g. propensity
                // matching can draw a sample with no treated-control overlap
                // inside the configured caliper, or a resample can miss a
                // treatment group. Discard it, keeping the reason.
                failures.RecordEstimate(0, ex);
            }
        }

        // Fewer than two estimates have no spread to measure; 0 would claim an exact estimate.
        failures.ThrowIfTooFew(0, estimates.Count, attempts);

        // Standard deviation of the estimates (n - 1 denominator).
        var values = new Vector<T>(estimates);
        return SampleStandardDeviation(values, Engine.Mean(values));
    }

    /// <summary>
    /// The nonparametric bootstrap standard error of an estimate that refits the whole estimator on every resample
    /// (Efron and Tibshirani 1993; econml's BootstrapInference and DoWhy's bootstrap refit the same way): a fresh
    /// copy of this model with the same configuration is fitted on the resampled rows, propensity and outcome models
    /// included, and <paramref name="estimate"/> evaluates it on them. Holding the full-sample fits fixed instead
    /// leaves out their estimation error: the meta-learners' sd(CATE)/sqrt(n) was 0 for a linear S-learner, and
    /// IPW with fixed propensities overstates the variance of IPW with estimated ones (Hirano, Imbens and Ridder
    /// 2003), issue #2842.
    /// </summary>
    /// <typeparam name="TModel">The concrete model type, so <paramref name="estimate"/> can reach its internals.</typeparam>
    private protected T RefitBootstrapStandardError<TModel>(
        Func<TModel, Matrix<T>, Vector<int>, Vector<T>, T> estimate,
        Matrix<T> x,
        Vector<int> treatment,
        Vector<T> outcome,
        int numBootstraps = 100)
        where TModel : CausalModelBase<T>
        => RefitBootstrapStandardErrors(new[] { estimate }, x, treatment, outcome, numBootstraps)[0];

    /// <summary>
    /// Fits this fresh copy on one bootstrap resample, whose row <c>i</c> copies original row
    /// <paramref name="sourceRows"/>[i]. A resample repeats subjects, and the copies of a subject are still one
    /// subject: a model that partitions its rows overrides this to keep them on one side (the causal forest's honest
    /// split, which otherwise estimates leaves from copies of the subjects that chose the splits).
    /// </summary>
    private protected virtual void FitResample(Matrix<T> x, Vector<int> treatment, Vector<T> outcome, int[] sourceRows)
        => Fit(x, treatment.AsTensor().Cast<T>().ToVector(), outcome);

    /// <summary>
    /// <see cref="RefitBootstrapStandardError{TModel}"/> for several estimates of the same model at once: each
    /// resample is drawn and refitted once and every estimate is evaluated on that refit. Each estimate's standard
    /// error is the one <see cref="RefitBootstrapStandardError{TModel}"/> gives it alone: the resamples come from the
    /// same seeded draws in the same order, a resample whose refit fails is skipped for all of them, one whose
    /// estimate fails is skipped for that estimate only, and each takes its first <paramref name="numBootstraps"/>
    /// successes. Refitting once instead of once per estimate halves the cost of an ATE and ATT pair.
    /// </summary>
    private protected T[] RefitBootstrapStandardErrors<TModel>(
        IReadOnlyList<Func<TModel, Matrix<T>, Vector<int>, Vector<T>, T>> estimates,
        Matrix<T> x,
        Vector<int> treatment,
        Vector<T> outcome,
        int numBootstraps = 100)
        where TModel : CausalModelBase<T>
    {
        if (numBootstraps < 2)
            throw new ArgumentOutOfRangeException(nameof(numBootstraps),
                "numBootstraps must be at least 2 to compute variance.");

        // The data must be valid before it is resampled: an all-treated or all-control sample fails every refit and
        // would come back as a standard error of 0, and a longer outcome vector would be truncated to the first
        // x.Rows entries by the draws, where Fit can no longer see its length. A degenerate resample of valid data is
        // still skipped below.
        ValidateCausalData(x, treatment, outcome);

        // The generator and draws of CalculateBootstrapStandardError, so each estimate sees the resamples it would
        // see alone.
        var random = RandomSeed.HasValue
            ? Tensors.Helpers.RandomHelper.CreateSeededRandom(RandomSeed.Value)
            : Tensors.Helpers.RandomHelper.CreateSecureRandom();
        var collected = estimates.Select(_ => new List<T>()).ToArray();
        // Why resamples were dropped, kept for the error raised when too few survive.
        var failures = new BootstrapFailures(estimates.Count);
        int n = x.Rows;
        var rows = Tensor<T>.FromMatrix(x);
        var assignment = treatment.AsTensor();
        var outcomes = outcome.AsTensor();

        int attempts = 0;
        int maxAttempts = numBootstraps * 5;
        while (collected.Any(c => c.Count < numBootstraps) && attempts < maxAttempts)
        {
            attempts++;
            var indices = new int[n];
            for (int i = 0; i < n; i++)
            {
                indices[i] = random.Next(n);
            }

            var draw = new Tensor<int>(indices, new[] { n });
            var xBoot = Engine.TensorIndexSelect(rows, draw, 0).ToMatrix();
            var treatmentBoot = Engine.TensorIndexSelect(assignment, draw, 0).ToVector();
            var outcomeBoot = Engine.TensorIndexSelect(outcomes, draw, 0).ToVector();

            // Built outside the catch: a copy that cannot be configured is a fault of this model, not a degenerate
            // resample, and must not be skipped as one.
            var model = (TModel)CreateNewInstance();
            try
            {
                model.FitResample(xBoot, treatmentBoot, outcomeBoot, indices);
            }
            catch (Exception ex) when (ex is InvalidOperationException or ArgumentException)
            {
                // A degenerate resample (e.g. one treatment group missing); skipped for every estimate.
                failures.RecordFit(ex);
                continue;
            }

            for (int e = 0; e < estimates.Count; e++)
            {
                if (collected[e].Count >= numBootstraps) continue;
                try
                {
                    collected[e].Add(estimates[e](model, xBoot, treatmentBoot, outcomeBoot));
                }
                catch (Exception ex) when (ex is InvalidOperationException or ArgumentException)
                {
                    // Not estimable on this resample; as in CalculateBootstrapStandardError.
                    failures.RecordEstimate(e, ex);
                }
            }
        }

        var errors = new T[estimates.Count];
        for (int e = 0; e < estimates.Count; e++)
        {
            var values = collected[e];
            failures.ThrowIfTooFew(e, values.Count, attempts);
            var vector = new Vector<T>(values);
            errors[e] = SampleStandardDeviation(vector, Engine.Mean(vector));
        }

        return errors;
    }

    /// <summary>
    /// The resamples a bootstrap dropped and the last reason, so a bootstrap left with fewer than two estimates fails
    /// with its cause instead of reporting a standard error of 0, which reads as an exact estimate.
    /// </summary>
    private sealed class BootstrapFailures
    {
        private readonly int[] _estimateFailures;
        private int _fitFailures;
        private Exception? _last;

        public BootstrapFailures(int estimates) => _estimateFailures = new int[estimates];

        public void RecordFit(Exception ex)
        {
            _fitFailures++;
            _last = ex;
        }

        public void RecordEstimate(int estimate, Exception ex)
        {
            _estimateFailures[estimate]++;
            _last = ex;
        }

        /// <summary>Throws, with the failures recorded, when estimate <paramref name="estimate"/> has fewer than 2 values.</summary>
        public void ThrowIfTooFew(int estimate, int succeeded, int attempts)
        {
            if (succeeded >= 2) return;
            throw new InvalidOperationException(
                $"The bootstrap standard error needs at least 2 resample estimates but only {succeeded} of " +
                $"{attempts} resample(s) gave one: {_fitFailures} refit(s) and {_estimateFailures[estimate]} estimate(s) " +
                $"failed. Last failure: {_last?.Message ?? "none"}",
                _last);
        }
    }

    /// <summary>
    /// Fits a logistic regression for propensity score estimation.
    /// </summary>
    /// <param name="x">Covariates, one row per subject.</param>
    /// <param name="treatment">1 for treated subjects, 0 for controls.</param>
    /// <param name="maxIterations">Cap on Newton (IRLS) iterations; the fit usually converges in under ten.</param>
    /// <param name="inverseRegularization">
    /// Inverse L2 strength C, as in scikit-learn's <c>LogisticRegression</c>: the fit minimises
    /// <c>C·Σ log-loss + ½‖β‖²</c> with the intercept unpenalised. The default 1.0 is scikit-learn's default, which is
    /// the propensity model DoWhy uses.
    /// </param>
    /// <returns>The intercept followed by one coefficient per covariate.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Logistic regression predicts the probability of treatment
    /// based on covariates. The coefficients tell us how each feature affects the
    /// likelihood of receiving treatment.
    /// </para>
    /// <para>
    /// The fit is solved to convergence with Newton's method rather than a fixed number of small gradient steps, so
    /// the propensity scores do not depend on the scale of the covariates (100 steps of 0.1 left raw covariates such as
    /// ages far from the maximum-likelihood fit).
    /// </para>
    /// </remarks>
    protected Vector<T> FitLogisticRegression(
        Matrix<T> x,
        Vector<int> treatment,
        int maxIterations = 100,
        double inverseRegularization = 1.0)
    {
        int n = x.Rows;
        int p = x.Columns;

        if (n == 0)
            throw new ArgumentException("Training data cannot be empty (n == 0).", nameof(x));
        if (treatment.Length != n)
            throw new ArgumentException($"Treatment vector length ({treatment.Length}) must match data rows ({n}).", nameof(treatment));
        if (!(inverseRegularization > 0))
            throw new ArgumentOutOfRangeException(nameof(inverseRegularization), "The inverse regularization strength must be positive.");

        // Work on centred columns (the free intercept takes up the means, and a column far from zero is no longer nearly a
        // copy of the intercept) scaled into [-1, 1] (so X'WX cannot overflow a narrow T) with the whole objective divided by
        // n; the penalty ½Σβ² becomes ½Σ v²/s² in the scaled coefficients v = β·s.
        var (centered, columnMean) = CenterColumns(Tensor<T>.FromMatrix(x));
        var columnScale = ColumnScale(centered);
        var design = Engine.TensorConcatenate(new[]
        {
            Tensor<T>.CreateDefault(new[] { n, 1 }, NumOps.One),
            Engine.TensorDivide(centered, Engine.TensorBroadcastTo(columnScale, new[] { n, p })),
        }, 1);
        var designTransposed = Engine.TensorTranspose(design);
        var labels = Engine.Reshape(treatment.AsTensor().Cast<T>(), new[] { n, 1 });

        T c = NumOps.FromDouble(inverseRegularization);
        T invN = NumOps.FromDouble(1.0 / n);
        var inverseScaleSquared = Engine.TensorReciprocal(Engine.TensorSquare(Engine.Reshape(columnScale, new[] { p })));
        var penaltyDiagonal = Engine.TensorMultiplyScalar(Engine.TensorConcatenate(new[]
        {
            new Tensor<T>(new[] { 1 }),
            inverseScaleSquared,
        }, 0), invN);
        var penalty = Engine.TensorDiag(penaltyDiagonal);
        T tolerance = NumOps.FromDouble(Math.Max(1e-10, Math.Pow(2.0, -NumOps.PrecisionBits)));

        var coefficients = new Tensor<T>(new[] { p + 1, 1 });
        T scaledC = NumOps.Multiply(c, invN);
        for (int iter = 0; iter < maxIterations; iter++)
        {
            var probabilities = Engine.TensorSigmoid(Engine.TensorMatMul(design, coefficients));
            var weights = Engine.TensorMultiply(probabilities, Engine.TensorSubtract(Engine.TensorOnesLike(probabilities), probabilities));

            var gradient = Engine.TensorAdd(
                Engine.TensorMultiplyScalar(Engine.TensorMatMul(designTransposed, Engine.TensorSubtract(probabilities, labels)), scaledC),
                Engine.TensorMatMul(penalty, coefficients));
            var weightedDesign = Engine.TensorMultiply(design, Engine.TensorBroadcastTo(weights, new[] { n, p + 1 }));
            var hessian = Engine.TensorAdd(
                Engine.TensorMultiplyScalar(Engine.TensorMatMul(designTransposed, weightedDesign), scaledC),
                penalty);

            var step = LinalgDispatch<T>.Solve(hessian, gradient);
            coefficients = Engine.TensorSubtract(coefficients, step);
            if (Engine.TensorCountNonzero(Engine.TensorGreaterThan(Engine.TensorAbs(step), tolerance)) == 0)
                break;
        }

        // Back to the original covariates: β = v / s, and the intercept gives back what the means took.
        var unscale = Engine.TensorConcatenate(new[]
        {
            Tensor<T>.CreateDefault(new[] { 1 }, NumOps.One),
            Engine.Reshape(columnScale, new[] { p }),
        }, 0);
        var result = Engine.TensorDivide(Engine.Reshape(coefficients, new[] { p + 1 }), unscale).ToVector();
        if (p > 0) result[0] = NumOps.Subtract(result[0], Engine.DotProduct(columnMean, result.GetSubVector(1, p)));
        return result;
    }

    /// <summary>
    /// Predicts propensity scores using fitted logistic regression coefficients.
    /// </summary>
    protected Vector<T> PredictPropensityWithCoefficients(Matrix<T> x, Vector<T> coefficients)
    {
        // [intercept, one slope per covariate]: a narrower input took the first slopes and scored each covariate
        // with another's coefficient.
        if (x.Columns != coefficients.Length - 1)
        {
            throw new ArgumentException(
                $"The propensity model has {coefficients.Length - 1} slope(s) but the input has {x.Columns} column(s).",
                nameof(x));
        }

        var slopes = coefficients.GetSubVector(1, x.Columns);
        return Engine.Sigmoid(PredictLinear(x, slopes, coefficients[0]));
    }

    /// <summary>
    /// Fits ridge regression, the base learner of the meta-learners, solved exactly.
    /// </summary>
    /// <param name="x">Covariates, one row per subject.</param>
    /// <param name="y">Targets.</param>
    /// <param name="lambda">L2 strength on the slopes (the intercept is unpenalised).</param>
    /// <returns>The slopes and intercept minimising <c>(1/2n)‖Xw + b − y‖² + (λ/2)‖w‖²</c>.</returns>
    /// <remarks>
    /// This is the minimiser that the earlier fixed-step gradient descent was approaching; solving it directly means
    /// the fit no longer diverges (or stalls) with the scale of the covariates. It equals scikit-learn's
    /// <c>Ridge(alpha = n·λ)</c>, and its <c>LinearRegression</c> for λ = 0.
    /// </remarks>
    private protected (Vector<T> Weights, T Bias) FitRidgeRegression(Matrix<T> x, Vector<T> y, double lambda)
    {
        int n = x.Rows;
        int p = x.Columns;
        if (n == 0)
            throw new ArgumentException("Training data cannot be empty (n == 0).", nameof(x));
        if (y.Length != n)
            throw new ArgumentException($"Target length ({y.Length}) must match data rows ({n}).", nameof(y));
        if (lambda < 0)
            throw new ArgumentOutOfRangeException(nameof(lambda), "The L2 strength cannot be negative.");

        var target = y.AsTensor();
        T targetMean = Engine.TensorMean(target);
        if (p == 0)
            return (new Vector<T>(0), targetMean);

        var (centered, columnMean) = CenterColumns(Tensor<T>.FromMatrix(x));
        var centeredTarget = Engine.TensorSubtractScalar(target, targetMean);

        if (lambda == 0)
        {
            var leastSquares = LeastSquaresWeights(centered, centeredTarget);
            return (leastSquares, NumOps.Subtract(targetMean, Engine.DotProduct(columnMean, leastSquares)));
        }

        // Pre-scale so nothing squared can overflow a narrow T: X_c = √n·Z·S and y_c = √n·m·t, so the slopes are
        // w = m·S⁻¹v with (Z'Z + λS⁻²)v = Z't.
        var columnScale = ColumnScale(centered);
        T targetScale = PeakMagnitude(centeredTarget);
        T rootN = NumOps.Sqrt(NumOps.FromDouble(n));
        var z = Engine.TensorDivideScalar(Engine.TensorDivide(centered, Engine.TensorBroadcastTo(columnScale, new[] { n, p })), rootN);
        var t = Engine.Reshape(Engine.TensorDivideScalar(Engine.TensorDivideScalar(centeredTarget, targetScale), rootN), new[] { n, 1 });
        var zTransposed = Engine.TensorTranspose(z);

        var scale = Engine.Reshape(columnScale, new[] { p });
        var ridge = Engine.TensorDiag(Engine.TensorMultiplyScalar(Engine.TensorReciprocal(Engine.TensorSquare(scale)), NumOps.FromDouble(lambda)));
        var v = LinalgDispatch<T>.Solve(Engine.TensorAdd(Engine.TensorMatMul(zTransposed, z), ridge), Engine.TensorMatMul(zTransposed, t));

        var weights = Engine.TensorMultiplyScalar(Engine.TensorDivide(Engine.Reshape(v, new[] { p }), scale), targetScale).ToVector();
        T bias = NumOps.Subtract(targetMean, Engine.DotProduct(columnMean, weights));
        return (weights, bias);
    }

    /// <summary>
    /// The columns minus their means, and the means. A constant column becomes exactly zero: the rounding of its mean would
    /// otherwise pass for a very small covariate with a very large weight.
    /// </summary>
    private (Tensor<T> Centered, Vector<T> Mean) CenterColumns(Tensor<T> columns)
    {
        int n = columns.Shape[0], p = columns.Shape[1];
        if (p == 0) return (columns, new Vector<T>(0));
        var mean = Engine.ReduceMean(columns, new[] { 0 }, true);
        var centered = Engine.TensorSubtract(columns, Engine.TensorBroadcastTo(mean, new[] { n, p }));

        // The mean itself is rounded, which matters when the values differ in their last digits only.
        var rest = Engine.ReduceMean(centered, new[] { 0 }, true);
        var varies = Engine.TensorGreaterThan(
            Engine.ReduceMax(columns, new[] { 0 }, true),
            Engine.TensorNegate(Engine.ReduceMax(Engine.TensorNegate(columns), new[] { 0 }, true)));
        centered = Engine.TensorMultiply(
            Engine.TensorSubtract(centered, Engine.TensorBroadcastTo(rest, new[] { n, p })), Engine.TensorBroadcastTo(varies, new[] { n, p }));
        return (centered, Engine.Reshape(Engine.TensorAdd(mean, rest), new[] { p }).ToVector());
    }

    /// <summary>
    /// The weights of the ordinary least-squares fit of centred data, and the smallest such weights when columns are constant
    /// or depend on each other, as scikit-learn's <c>LinearRegression</c> gives them.
    /// </summary>
    private Vector<T> LeastSquaresWeights(Tensor<T> centered, Tensor<T> centeredTarget)
    {
        int n = centered.Shape[0], p = centered.Shape[1];

        // One scale for all columns: a scale per column would change which of the equally good weights are the smallest.
        T scale = PeakMagnitude(centered.ToVector().AsTensor());
        T targetScale = PeakMagnitude(centeredTarget);
        var (u, s, vh) = LinalgDispatch<T>.Svd(Engine.TensorDivideScalar(centered, scale), fullMatrices: false);
        int count = s.Length;
        T largest = count == 0 ? NumOps.Zero : Engine.TensorMaxValue(s);
        T cutoff = NumOps.Multiply(largest, NumOps.FromDouble(Math.Max(n, p) * Math.Pow(2, 1 - NumOps.PrecisionBits)));
        var kept = Engine.TensorGreaterThan(s, cutoff);
        var inverse = Engine.TensorMultiply(kept, Engine.TensorReciprocal(Engine.TensorWhere(kept, s, Engine.TensorOnesLike(s))));
        var target = Engine.Reshape(Engine.TensorDivideScalar(centeredTarget, targetScale), new[] { n, 1 });
        var rotated = Engine.TensorMultiply(Engine.TensorMatMul(Engine.TensorTranspose(u), target), Engine.Reshape(inverse, new[] { count, 1 }));
        var weights = Engine.Reshape(Engine.TensorMatMul(Engine.TensorTranspose(vh), rotated), new[] { p });
        return Engine.TensorMultiplyScalar(weights, NumOps.Divide(targetScale, scale)).ToVector();
    }

    /// <summary>A copy of a supplied model, trained on the given rows. The supplied model itself stays as it is.</summary>
    private protected static IFullModel<T, Matrix<T>, Vector<T>> TrainCopy(
        IFullModel<T, Matrix<T>, Vector<T>> template, Matrix<T> x, Vector<T> y)
    {
        var copy = template.Clone();
        copy.Train(x, y);
        return copy;
    }

    /// <summary>
    /// The probability of treatment a supplied model gives each row: the second column of a probabilistic classifier's
    /// probabilities, or the prediction of a model whose output is the probability.
    /// </summary>
    private protected Vector<T> PredictProbability(IFullModel<T, Matrix<T>, Vector<T>> model, Matrix<T> x)
    {
        var scores = model is IProbabilisticClassifier<T> classifier
            ? classifier.PredictProbabilities(x).GetColumn(1)
            : model.Predict(x);
        for (int i = 0; i < scores.Length; i++)
        {
            double score = NumOps.ToDouble(scores[i]);
            if (!(score >= 0 && score <= 1))
            {
                throw new InvalidOperationException(
                    $"The propensity model gave {score} for row {i}. It must give the probability of treatment, between 0 and 1.");
            }
        }

        return scores;
    }

    /// <summary>Checks the penalty of the built-in linear model, which a supplied outcome model does not use.</summary>
    private protected static double CheckedLambda(double lambda, IFullModel<T, Matrix<T>, Vector<T>>? outcomeModel)
    {
        if (!(lambda >= 0) || double.IsInfinity(lambda))
            throw new ArgumentOutOfRangeException(nameof(lambda), lambda, "The penalty must be zero or a positive number.");
        if (outcomeModel is not null && lambda != 0)
        {
            throw new ArgumentException(
                "lambda is the penalty of the built-in linear model. Set the penalty on the supplied outcome model instead.", nameof(lambda));
        }

        return lambda;
    }

    /// <summary>Linear predictions <c>X·w + b</c>.</summary>
    private protected Vector<T> PredictLinear(Matrix<T> x, Vector<T> weights, T bias)
        => Engine.TensorAddScalar(Engine.MatrixVectorMultiply(x, weights).AsTensor(), bias).ToVector();

    /// <summary>Hard 0/1 treatment indicators: 1 where the value exceeds 0.5.</summary>
    private protected Vector<int> BinarizeTreatment(Vector<T> treatment)
        => Engine.TensorGreaterThan(treatment.AsTensor(), NumOps.FromDouble(0.5)).Cast<int>().ToVector();

    /// <summary>Ascending row indices whose treatment equals <paramref name="group"/>.</summary>
    private protected Tensor<int> GroupIndices(Vector<int> treatment, int group)
    {
        var coordinates = Engine.TensorNonzero(Engine.TensorEquals(treatment.AsTensor(), group));
        return Engine.Reshape(coordinates, new[] { coordinates.Length });
    }

    /// <summary>The rows of <paramref name="x"/> at <paramref name="rows"/>, in that order.</summary>
    private protected Matrix<T> SelectRows(Matrix<T> x, Tensor<int> rows)
        => Engine.TensorIndexSelect(Tensor<T>.FromMatrix(x), rows, 0).ToMatrix();

    /// <summary>The entries of <paramref name="values"/> at <paramref name="indices"/>, in that order.</summary>
    private protected Vector<T> SelectElements(Vector<T> values, Tensor<int> indices)
        => Engine.TensorIndexSelect(values.AsTensor(), indices, 0).ToVector();

    /// <summary>Every column but the first (the [treatment | covariates] layout's covariates).</summary>
    private protected Matrix<T> DropLeadingColumn(Matrix<T> input)
        => Engine.TensorNarrow(Tensor<T>.FromMatrix(input), 1, 1, input.Columns - 1).ToMatrix();

    /// <summary>
    /// The mean of <paramref name="values"/> and its standard error, sd/√n with the n − 1 sample deviation
    /// (0 for fewer than two values).
    /// </summary>
    private protected (T Mean, T StandardError) MeanWithStandardError(Vector<T> values)
    {
        T mean = Engine.Mean(values);
        T sd = SampleStandardDeviation(values, mean);
        return (mean, NumOps.Divide(sd, NumOps.Sqrt(NumOps.FromDouble(values.Length))));
    }

    /// <summary>
    /// Sample standard deviation (n − 1 denominator) of <paramref name="values"/> about <paramref name="mean"/>; 0 for
    /// fewer than two values, NaN when the mean is NaN. Deviations are scaled by their peak before squaring.
    /// </summary>
    private protected T SampleStandardDeviation(Vector<T> values, T mean)
    {
        int n = values.Length;
        if (NumOps.IsNaN(mean))
            return mean;
        if (n < 2)
            return NumOps.Zero;

        var deviations = Engine.TensorSubtractScalar(values.AsTensor(), mean);
        T peak = Engine.TensorMaxValue(Engine.TensorAbs(deviations));
        if (!NumOps.GreaterThan(peak, NumOps.Zero))
            return NumOps.Zero;

        T sumSquares = Engine.TensorSum(Engine.TensorSquare(Engine.TensorDivideScalar(deviations, peak)));
        return NumOps.Multiply(peak, NumOps.Sqrt(NumOps.Divide(sumSquares, NumOps.FromDouble(n - 1))));
    }

    /// <summary>Per-column peak magnitude of a [n, p] tensor as [1, p], with 1 for an all-zero column.</summary>
    private Tensor<T> ColumnScale(Tensor<T> columns)
    {
        var peak = Engine.ReduceMax(Engine.TensorAbs(columns), new[] { 0 }, true);
        return Engine.TensorWhere(Engine.TensorEquals(peak, NumOps.Zero), Engine.TensorOnesLike(peak), peak);
    }

    /// <summary>
    /// Σ w·v / Σ w for non-negative weights, both scaled by their peaks first so the products cannot overflow a
    /// narrow T. <paramref name="hasWeight"/> is false (and the result zero) when every weight is zero.
    /// </summary>
    private protected T WeightedMean(Tensor<T> values, Tensor<T> weights, out bool hasWeight)
    {
        T weightPeak = Engine.TensorMaxValue(Engine.TensorAbs(weights));
        hasWeight = NumOps.GreaterThan(weightPeak, NumOps.Zero);
        if (!hasWeight)
            return NumOps.Zero;

        T valuePeak = PeakMagnitude(values);
        var w = Engine.TensorDivideScalar(weights, weightPeak);
        var v = Engine.TensorDivideScalar(values, valuePeak);
        return NumOps.Multiply(valuePeak, NumOps.Divide(Engine.TensorSum(Engine.TensorMultiply(w, v)), Engine.TensorSum(w)));
    }

    /// <summary>
    /// Treatment values as 0/1 ints, rejecting anything more than 1e-6 from 0 or 1.
    /// </summary>
    private protected Vector<int> RoundBinaryTreatment(Vector<T> treatment)
    {
        var raw = treatment.AsTensor();
        var rounded = Engine.TensorRound(raw);
        var offInteger = Engine.TensorGreaterThan(Engine.TensorAbs(Engine.TensorSubtract(raw, rounded)), NumOps.FromDouble(1e-6));
        var binary = Engine.TensorAdd(Engine.TensorEquals(rounded, NumOps.Zero), Engine.TensorEquals(rounded, NumOps.One));
        if (Engine.TensorCountNonzero(offInteger) > 0 || Engine.TensorCountNonzero(binary) != treatment.Length)
        {
            throw new ArgumentException("Treatment indicators must be 0 or 1.", nameof(treatment));
        }

        return rounded.Cast<int>().ToVector();
    }

    /// <summary>
    /// For each query propensity score, the reference outcomes (rows where <paramref name="referenceMask"/> is 1)
    /// averaged with Gaussian weights <c>exp(-(e_query - e_ref)² / 0.1)</c>, with the weight sums; the mean is 0
    /// where no reference row carries weight. Queries are processed in blocks so the [block, n] kernel stays bounded.
    /// </summary>
    private protected (Tensor<T> Mean, Tensor<T> SumWeight) PropensityKernelMean(
        Tensor<T> queryScores, Tensor<T> referenceScores, Tensor<T> referenceMask, Vector<T> outcome)
    {
        int m = queryScores.Length;
        int n = referenceScores.Length;
        if (m == 0)
            return (new Tensor<T>(new[] { 0 }), new Tensor<T>(new[] { 0 }));

        var inGroup = Engine.Reshape(referenceMask, new[] { 1, n });
        T outcomeScale = PeakMagnitude(outcome.AsTensor());
        var scaledOutcome = Engine.Reshape(Engine.TensorDivideScalar(outcome.AsTensor(), outcomeScale), new[] { n, 1 });
        var reference = Engine.Reshape(referenceScores, new[] { 1, n });
        T bandwidth = NumOps.FromDouble(0.1);

        int blockRows = Math.Max(1, (1 << 22) / Math.Max(1, n));
        var weightBlocks = new List<Tensor<T>>();
        var outcomeBlocks = new List<Tensor<T>>();
        for (int start = 0; start < m; start += blockRows)
        {
            int rows = Math.Min(blockRows, m - start);
            var query = Engine.Reshape(Engine.TensorNarrow(queryScores, 0, start, rows), new[] { rows, 1 });
            var distance = Engine.TensorSubtract(
                Engine.TensorBroadcastTo(query, new[] { rows, n }), Engine.TensorBroadcastTo(reference, new[] { rows, n }));
            var kernel = Engine.TensorMultiply(
                Engine.TensorExp(Engine.TensorNegate(Engine.TensorDivideScalar(Engine.TensorSquare(distance), bandwidth))),
                Engine.TensorBroadcastTo(inGroup, new[] { rows, n }));

            weightBlocks.Add(Engine.ReduceSum(kernel, new[] { 1 }, false));
            outcomeBlocks.Add(Engine.Reshape(Engine.TensorMatMul(kernel, scaledOutcome), new[] { rows }));
        }

        var sumWeight = Engine.TensorConcatenate(weightBlocks.ToArray(), 0);
        var sumOutcome = Engine.TensorConcatenate(outcomeBlocks.ToArray(), 0);
        var weighted = Engine.TensorGreaterThan(sumWeight, NumOps.Zero);
        var safeWeight = Engine.TensorWhere(weighted, sumWeight, Engine.TensorOnesLike(sumWeight));
        var mean = Engine.TensorMultiply(weighted, Engine.TensorMultiplyScalar(Engine.TensorDivide(sumOutcome, safeWeight), outcomeScale));
        return (mean, sumWeight);
    }

    /// <summary>A [length] tensor holding <paramref name="value"/> everywhere.</summary>
    private protected static Vector<T> Constant(int length, T value)
        => Tensor<T>.CreateDefault(new[] { length }, value).ToVector();

    /// <summary>Peak magnitude of a tensor, or 1 when it is all zeros.</summary>
    private protected T PeakMagnitude(Tensor<T> values)
    {
        T peak = Engine.TensorMaxValue(Engine.TensorAbs(values));
        return NumOps.GreaterThan(peak, NumOps.Zero) ? peak : NumOps.One;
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

    /// <summary>Releases resources held by this causal model. Override + call base for layer/tensor cleanup.</summary>
    protected virtual void Dispose(bool disposing)
    {
        if (_disposed) return;
        _disposed = true;
    }

    /// <summary>
    /// Throws <see cref="ObjectDisposedException"/> if <see cref="Dispose"/> has already
    /// been called. Subclasses must call this from any public entry point that touches
    /// model state. The base class also calls it from <see cref="Train"/>,
    /// <see cref="EstimateAverageTreatmentEffect"/>, <see cref="Serialize"/>,
    /// <see cref="Deserialize"/>, <see cref="SaveModel"/>, <see cref="LoadModel"/>,
    /// <see cref="SaveState"/>, and <see cref="LoadState"/>.
    /// </summary>
    protected void ThrowIfDisposed()
    {
        if (_disposed) throw new System.ObjectDisposedException(GetType().FullName);
    }
}
