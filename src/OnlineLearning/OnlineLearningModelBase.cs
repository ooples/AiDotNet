using System.Text;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.LossFunctions;
using Newtonsoft.Json;

using AiDotNet.Models.Parameters;
namespace AiDotNet.OnlineLearning;

/// <summary>
/// Abstract base class for online (incremental) learning models.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// This base class provides common functionality for online learning models including
/// sample counting, learning rate scheduling, and incremental updates.
/// </para>
/// <para>
/// <b>For Beginners:</b> This class contains shared code that all online learning models need,
/// so each specific model doesn't have to reimplement it.
///
/// Key shared functionality:
/// - Tracking how many samples have been seen
/// - Managing the learning rate (step size for updates)
/// - Converting between single-sample and batch updates
/// - Standard IFullModel interface implementation
/// </para>
/// </remarks>
public abstract partial class OnlineLearningModelBase<T> : IRecordsUsedSeed, IOnlineLearningModel<T>, IModelShape, IParameterManifestProvider, AiDotNet.Models.Parameters.IParameterChunkSource<T>
{
    /// <summary>
    /// Gets the seed the last random draws came from, or null when nothing was drawn or no seed was recorded.
    /// </summary>
    /// <remarks>
    /// With no seed set, a random one is drawn and kept here. Setting the seed to this value repeats the run. It is saved and loaded with the rest of the state.
    /// </remarks>
    public int? UsedSeed { get; private protected set; }

    /// <summary>Enumerates canonical persistent state without flattening tensor-backed components.</summary>
    public virtual IEnumerable<AiDotNet.Models.Parameters.ParameterChunk<T>> GetParameterStateChunks()
        => AiDotNet.Models.Parameters.ParameterChunkRestore<T>.Read(this, typeof(OnlineLearningModelBase<T>), Registry, GetParameters);

    /// <summary>Streams state in the same order as the parameter manifest.</summary>
    public virtual IEnumerable<Tensor<T>> GetParameterChunks()
        => GetParameterStateChunks().Select(chunk => chunk.Tensor);

    /// <summary>Restores tensor-backed chunks on their device and retains custom-setter semantics.</summary>
    public virtual void SetParameterChunks(IEnumerable<Tensor<T>> chunks)
    {
        AiDotNet.Models.Parameters.ParameterChunkRestore<T>.Restore(
            this, typeof(OnlineLearningModelBase<T>), chunks, Registry, SetParameters, OnParametersRestored);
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
        AiDotNet.Helpers.FitSeed.Declare(state, nameof(UsedSeed), () => UsedSeed, seed => UsedSeed = seed);
        state.DeclareInt32("OnlineLearningModelBase.Schedule",
            () => (int)_currentSchedule, schedule => _currentSchedule = (LearningRateSchedule)schedule);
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
    /// Number of samples the model has been trained on.
    /// </summary>
    protected long SampleCount;

    /// <summary>
    /// Initial learning rate.
    /// </summary>
    protected readonly double InitialLearningRate;

    /// <summary>
    /// Learning rate decay schedule type.
    /// </summary>
    protected readonly LearningRateSchedule LearningRateScheduleType;

    // The rate and schedule in use: the ones given to the constructor, or those of the file that was loaded.
    private double _currentInitialRate;
    private LearningRateSchedule _currentSchedule;

    private protected (double InitialRate, LearningRateSchedule Schedule) Rate
    {
        get => (_currentInitialRate, _currentSchedule);
        set => (_currentInitialRate, _currentSchedule) = value;
    }

    /// <summary>
    /// Indicates whether the model has been initialized.
    /// </summary>
    protected bool IsInitialized;

    /// <summary>
    /// Gets the number of features the model was trained on.
    /// </summary>
    protected int NumFeatures { get; set; }

    /// <summary>
    /// Gets or sets the feature names.
    /// </summary>
    public string[]? FeatureNames { get; set; }

    /// <summary>
    /// Gets whether the model is trained (has seen at least one sample).
    /// </summary>
    public bool IsTrained => IsInitialized && SampleCount > 0;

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
    /// Folds the same enumeration the vector does once components are registered. The
    /// previous expression is kept for models not yet converted -- and it is exactly why the
    /// two could disagree: it described the MODEL, not the vector. Measured on
    /// CausalForest: 5 against a 6-element vector after any restore.
    /// </remarks>
    public virtual long ParameterCount
        => Registry.HasComponents ? Registry.ParameterCount : NumFeatures;
    /// <inheritdoc/>
    public virtual Vector<T> SanitizeParameters(Vector<T> parameters) => parameters;

    /// <inheritdoc/>
    public virtual bool SupportsParameterInitialization => ParameterCount > 0;

    /// <summary>
    /// Initializes a new instance of the OnlineLearningModelBase class.
    /// </summary>
    /// <param name="initialLearningRate">Initial learning rate. Default is 0.01.</param>
    /// <param name="learningRateSchedule">Learning rate schedule. Default is InverseScaling.</param>
    protected OnlineLearningModelBase(
        double initialLearningRate = 0.01,
        LearningRateSchedule learningRateSchedule = LearningRateSchedule.InverseScaling)
    {
        if (learningRateSchedule == LearningRateSchedule.Optimal)
        {
            throw new ArgumentException("Only SGDClassifier has the Optimal schedule. Choose another one for online learning.",
                nameof(learningRateSchedule));
        }

        InitialLearningRate = initialLearningRate;
        LearningRateScheduleType = learningRateSchedule;
        _currentInitialRate = initialLearningRate;
        _currentSchedule = learningRateSchedule;
        _defaultLossFunction = new MeanSquaredErrorLoss<T>();
    }

    #region IOnlineLearningModel Implementation

    /// <summary>
    /// Updates the model with a single training example.
    /// </summary>
    public abstract void PartialFit(Vector<T> x, T y);

    /// <summary>
    /// Updates the model with a mini-batch of training examples.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Default implementation calls PartialFit for each sample.
    /// Subclasses can override for more efficient batch processing.
    /// </para>
    /// </remarks>
    public virtual void PartialFit(Matrix<T> x, Vector<T> y)
    {
        if (x.Rows != y.Length)
        {
            throw new ArgumentException(
                $"Number of samples in X ({x.Rows}) must match length of y ({y.Length}).");
        }

        var targets = y.AsSpan().ToArray();
        for (int i = 0; i < x.Rows; i++)
        {
            PartialFit(new Vector<T>(x.GetRowSpan(i).ToArray()), targets[i]);
        }
    }

    /// <summary>
    /// Predicts the target value for a single sample.
    /// </summary>
    public abstract T PredictSingle(Vector<T> x);

    /// <summary>
    /// Gets the number of samples the model has seen.
    /// </summary>
    public long GetSampleCount() => SampleCount;

    /// <summary>
    /// Resets the model to its initial state.
    /// </summary>
    public virtual void Reset()
    {
        SampleCount = 0;
        IsInitialized = false;
        NumFeatures = 0;
    }

    /// <summary>
    /// Gets the current learning rate based on the schedule.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Learning rate typically decreases over time:
    /// - Early training: Large steps to quickly reach good region
    /// - Later training: Small steps to fine-tune without overshooting
    ///
    /// Common schedules:
    /// - Constant: Never changes (simplest)
    /// - Inverse Scaling: η = η₀ / (1 + α × t)
    /// - Exponential: η = η₀ × decay^t
    /// </para>
    /// </remarks>
    public virtual T GetLearningRate()
    {
        return NumOps.FromDouble(Math.Max(ScheduledRate(_currentSchedule, _currentInitialRate, SampleCount), 1e-10));
    }

    /// <summary>The learning rate after a number of samples, for every schedule that depends on nothing else.</summary>
    internal static double ScheduledRate(LearningRateSchedule schedule, double initialRate, long samples)
        => schedule switch
        {
            LearningRateSchedule.InverseScaling => initialRate / (1.0 + 0.0001 * samples),
            LearningRateSchedule.Exponential => initialRate * Math.Pow(0.9999, samples),
            // The truncation here is DELIBERATE and is what makes this a step decay:
            // the rate halves once per 10,000 samples and is flat between steps.
            // Written as an explicit integer division so it reads as intent rather
            // than as the accidental int/int that a reviewer (and CodeQL) sees. Using
            // 10000.0 would silently turn this into a smooth exponential decay and
            // change every schedule that selects StepDecay.
            LearningRateSchedule.StepDecay => initialRate * Math.Pow(0.5, Math.Floor(samples / 10000.0)),
            _ => initialRate
        };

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
            Description = $"{GetType().Name} online learning model",
            AdditionalInfo = new Dictionary<string, object>
            {
                { "SampleCount", SampleCount },
                { "LearningRate", NumOps.ToDouble(GetLearningRate()) },
                { "IsInitialized", IsInitialized }
            }
        };
    }

    /// <summary>
    /// Serializes the model to a byte array.
    /// </summary>
    public virtual byte[] Serialize()
    {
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
        // Persist the trained parameters (weights + bias etc.) so DeepCopy/Clone and
        // save/load actually round-trip the learned model. Previously only the scalar
        // bookkeeping (NumFeatures/SampleCount/IsInitialized) was serialized, so a clone
        // came back with null weights and PredictSingle threw "_weights has not been
        // initialized". Parameters are stored as double[] (via NumOps) so the JSON is
        // type-agnostic; deserialization rebuilds the Vector<T> and calls SetParameters.
        var parameterValues = ConversionsHelper.ToDoubles<T>(GetParameters().AsSpan());

        var modelData = new Dictionary<string, object>
        {
            { "NumFeatures", NumFeatures },
            { "SampleCount", SampleCount },
            { "IsInitialized", IsInitialized },
            { "Parameters", parameterValues }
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
        SampleCount = modelDataObj["SampleCount"]?.ToObject<long>() ?? 0;
        IsInitialized = modelDataObj["IsInitialized"]?.ToObject<bool>() ?? false;

        // Restore the trained parameters (weights + bias etc.). SetParameters rebuilds the
        // subclass's parameter storage and re-derives NumFeatures/IsInitialized; we restore
        // SampleCount afterwards since SetParameters does not touch it. Absent (older data
        // without the field) leaves the model parameter-less, matching the pre-fix behaviour.
        var parametersToken = modelDataObj["Parameters"];
        var parameterValues = parametersToken?.ToObject<double[]>();
        if (parameterValues is { Length: > 0 })
        {
            SetParameters(new Vector<T>(ConversionsHelper.FromDoubles<T>(parameterValues)));
            SampleCount = modelDataObj["SampleCount"]?.ToObject<long>() ?? SampleCount;
        }
    }

    /// <summary>
    /// Standard model training - equivalent to PartialFit.
    /// </summary>
    /// <exception cref="ArgumentException">There are no rows, not one target per row, or missing or infinite values.</exception>
    public virtual void Train(Matrix<T> x, Vector<T> y)
    {
        AiDotNet.Helpers.RegressionTrainingRows.Validate(x, y);
        PartialFit(x, y);
    }

    /// <summary>
    /// Standard prediction - returns predictions for all samples.
    /// </summary>
    /// <exception cref="InvalidOperationException">The model has not learned from any row.</exception>
    /// <exception cref="ArgumentException">The rows have another number of features, or missing or infinite values.</exception>
    public virtual Vector<T> Predict(Matrix<T> input)
    {
        AiDotNet.Helpers.RegressionTrainingRows.ValidateQuery(input, IsInitialized, NumFeatures);
        var predictions = new T[input.Rows];
        for (int i = 0; i < input.Rows; i++)
        {
            predictions[i] = PredictSingle(new Vector<T>(input.GetRowSpan(i).ToArray()));
        }
        return new Vector<T>(predictions);
    }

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
            // The declared state travels with the copy as it does with a saved model. Without it a copy kept the
            // parameters and lost everything else the model had learned (a classifier's classes, for one).
            byte[] serialized = AiDotNet.Models.ModelStateEnvelope.AppendOwned(DeclaredState, SerializeInternalUnchecked());
            var copy = CreateNewInstance();
            if (copy is OnlineLearningModelBase<T> copyBase)
            {
                copyBase.DeserializeInternalUnchecked(
                    AiDotNet.Models.ModelStateEnvelope.ExtractOwned(copyBase.DeclaredState, serialized));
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
    /// <remarks>
    /// Derived online-learning models must override this method to return real
    /// gradients. The default base implementation throws because silently
    /// returning a zero vector would let callers (e.g., gradient-based
    /// optimizers, gradient-norm metrics) proceed as if training were happening
    /// while no real gradient signal flowed through. Online learners that
    /// genuinely don't expose gradients (e.g., closed-form streaming SGD inside
    /// PartialFit) should still override this with an explicit
    /// <c>NotSupportedException</c> message describing the constraint, rather
    /// than relying on the silent-zero default.
    /// </remarks>
    public virtual Vector<T> ComputeGradients(Matrix<T> input, Vector<T> target, ILossFunction<T>? lossFunction = null)
    {
        throw new NotSupportedException(
            $"{GetType().Name}.ComputeGradients was not overridden. Online-learning models " +
            "must provide a real gradient implementation here — the base method previously " +
            "returned a zero vector, which silently masks missing training behavior. If this " +
            "model legitimately handles updates inside PartialFit and exposes no gradient API, " +
            "override ComputeGradients to throw a more specific NotSupportedException.");
    }

    /// <summary>
    /// Applies gradients to update model parameters.
    /// </summary>
    public virtual void ApplyGradients(Vector<T> gradients, T learningRate)
    {
        // Default: no-op (online models typically handle updates in PartialFit)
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

    #region Helper Methods

    /// <summary>
    /// Initializes the model for a given number of features.
    /// </summary>
    protected virtual void Initialize(int numFeatures)
    {
        NumFeatures = numFeatures;
        IsInitialized = true;
    }

    /// <summary>
    /// Ensures the model is initialized, initializing if needed.
    /// </summary>
    protected void EnsureInitialized(Vector<T> x)
    {
        if (!IsInitialized)
        {
            Initialize(x.Length);
        }
        else if (x.Length != NumFeatures)
        {
            throw new ArgumentException(
                $"Feature count mismatch: expected {NumFeatures}, got {x.Length}.");
        }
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

    /// <summary>Releases resources held by this online-learning model. Override + call base for layer/tensor cleanup.</summary>
    protected virtual void Dispose(bool disposing)
    {
        if (_disposed) return;
        _disposed = true;
    }
}

/// <summary>
/// Learning rate schedule types for online learning.
/// </summary>
public enum LearningRateSchedule
{
    /// <summary>
    /// Constant learning rate throughout training.
    /// </summary>
    Constant,

    /// <summary>
    /// Learning rate decreases as 1/t (inverse time scaling).
    /// </summary>
    InverseScaling,

    /// <summary>
    /// Learning rate decreases exponentially.
    /// </summary>
    Exponential,

    /// <summary>
    /// Learning rate drops by half every N samples.
    /// </summary>
    StepDecay,

    /// <summary>
    /// scikit-learn's "optimal" schedule, 1 / (alpha (t0 + t)), for <c>SGDClassifier</c> only. The strength of the penalty,
    /// alpha, sets the rate, so a learning rate has no effect.
    /// </summary>
    Optimal
}
