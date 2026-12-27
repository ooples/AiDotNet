using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Gpu;
using Newtonsoft.Json;
using AiDotNet.Helpers;

using AiDotNet.Models.Parameters;
namespace AiDotNet.Classification.MultiLabel;

/// <summary>
/// Base class for multi-label classification models.
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> This base class provides common functionality for multi-label
/// classifiers. Multi-label classification assigns multiple labels to each sample, unlike
/// traditional classification which assigns exactly one label.</para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
public abstract partial class MultiLabelClassifierBase<T> : IRecordsUsedSeed, IMultiLabelClassifier<T>, IConfigurableModel<T>, IModelShape,
    IParameterManifestProvider, AiDotNet.Models.Parameters.IParameterChunkSource<T>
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
        => AiDotNet.Models.Parameters.ParameterChunkRestore<T>.Read(this, typeof(MultiLabelClassifierBase<T>), Registry, GetParameters);

    /// <summary>Streams state in the same order as the parameter manifest.</summary>
    public virtual IEnumerable<Tensor<T>> GetParameterChunks()
        => GetParameterStateChunks().Select(chunk => chunk.Tensor);

    /// <summary>Restores tensor-backed chunks on their device and retains custom-setter semantics.</summary>
    public virtual void SetParameterChunks(IEnumerable<Tensor<T>> chunks)
    {
        AiDotNet.Models.Parameters.ParameterChunkRestore<T>.Restore(
            this, typeof(MultiLabelClassifierBase<T>), chunks, Registry, SetParameters, OnParametersRestored);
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
    /// Stacks equal-length column vectors into a [length, columns.Count] matrix.
    /// </summary>
    /// <param name="columns">The columns, in order (at least one).</param>
    /// <returns>The matrix whose j-th column is <paramref name="columns"/>[j].</returns>
    private protected Matrix<T> StackColumns(IReadOnlyList<Vector<T>> columns)
    {
        var stacked = new Tensor<T>[columns.Count];
        for (int k = 0; k < stacked.Length; k++)
        {
            stacked[k] = columns[k].AsTensor();
        }

        return Engine.TensorStack(stacked, 1).ToMatrix();
    }

    /// <summary>
    /// 1 where <paramref name="values"/>[i] &gt;= <paramref name="threshold"/>, otherwise 0 (NaN gives 0).
    /// </summary>
    /// <param name="values">The values to threshold.</param>
    /// <param name="threshold">The threshold.</param>
    /// <returns>The 0/1 indicator vector.</returns>
    private protected Vector<T> AtLeast(Vector<T> values, T threshold)
    {
        if (values.Length == 0)
        {
            return new Vector<T>(0);
        }

        var thresholds = new Tensor<T>(new[] { values.Length });
        Engine.TensorFill(thresholds, threshold);
        return Engine.TensorGreaterEqual(values.AsTensor(), thresholds).ToVector();
    }

    /// <summary>
    /// Converts a tensor of exact 0/1 values to the matching integer indicators (same shape).
    /// </summary>
    /// <param name="zeroOne">Values that are exactly 0 or 1.</param>
    /// <returns>The 0/1 integers.</returns>
    private protected Tensor<int> ZeroOneToInt(Tensor<T> zeroOne)
    {
        // argmax over [1 - b, b] picks index b
        int axis = zeroOne.Shape.Length;
        var absent = Engine.ScalarMinusTensor(NumOps.One, zeroOne);
        return Engine.TensorArgMax(Engine.TensorStack(new[] { absent, zeroOne }, axis), axis);
    }

    /// <summary>
    /// <paramref name="epsilon"/> as a T, raised to Half's smallest positive normal value (2^-14) for Half,
    /// where 1e-10 and similar guards would otherwise round to zero; float, double and decimal keep it unchanged.
    /// </summary>
    private protected static T Tolerance(double epsilon)
    {
        const double HalfSmallestNormal = 6.103515625e-05;
        return MathHelper.GetNumericOperations<T>().FromDouble(
            typeof(T) == typeof(Half) ? Math.Max(epsilon, HalfSmallestNormal) : epsilon);
    }

    /// <summary>
    /// <paramref name="values"/> truncated or zero-padded to <paramref name="length"/> elements.
    /// </summary>
    private protected static Vector<T> FitToLength(Vector<T> values, int length)
    {
        if (values.Length == length)
        {
            return values;
        }

        if (values.Length > length)
        {
            return values.GetSubVector(0, length);
        }

        return Vector<T>.Concatenate(values, new Vector<T>(length - values.Length));
    }

    /// <summary>
    /// Gets the numeric operations provider for type T.
    /// </summary>
    protected INumericOperations<T> NumOps { get; }

    /// <summary>
    /// Gets the classifier options.
    /// </summary>
    protected ClassifierOptions<T> Options { get; }

    /// <inheritdoc/>
    public virtual ModelOptions GetOptions() => Options;

    /// <summary>
    /// Gets the regularization method used to prevent overfitting.
    /// </summary>
    protected IRegularization<T, Matrix<T>, Vector<T>> Regularization { get; }

    /// <summary>
    /// Gets or sets the number of possible labels.
    /// </summary>
    public int NumLabels { get; set; }

    /// <summary>
    /// Gets or sets the number of features.
    /// </summary>
    public int NumFeatures { get; set; }

    /// <summary>
    /// Gets or sets the number of classes (typically 2 for binary classification per label).
    /// </summary>
    public int NumClasses { get; set; }

    /// <summary>
    /// Gets or sets the classification task type.
    /// </summary>
    public ClassificationTaskType TaskType { get; set; }

    /// <summary>
    /// Gets or sets the label names if available.
    /// </summary>
    public string[]? LabelNames { get; set; }

    /// <summary>
    /// Gets or sets the feature names.
    /// </summary>
    public string[]? FeatureNames { get; set; }

    /// <summary>
    /// The default loss function for this classifier.
    /// </summary>
    private readonly ILossFunction<T> _defaultLossFunction;

    /// <summary>
    /// Initializes a new instance of the MultiLabelClassifierBase class.
    /// </summary>
    /// <param name="options">Configuration options for the classifier.</param>
    /// <param name="regularization">Regularization method to prevent overfitting.</param>
    protected MultiLabelClassifierBase(
        ClassifierOptions<T>? options = null,
        IRegularization<T, Matrix<T>, Vector<T>>? regularization = null)
    {
        NumOps = MathHelper.GetNumericOperations<T>();
        Options = options ?? new ClassifierOptions<T>();
        Regularization = regularization ?? new NoRegularization<T, Matrix<T>, Vector<T>>();
        TaskType = Options.TaskType;
        _defaultLossFunction = new BinaryCrossEntropyLoss<T>();
    }

    /// <summary>
    /// Trains the multi-label classifier.
    /// </summary>
    /// <param name="features">Feature matrix [n_samples, n_features].</param>
    /// <param name="labels">Binary label matrix [n_samples, n_labels].</param>
    public void Train(Matrix<T> features, Matrix<T> labels)
    {
        ThrowIfDisposed();
        if (features is null)
        {
            throw new ArgumentNullException(nameof(features));
        }

        if (labels is null)
        {
            throw new ArgumentNullException(nameof(labels));
        }

        if (features.Rows != labels.Rows)
        {
            throw new ArgumentException(
                $"Features row count ({features.Rows}) must match labels row count ({labels.Rows}).",
                nameof(labels));
        }

        NumFeatures = features.Columns;
        NumLabels = labels.Columns;
        NumClasses = 2; // Binary classification per label
        try
        {
            TrainMultiLabelCore(features, labels);
        }
        catch
        {
            // A stopped or failed fit has overwritten part of the earlier one: without labels the model counts as untrained
            NumLabels = 0;
            throw;
        }
        finally
        {
            // Training replaces the fitted parts. Parameters read earlier would otherwise keep pointing at the old ones,
            // and a copy or a saved model would get the parameters of the fit before.
            InvalidateParameterComponents();
        }
    }

    /// <summary>
    /// Core training implementation to be overridden by derived classes.
    /// </summary>
    /// <param name="features">Feature matrix.</param>
    /// <param name="labels">Label matrix.</param>
    protected abstract void TrainMultiLabelCore(Matrix<T> features, Matrix<T> labels);

    /// <summary>
    /// Predicts binary label indicators for input samples.
    /// </summary>
    /// <param name="features">Feature matrix.</param>
    /// <returns>Binary label matrix.</returns>
    public virtual Matrix<T> Predict(Matrix<T> features)
    {
        ThrowIfDisposed();
        if (NumLabels == 0)
        {
            throw new InvalidOperationException("Model must be trained before making predictions.");
        }

        var probabilities = PredictProbabilities(features);
        if (features.Rows == 0)
        {
            return new Matrix<T>(features.Rows, NumLabels);
        }

        // Label present when its probability is strictly above 0.5
        var probs = LeadingBlock(Tensor<T>.FromMatrix(probabilities), features.Rows, NumLabels);
        return Engine.TensorGreaterThan(probs, NumOps.FromDouble(0.5)).ToMatrix();
    }

    /// <summary>
    /// The leading [rows, columns] block of a 2-D tensor (the tensor itself when it already has that shape).
    /// </summary>
    private static Tensor<T> LeadingBlock(Tensor<T> values, int rows, int columns)
    {
        var block = values.Shape[0] == rows ? values : values.Slice(0, 0, rows);
        return block.Shape[1] == columns ? block : block.Slice(1, 0, columns);
    }

    /// <summary>
    /// Predicts label probabilities for input samples.
    /// </summary>
    /// <param name="features">Feature matrix.</param>
    /// <returns>Probability matrix.</returns>
    public Matrix<T> PredictProbabilities(Matrix<T> features)
    {
        return PredictMultiLabelProbabilities(features);
    }

    /// <summary>
    /// Core probability prediction implementation to be overridden by derived classes.
    /// </summary>
    /// <param name="input">Input feature matrix.</param>
    /// <returns>Probability matrix.</returns>
    public abstract Matrix<T> PredictMultiLabelProbabilities(Matrix<T> input);

    /// <summary>
    /// The components the parameters of this model live in. Empty until the model registers
    /// some, in which case the surfaces below fall back to what they always did.
    /// </summary>
    private ParameterComponentRegistry<T> _parameterRegistry = new();
    private bool _componentsRegistered;

    /// <summary>
    /// Drops the registered parameter components, so the next parameter access registers them again against the
    /// fields as they are now. Call it when a restore installs components the constructor did not build, such as
    /// the classifiers training creates; otherwise the registry keeps pointing at what was there before.
    /// </summary>
    protected void InvalidateParameterComponents()
    {
        _parameterRegistry = new ParameterComponentRegistry<T>();
        _componentsRegistered = false;
    }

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
        => Registry.HasComponents ? Registry.ParameterCount : GetParameters().Length;
    /// <summary>
    /// Gets the model type for this classifier.
    /// </summary>

    /// <summary>
    /// Creates a new instance of this model type.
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
    protected virtual IFullModel<T, Matrix<T>, Matrix<T>> CreateNewInstance()
        => (IFullModel<T, Matrix<T>, Matrix<T>>)AiDotNet.Models.CloneEngine.CopyConfiguration(this);

    /// <inheritdoc />
    public virtual IFullModel<T, Matrix<T>, Matrix<T>> WithParameters(Vector<T> parameters)
    {
        // A full copy: a new instance has no fitted parts yet for the parameters to go into
        var clone = DeepCopy();
        ((IParameterizable<T, Matrix<T>, Matrix<T>>)clone).SetParameters(parameters);
        return clone;
    }

    /// <inheritdoc />
    public virtual void ApplyGradients(Vector<T> gradients, T learningRate)
    {
        var parameters = GetParameters();
        var updated = (Vector<T>)Engine.Subtract(parameters, Engine.Multiply(gradients, learningRate));
        SetParameters(updated);
    }

    /// <inheritdoc/>
    public virtual Vector<T> SanitizeParameters(Vector<T> parameters) => parameters;

    /// <inheritdoc/>
    public virtual bool SupportsParameterInitialization => ParameterCount > 0;

    /// <inheritdoc />
    public virtual ILossFunction<T> DefaultLossFunction => _defaultLossFunction;

    /// <inheritdoc />
    public virtual ModelMetadata<T> GetModelMetadata()
    {
        return new ModelMetadata<T>
        {
            FeatureCount = NumFeatures,
            Complexity = NumFeatures * NumLabels,
            Description = $"{GetType().Name} multi-label classifier with {NumFeatures} features and {NumLabels} labels",
            AdditionalInfo = new Dictionary<string, object>
            {
                { "NumLabels", NumLabels },
                { "NumClasses", NumClasses },
                { "TaskType", TaskType.ToString() },
                { "LabelNames", LabelNames ?? Array.Empty<string>() }
            }
        };
    }

    /// <inheritdoc />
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
            { "NumLabels", NumLabels },
            { "NumFeatures", NumFeatures },
            { "NumClasses", NumClasses },
            { "TaskType", (int)TaskType },
            { "LabelNames", LabelNames ?? Array.Empty<string>() },
            { "Parameters", GetParameters().ToArray() },
            { "RegularizationOptions", Regularization.GetOptions() }
        };

        var modelMetadata = GetModelMetadata();
        modelMetadata.ModelData = Encoding.UTF8.GetBytes(JsonConvert.SerializeObject(modelData));

        return Encoding.UTF8.GetBytes(JsonConvert.SerializeObject(modelMetadata));
    }

    /// <inheritdoc />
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

        if (modelMetadata is null || modelMetadata.ModelData is null)
        {
            throw new InvalidOperationException("Deserialization failed: The model data is invalid or corrupted.");
        }

        var modelDataString = Encoding.UTF8.GetString(modelMetadata.ModelData);
        var modelDataObj = JsonConvert.DeserializeObject<Newtonsoft.Json.Linq.JObject>(modelDataString);

        if (modelDataObj is null)
        {
            throw new InvalidOperationException("Deserialization failed: The model data is invalid or corrupted.");
        }

        NumLabels = modelDataObj["NumLabels"]?.ToObject<int>() ?? 0;
        NumFeatures = modelDataObj["NumFeatures"]?.ToObject<int>() ?? 0;
        NumClasses = modelDataObj["NumClasses"]?.ToObject<int>() ?? 2;
        TaskType = (ClassificationTaskType)(modelDataObj["TaskType"]?.ToObject<int>() ?? 0);
        LabelNames = modelDataObj["LabelNames"]?.ToObject<string[]>();

        // The declared state restored before this may have replaced the parts the parameters live in
        InvalidateParameterComponents();
        var parameterValues = modelDataObj["Parameters"]?.ToObject<T[]>() ?? Array.Empty<T>();
        if (parameterValues.Length > 0)
        {
            SetParameters(Vector<T>.Wrap(parameterValues));
        }
    }

    /// <inheritdoc />
    public virtual int[] GetInputShape()
    {
        return new[] { NumFeatures };
    }

    /// <inheritdoc/>
    public virtual int[] GetOutputShape()
    {
        return new[] { NumLabels };
    }

    /// <inheritdoc/>
    public virtual DynamicShapeInfo GetDynamicShapeInfo()
    {
        return DynamicShapeInfo.None;
    }


    /// <inheritdoc />
    public virtual void SaveModel(string path)
    {
        ThrowIfDisposed();
        if (string.IsNullOrWhiteSpace(path))
        {
            throw new ArgumentException("File path cannot be null or empty.", nameof(path));
        }

        var fullPath = System.IO.Path.GetFullPath(path);
        var directory = System.IO.Path.GetDirectoryName(fullPath);
        if (!string.IsNullOrEmpty(directory) && !System.IO.Directory.Exists(directory))
        {
            System.IO.Directory.CreateDirectory(directory);
        }

        byte[] serializedData = Serialize();
        byte[] envelopedData = ModelFileHeader.WrapWithHeader(
            serializedData, this, GetInputShape(), GetOutputShape(), SerializationFormat.Json,
            GetDynamicShapeInfo());
        System.IO.File.WriteAllBytes(fullPath, envelopedData);
    }

    /// <inheritdoc />
    public virtual void LoadModel(string path)
    {
        ThrowIfDisposed();
        if (string.IsNullOrWhiteSpace(path))
        {
            throw new ArgumentException("File path cannot be null or empty.", nameof(path));
        }

        var fullPath = System.IO.Path.GetFullPath(path);
        if (!System.IO.File.Exists(fullPath))
        {
            throw new System.IO.FileNotFoundException($"Model file not found: {fullPath}", fullPath);
        }

        byte[] serializedData = System.IO.File.ReadAllBytes(fullPath);

        // Extract payload from AIMF envelope if present; use raw bytes for legacy files
        if (ModelFileHeader.HasHeader(serializedData))
        {
            serializedData = ModelFileHeader.ExtractPayload(serializedData);
        }

        Deserialize(serializedData);
    }

    /// <inheritdoc />
    public virtual void SaveState(System.IO.Stream stream)
    {
        ThrowIfDisposed();
        byte[] serializedData = Serialize();
        stream.Write(serializedData, 0, serializedData.Length);
    }

    /// <inheritdoc />
    public virtual void LoadState(System.IO.Stream stream)
    {
        ThrowIfDisposed();
        using var memoryStream = new System.IO.MemoryStream();
        stream.CopyTo(memoryStream);
        byte[] serializedData = memoryStream.ToArray();
        Deserialize(serializedData);
    }

    /// <inheritdoc />
    public virtual IEnumerable<int> GetActiveFeatureIndices()
    {
        for (int i = 0; i < NumFeatures; i++)
        {
            yield return i;
        }
    }

    /// <inheritdoc />
    public virtual void SetActiveFeatureIndices(IEnumerable<int> featureIndices)
    {
        // Default: no feature selection support. Subclasses that support
        // feature selection should override this method.
        throw new NotSupportedException(
            $"{GetType().Name} does not support feature selection. " +
            "Override SetActiveFeatureIndices to implement this capability.");
    }

    /// <inheritdoc />
    public virtual bool IsFeatureUsed(int featureIndex)
    {
        if (featureIndex < 0 || featureIndex >= NumFeatures)
        {
            throw new ArgumentOutOfRangeException(nameof(featureIndex),
                $"Feature index must be between 0 and {NumFeatures - 1}");
        }
        return true;
    }

    /// <inheritdoc />
    public virtual Dictionary<string, T> GetFeatureImportance()
    {
        var result = new Dictionary<string, T>();
        for (int i = 0; i < NumFeatures; i++)
        {
            string featureName = FeatureNames is not null && i < FeatureNames.Length
                ? FeatureNames[i]
                : $"Feature_{i}";
            result[featureName] = NumOps.One;
        }
        return result;
    }

    /// <inheritdoc />
    public virtual IFullModel<T, Matrix<T>, Matrix<T>> DeepCopy()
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
            if (copy is MultiLabelClassifierBase<T> copyBase)
            {
                serialized = AiDotNet.Models.ModelStateEnvelope.ExtractOwned(
                    copyBase.DeclaredState, serialized);
                copyBase.DeserializeInternalUnchecked(serialized);
            }
            else
            {
                copy.Deserialize(serialized);
            }
            return copy;
        }
    }

    /// <inheritdoc />
    public virtual IFullModel<T, Matrix<T>, Matrix<T>> Clone()
    {
        return DeepCopy();
    }

    /// <inheritdoc />
    public virtual Vector<T> ComputeGradients(Matrix<T> input, Matrix<T> target, ILossFunction<T>? lossFunction = null)
    {
        var loss = lossFunction ?? _defaultLossFunction;
        var predictions = PredictProbabilities(input);
        var parameters = GetParameters();
        if (parameters.Length == 0)
        {
            return new Vector<T>(0);
        }

        // Mean of (pred - actual) / (pred * (1 - pred) + 1e-15) over all samples and labels, divided
        // before summing (the sum and the rows x labels x parameters count overflow Half past 65504)
        var engine = Engine;
        T meanGradient = NumOps.Zero;
        if (input.Rows > 0 && NumLabels > 0)
        {
            var pred = LeadingBlock(Tensor<T>.FromMatrix(predictions), input.Rows, NumLabels);
            var actual = LeadingBlock(Tensor<T>.FromMatrix(target), input.Rows, NumLabels);
            var variance = engine.TensorMultiply(pred, engine.ScalarMinusTensor(NumOps.One, pred));
            var deriv = engine.TensorDivide(engine.TensorSubtract(pred, actual),
                engine.TensorAddScalar(variance, Tolerance(1e-15)));
            meanGradient = engine.TensorSum(engine.TensorMultiplyScalar(deriv, NumOps.FromDouble(1.0 / ((double)input.Rows * NumLabels))));
        }

        // Average gradient, spread evenly over every parameter
        var gradients = new Vector<T>(parameters.Length);
        engine.TensorFill(gradients.AsTensor(), NumOps.FromDouble(NumOps.ToDouble(meanGradient) / parameters.Length));
        return gradients;
    }

    // --- IDisposable (issue #1136 plan part 3) ---

    private bool _disposed;

    /// <inheritdoc/>
    public void Dispose()
    {
        Dispose(disposing: true);
        System.GC.SuppressFinalize(this);
    }

    /// <summary>Releases resources held by this multi-label classifier. Override + call base for layer/tensor cleanup.</summary>
    protected virtual void Dispose(bool disposing)
    {
        if (_disposed) return;
        _disposed = true;
    }

    /// <summary>
    /// Throws <see cref="ObjectDisposedException"/> if <see cref="Dispose"/> has already
    /// been called. Subclasses must call this from any public entry point that touches
    /// model state.
    /// </summary>
    protected void ThrowIfDisposed()
    {
        if (_disposed) throw new System.ObjectDisposedException(GetType().FullName);
    }
}
