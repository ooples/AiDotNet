using AiDotNet.Clustering.DistanceMetrics;
using System.Text;
using AiDotNet.Clustering.Interfaces;
using AiDotNet.Clustering.Options;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Factories;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.Models.Parameters;
using AiDotNet.Models;
using AiDotNet.Models.Options;
using AiDotNet.Regularization;
using AiDotNet.Tensors.Helpers;
using Newtonsoft.Json;

namespace AiDotNet.Clustering.Base;

/// <summary>
/// Provides a base implementation for clustering algorithms that group similar data points together.
/// </summary>
/// <typeparam name="T">The numeric data type used for calculations (e.g., float, double).</typeparam>
public abstract partial class ClusteringBase<T> : IRecordsUsedSeed, IClustering<T>, IConfigurableModel<T>, IModelShape,
    IParameterizable<T, Matrix<T>, Vector<T>>, IFeatureAware, IGradientComputable<T, Matrix<T>, Vector<T>>,
    IParameterManifestProvider, AiDotNet.Models.Parameters.IParameterChunkSource<T>
{
    /// <summary>Enumerates canonical persistent state without flattening tensor-backed components.</summary>
    public virtual IEnumerable<AiDotNet.Models.Parameters.ParameterChunk<T>> GetParameterStateChunks()
        => AiDotNet.Models.Parameters.ParameterChunkRestore<T>.Read(this, typeof(ClusteringBase<T>), Registry, GetParameters);

    /// <summary>Streams state in the same order as the parameter manifest.</summary>
    public virtual IEnumerable<Tensor<T>> GetParameterChunks()
        => GetParameterStateChunks().Select(chunk => chunk.Tensor);

    /// <summary>Restores tensor-backed chunks on their device and retains custom-setter semantics.</summary>
    public virtual void SetParameterChunks(IEnumerable<Tensor<T>> chunks)
    {
        AiDotNet.Models.Parameters.ParameterChunkRestore<T>.Restore(
            this, typeof(ClusteringBase<T>), chunks, Registry, SetParameters, OnParametersRestored);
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
    /// <summary>Whether the caller created this instance with options. Only models that need them after loading set it.</summary>
    [AiDotNet.Attributes.Scratch]
    private protected bool OptionsGiven { get; set; }

    /// <summary>False after loading a file that does not say which options the model was trained with.</summary>
    [AiDotNet.Attributes.Scratch]
    private protected bool OptionsKnown { get; private set; } = true;

    /// <summary>
    /// The options that a loaded model uses, apart from the distance metric, or null if there are none. A file without options then only
    /// loads into an instance that was created with some.
    /// </summary>
    private protected virtual string? OptionsNeededAfterLoading => null;

    /// <summary>Whether <see cref="ClusteringOptions{T}.DistanceMetric"/> has an effect on this model.</summary>
    private protected virtual bool UsesDistanceMetric => true;

    /// <summary>
    /// The rule for assigning rows when <see cref="ClusteringOptions{T}.PredictionRule"/> is not set, or null for a model that
    /// has a rule of its own and cannot use another one.
    /// </summary>
    private protected virtual ClusterPredictionRule? DefaultPredictionRule => null;

    /// <summary>Whether the algorithm chooses points that stand for its clusters, which ModelPoints needs.</summary>
    private protected virtual bool HasModelPoints => false;

    // The rule of the last fit and its points. Declared by hand, because files of older versions do not have them.
    [AiDotNet.Attributes.Scratch]
    private ClusterPredictionRule? _fittedRule;
    [AiDotNet.Attributes.Scratch]
    private Matrix<T>? _predictionPoints;
    [AiDotNet.Attributes.Scratch]
    private int[]? _predictionOwners;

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
        FitSeed.Declare(state, nameof(UsedSeed), () => UsedSeed, seed => UsedSeed = seed);
        UnsavedOptions.Declare(state, () => Options, () => OptionsGiven, () => OptionsNeededAfterLoading, known => OptionsKnown = known, NoticeAfterLoading);
        DistanceMetricState.Declare(state, () => Options, UsesDistanceMetric ? NoticeAfterLoading : null);
        state.Declare(
            $"{nameof(ClusteringBase<T>)}.{nameof(TrainingDataRef)}",
            () =>
            {
                RequireSavedRowsForRule(_fittedRule);
                return WritesTrainingRows || PredictsFromTrainingRows ? TrainingDataRef : null;
            },
            rows => TrainingDataRef = rows);
        // A file without a rule is from an older version and keeps predicting as it did: training rows it recognizes get their
        // label, other rows the nearest center.
        state.Declare(
            "ClusteringBase.PredictionRule",
            () => _fittedRule is { } rule ? new[] { (int)rule } : null,
            value => _fittedRule = value is { Length: 1 } ? (ClusterPredictionRule)value[0] : null);
        state.ResetWhenAbsent("ClusteringBase.PredictionRule", () => _fittedRule = null);
        state.Declare("ClusteringBase.PredictionPoints", () => _predictionPoints, points => _predictionPoints = points);
        state.ResetWhenAbsent("ClusteringBase.PredictionPoints", () => _predictionPoints = null);
        state.Declare("ClusteringBase.PredictionOwners", () => _predictionOwners, owners => _predictionOwners = owners);
        state.ResetWhenAbsent("ClusteringBase.PredictionOwners", () => _predictionOwners = null);
        state.Declare(
            "ClusteringBase.ImportanceSample",
            () => new[] { _importance.Seed, WritesTrainingRows ? _importance.Seen : 0 },
            values => (_importance.Seed, _importance.Seen) = values is { Length: 2 } ? (values[0], values[1]) : (0, 0));
        state.Declare(
            "ClusteringBase.ImportanceRows",
            () => WritesTrainingRows ? _importance.Rows : null,
            rows => _importance.Rows = rows ?? Array.Empty<double>());
    }

    /// <summary>Tells the caller what a loaded file does not contain.</summary>
    private protected void NoticeAfterLoading(string notice)
        => Console.WriteLine($"[AiDotNet] Warning: {GetType().Name.Split('`')[0]}: {notice}");

    /// <summary>Declares what loading does with files of older versions. Runs after all state is declared.</summary>
    /// <param name="state">The registry.</param>
    private protected virtual void RegisterOlderFiles(AiDotNet.Models.ModelStateRegistry<T> state)
    {
    }

    /// <summary>
    /// Clears a fitted value when a file does not have it, so that <see cref="Predict"/> can tell a file of an older version, whose
    /// clusters it assigns as that version did, and never uses the value of an earlier fit of this instance.
    /// </summary>
    /// <param name="state">The registry, which already has the entry.</param>
    /// <param name="name">The name of the entry.</param>
    /// <param name="clear">Clears the value.</param>
    private protected void ClearInOlderFiles(AiDotNet.Models.ModelStateRegistry<T> state, string name, Action clear)
        => state.ResetWhenAbsent(name, () =>
        {
            clear();
            NoticeAfterLoading(
                "This file is from an older version, which clustered or assigned rows in another way. Predict gives the same clusters as " +
                "that version. Train the model again to use the current method.");
        });

    /// <summary>
    /// Whether state from which training rows can be read is written now: because
    /// <see cref="ClusteringOptions{T}.SaveTrainingRows"/> asks for it, or because the caller that serializes this
    /// model does (a copy in memory, or a result saved with its training data).
    /// </summary>
    private protected bool WritesTrainingRows => SavedTrainingRows.Included || Options.SaveTrainingRows;

    /// <summary>Whether the rule for new rows compares them with training rows, so that a saved model needs those.</summary>
    private protected virtual bool PredictsFromTrainingRows => false;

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
                RegisterOlderFiles(_declaredState);
            }
            return _declaredState;
        }
    }
    /// <summary>
    /// Gets the numeric operations for the specified type T.
    /// </summary>
    protected INumericOperations<T> NumOps { get; private set; }

    /// <summary>
    /// Gets the global execution engine for vector operations.
    /// </summary>
    protected IEngine Engine => AiDotNetEngine.Current;

    /// <summary>
    /// Reference to the training data matrix. Used for safe in-sample prediction
    /// checks via ReferenceEquals (not row count which is unreliable). Models that predict through
    /// <see cref="PredictKeepingTrainingLabels"/> store a private copy here instead (see
    /// <see cref="RetainLabelledTrainingRows"/>), because that method compares query rows with these rows' values.
    /// </summary>
    /// <remarks>
    /// Saved files leave it out unless <see cref="ClusteringOptions{T}.SaveTrainingRows"/> is set or the model's rule for
    /// new rows needs it. <c>Scratch</c> only takes it from the generated state; it is declared by hand.
    /// </remarks>
    [AiDotNet.Attributes.Scratch]
    protected Matrix<T>? TrainingDataRef { get; set; }

    /// <summary>
    /// Stores a private copy of the training rows as <see cref="TrainingDataRef"/>: a caller that edits its matrix after
    /// training must not change which rows count as training rows in <see cref="PredictKeepingTrainingLabels"/>.
    /// </summary>
    private protected void RetainLabelledTrainingRows(Matrix<T> x) => TrainingDataRef = x.Clone();

    /// <summary>
    /// Gets the clustering options.
    /// </summary>
    protected ClusteringOptions<T> Options { get; private set; }

    /// <inheritdoc/>
    public virtual ModelOptions GetOptions() => Options;

    /// <summary>
    /// Gets the regularization method.
    /// </summary>
    protected IRegularization<T, Matrix<T>, Vector<T>> Regularization { get; private set; }

    /// <summary>
    /// Gets the default loss function.
    /// </summary>
    private readonly ILossFunction<T> _defaultLossFunction;

    /// <inheritdoc/>
    public int NumClusters { get; protected set; }

    /// <inheritdoc/>
    public Matrix<T>? ClusterCenters { get; protected set; }

    /// <inheritdoc/>
    public Vector<T>? Labels { get; protected set; }

    /// <inheritdoc/>
    public T? Inertia { get; protected set; }

    /// <summary>
    /// Gets the seed of the random numbers in the last fit, or null when no fit has used any.
    /// </summary>
    /// <remarks>
    /// With <see cref="AiDotNet.Models.Options.ModelOptions.Seed"/> unset, every fit draws a new seed, as scikit-learn's
    /// random_state=None does. Setting Seed to this value repeats that fit exactly. It is saved and loaded with the
    /// model.
    /// </remarks>
    public int? UsedSeed { get; private protected set; }

    /// <summary>
    /// Gets or sets whether the model has been trained.
    /// </summary>
    public bool IsTrained { get; protected set; }

    /// <summary>
    /// Gets or sets the number of features.
    /// </summary>
    public int NumFeatures { get; protected set; }

    /// <summary>
    /// Gets or sets the feature names.
    /// </summary>
    public string[]? FeatureNames { get; set; }

    /// <summary>
    /// Gets the expected parameter count.
    /// </summary>
    protected virtual long ExpectedParameterCount => (long)NumFeatures * NumClusters;

    /// <summary>
    /// Random number generator.
    /// </summary>
    protected Random? Random { get; set; }

    /// <summary>
    /// Initializes a new instance of the ClusteringBase class.
    /// </summary>
    protected ClusteringBase(
        ClusteringOptions<T>? options = null,
        IRegularization<T, Matrix<T>, Vector<T>>? regularization = null,
        ILossFunction<T>? lossFunction = null)
    {
        Regularization = regularization ?? new NoRegularization<T, Matrix<T>, Vector<T>>();
        NumOps = MathHelper.GetNumericOperations<T>();
        Options = options ?? new ClusteringOptions<T>();
        _defaultLossFunction = lossFunction ?? new MeanSquaredErrorLoss<T>();
        Random = Options.Seed.HasValue
            ? RandomHelper.CreateSeededRandom(Options.Seed.Value)
            : RandomHelper.CreateSecureRandom();
    }

    /// <inheritdoc/>
    public abstract void Train(Matrix<T> x, Vector<T> y);

    /// <summary>
    /// Fits the model on data (unsupervised).
    /// </summary>
    public virtual void Fit(Matrix<T> x)
    {
        TrainingDataRef = x;
        var y = new Vector<T>(x.Rows);
        Train(x, y);
    }

    /// <summary>
    /// Trains the model on data (unsupervised convenience method).
    /// </summary>
    public virtual void Train(Matrix<T> x)
    {
        TrainingDataRef = x;
        var y = new Vector<T>(x.Rows);
        Train(x, y);
    }

    /// <summary>
    /// Validates that the model has been trained.
    /// </summary>
    protected void ValidateIsTrained()
    {
        if (!IsTrained)
        {
            throw new InvalidOperationException("Model must be trained before performing this operation.");
        }
    }

    /// <inheritdoc/>
    public abstract Vector<T> Predict(Matrix<T> input);

    /// <inheritdoc/>
    public virtual Vector<T> FitPredict(Matrix<T> x)
    {
        Fit(x);
        return Labels ?? Predict(x);
    }

    /// <inheritdoc/>
    public virtual Matrix<T> Transform(Matrix<T> x)
    {
        x = SelectedColumns(x);
        if (ClusterCenters is null)
        {
            throw new InvalidOperationException("Transform requires cluster centers.");
        }

        return ClusteringTensorOps.Distances(x, ActiveCenters(ClusterCenters, NumClusters));
    }

    /// <summary>
    /// The first <paramref name="count"/> rows of the centers (the whole matrix when it already has that many rows).
    /// </summary>
    private static Matrix<T> ActiveCenters(Matrix<T> centers, int count)
        => centers.Rows == count ? centers : centers.GetSubMatrix(0, 0, count, centers.Columns);

    /// <summary>
    /// Computes distance between a sample and a cluster center.
    /// </summary>
    protected virtual T ComputeDistance(Matrix<T> x, int sampleIndex, Matrix<T> centers, int clusterIndex)
    {
        return NumOps.Sqrt(ComputeSquaredDistance(x, sampleIndex, centers, clusterIndex));
    }

    /// <summary>
    /// Computes squared distance.
    /// </summary>
    protected T ComputeSquaredDistance(Matrix<T> x, int sampleIndex, Matrix<T> centers, int clusterIndex)
    {
        var diff = Engine.Subtract(x.GetRow(sampleIndex), centers.GetRow(clusterIndex));
        return Engine.DotProduct(diff, diff);
    }

    /// <summary>
    /// Computes inertia.
    /// </summary>
    protected virtual T ComputeInertia(Matrix<T> x, Vector<T> labels, Matrix<T> centers)
    {
        // Labels outside [0, NumClusters) (noise, unassigned) do not contribute.
        int k = Math.Min(NumClusters, centers.Rows);
        return ClusteringTensorOps.Inertia(x, labels, ActiveCenters(centers, k));
    }

    /// <summary>
    /// Gets a row from a matrix.
    /// </summary>
    protected Vector<T> GetRow(Matrix<T> matrix, int rowIndex)
    {
        return matrix.GetRow(rowIndex);
    }

    /// <summary>
    /// Sets a row in a matrix.
    /// </summary>
    protected void SetRow(Matrix<T> matrix, int rowIndex, Vector<T> values)
    {
        Engine.SetRow(matrix, rowIndex, values.Length == matrix.Columns ? values : values.GetSubVector(0, matrix.Columns));
    }

    #region IFullModel Implementation

    /// <summary>
    /// Returns the model type identifier.
    /// </summary>

    /// <inheritdoc/>
    public virtual ModelMetadata<T> GetModelMetadata()
    {
        return new ModelMetadata<T>
        {
            FeatureCount = InputWidth,
            AdditionalInfo = new Dictionary<string, object>
            {
                ["NumClusters"] = NumClusters,
                ["HasCenters"] = ClusterCenters is not null
            }
        };
    }

    /// <inheritdoc/>
    public virtual byte[] Serialize()
    {
        ModelPersistenceGuard.EnforceBeforeSerialize();
        var modelData = new Dictionary<string, object?>
        {
            { "NumClusters", NumClusters },
            { "NumFeatures", NumFeatures },
            { "ClusterCenters", ClusterCenters is not null ? MatrixToRowArrays(ClusterCenters) : null },
            { "Labels", Labels is not null ? ToDoubles(Labels.AsTensor()) : null },
            { "Inertia", Inertia is not null ? NumOps.ToDouble(Inertia) : (double?)null },
            { "RegularizationOptions", Regularization.GetOptions() }
        };

        var modelMetadata = GetModelMetadata();
        modelMetadata.ModelData = Encoding.UTF8.GetBytes(JsonConvert.SerializeObject(modelData));

        using (SavedTrainingRows.Include(Options.SaveTrainingRows))
        {
            return AiDotNet.Models.ModelStateEnvelope.AppendOwned(DeclaredState, Encoding.UTF8.GetBytes(JsonConvert.SerializeObject(modelMetadata)));
        }
    }

    /// <inheritdoc/>
    public virtual void Deserialize(byte[] modelData)
    {
        // Strips and applies any declared-state trailer, so the body below reads the payload
        // exactly as it did before this existed.
        ModelPersistenceGuard.EnforceBeforeDeserialize();
        int payloadLength = modelData.Length;
        modelData = AiDotNet.Models.ModelStateEnvelope.ExtractOwned(DeclaredState, modelData);
        // The declared state carries IsTrained itself; only a payload written before that existed needs it inferred.
        bool stateCarriedTrainedFlag = modelData.Length != payloadLength;
        var jsonString = Encoding.UTF8.GetString(modelData);
        var modelMetadata = JsonConvert.DeserializeObject<ModelMetadata<T>>(jsonString);

        if (modelMetadata?.ModelData is null)
        {
            throw new InvalidOperationException("Deserialization failed: Invalid model data.");
        }

        var modelDataString = Encoding.UTF8.GetString(modelMetadata.ModelData);
        var dataObj = JsonConvert.DeserializeObject<Newtonsoft.Json.Linq.JObject>(modelDataString);

        if (dataObj is null)
        {
            throw new InvalidOperationException("Deserialization failed: Invalid model data.");
        }

        NumClusters = dataObj["NumClusters"]?.ToObject<int>() ?? 0;
        NumFeatures = dataObj["NumFeatures"]?.ToObject<int>() ?? 0;

        var centersToken = dataObj["ClusterCenters"];
        if (centersToken is not null && centersToken.Type != Newtonsoft.Json.Linq.JTokenType.Null)
        {
            var centersArray = centersToken.ToObject<double[][]>();
            if (centersArray is not null && centersArray.Length > 0)
            {
                ClusterCenters = RowArraysToMatrix(centersArray);
            }
        }

        var labelsToken = dataObj["Labels"];
        if (labelsToken is not null && labelsToken.Type != Newtonsoft.Json.Linq.JTokenType.Null)
        {
            var labelsArray = labelsToken.ToObject<double[]>();
            if (labelsArray is not null)
            {
                Labels = new Tensor<double>(labelsArray, new[] { labelsArray.Length }).Cast<T>().ToVector();
            }
        }

        var inertiaToken = dataObj["Inertia"];
        if (inertiaToken is not null && inertiaToken.Type != Newtonsoft.Json.Linq.JTokenType.Null)
        {
            Inertia = NumOps.FromDouble(inertiaToken.ToObject<double>());
        }

        var regToken = dataObj["RegularizationOptions"];
        if (regToken is not null)
        {
            var regOptions = JsonConvert.DeserializeObject<RegularizationOptions>(regToken.ToString());
            if (regOptions is not null)
            {
                Regularization = RegularizationFactory.CreateRegularization<T, Matrix<T>, Vector<T>>(regOptions);
            }
        }

        // Inferring it overrode the restored flag: a fitted DENCLUE (or any density model) that found no clusters has
        // NumClusters == 0, so a model loaded into a fresh instance reported itself untrained.
        if (!stateCarriedTrainedFlag)
        {
            IsTrained = NumClusters > 0 && (ClusterCenters is not null || Labels is not null);
        }
    }

    /// <summary>
    /// The matrix as rows of doubles. The payload stays in double whatever T is: Newtonsoft.Json has no converter
    /// for <see cref="Half"/> (it would write each value as an empty object and read it back as zero), and models
    /// saved before T-typed arrays were introduced store doubles.
    /// </summary>
    private static double[][] MatrixToRowArrays(Matrix<T> matrix)
    {
        var values = ToDoubles(Tensor<T>.FromMatrix(matrix));
        int columns = matrix.Columns;
        return Enumerable.Range(0, matrix.Rows)
            .Select(row => new ArraySegment<double>(values, row * columns, columns).ToArray())
            .ToArray();
    }

    /// <summary>All values of a tensor converted to double with one bulk cast.</summary>
    private static double[] ToDoubles(Tensor<T> values) => values.Contiguous().Cast<double>().ToArray();

    private static Matrix<T> RowArraysToMatrix(double[][] array)
    {
        return Tensor<double>.FromMatrix(Matrix<double>.FromRows(array)).Cast<T>().ToMatrix();
    }
    /// <inheritdoc/>
    public virtual int[] GetInputShape()
    {
        return new[] { InputWidth };
    }

    /// <inheritdoc/>
    public virtual int[] GetOutputShape()
    {
        // Output dimension equals the number of clusters (e.g., for soft assignment probabilities)
        return new[] { NumClusters > 0 ? NumClusters : 1 };
    }

    /// <inheritdoc/>
    public virtual DynamicShapeInfo GetDynamicShapeInfo()
    {
        return DynamicShapeInfo.None;
    }


    /// <inheritdoc/>
    public virtual void SaveModel(string filePath)
    {
        if (string.IsNullOrWhiteSpace(filePath))
            throw new ArgumentException("File path cannot be null or empty.", nameof(filePath));

        string fullPath = Path.GetFullPath(filePath);

        byte[] data = Serialize();
        byte[] envelopedData = ModelFileHeader.WrapWithHeader(
            data, this, GetInputShape(), GetOutputShape(), SerializationFormat.Json);

        string? directory = Path.GetDirectoryName(fullPath);
        if (directory is not null && !Directory.Exists(directory))
            Directory.CreateDirectory(directory);

        File.WriteAllBytes(fullPath, envelopedData);
    }

    /// <inheritdoc/>
    public virtual void LoadModel(string filePath)
    {
        if (string.IsNullOrWhiteSpace(filePath))
            throw new ArgumentException("File path cannot be null or empty.", nameof(filePath));

        string fullPath = Path.GetFullPath(filePath);
        if (!File.Exists(fullPath))
            throw new FileNotFoundException($"Model file not found: {fullPath}", fullPath);

        byte[] data = File.ReadAllBytes(fullPath);

        // Extract payload from AIMF envelope if present; fall back to raw bytes for legacy files.
        try
        {
            data = ModelFileHeader.ExtractPayload(data);
        }
        catch (InvalidOperationException)
        {
            // File is not in AIMF envelope format — treat raw bytes as the model payload.
        }

        Deserialize(data);
    }

    /// <inheritdoc/>
    public virtual void SaveCheckpoint(string path) => SaveModel(path);

    /// <inheritdoc/>
    public virtual void LoadCheckpoint(string path) => LoadModel(path);

    /// <inheritdoc/>
    public virtual void SaveState(Stream stream)
    {
        byte[] data = Serialize();
        stream.Write(data, 0, data.Length);
    }

    /// <inheritdoc/>
    public virtual void LoadState(Stream stream)
    {
        using var ms = new MemoryStream();
        stream.CopyTo(ms);
        Deserialize(ms.ToArray());
    }

    /// <inheritdoc/>
    /// <summary>
    /// The single component a clustering model serializes: its cluster centres.
    /// </summary>
    private readonly ParameterComponentRegistry<T> _parameterRegistry = new();
    private bool _componentsRegistered;

    /// <summary>
    /// Declares a component whose parameters belong to this model's surface.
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
    /// Declare the trainable components of this model. Defaults to the cluster centres, which is
    /// what every one of the 27 models under this base actually stores -- none of them overrode
    /// any parameter surface.
    /// </summary>
    protected virtual void RegisterComponents()
        => RegisterParameterComponent(new VariableLengthParameterSource<T>(
            () => PackParameters().Length,
            PackParameters,
            UnpackParameters));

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
    /// <para>
    /// Folds the same component <see cref="GetParameters"/> does. It used to be
    /// <see cref="ExpectedParameterCount"/> -- NumFeatures * NumClusters -- and that made the count
    /// depend on CALL ORDER: PackParameters derives NumFeatures from ClusterCenters.Columns when a
    /// subclass set the centres but not NumFeatures (its own comment says that happens), while the
    /// formula did not. Measured on KMeans with 3 clusters x 4 features:
    /// </para>
    /// <code>
    /// count asked first : ParameterCount 0, GetParameters().Length 12, ParameterCount 12
    /// vector asked first: GetParameters().Length 12, ParameterCount 12
    /// </code>
    /// <para>
    /// A caller that sized a buffer from the count before reading got zero and lost every centre.
    /// All 27 models under this base inherited that, none of them overriding any of the three
    /// surfaces, so this one change fixes the family.
    /// </para>
    /// </remarks>
    public virtual long ParameterCount => Registry.ParameterCount;

    /// <inheritdoc/>
    public virtual Vector<T> GetParameters() => Registry.GetParameters();

    /// <inheritdoc/>
    /// <remarks>The inverse of <see cref="GetParameters"/>, down the same component -- including
    /// the dimension inference that lets a restore re-derive NumClusters and NumFeatures from the
    /// vector it is handed.</remarks>
    public virtual void SetParameters(Vector<T> parameters)
    {
        if (parameters is null) throw new ArgumentNullException(nameof(parameters));
        var before = _fittedRule is null || ClusterCenters is null ? null : HostDoubles.Of(ClusterCenters);
        Registry.SetParameters(parameters);
        OnParametersRestored();

        if (before is not null && (ClusterCenters is null || !before.SequenceEqual(HostDoubles.Of(ClusterCenters)))) UseChangedCenters();
    }

    /// <inheritdoc/>
    public virtual Vector<T> SanitizeParameters(Vector<T> parameters) => parameters;

    /// <summary>
    /// Whether this clustering model supports direct parameter-based initialization.
    /// Hierarchical and density-based models should override to return false.
    /// Returns true by default; override to false for models that don't support it
    /// (e.g., density-based models where parameters aren't centroid coordinates).
    /// </summary>
    public virtual bool SupportsParameterInitialization => true;

    /// <inheritdoc/>
    private Vector<T> PackParameters()
    {
        if (ClusterCenters is null)
        {
            return new Vector<T>(0);
        }

        // Ensure NumFeatures is derived from ClusterCenters if it wasn't set during training.
        // This fixes a bug where subclasses set ClusterCenters but forget to set NumFeatures.
        if (NumFeatures == 0 && ClusterCenters.Columns > 0)
        {
            NumFeatures = ClusterCenters.Columns;
        }

        if (NumClusters * NumFeatures == 0)
        {
            return new Vector<T>(0);
        }

        // Row-major over clusters x features.
        var block = ClusterCenters.Rows == NumClusters && ClusterCenters.Columns == NumFeatures
            ? ClusterCenters
            : ClusterCenters.GetSubMatrix(0, 0, NumClusters, NumFeatures);
        return ClusteringTensorOps.Flatten(block);
    }

    /// <inheritdoc/>
    private void UnpackParameters(Vector<T> parameters)
    {
        // If NumFeatures wasn't set but NumClusters is known, derive from parameter vector
        if (NumFeatures == 0 && NumClusters > 0 && parameters.Length > 0 && parameters.Length % NumClusters == 0)
        {
            NumFeatures = parameters.Length / NumClusters;
        }

        // If both are zero (untrained model), try to infer reasonable dimensions
        // This happens when the optimizer initializes a random solution on a cloned untrained model
        if (ExpectedParameterCount == 0 && parameters.Length > 0)
        {
            // Default to 2 clusters if not set, infer features from parameters
            if (NumClusters == 0) NumClusters = 2;
            NumFeatures = parameters.Length / NumClusters;
            if (NumFeatures == 0) NumFeatures = parameters.Length;
        }

        // If parameter count doesn't match, re-derive NumFeatures from the parameters.
        // This handles cloned models where NumFeatures wasn't preserved, and cases where
        // NumClusters changed after construction.
        if (parameters.Length != ExpectedParameterCount && parameters.Length > 0 && NumClusters > 0)
        {
            if (parameters.Length % NumClusters == 0)
            {
                NumFeatures = parameters.Length / NumClusters;
            }
            else
            {
                // Parameters don't divide evenly into NumClusters — try adjusting NumClusters
                // This can happen when the optimizer uses different cluster count than the model
                for (int k = NumClusters; k >= 1; k--)
                {
                    if (parameters.Length % k == 0)
                    {
                        NumClusters = k;
                        NumFeatures = parameters.Length / k;
                        break;
                    }
                }
            }
        }

        if (parameters.Length != ExpectedParameterCount)
        {
            throw new ArgumentException($"Expected {ExpectedParameterCount} parameters, got {parameters.Length}.");
        }

        ClusterCenters = parameters.Length == 0
            ? new Matrix<T>(NumClusters, NumFeatures)
            : ClusteringTensorOps.Unflatten(parameters, NumClusters, NumFeatures);
    }

    /// <inheritdoc/>
    public abstract IFullModel<T, Matrix<T>, Vector<T>> WithParameters(Vector<T> parameters);

    /// <inheritdoc/>
    public virtual IEnumerable<int> GetActiveFeatureIndices()
        => _activeFeatures is { } active ? (int[])active.Clone() : Enumerable.Range(0, InputWidth);

    /// <summary>
    /// Restricts the model to some columns of the data: training, prediction and every other method then ignore the rest.
    /// </summary>
    /// <param name="featureIndices">Column numbers, starting at 0: at least one, and none twice.</param>
    /// <remarks>
    /// <para>
    /// The fitted values are as wide as the selection, not as the data: column c of <see cref="ClusterCenters"/> is the
    /// c-th selected feature in the order given here, and <see cref="NumFeatures"/> is the number of selected features.
    /// Settings with one value per feature, such as starting centers, may have either width; an inverse covariance matrix
    /// must have the selection's. Methods accept data with all columns, or with just the selected ones in this order.
    /// </para>
    /// <para>
    /// A different selection discards the fit, so train again after changing it. Naming all columns changes nothing.
    /// The selection is saved and cloned with the model. It cannot be used with precomputed similarities, whose columns
    /// are points.
    /// </para>
    /// </remarks>
    public virtual void SetActiveFeatureIndices(IEnumerable<int> featureIndices)
    {
        if (featureIndices is null) throw new ArgumentNullException(nameof(featureIndices));
        var selection = featureIndices.ToArray();
        if (selection.Length == 0) throw new ArgumentException("Select at least one feature.", nameof(featureIndices));
        if (selection.Distinct().Count() != selection.Length)
        {
            throw new ArgumentException("A feature is selected twice.", nameof(featureIndices));
        }

        foreach (int feature in selection)
        {
            if (feature < 0 || (_inputFeatures > 0 && feature >= _inputFeatures))
            {
                throw new ArgumentOutOfRangeException(nameof(featureIndices), feature, _inputFeatures > 0
                    ? $"The data has features 0 to {_inputFeatures - 1}."
                    : "A feature index must not be negative.");
            }
        }

        if (selection.SequenceEqual(GetActiveFeatureIndices())) return;
        _activeFeatures = selection;
        IsTrained = false;
        ClusterCenters = null;
        Labels = null;
        _importance.Clear();
    }

    /// <inheritdoc/>
    public virtual bool IsFeatureUsed(int featureIndex)
    {
        if (featureIndex < 0 || featureIndex >= InputWidth) throw new ArgumentOutOfRangeException(nameof(featureIndex));
        return _activeFeatures is null || Array.IndexOf(_activeFeatures, featureIndex) >= 0;
    }

    /// <summary>
    /// How much the cluster assignments depend on each feature: the average change when that feature's values are shuffled
    /// between rows, for every column of the data.
    /// </summary>
    /// <returns>
    /// One value per column: 0 when shuffling changes no assignment, about 1 when the assignments afterwards agree with
    /// those before no better than chance. Features left out by <see cref="SetActiveFeatureIndices"/> have 0.
    /// </returns>
    /// <remarks>
    /// <para>
    /// The change is 1 minus the adjusted Rand index of the two sets of assignments. That index compares which rows are
    /// together, so the numbers the clusters have do not matter.
    /// </para>
    /// <para>
    /// It is measured when this method is called, on a sample of the training rows
    /// (<see cref="ClusteringOptions{T}.FeatureImportanceSampleSize"/>) and with
    /// <see cref="ClusteringOptions{T}.FeatureImportanceShuffles"/> shuffles per feature: 1 + shuffles * features predictions
    /// of those rows. The shuffles are seeded, so a call repeats exactly. The sample stays in memory and in clones; saved
    /// files have it only with <see cref="ClusteringOptions{T}.SaveTrainingRows"/>. For a model loaded without it, use
    /// <see cref="GetFeatureImportances(Matrix{T})"/>. Two features with the same information can both get a low value,
    /// since either can stand in for the other.
    /// </para>
    /// <para><b>For Beginners:</b> Mix up one column and see how many points change their group. If many do, the model
    /// relies on that column.</para>
    /// </remarks>
    public virtual Vector<T> GetFeatureImportances()
    {
        RequireMeasurable();
        int columns = NumFeatures;
        int rows = columns == 0 ? 0 : _importance.Rows.Length / columns;
        if (rows == 0)
        {
            throw new InvalidOperationException(
                "The model has no training rows to measure on: saved files leave them out by default. Call " +
                "GetFeatureImportances(x) with rows of your own, or set SaveTrainingRows in the options before saving.");
        }

        return MeasureImportances(_importance.Rows, rows);
    }

    /// <summary>
    /// <see cref="GetFeatureImportances()"/>, measured on the given rows instead of the sample of the training rows.
    /// </summary>
    /// <param name="x">The rows to measure on, all of them; more rows give a steadier value and take longer.</param>
    /// <returns>One value per column of the data, as <see cref="GetFeatureImportances()"/> returns.</returns>
    /// <remarks>
    /// The rows should resemble the training data. This works for a model loaded from a file without training rows.
    /// </remarks>
    public virtual Vector<T> GetFeatureImportances(Matrix<T> x)
    {
        if (x is null) throw new ArgumentNullException(nameof(x));
        RequireMeasurable();
        if (x.Rows == 0) throw new ArgumentException("There are no rows to measure on.", nameof(x));
        x = SelectedColumns(x);
        if (x.Columns != NumFeatures)
        {
            throw new ArgumentException($"The data has {x.Columns} columns; the model was trained with {NumFeatures}.", nameof(x));
        }

        return MeasureImportances(HostDoubles.Of(x), x.Rows);
    }

    private void RequireMeasurable()
    {
        ValidateIsTrained();
        if (!ColumnsAreFeatures)
        {
            throw new NotSupportedException("With precomputed similarities the columns are points, so no feature can be measured.");
        }
    }

    private Vector<T> MeasureImportances(double[] sample, int rows)
    {
        int shuffles = Options.FeatureImportanceShuffles;
        if (shuffles < 1) throw new ArgumentException($"FeatureImportanceShuffles must be at least 1, got {shuffles}.");
        int columns = NumFeatures;
        var importances = new double[InputWidth];
        var random = RandomHelper.CreateSeededRandom(_importance.Seed);
        var agreement = new AiDotNet.Clustering.Evaluation.AdjustedRandIndex<T>();

        bool outer = s_assignByRule;
        s_assignByRule = true;
        try
        {
            var before = Predict(HostDoubles.ToMatrix<T>(sample, rows, columns));
            var order = Enumerable.Range(0, rows).ToArray();
            for (int j = 0; j < columns; j++)
            {
                double change = 0.0;
                for (int shuffle = 0; shuffle < shuffles; shuffle++)
                {
                    for (int i = rows - 1; i > 0; i--)
                    {
                        int other = random.Next(i + 1);
                        (order[i], order[other]) = (order[other], order[i]);
                    }

                    var shuffled = (double[])sample.Clone();
                    for (int i = 0; i < rows; i++) shuffled[i * columns + j] = sample[order[i] * columns + j];
                    change += 1.0 - agreement.Compute(before, Predict(HostDoubles.ToMatrix<T>(shuffled, rows, columns)));
                }

                importances[_activeFeatures?[j] ?? j] = change / shuffles;
            }
        }
        finally
        {
            s_assignByRule = outer;
        }

        return HostDoubles.ToVector<T>(importances);
    }

    /// <summary>The values of <see cref="GetFeatureImportances()"/> by feature name.</summary>
    public virtual Dictionary<string, T> GetFeatureImportance()
    {
        var importances = GetFeatureImportances().ToArray();
        var result = new Dictionary<string, T>();
        for (int i = 0; i < importances.Length; i++)
        {
            result[FeatureNames is not null && i < FeatureNames.Length ? FeatureNames[i] : $"Feature_{i}"] = importances[i];
        }

        return result;
    }

    /// <summary>
    /// Creates a new instance of this clustering algorithm.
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
    {
        var copy = (IFullModel<T, Matrix<T>, Vector<T>>)AiDotNet.Models.CloneEngine.CopyConfiguration(this);
        if (copy is ClusteringBase<T> clustering)
        {
            clustering._activeFeatures = (int[]?)_activeFeatures?.Clone();
            clustering._inputFeatures = _inputFeatures;
        }

        return copy;
    }

    /// <inheritdoc/>
    public virtual IFullModel<T, Matrix<T>, Vector<T>> DeepCopy()
    {
        // In-memory clone, not a user save/load — wrap in InternalOperation
        // so the persistence guard does not treat this as a billable op.
        using (ModelPersistenceGuard.InternalOperation())
        {
            byte[] data;
            using (SavedTrainingRows.Include())
            {
                data = Serialize();
            }

            var copy = CreateNewInstance();
            copy.Deserialize(data);
            return copy;
        }
    }

    /// <inheritdoc/>
    public virtual IFullModel<T, Matrix<T>, Vector<T>> Clone() => DeepCopy();

    /// <inheritdoc/>
    public virtual ILossFunction<T> DefaultLossFunction => _defaultLossFunction;

    /// <inheritdoc/>
    public virtual Vector<T> ComputeGradients(Matrix<T> input, Vector<T> target, ILossFunction<T>? lossFunction = null)
    {
        var loss = lossFunction ?? _defaultLossFunction;
        var predictions = Predict(input);
        return loss.ComputeGradient(predictions, target);
    }

    /// <inheritdoc/>
    public virtual void ApplyGradients(Vector<T> gradients, T learningRate)
    {
        if (ClusterCenters is null) return;

        int total = NumClusters * NumFeatures;
        int count = Math.Min(total, gradients.Length);
        if (count == 0) return;

        // Only the first gradients.Length parameters (row-major over clusters x features) are updated.
        var block = ClusterCenters.Rows == NumClusters && ClusterCenters.Columns == NumFeatures
            ? ClusterCenters
            : ClusterCenters.GetSubMatrix(0, 0, NumClusters, NumFeatures);
        var flat = ClusteringTensorOps.Flatten(block);
        var step = Engine.Multiply(count == gradients.Length ? gradients : gradients.GetSubVector(0, count), learningRate);
        var updated = count == total
            ? Engine.Subtract(flat, step)
            : Vector<T>.Concatenate(new[] { Engine.Subtract(flat.GetSubVector(0, count), step), flat.GetSubVector(count, total - count) });
        ClusterCenters.SetSubMatrix(0, 0, ClusteringTensorOps.Unflatten(updated, NumClusters, NumFeatures));
        UseChangedCenters();
    }
    #endregion

    // --- selected features and their importance ---

    // Set while importance is measured: every row is then assigned by the rule for new rows. Otherwise the unshuffled
    // training rows would keep their fitted labels, and a feature the rule ignores would seem to matter.
    [ThreadStatic]
    private static bool s_assignByRule;

    // The columns in use, in the order the centers have them, or null for all; and the number of columns in the training
    // data, or 0 when it is not known.
    private int[]? _activeFeatures;
    private int _inputFeatures;

    // Readonly, so that the generated state leaves it out: RegisterGeneratedState decides whether it is written.
    private readonly ImportanceSample _importance = new();

    /// <summary>A uniform sample of the training rows (selected columns only, row-major).</summary>
    private sealed class ImportanceSample
    {
        public double[] Rows = Array.Empty<double>();
        public int Seen;
        public int Seed;

        public void Clear()
        {
            Rows = Array.Empty<double>();
            Seen = 0;
        }
    }

    /// <summary>Whether the columns of the data are features; false for precomputed similarities.</summary>
    private protected virtual bool ColumnsAreFeatures => true;

    /// <summary>The number of columns the data has, before any selection.</summary>
    private int InputWidth => _inputFeatures > 0 ? _inputFeatures
        : _activeFeatures is null ? NumFeatures : Math.Max(NumFeatures, _activeFeatures.Max() + 1);

    /// <summary>
    /// The columns of <paramref name="x"/> this model uses. Data with exactly the selected columns is returned as it is:
    /// the optimizers select the columns themselves, and one public method may call another.
    /// </summary>
    /// <param name="x">Rows to predict or score.</param>
    /// <returns>The rows with the columns chosen by <see cref="SetActiveFeatureIndices"/>, or all without a choice.</returns>
    /// <remarks>
    /// In a clusterer of your own, begin every method that takes rows with <c>x = SelectedColumns(x)</c>, and the ones that
    /// learn from them with <c>x = TrainingColumns(x)</c>. Feature selection and measured importance then work.
    /// </remarks>
    protected Matrix<T> SelectedColumns(Matrix<T> x) => SelectColumns(x, _inputFeatures);

    /// <summary>The values of <paramref name="point"/> this model uses.</summary>
    private protected Vector<T> SelectedColumns(Vector<T> point)
    {
        if (_activeFeatures is null || point.Length == _activeFeatures.Length) return point;
        return SelectedColumns(ClusteringTensorOps.TileRow(point, 1).ToMatrix()).GetRow(0);
    }

    /// <summary>
    /// <see cref="SelectedColumns(Matrix{T})"/> for rows the model learns from. Every training method calls it first.
    /// </summary>
    /// <param name="x">The training rows.</param>
    /// <param name="continues">Whether they are added to an earlier fit instead of replacing it.</param>
    /// <returns>The rows with the selected columns.</returns>
    protected Matrix<T> TrainingColumns(Matrix<T> x, bool continues = false)
    {
        if (x is null) throw new ArgumentNullException(nameof(x));
        if (!continues) OptionsKnown = true;
        if (!UsesDistanceMetric && Options.DistanceMetric is not null and not EuclideanDistance<T>)
        {
            throw new ArgumentException(
                $"{GetType().Name.Split('`')[0]} does not use DistanceMetric, so {Options.DistanceMetric.Name} would have no " +
                "effect. Leave it unset, or choose another model.");
        }

        RequireUsablePredictionRule();
        if (_activeFeatures is not null && !ColumnsAreFeatures)
        {
            throw new InvalidOperationException(
                "Features cannot be selected with precomputed similarities, whose columns are points.");
        }

        var selected = SelectColumns(x, continues ? _inputFeatures : 0);
        if (!continues)
        {
            NumFeatures = selected.Columns;
            _inputFeatures = _activeFeatures is null || x.Columns > _activeFeatures.Length || _activeFeatures.Max() < x.Columns
                ? x.Columns
                : 0;
            _importance.Clear();
        }

        if (ColumnsAreFeatures) KeepSample(selected);
        return selected;
    }

    private Matrix<T> SelectColumns(Matrix<T> x, int expectedColumns)
    {
        if (_activeFeatures is not { } active || x.Columns == active.Length) return x;
        if (x.Columns <= active.Max() || (expectedColumns > 0 && x.Columns != expectedColumns))
        {
            throw new ArgumentException(
                $"The data has {x.Columns} columns. The model uses {active.Length} selected features: give it those, or all " +
                $"{(expectedColumns > 0 ? expectedColumns.ToString() : "(more than " + active.Max() + ")")} columns.", nameof(x));
        }

        return x.Rows == 0
            ? new Matrix<T>(0, active.Length)
            : ClusteringTensorOps.SelectColumns(Tensor<T>.FromMatrix(x), active).ToMatrix();
    }

    /// <summary>Adds rows to the sample, in which every row seen so far has the same chance to be.</summary>
    private void KeepSample(Matrix<T> x)
    {
        int columns = x.Columns, size = Options.FeatureImportanceSampleSize;
        if (size < 1) throw new ArgumentException($"FeatureImportanceSampleSize must be at least 1, got {size}.");
        if (x.Rows == 0 || columns == 0) return;
        var sample = _importance;
        if (sample.Seen == 0) sample.Seed = FitSeed.Choose(Options.Seed);
        int offset = sample.Rows.Length;
        int free = Math.Min(x.Rows, Math.Max(0, size - offset / columns));
        if (free > 0) Array.Resize(ref sample.Rows, offset + free * columns);
        int kept = sample.Rows.Length / columns;
        var rowOfSlot = new SortedDictionary<int, int>();
        for (int i = 0; i < free; i++) rowOfSlot[offset / columns + i] = i;
        var random = RandomHelper.CreateSeededRandom(unchecked(sample.Seed + sample.Seen));
        for (int i = free; i < x.Rows; i++)
        {
            int slot = random.Next((int)Math.Min(int.MaxValue, (long)sample.Seen + i + 1));
            if (slot < kept) rowOfSlot[slot] = i;
        }

        sample.Seen = (int)Math.Min(int.MaxValue, (long)sample.Seen + x.Rows);
        var values = HostDoubles.Of(ClusteringTensorOps.SelectRows(x, rowOfSlot.Values.ToArray()));
        int next = 0;
        foreach (int slot in rowOfSlot.Keys)
        {
            Array.Copy(values, next * columns, sample.Rows, slot * columns, columns);
            next++;
        }
    }

    /// <summary>The columns of the data behind the given columns of the fitted values.</summary>
    private protected int[] OriginalFeatures(int[] columns)
        => _activeFeatures is { } active ? Array.ConvertAll(columns, column => active[column]) : columns;

    /// <summary>
    /// Assigns each row of <paramref name="x"/> to a cluster: a row equal to a training row gets that row's fitted
    /// label, any other row the nearest of <paramref name="centers"/>.
    /// </summary>
    /// <remarks>
    /// For clusterings whose partition is not a nearest-center partition (hierarchical, spectral), reassigning the
    /// training rows to the nearest center would change the fitted partition (issues #2801 and #2802), so
    /// predicting the training data returns the labels the fit produced, as scikit-learn's <c>fit_predict</c> does.
    /// </remarks>
    private protected Vector<T> PredictKeepingTrainingLabels(Matrix<T> x, IDistanceMetric<T> metric, Matrix<T> centers)
        => PredictKeepingTrainingLabels(x, rows => ClusteringTensorOps.NearestCenters(metric, rows, centers));

    /// <summary>
    /// Assigns each row of <paramref name="x"/> to a cluster: a row equal to a training row (as stored by
    /// <see cref="RetainLabelledTrainingRows"/>) gets that row's fitted label, any other row the label
    /// <paramref name="assignNew"/> gives it under the algorithm's own rule for new points.
    /// </summary>
    /// <remarks>
    /// Density, representative-point and consensus clusterings label their training rows through the fit itself (the
    /// order of expansion, the merge history, the co-association votes), which no rule for a single new point
    /// reproduces exactly; Predict on the training rows must still return the fitted Labels (issue #2825), as
    /// scikit-learn's <c>predict(X)</c> equals <c>labels_</c>.
    /// </remarks>
    private protected Vector<T> PredictKeepingTrainingLabels(Matrix<T> x, Func<Matrix<T>, int[]> assignNew)
    {
        var training = TrainingDataRef;
        if (Labels is null || training is null || training.Rows != Labels.Length || training.Columns != x.Columns
            || training.Rows == 0 || x.Rows == 0 || s_assignByRule)
        {
            return ClusteringTensorOps.FromIntArray<T>(assignNew(x));
        }

        // Compared by value with the snapshot, also for the caller's own training matrix: its rows may have been edited
        // since the fit. The rule then runs only for the rows that are new.
        var known = RowLookup.Of(training).Find(x);
        var unknown = Enumerable.Range(0, x.Rows).Where(i => known[i] < 0).ToArray();
        var fitted = ClusteringTensorOps.ToIntArray(Labels);
        var assigned = Array.ConvertAll(known, row => row < 0 ? -1 : fitted[row]);
        if (unknown.Length > 0)
        {
            var byRule = assignNew(unknown.Length == x.Rows ? x : ClusteringTensorOps.SelectRows(x, unknown));
            for (int i = 0; i < unknown.Length; i++) assigned[unknown[i]] = byRule[i];
        }

        return ClusteringTensorOps.FromIntArray<T>(assigned);
    }

    // Other centers are another clustering, which the points and labels of the fit do not describe. Only the centers are left.
    private void UseChangedCenters()
    {
        if (_fittedRule is null) return;
        (_fittedRule, _predictionPoints, _predictionOwners) = (ClusterPredictionRule.NearestCenter, null, null);
    }

    private void RequireUsablePredictionRule()
    {
        if (Options.NumPredictionPoints < 1)
        {
            throw new ArgumentException($"NumPredictionPoints must be at least 1, not {Options.NumPredictionPoints}.");
        }

        if (Options.PredictionRule is not { } rule) return;
        if (DefaultPredictionRule is null)
        {
            throw new ArgumentException(
                $"{GetType().Name.Split('`')[0]} has its own rule for assigning rows to clusters and cannot use PredictionRule {rule}. " +
                "Leave PredictionRule unset, or choose another model.");
        }

        if (!Enum.IsDefined(typeof(ClusterPredictionRule), rule)) throw new ArgumentException($"Unknown PredictionRule {rule}.");
        if (rule == ClusterPredictionRule.ModelPoints && !HasModelPoints)
        {
            throw new ArgumentException(
                $"{GetType().Name.Split('`')[0]} chooses no points that stand for its clusters, so it cannot use PredictionRule ModelPoints. " +
                "Use RepresentativePoints.");
        }

        RequireSavedRowsForRule(rule);
    }

    // The training rows never go into a file without the caller's consent.
    private void RequireSavedRowsForRule(ClusterPredictionRule? rule)
    {
        if (rule != ClusterPredictionRule.NearestTrainingRow || WritesTrainingRows) return;
        throw new InvalidOperationException(
            "PredictionRule NearestTrainingRow needs the training rows in saved files. Set SaveTrainingRows to true in the model's " +
            "options if files may contain them, or choose the PredictionRule RepresentativePoints or NearestCenter.");
    }

    /// <summary>
    /// Prepares <see cref="AssignByPredictionRule"/> at the end of a fit, when <see cref="Labels"/> and the centers are known.
    /// </summary>
    /// <param name="x">The training rows.</param>
    /// <param name="points">Points of the algorithm itself to start from, or null for points inside each cluster.</param>
    /// <param name="owners">The cluster of each of those points.</param>
    private protected void FitPredictionRule(Matrix<T> x, Matrix<T>? points = null, int[]? owners = null)
    {
        _fittedRule = Options.PredictionRule ?? DefaultPredictionRule;
        _predictionPoints = null;
        _predictionOwners = null;
        if (_fittedRule != ClusterPredictionRule.RepresentativePoints || Labels is null || x.Rows == 0) return;

        var labels = ClusteringTensorOps.ToIntArray(Labels);
        if (points is null || owners is null) (points, owners) = PredictionPoints.Inside(x, labels, Options.NumPredictionPoints);
        (_predictionPoints, _predictionOwners) = PredictionPoints.MatchLabels(
            x, labels, points, owners, Options.DistanceMetric ?? new EuclideanDistance<T>(), out int unmatched);
        if (unmatched > 0)
        {
            NoticeAfterLoading(
                $"{unmatched} training rows have the same distances as rows of another cluster, so Predict cannot give them their fitted label.");
        }
    }

    /// <summary>Assigns rows by the rule of the last fit, in the same way before and after saving.</summary>
    /// <param name="x">The rows, with the selected columns.</param>
    /// <param name="assignAsBefore">
    /// The model's own rule, for ModelPoints and for files of versions without <see cref="ClusteringOptions{T}.PredictionRule"/>.
    /// </param>
    private protected Vector<T> AssignByPredictionRule(Matrix<T> x, Func<Matrix<T>, int[]> assignAsBefore)
    {
        var metric = Options.DistanceMetric ?? new EuclideanDistance<T>();
        switch (_fittedRule)
        {
            case ClusterPredictionRule.RepresentativePoints when _predictionPoints is { } points && _predictionOwners is { } owners:
                return ClusteringTensorOps.FromIntArray<T>(
                    Array.ConvertAll(ClusteringTensorOps.NearestCenters(metric, x, points), point => owners[point]));
            case ClusterPredictionRule.ModelPoints:
                return ClusteringTensorOps.FromIntArray<T>(assignAsBefore(x));
            case ClusterPredictionRule.NearestCenter when ClusterCenters is { } all:
                var centers = all.Rows == NumClusters ? all : all.GetSubMatrix(0, 0, NumClusters, all.Columns);
                return ClusteringTensorOps.FromIntArray<T>(ClusteringTensorOps.NearestCenters(metric, x, centers));
            case ClusterPredictionRule.NearestTrainingRow when TrainingDataRef is { } training && Labels is { } fitted:
                var labels = ClusteringTensorOps.ToIntArray(fitted);
                return PredictKeepingTrainingLabels(
                    x, rows => Array.ConvertAll(ClusteringTensorOps.NearestCenters(metric, rows, training), row => labels[row]));
            default:
                return PredictKeepingTrainingLabels(x, assignAsBefore);
        }
    }

    /// <summary>
    /// Assigns rows as releases up to 0.236 did for models whose files only have cluster centers: to the nearest center, after scaling
    /// the rows if the fit scaled them.
    /// </summary>
    /// <param name="x">The rows, with the selected columns.</param>
    /// <param name="means">The column means of the fit, or null if it did not scale.</param>
    /// <param name="deviations">The column deviations of the fit, or null if it did not scale.</param>
    /// <param name="scaledCenters">The centers in the scaled space, or null to use <see cref="ClusterCenters"/>.</param>
    /// <param name="radius">Rows farther than this from every center are noise.</param>
    private protected Vector<T> PredictByCenters(
        Matrix<T> x, Vector<T>? means = null, Vector<T>? deviations = null, Matrix<T>? scaledCenters = null, double radius = double.PositiveInfinity)
    {
        if (x.Columns != NumFeatures) throw new ArgumentException($"Expected {NumFeatures} features, got {x.Columns}.", nameof(x));
        var centers = scaledCenters ?? ClusterCenters;
        if (centers is null || NumClusters <= 0 || x.Rows == 0) return Engine.Fill(x.Rows, NumOps.FromDouble(-1));
        if (means is not null && deviations is not null) x = ClusteringTensorOps.Standardize(x, means, deviations);
        if (centers.Rows > NumClusters) centers = centers.GetSubMatrix(0, 0, NumClusters, centers.Columns);
        var distances = (Options.DistanceMetric ?? new EuclideanDistance<T>()).ComputePairwise(x, centers);
        var labels = ClusteringTensorOps.ArgMinRows(distances);
        var nearest = HostDoubles.Of(ClusteringTensorOps.MinRows(distances));
        return ClusteringTensorOps.FromIntArray<T>(labels.Select((label, row) => nearest[row] > radius ? -1 : label).ToArray());
    }

    // --- IDisposable (issue #1136 plan part 3) ---

    private bool _disposed;

    /// <inheritdoc/>
    public void Dispose()
    {
        Dispose(disposing: true);
        System.GC.SuppressFinalize(this);
    }

    /// <summary>Releases resources held by this clustering model. Override + call base for layer/tensor cleanup.</summary>
    protected virtual void Dispose(bool disposing)
    {
        if (_disposed) return;
        _disposed = true;
    }
}
