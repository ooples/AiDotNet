global using AiDotNet.Factories;
using AiDotNet.Exceptions;
using AiDotNet.Helpers;
using AiDotNet.Models.Parameters;
using Newtonsoft.Json;

namespace AiDotNet.Regression;

/// <summary>
/// Provides a base implementation for regression algorithms that model the relationship
/// between a dependent variable and one or more independent variables.
/// </summary>
/// <typeparam name="T">The numeric data type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// This abstract class implements common functionality for regression models, including
/// prediction, serialization/deserialization, and solving linear systems. Specific regression
/// algorithms should inherit from this class and implement the Train method.
/// </para>
/// <para>
/// The class supports various options like regularization to prevent overfitting and
/// different decomposition methods for solving linear systems.
/// </para>
/// <para>
/// <b>For Beginners:</b>
/// Regression is a statistical method for modeling the relationship between variables.
/// This base class provides the foundation for different regression techniques, handling
/// common operations like making predictions and saving/loading models. Think of it as
/// a template that specific regression algorithms can customize while reusing the shared
/// functionality.
/// </para>
/// </remarks>
public abstract partial class RegressionBase<T> : IRecordsUsedSeed, IRegression<T>, ISampleWeightedModel<T, Matrix<T>, Vector<T>>, IConfigurableModel<T>, IModelShape,
    IParameterizable<T, Matrix<T>, Vector<T>>, IFeatureAware, IGradientComputable<T, Matrix<T>, Vector<T>>,
    IParameterManifestProvider, IDirectFitModel
{
    /// <summary>
    /// Gets the seed the last random draws came from, or null when nothing was drawn or no seed was recorded.
    /// </summary>
    /// <remarks>
    /// With no seed set, a random one is drawn and kept here. Setting the seed to this value repeats the run. It is saved and loaded with the rest of the state.
    /// </remarks>
    public int? UsedSeed { get; private protected set; }

    /// <inheritdoc/>
    public virtual bool FitsInTrain => true;

    // Registry callbacks belong to this instance. A restored copy must register its own fields,
    // even if the writer had already accessed its parameter layout before saving.
    [AiDotNet.Attributes.Scratch]
    private readonly ParameterComponentRegistry<T> _additionalParameterRegistry = new();
    [AiDotNet.Attributes.Scratch]
    private bool _additionalParametersRegistered;

    /// <summary>Registers an exceptional parameter component not discovered from a field.</summary>
    protected void RegisterParameterComponent(
        IParameterSource<T>? component,
        [System.Runtime.CompilerServices.CallerArgumentExpression(nameof(component))] string? componentExpression = null,
        [System.Runtime.CompilerServices.CallerMemberName] string? memberName = null)
        => _additionalParameterRegistry.RegisterLegacy(GetType().FullName ?? GetType().Name,
            memberName, componentExpression, component);

    /// <summary>Registers an exceptional component by stable identity and semantic role.</summary>
    protected void RegisterParameterComponent(
        string stableId,
        IParameterSource<T>? component,
        ParameterSlotRole role = ParameterSlotRole.Trainable)
        => _additionalParameterRegistry.Register(stableId, component, role);

    /// <summary>Override only for exceptional components the generator cannot discover.</summary>
    protected virtual void RegisterComponents()
    {
    }

    /// <summary>Generated override chain for fields declared across the model hierarchy.</summary>
    protected virtual void RegisterGeneratedParameterComponents(ParameterComponentRegistry<T> registry)
    {
    }

    private ParameterComponentRegistry<T> AdditionalParameterRegistry
    {
        get
        {
            if (!_additionalParametersRegistered)
            {
                RegisterGeneratedParameterComponents(_additionalParameterRegistry);
                RegisterComponents();
                _additionalParametersRegistered = true;
            }
            return _additionalParameterRegistry;
        }
    }

    /// <inheritdoc />
    public ParameterLayoutSnapshot ParameterLayout
    {
        get
        {
            var additional = AdditionalParameterRegistry.ParameterLayout;
            var slots = new List<ParameterSlotDescriptor>(additional.Slots.Count + 1)
            {
                new ParameterSlotDescriptor(
                    "AiDotNet.Regression.RegressionBase::core",
                    ParameterSlotRole.Trainable,
                    Coefficients.Length == 0 && TrainingFeatureCount == 0
                        ? ParameterReadiness.ShapeDeferred
                        : ParameterReadiness.Materialized,
                    Coefficients.Length == 0 && TrainingFeatureCount == 0
                        ? null
                        : (long?)ExpectedParameterCount)
            };
            for (int i = 0; i < additional.Slots.Count; i++) slots.Add(additional.Slots[i]);
            return new ParameterLayoutSnapshot(slots);
        }
    }

    /// <summary>
    /// Gets the numeric operations for the specified type T.
    /// </summary>
    /// <value>
    /// An object that provides mathematical operations for type T.
    /// </value>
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
    /// Gets the regression options.
    /// </summary>
    /// <value>
    /// Configuration options for the regression model.
    /// </value>
    protected RegressionOptions<T> Options { get; private set; }

    /// <inheritdoc/>
    public virtual ModelOptions GetOptions() => Options;

    /// <summary>
    /// Gets the regularization method used to prevent overfitting.
    /// </summary>
    /// <value>
    /// An object that implements regularization for the regression model.
    /// </value>
    protected IRegularization<T, Matrix<T>, Vector<T>> Regularization { get; private set; }

    /// <summary>
    /// Gets the default loss function for this regression model.
    /// </summary>
    /// <value>
    /// The loss function used for gradient computation.
    /// </value>
    private readonly ILossFunction<T> _defaultLossFunction;

    /// <summary>
    /// Gets or sets the coefficients (weights) of the regression model.
    /// </summary>
    /// <value>
    /// A vector of coefficients, one for each feature.
    /// </value>
    public Vector<T> Coefficients { get; protected set; }

    /// <summary>
    /// Gets or sets the intercept (bias) term of the regression model.
    /// </summary>
    /// <value>
    /// The intercept value.
    /// </value>
    public T Intercept { get; protected set; }

    /// <summary>
    /// Gets a value indicating whether the model includes an intercept term.
    /// </summary>
    /// <value>
    /// True if the model includes an intercept; otherwise, false.
    /// </value>
    public bool HasIntercept => Options.UseIntercept;

    /// <summary>
    /// Gets or sets the feature names.
    /// </summary>
    /// <value>
    /// An array of feature names. If not set, feature indices will be used as names.
    /// </value>
    public string[]? FeatureNames { get; set; }

    /// <summary>
    /// Gets or sets the number of input features seen during training.
    /// Used to bound GetActiveFeatureIndices to the actual input feature space.
    /// </summary>
    protected int TrainingFeatureCount { get; set; }

    /// <summary>
    /// Gets the expected number of parameters (coefficients plus intercept if used).
    /// </summary>
    /// <value>
    /// The total number of parameters, which equals the number of coefficients plus 1 if an intercept is used, or just the number of coefficients otherwise.
    /// </value>
    protected int ExpectedParameterCount => Coefficients.Length + (Options.UseIntercept ? 1 : 0);

    /// <summary>
    /// Initializes a new instance of the RegressionBase class with the specified options and regularization.
    /// </summary>
    /// <param name="options">Configuration options for the regression model. If null, default options will be used.</param>
    /// <param name="regularization">Regularization method to prevent overfitting. If null, no regularization will be applied.</param>
    /// <param name="lossFunction">Loss function for gradient computation. If null, defaults to Mean Squared Error.</param>
    /// <remarks>
    /// <para>
    /// The constructor initializes the model with either the provided options or default settings.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b>
    /// This constructor sets up the regression model with your specified settings or uses
    /// default settings if none are provided. Regularization is an optional technique to prevent the model
    /// from becoming too complex and overfitting to the training data. The loss function determines how
    /// prediction errors are measured during training.
    /// </para>
    /// </remarks>
    protected RegressionBase(RegressionOptions<T>? options = null, IRegularization<T, Matrix<T>, Vector<T>>? regularization = null, ILossFunction<T>? lossFunction = null)
    {
        Regularization = regularization ?? new NoRegularization<T, Matrix<T>, Vector<T>>();
        NumOps = MathHelper.GetNumericOperations<T>();
        Options = options ?? new RegressionOptions<T>();
        Coefficients = new Vector<T>(0);
        Intercept = NumOps.Zero;
        _defaultLossFunction = lossFunction ?? new MeanSquaredErrorLoss<T>();
    }

    /// <summary>
    /// Trains the regression model on the provided data.
    /// </summary>
    /// <param name="x">The input features matrix where each row is a training example and each column is a feature.</param>
    /// <param name="y">The target values vector corresponding to each training example.</param>
    /// <remarks>
    /// <para>
    /// This abstract method must be implemented by derived classes to train the regression model.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b>
    /// Training is the process where the model learns from your data. Different regression algorithms
    /// implement this method differently, but they all aim to find the best coefficients (weights)
    /// that minimize the prediction error on the training data.
    /// </para>
    /// </remarks>
    public abstract void Train(Matrix<T> x, Vector<T> y);

    /// <inheritdoc/>
    public virtual bool SupportsSampleWeights => false;

    /// <summary>
    /// Gets whether negative sample weights are accepted. Override it where scikit-learn's counterpart accepts them.
    /// </summary>
    private protected virtual bool AllowsNegativeSampleWeights => false;

    /// <inheritdoc/>
    public void Train(Matrix<T> x, Vector<T> y, Vector<T> sampleWeights)
    {
        if (!SupportsSampleWeights) throw TrainingWeights.NotSupported(this);
        TrainingWeights.Validate(sampleWeights, x.Rows, AllowsNegativeSampleWeights);
        TrainWeighted(x, y, sampleWeights);
    }

    /// <summary>
    /// Trains the model with optional sample weights. A model that supports them overrides this and
    /// <see cref="SupportsSampleWeights"/>, and calls it with null from its unweighted training, so both are one fit.
    /// </summary>
    /// <param name="x">The input features matrix.</param>
    /// <param name="y">The target values.</param>
    /// <param name="sampleWeights">One checked weight per row, or null when every row weighs 1.</param>
    protected virtual void TrainWeighted(Matrix<T> x, Vector<T> y, Vector<T>? sampleWeights)
        => throw TrainingWeights.NotSupported(this);

    /// <summary>
    /// Makes predictions for the given input data.
    /// </summary>
    /// <param name="input">The input features matrix where each row is an example and each column is a feature.</param>
    /// <returns>A vector of predicted values for each input example.</returns>
    /// <remarks>
    /// <para>
    /// This method calculates predictions by multiplying the input features by the model coefficients
    /// and adding the intercept if one is used.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b>
    /// After training, this method is used to make predictions on new data. It applies the learned
    /// coefficients to the input features and adds the intercept (if used) to produce the final prediction.
    /// For linear regression, this is simply the dot product of the features and coefficients plus the intercept.
    /// </para>
    /// </remarks>
    public virtual Vector<T> Predict(Matrix<T> input)
    {
        RegressionTrainingRows.ValidateQuery(
            input, Coefficients.Length > 0 || TrainingFeatureCount > 0, Coefficients.Length, missingFeaturesAllowed: true);
        var predictions = input.Multiply(Coefficients);

        if (Options.UseIntercept)
        {
            predictions = predictions.Add(Intercept);
        }

        return predictions;
    }

    /// <summary>
    /// Gets metadata about the model.
    /// </summary>
    /// <returns>A ModelMetadata object containing information about the model.</returns>
    /// <remarks>
    /// <para>
    /// This method returns metadata about the model, including its type, feature count, complexity,
    /// description, and additional information like coefficient norm and feature importances.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b>
    /// Model metadata provides information about the model itself, rather than the predictions it makes.
    /// This includes details about the model's structure (like how many features it uses) and characteristics
    /// (like which features are most important). This information can be useful for understanding and
    /// comparing different models.
    /// </para>
    /// </remarks>
    public virtual ModelMetadata<T> GetModelMetadata()
    {
        return new ModelMetadata<T>
        {
            FeatureCount = Coefficients.Length,
            Complexity = Coefficients.Length,
            Description = $"{GetType().Name} model with {Coefficients.Length} features",
            AdditionalInfo = new Dictionary<string, object>
            {
                { "HasIntercept", HasIntercept },
                { "CoefficientNorm", (Coefficients.Norm() ?? throw new InvalidOperationException("Coefficients.Norm() is null where it is required.")) },
                { "FeatureImportances", CalculateFeatureImportances().ToArray() }
            }
        };
    }

    /// <summary>
    /// Gets the type of the model.
    /// </summary>
    /// <returns>The model type identifier.</returns>
    /// <remarks>
    /// <para>
    /// This abstract method must be implemented by derived classes to specify the model type.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b>
    /// This method simply returns an identifier that indicates what type of regression model this is
    /// (e.g., linear regression, ridge regression). It's used internally by the library to keep track
    /// of different types of models.
    /// </para>
    /// </remarks>

    /// <summary>
    /// Calculates the importance of each feature in the model.
    /// </summary>
    /// <returns>A vector of feature importances.</returns>
    /// <remarks>
    /// <para>
    /// This method calculates feature importances based on the absolute values of the coefficients.
    /// Derived classes may override this method to provide more sophisticated feature importance calculations.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b>
    /// Feature importance tells you which input variables have the most influence on the predictions.
    /// In basic regression models, this is calculated from the absolute values of the coefficients -
    /// larger coefficients (ignoring sign) indicate more important features.
    /// </para>
    /// </remarks>
    protected virtual Vector<T> CalculateFeatureImportances()
    {
        return Coefficients.Transform(NumOps.Abs);
    }

    /// <summary>
    /// Serializes the model to a byte array.
    /// </summary>
    /// <returns>A byte array containing the serialized model data.</returns>
    /// <remarks>
    /// <para>
    /// This method serializes the model's parameters, including coefficients, intercept, and regularization options,
    /// to a JSON format and then converts it to a byte array.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b>
    /// Serialization converts the model's internal state into a format that can be saved to disk or
    /// transmitted over a network. This allows you to save a trained model and load it later without
    /// having to retrain it. Think of it like saving your progress in a video game.
    /// </para>
    /// </remarks>
    public virtual byte[] Serialize()
    {
        ModelPersistenceGuard.EnforceBeforeSerialize();
        return SerializeInternalUnchecked();
    }

    /// <summary>
    /// Internal, non-virtual, no-guard serialization used by trusted framework
    /// call sites such as <see cref="DeepCopy"/>. Subclasses cannot override
    /// this method, so a malicious or careless override of
    /// <see cref="Serialize"/> cannot intercept the clone path.
    /// </summary>
    /// <summary>State that is not a coefficient vector, declared once and persisted by this base.</summary>
    /// <remarks>
    /// RegressionBase does not derive from <c>ModelBase</c> -- they are parallel hierarchies over the
    /// same interfaces -- so the registry wiring is repeated here while the logic itself lives once
    /// in <see cref="ModelStateRegistry{T}"/>.
    /// </remarks>
    [AiDotNet.Attributes.Scratch]
    private readonly ModelStateRegistry<T> _stateRegistry = new();
    [AiDotNet.Attributes.Scratch]
    private bool _stateRegistered;

    /// <summary>
    /// Declare state here that the coefficient vector does not carry -- a retained training set,
    /// fitted knots, kernel centres, an ensemble's children.
    /// </summary>
    /// <param name="state">The registry to declare into.</param>
    protected virtual void RegisterState(ModelStateRegistry<T> state)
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

    private ModelStateRegistry<T> State
    {
        get
        {
            if (!_stateRegistered)
            {
                if (_stateRegistry is null) throw Helpers.ModelTypeRegistry.NotConstructed(GetType());
                _stateRegistered = true;
                RegisterGeneratedState(_stateRegistry);
                RegisterState(_stateRegistry);
            }
            return _stateRegistry;
        }
    }

    // The releases through 0.237.1 returned linear scores. The development branch applied the
    // inverse link before the seed marker was introduced, without changing the old state keys.
    private protected void RegisterLegacyPredictionScale(ModelStateRegistry<T> state, string name, Action<bool> restore)
    {
        state.StageWhenAbsent(name, keys =>
        {
            if (keys is null) return () => restore(true);
            if (keys.Contains(nameof(UsedSeed))) return () => restore(false);

            bool linear = ((ILegacyGlmOptions)Options).LegacyLinearPrediction ?? throw new InvalidDataException(
                $"The saved {GetType().Name} does not identify its prediction scale. Set LegacyLinearPrediction " +
                "on its options before loading. Choose true for the linear score of AiDotNet releases through " +
                "0.237.1 or false for the mean returned by later development builds.");
            return () => restore(linear);
        });
    }

    private byte[] SerializeInternalUnchecked()
    {
        var modelData = new Dictionary<string, object>
        {
            { "Coefficients", Coefficients.ToArray() },
            { "Intercept", (Intercept ?? NumOps.Zero ?? throw new InvalidOperationException("Intercept ?? NumOps.Zero is null where it is required.")) },
            { "RegularizationOptions", Regularization.GetOptions() }
        };

        // Carried as one base64 blob rather than as JSON members, so a matrix of training rows does
        // not become a JSON array whose element type has to be guessed on the way back in.
        if (State.Count > 0)
        {
            using var stateStream = new MemoryStream();
            using (var stateWriter = new BinaryWriter(stateStream, Encoding.UTF8, leaveOpen: true))
            {
                State.WriteAll(stateWriter);
                stateWriter.Flush();
            }
            modelData["DeclaredState"] = Convert.ToBase64String(stateStream.ToArray());
        }

        var modelMetadata = GetModelMetadata();
        modelMetadata.ModelData = Encoding.UTF8.GetBytes(JsonConvert.SerializeObject(modelData));

        return Encoding.UTF8.GetBytes(JsonConvert.SerializeObject(modelMetadata));
    }

    /// <summary>
    /// Deserializes the model from a byte array.
    /// </summary>
    /// <param name="modelData">The byte array containing the serialized model data.</param>
    /// <exception cref="InvalidOperationException">Thrown when deserialization fails.</exception>
    /// <remarks>
    /// <para>
    /// This method reconstructs the model's parameters from a serialized byte array, including coefficients,
    /// intercept, and regularization options.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b>
    /// Deserialization is the opposite of serialization - it takes the saved model data and reconstructs
    /// the model's internal state. This allows you to load a previously trained model and use it to make
    /// predictions without having to retrain it. It's like loading a saved game to continue where you left off.
    /// </para>
    /// </remarks>
    public virtual void Deserialize(byte[] modelData)
    {
        ModelPersistenceGuard.EnforceBeforeDeserialize();
        DeserializeInternalUnchecked(modelData);
    }

    /// <summary>
    /// Internal, non-virtual, no-guard deserialization used by trusted framework
    /// call sites such as <see cref="DeepCopy"/>. Subclasses cannot override
    /// this method, so a malicious or careless override of
    /// <see cref="Deserialize"/> cannot intercept the clone path.
    /// </summary>
    private void DeserializeInternalUnchecked(byte[] modelData)
    {
        var jsonString = Encoding.UTF8.GetString(modelData);
        var modelMetadata = JsonConvert.DeserializeObject<ModelMetadata<T>>(jsonString);

        if (modelMetadata == null || modelMetadata.ModelData == null)
        {
            throw new InvalidOperationException("Deserialization failed: The model data is invalid or corrupted.");
        }

        var modelDataString = Encoding.UTF8.GetString(modelMetadata.ModelData);
        var modelDataObj = JsonConvert.DeserializeObject<Newtonsoft.Json.Linq.JObject>(modelDataString);

        if (modelDataObj == null)
        {
            throw new InvalidOperationException("Deserialization failed: The model data is invalid or corrupted.");
        }

        // Restored BEFORE the coefficients below, so a model whose declared state and coefficients
        // describe the same fit ends with the coefficient restore as the last word.
        var declaredState = modelDataObj["DeclaredState"]?.ToObject<string>();
        if (string.IsNullOrEmpty(declaredState))
        {
            // A model with declared state always writes the block. Without it, state that is required is reported as
            // missing instead of leaving a half-restored model, and the rest goes back to its absent value.
            State.RequireNothingMissing();
            State.RestoreAbsent(restoreAfterParameters: null);
        }
        else if (State.Count > 0)
        {
            using var stateStream = new MemoryStream(Convert.FromBase64String(declaredState));
            using var stateReader = new BinaryReader(stateStream, Encoding.UTF8, leaveOpen: true);
            State.ReadAll(stateReader);
        }

        var coefficientsToken = modelDataObj["Coefficients"];
        var interceptToken = modelDataObj["Intercept"];
        if (coefficientsToken == null || interceptToken == null)
        {
            throw new InvalidOperationException("Deserialization failed: Missing required regression parameters.");
        }

        var coefficientsAsDoubles = coefficientsToken.ToObject<double[]>() ?? Array.Empty<double>();
        var coefficients = new Vector<T>(coefficientsAsDoubles.Length);
        for (int i = 0; i < coefficientsAsDoubles.Length; i++)
        {
            coefficients[i] = NumOps.FromDouble(coefficientsAsDoubles[i]);
        }

        Coefficients = coefficients;
        Intercept = NumOps.FromDouble(interceptToken.ToObject<double>());

        var regularizationOptionsToken = modelDataObj["RegularizationOptions"];
        if (regularizationOptionsToken == null)
        {
            throw new InvalidOperationException("Deserialization failed: Missing regularization options.");
        }

        var regularizationOptionsJson = JsonConvert.SerializeObject(regularizationOptionsToken);
        var regularizationOptions = JsonConvert.DeserializeObject<RegularizationOptions>(regularizationOptionsJson)
            ?? throw new InvalidOperationException("Deserialization failed: Unable to deserialize regularization options.");

        Regularization = RegularizationFactory.CreateRegularization<T, Matrix<T>, Vector<T>>(regularizationOptions);
    }

    /// <summary>
    /// Fits <see cref="Coefficients"/> and <see cref="Intercept"/> to <paramref name="design"/> by least squares, with
    /// the penalty of <see cref="Regularization"/>. The intercept is not penalized.
    /// </summary>
    /// <remarks>
    /// The objective is 1/2 ||y - Xb||^2 plus the penalty whose gradient the regularizer adds in gradient training:
    /// strength/2 ||b||^2 for L2 (the coefficients of scikit-learn's Ridge with alpha = strength), strength ||b||_1
    /// for L1 (Lasso with alpha = strength / rows), and their L1Ratio mix for Elastic Net.
    /// </remarks>
    /// <param name="design">The features as fitted, without an intercept column.</param>
    /// <param name="y">The targets.</param>
    /// <param name="weights">Row weights, or null.</param>
    private protected void FitLeastSquares(Matrix<T> design, Vector<T> y, Vector<T>? weights = null)
    {
        var (l1, l2) = GetPenalty();
        if (Options.DecompositionMethod is { } supplied)
        {
            if (l1 > 0.0 || l2 > 0.0)
            {
                throw new NotSupportedException(
                    $"{nameof(Options.DecompositionMethod)} holds an already factorized matrix, so a regularization " +
                    "penalty cannot be added to it. Configure one or the other.");
            }

            FitWithSuppliedDecomposition(supplied, design, y, weights);
            return;
        }

        SetLeastSquaresFit(PenalizedLeastSquares.Fit(design, y, Options.UseIntercept, l1, l2, weights));
    }

    /// <summary>Stores a fit, and warns when its solver stopped before converging.</summary>
    private protected void SetLeastSquaresFit(PenalizedLeastSquaresResult fit)
    {
        if (!fit.Converged)
        {
            System.Diagnostics.Trace.TraceWarning(
                $"[AiDotNet] Warning: {GetType().Name} did not converge in {fit.Iterations} iterations. Raise the " +
                "iteration limit, scale the features or use a stronger penalty.");
        }

        Coefficients = new Vector<T>(fit.Coefficients.Select(NumOps.FromDouble).ToArray());
        Intercept = NumOps.FromDouble(fit.Intercept);
    }

    /// <summary>
    /// The weights of the L1 and squared L2 penalties that <see cref="Regularization"/> stands for.
    /// </summary>
    /// <exception cref="NotSupportedException">The regularizer is a custom type, whose penalty is unknown.</exception>
    private protected (double L1, double L2) GetPenalty()
    {
        var options = Regularization.GetOptions();
        return Regularization switch
        {
            NoRegularization<T, Matrix<T>, Vector<T>> => (0.0, 0.0),
            L1Regularization<T, Matrix<T>, Vector<T>> => (options.Strength, 0.0),
            L2Regularization<T, Matrix<T>, Vector<T>> => (0.0, options.Strength),
            ElasticNetRegularization<T, Matrix<T>, Vector<T>> =>
                (options.Strength * options.L1Ratio, options.Strength * (1.0 - options.L1Ratio)),
            _ => throw new NotSupportedException(
                $"{GetType().Name} is solved directly and supports the None, L1, L2 and Elastic Net regularizers, not " +
                $"{Regularization.GetType().Name}, whose penalty it cannot read."),
        };
    }

    /// <summary>Solves the normal equations with the factorization of X'X (or X'WX) that the caller supplied.</summary>
    private void FitWithSuppliedDecomposition(
        IMatrixDecomposition<T> supplied, Matrix<T> design, Vector<T> y, Vector<T>? weights)
    {
        var x = Options.UseIntercept ? design.AddConstantColumn(NumOps.One) : design;
        var solution = supplied.Solve(x.Transpose().Multiply(weights is null ? y : y.PointwiseMultiply(weights)));
        int first = Options.UseIntercept ? 1 : 0;
        Intercept = Options.UseIntercept ? solution[0] : NumOps.Zero;
        Coefficients = RegressionEngineOps2.Slice(solution, first, solution.Length - first);
    }

    /// <summary>
    /// Solves a linear system of equations using the specified decomposition method.
    /// </summary>
    /// <param name="a">The coefficient matrix.</param>
    /// <param name="b">The right-hand side vector.</param>
    /// <returns>The solution vector.</returns>
    /// <remarks>
    /// <para>
    /// This method solves the linear system Ax = b using either the specified decomposition method
    /// or the normal equation as a fallback.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b>
    /// Many regression problems involve solving a system of linear equations. This method provides
    /// a way to solve such systems using various mathematical techniques. The choice of technique
    /// can affect the accuracy and efficiency of the solution, especially for large or ill-conditioned
    /// systems.
    /// </para>
    /// </remarks>
    protected Vector<T> SolveSystem(Matrix<T> a, Vector<T> b)
    {
        var decomposition = Options.DecompositionMethod;

        if (decomposition != null)
        {
            return decomposition.Solve(b);
        }
        else
        {
            // Prefer a direct solve for square systems; only use the normal equation as a fallback
            // for non-square (over/under-determined) systems.
            if (a.Rows == a.Columns)
            {
                try
                {
                    // Fast/stable for symmetric positive definite systems.
                    var cholesky = new CholeskyDecomposition<T>(a);
                    return cholesky.Solve(b);
                }
                catch (Exception ex) when (ex is ArgumentException or InvalidOperationException or MatrixFactorizationException)
                {
                    try
                    {
                        // General-purpose fallback for square systems.
                        var lu = new LuDecomposition<T>(a);
                        var result = lu.Solve(b);

                        // LU on singular matrices may silently produce NaN/Infinity instead of throwing.
                        // Detect this and fall through to SVD which handles rank-deficient matrices.
                        bool hasInvalid = !RegressionEngineOps2.AllFinite(result);
                        if (hasInvalid)
                        {
                            throw new InvalidOperationException("LU solution contains NaN or Infinity values.");
                        }

                        return result;
                    }
                    catch (Exception ex2) when (ex2 is ArgumentException or InvalidOperationException or MatrixFactorizationException)
                    {
                        // Most robust fallback (handles singular/ill-conditioned matrices).
                        var svd = new SvdDecomposition<T>(a);
                        return svd.Solve(b);
                    }
                }
            }

            // Use normal equation if specifically selected or as a fallback
            return SolveNormalEquation(a, b);
        }
    }

    /// <summary>
    /// Solves a linear system using the normal equation.
    /// </summary>
    /// <param name="a">The coefficient matrix.</param>
    /// <param name="b">The right-hand side vector.</param>
    /// <returns>The solution vector.</returns>
    /// <remarks>
    /// <para>
    /// This method solves the normal equation (A^T A)x = A^T b using LU decomposition.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b>
    /// The normal equation is a way to solve linear regression problems by transforming them into
    /// a form that can be solved directly. It's computationally efficient for small to medium-sized
    /// problems but can be numerically unstable for ill-conditioned matrices. This method is used
    /// as a fallback when no specific decomposition method is specified.
    /// </para>
    /// </remarks>
    private Vector<T> SolveNormalEquation(Matrix<T> a, Vector<T> b)
    {
        var aTa = a.Transpose().Multiply(a);
        var aTb = a.Transpose().Multiply(b);

        // Use LU decomposition for solving the normal equation
        var normalDecomposition = new NormalDecomposition<T>(aTa);
        return normalDecomposition.Solve(aTb);
    }

    /// <summary>
    /// Gets all model parameters (coefficients and intercept) as a single vector.
    /// </summary>
    /// <returns>A vector containing all model parameters.</returns>
    /// <remarks>
    /// <para>
    /// This method returns a vector containing all model parameters (coefficients followed by intercept)
    /// for use with optimization algorithms or model comparison.
    /// </para>
    /// <para><b>For Beginners:</b> This method packages all the model's parameters into a single collection.
    ///
    /// Think of the parameters as the "recipe" for your model's predictions:
    /// - The coefficients represent how much each feature contributes to the prediction
    /// - The intercept is the baseline prediction when all features are zero
    ///
    /// Getting all parameters at once allows tools to optimize the model or compare different models.
    /// For example, an optimization algorithm might try different combinations of parameters to find
    /// the ones that give the most accurate predictions.
    /// </para>
    /// </remarks>
    private Vector<T> GetCoreParameters()
    {
        // Create a new vector with enough space for coefficients + intercept (if used)
        int paramCount = Coefficients.Length + (Options.UseIntercept ? 1 : 0);
        // Coefficients, then the intercept as the last element (if used)
        return Options.UseIntercept
            ? RegressionEngineOps2.Append(Coefficients, Intercept)
            : Coefficients.Clone();
    }

    /// <summary>
    /// Returns the base coefficient surface followed by generated, stable-ID additional state.
    /// </summary>
    public virtual Vector<T> GetParameters()
    {
        var core = GetCoreParameters();
        var registry = AdditionalParameterRegistry;
        if (!registry.HasComponents) return core;

        var additional = registry.GetParameters();
        _ = checked(core.Length + additional.Length);
        return Vector<T>.Concatenate(core, additional);
    }

    /// <summary>
    /// Creates a new instance of the model with specified parameters.
    /// </summary>
    /// <param name="parameters">A vector containing all model parameters (coefficients and intercept).</param>
    /// <returns>A new model instance with the specified parameters.</returns>
    /// <exception cref="ArgumentException">Thrown when the parameters vector has an incorrect length.</exception>
    /// <remarks>
    /// <para>
    /// This method creates a new model with the same options but different parameter values.
    /// The parameters vector should contain coefficients followed by the intercept (if the model uses one).
    /// </para>
    /// <para><b>For Beginners:</b> This method creates a new model using a specific set of parameters.
    ///
    /// It's like creating a new recipe based on an existing one, but with different ingredient amounts.
    /// You provide all the parameters (coefficients and intercept) in a single collection, and the method:
    /// - Creates a new model
    /// - Sets its parameters to the values you provided
    /// - Returns this new model ready to use for predictions
    ///
    /// This is useful for:
    /// - Testing how different parameter values affect predictions
    /// - Using optimization algorithms that try different parameter sets
    /// - Creating ensemble models that combine multiple parameter variations
    /// </para>
    /// </remarks>
    public virtual IFullModel<T, Matrix<T>, Vector<T>> WithParameters(Vector<T> parameters)
    {
        // Fitted basis functions can depend on buffers such as the spline boundaries.
        // A new instance has neither those buffers nor their layout.
        if (Coefficients.Length > 0 && AdditionalParameterRegistry.HasComponents)
        {
            var copy = (RegressionBase<T>)Clone();
            if (parameters.Length == ExpectedParameterCount)
                copy.SetCoreParameters(parameters);
            else
                copy.SetParameters(parameters);
            return copy;
        }

        // Handle untrained models: if Coefficients are empty, infer coefficient count from parameters
        int coefficientCount = Coefficients.Length;
        if (coefficientCount == 0)
        {
            // For untrained model, infer coefficient count from parameters
            // If UseIntercept: coeffCount = parameters.Length - 1
            // If not UseIntercept: coeffCount = parameters.Length
            coefficientCount = Options.UseIntercept ? parameters.Length - 1 : parameters.Length;

            // Guard against invalid parameter count (e.g., empty params with UseIntercept)
            if (coefficientCount < 0)
            {
                throw new ArgumentException(
                    $"Parameters vector too short: expected at least {(Options.UseIntercept ? 1 : 0)} elements for intercept, but got {parameters.Length}",
                    nameof(parameters));
            }
        }

        int expectedCount = coefficientCount + (Options.UseIntercept ? 1 : 0);
        if (parameters.Length != expectedCount)
        {
            throw new ArgumentException($"Expected {expectedCount} parameters, but got {parameters.Length}", nameof(parameters));
        }

        // Lightweight copy: CreateNewInstance() + parameter assignment.
        // Do NOT use Clone/DeepCopy which does Serialize+Deserialize — that was
        // called 1600+ times per optimization run, dominating training time.
        var newModel = (RegressionBase<T>)CreateNewInstance();

        // Extract coefficients
        Vector<T> newCoefficients = parameters.GetSubVector(0, coefficientCount);

        // Set the coefficients in the new model
        newModel.Coefficients = newCoefficients;

        // Set the intercept if used
        if (Options.UseIntercept)
        {
            newModel.Intercept = parameters[coefficientCount];
        }
        else
        {
            newModel.Intercept = NumOps.Zero;
        }

        return newModel;
    }

    /// <summary>
    /// Gets the indices of features that are actively used in the model.
    /// </summary>
    /// <returns>An enumerable collection of indices for features with non-zero coefficients.</returns>
    /// <remarks>
    /// <para>
    /// This method identifies which features are actually contributing to the model's predictions by
    /// returning the indices of all features with non-zero coefficients.
    /// </para>
    /// <para><b>For Beginners:</b> This method tells you which input features actually matter in the model.
    ///
    /// Not all features necessarily contribute to predictions. Some might have coefficients of zero,
    /// meaning they're effectively ignored by the model. This method returns the positions (indices) of
    /// features that do have an effect on predictions.
    ///
    /// For example, if your model has 10 features but only features at positions 2, 5, and 7
    /// have non-zero coefficients, this method would return [2, 5, 7].
    ///
    /// This is useful for:
    /// - Feature selection (identifying which features are most important)
    /// - Model simplification (removing unused features)
    /// - Understanding which inputs actually affect the prediction
    /// </para>
    /// </remarks>
    public virtual IEnumerable<int> GetActiveFeatureIndices()
    {
        // Bound indices to the actual input feature count to prevent out-of-range access.
        // Coefficients.Length may exceed the input feature count when the model includes
        // intercept terms or generated features (e.g., in genetic/symbolic regression).
        int maxIndex = TrainingFeatureCount > 0 ? TrainingFeatureCount : Coefficients.Length;
        int count = Math.Min(Coefficients.Length, maxIndex);
        if (count <= 0)
        {
            return Array.Empty<int>();
        }

        // Positions whose coefficient is not exactly zero (NaN counts as non-zero), ascending.
        var used = Coefficients.GetSubVector(0, count).AsTensor();
        var nonZero = Engine.ScalarMinusTensor(NumOps.One, Engine.TensorEquals(used, NumOps.Zero));
        return Engine.TensorNonzero(nonZero).ToArray();
    }

    /// <summary>
    /// Determines whether a specific feature is used in the model.
    /// </summary>
    /// <param name="featureIndex">The zero-based index of the feature to check.</param>
    /// <returns>True if the feature has a non-zero coefficient; otherwise, false.</returns>
    /// <exception cref="ArgumentOutOfRangeException">Thrown when the feature index is outside the valid range.</exception>
    /// <remarks>
    /// <para>
    /// This method checks whether a specific feature is actively contributing to the model's predictions
    /// by verifying if its corresponding coefficient is non-zero.
    /// </para>
    /// <para><b>For Beginners:</b> This method checks if a specific input feature affects the model's predictions.
    ///
    /// You provide the position (index) of a feature, and the method tells you whether that feature
    /// is actually used in making predictions. A feature is considered "used" if its coefficient
    /// is not zero.
    ///
    /// For example, if feature #3 has a coefficient of 0, this method would return false because
    /// that feature doesn't affect the model's output.
    ///
    /// This is useful when you want to check a specific feature's importance rather than
    /// getting all important features at once.
    /// </para>
    /// </remarks>
    public virtual bool IsFeatureUsed(int featureIndex)
    {
        if (featureIndex < 0 || featureIndex >= Coefficients.Length)
        {
            throw new ArgumentOutOfRangeException(nameof(featureIndex),
                $"Feature index must be between 0 and {Coefficients.Length - 1}");
        }

        return !NumOps.Equals(Coefficients[featureIndex], NumOps.Zero);
    }

    /// <summary>
    /// Sets the parameters for this model.
    /// </summary>
    /// <param name="parameters">A vector containing all model parameters (coefficients and intercept).</param>
    /// <exception cref="ArgumentException">Thrown when the parameters vector has an incorrect length.</exception>
    /// <remarks>
    /// <para>
    /// This method updates the model's parameters in-place. The parameters vector should contain
    /// coefficients followed by the intercept (if the model uses one).
    /// </para>
    /// <para><b>For Beginners:</b> This method updates the model's parameters directly.
    ///
    /// Unlike WithParameters() which creates a new model, this method modifies the current model.
    /// The parameters include the coefficients (how much each feature affects the prediction) and
    /// the intercept (the baseline value).
    /// </para>
    /// </remarks>
    private void SetCoreParameters(Vector<T> parameters)
    {
        // Handle untrained models: if Coefficients are empty, infer coefficient count from parameters
        int coefficientCount = Coefficients.Length;
        if (coefficientCount == 0)
        {
            // For untrained model, infer coefficient count from parameters
            // If UseIntercept: coeffCount = parameters.Length - 1
            // If not UseIntercept: coeffCount = parameters.Length
            coefficientCount = Options.UseIntercept ? parameters.Length - 1 : parameters.Length;
            // Resize the Coefficients vector to fit
            Coefficients = new Vector<T>(coefficientCount);
        }

        int expectedCount = coefficientCount + (Options.UseIntercept ? 1 : 0);
        if (parameters.Length != expectedCount)
        {
            throw new ArgumentException($"Expected {expectedCount} parameters, but got {parameters.Length}", nameof(parameters));
        }

        // Extract and set coefficients (copied into the existing vector, in place)
        parameters.AsSpan().Slice(0, coefficientCount).CopyTo(Coefficients.AsWritableSpan());

        // Set the intercept if used
        if (Options.UseIntercept)
        {
            Intercept = parameters[coefficientCount];
        }
    }

    /// <summary>
    /// Restores the base coefficient surface and generated additional state from one exact layout.
    /// </summary>
    public virtual void SetParameters(Vector<T> parameters)
    {
        if (parameters is null) throw new ArgumentNullException(nameof(parameters));
        var registry = AdditionalParameterRegistry;
        if (!registry.HasComponents)
        {
            SetCoreParameters(parameters);
            return;
        }

        var additionalLayout = registry.ParameterLayout;
        if (!additionalLayout.ParameterCount.HasValue)
            throw new ParameterLayoutNotReadyException("restore", ParameterLayout);

        int coreCount = ExpectedParameterCount;
        int additionalCount = checked((int)additionalLayout.ParameterCount.Value);
        if (parameters.Length != coreCount + additionalCount)
            throw new ArgumentException(
                $"Expected {coreCount + additionalCount} parameters, got {parameters.Length}.",
                nameof(parameters));

        var core = parameters.GetSubVector(0, coreCount);
        SetCoreParameters(core);

        var additional = parameters.GetSubVector(coreCount, additionalCount);
        registry.SetParameters(additional);
    }

    /// <summary>
    /// Sets the active feature indices for this model.
    /// </summary>
    /// <param name="featureIndices">The indices of features to activate.</param>
    /// <remarks>
    /// <para>
    /// This method sets the coefficients for the specified features to their current values
    /// and sets all other coefficients to zero, effectively activating only the specified features.
    /// </para>
    /// <para><b>For Beginners:</b> This method selectively activates only certain features.
    ///
    /// You provide a list of feature positions (indices), and the method will:
    /// - Keep the coefficients for those features
    /// - Set all other feature coefficients to zero
    ///
    /// This is useful for feature selection, where you want to use only a subset of available features.
    /// </para>
    /// </remarks>
    public virtual void SetActiveFeatureIndices(IEnumerable<int> featureIndices)
    {
        // Create a set for fast lookup
        var activeSet = new HashSet<int>(featureIndices);

        // Set coefficients to zero for inactive features
        var active = Enumerable.Range(0, Coefficients.Length).Select(activeSet.Contains).ToArray();
        if (active.Length > 0)
        {
            var coefficients = Coefficients.AsTensor();
            var kept = Engine.TensorWhere(active, coefficients, Engine.TensorZerosLike(coefficients)).ToVector();
            kept.AsSpan().CopyTo(Coefficients.AsWritableSpan());
        }
    }

    /// <summary>
    /// Sets the coefficients and intercept directly for deserialization purposes.
    /// </summary>
    /// <param name="coefficients">The coefficient vector to set.</param>
    /// <param name="intercept">The intercept value to set.</param>
    public virtual void SetCoefficientsAndIntercept(Vector<T> coefficients, T intercept)
    {
        Coefficients = coefficients;
        Intercept = intercept;
    }

    /// <summary>
    /// Gets the feature importance scores as a dictionary.
    /// </summary>
    /// <returns>A dictionary mapping feature names to their importance scores.</returns>
    /// <remarks>
    /// <para>
    /// This method returns feature importance scores based on the absolute values of coefficients.
    /// If feature names are not available, it uses indices as names (e.g., "Feature_0", "Feature_1").
    /// </para>
    /// <para><b>For Beginners:</b> This method tells you which features are most important.
    ///
    /// It returns a dictionary where:
    /// - Keys are feature names (or "Feature_0", "Feature_1", etc. if names aren't set)
    /// - Values are importance scores (higher means more important)
    ///
    /// In regression models, importance is typically based on the absolute value of coefficients.
    /// </para>
    /// </remarks>
    public virtual Dictionary<string, T> GetFeatureImportance()
    {
        var importances = CalculateFeatureImportances();
        var result = new Dictionary<string, T>();

        // Pure data movement from the vector into the name-keyed dictionary.
        int i = 0;
        foreach (T importance in importances)
        {
            string featureName = FeatureNames != null && i < FeatureNames.Length
                ? FeatureNames[i]
                : $"Feature_{i}";
            result[featureName] = importance;
            i++;
        }

        return result;
    }

    /// <summary>
    /// Creates a deep copy of the regression model.
    /// </summary>
    /// <returns>A new instance of the model with the same parameters and options.</returns>
    /// <remarks>
    /// <para>
    /// This method creates a new instance of the regression model with the same parameters
    /// and configuration options as the current instance.
    /// </para>
    /// <para><b>For Beginners:</b> This method creates an exact independent copy of your model.
    ///
    /// The copy has the same:
    /// - Coefficients (weights for each feature)
    /// - Intercept (base prediction value)
    /// - Configuration options (like regularization settings)
    ///
    /// But it's completely separate from the original model - changes to one won't affect the other.
    ///
    /// This is useful when you want to:
    /// - Experiment with modifying a model without affecting the original
    /// - Create multiple similar models to use in different contexts
    /// - Save a "checkpoint" of your model before making changes
    /// </para>
    /// </remarks>
    public virtual IFullModel<T, Matrix<T>, Vector<T>> DeepCopy()
    {
        return CreateSerializedCopy();
    }

    /// <summary>
    /// Creates an independent copy without dispatching through either public clone method.
    /// </summary>
    /// <remarks>
    /// Keeping the shared implementation non-virtual prevents a derived implementation such as
    /// <c>DeepCopy() =&gt; Clone()</c> from recursing when its <c>Clone()</c> fallback calls the base
    /// implementation. Public serialization remains virtual so model-specific persisted state is
    /// still included automatically.
    /// </remarks>
    private IFullModel<T, Matrix<T>, Vector<T>> CreateSerializedCopy()
    {
        // In-memory clone — route through the PUBLIC virtual Serialize /
        // Deserialize path wrapped in InternalOperation so the persistence
        // guard does not treat this as a billable op. Subclasses (LogReg,
        // MultinomialLogReg, TimeSeriesReg, GAM, RBF) override public
        // Serialize/Deserialize to capture model-specific state beyond the
        // base Coefficients+Intercept+RegOptions. If DeepCopy used the
        // private SerializeInternalUnchecked helper instead, those
        // subclass state fields (e.g. RBF kernel centers, GAM basis state,
        // multinomial class matrix) would NOT be serialized and the clone
        // would have uninitialized coefficients — which is the exact
        // failure mode the five *.Clone_ShouldProduceIdenticalPredictions
        // tests were catching. The trade-off (subclass override of public
        // Serialize could intercept the clone path) is acceptable because
        // InternalOperation already bypasses the guard surface that
        // subclass-override exfiltration would need to abuse.
        using (ModelPersistenceGuard.InternalOperation())
        {
            byte[] serialized = Serialize();
            var copy = CreateNewInstance();
            copy.Deserialize(serialized);
            return copy;
        }
    }

    /// <summary>
    /// Creates a new instance of the same type as this neural network.
    /// </summary>
    /// <returns>A new instance of the same neural network type.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This creates a blank version of the same type of neural network.
    ///
    /// It's used internally by methods like DeepCopy and Clone to create the right type of
    /// network before copying the data into it.
    /// </para>
    /// </remarks>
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
    /// Creates a clone of the regression model.
    /// </summary>
    /// <returns>A new instance of the model with the same parameters and options.</returns>
    /// <remarks>
    /// <para>
    /// This method creates a new instance of the regression model with the same parameters and configuration
    /// options as the current instance. Derived classes should override this method to provide proper cloning
    /// behavior specific to their implementation.
    /// </para>
    /// <para><b>For Beginners:</b> This method creates an exact independent copy of your model.
    ///
    /// Cloning a model means creating a new model that's exactly the same as the original,
    /// including all its learned parameters and settings. However, the clone is independent -
    /// changes to one model won't affect the other.
    ///
    /// Think of it like photocopying a document - the copy has all the same information,
    /// but you can mark up the copy without changing the original.
    ///
    /// Note: Specific regression algorithms will customize this method to ensure all their
    /// unique properties are properly copied.
    /// </para>
    /// </remarks>
    public virtual IFullModel<T, Matrix<T>, Vector<T>> Clone()
    {
        return CreateSerializedCopy();
    }

    /// <inheritdoc />
    public virtual long ParameterCount
    {
        get { return checked(ExpectedParameterCount + AdditionalParameterRegistry.ParameterCount); }
    }

    /// <inheritdoc/>
    public virtual bool SupportsParameterInitialization => ParameterCount > 0;
    /// <inheritdoc/>
    public virtual Vector<T> SanitizeParameters(Vector<T> parameters) => parameters;


    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// For regression models, the default loss function is Mean Squared Error (MSE), which measures
    /// the average squared difference between predicted and actual values. This can be customized
    /// by passing a different loss function to the constructor.
    /// </para>
    /// <para><b>For Beginners:</b> This property specifies how the model measures prediction errors.
    ///
    /// Mean Squared Error (MSE) is the standard loss function for regression because it:
    /// - Penalizes large errors more than small errors (due to squaring)
    /// - Provides smooth gradients for optimization
    /// - Has a clear mathematical interpretation (average squared distance from truth)
    ///
    /// You can customize this by passing your own loss function when creating the model.
    /// The loss function is used during gradient computation to determine how to adjust parameters
    /// to improve predictions.
    /// </para>
    /// </remarks>
    public virtual ILossFunction<T> DefaultLossFunction => _defaultLossFunction;

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// This method computes gradients for regression models using numerical differentiation.
    /// For linear regression models, the gradient of the loss with respect to coefficients is:
    /// ∂L/∂w = (1/n) * X^T * (predictions - targets)
    /// where X is the input matrix, predictions are model outputs, and targets are the desired outputs.
    /// </para>
    /// <para><b>For Beginners:</b> This method calculates how to adjust the model's parameters to reduce errors.
    ///
    /// Gradients tell us:
    /// - Which direction to change each parameter (positive or negative)
    /// - How much to change each parameter (magnitude)
    ///
    /// For regression, we compute gradients by:
    /// 1. Making a prediction with current parameters
    /// 2. Computing the error using the loss function
    /// 3. Calculating how much each parameter contributed to the error
    ///
    /// These gradients are then used by ApplyGradients() to update the parameters and improve predictions.
    /// </para>
    /// </remarks>
    public virtual Vector<T> ComputeGradients(Matrix<T> input, Vector<T> target, ILossFunction<T>? lossFunction = null)
    {
        // Note: Linear regression uses closed-form least-squares solution (MSE-based).
        // The lossFunction parameter is ignored because the gradient computation is specific
        // to the MSE objective function: ∇L = (1/n) * X^T * (predictions - target)
        // For custom loss functions, use NonLinearRegressionBase instead.

        // Make predictions
        var predictions = Predict(input);

        // Compute prediction errors (MSE gradient component)
        var errors = predictions.Subtract(target);

        // Compute gradients using MSE formula: (1/n) * X^T * errors
        var n = NumOps.FromDouble(input.Rows);
        var gradCoefficients = input.Transpose().Multiply(errors).Divide(n);

        // Build full gradient vector (coefficients + intercept)
        int parameterCount = (int)(ExpectedParameterCount);
        var parts = new List<Vector<T>> { gradCoefficients.GetSubVector(0, Coefficients.Length) };

        // Gradient for intercept is mean of errors
        if (Options.UseIntercept)
        {
            T interceptGrad = errors.Length == 0 ? NumOps.Zero : Engine.Sum(errors);
            parts.Add(new Vector<T>(new[] { NumOps.Divide(interceptGrad, n) }));
        }

        // Any remaining slots (e.g. additional registered parameters) stay zero.
        int filled = Coefficients.Length + (Options.UseIntercept ? 1 : 0);
        if (parameterCount > filled)
        {
            parts.Add(Engine.FillZero<T>(parameterCount - filled));
        }

        return Vector<T>.Concatenate(parts);
    }

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// This method updates the model's parameters (coefficients and intercept) using the computed gradients.
    /// The update rule is: parameter_new = parameter_old - learningRate * gradient
    /// </para>
    /// <para><b>For Beginners:</b> This method adjusts the model's parameters to improve predictions.
    ///
    /// Think of it like adjusting a recipe:
    /// - The gradients tell you which ingredients to increase or decrease
    /// - The learning rate controls how big the adjustments are
    /// - Small learning rates = slow, careful adjustments
    /// - Large learning rates = fast, aggressive adjustments (but risk overshooting)
    ///
    /// The method:
    /// 1. Takes the gradients (directions to improve)
    /// 2. Scales them by the learning rate (controls step size)
    /// 3. Subtracts them from current parameters (gradient descent moves opposite to gradient)
    ///
    /// After calling this method, the model should make better predictions (lower loss).
    /// </para>
    /// </remarks>
    public virtual void ApplyGradients(Vector<T> gradients, T learningRate)
    {
        // ComputeGradients returns only coefficients and the optional intercept, so with fitted buffers in the registry
        // (which ParameterCount includes) it is shorter than ParameterCount. A step must leave those buffers intact.
        long expected = AdditionalParameterRegistry.HasComponents ? ExpectedParameterCount : ParameterCount;
        if (gradients.Length != expected)
        {
            throw new ArgumentException($"Expected {expected} gradients, but got {gradients.Length}", nameof(gradients));
        }

        if (AdditionalParameterRegistry.HasComponents)
        {
            SetCoreParameters(Engine.Subtract(GetCoreParameters(), Engine.Multiply(gradients, learningRate)));
            return;
        }
        var currentParams = GetParameters();

        // Apply gradient descent: params = params - learningRate * gradients
        var newParams = Engine.Subtract(currentParams, Engine.Multiply(gradients, learningRate));

        // Use SetParameters to update all model state
        SetParameters(newParams);
    }

    /// <summary>
    /// Saves the regression model to a file.
    /// </summary>
    /// <param name="filePath">The path where the model should be saved.</param>
    /// <remarks>
    /// <para>
    /// This method saves the complete state of the regression model, including coefficients, intercept,
    /// and all configuration options, to a file.
    /// </para>
    /// <para><b>For Beginners:</b> This saves your trained model to a file so you can use it later.
    ///
    /// Think of it like saving a recipe:
    /// - It captures all the model's learned parameters (coefficients and intercept)
    /// - It saves the configuration settings used to train the model
    /// - You can load it later to make predictions without retraining
    ///
    /// This is useful for:
    /// - Deploying models to production
    /// - Sharing models with others
    /// - Avoiding the need to retrain on the same data
    /// </para>
    /// </remarks>
    /// <inheritdoc/>
    public virtual int[] GetInputShape() => new[] { Coefficients.Length };

    /// <inheritdoc/>
    public virtual int[] GetOutputShape() => new[] { 1 };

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
            serializedData, this, GetInputShape(), GetOutputShape(), SerializationFormat.Json);
        File.WriteAllBytes(fullPath, envelopedData);
    }

    /// <summary>
    /// Loads a regression model from a file.
    /// </summary>
    /// <param name="filePath">The path to the file containing the saved model.</param>
    /// <remarks>
    /// <para>
    /// This method loads the complete state of the regression model from a file, including coefficients,
    /// intercept, and all configuration options.
    /// </para>
    /// <para><b>For Beginners:</b> This loads a previously trained model from a file.
    ///
    /// It's like loading a saved recipe:
    /// - It restores all the model's learned parameters
    /// - It restores the configuration settings
    /// - The model is immediately ready to make predictions
    ///
    /// This allows you to:
    /// - Reuse models without retraining
    /// - Share models with others
    /// - Deploy models to production environments
    /// </para>
    /// </remarks>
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
    /// Saves the model's current state to a stream.
    /// </summary>
    /// <param name="stream">The stream to write the model state to.</param>
    public virtual void SaveState(Stream stream)
    {
        byte[] serializedData = Serialize();
        stream.Write(serializedData, 0, serializedData.Length);
    }

    /// <summary>
    /// Loads the model's state from a stream.
    /// </summary>
    /// <param name="stream">The stream to read the model state from.</param>
    public virtual void LoadState(Stream stream)
    {
        using var memoryStream = new MemoryStream();
        stream.CopyTo(memoryStream);
        byte[] serializedData = memoryStream.ToArray();
        Deserialize(serializedData);
    }

    // --- IDisposable (issue #1136 plan part 3) ---

    private bool _disposed;

    /// <inheritdoc/>
    public void Dispose()
    {
        Dispose(disposing: true);
        System.GC.SuppressFinalize(this);
    }

    /// <summary>Releases resources held by this regressor. Override + call base for layer/tensor cleanup.</summary>
    protected virtual void Dispose(bool disposing)
    {
        if (_disposed) return;
        _disposed = true;
    }

}
