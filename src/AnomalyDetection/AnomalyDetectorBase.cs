using AiDotNet.Helpers;
using AiDotNet.Attributes;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.Models;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.LinearAlgebra;

using AiDotNet.Models.Parameters;

namespace AiDotNet.AnomalyDetection;

/// <summary>
/// Base class for algorithmic anomaly detectors providing common functionality.
/// Extends <see cref="ModelBase{T, TInput, TOutput}"/> to participate in the unified
/// model framework (serialization, gradient computation, test generation).
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> This base class provides shared functionality for all machine learning-based
/// anomaly detectors. It handles common tasks like parameter validation, threshold computation,
/// and distance calculations, allowing specific algorithms (like Isolation Forest or LOF) to focus
/// on their unique detection logic.
/// </para>
/// <para>
/// <b>Industry Standard Defaults:</b>
/// - Contamination: 0.1 (10%) - the expected proportion of anomalies
/// - Random Seed: 42 - for reproducibility
/// </para>
/// </remarks>
public abstract partial class AnomalyDetectorBase<T> : ModelBase<T, Matrix<T>, Vector<T>>, IAnomalyDetector<T>
{

    /// <inheritdoc />
    /// <remarks>The decision threshold, which is the one value fitting learns. It is reported unconditionally rather than only once fitted -- the hand-written pair was asymmetric, returning an EMPTY vector before fitting while still accepting one value, so a threshold saved from a fitted detector could not be restored into a fresh instance. Count and vector now agree in both states and a checkpoint round-trips.</remarks>
    protected override void RegisterComponents()
    {
        RegisterParameterComponent(
            "AiDotNet.AnomalyDetection.AnomalyDetectorBase::threshold",
            new ScalarParameterSource<T>(
                () => _threshold,
                value =>
                {
                    _threshold = value;
                    // Restoring a threshold puts the detector in a fitted state: Predict can run
                    // without re-fitting on the original training data. The hand-written
                    // SetParameters did the same.
                    _isFitted = true;
                }),
            ParameterSlotRole.LearnedState,
            ParameterAvailability.Fit);
    }

    /// <inheritdoc />
    /// <remarks>
    /// Adds a restore step that runs after the fitted dimensions in the saved state have been restored and before
    /// the parameter vector is distributed, so a detector whose weights are sized by <c>Fit</c> can be loaded into a
    /// freshly constructed instance. See <see cref="PrepareFittedShapesForRestore"/>.
    /// </remarks>
    protected override void RegisterState(AiDotNet.Models.ModelStateRegistry<T> state)
    {
        base.RegisterState(state);
        state.DeclareAfterRestore(FittedShapesStateName, RestoreFittedShapes);

        if (ScoringVersion > 0)
        {
            // Written so a later load can tell which scoring the saved threshold was calibrated with; the value is
            // checked in Deserialize before anything is restored, so restoring it installs nothing.
            state.DeclareInt32(ScoringVersionStateName, () => ScoringVersion, _ => { });
        }
        state.StageWhenAbsent("AnomalyDetectorBase." + nameof(LoadedScoringVersion), _ => () => _lacksLoadedVersion = true);
        EarlierState?.Invoke(state);
    }

    /// <summary>
    /// Declares what a file of an earlier version lacks, so that loading one can restore how that version worked. Null when
    /// such a file lacks nothing.
    /// </summary>
    private protected virtual Action<AiDotNet.Models.ModelStateRegistry<T>>? EarlierState => null;

    /// <summary>
    /// Restores whether a detector ignores features without spread from a file that does not say so. Detectors stopped
    /// ignoring them when <see cref="LoadedScoringVersion"/> was added, so a file with that entry already scored as today.
    /// </summary>
    private protected static void RegisterSkippedConstantFeatures(
        AiDotNet.Models.ModelStateRegistry<T> state, string name, Action<bool> restore)
        => state.StageWhenAbsent(name, saved =>
        {
            bool skips = saved is null || !saved.Contains("AnomalyDetectorBase." + nameof(LoadedScoringVersion));
            return () => restore(skips);
        });

    private void RestoreFittedShapes()
    {
        // Allocating weights can draw from the restored generator. Keep its continuation unchanged.
        var restoreContinuation = AiDotNet.Models.ModelStateRegistry<T>.PreserveRandomContinuation(_random);
        try { PrepareFittedShapesForRestore(); }
        finally { restoreContinuation(); }
    }

    // Written since 0.238.0; a file without it comes from a release up to 0.237.1
    private const string FittedShapesStateName = "AnomalyDetectorBase.$fittedShapes";

    private const string ScoringVersionStateName = "AnomalyDetectorBase.$scoringVersion";

    /// <summary>
    /// The version of the scoring algorithm a saved threshold is calibrated against; 0 for a detector that does not
    /// version its scoring.
    /// </summary>
    /// <remarks>
    /// A detector whose scores change meaning (a different algorithm, or fitted state that now means something
    /// else) raises this, and a checkpoint written with another version, or with none, is refused on load instead of
    /// comparing the new scores against a threshold the old ones calibrated, unless <see cref="CanLoad"/> accepts it.
    /// </remarks>
    private protected virtual int ScoringVersion => 0;

    /// <summary>
    /// Whether a file with an older scoring version still scores as it did when it was saved. Version 0 is a file without one;
    /// <see cref="LoadedFromRelease"/> tells whether it is as old as release 0.237.1.
    /// </summary>
    private protected virtual bool CanLoad(int savedVersion) => false;

    /// <summary>
    /// What was wrong with the scores of an older scoring version, in past tense, for the message that refuses the file, or null.
    /// </summary>
    private protected virtual string? RetrainReason(int savedVersion) => null;

    /// <summary>
    /// Completes a detector after a file of an older scoring version that <see cref="CanLoad"/> accepts was read, for one whose
    /// fitted state has changed since. All of that state was saved by name, so the file's parameter vector, which has the older
    /// layout, is left out for the detectors that override <see cref="ReadsOldFilesByName"/>.
    /// </summary>
    private protected virtual void AdoptOldFile(int savedVersion)
    {
    }

    /// <summary>The removed detector whose files this one reads as well, or null.</summary>
    private protected virtual ReplacedDetector? Replaces => null;

    /// <summary>As <see cref="AdoptOldFile"/>, after a file of the detector in <see cref="Replaces"/> was read.</summary>
    private protected virtual void AdoptReplacedFile()
    {
    }

    /// <summary>Whether the parameter vector of an older file has another layout than today's.</summary>
    private protected virtual bool ReadsOldFilesByName => false;

    /// <summary>
    /// Moves the threshold of an older file up by a rounding error. The threshold can be the score of a training row, which
    /// must stay on the same side when today's code computes that score in another order.
    /// </summary>
    private protected void AllowForRounding()
    {
        double threshold = NumOps.ToDouble(_threshold);
        _threshold = NumOps.FromDouble(threshold + Math.Abs(threshold) * (typeof(T) == typeof(double) ? 1e-12 : 1e-6));
    }

    // How the file being loaded is read. Not saved: reading a file would overwrite it while it is in use.
    [ExternalState]
    private bool _skipsParameters;

    [ExternalState]
    private bool _isLoading;

    // Whether the file being loaded is from before LoadedScoringVersion was added: its scores were added up in another order.
    [ExternalState]
    private bool _lacksLoadedVersion;

    /// <summary>The parameter vector of an older file that was left out, while <see cref="AdoptOldFile"/> runs.</summary>
    [ExternalState]
    private protected Vector<T>? OldParameters { get; private set; }

    /// <inheritdoc/>
    public override void SetParameters(Vector<T> parameters)
    {
        if (_skipsParameters)
        {
            OldParameters = parameters;
            return;
        }

        // A release file has no $fittedShapes entry to trigger the callback. The named dimensions
        // are now available, and the parameter vector still needs its destination slots.
        if (LoadedFromRelease) RestoreFittedShapes();
        if (_isLoading && parameters is not null)
        {
            var restoreContinuation = AiDotNet.Models.ModelStateRegistry<T>.PreserveRandomContinuation(_random);
            try { PrepareForParameters(parameters.Length); }
            finally { restoreContinuation(); }
        }

        base.SetParameters(parameters!);
    }

    /// <summary>Gives the fitted matrices the sizes of a file that does not state them, while it is loaded and before its parameters are set.</summary>
    private protected virtual void PrepareForParameters(int count)
    {
    }

    /// <summary>
    /// Whether the file being loaded was written by a release up to 0.237.1, where some detectors labelled rows by another
    /// cut-off than their threshold.
    /// </summary>
    [ExternalState]
    private protected bool LoadedFromRelease { get; private set; }

    /// <summary>The scoring version of the file being loaded, for state that older files lack.</summary>
    private protected int LoadedScoringVersion { get; private set; }

    /// <inheritdoc/>
    /// <remarks>
    /// For a detector that versions its scoring, a checkpoint whose scoring version differs from the current one
    /// (including a checkpoint saved before the version was recorded) is refused with an
    /// <see cref="System.IO.InvalidDataException"/> before any state is restored: its threshold was calibrated on
    /// scores the current algorithm no longer computes, so the detector must be refitted. The message says what was wrong.
    /// Older files whose scores are still computed the same way load.
    /// </remarks>
    public override void Deserialize(byte[] data)
    {
        string liveType = GetType().FullName ?? GetType().Name;
        byte[]? replaced = data is null ? null : Replaces?.Convert(data, ModelSerializationMagic, liveType);
        if (replaced is not null) data = replaced;
        if (data is not null && ScoringVersion > 0)
        {
            int? saved = SavedScoringVersion(data, liveType, out bool isThisModelsState, out bool isRelease);
            int version = saved ?? 0;
            LoadedFromRelease = isRelease;
            if (isThisModelsState && version != ScoringVersion && (version > ScoringVersion || !CanLoad(version)))
            {
                LoadedFromRelease = false;
                string? reason = version < ScoringVersion ? RetrainReason(version) : null;
                throw new System.IO.InvalidDataException(
                    $"{GetType().Name.Split('`')[0]}: this checkpoint was saved with scoring version {version}, and this version " +
                    $"scores with version {ScoringVersion}. {(reason is null ? "" : reason + " ")}Its threshold was calibrated on " +
                    "scores that are no longer computed, so it would mislabel points. Refit the detector on the training data and " +
                    "save it again.");
            }

            LoadedScoringVersion = version;
        }

        // Reading the file replaces the property by the one saved in it.
        int fileVersion = LoadedScoringVersion;
        bool isOld = fileVersion < ScoringVersion;
        _skipsParameters = replaced is not null || (isOld && ReadsOldFilesByName);
        _lacksLoadedVersion = false;
        try
        {
            _isLoading = true;
            base.Deserialize(data!);
            if (replaced is not null) AdoptReplacedFile();
            else if (isOld) AdoptOldFile(fileVersion);
            else if (_lacksLoadedVersion) AllowForRounding();
        }
        finally
        {
            _isLoading = false;
            _skipsParameters = false;
            LoadedFromRelease = false;
            OldParameters = null;
        }

        if (_isFitted && double.IsNaN(NumOps.ToDouble(_threshold)))
        {
            _isFitted = false;
            throw new System.IO.InvalidDataException(
                $"{GetType().Name.Split('`')[0]}: the threshold in this file is not a number, so the saved detector would never " +
                "flag a row. Train the detector again and save it.");
        }
    }

    // The scoring version a payload written by ModelBase.Serialize records, or null when it records none. Reads the
    // layout only (magic, type name, parameter count, parameters, then the name-framed state block); whether the
    // payload is this model's state at all is left to ModelBase.Deserialize, which reports a mismatch itself.
    private static int? SavedScoringVersion(byte[] data, string liveType, out bool isThisModelsState, out bool isRelease)
    {
        isThisModelsState = false;
        isRelease = true;
        try
        {
            using var stream = new System.IO.MemoryStream(data, writable: false);
            using var reader = new System.IO.BinaryReader(stream, System.Text.Encoding.UTF8);
            if (reader.ReadInt32() != ModelSerializationMagic) return null;
            if (!string.Equals(reader.ReadString(), liveType, StringComparison.Ordinal)) return null;
            int parameterCount = reader.ReadInt32();
            if (parameterCount < 0) return null;
            isThisModelsState = true;

            long stateStart = stream.Position + 8L * parameterCount;
            if (stateStart >= stream.Length) return null;
            stream.Position = stateStart;
            int entries = reader.ReadInt32();
            for (int i = 0; i < entries; i++)
            {
                string name = reader.ReadString();
                int length = reader.ReadInt32();
                if (length < 0) return null;
                if (string.Equals(name, FittedShapesStateName, StringComparison.Ordinal)) isRelease = false;
                if (string.Equals(name, ScoringVersionStateName, StringComparison.Ordinal))
                    return length >= sizeof(int) ? reader.ReadInt32() : null;
                stream.Position += length;
            }

            return null;
        }
        catch (Exception ex) when (ex is System.IO.IOException || ex is FormatException || ex is ArgumentException)
        {
            // Truncated or malformed: ModelBase.Deserialize reports it.
            isThisModelsState = false;
            return null;
        }
    }

    /// <summary>
    /// Allocates the parameter storage that <c>Fit</c> sizes from the data, when it does not exist yet.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Runs during deserialization, after the saved fitted dimensions (such as the input width) have been restored and
    /// before the saved parameter values are poured in. A neural detector allocates its weight matrices here with the
    /// restored shapes; their initial values are then overwritten by the saved parameters. The default does nothing,
    /// which is right for detectors whose state is entirely declared.
    /// </para>
    /// <para><b>For Beginners:</b> Loading a saved detector into a brand-new object needs empty "slots" of the right
    /// size to copy the saved numbers into. This method creates those slots.</para>
    /// </remarks>
    protected virtual void PrepareFittedShapesForRestore()
    {
    }

    /// <summary>
    /// Provides hardware-accelerated tensor/vector operations (SIMD, GPU when available).
    /// </summary>
    protected new IEngine Engine => AiDotNetEngine.Current;

    /// <summary>
    /// The contamination parameter representing the expected proportion of anomalies in the data.
    /// Industry standard default is 0.1 (10%).
    /// </summary>
    protected readonly double _contamination;

    /// <summary>
    /// The random seed used for reproducibility.
    /// </summary>
    protected readonly int _randomSeed;

    /// <summary>
    /// Random number generator for algorithms that require randomization.
    /// </summary>
    protected readonly Random _random;

    /// <summary>
    /// The threshold for classifying samples as inliers or outliers.
    /// Initialized to zero using NumOps for proper generic type handling.
    /// </summary>
    protected T _threshold;

    // True when the caller asked for the method's own cut-off instead of a share of the training rows.
    private protected readonly bool _useOwnThreshold;

    [TrainingRows]
    private Vector<T>? _trainingScores;

    /// <summary>
    /// Indicates whether the detector has been fitted to data.
    /// </summary>
    protected bool _isFitted;

    /// <summary>
    /// Initializes a new instance of the <see cref="AnomalyDetectorBase{T}"/> class.
    /// </summary>
    /// <param name="contamination">
    /// The expected proportion of anomalies in the training data (between 0 and 0.5).
    /// Default is 0.1 (10%), which is the industry standard for most anomaly detection scenarios.
    /// Null uses the method's own cut-off (a test's critical value, or scikit-learn's 'auto'); a detector that has
    /// none refuses it.
    /// </param>
    /// <param name="randomSeed">
    /// Random seed for reproducibility. Default is 42.
    /// </param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The contamination parameter tells the algorithm roughly what percentage
    /// of your data you expect to be anomalous:
    /// - 0.1 (10%): Common default, good starting point for most datasets
    /// - 0.05 (5%): Use when anomalies are less frequent
    /// - 0.01 (1%): Use when anomalies are rare (e.g., fraud detection)
    /// </para>
    /// </remarks>
    /// <exception cref="ArgumentOutOfRangeException">
    /// Thrown when contamination is not between 0 (exclusive) and 0.5 (inclusive).
    /// </exception>
    protected AnomalyDetectorBase(double? contamination = 0.1, int randomSeed = 42)
    {
        if (contamination is null && !HasOwnThreshold)
        {
            throw new ArgumentNullException(nameof(contamination),
                $"{GetType().Name} has no cut-off of its own, so it needs the expected proportion of anomalies.");
        }

        double share = contamination ?? 0.1;
        if (!(share > 0 && share <= 0.5))
        {
            throw new ArgumentOutOfRangeException(nameof(contamination),
                "Contamination must be between 0 (exclusive) and 0.5 (inclusive). " +
                "A value of 0.1 means you expect about 10% of your data to be anomalies.");
        }

        _contamination = share;
        _useOwnThreshold = contamination is null;
        _randomSeed = randomSeed;
        _random = RandomHelper.CreateSeededRandom(randomSeed);
        _threshold = NumOps.Zero;
        _isFitted = false;
    }

    /// <inheritdoc/>
    public T Threshold => _threshold;

    /// <inheritdoc/>
    public bool IsFitted => _isFitted;

    /// <summary>
    /// Gets the anomaly score of every training row, or null before fitting (PyOD's <c>decision_scores_</c>).
    /// </summary>
    /// <remarks>
    /// <para>
    /// A neighbour-based detector leaves each training row out of its own neighbourhood here, while
    /// <see cref="ScoreAnomalies"/> treats every row as new data and finds the row itself at distance zero. These are
    /// the scores the threshold was computed from.
    /// </para>
    /// <para><b>For Beginners:</b> Use this, not a second pass over the same data, to rank the rows you fitted on.</para>
    /// </remarks>
    /// <exception cref="InvalidOperationException">The detector was loaded from a file that leaves the scores out.</exception>
    public Vector<T>? TrainingScores => RecordedTrainingScores()?.Clone();

    /// <summary>
    /// Gets the label of every training row, -1 for an anomaly and 1 for a normal row, or null before fitting
    /// (PyOD's <c>labels_</c>, scikit-learn's <c>fit_predict</c>).
    /// </summary>
    /// <exception cref="InvalidOperationException">The detector was loaded from a file that leaves the scores out.</exception>
    public Vector<T>? TrainingLabels
        => RecordedTrainingScores() is { } scores ? AnomalyTensorOps.LabelsFromThreshold(scores, _threshold) : null;

    private Vector<T>? RecordedTrainingScores()
        => _trainingScores is null && _isFitted
            ? throw new InvalidOperationException(
                "TrainingScores holds one score per training row, which saved files leave out. Fit the model again, or save " +
                "a result with ModelSaveOptions.IncludeTrainingData. The threshold is in the file.")
            : _trainingScores;

    // Whether the method defines a cut-off itself. Read by the constructor, so overrides return a constant.
    private protected virtual bool HasOwnThreshold => false;

    // The method's cut-off on the scale of its scores, read once the fitted state it depends on is in place.
    private protected virtual double OwnThreshold
        => throw new NotSupportedException($"{GetType().Name} has no cut-off of its own.");

    // For a detector that computes its threshold itself: records what TrainingScores reports.
    private protected void SetTrainingScores(Vector<T> scores) => _trainingScores = scores;

    /// <inheritdoc/>
    public abstract void Fit(Matrix<T> X);

    /// <inheritdoc/>
    public abstract Vector<T> ScoreAnomalies(Matrix<T> X);

    /// <inheritdoc/>
    public override Vector<T> Predict(Matrix<T> X)
    {
        EnsureFitted();

        var scores = ScoreAnomalies(X);
        // Scores above threshold are anomalies (-1), below are inliers (1)
        return AnomalyTensorOps.LabelsFromThreshold(scores, _threshold);
    }

    /// <summary>
    /// Validates that the input matrix is not null and has valid dimensions.
    /// </summary>
    /// <param name="X">The matrix to validate.</param>
    /// <param name="paramName">The parameter name for exception messages.</param>
    /// <exception cref="ArgumentNullException">Thrown when X is null.</exception>
    /// <exception cref="ArgumentException">Thrown when X has no rows or columns.</exception>
    protected static void ValidateInput(Matrix<T> X, string paramName = "X")
    {
        if (X is null)
        {
            throw new ArgumentNullException(paramName);
        }

        if (X.Rows == 0 || X.Columns == 0)
        {
            throw new ArgumentException(
                $"Input matrix must have at least one row and one column. Got {X.Rows} rows and {X.Columns} columns.",
                paramName);
        }
    }

    /// <summary>
    /// Ensures the detector has been fitted before prediction.
    /// </summary>
    /// <exception cref="InvalidOperationException">Thrown when the detector has not been fitted.</exception>
    protected void EnsureFitted()
    {
        if (!_isFitted)
        {
            throw new InvalidOperationException(
                "This detector has not been fitted yet. Call Fit() with training data before calling Predict() or ScoreAnomalies().");
        }
    }

    /// <summary>
    /// Calculates the threshold based on the contamination parameter and scores.
    /// </summary>
    /// <param name="scores">The anomaly scores from the training data.</param>
    /// <remarks>
    /// With contamination null, sets the method's own cut-off. Otherwise sets the threshold at the
    /// (1 - contamination) percentile of the training scores with linear
    /// interpolation between order statistics (numpy <c>percentile</c>, as pyod's
    /// <c>threshold_ = percentile(decision_scores_, 100 * (1 - contamination))</c>). Because
    /// <see cref="Predict"/> labels <c>score &gt; threshold</c> strictly, so (with distinct scores) the
    /// same training rows are flagged as pyod's <c>labels_</c>: for example 5 of 100 at contamination
    /// 0.05 and 22 of 220 at 0.1, rather than one row fewer.
    /// </remarks>
    protected void SetThresholdFromContamination(Vector<T> scores)
    {
        // Every comparison with NaN is false, so a NaN score or threshold would silently flag nothing
        if (scores.Length > 0 && Engine.TensorCountNonzero(Engine.TensorIsNan(scores.AsTensor())) != 0)
            throw InvalidScore();
        if (_useOwnThreshold)
        {
            T own = UsableThreshold(OwnThreshold);
            _trainingScores = scores;
            _threshold = own;
            return;
        }

        var sortedScores = scores.ToArray();
        _trainingScores = scores;
        Array.Sort(sortedScores, (a, b) => NumOps.LessThan(a, b) ? -1 : (NumOps.GreaterThan(a, b) ? 1 : 0));
        int n = sortedScores.Length;
        if (n == 0)
        {
            return;
        }

        // numpy.percentile(..., method="linear"): position (q / 100) * (n - 1) between order statistics, with
        // q = 100 (1 - contamination) exactly as pyod. No floor on the contamination is needed: for any
        // contamination > 0 the interpolated threshold lies below the largest distinct training score, so the
        // most extreme row is still flagged, and a floor would move the threshold below the configured percentile.
        double position = (1.0 - _contamination) * (n - 1);
        position = Math.Max(0.0, Math.Min(position, n - 1));
        int lower = (int)Math.Floor(position);
        int upper = Math.Min(lower + 1, n - 1);
        double fraction = position - lower;
        if (fraction <= 0.0 || upper == lower)
        {
            _threshold = sortedScores[lower];
            return;
        }

        double lo = NumOps.ToDouble(sortedScores[lower]);
        double hi = NumOps.ToDouble(sortedScores[upper]);
        // Opposite finite extremes can overflow when subtracted. A typed bound may also round out of
        // range on a double round trip, even for two identical scores.
        double threshold = lo < 0 && hi > 0 ? (1 - fraction) * lo + fraction * hi : lo + fraction * (hi - lo);
        _threshold = UsableThreshold(threshold);
    }

    /// <summary>A threshold in the numeric type, kept within its range.</summary>
    /// <exception cref="InvalidOperationException">The value is NaN, which would flag nothing without an error.</exception>
    private protected T UsableThreshold(double value)
        => double.IsNaN(value) ? throw InvalidScore() : AnomalyTensorOps.SaturatingFromDouble<T>(value);

    private InvalidOperationException InvalidScore() => new(
        $"{GetType().Name.Split('`')[0]}: a training score or the threshold is not a number, so rows cannot be labelled. " +
        "Check the training data for extreme values and rescale them.");

    /// <summary>Checks a setting that has to be a positive finite number.</summary>
    private protected static void RequirePositive(double value, string name, string advice)
    {
        if (!(value > 0.0) || double.IsInfinity(value))
        {
            throw new ArgumentOutOfRangeException(name, $"{name} must be a positive finite number, got {value}. {advice}");
        }
    }

    /// <summary>Checks a significance level, which lies between 0 and 1, both exclusive.</summary>
    private protected static void RequireSignificance(double alpha, string name)
    {
        if (!(alpha > 0.0 && alpha < 1.0))
        {
            throw new ArgumentOutOfRangeException(name, $"{name} must be between 0 and 1, got {alpha}. Recommended value is 0.05.");
        }
    }

    // === ModelBase abstract implementations ===

    /// <summary>
    /// Trains the anomaly detector. For anomaly detection, this delegates to <see cref="Fit"/>.
    /// The expectedOutput parameter is ignored since anomaly detection is unsupervised.
    /// </summary>
    public override void Train(Matrix<T> input, Vector<T> expectedOutput)
    {
        // Fitting is not a step of the caller's training loop: the fitted detector outlives the call, and an engine
        // result rented from the caller's TensorArena would be reissued after Reset/Dispose (as CausalDiscoveryBase
        // does for a structure search).
        using var noArena = AiDotNet.Tensors.Helpers.TensorArena.Suspend();
        Fit(input);
    }

    /// <inheritdoc/>
    public override ILossFunction<T> DefaultLossFunction =>
        new MeanSquaredErrorLoss<T>();

    /// <inheritdoc/>
    /// <remarks>
    /// A detector's learned state is mostly not a parameter vector: fitted weights whose shapes exist only
    /// after Fit, the member detectors of an ensemble, the training data a distance detector scores against.
    /// The serialize-and-restore clone had nothing to pour them into and failed or silently scored
    /// differently, so the copy carries every fitted field instead - deep-copied, which the shallow
    /// MemberwiseClone this replaces (#2150) was not.
    /// </remarks>
    public override IFullModel<T, Matrix<T>, Vector<T>> DeepCopy()
    {
        using (ModelPersistenceGuard.InternalOperation())
        {
            var copy = CloneEngine.CopyConfiguration(this);
            CloneEngine.CopyFittedFields(this, copy);
            return (AnomalyDetectorBase<T>)copy;
        }
    }

    /// <inheritdoc/>
    public override IFullModel<T, Matrix<T>, Vector<T>> WithParameters(Vector<T> parameters)
    {
        var clone = DeepCopy();
        ((IParameterizable<T, Matrix<T>, Vector<T>>)clone).SetParameters(parameters);
        return clone;
    }
}
