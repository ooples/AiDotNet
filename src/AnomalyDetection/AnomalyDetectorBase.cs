using AiDotNet.Helpers;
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
public abstract partial class AnomalyDetectorBase<T> : ModelBase<T, Matrix<T>, Vector<T>>, IAnomalyDetector<T>, ITrainingNoticeSource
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

        // The settings score too (a kernel coefficient, a number of neighbours), so a file brings its own. Deserialize checks a
        // file saved before they were recorded against the settings of the detector it is loaded into.
        state.DeclareString(SettingsStateName, () => DetectorSettings.Write(this),
            settings => { if (settings is not null) DetectorSettings.Read(this, settings); });
        state.DeclareAfterRestore("AnomalyDetectorBase.$fittedShapes", () =>
        {
            // The restored generator already holds the saved continuation; weight allocation below may draw
            // from it, and those draws are thrown away when the saved parameters are poured in. Put the
            // continuation back so a fresh load and a load into a fitted instance continue identically.
            var restoreContinuation = AiDotNet.Models.ModelStateRegistry<T>.PreserveRandomContinuation(_random);
            PrepareFittedShapesForRestore();
            restoreContinuation();
        });

        if (ScoringVersion > 0)
        {
            // Written so a later load can tell which scoring the saved threshold was calibrated with; the value is
            // checked in Deserialize before anything is restored, so restoring it installs nothing.
            state.DeclareInt32(ScoringVersionStateName, () => ScoringVersion, _ => { });
        }
    }

    private const string SettingsStateName = "AnomalyDetectorBase.$settings";

    private const string ScoringVersionStateName = "AnomalyDetectorBase.$scoringVersion";

    /// <summary>
    /// The version of the scoring algorithm a saved threshold is calibrated against; 0 for a detector that does not
    /// version its scoring.
    /// </summary>
    /// <remarks>
    /// A detector whose scores change meaning (a different algorithm, or fitted state that now means something
    /// else) raises this, and a checkpoint written with another version, or with none, is refused on load instead of
    /// comparing the new scores against a threshold the old ones calibrated.
    /// </remarks>
    private protected virtual int ScoringVersion => 0;

    /// <inheritdoc/>
    /// <remarks>
    /// For a detector that versions its scoring, a checkpoint whose scoring version differs from the current one
    /// (including a checkpoint saved before the version was recorded) is refused with an
    /// <see cref="System.IO.InvalidDataException"/> before any state is restored: its threshold was calibrated on
    /// scores the current algorithm no longer computes, so the detector must be refitted.
    /// <para>
    /// A file from a version that did not save the constructor settings is scored with the settings of this instance. If the
    /// file shows that it was trained with others, it is refused with an <see cref="System.IO.InvalidDataException"/> and this
    /// instance is left unfitted. If it cannot show that, a notice names the settings to check.
    /// </para>
    /// </remarks>
    public override void Deserialize(byte[] data)
    {
        if (data is null) throw new ArgumentNullException(nameof(data));
        if (ScoringVersion > 0)
        {
            byte[]? entry = SavedEntry(data, GetType().FullName ?? GetType().Name, ScoringVersionStateName, out bool isThisModelsState);
            int? saved = entry is { Length: >= sizeof(int) } ? BitConverter.ToInt32(entry, 0) : null;
            if (isThisModelsState && saved != ScoringVersion)
            {
                throw new System.IO.InvalidDataException(
                    $"{GetType().Name}: this checkpoint was saved with scoring version {saved ?? 0}, and this version " +
                    $"scores with version {ScoringVersion}. Its threshold was calibrated on scores that are no longer " +
                    "computed, so it would mislabel points. Refit the detector on the training data and save it again.");
            }
        }

        _loadNotices.Clear();
        bool hasSettings = SavedEntry(data, GetType().FullName ?? GetType().Name, SettingsStateName, out bool isOwnState) is not null
            || !isOwnState;
        try
        {
            base.Deserialize(data);
            if (hasSettings || !_isFitted) return;
            CheckSettingsOfOldFile();
        }
        catch (Exception error) when (!hasSettings && error is System.IO.InvalidDataException or ArgumentException
            or InvalidOperationException or IndexOutOfRangeException)
        {
            _isFitted = false;
            if (error is System.IO.InvalidDataException) throw;
            throw OtherSettings("constructor settings", error);
        }

        if (SettingsAnOldFileCannotShow is not { } settings) return;
        string notice = $"{GetType().Name.Split('`')[0]}: the file was saved by a version that did not store the constructor " +
            $"settings. Missing: {settings}. It is scored with the values of the detector it was loaded into, and if it was " +
            "trained with others, its scores and labels are wrong. Create the detector with the settings it was trained with " +
            "and load the file again, or train it again.";
        _loadNotices.Add(notice);
        System.Diagnostics.Trace.TraceWarning(notice);
    }

    // Not saved: it is about the file that was loaded last
    [AiDotNet.Attributes.Scratch]
    private readonly List<string> _loadNotices = new();

    /// <inheritdoc/>
    IReadOnlyList<string> ITrainingNoticeSource.TrainingNotices => _loadNotices.ToArray();

    /// <summary>
    /// The settings that change scores and that <see cref="CheckSettingsOfOldFile"/> cannot check completely, or null.
    /// </summary>
    private protected virtual string? SettingsAnOldFileCannotShow => null;

    /// <summary>
    /// Compares the settings of this instance with what a file without settings shows about them, after it was restored.
    /// </summary>
    /// <exception cref="System.IO.InvalidDataException">The file was trained with other settings.</exception>
    private protected virtual void CheckSettingsOfOldFile()
    {
    }

    /// <summary>The refusal of a file that was trained with other values of the named settings.</summary>
    private protected System.IO.InvalidDataException OtherSettings(string settings, Exception? cause = null) => new(
        $"{GetType().Name.Split('`')[0]}: the file was saved by a version that did not store the constructor settings, and it " +
        $"was trained with another {settings} than this detector has. Create the detector with the settings it was trained " +
        "with, contamination included, and load the file again, or train it again.", cause);

    /// <summary>Refuses an old file if a fitted value differs from the one that the settings of this instance give.</summary>
    private protected void RequireSame(Vector<T>? saved, Vector<T> expected, string settings)
    {
        if (saved is null || saved.Length != expected.Length) throw OtherSettings(settings);
        double tolerance = typeof(T) == typeof(double) ? 1e-7 : 1e-3;
        double[] a = saved.Select(value => NumOps.ToDouble(value)).ToArray();
        double[] b = expected.Select(value => NumOps.ToDouble(value)).ToArray();
        // Values such as MaxValue stand for "none" and say nothing about the scale
        double typical = a.Select(Math.Abs).Where(value => value < 1e30).DefaultIfEmpty(0.0).Average();
        for (int i = 0; i < a.Length; i++)
        {
            if (a[i].Equals(b[i])) continue;
            if (!(Math.Abs(a[i] - b[i]) <= tolerance * Math.Max(typical, Math.Max(Math.Abs(a[i]), Math.Abs(b[i])))))
            {
                throw OtherSettings(settings);
            }
        }
    }

    /// <summary>
    /// Refuses an old file if its threshold cannot follow from the training scores that the settings of this instance give.
    /// </summary>
    /// <remarks>
    /// The threshold is a percentile of the training scores. The contamination is not in the file either, so the threshold has to
    /// fit this instance's contamination, a multiple of 0.0001 (0.001 for float), or a whole number of training rows. Scores from
    /// other settings practically never do.
    /// </remarks>
    private protected void RequireThresholdOf(Vector<T> trainingScores, string settings)
    {
        double threshold = NumOps.ToDouble(_threshold);
        double[] sorted = trainingScores.Select(value => NumOps.ToDouble(value)).ToArray();
        if (sorted.Length == 0 || double.IsNaN(threshold) || double.IsInfinity(threshold)) return;
        Array.Sort(sorted);
        bool isDouble = typeof(T) == typeof(double);
        double relative = isDouble ? 1e-9 : 3e-6;
        int steps = isDouble ? 10000 : 1000;
        int n = sorted.Length;

        bool Fits(double contamination)
        {
            double position = Math.Max(0.0, Math.Min((1.0 - contamination) * (n - 1), n - 1));
            int lower = (int)position;
            double low = sorted[lower], high = sorted[Math.Min(lower + 1, n - 1)];
            double expected = low.Equals(high) ? low : low + (position - lower) * (high - low);
            return Math.Abs(expected - threshold) <= relative * Math.Max(Math.Abs(threshold), Math.Max(Math.Abs(low), Math.Abs(high)));
        }

        if (Fits(_contamination)
            || Enumerable.Range(1, steps / 2).Any(i => Fits((double)i / steps))
            || Enumerable.Range(1, n / 2).Any(i => Fits((double)i / n)))
        {
            return;
        }

        throw OtherSettings(settings);
    }

    // One state entry of a payload written by ModelBase.Serialize, or null when it has none of that name. Reads the
    // layout only (magic, type name, parameter count, parameters, then the name-framed state block); whether the
    // payload is this model's state at all is left to ModelBase.Deserialize, which reports a mismatch itself.
    private static byte[]? SavedEntry(byte[] data, string liveType, string entryName, out bool isThisModelsState)
    {
        isThisModelsState = false;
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
                if (string.Equals(name, entryName, StringComparison.Ordinal)) return reader.ReadBytes(length);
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
    protected AnomalyDetectorBase(double contamination = 0.1, int randomSeed = 42)
    {
        if (contamination <= 0 || contamination > 0.5)
        {
            throw new ArgumentOutOfRangeException(nameof(contamination),
                "Contamination must be between 0 (exclusive) and 0.5 (inclusive). " +
                "A value of 0.1 means you expect about 10% of your data to be anomalies.");
        }

        _contamination = contamination;
        _randomSeed = randomSeed;
        _random = RandomHelper.CreateSeededRandom(randomSeed);
        _threshold = NumOps.Zero;
        _isFitted = false;
    }

    /// <inheritdoc/>
    public T Threshold => _threshold;

    /// <inheritdoc/>
    public bool IsFitted => _isFitted;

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
    /// Sets the threshold at the (1 - contamination) percentile of the training scores with linear
    /// interpolation between order statistics (numpy <c>percentile</c>, as pyod's
    /// <c>threshold_ = percentile(decision_scores_, 100 * (1 - contamination))</c>). Because
    /// <see cref="Predict"/> labels <c>score &gt; threshold</c> strictly, so (with distinct scores) the
    /// same training rows are flagged as pyod's <c>labels_</c>: for example 5 of 100 at contamination
    /// 0.05 and 22 of 220 at 0.1, rather than one row fewer.
    /// </remarks>
    protected void SetThresholdFromContamination(Vector<T> scores)
    {
        var sortedScores = scores.ToArray();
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
        _threshold = NumOps.FromDouble(lo + fraction * (hi - lo));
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
        _loadNotices.Clear();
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
