using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.AnomalyDetection.Linear;

/// <summary>
/// Detects anomalies by their distance along the principal axes of the data.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> Principal axes are the directions in which the data varies, from the most to the least. This
/// detector asks how far a row lies from the centre along each axis, compared with how far rows usually lie there. A row
/// that breaks a relation between the columns stands out along an axis on which the others hardly vary.
/// </para>
/// <para>
/// The score is the sum over the selected axes of the squared projection divided by the variance along the axis. With all
/// axes that is the squared Mahalanobis distance; with nSelectedComponents it is the paper's test on the minor axes.
/// </para>
/// <para>
/// <b>When to use:</b>
/// - Linear relationships between the columns
/// - When anomalies break those relationships
/// </para>
/// <para>
/// PyOD cites the same paper but measures the distance from a row to the end of each axis vector, so its scores depend on
/// which way an axis points. Pass projectionDistance: false to get them.
/// </para>
/// <para>
/// Reference: Shyu, M., et al. (2003). "A Novel Anomaly Detection Scheme Based on Principal Component Classifier." ICDM
/// Foundation and New Direction of Data Mining workshop.
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.Linear)]
[ModelTask(ModelTask.AnomalyDetection)]
[ModelComplexity(ModelComplexity.Low)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("A Novel Anomaly Detection Scheme Based on Principal Component Classifier", "https://apps.dtic.mil/sti/citations/ADA465712", Year = 2003, Authors = "Mei-Ling Shyu, Shu-Ching Chen, Kanoksri Sarinnapakorn, LiWu Chang")]
public partial class PCADetector<T> : AnomalyDetectorBase<T>
{
    private readonly int? _nComponents;
    private readonly int? _nSelectedComponents;
    // Not readonly: a saved detector keeps its settings
    private bool _weighted;
    private bool _standardize;
    private bool _projectionDistance;
    [Buffer]
    private Vector<T>? _mean;
    [Buffer]
    private Vector<T>? _scale;
    // The selected axes, one per row, and what each term is divided by
    [Buffer]
    private Matrix<T>? _axes;
    [Buffer]
    private Vector<T>? _weights;

    // What a file of version 0 holds besides the mean, null otherwise. With them the detector scores as that version did.
    [Buffer(Availability = AiDotNet.Models.Parameters.ParameterAvailability.Conditional)]
    private Matrix<T>? _components;
    [Buffer(Availability = AiDotNet.Models.Parameters.ParameterAvailability.Conditional)]
    private Vector<T>? _explainedVariance;
    [Buffer(Availability = AiDotNet.Models.Parameters.ParameterAvailability.Conditional)]
    private Vector<T>? _statisticScales;

    /// <inheritdoc/>
    /// <remarks>Version 1: squared projections over the axis variances (was T^2 plus the residual, each over its median).</remarks>
    private protected override int ScoringVersion => 1;

    /// <inheritdoc/>
    private protected override bool ReadsOldFilesByName => true;

    /// <inheritdoc/>
    /// <remarks>
    /// Files saved after release 0.237.1 keep their score: the squared distance along the axes and the squared residual, each over
    /// its size in training.
    /// </remarks>
    private protected override bool CanLoad(int savedVersion) => !LoadedFromRelease;

    /// <inheritdoc/>
    private protected override void AdoptOldFile(int savedVersion)
    {
        if (_mean is not { } mean || _components is not { } components || _explainedVariance is not { } explained
            || _statisticScales is not { Length: 2 } || components.Columns != mean.Length || components.Rows != explained.Length)
        {
            _isFitted = false;
            throw new System.IO.InvalidDataException("PCADetector: the file has no complete set of axes.");
        }

        // Not used by that score, but a fitted detector has them
        _axes = components;
        _weights = explained;
        _scale = RowDistances.ToVector<T>(Enumerable.Repeat(1.0, mean.Length).ToArray());
        AllowForRounding();
    }

    /// <inheritdoc/>
    private protected override Action<AiDotNet.Models.ModelStateRegistry<T>>? EarlierState => state =>
        state.ResetWhenAbsent("PCADetector._statisticScales", () => _statisticScales = null);

    /// <inheritdoc/>
    private protected override string? RetrainReason(int savedVersion) =>
        "Older versions added the residual to the distance along the main axes, instead of summing the squared projections over the variance of each axis.";

    /// <summary>Gets the number of principal axes, or null for as many as the data allows.</summary>
    public int? NComponents => _nComponents;

    /// <summary>Gets how many of the axes count in the score, or null for all of them.</summary>
    public int? NSelectedComponents => _nSelectedComponents;

    /// <summary>Gets whether every axis is weighted by the inverse of its variance.</summary>
    public bool Weighted => _weighted;

    /// <summary>Gets whether the columns are scaled to unit variance first.</summary>
    public bool Standardize => _standardize;

    /// <summary>Gets whether a row is measured by its projections (the paper) or by its distance to the axis vectors (PyOD).</summary>
    public bool ProjectionDistance => _projectionDistance;

    /// <summary>
    /// Creates a new PCA anomaly detector.
    /// </summary>
    /// <param name="nComponents">
    /// Number of principal axes, largest variance first. Null (the default) takes the smaller of the numbers of rows and
    /// columns.
    /// </param>
    /// <param name="nSelectedComponents">
    /// How many of those axes count in the score, taken from the end with the least variance, where rows that break the
    /// usual relations between the columns stand out. Null (the default) uses all of them.
    /// </param>
    /// <param name="contamination">Expected proportion of anomalies. Default is 0.1 (10%).</param>
    /// <param name="randomSeed">Not used by the method, which has no randomness. Default is 42.</param>
    /// <param name="weighted">
    /// Whether to divide every term by the variance of its axis. Default is true. Axes without variance are then left out.
    /// </param>
    /// <param name="standardize">Whether to scale the columns to unit variance first. Default is true.</param>
    /// <param name="projectionDistance">
    /// True (the default) adds the squared projections of a row on the axes, as in the paper. False gives PyOD's scores: the
    /// distances from the row to the unit axis vectors themselves, over their shares of the variance.
    /// </param>
    public PCADetector(int? nComponents = null, int? nSelectedComponents = null, double contamination = 0.1,
        int randomSeed = 42, bool weighted = true, bool standardize = true, bool projectionDistance = true)
        : base(contamination, randomSeed)
    {
        if (nComponents < 1)
        {
            throw new ArgumentOutOfRangeException(nameof(nComponents), "NComponents must be at least 1, or null.");
        }

        if (nSelectedComponents < 1 || nSelectedComponents > nComponents)
        {
            throw new ArgumentOutOfRangeException(nameof(nSelectedComponents),
                "NSelectedComponents must be at least 1 and at most NComponents, or null.");
        }

        _nComponents = nComponents;
        _nSelectedComponents = nSelectedComponents;
        _weighted = weighted;
        _standardize = standardize;
        _projectionDistance = projectionDistance;
    }

    /// <inheritdoc/>
    public override void Fit(Matrix<T> X)
    {
        ValidateInput(X);

        int n = X.Rows;
        int d = X.Columns;
        int most = Math.Min(n, d);
        int components = _nComponents ?? most;
        if (n < 2)
        {
            throw new ArgumentException("At least two rows are needed to measure variance.", nameof(X));
        }

        if (components > most || _nSelectedComponents > components)
        {
            throw new ArgumentException(
                $"NComponents and NSelectedComponents can be at most {most} for {n} rows and {d} columns.", nameof(X));
        }

        var engine = Engine;
        var data = AnomalyTensorOps.FromDoubles<double>(
            AnomalyTensorOps.ToFiniteDoubles(AnomalyTensorOps.ToTensor(X), nameof(X)), n, d);
        var (means, deviations) = AnomalyTensorOps.ColumnMeanStd(data.ToMatrix());
        var scale = _standardize ? deviations.Select(s => s > 0.0 ? s : 1.0).ToArray() : Enumerable.Repeat(1.0, d).ToArray();
        var standardized = AnomalyTensorOps.DivideRow(AnomalyTensorOps.SubtractRow(data, means.AsTensor()),
            AnomalyTensorOps.FromDoubles<double>(scale, d));
        var (values, vectors) = AnomalyTensorOps.SymmetricEigenDescending(AnomalyTensorOps.Covariance(standardized, n - 1.0));

        var variances = values.ToArray();
        var kept = Enumerable.Range(0, components).ToArray();
        if (_weighted)
        {
            // PyOD's limit for a variance that is zero up to rounding
            double floor = 16 * d * 2.220446049250313e-16 * Math.Max(0.0, variances[0]);
            kept = kept.Where(c => variances[c] > floor).ToArray();
            if (kept.Length == 0)
            {
                throw new ArgumentException("All rows are equal, so there is no variance to measure rows against.", nameof(X));
            }
        }

        kept = kept.Skip(Math.Max(0, kept.Length - (_nSelectedComponents ?? components))).ToArray();
        double total = _projectionDistance ? 1.0 : variances.Sum(v => Math.Max(0.0, v));
        var weights = kept.Select(c => _weighted ? variances[c] / total : 1.0).ToArray();
        _mean = RowDistances.ToVector<T>(means.ToArray());
        _scale = RowDistances.ToVector<T>(scale);
        _axes = AnomalyTensorOps.SelectRows(vectors, kept).Cast<T>().ToMatrix();
        _weights = RowDistances.ToVector<T>(weights);

        (_components, _explainedVariance, _statisticScales) = (null, null, null);
        SetThresholdFromContamination(Score(X));
        _isFitted = true;
    }

    /// <inheritdoc/>
    public override Vector<T> ScoreAnomalies(Matrix<T> X)
    {
        EnsureFitted();
        return Score(X);
    }

    // Hotelling's T^2 along the axes plus the squared residual, each over its size in training. In the precision of the file,
    // because a residual that is only rounding counts too.
    private Vector<T> ScoreVersion0(Matrix<T> X)
    {
        if (_mean is not { } mean || _components is not { } components || _explainedVariance is not { } variances
            || _statisticScales is not { } scales)
        {
            throw new InvalidOperationException("Model not properly fitted.");
        }

        if (X.Columns != mean.Length)
        {
            throw new ArgumentException(
                $"Input has {X.Columns} features, but model was fitted with {mean.Length} features.", nameof(X));
        }

        var engine = Engine;
        var axes = AnomalyTensorOps.ToTensor(components);
        var explained = variances.AsTensor();
        var centered = AnomalyTensorOps.SubtractRow(AnomalyTensorOps.ToTensor(X), mean.AsTensor());
        var projected = engine.TensorMatMul(centered, engine.TensorTranspose(axes));
        var significant = engine.TensorGreaterThan(explained, NumOps.FromDouble(1e-10));
        var reconstructed = engine.TensorMatMul(AnomalyTensorOps.MultiplyRow(projected, significant), axes);
        var residual = engine.ReduceSum(
            engine.TensorSquare(engine.TensorSubtract(centered, reconstructed)), new[] { 1 }, false);
        var inverse = engine.TensorWhere(significant,
            engine.TensorReciprocal(engine.TensorWhere(significant, explained, Tensor<T>.CreateOnes(new[] { variances.Length }))),
            Tensor<T>.CreateZeros(new[] { variances.Length }));
        var along = engine.ReduceSum(
            AnomalyTensorOps.MultiplyRow(engine.TensorSquare(projected), inverse), new[] { 1 }, false);
        return engine.TensorAdd(engine.TensorDivideScalar(along, scales[0]), engine.TensorDivideScalar(residual, scales[1])).ToVector();
    }

    private Vector<T> Score(Matrix<T> X)
    {
        ValidateInput(X);
        if (_statisticScales is not null) return ScoreVersion0(X);
        if (_mean is not { } mean || _scale is not { } scale || _axes is not { } axes || _weights is not { } weights)
        {
            throw new InvalidOperationException("Model not properly fitted.");
        }

        if (X.Columns != mean.Length)
        {
            throw new ArgumentException(
                $"Input has {X.Columns} features, but model was fitted with {mean.Length} features.", nameof(X));
        }

        var engine = Engine;
        var rows = AnomalyTensorOps.FromDoubles<double>(
            AnomalyTensorOps.ToFiniteDoubles(AnomalyTensorOps.ToTensor(X), nameof(X)), X.Rows, X.Columns);
        var directions = AnomalyTensorOps.ToTensor(axes).Cast<double>();
        // PyOD measures from the origin when it does not standardize
        if (_projectionDistance || _standardize)
        {
            rows = AnomalyTensorOps.DivideRow(
                AnomalyTensorOps.SubtractRow(rows, mean.AsTensor().Cast<double>()), scale.AsTensor().Cast<double>());
        }

        var terms = _projectionDistance
            ? engine.TensorSquare(engine.TensorMatMul(rows, engine.TensorTranspose(directions)))
            : AnomalyTensorOps.PairwiseDistances(rows, directions);
        var sums = engine.ReduceSum(AnomalyTensorOps.DivideRow(terms, weights.AsTensor().Cast<double>()), new[] { 1 }, false);
        return RowDistances.ToVector<T>(sums.ToArray());
    }
}
