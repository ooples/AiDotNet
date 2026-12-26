using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.AnomalyDetection.Linear;

/// <summary>
/// Detects anomalies using Robust PCA (Principal Component Pursuit).
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> Robust PCA decomposes data into a low-rank component (normal patterns)
/// and a sparse component (anomalies). Unlike standard PCA, it's robust to outliers because
/// it explicitly models them as sparse corruptions.
/// </para>
/// <para>
/// The algorithm works by:
/// 1. Decompose data matrix M = L + S
/// 2. L is low-rank (captures normal patterns)
/// 3. S is sparse (captures anomalies)
/// 4. Solve via convex optimization (alternating directions)
/// 5. Score = the length of the row's part of S; new rows are split by the same optimization
/// </para>
/// <para>
/// <b>When to use:</b>
/// - Data corrupted by sparse anomalies
/// - When standard PCA is affected by outliers
/// - Video surveillance (background subtraction)
/// - Network intrusion detection
/// </para>
/// <para>
/// <b>Industry Standard Defaults:</b>
/// - Lambda: 1/sqrt(max(n,m))
/// - Max iterations: 1000
/// - Tolerance: 1e-7
/// - Contamination: 0.1 (10%)
/// </para>
/// <para>
/// Reference: Candès, E.J., et al. (2011). "Robust Principal Component Analysis?" JACM.
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.Linear)]
[ModelTask(ModelTask.AnomalyDetection)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Robust Principal Component Analysis?", "https://doi.org/10.1145/1970392.1970395", Year = 2011, Authors = "Emmanuel J. Candes, Xiaodong Li, Yi Ma, John Wright")]
public partial class RobustPCADetector<T> : AnomalyDetectorBase<T>, ITrainingNoticeSource
{
    private readonly double? _lambda;
    private readonly int _maxIterations;
    private readonly double _tolerance;
    private readonly bool _centered;
    // The row space of the low-rank part: orthonormal axes ([rank, features]) and the singular values along them
    [Buffer]
    private Matrix<T>? _axes;
    [Buffer]
    private Vector<T>? _singularValues;
    // What is subtracted from every row: the training means, or zeros without centring
    [Buffer]
    private Vector<T>? _center;
    private double _penalty;
    private int _nFeatures;
    private int _nRows;

    // The mean and the axes in a file of version 1, null otherwise. It has no axes when its low-rank part is zero.
    [Buffer(Availability = AiDotNet.Models.Parameters.ParameterAvailability.Conditional)]
    private Vector<T>? _mean;
    [Buffer(Availability = AiDotNet.Models.Parameters.ParameterAvailability.Conditional)]
    private Matrix<T>? _components;
    // Whether the score is the distance to the axes, as in version 1
    private bool _scoresDistanceToAxes;

    /// <inheritdoc/>
    /// <remarks>Version 2: the size of a row's sparse part (was the residual off the low-rank subspace).</remarks>
    private protected override int ScoringVersion => 2;

    /// <inheritdoc/>
    private protected override bool ReadsOldFilesByName => true;

    /// <inheritdoc/>
    /// <remarks>A file of version 1 keeps its score, the distance to the axes of the low-rank part.</remarks>
    private protected override bool CanLoad(int savedVersion) => savedVersion == 1;

    /// <inheritdoc/>
    private protected override void AdoptOldFile(int savedVersion)
    {
        int d = _nFeatures;
        if (_mean is not { } mean || mean.Length != d || (_components is { Rows: > 0 } saved && saved.Columns != d))
        {
            _isFitted = false;
            throw new System.IO.InvalidDataException("RobustPCADetector: the saved mean and axes do not agree.");
        }

        // Not used by that score, but a fitted detector has them
        _axes = _components is { Rows: > 0 } components ? components : new Matrix<T>(1, d);
        _singularValues = new Vector<T>(_axes.Rows);
        _center = mean;
        _scoresDistanceToAxes = true;
        AllowForRounding();
    }

    /// <inheritdoc/>
    private protected override Action<AiDotNet.Models.ModelStateRegistry<T>>? EarlierState => state =>
        state.ResetWhenAbsent("RobustPCADetector._scoresDistanceToAxes", () => _scoresDistanceToAxes = false);

    /// <inheritdoc/>
    private protected override string? RetrainReason(int savedVersion) => savedVersion == 0
        ? "The score was a distance to a mean or to the axes of the low-rank part, not the size of a row's sparse part."
        : "The score was the distance to the axes of the low-rank part, not the size of a row's sparse part.";

    /// <summary>Gets the weight of the sparse part, or null for the paper's 1 / sqrt(max(rows, columns)).</summary>
    public double? Lambda => _lambda;

    /// <summary>
    /// Gets the maximum iterations.
    /// </summary>
    public int MaxIterations => _maxIterations;

    /// <summary>Gets the relative error at which the iterations stop.</summary>
    public double Tolerance => _tolerance;

    /// <summary>Gets whether the training mean of every column is subtracted first.</summary>
    public bool Center => _centered;

    /// <inheritdoc/>
    /// <remarks>
    /// Theorem 1.1 of the paper guarantees the split only for a low-rank part of rank at most c m / (mu ln(M)^2), where m is
    /// the smaller and M the larger side of the data and mu is at least 1. The paper does not state c; c = 1 is our assumption.
    /// Below m = ln(M)^2 the guarantee then does not even cover rank 1, which is what the notice says.
    /// </remarks>
    IReadOnlyList<string> ITrainingNoticeSource.TrainingNotices
    {
        get
        {
            if (!_isFitted || _centered || _scoresDistanceToAxes) return Array.Empty<string>();
            int smaller = Math.Min(_nRows, _nFeatures);
            double needed = Math.Pow(Math.Log(Math.Max(_nRows, _nFeatures)), 2);
            if (smaller >= needed) return Array.Empty<string>();
            return new[]
            {
                $"Robust PCA was trained on {_nRows} rows and {_nFeatures} columns without centring. The guarantee of its paper " +
                $"does not apply to data this small (taking the paper's unstated constant as 1, the smaller side must be at least " +
                $"{(int)Math.Ceiling(needed)}), so outliers may not stand out. Subtracting the column means with center: true " +
                "often helps.",
            };
        }
    }

    /// <summary>
    /// Creates a new Robust PCA anomaly detector.
    /// </summary>
    /// <param name="lambda">
    /// Weight of the sparse part; a larger value puts less into it. Null (the default) is the paper's
    /// 1 / sqrt(max(rows, columns)).
    /// </param>
    /// <param name="maxIterations">Maximum iterations. Default is 1000.</param>
    /// <param name="tolerance">
    /// Stop when the part of the data that neither component explains, and the last change of the sparse part, are at most
    /// this share of the data. Default is 1e-7, as in the paper.
    /// </param>
    /// <param name="contamination">Expected proportion of anomalies. Default is 0.1 (10%).</param>
    /// <param name="randomSeed">Not used by the method, which has no randomness. Default is 42.</param>
    /// <param name="center">
    /// Whether to subtract the training mean of every column first, also from new rows. False (the default) splits the data
    /// as given, as the paper does. The paper's guarantee needs a low-rank part of small rank compared with the number of
    /// columns, so with few columns an outlier may not stand out; centring often helps there.
    /// </param>
    public RobustPCADetector(double? lambda = null, int maxIterations = 1000, double tolerance = 1e-7,
        double contamination = 0.1, int randomSeed = 42, bool center = false)
        : base(contamination, randomSeed)
    {
        if (maxIterations < 1)
        {
            throw new ArgumentOutOfRangeException(nameof(maxIterations),
                "MaxIterations must be at least 1. Recommended is 1000.");
        }

        if (!(tolerance > 0 && tolerance < 1))
        {
            throw new ArgumentOutOfRangeException(nameof(tolerance),
                "Tolerance must be between 0 and 1. Recommended is 1e-7.");
        }

        if (lambda is double value && !(value > 0 && !double.IsInfinity(value)))
        {
            throw new ArgumentOutOfRangeException(nameof(lambda), "Lambda must be positive, or null.");
        }

        _lambda = lambda;
        _maxIterations = maxIterations;
        _tolerance = tolerance;
        _centered = center;
    }

    /// <inheritdoc/>
    public override void Fit(Matrix<T> X)
    {
        ValidateInput(X);

        int n = X.Rows;
        int d = X.Columns;
        var values = AnomalyTensorOps.ToFiniteDoubles(AnomalyTensorOps.ToTensor(X), nameof(X));
        _nFeatures = d;
        _nRows = n;
        _scoresDistanceToAxes = false;
        (_mean, _components) = (null, null);
        var center = new double[d];
        for (int j = 0; _centered && j < d; j++) center[j] = ColumnMean(values, j);
        _center = RowDistances.ToVector<T>(center);
        // Calibrate on the same representable center that ScoreAnomalies will use.
        Subtract(values, AnomalyTensorOps.ToDoubles(_center.AsTensor()));
        _penalty = _lambda ?? 1.0 / Math.Sqrt(Math.Max(n, d));
        var (axes, singular) = RowSpace(AnomalyTensorOps.FromDoubles<double>(values, n, d), values.Sum(v => Math.Abs(v)));
        _axes = axes;
        _singularValues = RowDistances.ToVector<T>(singular);

        SetThresholdFromContamination(Score(values, n));
        _isFitted = true;
    }

    // The mean of a column; a constant column gives exactly its value, so that centring leaves no rounding behind
    private double ColumnMean(double[] values, int column)
    {
        double first = values[column];
        double sum = 0.0;
        for (int i = column; i < values.Length; i += _nFeatures) sum += values[i] - first;
        return first + sum / (values.Length / _nFeatures);
    }

    private static void Subtract(double[] rows, double[] center)
    {
        for (int i = 0; i < rows.Length; i++) rows[i] -= center[i % center.Length];
    }

    // Principal Component Pursuit (Candes et al. 2011, Algorithm 1): min ||L||_* + lambda ||S||_1 with L + S = M, by
    // alternating directions with their step mu = n d / (4 ||M||_1). Only the row space of L is kept.
    private (Matrix<T> Axes, double[] Singular) RowSpace(Tensor<double> data, double absoluteSum)
    {
        int d = _nFeatures;
        if (!(absoluteSum > 0.0)) return (new Matrix<T>(1, d), new double[1]);

        var engine = Engine;
        double mu = data.Length / (4.0 * absoluteSum);
        double limit = _tolerance * Norm(data);
        var sparse = Tensor<double>.CreateZeros(new[] { data.Shape[0], d });
        var dual = sparse; // The paper's Y / mu
        Tensor<double> axes;
        double[] singular;
        int iteration = 0;
        while (true)
        {
            var (u, s, vh) = LinalgDispatch<double>.Svd(engine.TensorAdd(engine.TensorSubtract(data, sparse), dual), false);
            var shrunk = engine.TensorMax(engine.TensorSubtractScalar(s, 1.0 / mu), 0.0);
            var lowRank = engine.TensorMatMul(AnomalyTensorOps.MultiplyRow(u, shrunk), vh);
            var rest = engine.TensorAdd(engine.TensorSubtract(data, lowRank), dual);
            var previous = sparse;
            sparse = engine.TensorSubtract(
                engine.TensorMax(engine.TensorSubtractScalar(rest, _penalty / mu), 0.0),
                engine.TensorMax(engine.TensorSubtractScalar(engine.TensorNegate(rest), _penalty / mu), 0.0));
            var residual = engine.TensorSubtract(engine.TensorSubtract(data, lowRank), sparse);
            dual = engine.TensorAdd(dual, residual);
            // The paper tests the residual alone, which can be tiny while the split itself still moves
            if (++iteration >= _maxIterations
                || (Norm(residual) <= limit && Norm(engine.TensorSubtract(sparse, previous)) <= limit))
            {
                singular = shrunk.ToArray().Where(value => value > 0.0).ToArray();
                axes = vh;
                break;
            }
        }

        // A low-rank part of zero is kept as one axis of length zero
        int rank = singular.Length;
        return rank == 0 ? (new Matrix<T>(1, d), new double[1])
            : (engine.TensorSlice(axes, new[] { 0, 0 }, new[] { rank, d }).Cast<T>().ToMatrix(), singular);
    }

    private double Norm(Tensor<double> values) => Math.Sqrt(Engine.TensorSum(Engine.TensorSquare(values)));

    /// <inheritdoc/>
    /// <remarks>
    /// The score is the length of the row's sparse part. At the solution, the nuclear norm splits over the rows: with the
    /// axes v_k and singular values s_k of the low-rank part, each row x solves min sum a_k^2 / (2 s_k) + lambda ||x - a V||_1.
    /// That returns exactly the training rows' own sparse parts, and gives new rows theirs by the same rule. The paper itself
    /// only splits the matrix it is given; this extension to new rows follows from its objective.
    /// </remarks>
    public override Vector<T> ScoreAnomalies(Matrix<T> X)
    {
        EnsureFitted();
        ValidateInput(X);
        if (X.Columns != _nFeatures)
        {
            throw new ArgumentException(
                $"Input has {X.Columns} features, but model was fitted with {_nFeatures} features.",
                nameof(X));
        }

        if (_scoresDistanceToAxes && _mean is { } mean) return ScoreVersion1(X, mean);
        if (_center is not { } center) throw new InvalidOperationException("Model not properly fitted.");
        var values = AnomalyTensorOps.ToFiniteDoubles(AnomalyTensorOps.ToTensor(X), nameof(X));
        Subtract(values, AnomalyTensorOps.ToDoubles(center.AsTensor()));
        return Score(values, X.Rows);
    }

    // The distance to the axes, in the precision of the file, because a distance that is only rounding counts too
    private Vector<T> ScoreVersion1(Matrix<T> X, Vector<T> mean)
    {
        var residual = AnomalyTensorOps.SubtractRow(AnomalyTensorOps.ToTensor(X), mean.AsTensor());
        if (_components is { Rows: > 0 } components)
        {
            var axes = AnomalyTensorOps.ToTensor(components);
            var along = Engine.TensorMatMul(residual, Engine.TensorTranspose(axes));
            residual = Engine.TensorSubtract(residual, Engine.TensorMatMul(along, axes));
        }

        return Engine.TensorSqrt(Engine.ReduceSum(Engine.TensorSquare(residual), new[] { 1 }, false)).ToVector();
    }

    private Vector<T> Score(double[] rows, int n)
    {
        if (_axes is not { } fittedAxes || _singularValues is not { } fittedValues)
        {
            throw new InvalidOperationException("Model not properly fitted.");
        }

        int d = _nFeatures;
        var axes = AnomalyTensorOps.ToTensor(fittedAxes).Cast<double>();
        // Q = V' diag(s) V
        var curvature = Engine.TensorMatMul(Engine.TensorTranspose(axes),
            AnomalyTensorOps.MultiplyColumn(axes, fittedValues.AsTensor().Cast<double>())).ToArray();
        var scores = new double[n];
        CpuParallelSettings.ParallelForOrSerial(0, n, 20L * n * d * d, i => scores[i] = SparseLength(rows, i * d, curvature));
        return RowDistances.ToVector<T>(scores);
    }

    // The length of one row's sparse part, from the dual of its problem: min y'Qy / 2 - y'x over |y_j| <= lambda, for which
    // the sparse part is x - Qy. Coordinate descent finds roughly which y_j are at the limit, and an active set method then
    // gives the exact answer.
    private double SparseLength(double[] rows, int offset, double[] curvature)
    {
        int d = _nFeatures;
        var row = new double[d];
        Array.Copy(rows, offset, row, 0, d);
        double limit = _tolerance * row.Max(v => Math.Abs(v));
        var dual = new double[d];
        var sparse = (double[])row.Clone();
        int nextSolve = 4;
        for (int sweep = 1; sweep <= _maxIterations; sweep++)
        {
            double largest = 0.0;
            for (int j = 0; j < d; j++)
            {
                double diagonal = curvature[j * d + j];
                if (!(diagonal > 0.0)) continue;
                double change = Math.Max(-_penalty, Math.Min(_penalty, dual[j] + sparse[j] / diagonal)) - dual[j];
                if (change == 0.0) continue;
                dual[j] += change;
                for (int k = 0; k < d; k++) sparse[k] -= change * curvature[j * d + k];
                largest = Math.Max(largest, Math.Abs(change) * diagonal);
            }

            if (sweep == nextSolve || largest <= limit || sweep == _maxIterations)
            {
                if (SolveFree(row, dual, curvature) is { } exact) return exact;
                if (largest <= limit) break;
                nextSolve *= 2;
            }
        }

        // Not exactly solvable at rounding level: entries whose dual value is inside the limit belong to the low-rank part
        double squares = 0.0;
        for (int j = 0; j < d; j++)
        {
            if (Math.Abs(dual[j]) >= _penalty || !(curvature[j * d + j] > 0.0)) squares += sparse[j] * sparse[j];
        }

        return Math.Sqrt(squares);
    }

    // An active set method from the dual found so far: solves for the entries inside the limit, whose sparse part is 0, stops
    // at the first that reaches the limit, and releases an entry at the limit whose sparse part has the wrong sign. Null when
    // rounding keeps it from finishing.
    private double? SolveFree(double[] row, double[] start, double[] curvature)
    {
        int d = row.Length;
        double rounding = 1e-10 * row.Max(v => Math.Abs(v));
        var dual = (double[])start.Clone();
        var atLimit = dual.Select(v => Math.Abs(v) >= _penalty).ToArray();
        for (int step = 0; step < 20 * (d + 1); step++)
        {
            var sparse = (double[])row.Clone();
            for (int j = 0; j < d; j++)
            {
                if (dual[j] == 0.0) continue;
                for (int k = 0; k < d; k++) sparse[k] -= dual[j] * curvature[j * d + k];
            }

            var free = Enumerable.Range(0, d).Where(j => !atLimit[j] && curvature[j * d + j] > 0.0).ToArray();
            if (free.Any(j => Math.Abs(sparse[j]) > rounding))
            {
                var change = SolveSystem(free, sparse, curvature);
                double share = FlatDirection(free, sparse, curvature, change, rounding) ? double.PositiveInfinity : 1.0;
                int first = -1;
                for (int i = 0; i < free.Length; i++)
                {
                    if (change[i] == 0.0) continue;
                    double room = (Math.Sign(change[i]) * _penalty - dual[free[i]]) / change[i];
                    if (room < share) (share, first) = (room, i);
                }

                if (double.IsInfinity(share)) return null;
                for (int i = 0; i < free.Length; i++) dual[free[i]] += share * change[i];
                if (first < 0) continue;
                dual[free[first]] = Math.Sign(change[first]) * _penalty;
                atLimit[free[first]] = true;
                continue;
            }

            int worst = -1;
            double lowest = -rounding;
            double squares = 0.0;
            for (int j = 0; j < d; j++)
            {
                double outward = sparse[j] * Math.Sign(dual[j]);
                if (atLimit[j] && outward < lowest) (lowest, worst) = (outward, j);
                if (atLimit[j] || !(curvature[j * d + j] > 0.0)) squares += sparse[j] * sparse[j];
            }

            if (worst < 0) return Math.Sqrt(squares);
            atLimit[worst] = false;
        }

        return null;
    }

    // When the system has no solution, replaces the change by a direction that lowers the objective without end, along which
    // the entries move until one reaches the limit.
    private static bool FlatDirection(int[] free, double[] sparse, double[] curvature, double[] change, double rounding)
    {
        int d = sparse.Length;
        int most = -1;
        double rest = 0.0;
        for (int i = 0; i < free.Length; i++)
        {
            double left = sparse[free[i]];
            for (int k = 0; k < free.Length; k++) left -= curvature[free[i] * d + free[k]] * change[k];
            if (Math.Abs(left) > Math.Max(rounding, Math.Abs(rest))) (rest, most) = (left, i);
        }

        if (most < 0) return false;
        var right = new double[d];
        for (int k = 0; k < d; k++) right[k] = -rest * curvature[free[most] * d + k];
        var others = free.Where((_, i) => i != most).ToArray();
        var solution = SolveSystem(others, right, curvature);
        for (int i = 0; i < free.Length; i++) change[i] = i == most ? rest : solution[i < most ? i : i - 1];
        return true;
    }

    // Solves for the given entries by Cholesky. The axes have rank below d, so a dependent entry stays at 0.
    private static double[] SolveSystem(int[] entries, double[] right, double[] curvature)
    {
        int d = right.Length;
        int m = entries.Length;
        var factor = new double[m * m];
        var solution = new double[m];
        for (int i = 0; i < m; i++)
        {
            double value = right[entries[i]];
            for (int j = 0; j <= i; j++)
            {
                double sum = curvature[entries[i] * d + entries[j]];
                for (int k = 0; k < j; k++) sum -= factor[i * m + k] * factor[j * m + k];
                double pivot = factor[j * m + j];
                factor[i * m + j] = i > j ? (pivot > 0.0 ? sum / pivot : 0.0)
                    : sum > 1e-12 * curvature[entries[i] * d + entries[i]] ? Math.Sqrt(sum) : 0.0;
            }

            for (int k = 0; k < i; k++) value -= factor[i * m + k] * solution[k];
            solution[i] = factor[i * m + i] > 0.0 ? value / factor[i * m + i] : 0.0;
        }

        for (int i = m - 1; i >= 0; i--)
        {
            double value = solution[i];
            for (int k = i + 1; k < m; k++) value -= factor[k * m + i] * solution[k];
            solution[i] = factor[i * m + i] > 0.0 ? value / factor[i * m + i] : 0.0;
        }

        return solution;
    }
}
