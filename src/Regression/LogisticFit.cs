using System.Threading.Tasks;
using AiDotNet.Enums;
using SimdVector = System.Numerics.Vector<double>;

namespace AiDotNet.Regression;

/// <summary>The solution of <see cref="LogisticFit.Fit"/>, on the caller's feature scale.</summary>
internal sealed class LogisticFitResult
{
    internal LogisticFitResult(
        double[] coefficients, double[] intercepts, LogisticSolverType solver, LogisticSearch search)
    {
        Coefficients = coefficients;
        Intercepts = intercepts;
        Solver = solver;
        Search = search;
    }

    /// <summary>Row-major [outputs, features]: one output for two classes, one per class for more.</summary>
    internal double[] Coefficients { get; }

    /// <summary>One intercept per output; zero when the model has none.</summary>
    internal double[] Intercepts { get; }

    /// <summary>The solver that ran; never <see cref="LogisticSolverType.Auto"/>.</summary>
    internal LogisticSolverType Solver { get; }

    internal LogisticSearch Search { get; }
}

/// <summary>How a search went. What a solver of the caller's does not report is null.</summary>
internal sealed class LogisticSearch
{
    internal int? Iterations { get; set; }

    /// <summary>Whether the optimality conditions hold within the tolerance, which is always checked, never assumed.</summary>
    internal bool Converged { get; set; }

    internal SolverStopReason? StopReason { get; set; }

    internal string? StopMessage { get; set; }

    /// <summary>The objective, penalties included, at the start and after every iteration.</summary>
    internal double[]? History { get; set; }
}

/// <summary>What a solver of the caller's returned.</summary>
internal sealed class LogisticCustomSolution
{
    internal double[] Parameters { get; set; } = Array.Empty<double>();

    internal int? Iterations { get; set; }

    internal bool? Converged { get; set; }

    internal SolverStopReason? StopReason { get; set; }

    internal string? StopMessage { get; set; }

    internal double[]? History { get; set; }
}

/// <summary>What <see cref="LogisticFit.Fit"/> minimizes and how.</summary>
internal sealed class LogisticFitSettings
{
    /// <summary>The penalty strength; zero for none.</summary>
    internal double Alpha { get; set; } = 1.0;

    /// <summary>The share of the penalty that is L1.</summary>
    internal double L1Ratio { get; set; }

    /// <summary>Multiplies the penalty of each feature; null for one everywhere.</summary>
    internal double[]? PenaltyFactors { get; set; }

    /// <summary>The smallest coefficient allowed per feature; null for no bound.</summary>
    internal double[]? LowerBounds { get; set; }

    /// <summary>The largest coefficient allowed per feature; null for no bound.</summary>
    internal double[]? UpperBounds { get; set; }

    internal bool Intercept { get; set; } = true;

    /// <summary>The largest optimality violation accepted, on the scaled columns.</summary>
    internal double Tolerance { get; set; } = 1e-4;

    internal int MaxIterations { get; set; } = 100;

    internal LogisticSolverType Solver { get; set; } = LogisticSolverType.Auto;

    /// <summary>The solver of <see cref="LogisticSolverType.Custom"/>.</summary>
    internal LogisticFit.CustomMinimizer? CustomSolver { get; set; }

    /// <summary>Whether <see cref="CustomSolver"/> handles an L1 penalty.</summary>
    internal bool CustomHandlesL1 { get; set; }

    /// <summary>Whether <see cref="CustomSolver"/> handles bounds.</summary>
    internal bool CustomHandlesBounds { get; set; }

    /// <summary>
    /// Gets the number of every iteration, from zero, and its objective; returning false stops the search. Null for none.
    /// </summary>
    internal Func<int, double, bool>? OnIteration { get; set; }

    /// <summary>Creates the sampler if the stochastic solver needs a first pass.</summary>
    internal Func<Random>? StartSampling { get; set; }
}

/// <summary>
/// Fits binary and multinomial logistic regression with an L2, L1 or elastic net penalty. It minimizes
/// <code>
/// ( sum_i w_i * logloss(y_i, x_i) + alpha * l1Ratio * |b|_1 + alpha * (1 - l1Ratio) / 2 * |b|_2^2 ) / sum_i w_i
/// </code>
/// which is scikit-learn's objective; the intercept is not penalized.
/// </summary>
/// <remarks>
/// <para>
/// The search runs on centred and scaled columns, with the penalty of each coefficient divided by the scale it was
/// given, so the minimum is the one on the caller's data while features of very different size stay well conditioned.
/// </para>
/// <para>
/// Small problems take Newton steps from a Cholesky factorization, large smooth ones L-BFGS. With an L1 term each
/// Newton model is minimized by coordinate descent over the features that are in use or violate their optimality
/// condition, which leaves unused coefficients at exactly zero.
/// </para>
/// </remarks>
internal sealed class LogisticFit
{
    /// <summary>
    /// Minimizes a smooth function plus an L1 penalty per variable, within bounds, from a starting point. The penalties
    /// and the bounds are null when the problem has none, and the callback is when nobody watches the iterations.
    /// </summary>
    internal delegate LogisticCustomSolution CustomMinimizer(
        double[] start, Func<double[], (double Value, double[] Gradient)> objective, double[]? l1, double[]? lower, double[]? upper,
        Func<int, double, bool>? onIteration);

    private const int BlockRows = 2048;
    private const int MostBlocks = 16;
    private const int ParallelValues = 65536;
    private const int MostHalvings = 40;
    private const int MostSweeps = 1000;
    private const int FirstWorkingSet = 64;

    private Func<int, double, bool>? _onIteration;
    private bool _stopped;
    private int _reported;
    private readonly double[] _x;
    private readonly int[] _classOfRow;
    private readonly double[]? _weights;
    private readonly int _rows;
    private readonly int _features;
    private readonly int _outputs;
    private readonly int _stride;
    private readonly bool _intercept;
    private readonly double _weightSum;
    private readonly double[] _l1;
    private readonly double[] _l2;
    private readonly double[] _lower;
    private readonly double[] _upper;
    private readonly double[] _probabilities;
    private readonly int _blocks;
    private readonly int _rowsPerBlock;
    private readonly bool _parallel;

    private LogisticFit(
        double[] x, int[] classOfRow, double[]? weights, int rows, int features, int outputs, bool intercept,
        double[] l1, double[] l2, double[] lower, double[] upper)
    {
        _x = x;
        _lower = lower;
        _upper = upper;
        _classOfRow = classOfRow;
        _weights = weights;
        _rows = rows;
        _features = features;
        _outputs = outputs;
        _intercept = intercept;
        _stride = features + (intercept ? 1 : 0);
        _l1 = l1;
        _l2 = l2;
        _weightSum = weights is null ? rows : weights.Sum();
        _probabilities = new double[rows * outputs];

        // The number of blocks depends on the data only, so the sums do not depend on the number of threads.
        _blocks = Math.Max(1, Math.Min(MostBlocks, (int)Math.Min(
            rows, Math.Max((rows + BlockRows - 1) / BlockRows, (long)rows * features * outputs / ParallelValues))));
        _rowsPerBlock = (rows + _blocks - 1) / _blocks;
        _parallel = _blocks > 1;
    }

    /// <summary>Fits the model.</summary>
    /// <param name="x">The features, row-major [rows, features]. Not modified.</param>
    /// <param name="rows">The number of rows.</param>
    /// <param name="features">The number of features.</param>
    /// <param name="classOfRow">The class index of every row.</param>
    /// <param name="classes">The number of classes, at least two.</param>
    /// <param name="weights">A non-negative weight per row, or null when all are one.</param>
    /// <param name="settings">The objective and the solver.</param>
    internal static LogisticFitResult Fit(
        double[] x, int rows, int features, int[] classOfRow, int classes, double[]? weights, LogisticFitSettings settings)
    {
        bool intercept = settings.Intercept;
        double tolerance = settings.Tolerance;
        int outputs = classes == 2 ? 1 : classes;
        // Zero weights must not influence the centre, spread, or the stopping
        // test in scaled coordinates. Compact before choosing a solver so even
        // stochastic passes see exactly the rows of the weighted objective.
        if (weights is not null && Array.IndexOf(weights, 0.0) >= 0)
        {
            int[] kept = Enumerable.Range(0, rows).Where(i => weights[i] > 0.0).ToArray();
            var active = new double[kept.Length * features];
            for (int i = 0; i < kept.Length; i++)
                Array.Copy(x, kept[i] * features, active, i * features, features);
            x = active;
            rows = kept.Length;
            classOfRow = Array.ConvertAll(kept, i => classOfRow[i]);
            weights = Array.ConvertAll(kept, i => weights[i]);
        }
        double weightSum = weights is null ? rows : weights.Sum();
        if (!(weightSum > 0.0)) throw new ArgumentException("The sample weights must not all be zero.", nameof(weights));
        var (scaled, centre, scale) = ScaleColumns(x, rows, features, intercept);
        var l1 = new double[features];
        var l2 = new double[features];
        var lower = Enumerable.Repeat(double.NegativeInfinity, features + 1).ToArray();
        var upper = Enumerable.Repeat(double.PositiveInfinity, features + 1).ToArray();
        for (int j = 0; j < features; j++)
        {
            double strength = settings.Alpha * (settings.PenaltyFactors is { } factors ? factors[j] : 1.0) / weightSum;
            l1[j] = strength * settings.L1Ratio / scale[j];
            l2[j] = strength * (1.0 - settings.L1Ratio) / scale[j] / scale[j];
            if (double.IsNaN(l1[j]) || double.IsInfinity(l1[j]) || double.IsNaN(l2[j]) || double.IsInfinity(l2[j]))
                throw new ArgumentException(
                    $"The scaled penalty for feature {j} is not finite. Rescale the feature or reduce its penalty.", nameof(settings));
            if (settings.LowerBounds is { } lowest) lower[j] = lowest[j] * scale[j];
            if (settings.UpperBounds is { } highest) upper[j] = highest[j] * scale[j];
        }

        var fit = new LogisticFit(scaled, classOfRow, weights, rows, features, outputs, intercept, l1, l2, lower, upper)
        {
            _onIteration = settings.OnIteration,
        };
        int dimensions = outputs * fit._stride;
        bool hasL1 = l1.Any(v => v > 0.0);
        bool hasBounds = settings.LowerBounds is not null || settings.UpperBounds is not null;
        var chosen = fit.Choose(settings, hasL1, hasBounds);
        var theta = new double[dimensions];
        for (int u = 0; u < dimensions; u++) theta[u] = fit.IntoBounds(0.0, u % fit._stride);
        var search = new LogisticSearch { Iterations = 0, Converged = true, StopReason = SolverStopReason.Converged };
        if (dimensions > 0)
        {
            search = chosen switch
            {
                LogisticSolverType.Lbfgs => fit.QuasiNewton(theta, tolerance, settings.MaxIterations),
                LogisticSolverType.NewtonCholesky => fit.Newton(theta, byCoordinate: false, tolerance, settings.MaxIterations),
                LogisticSolverType.CoordinateDescent => fit.Newton(theta, byCoordinate: true, tolerance, settings.MaxIterations),
                LogisticSolverType.Sag or LogisticSolverType.Saga => fit.AverageGradient(
                    theta, chosen == LogisticSolverType.Saga, tolerance, settings.MaxIterations,
                    settings.StartSampling ?? throw new ArgumentException("A stochastic solver needs a random generator.", nameof(settings))),
                LogisticSolverType.Custom => fit.RunCustom(
                    theta, hasL1, hasBounds, tolerance,
                    settings.CustomSolver ?? throw new ArgumentException("No custom solver was given.", nameof(settings))),
                _ => throw new ArgumentOutOfRangeException(nameof(settings), chosen, "Unknown solver."),
            };
        }

        var coefficients = new double[outputs * features];
        var intercepts = new double[outputs];
        for (int c = 0; c < outputs; c++)
        {
            double shift = 0.0;
            for (int j = 0; j < features; j++)
            {
                double value = theta[c * fit._stride + j] / scale[j];
                coefficients[c * features + j] = value;
                shift += value * centre[j];
            }

            intercepts[c] = intercept ? theta[c * fit._stride + features] - shift : 0.0;
        }

        // Moving every class's coefficient of a feature by the same amount changes nothing unless a penalty or a bound
        // holds it. Such coefficients, and the intercepts, are reported with mean zero over the classes.
        if (outputs > 1)
        {
            if (intercept) Centre(intercepts, 0, 1);
            for (int j = 0; j < features; j++)
            {
                bool held = l1[j] > 0.0 || l2[j] > 0.0 || !double.IsInfinity(lower[j]) || !double.IsInfinity(upper[j]);
                if (!held) Centre(coefficients, j, features);
            }
        }

        return new LogisticFitResult(coefficients, intercepts, chosen, search);
    }

    private static void Centre(double[] values, int first, int step)
    {
        double sum = 0.0;
        int count = 0;
        for (int u = first; u < values.Length; u += step, count++) sum += values[u];
        for (int u = first; u < values.Length; u += step) values[u] -= sum / count;
    }

    // Columns divided by their spread, after centring when the model has an intercept to absorb the shift. A
    // constant column becomes exactly zero under centring.
    private static (double[] Scaled, double[] Centre, double[] Scale) ScaleColumns(
        double[] x, int rows, int features, bool centreColumns)
    {
        int blocks = Math.Max(1, Math.Min(MostBlocks, (int)Math.Min(rows, (long)rows * features / ParallelValues)));
        int rowsPerBlock = (rows + blocks - 1) / blocks;
        var sums = new double[blocks][];
        Parallel.For(0, blocks, b =>
        {
            // The row minus the first row: exactly zero throughout for a constant column, whatever its value.
            var sum = new double[features];
            int end = Math.Min(rows, (b + 1) * rowsPerBlock);
            for (int i = b * rowsPerBlock; i < end; i++) AddDifference(sum, x, i * features, features);
            sums[b] = sum;
        });

        var mean = new double[features];
        foreach (var sum in sums) AddScaled(mean, 0, sum, 0, 1.0 / rows, features);
        for (int j = 0; j < features; j++)
        {
            if (double.IsNaN(mean[j]) || double.IsInfinity(mean[j])) RequireFinite(x, features);
        }

        var centre = new double[features];
        for (int j = 0; j < features && centreColumns && rows > 0; j++) centre[j] = x[j] + mean[j];

        var scaled = new double[x.Length];
        Parallel.For(0, blocks, b =>
        {
            var squares = new double[features];
            int end = Math.Min(rows, (b + 1) * rowsPerBlock);
            for (int i = b * rowsPerBlock; i < end; i++) CentreRow(scaled, squares, x, i * features, centre, features);
            sums[b] = squares;
        });

        var scale = new double[features];
        foreach (var squares in sums) AddScaled(scale, 0, squares, 0, 1.0 / rows, features);
        var inverse = new double[features];
        for (int j = 0; j < features; j++)
        {
            scale[j] = Math.Sqrt(scale[j]);
            if (!(scale[j] > 0.0)) scale[j] = 1.0;
            inverse[j] = 1.0 / scale[j];
        }

        Parallel.For(0, blocks, b =>
        {
            int end = Math.Min(rows, (b + 1) * rowsPerBlock);
            for (int i = b * rowsPerBlock; i < end; i++) MultiplyRow(scaled, i * features, inverse, features);
        });

        // What was applied is the inverse, so the way back uses exactly that.
        for (int j = 0; j < features; j++) scale[j] = 1.0 / inverse[j];
        return (scaled, centre, scale);
    }

    private static void RequireFinite(double[] x, int features)
    {
        for (int u = 0; u < x.Length; u++)
        {
            if (double.IsNaN(x[u]) || double.IsInfinity(x[u]))
            {
                throw new ArgumentException(
                    $"Feature {u % features} of row {u / features} is {x[u]}; the features must be finite.", nameof(x));
            }
        }

        throw new ArgumentException("The features are too large to fit.", nameof(x));
    }

    private static void AddDifference(double[] sum, double[] x, int offset, int length)
    {
        int width = SimdVector.Count;
        int j = 0;
        for (; j <= length - width; j += width)
        {
            (new SimdVector(sum, j) + (new SimdVector(x, offset + j) - new SimdVector(x, j))).CopyTo(sum, j);
        }

        for (; j < length; j++) sum[j] += x[offset + j] - x[j];
    }

    private static void CentreRow(double[] scaled, double[] squares, double[] x, int offset, double[] centre, int length)
    {
        int width = SimdVector.Count;
        int j = 0;
        for (; j <= length - width; j += width)
        {
            var d = new SimdVector(x, offset + j) - new SimdVector(centre, j);
            d.CopyTo(scaled, offset + j);
            (new SimdVector(squares, j) + d * d).CopyTo(squares, j);
        }

        for (; j < length; j++)
        {
            double d = x[offset + j] - centre[j];
            scaled[offset + j] = d;
            squares[j] += d * d;
        }
    }

    private static void MultiplyRow(double[] scaled, int offset, double[] factors, int length)
    {
        int width = SimdVector.Count;
        int j = 0;
        for (; j <= length - width; j += width)
        {
            (new SimdVector(scaled, offset + j) * new SimdVector(factors, j)).CopyTo(scaled, offset + j);
        }

        for (; j < length; j++) scaled[offset + j] *= factors[j];
    }

    private LogisticSolverType Choose(LogisticFitSettings settings, bool hasL1, bool hasBounds)
    {
        var requested = settings.Solver;
        if (requested == LogisticSolverType.Auto)
        {
            if (hasL1) return LogisticSolverType.CoordinateDescent;
            if (PrefersQuasiNewton()) return LogisticSolverType.Lbfgs;
            return hasBounds ? LogisticSolverType.CoordinateDescent : LogisticSolverType.NewtonCholesky;
        }

        bool everything = requested is LogisticSolverType.CoordinateDescent or LogisticSolverType.Saga;
        bool custom = requested == LogisticSolverType.Custom;
        string hint = custom ? $", let your solver implement {nameof(IConstrainedFunctionOptimizer<double>)} and declare it," : "";
        if (hasL1 && !everything && !(custom && settings.CustomHandlesL1))
        {
            throw new NotSupportedException(
                $"The {requested} solver cannot minimize an L1 penalty. Use CoordinateDescent or Saga{hint} or set L1Ratio to 0.");
        }

        if (hasBounds && !everything && requested != LogisticSolverType.Lbfgs && !(custom && settings.CustomHandlesBounds))
        {
            throw new NotSupportedException(
                $"The {requested} solver cannot keep coefficients within bounds. Use Lbfgs, CoordinateDescent or Saga{hint} " +
                "or remove LowerBounds and UpperBounds.");
        }

        return requested;
    }

    // The nearest value a coefficient may take. One within rounding of a bound is put on it.
    private double IntoBounds(double value, int feature)
    {
        double low = _lower[feature], high = _upper[feature];
        // An infinite bound makes the right side undefined and the comparison false.
        if (value <= low + 1e-14 * Math.Abs(low)) return low;
        if (value >= high - 1e-14 * Math.Abs(high)) return high;
        return value;
    }

    private LogisticSearch QuasiNewton(double[] theta, double tolerance, int maxIterations)
    {
        int size = theta.Length;
        double[] lower = Enumerable.Range(0, size).Select(u => _lower[u % _stride]).ToArray();
        double[] upper = Enumerable.Range(0, size).Select(u => _upper[u % _stride]).ToArray();
        double first = Evaluate(theta, null);
        var history = new List<double> { first };

        // A narrow interval can cap a projected step below tolerance while the
        // gradient still points strongly into the interval. Use the same active-bound
        // test here and in the final report. Both parameter and objective scales are one.
        new Helpers.BoundedLbfgsMinimizer(size).Minimize(
            (point, gradient) => Evaluate(point, gradient),
            theta, lower, upper, Enumerable.Repeat(1.0, size).ToArray(), maxIterations, 0.0,
            onIteration: objective => Record(history, objective),
            meetsTolerance: (point, gradient) => LargestViolation(point, gradient) <= tolerance);
        return Finish(history, MeetsTolerance(theta, tolerance), maxIterations);
    }

    // Adds the objective of an iteration to the history. False when the caller asks to stop.
    private bool Record(List<double> history, double objective)
    {
        history.Add(objective);
        return Report(history.Count - 2, objective);
    }

    // Shows an iteration to the callback. False when it asks to stop.
    private bool Report(int iteration, double objective)
    {
        if (_onIteration is null) return true;
        bool canceled = BuildCancellation.Token.IsCancellationRequested;
        if (!_stopped)
        {
            _reported++;
            _stopped = !_onIteration(iteration, objective);
            if (_stopped) return false;
        }

        // The callback does not watch the token, or the solver goes on although it was told to stop.
        if (canceled) BuildCancellation.ThrowIfRequested();
        return !_stopped;
    }

    // Ends a canceled fit. One whose iterations are watched completes the current iteration instead: the callback then
    // stops it, and the result of that iteration is kept. Before the first iteration there is nothing to keep.
    private void EndIfCanceled()
    {
        if (_onIteration is null || _reported == 0) BuildCancellation.ThrowIfRequested();
    }

    // The history holds the start and one value per iteration.
    private LogisticSearch Finish(List<double> history, bool converged, int maxIterations)
    {
        int iterations = history.Count - 1;
        return new LogisticSearch
        {
            Iterations = iterations,
            Converged = converged,
            StopReason = _stopped ? SolverStopReason.StoppedByCallback
                : converged ? SolverStopReason.Converged
                : iterations >= maxIterations ? SolverStopReason.IterationLimit
                : SolverStopReason.NoProgress,
            History = history.ToArray(),
        };
    }

    private LogisticSearch RunCustom(
        double[] theta, bool hasL1, bool hasBounds, double tolerance, CustomMinimizer solver)
    {
        double[] PerVariable(double[] perFeature)
            => Enumerable.Range(0, theta.Length).Select(u => u % _stride < perFeature.Length ? perFeature[u % _stride] : 0.0).ToArray();

        var solution = solver((double[])theta.Clone(), point =>
        {
            var gradient = new double[point.Length];
            return (Evaluate(point, gradient), gradient);
        }, hasL1 ? PerVariable(_l1) : null, hasBounds ? PerVariable(_lower) : null, hasBounds ? PerVariable(_upper) : null,
            _onIteration is null ? null : Report);
        if (solution.Parameters.Length != theta.Length)
        {
            throw new InvalidOperationException(
                $"The solver returned {solution.Parameters.Length} values for a problem of {theta.Length}.");
        }

        for (int u = 0; u < theta.Length; u++) theta[u] = IntoBounds(solution.Parameters[u], u % _stride);
        return new LogisticSearch
        {
            Iterations = solution.Iterations,
            Converged = MeetsTolerance(theta, tolerance) && solution.Converged != false,
            StopReason = solution.StopReason,
            StopMessage = solution.StopMessage,
            History = solution.History,
        };
    }

    private bool MeetsTolerance(double[] theta, double tolerance) => MeetsTolerance(theta, tolerance, out _);

    private bool MeetsTolerance(double[] theta, double tolerance, out double value)
    {
        var gradient = new double[theta.Length];
        value = Evaluate(theta, gradient) + L1Value(theta);
        // An infinite or undefined violation is not within the tolerance.
        return LargestViolation(theta, gradient) <= tolerance;
    }

    // Stochastic average gradient (Schmidt, Le Roux and Bach) and SAGA (Defazio, Bach and Lacoste-Julien). One
    // iteration is a pass of n random rows, after which the full gradient decides whether to stop.
    private LogisticSearch AverageGradient(
        double[] theta, bool saga, double tolerance, int maxPasses, Func<Random> startSampling)
    {
        int k = _outputs;
        double curvatureBound = k == 1 ? 0.25 : 0.5;
        double steepest = 0.0;
        for (int i = 0; i < _rows; i++)
        {
            double squares = Dot(_x, i * _features, _x, i * _features, _features) + (_intercept ? 1.0 : 0.0);
            steepest = Math.Max(steepest, RowShare(i) * squares * curvatureBound);
        }

        if (!saga && _features > 0) steepest += _l2.Max();
        bool converged = MeetsTolerance(theta, tolerance, out double value);
        var history = new List<double> { value };
        double length = saga ? 1.0 / (3.0 * steepest) : 1.0 / steepest;

        var memory = new double[_rows * k];
        var average = new double[theta.Length];
        var residuals = new double[k];
        Random? random = null;
        for (int pass = 0; pass < maxPasses && !converged && !_stopped && steepest > 0.0; pass++)
        {
            EndIfCanceled();
            random ??= startSampling();
            for (int draw = 0; draw < _rows; draw++)
            {
                int i = random.Next(_rows);
                RowResiduals(theta, i, residuals);
                for (int c = 0; c < k; c++)
                {
                    double change = residuals[c] - memory[i * k + c];
                    memory[i * k + c] = residuals[c];
                    int start = c * _stride;
                    if (saga)
                    {
                        AddScaled(theta, start, average, start, -length, _stride);
                        AddScaled(theta, start, _x, i * _features, -length * change, _features);
                        if (_intercept) theta[start + _features] -= length * change;
                        for (int j = 0; j < _features; j++) theta[start + j] = Shrink(theta[start + j], j, length);
                    }

                    AddScaled(average, start, _x, i * _features, change / _rows, _features);
                    if (_intercept) average[start + _features] += change / _rows;
                    if (saga) continue;
                    for (int j = 0; j < _features; j++) theta[start + j] *= 1.0 - length * _l2[j];
                    AddScaled(theta, start, average, start, -length, _stride);
                }
            }

            converged = MeetsTolerance(theta, tolerance, out value);
            Record(history, value);
        }

        return Finish(history, converged, maxPasses);
    }

    // The weight of a row when the objective is written as a mean over the rows.
    private double RowShare(int row) => _weights is null ? 1.0 : _weights[row] * _rows / _weightSum;

    private void RowResiduals(double[] theta, int row, double[] residuals)
    {
        double share = RowShare(row);
        double largest = double.NegativeInfinity;
        for (int c = 0; c < _outputs; c++)
        {
            residuals[c] = Dot(_x, row * _features, theta, c * _stride, _features);
            if (_intercept) residuals[c] += theta[c * _stride + _features];
            largest = Math.Max(largest, residuals[c]);
        }

        if (_outputs == 1)
        {
            residuals[0] = share * (1.0 / (1.0 + Math.Exp(-residuals[0])) - _classOfRow[row]);
            return;
        }

        double total = 0.0;
        for (int c = 0; c < _outputs; c++) total += residuals[c] = Math.Exp(residuals[c] - largest);
        for (int c = 0; c < _outputs; c++)
        {
            residuals[c] = share * (residuals[c] / total - (c == _classOfRow[row] ? 1.0 : 0.0));
        }
    }

    // The minimum of the penalty of one coefficient plus the squared distance to a value, within the bounds.
    private double Shrink(double value, int feature, double length)
    {
        double threshold = length * _l1[feature];
        double shrunk = value > threshold ? value - threshold : value < -threshold ? value + threshold : 0.0;
        return IntoBounds(shrunk / (1.0 + length * _l2[feature]), feature);
    }

    // Compares the multiply-adds of a typical Newton fit with those of a typical L-BFGS fit.
    private bool PrefersQuasiNewton()
    {
        double size = (double)_outputs * _stride;
        double newton = 8.0 * (_rows * size * size / 4.0 + size * size * size / 6.0);
        double quasiNewton = 250.0 * _rows * size;
        return newton > quasiNewton;
    }

    private void ForBlocks(Action<int, int, int> body)
    {
        if (!_parallel)
        {
            body(0, 0, _rows);
            return;
        }

        Parallel.For(0, _blocks, b => body(b, Math.Min(_rows, b * _rowsPerBlock), Math.Min(_rows, (b + 1) * _rowsPerBlock)));
    }

    // The objective without its L1 term, and its gradient. The class probabilities of every row are kept for the
    // curvature.
    private double Evaluate(double[] theta, double[]? gradient)
    {
        EndIfCanceled();
        int size = theta.Length;
        var losses = new double[_blocks];
        var partials = new double[_blocks][];
        ForBlocks((block, start, end) =>
        {
            double[] sums = gradient is null ? Array.Empty<double>() : new double[size];
            losses[block] = _outputs == 1
                ? BinaryRows(theta, sums, start, end)
                : MultinomialRows(theta, sums, start, end);
            partials[block] = sums;
        });

        double value = 0.0;
        foreach (double loss in losses) value += loss;
        value /= _weightSum;
        if (gradient is not null)
        {
            Array.Clear(gradient, 0, size);
            foreach (var sums in partials)
            {
                for (int u = 0; u < size; u++) gradient[u] += sums[u];
            }

            for (int u = 0; u < size; u++) gradient[u] /= _weightSum;
        }

        for (int c = 0; c < _outputs; c++)
        {
            for (int j = 0; j < _features; j++)
            {
                double b = theta[c * _stride + j];
                value += 0.5 * _l2[j] * b * b;
                if (gradient is not null) gradient[c * _stride + j] += _l2[j] * b;
            }
        }

        return value;
    }

    private double BinaryRows(double[] theta, double[] sums, int start, int end)
    {
        double loss = 0.0;
        double offsetTerm = _intercept ? theta[_features] : 0.0;
        for (int i = start; i < end; i++)
        {
            double weight = _weights is null ? 1.0 : _weights[i];
            double margin = offsetTerm + Dot(_x, i * _features, theta, 0, _features);
            double target = _classOfRow[i];
            // One exponential serves both terms: with e = exp(-|m|), log(1 + exp(m)) = max(m, 0) + log(1 + e).
            double e = Math.Exp(-Math.Abs(margin));
            double probability = (margin >= 0.0 ? 1.0 : e) / (1.0 + e);
            _probabilities[i] = probability;
            if (weight == 0.0) continue;
            loss += weight * ((margin > 0.0 ? margin : 0.0) - target * margin + Log1P(e));
            if (sums.Length == 0) continue;

            // For the first class 1 - p loses digits once p is near one; e / (1 + e) does not.
            double residual = target == 0.0 ? probability : -((margin >= 0.0 ? e : 1.0) / (1.0 + e));
            residual *= weight;
            AddScaled(sums, 0, _x, i * _features, residual, _features);
            if (_intercept) sums[_features] += residual;
        }

        return loss;
    }

    private double MultinomialRows(double[] theta, double[] sums, int start, int end)
    {
        double loss = 0.0;
        int k = _outputs;
        var margins = new double[k];
        for (int i = start; i < end; i++)
        {
            double weight = _weights is null ? 1.0 : _weights[i];
            double largest = double.NegativeInfinity;
            for (int c = 0; c < k; c++)
            {
                double margin = Dot(_x, i * _features, theta, c * _stride, _features);
                if (_intercept) margin += theta[c * _stride + _features];
                margins[c] = margin;
                if (margin > largest) largest = margin;
            }

            double total = 0.0;
            for (int c = 0; c < k; c++)
            {
                double e = Math.Exp(margins[c] - largest);
                _probabilities[i * k + c] = e;
                total += e;
            }

            int target = _classOfRow[i];
            for (int c = 0; c < k; c++) _probabilities[i * k + c] /= total;
            if (weight == 0.0) continue;
            loss += weight * (largest - margins[target] + Math.Log(total));
            if (sums.Length == 0) continue;
            for (int c = 0; c < k; c++)
            {
                double residual = _probabilities[i * k + c];
                if (c == target)
                {
                    // p - 1 as minus the sum of the other probabilities, which keeps its digits when p is near one.
                    residual = 0.0;
                    for (int d = 0; d < k; d++)
                    {
                        if (d != c) residual -= _probabilities[i * k + d];
                    }
                }

                residual *= weight;
                AddScaled(sums, c * _stride, _x, i * _features, residual, _features);
                if (_intercept) sums[c * _stride + _features] += residual;
            }
        }

        return loss;
    }

    // log(1 + e) for 0 <= e <= 1 without losing the digits of a small e.
    private static double Log1P(double e)
    {
        if (e > 1e-4) return Math.Log(1.0 + e);
        return e * (1.0 - e * (0.5 - e / 3.0));
    }

    // How far one coordinate is from its optimality condition.
    private double Violation(double[] theta, double[] gradient, int output, int feature)
    {
        int u = output * _stride + feature;
        double value = theta[u];
        double l1 = feature < _features ? _l1[feature] : 0.0;

        // How fast the objective falls when the coefficient grows, and when it shrinks.
        double up = value < _upper[feature] ? -gradient[u] - (value >= 0.0 ? l1 : -l1) : 0.0;
        double down = value > _lower[feature] ? gradient[u] - (value <= 0.0 ? l1 : -l1) : 0.0;
        if (double.IsNaN(gradient[u])) return double.PositiveInfinity;
        return Math.Max(0.0, Math.Max(up, down));
    }

    private double LargestViolation(double[] theta, double[] gradient)
    {
        double largest = 0.0;
        for (int c = 0; c < _outputs; c++)
        {
            for (int j = 0; j < _stride; j++)
            {
                double violation = Violation(theta, gradient, c, j);
                if (!(violation <= largest)) largest = violation;
            }
        }

        return largest;
    }

    private double L1Value(double[] theta)
    {
        double value = 0.0;
        for (int c = 0; c < _outputs; c++)
        {
            for (int j = 0; j < _features; j++) value += _l1[j] * Math.Abs(theta[c * _stride + j]);
        }

        return value;
    }

    private LogisticSearch Newton(
        double[] theta, bool byCoordinate, double tolerance, int maxIterations)
    {
        int size = theta.Length;
        var gradient = new double[size];
        var trial = new double[size];
        double value = Evaluate(theta, gradient) + L1Value(theta);
        var history = new List<double> { value };
        int[] every = Enumerable.Range(0, _stride).ToArray();
        for (int iteration = 0; iteration < maxIterations; iteration++)
        {
            double violation = LargestViolation(theta, gradient);
            if (violation <= tolerance) return Finish(history, true, maxIterations);

            int[] used = byCoordinate ? WorkingSet(theta, gradient) : every;
            int m = used.Length;
            double[] curvature = Curvature(used);
            var step = byCoordinate
                ? CoordinateDescentStep(curvature, used, theta, gradient, Math.Max(0.1 * tolerance, Math.Min(0.1, violation) * violation))
                : CholeskyStep(curvature, used, gradient);

            double slope = 0.0;
            for (int c = 0; c < _outputs; c++)
            {
                for (int a = 0; a < m; a++)
                {
                    int u = c * _stride + used[a];
                    double d = step[c * m + a];
                    slope += gradient[u] * d;
                    if (used[a] < _features) slope += _l1[used[a]] * (Math.Abs(theta[u] + d) - Math.Abs(theta[u]));
                }
            }

            // Near the minimum the decrease drops below the rounding of the objective, which must not stop a
            // step that still lowers the gradient.
            double slack = 1e-14 * Math.Max(1.0, Math.Abs(value));
            bool accepted = false;
            double length = 1.0;
            for (int halving = 0; halving < MostHalvings && slope < 0.0; halving++, length *= 0.5)
            {
                Array.Copy(theta, trial, size);
                for (int c = 0; c < _outputs; c++)
                {
                    for (int a = 0; a < m; a++)
                    {
                        int u = c * _stride + used[a];
                        trial[u] = IntoBounds(trial[u] + length * step[c * m + a], used[a]);
                    }
                }

                double candidate = Evaluate(trial, null) + L1Value(trial);
                if (candidate <= value + 1e-4 * length * slope + slack)
                {
                    accepted = true;
                    break;
                }
            }

            if (!accepted) return Finish(history, false, maxIterations);
            Array.Copy(trial, theta, size);
            value = Evaluate(theta, gradient) + L1Value(theta);
            bool goOn = Record(history, value);
            if (double.IsNaN(value)) return Finish(history, false, maxIterations);
            if (!goOn) break;
        }

        return Finish(history, LargestViolation(theta, gradient) <= tolerance, maxIterations);
    }

    // The features in use, plus those that violate their condition most; the set at most doubles per step.
    private int[] WorkingSet(double[] theta, double[] gradient)
    {
        var used = new List<int>();
        var violators = new List<(double Violation, int Feature)>();
        for (int j = 0; j < _features; j++)
        {
            bool nonZero = false;
            double worst = 0.0;
            for (int c = 0; c < _outputs; c++)
            {
                nonZero |= theta[c * _stride + j] != 0.0;
                worst = Math.Max(worst, Violation(theta, gradient, c, j));
            }

            if (nonZero) used.Add(j);
            else if (worst > 0.0) violators.Add((worst, j));
        }

        int room = Math.Max(FirstWorkingSet, used.Count);
        used.AddRange(violators.OrderByDescending(v => v.Violation).ThenBy(v => v.Feature).Take(room).Select(v => v.Feature));
        used.Sort();
        if (_intercept) used.Add(_features);
        return used.ToArray();
    }

    // The second derivative over the used features, [outputs * m, outputs * m]. The likelihood of the multinomial
    // model does not change when every class's coefficient of a feature moves by the same amount, so where no
    // penalty holds that direction the curvature gets a term along it. The gradient has no such component, which
    // leaves the step exact and keeps the coefficients summing to zero.
    private double[] Curvature(int[] used)
    {
        int m = used.Length;
        int k = _outputs;
        int pairs = k * (k + 1) / 2;
        int area = m * m;
        var partials = new double[_blocks][];
        ForBlocks((block, start, end) =>
        {
            var sums = new double[pairs * area];
            var rows = new double[4 * m];
            var factors = new double[4 * pairs];
            for (int i = start; i < end; i += 4)
            {
                int count = Math.Min(4, end - i);
                Array.Clear(rows, 0, rows.Length);
                Array.Clear(factors, 0, factors.Length);
                for (int r = 0; r < count; r++)
                {
                    int row = i + r;
                    int source = row * _features;
                    for (int a = 0; a < m; a++) rows[r * m + a] = used[a] == _features ? 1.0 : _x[source + used[a]];
                    double weight = _weights is null ? 1.0 : _weights[row];
                    int pair = 0;
                    for (int c = 0; c < k; c++)
                    {
                        double pc = _probabilities[row * k + c];
                        factors[r * pairs + pair++] = weight * pc * (1.0 - pc);
                        for (int d = c + 1; d < k; d++) factors[r * pairs + pair++] = -weight * pc * _probabilities[row * k + d];
                    }
                }

                for (int pair = 0; pair < pairs; pair++)
                {
                    AddOuterProducts(sums, pair * area, rows, m, factors[pair], factors[pairs + pair],
                        factors[2 * pairs + pair], factors[3 * pairs + pair]);
                }
            }

            partials[block] = sums;
        });

        double[] total = partials[0];
        for (int b = 1; b < _blocks; b++) AddScaled(total, 0, partials[b], 0, 1.0, total.Length);

        int size = k * m;
        var h = new double[size * size];
        int index = 0;
        for (int c = 0; c < k; c++)
        {
            for (int d = c; d < k; d++, index++)
            {
                for (int a = 0; a < m; a++)
                {
                    for (int b = 0; b <= a; b++)
                    {
                        double value = total[index * area + a * m + b] / _weightSum;
                        h[(c * m + a) * size + d * m + b] = value;
                        h[(c * m + b) * size + d * m + a] = value;
                        h[(d * m + a) * size + c * m + b] = value;
                        h[(d * m + b) * size + c * m + a] = value;
                    }
                }
            }
        }

        for (int a = 0; a < m; a++)
        {
            bool isFeature = used[a] < _features;
            double diagonal = 0.0;
            for (int c = 0; c < k; c++) diagonal += h[(c * m + a) * size + c * m + a];
            bool penalized = isFeature && (_l2[used[a]] > 0.0 || _l1[used[a]] > 0.0);
            for (int c = 0; c < k; c++)
            {
                int u = c * m + a;
                if (isFeature) h[u * size + u] += _l2[used[a]];
                if (diagonal <= 0.0)
                {
                    // A constant feature, or saturated probabilities: nothing to learn along this coordinate.
                    if (!isFeature || !(_l2[used[a]] > 0.0)) h[u * size + u] += 1.0;
                }
                else if (k > 1 && !penalized)
                {
                    for (int d = 0; d < k; d++) h[u * size + d * m + a] += diagonal / (k * k);
                }
            }
        }

        return h;
    }

    // sums += f0 r0 r0' + f1 r1 r1' + f2 r2 r2' + f3 r3 r3', lower triangle.
    private static void AddOuterProducts(
        double[] sums, int offset, double[] rows, int m, double f0, double f1, double f2, double f3)
    {
        int width = SimdVector.Count;
        for (int a = 0; a < m; a++)
        {
            double v0 = f0 * rows[a], v1 = f1 * rows[m + a], v2 = f2 * rows[2 * m + a], v3 = f3 * rows[3 * m + a];
            int target = offset + a * m;
            int length = a + 1;
            int b = 0;
            if (length >= width)
            {
                var w0 = new SimdVector(v0);
                var w1 = new SimdVector(v1);
                var w2 = new SimdVector(v2);
                var w3 = new SimdVector(v3);
                for (; b <= length - width; b += width)
                {
                    var sum = new SimdVector(sums, target + b)
                        + w0 * new SimdVector(rows, b) + w1 * new SimdVector(rows, m + b)
                        + w2 * new SimdVector(rows, 2 * m + b) + w3 * new SimdVector(rows, 3 * m + b);
                    sum.CopyTo(sums, target + b);
                }
            }

            for (; b < length; b++)
            {
                sums[target + b] += v0 * rows[b] + v1 * rows[m + b] + v2 * rows[2 * m + b] + v3 * rows[3 * m + b];
            }
        }
    }

    // Solves H d = -g. Collinear features without a penalty make H singular; a small ridge then picks one of the
    // equivalent steps.
    private double[] CholeskyStep(double[] h, int[] used, double[] gradient)
    {
        int m = used.Length;
        int size = _outputs * m;
        var right = new double[size];
        double largest = 0.0;
        for (int c = 0; c < _outputs; c++)
        {
            for (int a = 0; a < m; a++)
            {
                right[c * m + a] = -gradient[c * _stride + used[a]];
                largest = Math.Max(largest, h[(c * m + a) * size + c * m + a]);
            }
        }

        // Try the undamped system, then increase the ridge from 1e-10 of the
        // largest diagonal to that diagonal. A zero or non-finite ridge cannot repair a pivot.
        double ridge = 0.0;
        for (int attempt = 0; attempt <= 11; attempt++)
        {
            var factor = (double[])h.Clone();
            for (int u = 0; u < size; u++) factor[u * size + u] += ridge;
            if (Factorize(factor, size, 1e-14))
            {
                SolveFactored(factor, size, right);
                return right;
            }
            ridge = attempt == 0 ? 1e-10 * largest : 10.0 * ridge;
            if (!(ridge > 0.0) || double.IsInfinity(ridge)) break;
        }

        throw new ArithmeticException("The logistic regression Hessian could not be factored. Rescale the features or adjust the penalty.");
    }

    // Cholesky factor in the lower triangle; false when a pivot is not clearly positive.
    private static bool Factorize(double[] a, int n, double relativePivot)
    {
        for (int i = 0; i < n; i++)
        {
            int row = i * n;
            double diagonal = a[row + i];
            for (int j = 0; j < i; j++)
            {
                a[row + j] = (a[row + j] - Dot(a, row, a, j * n, j)) / a[j * n + j];
            }

            double pivot = diagonal - Dot(a, row, a, row, i);
            if (double.IsNaN(pivot) || double.IsInfinity(pivot)) throw new ArithmeticException("The logistic regression fit is not finite.");
            if (!(pivot > relativePivot * diagonal)) return false;
            a[row + i] = Math.Sqrt(pivot);
        }

        return true;
    }

    private static void SolveFactored(double[] factor, int n, double[] b)
    {
        for (int i = 0; i < n; i++) b[i] = (b[i] - Dot(factor, i * n, b, 0, i)) / factor[i * n + i];
        for (int i = n - 1; i >= 0; i--)
        {
            b[i] /= factor[i * n + i];
            AddScaled(b, 0, factor, i * n, -b[i], i);
        }
    }

    // Minimizes g'd + d'Hd/2 + sum l1 |theta + d| one coordinate at a time.
    private double[] CoordinateDescentStep(double[] h, int[] used, double[] theta, double[] gradient, double tolerance)
    {
        int m = used.Length;
        int size = _outputs * m;
        var step = new double[size];
        var slope = new double[size];
        var start = new double[size];
        var penalty = new double[size];
        for (int c = 0; c < _outputs; c++)
        {
            for (int a = 0; a < m; a++)
            {
                int u = c * m + a;
                slope[u] = gradient[c * _stride + used[a]];
                start[u] = theta[c * _stride + used[a]];
                penalty[u] = used[a] < _features ? _l1[used[a]] : 0.0;
            }
        }

        for (int sweep = 0; sweep < MostSweeps; sweep++)
        {
            double largest = 0.0;
            for (int u = 0; u < size; u++)
            {
                double curvature = h[u * size + u];
                if (!(curvature > 0.0)) continue;
                double current = start[u] + step[u];
                double target = curvature * current - slope[u];
                double next = target > penalty[u] ? (target - penalty[u]) / curvature
                    : target < -penalty[u] ? (target + penalty[u]) / curvature
                    : 0.0;
                next = IntoBounds(next, used[u % m]);
                double change = next - current;
                if (change == 0.0) continue;

                // Setting the step from the start keeps a zeroed coefficient at exactly zero after the update.
                step[u] = next - start[u];
                AddScaled(slope, 0, h, u * size, change, size);
                largest = Math.Max(largest, Math.Abs(change) * curvature);
            }

            if (largest <= tolerance) break;
        }

        return step;
    }

    private static double Dot(double[] a, int aStart, double[] b, int bStart, int length)
    {
        int width = SimdVector.Count;
        int i = 0;
        double sum = 0.0;
        if (length >= width)
        {
            var total = SimdVector.Zero;
            for (; i <= length - width; i += width) total += new SimdVector(a, aStart + i) * new SimdVector(b, bStart + i);
            sum = System.Numerics.Vector.Dot(total, SimdVector.One);
        }

        for (; i < length; i++) sum += a[aStart + i] * b[bStart + i];
        return sum;
    }

    private static void AddScaled(double[] target, int targetStart, double[] source, int sourceStart, double factor, int length)
    {
        int width = SimdVector.Count;
        int i = 0;
        if (length >= width)
        {
            var scale = new SimdVector(factor);
            for (; i <= length - width; i += width)
            {
                (new SimdVector(target, targetStart + i) + scale * new SimdVector(source, sourceStart + i))
                    .CopyTo(target, targetStart + i);
            }
        }

        for (; i < length; i++) target[targetStart + i] += factor * source[sourceStart + i];
    }
}
