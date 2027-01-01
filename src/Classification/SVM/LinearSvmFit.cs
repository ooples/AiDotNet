using System.Runtime.CompilerServices;
using AiDotNet.Solvers.QuadraticProgramming;
using AiDotNet.Enums;

namespace AiDotNet.Classification.SVM;

/// <summary>What <see cref="LinearSvmFit.Fit"/> solves and how.</summary>
internal sealed class LinearSvmSettings
{
    /// <summary>True for the hinge loss, false for its square.</summary>
    internal bool Hinge { get; set; }

    /// <summary>The share of the absolute weights in the penalty; the rest goes to half their squares.</summary>
    internal double L1Ratio { get; set; }

    /// <summary>True to train all classes together, false for one machine per class against the rest.</summary>
    internal bool CrammerSinger { get; set; }

    internal double Tolerance { get; set; } = 1e-4;

    /// <summary>The most rounds per machine.</summary>
    internal int MaxRounds { get; set; } = 1000;

    /// <summary>Orders the rows for Crammer and Singer's method; the others need no random numbers.</summary>
    internal Random? Random { get; set; }

    /// <summary>Called after every round with its number and the objective; false stops the fit.</summary>
    internal Func<int, double, bool>? OnRound { get; set; }
}

/// <summary>A fitted linear classifier.</summary>
internal sealed class LinearSvmResult
{
    /// <summary>One row of weights per machine, in the order of the columns.</summary>
    internal double[] Weights { get; set; } = Array.Empty<double>();

    internal int Machines { get; set; }

    internal int Rounds { get; set; }

    internal SolverStopReason StopReason { get; set; }

    internal double[] History { get; set; } = Array.Empty<double>();
}

/// <summary>Trains linear support vector classifiers on the weights themselves, without a kernel.</summary>
/// <remarks>
/// <para>
/// A machine minimizes r |w| + (1 - r) |w|^2 / 2 plus the cost of the rows, with |w| the sum of absolute weights. The squared
/// hinge loss is smooth enough for Newton's method, which ends after a few steps because the objective is piecewise quadratic.
/// The hinge loss is solved as a short series of such problems by the method of multipliers.
/// </para>
/// <para>
/// Every round also gives multipliers for the rows, and with them a lower bound on the best objective. A fit counts as
/// converged when the objective is within the tolerance of that bound, so convergence is proven and not guessed.
/// </para>
/// </remarks>
internal static class LinearSvmFit
{
    // Above this many unknowns the Newton system is solved by conjugate gradients instead of a factorization.
    private const int DirectLimit = 1000;

    // Stop a stalled outer fit independently of the work allowed for each inner Newton solve.
    private const int StalledRoundLimit = 30;
    private const int ConjugateGradientStepLimit = 500;
    private const int SparseCoordinatePassLimit = 1000;

    // The rounded corner of the hinge loss: how steep it gets, and how fast. Steeper corners need fewer multiplier updates
    // but more steps between them.
    private const double SteepnessLimit = 1e3;
    private const double SteepnessGrowth = 3.0;

    // The objective and its bound are sums of many terms, so rounding keeps them this far apart.
    private const double Rounding = 1e-13;

    /// <param name="x">The rows, one after another. The caller appends a column for the intercept.</param>
    /// <param name="columns">Columns of <paramref name="x"/>.</param>
    /// <param name="classOfRow">The class of every row.</param>
    /// <param name="classes">Number of classes, at least two.</param>
    /// <param name="costs">The cost of the loss of every row; rows with cost zero are left out.</param>
    /// <param name="settings">What to solve and how.</param>
    internal static LinearSvmResult Fit(
        double[] x, int columns, int[] classOfRow, int classes, double[] costs, LinearSvmSettings settings)
    {
        int[] used = Enumerable.Range(0, costs.Length).Where(i => costs[i] > 0.0).ToArray();
        if (used.Length < costs.Length)
        {
            var kept = new double[used.Length * columns];
            for (int i = 0; i < used.Length; i++) Array.Copy(x, used[i] * columns, kept, i * columns, columns);
            x = kept;
            classOfRow = Array.ConvertAll(used, i => classOfRow[i]);
            costs = Array.ConvertAll(used, i => costs[i]);
        }

        if (settings.CrammerSinger) return FitTogether(x, columns, classOfRow, classes, costs, settings);

        int machines = classes == 2 ? 1 : classes;
        var result = new LinearSvmResult
        {
            Machines = machines,
            Weights = new double[machines * columns],
            StopReason = SolverStopReason.Converged,
        };
        var history = new List<double>();
        double finished = 0.0;
        for (int m = 0; m < machines; m++)
        {
            BuildCancellation.ThrowIfRequested();
            int positive = classes == 2 ? 1 : m;
            var machine = new Machine(x, columns, Array.ConvertAll(classOfRow, c => c == positive ? 1.0 : -1.0), costs, settings);
            if (result.StopReason == SolverStopReason.StoppedByCallback)
            {
                // The other classes still need a machine to be predicted at all, so each gets a single step.
                machine.Solve(new List<double>(), 0.0, 1, null);
            }
            else
            {
                var reason = machine.Solve(history, finished, settings.MaxRounds, settings.OnRound);
                finished += machine.LastObjective;
                bool worse = reason == SolverStopReason.StoppedByCallback || result.StopReason != SolverStopReason.IterationLimit;
                if (reason != SolverStopReason.Converged && worse) result.StopReason = reason;
            }

            Array.Copy(machine.Weights, 0, result.Weights, m * columns, columns);
        }

        result.Rounds = history.Count;
        result.History = history.ToArray();
        return result;
    }

    [MethodImpl(KernelMap.OptimizedAtOnce)]
    private static double Dot(double[] a, int atA, double[] b, int atB, int length)
    {
        double sum = 0.0;
        int i = 0;
        if (System.Numerics.Vector.IsHardwareAccelerated)
        {
            int width = System.Numerics.Vector<double>.Count;
            var total = System.Numerics.Vector<double>.Zero;
            for (; i <= length - width; i += width)
            {
                total += new System.Numerics.Vector<double>(a, atA + i) * new System.Numerics.Vector<double>(b, atB + i);
            }

            sum = System.Numerics.Vector.Dot(total, System.Numerics.Vector<double>.One);
        }

        for (; i < length; i++) sum += a[atA + i] * b[atB + i];
        return sum;
    }

    [MethodImpl(KernelMap.OptimizedAtOnce)]
    private static void AddTo(double[] target, int at, double factor, double[] values, int from, int length)
    {
        int i = 0;
        if (System.Numerics.Vector.IsHardwareAccelerated)
        {
            int width = System.Numerics.Vector<double>.Count;
            var scale = new System.Numerics.Vector<double>(factor);
            for (; i <= length - width; i += width)
            {
                (new System.Numerics.Vector<double>(target, at + i)
                    + scale * new System.Numerics.Vector<double>(values, from + i)).CopyTo(target, at + i);
            }
        }

        for (; i < length; i++) target[at + i] += factor * values[from + i];
    }

    // The parts and their order do not depend on the number of processors, so neither do the sums.
    private static void InParts(int count, long workPerItem, Action<int, int, int> body, out int parts)
    {
        int size = (int)Math.Max(1, Math.Min(count, (1L << 17) / Math.Max(1, workPerItem)));
        parts = Math.Max(1, Math.Min(64, (count + size - 1) / size));
        int all = parts;
        if (all == 1) body(0, 0, count);
        else Parallel.For(0, all, part => body(part, (int)((long)count * part / all), (int)((long)count * (part + 1) / all)));
    }

    // Row by row: the products of the rows with a vector.
    private static double[] Times(double[] x, int columns, double[] vector)
    {
        var products = new double[x.Length / columns];
        InParts(products.Length, columns, (_, start, end) =>
        {
            for (int i = start; i < end; i++) products[i] = Dot(x, i * columns, vector, 0, columns);
        }, out _);
        return products;
    }

    // The sum of the rows, each times its factor.
    private static double[] TransposedTimes(double[] x, int columns, double[] factors)
    {
        var sums = new double[64][];
        InParts(factors.Length, columns, (part, start, end) =>
        {
            var sum = new double[columns];
            for (int i = start; i < end; i++)
            {
                if (factors[i] != 0.0) AddTo(sum, 0, factors[i], x, i * columns, columns);
            }

            sums[part] = sum;
        }, out int parts);
        for (int part = 1; part < parts; part++) AddTo(sums[0], 0, 1.0, sums[part], 0, columns);
        return sums[0];
    }

    // vectors holds count vectors of the given length, one after another; the lower triangle of their products.
    private static double[] Products(double[] vectors, int count, int length)
    {
        const int block = 512;
        var products = new double[count * count];
        void Row(int j)
        {
            for (int start = 0; start < length; start += block)
            {
                int size = Math.Min(block, length - start);
                for (int k = 0; k <= j; k++)
                {
                    products[j * count + k] += Dot(vectors, j * length + start, vectors, k * length + start, size);
                }
            }
        }

        if ((long)count * count * length < 1 << 18) for (int j = 0; j < count; j++) Row(j);
        else Parallel.For(0, count, j => Row(count - 1 - j));
        return products;
    }

    // Solves a symmetric positive definite system in place, given its lower triangle; false when it is not definite.
    [MethodImpl(KernelMap.OptimizedAtOnce)]
    private static bool SolveDefinite(double[] a, int n, double[] b)
    {
        for (int j = 0; j < n; j++)
        {
            for (int k = 0; k <= j; k++)
            {
                double value = a[j * n + k] - Dot(a, j * n, a, k * n, k);
                if (k < j)
                {
                    a[j * n + k] = value / a[k * n + k];
                }
                else
                {
                    if (!(value > 0.0)) return false;
                    a[j * n + j] = Math.Sqrt(value);
                }
            }
        }

        for (int j = 0; j < n; j++) b[j] = (b[j] - Dot(a, j * n, b, 0, j)) / a[j * n + j];
        for (int j = n - 1; j >= 0; j--)
        {
            b[j] /= a[j * n + j];
            AddTo(b, 0, -b[j], a, j * n, j);
        }

        return true;
    }

    private static double Shrink(double value, double by) => value > by ? value - by : value < -by ? value + by : 0.0;

    /// <summary>One two-class machine.</summary>
    private sealed class Machine
    {
        private readonly double[] _x;
        private readonly int _columns;
        private readonly double[] _signs;
        private readonly double[] _costs;
        private readonly LinearSvmSettings _settings;
        private readonly double _l1;
        private readonly double _l2;

        // The hinge loss only: a multiplier per row and the steepness of the rounded corner, relative to the cost.
        private double[] _multipliers;
        private double _steepness = 1.0;

        // A penalty on absolute weights only: per column the curvature when every row counts, and the share of it that
        // damps a step.
        private readonly double[] _columnScales;
        private double _damping = 1e-10;
        private int _nextSparseColumn;
        internal double LastObjective { get; private set; }

        internal Machine(double[] x, int columns, double[] signs, double[] costs, LinearSvmSettings settings)
        {
            (_x, _columns, _signs, _costs, _settings) = (x, columns, signs, costs, settings);
            (_l1, _l2) = (settings.L1Ratio, 1.0 - settings.L1Ratio);
            Weights = new double[columns];
            _multipliers = new double[signs.Length];
            _columnScales = new double[columns];
            for (int i = 0; i < signs.Length; i++)
            {
                for (int j = 0; j < columns; j++) _columnScales[j] += costs[i] * x[i * columns + j] * x[i * columns + j];
            }
        }

        internal double[] Weights { get; private set; }

        private double Penalty(double[] w)
        {
            double absolute = 0.0;
            foreach (double value in w) absolute += Math.Abs(value);
            return _l1 * absolute + 0.5 * _l2 * Dot(w, 0, w, 0, w.Length);
        }

        private double[] Margins(double[] w)
        {
            double[] margins = Times(_x, _columns, w);
            for (int i = 0; i < margins.Length; i++) margins[i] *= _signs[i];
            return margins;
        }

        private double Loss(double[] margins)
        {
            double sum = 0.0;
            for (int i = 0; i < margins.Length; i++)
            {
                double miss = Math.Max(0.0, 1.0 - margins[i]);
                sum += _costs[i] * (_settings.Hinge ? miss : miss * miss);
            }

            return sum;
        }

        // The smooth loss that a round works on, and its first two derivatives by the miss 1 - margin.
        private double SmoothLoss(double[] margins, double[]? slopes, double[]? curvatures)
        {
            double sum = 0.0;
            for (int i = 0; i < margins.Length; i++)
            {
                double cost = _costs[i], miss = 1.0 - margins[i];
                double curvature = _settings.Hinge ? _steepness * cost : 2.0 * cost;
                if (_settings.Hinge) miss += _multipliers[i] / curvature;
                double slope = curvature * miss;
                bool flat = miss <= 0.0, straight = _settings.Hinge && slope >= cost;
                if (!flat) sum += straight ? cost * miss - 0.5 * cost * cost / curvature : 0.5 * slope * miss;
                if (slopes is not null) slopes[i] = flat ? 0.0 : straight ? cost : slope;
                if (curvatures is not null) curvatures[i] = flat || straight ? 0.0 : curvature;
            }

            return sum;
        }

        // A lower bound on the best objective from any slopes the loss allows.
        private double Bound(double[] slopes, double[] pull)
        {
            double linear = 0.0, squares = 0.0, largest = 0.0, conjugate = 0.0;
            for (int i = 0; i < slopes.Length; i++)
            {
                linear += slopes[i];
                if (!_settings.Hinge) squares += 0.25 * slopes[i] * slopes[i] / _costs[i];
            }

            foreach (double value in pull)
            {
                largest = Math.Max(largest, Math.Abs(value));
                double beyond = Math.Max(0.0, Math.Abs(value) - _l1);
                conjugate += beyond * beyond;
            }

            double bound = double.NegativeInfinity;
            if (_l2 > 0.0) bound = linear - squares - 0.5 * conjugate / _l2;
            if (_l1 > 0.0)
            {
                // Scaled down until the penalty on absolute weights alone holds the pull back.
                double scale = largest > _l1 ? _l1 / largest : 1.0;
                if (squares > 0.0) scale = Math.Min(scale, 0.5 * linear / squares);
                bound = Math.Max(bound, scale * linear - scale * scale * squares);
            }

            return bound;
        }

        internal SolverStopReason Solve(List<double> history, double before, int maxRounds, Func<int, double, bool>? onRound)
        {
            int rows = _signs.Length;
            var slopes = new double[rows];
            var curvatures = new double[rows];
            double bound = 0.0, lowest = double.PositiveInfinity, narrowest = double.PositiveInfinity;
            double target = Math.Max(_settings.Tolerance * _settings.Tolerance, Rounding);

            // The slopes of the hinge loss are differences times the steepness, and so are their rounding errors.
            double allowed = 1e-15 * (_settings.Hinge ? SteepnessLimit : 1.0) * _costs.Sum();
            double[] w = Weights;
            for (int round = 0, stalled = 0; ; round++)
            {
                BuildCancellation.ThrowIfRequested();
                double[] margins = Margins(w);
                double penalty = Penalty(w), objective = penalty + Loss(margins);
                double smooth = penalty + SmoothLoss(margins, slopes, curvatures);
                double[] pull = Pull(slopes);
                bound = Math.Max(bound, Bound(slopes, pull));
                double gap = objective - bound;
                stalled = objective < lowest - 1e-12 * Math.Abs(lowest) || gap < 0.9 * narrowest || round == 0 ? 0 : stalled + 1;
                narrowest = Math.Min(narrowest, gap);
                if (objective < lowest) (lowest, Weights) = (objective, w);
                // Round zero only evaluates the initial point. Every subsequent
                // evaluation measures the step completed on the preceding pass.
                LastObjective = objective;
                if (round > 0)
                {
                    history.Add(before + objective);
                    if (onRound is { } report && !report(history.Count, before + objective)) return SolverStopReason.StoppedByCallback;
                }
                if (gap <= target * objective + allowed)
                {
                    Weights = w;
                    return SolverStopReason.Converged;
                }

                if (round >= maxRounds) return SolverStopReason.IterationLimit;
                if (stalled > StalledRoundLimit) return SolverStopReason.NoProgress;

                // Two sums of many terms can differ by this much from rounding alone.
                double slack = Rounding * Math.Abs(smooth);
                double[] next = Newton(w, pull, curvatures);
                var step = new double[_columns];
                for (int j = 0; j < step.Length; j++) step[j] = next[j] - w[j];
                double[] change = Margins(step);
                double fall = penalty - Penalty(next) + Dot(pull, 0, step, 0, step.Length), bend = 0.0;
                for (int i = 0; i < rows; i++) bend += curvatures[i] * change[i] * change[i];
                if (_settings.Hinge && fall - 0.5 * bend <= Math.Max(1e-6 * gap, 1e-15 * Math.Abs(smooth)))
                {
                    // The last step ends the rounded problem. Its slopes become the multipliers and its corner gets sharper.
                    double[] ended = Margins(next);
                    if (Penalty(next) + SmoothLoss(ended, null, null) <= smooth + slack) w = next;
                    else ended = margins;
                    SmoothLoss(ended, slopes, null);
                    Array.Copy(slopes, _multipliers, rows);
                    _steepness = Math.Min(SteepnessLimit, SteepnessGrowth * _steepness);
                    continue;
                }

                double size = 1.0;
                var trial = new double[rows];
                for (; size > 1e-12; size *= 0.5)
                {
                    for (int j = 0; j < step.Length; j++) next[j] = w[j] + size * step[j];
                    for (int i = 0; i < rows; i++) trial[i] = margins[i] + size * change[i];
                    if (Penalty(next) + SmoothLoss(trial, null, null) <= smooth - 1e-4 * size * fall + slack) break;
                }

                if (size > 1e-12) w = next;
                _damping = size < 0.3 ? Math.Min(1e4, 100.0 * _damping) : Math.Max(1e-12, 0.1 * _damping);
            }
        }

        // The pull of the rows on the weights: the sum of the signed rows times their slopes.
        private double[] Pull(double[] slopes)
        {
            var signed = new double[slopes.Length];
            for (int i = 0; i < signed.Length; i++) signed[i] = _signs[i] * slopes[i];
            return TransposedTimes(_x, _columns, signed);
        }

        // The weights that minimize the penalty plus the quadratic model of the loss around w.
        private double[] Newton(double[] w, double[] pull, double[] curvatures)
        {
            int[] active = Enumerable.Range(0, curvatures.Length).Where(i => curvatures[i] > 0.0).ToArray();
            if (_l1 > 0.0) return SparseNewton(w, pull, curvatures, active);

            var step = new double[_columns];
            for (int j = 0; j < step.Length; j++) step[j] = pull[j] - w[j];
            if (active.Length > 0) SolveSmooth(step, curvatures, active);
            for (int j = 0; j < step.Length; j++) step[j] += w[j];
            return step;
        }

        // Solves (I + X' D X) s = b in place, with D the curvatures.
        private void SolveSmooth(double[] b, double[] curvatures, int[] active)
        {
            int p = _columns, a = active.Length;
            if (Math.Min(p, a) > DirectLimit)
            {
                ConjugateGradients(b, curvatures);
                return;
            }

            if (p <= a)
            {
                double[] system = ColumnProducts(Enumerable.Range(0, p).ToArray(), curvatures, active);
                for (int j = 0; j < p; j++) system[j * p + j] += 1.0;
                if (SolveDefinite(system, p, b)) return;
                ConjugateGradients(b, curvatures);
                return;
            }

            // Fewer active rows than columns: the same system written in the rows.
            var scaled = new double[a * p];
            for (int i = 0; i < a; i++) AddTo(scaled, i * p, Math.Sqrt(curvatures[active[i]]), _x, active[i] * p, p);
            double[] small = Products(scaled, a, p);
            for (int i = 0; i < a; i++) small[i * a + i] += 1.0;
            double[] inner = Times(scaled, p, b);
            if (!SolveDefinite(small, a, inner))
            {
                ConjugateGradients(b, curvatures);
                return;
            }

            AddTo(b, 0, -1.0, TransposedTimes(scaled, p, inner), 0, p);
        }

        // The lower triangle of C' D C, with C the given columns of the active rows and D their curvatures.
        private double[] ColumnProducts(int[] columns, double[] curvatures, int[] active)
        {
            int f = columns.Length;
            if (f > 128) return Products(ScaledColumns(columns, curvatures, active), f, active.Length);

            // A few rows at a time: they stay in the fast caches, and no copy of the whole matrix is needed.
            const int block = 128;
            var sums = new double[64][];
            InParts(active.Length, (long)f * f / 2, (part, start, end) =>
            {
                var sum = new double[f * f];
                var scaled = new double[f * block];
                for (int first = start; first < end; first += block)
                {
                    int size = Math.Min(block, end - first);
                    for (int i = 0; i < size; i++)
                    {
                        int row = active[first + i], at = row * _columns;
                        double root = Math.Sqrt(curvatures[row]);
                        for (int j = 0; j < f; j++) scaled[j * block + i] = root * _x[at + columns[j]];
                    }

                    for (int j = 0; j < f; j++)
                    {
                        for (int k = 0; k <= j; k++) sum[j * f + k] += Dot(scaled, j * block, scaled, k * block, size);
                    }
                }

                sums[part] = sum;
            }, out int parts);
            for (int part = 1; part < parts; part++) AddTo(sums[0], 0, 1.0, sums[part], 0, f * f);
            return sums[0];
        }

        // The given columns of the active rows, each row times the root of its curvature, one column after another.
        private double[] ScaledColumns(int[] columns, double[] curvatures, int[] active)
        {
            int a = active.Length;
            var scaled = new double[columns.Length * a];
            InParts(a, 4L * columns.Length, (_, start, end) =>
            {
                for (int i = start; i < end; i++)
                {
                    double root = Math.Sqrt(curvatures[active[i]]);
                    int at = active[i] * _columns;
                    for (int j = 0; j < columns.Length; j++) scaled[j * a + i] = root * _x[at + columns[j]];
                }
            }, out _);
            return scaled;
        }

        private void ConjugateGradients(double[] b, double[] curvatures)
        {
            int p = _columns;
            var scale = new double[p];
            for (int i = 0; i < curvatures.Length; i++)
            {
                if (curvatures[i] == 0.0) continue;
                for (int j = 0; j < p; j++) scale[j] += curvatures[i] * _x[i * p + j] * _x[i * p + j];
            }

            for (int j = 0; j < p; j++) scale[j] = 1.0 / (1.0 + scale[j]);
            var solution = new double[p];
            var residual = (double[])b.Clone();
            var direction = new double[p];
            for (int j = 0; j < p; j++) direction[j] = scale[j] * residual[j];
            double rho = Dot(residual, 0, direction, 0, p), first = rho;
            for (int k = 0; k < ConjugateGradientStepLimit && rho > 1e-16 * first; k++)
            {
                double[] image = Times(_x, p, direction);
                for (int i = 0; i < image.Length; i++) image[i] *= curvatures[i];
                image = TransposedTimes(_x, p, image);
                AddTo(image, 0, 1.0, direction, 0, p);
                double size = rho / Dot(direction, 0, image, 0, p);
                AddTo(solution, 0, size, direction, 0, p);
                AddTo(residual, 0, -size, image, 0, p);
                double next = 0.0;
                for (int j = 0; j < p; j++) next += scale[j] * residual[j] * residual[j];
                for (int j = 0; j < p; j++) direction[j] = scale[j] * residual[j] + next / rho * direction[j];
                rho = next;
            }

            Array.Copy(solution, b, p);
        }

        // With a penalty on absolute weights, only weights that are not zero or are pulled away from zero can change.
        private double[] SparseNewton(double[] w, double[] pull, double[] curvatures, int[] active)
        {
            int[] free = Enumerable.Range(0, _columns).Where(j => w[j] != 0.0 || Math.Abs(pull[j]) > _l1).ToArray();
            if (free.Length > DirectLimit)
            {
                // Resume at a column number, since membership can change each
                // round. Every eligible column gets a turn, including zeros.
                int first = Array.BinarySearch(free, _nextSparseColumn);
                if (first < 0) first = ~first;
                var block = new int[DirectLimit];
                for (int j = 0; j < block.Length; j++) block[j] = free[(first + j) % free.Length];
                _nextSparseColumn = (block[block.Length - 1] + 1) % _columns;
                Array.Sort(block);
                free = block;
            }

            var result = (double[])w.Clone();
            int f = free.Length;
            if (f == 0) return result;

            double[] h = ColumnProducts(free, curvatures, active);
            for (int j = 0; j < f; j++)
            {
                for (int k = 0; k < j; k++) h[k * f + j] = h[j * f + k];
            }

            // Without squares in the penalty the model can be flat. The damping limits the step, not the solution.
            for (int j = 0; j < f; j++) h[j * f + j] += _damping * _columnScales[free[j]];

            // slope: the gradient of the smooth model at t, without its share of the squared weights.
            double[] from = Array.ConvertAll(free, j => w[j]), t = (double[])from.Clone(), slope = Array.ConvertAll(free, j => -pull[j]);
            for (int pass = 0; pass < SparseCoordinatePassLimit; pass++)
            {
                bool moved = false;
                for (int j = 0; j < f; j++)
                {
                    double diagonal = h[j * f + j], value = Shrink(diagonal * t[j] - slope[j], _l1) / (diagonal + _l2);
                    double change = value - t[j];
                    if (change == 0.0) continue;
                    moved |= Math.Abs(change) > 1e-10 * Math.Abs(value);
                    t[j] = value;
                    AddTo(slope, 0, change, h, j * f, f);
                }

                if ((!moved || pass % 10 == 9) && (Polish(h, f, from, pull, free, ref t) || !moved)) break;
            }

            for (int j = 0; j < f; j++) result[free[j]] = t[j];
            return result;
        }

        // Solves for the weights that are not zero, with their signs held; true when that is the minimum of the model.
        private bool Polish(double[] h, int f, double[] from, double[] pull, int[] free, ref double[] t)
        {
            double[] current = t;
            int[] support = Enumerable.Range(0, f).Where(j => current[j] != 0.0).ToArray();
            int s = support.Length;
            var system = new double[s * s];
            var right = new double[s];
            for (int i = 0; i < s; i++)
            {
                int j = support[i];
                for (int k = 0; k <= i; k++) system[i * s + k] = h[j * f + support[k]];
                system[i * s + i] += _l2;
                right[i] = pull[free[j]] - _l1 * Math.Sign(current[j]) + Dot(h, j * f, from, 0, f);
            }

            if (!SolveDefinite(system, s, right)) return false;
            var polished = new double[f];
            for (int i = 0; i < s; i++)
            {
                if (Math.Sign(right[i]) != Math.Sign(current[support[i]])) return false;
                polished[support[i]] = right[i];
            }

            var step = new double[f];
            for (int j = 0; j < f; j++) step[j] = polished[j] - from[j];
            for (int j = 0; j < f; j++)
            {
                if (polished[j] == 0.0 && Math.Abs(Dot(h, j * f, step, 0, f) - pull[free[j]]) > _l1 * (1.0 + 1e-9)) return false;
            }

            t = polished;
            return true;
        }
    }

    // Crammer and Singer's machine for all classes together, by the dual method of Keerthi and others (2008).
    private static LinearSvmResult FitTogether(
        double[] x, int columns, int[] classOfRow, int classes, double[] costs, LinearSvmSettings settings)
    {
        int rows = costs.Length;
        var random = settings.Random ?? throw new ArgumentException("This method needs a random generator.", nameof(settings));
        var weights = new double[classes * columns];
        var multipliers = new double[rows * classes];
        var squares = new double[rows];
        for (int i = 0; i < rows; i++) squares[i] = Dot(x, i * columns, x, i * columns, columns);
        int[] order = Enumerable.Range(0, rows).ToArray();
        var history = new List<double>();
        var scores = new double[classes];
        var sorted = new double[classes];
        double lowest = double.PositiveInfinity, target = Math.Max(settings.Tolerance * settings.Tolerance, Rounding);
        double allowed = 1e-15 * costs.Sum();
        var best = weights;
        var reason = SolverStopReason.IterationLimit;
        while (history.Count < settings.MaxRounds)
        {
            BuildCancellation.ThrowIfRequested();
            for (int i = rows - 1; i > 0; i--)
            {
                int other = random.Next(i + 1);
                (order[i], order[other]) = (order[other], order[i]);
            }

            foreach (int i in order)
            {
                if (squares[i] == 0.0) continue;
                int own = classOfRow[i], at = i * classes;
                for (int c = 0; c < classes; c++)
                {
                    scores[c] = Dot(weights, c * columns, x, i * columns, columns) + (c == own ? 0.0 : 1.0) - squares[i] * multipliers[at + c];
                    sorted[c] = c == own ? scores[c] + squares[i] * costs[i] : scores[c];
                }

                Array.Sort(sorted);
                double level = sorted[classes - 1] - squares[i] * costs[i];
                int taken = 1;
                for (; taken < classes && level < taken * sorted[classes - 1 - taken]; taken++) level += sorted[classes - 1 - taken];
                level /= taken;
                for (int c = 0; c < classes; c++)
                {
                    double value = Math.Min(c == own ? costs[i] : 0.0, (level - scores[c]) / squares[i]), change = value - multipliers[at + c];
                    if (change == 0.0) continue;
                    multipliers[at + c] = value;
                    AddTo(weights, c * columns, change, x, i * columns, columns);
                }
            }

            double penalty = 0.5 * Dot(weights, 0, weights, 0, weights.Length), loss = 0.0, supported = 0.0;
            for (int i = 0; i < rows; i++)
            {
                int own = classOfRow[i];
                for (int c = 0; c < classes; c++) scores[c] = Dot(weights, c * columns, x, i * columns, columns) + (c == own ? 0.0 : 1.0);
                loss += costs[i] * (scores.Max() - scores[own]);
                supported += multipliers[i * classes + own];
            }

            // A row of zeros has no say in the weights, but its loss counts in both the objective and the bound.
            for (int i = 0; i < rows; i++) if (squares[i] == 0.0) supported += costs[i];
            double objective = penalty + loss, gap = objective - (supported - penalty);
            history.Add(objective);
            if (objective < lowest) (lowest, best) = (objective, (double[])weights.Clone());
            if (settings.OnRound is { } report && !report(history.Count, objective))
            {
                reason = SolverStopReason.StoppedByCallback;
                break;
            }

            if (gap <= target * objective + allowed)
            {
                (reason, best) = (SolverStopReason.Converged, weights);
                break;
            }
        }

        int machines = classes == 2 ? 1 : classes;
        if (classes == 2)
        {
            var difference = new double[columns];
            for (int j = 0; j < columns; j++) difference[j] = best[columns + j] - best[j];
            best = difference;
        }

        return new LinearSvmResult
        {
            Machines = machines,
            Weights = best,
            Rounds = history.Count,
            StopReason = reason,
            History = history.ToArray(),
        };
    }
}
