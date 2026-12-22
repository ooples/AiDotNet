using AiDotNet.Enums;
using SimdVector = System.Numerics.Vector<double>;

namespace AiDotNet.Solvers.QuadraticProgramming;

/// <summary>The solution of <see cref="KernelDualSolver"/>.</summary>
internal sealed class KernelDualSolution
{
    /// <summary>One multiplier per variable, between zero and its upper bound.</summary>
    internal double[] Alphas { get; set; } = Array.Empty<double>();

    /// <summary>The constant of the decision function, one per group.</summary>
    internal double[] Bias { get; set; } = Array.Empty<double>();

    internal int Steps { get; set; }

    internal SolverStopReason StopReason { get; set; }

    /// <summary>The dual objective at the start and after every round of min(variables, 1000) steps.</summary>
    internal double[] History { get; set; } = Array.Empty<double>();
}

/// <summary>What <see cref="KernelDualSolver"/> solves. Every array has one entry per variable.</summary>
internal sealed class KernelDualProblem
{
    /// <summary>+1 or -1.</summary>
    internal double[] Signs { get; set; } = Array.Empty<double>();

    /// <summary>The linear term.</summary>
    internal double[] Linear { get; set; } = Array.Empty<double>();

    /// <summary>The upper bound; the lower one is zero.</summary>
    internal double[] Upper { get; set; } = Array.Empty<double>();

    /// <summary>A feasible start, or null for zero.</summary>
    internal double[]? Start { get; set; }

    /// <summary>
    /// Whether the multipliers of each sign keep their sum, as the nu models require. Otherwise only the signed sum of
    /// all of them is kept.
    /// </summary>
    internal bool SumPerSign { get; set; }
}

/// <summary>
/// Sequential minimal optimization with LIBSVM's second-order choice of the pair and its shrinking. It minimizes
/// <code>
/// 1/2 sum_st a_s a_t y_s y_t K(s, t) + sum_t p_t a_t   with   sum_t y_t a_t constant,  0 &lt;= a_t &lt;= C_t
/// </code>
/// </summary>
/// <remarks>
/// The variables come in blocks of one per point: one block is a classifier's problem, two with opposite signs a
/// regression's. The search keeps <c>S = sum_t y_t a_t K(., t)</c> per point, which the blocks share. Points whose
/// variables have all settled are taken out, so kernel rows and scans get shorter; S is completed when they return.
/// </remarks>
internal sealed class KernelDualSolver
{
    private readonly double[] _x;
    private readonly int _columns;
    private readonly int[] _rows;
    private readonly KernelMap _kernel;
    private readonly double _cacheBytes;

    // The points in the search, as indices into _rows, and per point their features, diagonal and S.
    private int[] _points = Array.Empty<int>();
    private KernelPoints _features;
    private double[] _diagonal = Array.Empty<double>();
    private double[] _state = Array.Empty<double>();

    // Per variable in the search, block after block. Rise and Fall are zero when y*a may go up or down, else infinite.
    private double[] _offset = Array.Empty<double>();
    private double[] _rise = Array.Empty<double>();
    private double[] _fall = Array.Empty<double>();

    // Kernel rows over the points in the search, the least recently used one replaced first.
    private double[]?[] _cached = Array.Empty<double[]?>();
    private long[] _usedAt = Array.Empty<long>();
    private readonly List<int> _held = new();
    private int _capacity;
    private long _clock;

    /// <param name="x">The training matrix, row-major. For a precomputed kernel, the kernel itself.</param>
    /// <param name="columns">Its number of columns.</param>
    /// <param name="rows">The rows that are the points of the problem.</param>
    /// <param name="kernel">The kernel.</param>
    /// <param name="cacheMegabytes">The memory for kernel rows. Two rows are always kept.</param>
    internal KernelDualSolver(double[] x, int columns, int[] rows, KernelMap kernel, double cacheMegabytes)
    {
        _x = x;
        _columns = columns;
        _rows = rows;
        _kernel = kernel;
        _features = kernel.Points(x, columns, Array.Empty<int>());
        _cacheBytes = Math.Max(0.0, cacheMegabytes) * 1024.0 * 1024.0;
    }

    /// <summary>Solves the problem.</summary>
    /// <param name="problem">The problem, with a whole number of blocks of one variable per point.</param>
    /// <param name="tolerance">The largest violation of the optimality conditions to accept.</param>
    /// <param name="maxSteps">The most steps, or a negative number for no limit.</param>
    /// <param name="shrinking">Whether to set aside variables that look settled at a bound.</param>
    /// <param name="onRound">
    /// Gets the round and the objective after it, the last round included; returning false stops. Null for none.
    /// </param>
    /// <remarks>
    /// Without a limit on the steps, rounding can keep the violation above a very small tolerance forever. The search ends
    /// with <see cref="SolverStopReason.NoProgress"/> once the objective has not changed for a thousand rounds.
    /// </remarks>
    internal KernelDualSolution Solve(
        KernelDualProblem problem, double tolerance, int maxSteps, bool shrinking, Func<int, double, bool>? onRound = null)
    {
        double[] signs = problem.Signs, upper = problem.Upper;
        int all = _rows.Length, n = signs.Length, blocks = all == 0 ? 0 : n / all;
        double[] alpha = problem.Start is { } start ? (double[])start.Clone() : new double[n];
        var fullOffset = new double[n];
        for (int t = 0; t < n; t++) fullOffset[t] = signs[t] * problem.Linear[t];
        var fullDiagonal = new double[all];
        for (int p = 0; p < all; p++)
        {
            fullDiagonal[p] = _kernel.Diagonal(_x, _rows[p], _columns);
            RequireFinite(fullDiagonal[p]);
        }


        // S when the search last held every point, and the signed multipliers it belongs to.
        var fullState = new double[all];
        var fullSigned = new double[all];
        var active = new bool[n];
        int groups = problem.SumPerSign ? 2 : 1;
        var ranges = new List<(int Start, int End)>[groups];
        int m = 0;

        double[] Signed()
        {
            var signed = new double[all];
            for (int t = 0; t < n; t++) signed[t % all] += signs[t] * alpha[t];
            return signed;
        }

        // Brings S up to date for every point and puts them all in the search.
        void TakeAll()
        {
            for (int k = 0; k < m; k++) fullState[_points[k]] = _state[k];
            if (m < all)
            {
                var missing = new List<int>();
                var present = new bool[all];
                for (int k = 0; k < m; k++) present[_points[k]] = true;
                for (int p = 0; p < all; p++)
                {
                    if (!present[p]) missing.Add(p);
                }

                int[] at = missing.ToArray();
                var atPoints = _kernel.Points(_x, _columns, Array.ConvertAll(at, p => _rows[p]));
                double[] signed = Signed();
                var row = new double[at.Length];
                for (int p = 0; p < all; p++)
                {
                    double change = signed[p] - fullSigned[p];
                    if (change == 0.0) continue;
                    _kernel.Row(_x, _rows[p], atPoints, row, parallel: true);
                    for (int k = 0; k < at.Length; k++) fullState[at[k]] += change * row[k];
                }

                fullSigned = signed;
            }

            for (int t = 0; t < n; t++) active[t] = true;
            Load(Enumerable.Range(0, all).ToArray());
        }

        // Puts the given points in the search.
        void Load(int[] points)
        {
            KeepRowsOf(points, m);
            m = points.Length;
            _points = points;
            _features = _kernel.Points(_x, _columns, Array.ConvertAll(points, p => _rows[p]));
            _diagonal = Array.ConvertAll(points, p => fullDiagonal[p]);
            _state = Array.ConvertAll(points, p => fullState[p]);
            _offset = new double[blocks * m];
            _rise = new double[blocks * m];
            _fall = new double[blocks * m];
            for (int g = 0; g < groups; g++) ranges[g] = new List<(int Start, int End)>();
            for (int b = 0; b < blocks; b++)
            {
                for (int k = 0; k < m; k++)
                {
                    _offset[b * m + k] = fullOffset[b * all + points[k]];
                    SetRoom(b * m + k);
                }

                // The rows of one sign follow each other, which makes the groups ranges.
                int from = b * m, end = from + m;
                while (from < end)
                {
                    int to = groups == 1 ? end : from;
                    while (to < end && signs[Variable(to)] == signs[Variable(from)]) to++;
                    ranges[groups == 1 || signs[Variable(from)] > 0.0 ? 0 : 1].Add((from, to));
                    from = to;
                }
            }
        }

        int Variable(int v) => (v / m) * all + _points[v % m];

        void SetRoom(int v)
        {
            int t = Variable(v);
            bool room = alpha[t] < upper[t], some = alpha[t] > 0.0, up = signs[t] > 0.0;
            _rise[v] = active[t] && (up ? room : some) ? 0.0 : double.PositiveInfinity;
            _fall[v] = active[t] && (up ? some : room) ? 0.0 : double.PositiveInfinity;
        }

        double objective = 0.0;
        if (problem.Start is not null)
        {
            var row = new double[all];
            var points = _kernel.Points(_x, _columns, _rows);
            fullSigned = Signed();
            for (int p = 0; p < all; p++)
            {
                if (fullSigned[p] == 0.0) continue;
                _kernel.Row(_x, _rows[p], points, row, parallel: true);
                for (int k = 0; k < all; k++) fullState[k] += fullSigned[p] * row[k];
            }

            for (int p = 0; p < all; p++) objective += 0.5 * fullSigned[p] * fullState[p];
            for (int t = 0; t < n; t++) objective += problem.Linear[t] * alpha[t];
        }

        var history = new List<double> { objective };
        var reason = SolverStopReason.IterationLimit;
        int steps = 0;
        if (n > 0) TakeAll();
        int perRound = Math.Max(1, Math.Min(n, 1000)), untilRound = perRound;
        bool unshrunk = false, whole = true;
        int idleRounds = 0;
        while (maxSteps < 0 || steps < maxSteps)
        {
            if (untilRound == 0)
            {
                untilRound = perRound;
                RequireFinite(objective);
                idleRounds = objective == history[history.Count - 1] ? idleRounds + 1 : 0;
                history.Add(objective);
                if (onRound is not null && !onRound(history.Count - 2, objective))
                {
                    reason = SolverStopReason.StoppedByCallback;
                    break;
                }

                if (idleRounds == IdleRounds)
                {
                    reason = SolverStopReason.NoProgress;
                    break;
                }

                if (shrinking)
                {
                    // Close to the end everything is looked at again once: an early guess may have been wrong.
                    if (!unshrunk && LargestViolation(ranges) <= 10.0 * tolerance)
                    {
                        unshrunk = true;
                        if (!whole) TakeAll();
                    }

                    whole = !Shrink() && whole;
                }
            }

            // Of every group, the variable that can rise with the largest violation and the partner whose joint step
            // lowers the objective most.
            int first = -1, second = -1;
            double worst = double.NegativeInfinity, best = 0.0, gain = 0.0, curvature = 0.0;
            double[]? row = null;
            for (int g = 0; g < groups; g++)
            {
                var (candidate, largest) = LargestRise(ranges[g]);
                if (candidate < 0) continue;
                double[] candidateRow = KernelRow(candidate % m);
                var (partner, decrease, opposite) = BestPartner(ranges[g], candidate % m, candidateRow, largest);
                worst = Math.Max(worst, largest + opposite);
                if (partner < 0 || decrease < best) continue;
                best = decrease;
                first = candidate;
                second = partner;
                row = candidateRow;
                gain = largest + _state[partner % m] + _offset[partner];
                curvature = Curvature(candidate % m, partner % m, candidateRow);
            }

            if (row is null || worst < tolerance)
            {
                if (whole)
                {
                    reason = worst < tolerance ? SolverStopReason.Converged : SolverStopReason.NoProgress;
                    break;
                }

                // The shortened problem is solved; the whole one may not be.
                TakeAll();
                whole = true;
                continue;
            }

            // A variable that reaches its bound is put on it exactly, so it is not picked again for a rounding error.
            int s = Variable(first), o = Variable(second);
            bool firstUp = signs[s] > 0.0, secondDown = signs[o] > 0.0;
            double roomFirst = firstUp ? upper[s] - alpha[s] : alpha[s];
            double roomSecond = secondDown ? alpha[o] : upper[o] - alpha[o];
            double step = Math.Min(gain / curvature, Math.Min(roomFirst, roomSecond));
            alpha[s] = step >= roomFirst ? (firstUp ? upper[s] : 0.0) : alpha[s] + signs[s] * step;
            alpha[o] = step >= roomSecond ? (secondDown ? 0.0 : upper[o]) : alpha[o] - signs[o] * step;
            SetRoom(first);
            SetRoom(second);
            objective -= step * (gain - 0.5 * step * curvature);
            if (first % m != second % m) AddDifference(_state, row, KernelRow(second % m), step);
            steps++;
            untilRound--;
        }

        RequireFinite(objective);
        if (untilRound != perRound)
        {
            // The search is over, so the answer cannot change it; a caller with more to do keeps the answer itself.
            history.Add(objective);
            onRound?.Invoke(history.Count - 2, objective);
        }

        if (!whole) TakeAll();
        var bias = new double[groups];
        for (int g = 0; g < groups && n > 0; g++) bias[g] = Bias(ranges[g]);
        return new KernelDualSolution
        {
            Alphas = alpha,
            Bias = bias,
            Steps = steps,
            StopReason = reason,
            History = history.ToArray(),
        };

        // Sets aside the variables that sit at a bound and want to go further. True when there are any.
        bool Shrink()
        {
            bool any = false;
            for (int g = 0; g < groups; g++)
            {
                var (rising, falling) = Extremes(ranges[g]);
                foreach (var (from, to) in ranges[g])
                {
                    for (int v = from; v < to; v++)
                    {
                        bool rises = _rise[v] == 0.0, falls = _fall[v] == 0.0;
                        if (rises == falls) continue;
                        double value = _state[v % m] + _offset[v];
                        if (falls ? -value > rising : value > falling)
                        {
                            active[Variable(v)] = false;
                            _rise[v] = _fall[v] = double.PositiveInfinity;
                            any = true;
                        }
                    }
                }
            }

            var kept = new List<int>();
            for (int k = 0; k < m; k++)
            {
                bool used = false;
                for (int b = 0; b < blocks; b++) used |= active[b * all + _points[k]];
                if (used) kept.Add(_points[k]);
            }

            // Shortening the arrays costs about as much as a few steps, so it waits until it saves something.
            if (kept.Count == 0 || kept.Count > 0.7 * m) return any;
            // S of the points that leave is completed later from the last time every point was in, so it must stay as it
            // was then.
            if (m == all)
            {
                for (int k = 0; k < m; k++) fullState[_points[k]] = _state[k];
                fullSigned = Signed();
            }

            var current = new double[all];
            for (int k = 0; k < m; k++) current[_points[k]] = _state[k];
            Load(kept.ToArray());
            _state = Array.ConvertAll(_points, p => current[p]);
            return true;
        }
    }

    private static void RequireFinite(double objective)
    {
        if (!double.IsNaN(objective) && !double.IsInfinity(objective)) return;
        throw new InvalidOperationException(
            "The kernel gave values that are too large or not a number. Scale the features, or change the kernel settings.");
    }

    private double LargestViolation(List<(int Start, int End)>[] groups)
    {
        double worst = double.NegativeInfinity;
        foreach (var ranges in groups)
        {
            var (rising, falling) = Extremes(ranges);
            worst = Math.Max(worst, rising + falling);
        }

        return worst;
    }

    private (double Rising, double Falling) Extremes(List<(int Start, int End)> ranges)
    {
        double rising = double.NegativeInfinity, falling = double.NegativeInfinity;
        int m = _points.Length;
        foreach (var (from, to) in ranges)
        {
            for (int v = from; v < to; v++)
            {
                double value = _state[v % m] + _offset[v];
                rising = Math.Max(rising, -(value + _rise[v]));
                falling = Math.Max(falling, value - _fall[v]);
            }
        }

        return (rising, falling);
    }

    // The last variable with the largest violation among those that can rise; -1 when none can.
    private (int Variable, double Violation) LargestRise(List<(int Start, int End)> ranges)
    {
        double[] state = _state, offset = _offset, rise = _rise;
        int m = state.Length, width = SimdVector.Count, found = -1;
        double smallest = double.PositiveInfinity;
        foreach (var (from, to) in ranges)
        {
            int v = from, k = from % m;
            var lows = new SimdVector(double.PositiveInfinity);
            for (; v <= to - width; v += width, k += width)
            {
                lows = System.Numerics.Vector.Min(
                    lows, new SimdVector(state, k) + new SimdVector(offset, v) + new SimdVector(rise, v));
            }

            double low = double.PositiveInfinity;
            for (int lane = 0; lane < width; lane++) low = Math.Min(low, lows[lane]);
            for (; v < to; v++, k++) low = Math.Min(low, state[k] + offset[v] + rise[v]);
            if (double.IsPositiveInfinity(low) || low > smallest) continue;
            smallest = low;
            for (v = to - 1, k = v % m; v >= from; v--, k--)
            {
                if (state[k] + offset[v] + rise[v] == low) break;
            }

            found = v >= from ? v : -1;
        }

        return (found, -smallest);
    }

    // The last variable among those with the largest decrease; -1 when none lowers the objective.
    private (int Variable, double Decrease, double Falling) BestPartner(
        List<(int Start, int End)> ranges, int point, double[] row, double largest)
    {
        double[] state = _state, offset = _offset, fall = _fall, diagonal = _diagonal;
        int m = state.Length, width = SimdVector.Count, found = -1;
        double best = 0.0, falling = double.NegativeInfinity, own = diagonal[point];
        SimdVector owns = new(own), largests = new(largest);
        var tiny = new SimdVector(SmallestCurvature);
        foreach (var (from, to) in ranges)
        {
            int v = from, k = from % m;
            var tops = SimdVector.Zero;
            var falls = new SimdVector(double.NegativeInfinity);
            for (; v <= to - width; v += width, k += width)
            {
                var value = new SimdVector(state, k) + new SimdVector(offset, v) - new SimdVector(fall, v);
                falls = System.Numerics.Vector.Max(falls, value);
                var difference = System.Numerics.Vector.Max(value + largests, SimdVector.Zero);
                var twice = new SimdVector(row, k);
                var bend = owns + new SimdVector(diagonal, k) - (twice + twice);
                bend = System.Numerics.Vector.ConditionalSelect(
                    System.Numerics.Vector.GreaterThan(bend, SimdVector.Zero), bend, tiny);
                tops = System.Numerics.Vector.Max(tops, difference * difference / bend);
            }

            double top = 0.0;
            for (int lane = 0; lane < width; lane++)
            {
                top = Math.Max(top, tops[lane]);
                falling = Math.Max(falling, falls[lane]);
            }

            for (; v < to; v++, k++)
            {
                falling = Math.Max(falling, state[k] + offset[v] - fall[v]);
                top = Math.Max(top, Decrease(v, k));
            }

            if (!(top > 0.0) || top < best) continue;
            best = top;
            for (v = to - 1, k = v % m; v >= from; v--, k--)
            {
                if (Decrease(v, k) == top) break;
            }

            found = v >= from ? v : found;
        }

        return (found, best, falling);

        double Decrease(int v, int k)
        {
            double difference = Math.Max(0.0, state[k] + offset[v] - fall[v] + largest);
            return difference * difference / Curvature(point, k, row);
        }
    }

    private const double SmallestCurvature = 1e-12;

    // Rounds without a change of the objective before the search gives up.
    private const int IdleRounds = 1000;

    private double Curvature(int a, int b, double[] rowOfA)
    {
        double bend = _diagonal[a] + _diagonal[b] - (rowOfA[b] + rowOfA[b]);
        return bend > 0.0 ? bend : SmallestCurvature;
    }

    // The free variables have the constant in common; without any, it is the middle of the allowed range.
    private double Bias(List<(int Start, int End)> ranges)
    {
        int m = _points.Length, free = 0;
        double sum = 0.0, high = double.PositiveInfinity, low = double.NegativeInfinity;
        foreach (var (from, to) in ranges)
        {
            for (int v = from; v < to; v++)
            {
                double value = -(_state[v % m] + _offset[v]);
                bool rises = _rise[v] == 0.0, falls = _fall[v] == 0.0;
                if (rises && falls)
                {
                    free++;
                    sum += value;
                }
                else if (rises)
                {
                    low = Math.Max(low, value);
                }
                else if (falls)
                {
                    high = Math.Min(high, value);
                }
            }
        }

        if (free > 0) return sum / free;
        if (double.IsInfinity(high) && double.IsInfinity(low)) return 0.0;
        return double.IsInfinity(high) ? low : double.IsInfinity(low) ? high : (high + low) / 2.0;
    }

    private double[] KernelRow(int k)
    {
        _usedAt[k] = ++_clock;
        if (_cached[k] is { } known) return known;
        double[]? values = null;
        if (_held.Count >= _capacity)
        {
            int oldest = 0;
            for (int h = 1; h < _held.Count; h++)
            {
                if (_usedAt[_held[h]] < _usedAt[_held[oldest]]) oldest = h;
            }

            values = _cached[_held[oldest]];
            _cached[_held[oldest]] = null;
            _held[oldest] = _held[_held.Count - 1];
            _held.RemoveAt(_held.Count - 1);
        }

        values ??= new double[_points.Length];
        _held.Add(k);
        _kernel.Row(_x, _features.Rows[k], _features, values, parallel: true);
        _cached[k] = values;
        return values;
    }

    // Shortens the cached rows to the new points, or drops them when the search grows.
    private void KeepRowsOf(int[] points, int before)
    {
        var cached = new double[points.Length][];
        var usedAt = new long[points.Length];
        var held = new List<int>();
        if (points.Length <= before)
        {
            var place = new Dictionary<int, int>();
            for (int k = 0; k < before; k++) place[_points[k]] = k;
            int[] old = Array.ConvertAll(points, p => place[p]);
            for (int k = 0; k < points.Length; k++)
            {
                if (_cached[old[k]] is not { } row) continue;
                var shorter = new double[old.Length];
                for (int at = 0; at < old.Length; at++) shorter[at] = row[old[at]];
                cached[k] = shorter;
                usedAt[k] = _usedAt[old[k]];
                held.Add(k);
            }
        }

        _cached = cached;
        _usedAt = usedAt;
        _held.Clear();
        _held.AddRange(held);
        double fitting = _cacheBytes / (sizeof(double) * Math.Max(1.0, points.Length));
        _capacity = (int)Math.Max(2.0, Math.Min(fitting, Math.Max(2, points.Length)));
    }

    private static void AddDifference(double[] state, double[] plus, double[] minus, double factor)
    {
        int width = SimdVector.Count, k = 0;
        var factors = new SimdVector(factor);
        for (; k <= state.Length - width; k += width)
        {
            (new SimdVector(state, k) + factors * (new SimdVector(plus, k) - new SimdVector(minus, k))).CopyTo(state, k);
        }

        for (; k < state.Length; k++) state[k] += factor * (plus[k] - minus[k]);
    }
}
