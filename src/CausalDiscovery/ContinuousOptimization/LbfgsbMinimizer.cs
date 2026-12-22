namespace AiDotNet.CausalDiscovery.ContinuousOptimization;

/// <summary>
/// The limited-memory quasi-Newton method L-BFGS-B for a smooth function with bounds on its variables (Byrd, Lu, Nocedal
/// and Zhu 1995; Morales and Nocedal 2011), with the settings and stopping rules of
/// <c>scipy.optimize.minimize(method='L-BFGS-B')</c>. The NOTEARS family is not convex, so which local minimum it ends in
/// depends on the steps; these are the steps of the authors' code.
/// </summary>
internal sealed class LbfgsbMinimizer
{
    /// <summary>Returns the value at <paramref name="x"/> and writes the gradient.</summary>
    public delegate double Objective(double[] x, double[] gradient);

    private const int Memory = 10;
    private const int MaxIterations = 15000;
    private const int MaxEvaluations = 15000;
    private const int MaxLineSearchSteps = 20;
    private const double Epsilon = 2.220446049250313e-16;
    private const double RelativeDecrease = 2.220446049250313e-09;
    private const double GradientTolerance = 1e-5;

    private readonly Objective _objective;
    private readonly double[] _lower;
    private readonly double[] _upper;
    private readonly int _n;
    private readonly bool _bounded;

    /// <summary>The last steps and gradient changes, oldest first.</summary>
    private readonly List<double[]> _steps = new();
    private readonly List<double[]> _changes = new();
    private double _theta = 1;

    /// <summary>The middle matrix M of the compact form B = theta I - W M W', with W = [Y, theta S].</summary>
    private double[,] _middle = new double[0, 0];

    /// <param name="objective">The function.</param>
    /// <param name="lower">The lower bounds; negative infinity for none.</param>
    /// <param name="upper">The upper bounds; positive infinity for none.</param>
    public LbfgsbMinimizer(Objective objective, double[] lower, double[] upper)
    {
        _objective = objective;
        _lower = lower;
        _upper = upper;
        _n = lower.Length;
        _bounded = lower.Any(v => !double.IsNegativeInfinity(v)) || upper.Any(v => !double.IsPositiveInfinity(v));
    }

    /// <summary>Moves <paramref name="x"/> to a local minimum and returns the value there.</summary>
    public double Minimize(double[] x)
    {
        Forget();
        for (int i = 0; i < _n; i++) x[i] = Math.Min(Math.Max(x[i], _lower[i]), _upper[i]);
        var gradient = new double[_n];
        double value = _objective(x, gradient);
        int evaluations = 1;
        if (ProjectedGradient(x, gradient) <= GradientTolerance) return value;

        var start = new double[_n];
        var startGradient = new double[_n];
        var direction = new double[_n];
        for (int iteration = 0; iteration < MaxIterations && evaluations <= MaxEvaluations;)
        {
            double[]? target = Target(x, gradient);
            if (target is null)
            {
                if (_steps.Count == 0) return value;
                Forget();
                continue;
            }

            double length = 0, slope = 0;
            for (int i = 0; i < _n; i++)
            {
                direction[i] = target[i] - x[i];
                length += direction[i] * direction[i];
                slope += gradient[i] * direction[i];
            }

            length = Math.Sqrt(length);
            double longest = LongestStep(x, direction, iteration);
            double step = iteration == 0 && !IsBoxed ? Math.Min(1 / length, longest) : 1;
            Array.Copy(x, start, _n);
            Array.Copy(gradient, startGradient, _n);
            double startValue = value, startSlope = slope;
            bool found = slope < 0;
            if (found)
            {
                var search = new LineSearch(value, slope, step, longest);
                int trials = 0;
                while (true)
                {
                    if (++trials > MaxLineSearchSteps)
                    {
                        found = false;
                        break;
                    }

                    step = search.Step;
                    for (int i = 0; i < _n; i++) x[i] = step == 1 ? target[i] : (step * direction[i]) + start[i];
                    value = _objective(x, gradient);
                    evaluations++;
                    slope = 0;
                    for (int i = 0; i < _n; i++) slope += gradient[i] * direction[i];
                    if (search.Finishes(value, slope)) break;
                }
            }

            if (!found)
            {
                Array.Copy(start, x, _n);
                Array.Copy(startGradient, gradient, _n);
                value = startValue;
                if (_steps.Count == 0) return value;
                Forget();
                continue;
            }

            iteration++;
            if (ProjectedGradient(x, gradient) <= GradientTolerance) return value;
            if (startValue - value <= RelativeDecrease * Math.Max(Math.Max(Math.Abs(startValue), Math.Abs(value)), 1))
                return value;
            Remember(direction, step, gradient, startGradient, startSlope, slope);
        }

        return value;
    }

    private bool IsBoxed
    {
        get
        {
            for (int i = 0; i < _n; i++)
                if (double.IsInfinity(_lower[i]) || double.IsInfinity(_upper[i])) return false;
            return true;
        }
    }

    private void Forget()
    {
        _steps.Clear();
        _changes.Clear();
        _theta = 1;
        _middle = new double[0, 0];
    }

    private void Remember(double[] direction, double step, double[] gradient, double[] startGradient, double startSlope,
        double slope)
    {
        double curvature = (slope - startSlope) * step;
        if (curvature <= Epsilon * -startSlope * step) return;
        var move = new double[_n];
        var change = new double[_n];
        double squares = 0;
        for (int i = 0; i < _n; i++)
        {
            move[i] = direction[i] * step;
            change[i] = gradient[i] - startGradient[i];
            squares += change[i] * change[i];
        }

        if (_steps.Count == Memory)
        {
            _steps.RemoveAt(0);
            _changes.RemoveAt(0);
        }

        _steps.Add(move);
        _changes.Add(change);
        _theta = squares / curvature;

        // M = [-D, L'; L, theta S'S]^-1 with D and L the diagonal and strictly lower part of S'Y.
        int m = _steps.Count;
        var inverse = new double[2 * m, 2 * m];
        for (int a = 0; a < m; a++)
        {
            for (int b = 0; b < m; b++)
            {
                inverse[m + a, m + b] = _theta * Dot(_steps[a], _steps[b]);
                double product = Dot(_steps[a], _changes[b]);
                if (a == b) inverse[a, a] = -product;
                else if (a > b) inverse[m + a, b] = inverse[b, m + a] = product;
            }
        }

        if (Solve(inverse, Identity(2 * m)) is { } middle) _middle = middle;
        else Forget();
    }

    /// <summary>The largest component of the step to the projected steepest-descent point.</summary>
    private double ProjectedGradient(double[] x, double[] gradient)
    {
        double largest = 0;
        for (int i = 0; i < _n; i++)
        {
            double g = gradient[i];
            if (g < 0) g = Math.Max(x[i] - _upper[i], g);
            else g = Math.Min(x[i] - _lower[i], g);
            largest = Math.Max(largest, Math.Abs(g));
        }

        return largest;
    }

    private double LongestStep(double[] x, double[] direction, int iteration)
    {
        double longest = 1e10;
        if (!_bounded) return longest;
        if (iteration == 0) return 1;
        for (int i = 0; i < _n; i++)
        {
            double d = direction[i], bound = d < 0 ? _lower[i] : _upper[i];
            if (d == 0 || double.IsInfinity(bound)) continue;
            double room = bound - x[i];
            if (d < 0 ? room >= 0 : room <= 0) longest = 0;
            else if (d * longest < room == d < 0) longest = room / d;
        }

        return longest;
    }

    /// <summary>
    /// The minimum of the quadratic model: first along the projected steepest-descent path, then over the variables that
    /// are free there. Null when the model has broken down.
    /// </summary>
    private double[]? Target(double[] x, double[] gradient)
    {
        int m = _steps.Count;
        var point = (double[])x.Clone();
        var correction = new double[2 * m];
        var free = Enumerable.Range(0, _n).ToArray();
        if (_bounded)
        {
            if (!TryCauchyPoint(x, gradient, point, correction)) return null;
            free = free.Where(i => point[i] != _lower[i] && point[i] != _upper[i]
                || (point[i] == x[i] && !AtBlockingBound(x, gradient, i))).ToArray();
        }

        if (m == 0)
        {
            if (!_bounded) for (int i = 0; i < _n; i++) point[i] = x[i] - gradient[i];
            return point;
        }

        if (free.Length == 0) return point;

        // The gradient of the model at the point, over the free variables.
        var weighted = Multiply(_middle, correction);
        var residual = new double[free.Length];
        for (int k = 0; k < free.Length; k++)
        {
            int i = free[k];
            double wmc = 0;
            for (int a = 0; a < m; a++)
                wmc += (_changes[a][i] * weighted[a]) + (_theta * _steps[a][i] * weighted[m + a]);
            residual[k] = -gradient[i] - (_theta * (point[i] - x[i])) + wmc;
        }

        // (theta I - W M W')^-1 r = r / theta + W (I - M W'W / theta)^-1 M W'r / theta^2.
        var projected = new double[2 * m];
        var gram = new double[2 * m, 2 * m];
        var row = new double[2 * m];
        for (int k = 0; k < free.Length; k++)
        {
            int i = free[k];
            for (int a = 0; a < m; a++)
            {
                row[a] = _changes[a][i];
                row[m + a] = _theta * _steps[a][i];
            }

            for (int a = 0; a < 2 * m; a++)
            {
                projected[a] += row[a] * residual[k];
                for (int b = 0; b <= a; b++) gram[a, b] += row[a] * row[b];
            }
        }

        var system = new double[2 * m, 2 * m];
        var rhs = new double[2 * m, 1];
        var transformed = Multiply(_middle, projected);
        for (int a = 0; a < 2 * m; a++)
        {
            rhs[a, 0] = transformed[a];
            for (int b = 0; b < 2 * m; b++)
            {
                double sum = 0;
                for (int c = 0; c < 2 * m; c++) sum += _middle[a, c] * (c >= b ? gram[c, b] : gram[b, c]);
                system[a, b] = (a == b ? 1 : 0) - (sum / _theta);
            }
        }

        if (Solve(system, rhs) is not { } solution) return null;
        var move = new double[free.Length];
        for (int k = 0; k < free.Length; k++)
        {
            int i = free[k];
            double sum = 0;
            for (int a = 0; a < m; a++)
                sum += (_changes[a][i] * solution[a, 0]) + (_theta * _steps[a][i] * solution[m + a, 0]);
            move[k] = (residual[k] / _theta) + (sum / (_theta * _theta));
        }

        // Project the minimum onto the bounds; when that no longer goes downhill, stop at the first bound instead.
        var end = (double[])point.Clone();
        bool blocked = false;
        for (int k = 0; k < free.Length; k++)
        {
            int i = free[k];
            double wanted = point[i] + move[k];
            end[i] = Math.Min(Math.Max(wanted, _lower[i]), _upper[i]);
            blocked |= end[i] == _lower[i] || end[i] == _upper[i];
        }

        if (!blocked) return end;
        double slope = 0;
        for (int i = 0; i < _n; i++) slope += (end[i] - x[i]) * gradient[i];
        if (slope <= 0) return end;

        double share = 1;
        int first = -1;
        for (int k = 0; k < free.Length; k++)
        {
            int i = free[k];
            double bound = move[k] < 0 ? _lower[i] : _upper[i];
            if (move[k] == 0 || double.IsInfinity(bound)) continue;
            double room = bound - point[i];
            double candidate = move[k] < 0
                ? room >= 0 ? 0 : move[k] * share < room ? room / move[k] : share
                : room <= 0 ? 0 : move[k] * share > room ? room / move[k] : share;
            if (candidate < share)
            {
                share = candidate;
                first = k;
            }
        }

        for (int k = 0; k < free.Length; k++)
        {
            int i = free[k];
            if (k == first) point[i] = move[k] > 0 ? _upper[i] : _lower[i];
            else point[i] += share * move[k];
        }

        return point;
    }

    private bool AtBlockingBound(double[] x, double[] gradient, int i)
        => _lower[i] == _upper[i] || (x[i] <= _lower[i] && gradient[i] >= 0) || (x[i] >= _upper[i] && gradient[i] <= 0);

    /// <summary>The first minimum of the model along the projected steepest-descent path.</summary>
    private bool TryCauchyPoint(double[] x, double[] gradient, double[] point, double[] correction)
    {
        int m = _steps.Count;
        var direction = new double[_n];
        var projection = new double[2 * m];
        var breaks = new List<(double Time, int Variable)>();
        double slope = 0;
        for (int i = 0; i < _n; i++)
        {
            if (AtBlockingBound(x, gradient, i)) continue;
            double d = -gradient[i];
            if (d == 0) continue;
            direction[i] = d;
            slope -= d * d;
            for (int a = 0; a < m; a++)
            {
                projection[a] += _changes[a][i] * d;
                projection[m + a] += _theta * _steps[a][i] * d;
            }

            double bound = d < 0 ? _lower[i] : _upper[i];
            if (!double.IsInfinity(bound)) breaks.Add(((bound - x[i]) / d, i));
        }

        if (slope == 0) return true;
        double curvature = -_theta * slope;
        double original = curvature;
        if (m > 0) curvature -= Dot(projection, Multiply(_middle, projection));
        double step = -slope / curvature, passed = 0;
        breaks.Sort();
        var row = new double[2 * m];
        int moving = direction.Count(d => d != 0);
        bool allBounded = false;
        foreach (var (time, variable) in breaks)
        {
            double interval = time - passed;
            if (step < interval) break;
            passed = time;
            double d = direction[variable];
            direction[variable] = 0;
            point[variable] = d > 0 ? _upper[variable] : _lower[variable];
            double distance = point[variable] - x[variable];
            moving--;
            for (int a = 0; a < 2 * m; a++) correction[a] += interval * projection[a];
            if (moving == 0)
            {
                step = interval;
                allBounded = true;
                break;
            }

            slope = slope + (interval * curvature) + (d * d) - (_theta * d * distance);
            curvature -= _theta * d * d;
            if (m > 0)
            {
                for (int a = 0; a < m; a++)
                {
                    row[a] = _changes[a][variable];
                    row[m + a] = _theta * _steps[a][variable];
                }

                var weighted = Multiply(_middle, row);
                slope += d * Dot(correction, weighted);
                curvature += (2 * d * Dot(projection, weighted)) - (d * d * Dot(row, weighted));
                for (int a = 0; a < 2 * m; a++) projection[a] -= d * row[a];
            }

            curvature = Math.Max(Epsilon * original, curvature);
            step = -slope / curvature;
            if (double.IsNaN(step)) return false;
        }

        if (allBounded) return true;
        step = Math.Max(step, 0);
        passed += step;
        for (int i = 0; i < _n; i++)
            if (direction[i] != 0) point[i] = x[i] + (passed * direction[i]);
        for (int a = 0; a < 2 * m; a++) correction[a] += step * projection[a];
        return true;
    }

    private static double Dot(double[] a, double[] b)
    {
        double sum = 0;
        for (int i = 0; i < a.Length; i++) sum += a[i] * b[i];
        return sum;
    }

    private static double[] Multiply(double[,] matrix, double[] vector)
    {
        var result = new double[vector.Length];
        for (int a = 0; a < result.Length; a++)
            for (int b = 0; b < result.Length; b++) result[a] += matrix[a, b] * vector[b];
        return result;
    }

    private static double[,] Identity(int size)
    {
        var identity = new double[size, size];
        for (int a = 0; a < size; a++) identity[a, a] = 1;
        return identity;
    }

    /// <summary>Solves A X = B by elimination with row exchanges; null when A is singular.</summary>
    private static double[,]? Solve(double[,] matrix, double[,] rhs)
    {
        int size = matrix.GetLength(0), columns = rhs.GetLength(1);
        for (int c = 0; c < size; c++)
        {
            int pivot = c;
            for (int r = c + 1; r < size; r++)
                if (Math.Abs(matrix[r, c]) > Math.Abs(matrix[pivot, c])) pivot = r;
            if (!(Math.Abs(matrix[pivot, c]) > 0)) return null;
            for (int k = 0; k < size && pivot != c; k++) (matrix[c, k], matrix[pivot, k]) = (matrix[pivot, k], matrix[c, k]);
            for (int k = 0; k < columns && pivot != c; k++) (rhs[c, k], rhs[pivot, k]) = (rhs[pivot, k], rhs[c, k]);
            for (int r = c + 1; r < size; r++)
            {
                double factor = matrix[r, c] / matrix[c, c];
                if (factor == 0) continue;
                for (int k = c; k < size; k++) matrix[r, k] -= factor * matrix[c, k];
                for (int k = 0; k < columns; k++) rhs[r, k] -= factor * rhs[c, k];
            }
        }

        for (int c = size - 1; c >= 0; c--)
        {
            for (int k = 0; k < columns; k++)
            {
                double value = rhs[c, k];
                for (int j = c + 1; j < size; j++) value -= matrix[c, j] * rhs[j, k];
                rhs[c, k] = value / matrix[c, c];
            }
        }

        return rhs;
    }

    /// <summary>The line search of Moré and Thuente (1994) for sufficient decrease and a small enough slope.</summary>
    private sealed class LineSearch
    {
        private const double Decrease = 1e-3;
        private const double Curvature = 0.9;
        private const double IntervalTolerance = 0.1;

        private readonly double _startValue;
        private readonly double _startSlope;
        private readonly double _longest;
        private bool _bracketed;
        private bool _firstStage = true;
        private double _width;
        private double _previousWidth;
        private double _low;
        private double _high;
        private (double Step, double Value, double Slope) _best;
        private (double Step, double Value, double Slope) _other;

        public LineSearch(double value, double slope, double step, double longest)
        {
            _startValue = value;
            _startSlope = slope;
            _longest = longest;
            _width = longest;
            _previousWidth = 2 * longest;
            _best = _other = (0, value, slope);
            _high = 5 * step;
            Step = step;
        }

        /// <summary>The step to try next, or the final one.</summary>
        public double Step { get; private set; }

        /// <summary>Whether the search ends at the current step; otherwise it chooses the next one.</summary>
        public bool Finishes(double value, double slope)
        {
            double test = Decrease * _startSlope, limit = _startValue + (Step * test);
            if (_firstStage && value <= limit && slope >= 0) _firstStage = false;
            if (_bracketed && (Step <= _low || Step >= _high || _high - _low <= IntervalTolerance * _high)) return true;
            if (Step == _longest && value <= limit && slope <= test) return true;
            if (Step == 0 && (value > limit || slope >= test)) return true;
            if (value <= limit && Math.Abs(slope) <= Curvature * -_startSlope) return true;

            if (_firstStage && value <= _best.Value && value > limit)
            {
                _best = Shift(_best, -test);
                _other = Shift(_other, -test);
                Update(value - (Step * test), slope - test);
                _best = Shift(_best, test);
                _other = Shift(_other, test);
            }
            else
            {
                Update(value, slope);
            }

            if (_bracketed)
            {
                if (Math.Abs(_other.Step - _best.Step) >= 0.66 * _previousWidth)
                    Step = _best.Step + (0.5 * (_other.Step - _best.Step));
                _previousWidth = _width;
                _width = Math.Abs(_other.Step - _best.Step);
                _low = Math.Min(_best.Step, _other.Step);
                _high = Math.Max(_best.Step, _other.Step);
            }
            else
            {
                _low = Step + (1.1 * (Step - _best.Step));
                _high = Step + (4 * (Step - _best.Step));
            }

            Step = Math.Min(Math.Max(Step, 0), _longest);
            if (_bracketed && (Step <= _low || Step >= _high || _high - _low <= IntervalTolerance * _high)) Step = _best.Step;
            return false;
        }

        private static (double, double, double) Shift((double Step, double Value, double Slope) end, double slope)
            => (end.Step, end.Value + (end.Step * slope), end.Slope + slope);

        /// <summary>Takes the trial into the interval and interpolates the next step from it.</summary>
        private void Update(double value, double slope)
        {
            var (x, fx, dx) = _best;
            double step = Step, next;
            bool turned = Math.Sign(slope) * Math.Sign(dx) < 0;
            if (value > fx)
            {
                double theta = (3 * (fx - value) / (step - x)) + dx + slope;
                double gamma = Root(theta, dx, slope, false) * (step < x ? -1 : 1);
                double ratio = (gamma - dx + theta) / (gamma - dx + gamma + slope);
                double cubic = x + (ratio * (step - x));
                double quadratic = x + (dx / (((fx - value) / (step - x)) + dx) / 2 * (step - x));
                next = Math.Abs(cubic - x) <= Math.Abs(quadratic - x) ? cubic : cubic + ((quadratic - cubic) / 2);
                _bracketed = true;
            }
            else if (turned)
            {
                double theta = (3 * (fx - value) / (step - x)) + dx + slope;
                double gamma = Root(theta, dx, slope, false) * (step > x ? -1 : 1);
                double ratio = (gamma - slope + theta) / (gamma - slope + gamma + dx);
                double cubic = step + (ratio * (x - step));
                double secant = step + (slope / (slope - dx) * (x - step));
                next = Math.Abs(cubic - step) > Math.Abs(secant - step) ? cubic : secant;
                _bracketed = true;
            }
            else if (Math.Abs(slope) < Math.Abs(dx))
            {
                double theta = (3 * (fx - value) / (step - x)) + dx + slope;
                double gamma = Root(theta, dx, slope, true) * (step > x ? -1 : 1);
                double ratio = (gamma - slope + theta) / (gamma + (dx - slope) + gamma);
                double cubic = ratio < 0 && gamma != 0 ? step + (ratio * (x - step)) : step > x ? _high : _low;
                double secant = step + (slope / (slope - dx) * (x - step));
                bool cubicCloser = Math.Abs(cubic - step) < Math.Abs(secant - step);
                if (_bracketed)
                {
                    next = cubicCloser ? cubic : secant;
                    double limit = step + (0.66 * (_other.Step - step));
                    next = step > x ? Math.Min(limit, next) : Math.Max(limit, next);
                }
                else
                {
                    next = Math.Abs(cubic - step) > Math.Abs(secant - step) ? cubic : secant;
                    next = Math.Max(_low, Math.Min(_high, next));
                }
            }
            else if (_bracketed)
            {
                var (y, fy, dy) = _other;
                double theta = (3 * (value - fy) / (y - step)) + dy + slope;
                double gamma = Root(theta, dy, slope, false) * (step > y ? -1 : 1);
                double ratio = (gamma - slope + theta) / (gamma - slope + gamma + dy);
                next = step + (ratio * (y - step));
            }
            else
            {
                next = step > x ? _high : _low;
            }

            if (value > fx)
            {
                _other = (step, value, slope);
            }
            else
            {
                if (turned) _other = _best;
                _best = (step, value, slope);
            }

            Step = next;
        }

        private static double Root(double theta, double first, double second, bool atLeastZero)
        {
            double scale = Math.Max(Math.Abs(theta), Math.Max(Math.Abs(first), Math.Abs(second)));
            double square = (theta / scale * (theta / scale)) - (first / scale * (second / scale));
            return scale * Math.Sqrt(atLeastZero ? Math.Max(0, square) : square);
        }
    }
}
