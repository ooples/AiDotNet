namespace AiDotNet.Helpers;

/// <summary>
/// Limited-memory BFGS for a smooth objective under simple bounds (<c>lower[i] &lt;= x[i] &lt;= upper[i]</c>), in
/// the projected form: the quasi-Newton direction is built over the variables that are free to move, every trial
/// point is projected back into the box, and a backtracking (Armijo) search along that projected path accepts the
/// step. This is the problem SciPy's L-BFGS-B solves (statsmodels fits exponential smoothing with it).
/// </summary>
/// <remarks>
/// <para>
/// Every buffer is allocated once per instance and reused by each call to <see cref="Minimize"/>, so a minimization
/// allocates nothing per iteration; the objective writes its gradient into the array it is handed.
/// </para>
/// <para>
/// The variables are optimized in scaled units, <c>x = scale * z</c>: an objective whose variables differ by orders
/// of magnitude (smoothing factors in [0, 1] beside a level in the hundreds) then starts from a well-conditioned
/// first step, as the curvature pairs do not exist yet.
/// </para>
/// </remarks>
internal sealed class BoundedLbfgsMinimizer
{
    /// <summary>The objective: returns f(x) and writes the gradient into the second argument.</summary>
    internal delegate double Objective(double[] x, double[] gradient);

    private const int Memory = 10;
    private const double Armijo = 1e-4;

    private readonly int _n;
    private readonly double[] _z, _zTrial, _x, _g, _gTrial, _d, _q, _alphaBuffer, _rho;
    private readonly double[][] _s, _y;
    private readonly bool[] _fixed;
    private readonly double[] _scale;
    private double _valueScale = 1.0;

    /// <summary>Creates a minimizer for problems with <paramref name="dimensions"/> variables.</summary>
    internal BoundedLbfgsMinimizer(int dimensions)
    {
        _n = dimensions;
        _z = new double[dimensions];
        _zTrial = new double[dimensions];
        _x = new double[dimensions];
        _g = new double[dimensions];
        _gTrial = new double[dimensions];
        _d = new double[dimensions];
        _q = new double[dimensions];
        _alphaBuffer = new double[Memory];
        _rho = new double[Memory];
        _s = new double[Memory][];
        _y = new double[Memory][];
        for (int k = 0; k < Memory; k++)
        {
            _s[k] = new double[dimensions];
            _y[k] = new double[dimensions];
        }

        _fixed = new bool[dimensions];
        _scale = new double[dimensions];
    }

    /// <summary>
    /// Minimizes <paramref name="objective"/> from <paramref name="start"/> inside the box; the solution is written
    /// into <paramref name="start"/>.
    /// </summary>
    /// <param name="objective">f and its gradient. A non-finite value marks a point the search must not accept.</param>
    /// <param name="start">The starting point (projected into the box first); receives the solution.</param>
    /// <param name="lower">The lower bounds (<see cref="double.NegativeInfinity"/> for none).</param>
    /// <param name="upper">The upper bounds (<see cref="double.PositiveInfinity"/> for none).</param>
    /// <param name="scale">The typical size of a move in each variable; positive.</param>
    /// <param name="maxIterations">The most quasi-Newton steps.</param>
    /// <param name="relativeTolerance">
    /// Stop when a step lowers f by no more than this fraction of |f| (SciPy's <c>factr * eps</c>).
    /// </param>
    /// <param name="gradientTolerance">
    /// Stop when every projected gradient component (in scaled units) is below this times <c>max(1, |f|)</c>.
    /// </param>
    /// <param name="valueScale">
    /// The typical size of f (positive). The search runs on f / valueScale, so its stopping rules mean the same for
    /// a series measured in millionths as for one measured in millions; the returned value is in f's own units.
    /// </param>
    /// <param name="onIteration">Called with f after every accepted step; returning false stops the search. Null for none.</param>
    /// <param name="meetsTolerance">Optional replacement for the projected-gradient test. Receives the current
    /// point and gradient in scaled coordinates. Both arrays belong to the minimizer and must be read only.</param>
    /// <returns>f at the solution.</returns>
    internal double Minimize(
        Objective objective, double[] start, double[] lower, double[] upper, double[] scale,
        int maxIterations = 1000, double relativeTolerance = 1e-15, double gradientTolerance = 1e-12,
        double valueScale = 1.0,
        Func<double, bool>? onIteration = null,
        Func<double[], double[], bool>? meetsTolerance = null)
    {
        int n = _n;
        if (start.Length != n || lower.Length != n || upper.Length != n || scale.Length != n)
        {
            throw new ArgumentException("The start, bounds and scales must all have the minimizer's dimension.");
        }

        // A scale that is not a positive finite number (a series whose spread overflowed, say) would turn the
        // variable into 0 * infinity; such a variable is moved in its own units instead.
        for (int i = 0; i < n; i++)
        {
            double s = scale[i];
            _scale[i] = s > 0.0 && !double.IsInfinity(s) && !double.IsNaN(s) ? s : 1.0;
            _z[i] = Clamp(start[i], lower[i], upper[i]) / _scale[i];
        }

        scale = _scale;
        _valueScale = valueScale > 0.0 && !double.IsInfinity(valueScale) && !double.IsNaN(valueScale) ? valueScale : 1.0;

        BuildCancellation.ThrowIfRequested();
        double f = Evaluate(objective, _z, _g, scale, lower, upper);
        if (!IsFinite(f))
        {
            // Nothing finite to improve on: the start is left as it was given.
            return f * _valueScale;
        }

        int stored = 0, newest = -1;
        for (int iteration = 0; iteration < maxIterations; iteration++)
        {
            BuildCancellation.ThrowIfRequested();
            // Projected gradient (in z units) and the variables held at a bound by a gradient pushing outward.
            double largest = 0.0;
            for (int i = 0; i < n; i++)
            {
                double lo = lower[i] / scale[i], hi = upper[i] / scale[i];
                if (meetsTolerance is null)
                {
                    double moved = Clamp(_z[i] - _g[i], lo, hi) - _z[i];
                    largest = Math.Max(largest, Math.Abs(moved));
                }
                _fixed[i] = (_z[i] <= lo && _g[i] > 0.0) || (_z[i] >= hi && _g[i] < 0.0);
            }

            if (meetsTolerance?.Invoke(_z, _g) ?? (largest <= gradientTolerance * Math.Max(1.0, Math.Abs(f))))
            {
                break;
            }

            BuildDirection(stored, newest);
            double slope = 0.0;
            for (int i = 0; i < n; i++) slope += _g[i] * _d[i];
            if (!(slope < 0.0))
            {
                // The curvature pairs no longer give a descent direction: forget them and go downhill.
                stored = 0;
                newest = -1;
                for (int i = 0; i < n; i++) _d[i] = _fixed[i] ? 0.0 : -_g[i];
            }

            // The first step has no curvature information, so it is kept to unit length in scaled units.
            double step = 1.0;
            if (stored == 0)
            {
                double norm = 0.0;
                for (int i = 0; i < n; i++) norm += _d[i] * _d[i];
                norm = Math.Sqrt(norm);
                if (norm > 1.0) step = 1.0 / norm;
            }

            double fTrial = double.PositiveInfinity;
            bool accepted = false;
            for (int attempt = 0; attempt < 60; attempt++)
            {
                double decrease = 0.0;
                for (int i = 0; i < n; i++)
                {
                    double lo = lower[i] / scale[i], hi = upper[i] / scale[i];
                    _zTrial[i] = Clamp(_z[i] + step * _d[i], lo, hi);
                    decrease += _g[i] * (_zTrial[i] - _z[i]);
                }

                // Projection can turn a descent direction uphill once a coordinate is clipped; such a trial is
                // never accepted, whatever the Armijo test says.
                if (!(decrease < 0.0))
                {
                    step *= 0.5;
                    continue;
                }

                fTrial = Evaluate(objective, _zTrial, _gTrial, scale, lower, upper);
                if (IsFinite(fTrial) && fTrial <= f + Armijo * decrease)
                {
                    accepted = true;
                    break;
                }

                step *= 0.5;
            }

            if (!accepted)
            {
                if (stored == 0) break;

                // A stale quasi-Newton model; start it again from steepest descent.
                stored = 0;
                newest = -1;
                continue;
            }

            // Curvature pair, kept only when it is positive (the BFGS update then stays positive definite).
            // It is tested before it is written, so a rejected pair never overwrites a live one.
            double sy = 0.0, yy = 0.0;
            for (int i = 0; i < n; i++)
            {
                double s = _zTrial[i] - _z[i];
                double yv = _gTrial[i] - _g[i];
                sy += s * yv;
                yy += yv * yv;
            }

            if (sy > 1e-12 * yy && sy > 0.0)
            {
                int slot = (newest + 1) % Memory;
                for (int i = 0; i < n; i++)
                {
                    _s[slot][i] = _zTrial[i] - _z[i];
                    _y[slot][i] = _gTrial[i] - _g[i];
                }

                _rho[slot] = 1.0 / sy;
                newest = slot;
                stored = Math.Min(stored + 1, Memory);
            }

            double previous = f;
            Array.Copy(_zTrial, _z, n);
            Array.Copy(_gTrial, _g, n);
            f = fTrial;
            if (onIteration is not null && !onIteration(f * _valueScale)) break;
            if (previous - f <= relativeTolerance * Math.Max(Math.Max(Math.Abs(previous), Math.Abs(f)), 1e-300))
            {
                break;
            }
        }

        ToUnscaled(_z, scale, lower, upper, start);
        return f * _valueScale;
    }

    /// <summary>
    /// The two-loop recursion applied to the gradient over the free variables: <c>d = -H g</c>, with the held
    /// variables left where they are.
    /// </summary>
    private void BuildDirection(int stored, int newest)
    {
        int n = _n;
        for (int i = 0; i < n; i++) _q[i] = _fixed[i] ? 0.0 : _g[i];

        for (int back = 0; back < stored; back++)
        {
            int k = (newest - back + Memory) % Memory;
            double dot = 0.0;
            for (int i = 0; i < n; i++) if (!_fixed[i]) dot += _s[k][i] * _q[i];
            double a = _rho[k] * dot;
            _alphaBuffer[k] = a;
            for (int i = 0; i < n; i++) if (!_fixed[i]) _q[i] -= a * _y[k][i];
        }

        double gammaScale = 1.0;
        if (stored > 0)
        {
            double sy = 0.0, yy = 0.0;
            for (int i = 0; i < n; i++)
            {
                if (_fixed[i]) continue;
                sy += _s[newest][i] * _y[newest][i];
                yy += _y[newest][i] * _y[newest][i];
            }

            if (sy > 0.0 && yy > 0.0) gammaScale = sy / yy;
        }

        for (int i = 0; i < n; i++) _q[i] *= gammaScale;

        for (int forward = stored - 1; forward >= 0; forward--)
        {
            int k = (newest - forward + Memory) % Memory;
            double dot = 0.0;
            for (int i = 0; i < n; i++) if (!_fixed[i]) dot += _y[k][i] * _q[i];
            double b = _rho[k] * dot;
            for (int i = 0; i < n; i++) if (!_fixed[i]) _q[i] += _s[k][i] * (_alphaBuffer[k] - b);
        }

        for (int i = 0; i < n; i++) _d[i] = _fixed[i] ? 0.0 : -_q[i];
    }

    // f at x = scale * z, with the gradient taken to z units (the chain rule multiplies by the scale).
    private double Evaluate(Objective objective, double[] z, double[] gradient, double[] scale, double[] lower, double[] upper)
    {
        ToUnscaled(z, scale, lower, upper, _x);
        double f = objective(_x, gradient) / _valueScale;
        for (int i = 0; i < _n; i++) gradient[i] *= scale[i] / _valueScale;
        return f;
    }

    // x = scale * z, clamped so the rounding of the scaling cannot step outside the box.
    private static void ToUnscaled(double[] z, double[] scale, double[] lower, double[] upper, double[] x)
    {
        for (int i = 0; i < z.Length; i++) x[i] = Clamp(z[i] * scale[i], lower[i], upper[i]);
    }

    private static double Clamp(double value, double lo, double hi) => value < lo ? lo : value > hi ? hi : value;

    private static bool IsFinite(double value) => !double.IsNaN(value) && !double.IsInfinity(value);
}
