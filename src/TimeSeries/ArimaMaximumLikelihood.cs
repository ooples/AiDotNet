namespace AiDotNet.TimeSeries;

/// <summary>
/// Exact Gaussian maximum likelihood for the multiplicative seasonal ARMA model of a differenced series, the
/// estimator <c>statsmodels</c>' <c>SARIMAX</c> and <c>ARIMA</c> use by default, and the forecast from the
/// filtered state that goes with it.
/// </summary>
/// <remarks>
/// <para>
/// The model of the (differenced) series <c>w</c> is
/// <c>φ(L) Φ(L^s) (w[t] - μ) = θ(L) Θ(L^s) e[t]</c>, with <c>φ(L) = 1 - φ_1 L - … - φ_p L^p</c>,
/// <c>Φ(L^s) = 1 - Φ_1 L^s - … - Φ_P L^(Ps)</c>, <c>θ(L) = 1 + θ_1 L + …</c> and <c>Θ(L^s) = 1 + Θ_1 L^s + …</c>.
/// Its likelihood is evaluated exactly by the Kalman filter on Harvey's state-space form, started from the
/// stationary distribution of the state. The innovation variance is concentrated out and the mean is profiled
/// out by generalised least squares (filtering the series and a column of ones with the same gains), so the
/// optimiser searches only the coefficients. Those are searched in an unconstrained space mapped onto the
/// stationary (and, for the moving-average polynomials, invertible) region through the partial autocorrelations
/// (Monahan 1984), as <c>statsmodels</c> does.
/// </para>
/// <para>
/// Differencing before the fit gives the same optimum as <c>statsmodels</c>' diffuse treatment of the integrated
/// states: the diffuse likelihood of the levels is the likelihood of the differences.
/// </para>
/// </remarks>
internal static class ArimaMaximumLikelihood
{
    // Steps between a central difference's two evaluation points, relative to the parameter's magnitude.
    private const double GradientStep = 1e-5;

    // Iterations of the doubling recursion for the stationary state covariance.
    private const int MaxDoublings = 80;

    /// <summary>A fitted multiplicative seasonal ARMA model.</summary>
    internal sealed class Result
    {
        internal double[] Ar { get; set; } = Array.Empty<double>();
        internal double[] SeasonalAr { get; set; } = Array.Empty<double>();
        internal double[] Ma { get; set; } = Array.Empty<double>();
        internal double[] SeasonalMa { get; set; } = Array.Empty<double>();

        /// <summary>The intercept <c>c = μ φ(1) Φ(1)</c> of the recursion <c>w[t] = c + Σ a_k w[t-k] + …</c>.</summary>
        internal double Constant { get; set; }

        /// <summary>The maximised log-likelihood.</summary>
        internal double LogLikelihood { get; set; }
    }

    /// <summary>
    /// The lag polynomial product of a regular and a seasonal polynomial, as recursion coefficients for lags
    /// <c>1 … p + P s</c>. With <paramref name="autoregressive"/> the polynomials are <c>1 - Σ c L^k</c> and the
    /// result is the <c>a</c> of <c>1 - Σ a_k L^k</c>; otherwise they are <c>1 + Σ c L^k</c> and the result is the
    /// <c>b</c> of <c>1 + Σ b_k L^k</c>.
    /// </summary>
    internal static double[] Expand(double[] regular, double[] seasonal, int period, bool autoregressive)
    {
        if (period < 2) seasonal = Array.Empty<double>();
        int degree = regular.Length + seasonal.Length * Math.Max(period, 0);
        double sign = autoregressive ? -1.0 : 1.0;
        var first = new double[regular.Length + 1];
        first[0] = 1.0;
        for (int i = 0; i < regular.Length; i++) first[i + 1] = sign * regular[i];

        var product = new double[degree + 1];
        for (int j = 0; j <= seasonal.Length; j++)
        {
            double seasonalCoefficient = j == 0 ? 1.0 : sign * seasonal[j - 1];
            for (int i = 0; i < first.Length; i++) product[i + j * period] += first[i] * seasonalCoefficient;
        }

        var coefficients = new double[degree];
        for (int k = 1; k <= degree; k++) coefficients[k - 1] = sign * product[k];
        return coefficients;
    }

    /// <summary>
    /// The lags the product of a regular polynomial of degree <paramref name="count"/> and a seasonal one of
    /// <paramref name="seasonalCount"/> terms can reach: every <c>i + j s</c> with <c>0 ≤ i ≤ count</c>,
    /// <c>0 ≤ j ≤ seasonalCount</c>, except 0.
    /// </summary>
    internal static int[] ProductLags(int count, int seasonalCount, int period)
    {
        if (period < 2) seasonalCount = 0;
        var lags = new SortedSet<int>();
        for (int j = 0; j <= seasonalCount; j++)
        {
            for (int i = 0; i <= count; i++)
            {
                int lag = i + j * period;
                if (lag > 0) lags.Add(lag);
            }
        }

        return lags.ToArray();
    }

    /// <summary>
    /// Fits the model by exact maximum likelihood, starting from the given coefficients (a consistent first
    /// estimate such as the Hannan-Rissanen fit) and from zero, and keeping the better optimum. Returns null when
    /// the likelihood cannot be evaluated (a constant series, or fewer values than parameters).
    /// </summary>
    internal static Result? Fit(
        double[] w, double[] startAr, double[] startSeasonalAr, double[] startMa, double[] startSeasonalMa,
        int period, bool constant, int maxIterations, double tolerance)
    {
        int p = startAr.Length, sp = period >= 2 ? startSeasonalAr.Length : 0;
        int q = startMa.Length, sq = period >= 2 ? startSeasonalMa.Length : 0;
        int parameters = p + sp + q + sq;
        if (w.Length <= parameters + (constant ? 1 : 0) + 1) return null;

        var layout = new Layout(p, sp, q, sq, period);
        Func<double[], double> objective = u => -Evaluate(layout, u, w, constant, out _) / w.Length;

        var starts = new List<double[]>
        {
            layout.Unconstrain(startAr, startSeasonalAr.Take(sp).ToArray(), startMa, startSeasonalMa.Take(sq).ToArray()),
            new double[parameters],
        };

        double[]? best = null;
        double bestValue = double.PositiveInfinity;
        foreach (double[] start in starts)
        {
            if (!IsFinite(objective(start))) continue;
            double[] candidate = parameters == 0 ? start : Minimize(objective, start, Math.Max(1, maxIterations), tolerance);
            double value = objective(candidate);
            if (IsFinite(value) && value < bestValue)
            {
                bestValue = value;
                best = candidate;
            }
        }

        if (best is null) return null;

        double logLikelihood = Evaluate(layout, best, w, constant, out double mean);
        var (ar, seasonalAr, ma, seasonalMa) = layout.Constrain(best);
        double arSum = Expand(ar, seasonalAr, period, autoregressive: true).Sum();
        return new Result
        {
            Ar = ar,
            SeasonalAr = seasonalAr,
            Ma = ma,
            SeasonalMa = seasonalMa,
            Constant = constant ? mean * (1.0 - arSum) : 0.0,
            LogLikelihood = logLikelihood,
        };
    }

    /// <summary>
    /// Fits a seasonal ARIMA model to the differenced series <paramref name="w"/>: the Hannan-Rissanen regression
    /// gives the first estimate, exact maximum likelihood the fit. When the likelihood cannot be maximised (too
    /// few values, a constant series) the Hannan-Rissanen fit is kept.
    /// </summary>
    /// <returns>The regular and seasonal coefficients, the intercept, and the recursion they compose to.</returns>
    internal static (double[] Ar, double[] SeasonalAr, double[] Ma, double[] SeasonalMa, double Constant, ArmaFit Recursion) FitSeasonal(
        double[] w, int p, int q, int seasonalP, int seasonalQ, int period, bool constant, int maxIterations, double tolerance)
    {
        if (period < 2)
        {
            seasonalP = 0;
            seasonalQ = 0;
        }

        ArmaFit first = ArimaEstimation.FitArma(
            w,
            ArimaEstimation.Lags(p, seasonalP, period),
            ArimaEstimation.Lags(q, seasonalQ, period),
            constant,
            maxIterations,
            tolerance);
        double[] ar = first.Ar.Take(p).ToArray();
        double[] seasonalAr = first.Ar.Skip(p).ToArray();
        double[] ma = first.Ma.Take(q).ToArray();
        double[] seasonalMa = first.Ma.Skip(q).ToArray();
        double intercept = first.Constant;

        Result? fit = Fit(w, ar, seasonalAr, ma, seasonalMa, period, constant, maxIterations, tolerance);
        if (fit is not null)
        {
            ar = fit.Ar;
            seasonalAr = fit.SeasonalAr;
            ma = fit.Ma;
            seasonalMa = fit.SeasonalMa;
            intercept = fit.Constant;
        }

        ArmaFit recursion = ArimaEstimation.Compose(ar, seasonalAr, ma, seasonalMa, intercept, period);
        recursion.Residuals = ArimaEstimation.InnovationsOf(recursion, w);
        return (ar, seasonalAr, ma, seasonalMa, intercept, recursion);
    }

    /// <summary>
    /// Forecasts <paramref name="steps"/> values past the end of <paramref name="w"/> from the Kalman-filtered
    /// state, the exact minimum mean-square-error forecast of a stationary model. Returns null when the
    /// recursion is not stationary, where there is no stationary distribution to start the filter from.
    /// </summary>
    internal static double[]? Forecast(ArmaFit fit, double[] w, int steps)
    {
        var (a, b) = Dense(fit);
        double arSum = a.Sum();
        if (Math.Abs(1.0 - arSum) < 1e-10) return null;
        double mean = fit.Constant / (1.0 - arSum);
        var filter = new Filter(a, b);
        if (!filter.Initialise()) return null;

        var state = new double[filter.Dimension];
        var unused = new double[filter.Dimension];
        for (int t = 0; t < w.Length; t++)
        {
            if (!filter.Step(state, w[t] - mean, unused, 0.0, out _, out _, out _)) return null;
        }

        var forecast = new double[steps];
        for (int h = 0; h < steps; h++)
        {
            forecast[h] = mean + state[0];
            filter.Propagate(state);
        }

        return forecast;
    }

    // The concentrated (σ²) and profiled (μ) log-likelihood at unconstrained parameters u; NaN when it cannot be
    // evaluated.
    private static double Evaluate(Layout layout, double[] u, double[] w, bool constant, out double mean)
    {
        mean = 0.0;
        var (ar, seasonalAr, ma, seasonalMa) = layout.Constrain(u);
        double[] a = Expand(ar, seasonalAr, layout.Period, autoregressive: true);
        double[] b = Expand(ma, seasonalMa, layout.Period, autoregressive: false);
        var filter = new Filter(a, b);
        if (!filter.Initialise()) return double.NaN;

        int n = w.Length;
        var stateW = new double[filter.Dimension];
        var stateOne = new double[filter.Dimension];
        double sww = 0.0, s1w = 0.0, s11 = 0.0, logF = 0.0;
        for (int t = 0; t < n; t++)
        {
            if (!filter.Step(stateW, w[t], stateOne, constant ? 1.0 : 0.0, out double vw, out double v1, out double f))
            {
                return double.NaN;
            }

            sww += vw * vw / f;
            s1w += v1 * vw / f;
            s11 += v1 * v1 / f;
            logF += Math.Log(f);
        }

        double sum = sww;
        if (constant && s11 > 0.0)
        {
            mean = s1w / s11;
            sum = sww - s1w * mean;
        }

        double variance = sum / n;
        if (!(variance > 1e-300) || !IsFinite(variance)) return double.NaN;
        return -0.5 * n * (Math.Log(2.0 * Math.PI) + 1.0 + Math.Log(variance)) - 0.5 * logF;
    }

    // The recursion's AR and MA coefficients as dense arrays over lags 1 … max.
    private static (double[] Ar, double[] Ma) Dense(ArmaFit fit)
    {
        var a = new double[fit.ArLags.Length == 0 ? 0 : fit.ArLags.Max()];
        for (int i = 0; i < fit.ArLags.Length; i++) a[fit.ArLags[i] - 1] += fit.Ar[i];
        var b = new double[fit.MaLags.Length == 0 ? 0 : fit.MaLags.Max()];
        for (int i = 0; i < fit.MaLags.Length; i++) b[fit.MaLags[i] - 1] += fit.Ma[i];
        return (a, b);
    }

    // Quasi-Newton (BFGS) minimisation with central-difference gradients and a backtracking line search. Stops
    // when the largest gradient component falls below the tolerance, a step no longer lowers the objective, or
    // the iterations run out.
    private static double[] Minimize(Func<double[], double> f, double[] x0, int maxIterations, double tolerance)
    {
        int k = x0.Length;
        var x = (double[])x0.Clone();
        double fx = f(x);
        double[] g = Gradient(f, x);
        var h = Identity(k);
        double gradientTolerance = tolerance > 0.0 ? Math.Min(tolerance, 1e-5) * 1e-2 : 1e-7;
        for (int iteration = 0; iteration < maxIterations; iteration++)
        {
            if (MaxAbs(g) < gradientTolerance) break;

            var direction = new double[k];
            for (int i = 0; i < k; i++)
            {
                for (int j = 0; j < k; j++) direction[i] -= h[i, j] * g[j];
            }

            double slope = Dot(direction, g);
            if (!(slope < 0.0))
            {
                // Lost descent: restart from steepest descent.
                h = Identity(k);
                for (int i = 0; i < k; i++) direction[i] = -g[i];
                slope = Dot(direction, g);
            }

            // Keep a step within a few units of the transformed parameters.
            double length = MaxAbs(direction);
            double step = length > 2.0 ? 2.0 / length : 1.0;
            double[] next = x;
            double fNext = fx;
            bool moved = false;
            for (int attempt = 0; attempt < 60; attempt++)
            {
                next = new double[k];
                for (int i = 0; i < k; i++) next[i] = x[i] + step * direction[i];
                fNext = f(next);
                if (IsFinite(fNext) && fNext <= fx + 1e-4 * step * slope)
                {
                    moved = true;
                    break;
                }

                step *= 0.5;
            }

            if (!moved) break;

            double[] gNext = Gradient(f, next);
            var s = new double[k];
            var y = new double[k];
            for (int i = 0; i < k; i++)
            {
                s[i] = next[i] - x[i];
                y[i] = gNext[i] - g[i];
            }

            double improvement = fx - fNext;
            x = next;
            fx = fNext;
            g = gNext;

            double sy = Dot(s, y);
            if (sy > 1e-14)
            {
                // H ← (I - ρ s yᵀ) H (I - ρ y sᵀ) + ρ s sᵀ.
                double rho = 1.0 / sy;
                var hy = new double[k];
                for (int i = 0; i < k; i++)
                {
                    for (int j = 0; j < k; j++) hy[i] += h[i, j] * y[j];
                }

                double yhy = Dot(y, hy);
                for (int i = 0; i < k; i++)
                {
                    for (int j = 0; j < k; j++)
                    {
                        h[i, j] += -rho * (s[i] * hy[j] + hy[i] * s[j]) + (rho * rho * yhy + rho) * s[i] * s[j];
                    }
                }
            }

            if (improvement <= 1e-15 * Math.Max(1.0, Math.Abs(fx))) break;
        }

        return x;
    }

    private static double[] Gradient(Func<double[], double> f, double[] x)
    {
        var g = new double[x.Length];
        var probe = (double[])x.Clone();
        for (int i = 0; i < x.Length; i++)
        {
            double step = GradientStep * Math.Max(1.0, Math.Abs(x[i]));
            probe[i] = x[i] + step;
            double up = f(probe);
            probe[i] = x[i] - step;
            double down = f(probe);
            probe[i] = x[i];
            g[i] = (up - down) / (2.0 * step);
            if (!IsFinite(g[i])) g[i] = 0.0;
        }

        return g;
    }

    private static double[,] Identity(int k)
    {
        var m = new double[k, k];
        for (int i = 0; i < k; i++) m[i, i] = 1.0;
        return m;
    }

    private static double Dot(double[] x, double[] y)
    {
        double sum = 0.0;
        for (int i = 0; i < x.Length; i++) sum += x[i] * y[i];
        return sum;
    }

    private static double MaxAbs(double[] x)
    {
        double max = 0.0;
        foreach (double value in x) max = Math.Max(max, Math.Abs(value));
        return max;
    }

    private static bool IsFinite(double value) => !double.IsNaN(value) && !double.IsInfinity(value);

    // Maps between unconstrained parameters and stationary/invertible polynomial coefficients through partial
    // autocorrelations r = u / sqrt(1 + u²) and the Durbin-Levinson recursion.
    private sealed class Layout
    {
        private readonly int _p, _sp, _q, _sq;

        internal Layout(int p, int sp, int q, int sq, int period)
        {
            _p = p;
            _sp = sp;
            _q = q;
            _sq = sq;
            Period = period;
        }

        internal int Period { get; }

        internal (double[] Ar, double[] SeasonalAr, double[] Ma, double[] SeasonalMa) Constrain(double[] u)
        {
            int offset = 0;
            double[] ar = Stationary(u, ref offset, _p);
            double[] seasonalAr = Stationary(u, ref offset, _sp);
            double[] ma = Negate(Stationary(u, ref offset, _q));
            double[] seasonalMa = Negate(Stationary(u, ref offset, _sq));
            return (ar, seasonalAr, ma, seasonalMa);
        }

        internal double[] Unconstrain(double[] ar, double[] seasonalAr, double[] ma, double[] seasonalMa)
        {
            var u = new List<double>();
            u.AddRange(Unstationary(ar));
            u.AddRange(Unstationary(seasonalAr));
            u.AddRange(Unstationary(Negate(ma)));
            u.AddRange(Unstationary(Negate(seasonalMa)));
            return u.ToArray();
        }

        private static double[] Negate(double[] x) => x.Select(v => -v).ToArray();

        // φ of a stationary 1 - Σ φ_i L^i from partial autocorrelations.
        private static double[] Stationary(double[] u, ref int offset, int count)
        {
            var phi = new double[count];
            var previous = new double[count];
            for (int k = 0; k < count; k++)
            {
                double value = u[offset + k];
                double r = value / Math.Sqrt(1.0 + value * value);
                Array.Copy(phi, previous, k);
                for (int i = 0; i < k; i++) phi[i] = previous[i] - r * previous[k - 1 - i];
                phi[k] = r;
            }

            offset += count;
            return phi;
        }

        // The inverse of Stationary. A polynomial outside the stationary region has no preimage; its partial
        // autocorrelations are pulled inside the unit interval, so the search starts nearby.
        private static double[] Unstationary(double[] phi)
        {
            int count = phi.Length;
            var current = (double[])phi.Clone();
            var u = new double[count];
            for (int k = count - 1; k >= 0; k--)
            {
                double r = current[k];
                if (double.IsNaN(r)) r = 0.0;
                r = Math.Max(-0.99, Math.Min(0.99, r));
                u[k] = r / Math.Sqrt(1.0 - r * r);
                var lower = new double[k];
                double denominator = 1.0 - r * r;
                for (int i = 0; i < k; i++) lower[i] = (current[i] + r * current[k - 1 - i]) / denominator;
                current = lower;
            }

            return u;
        }
    }

    // The Kalman filter for w[t] = Z α[t], α[t+1] = T α[t] + R e[t] (Harvey's form: T is the companion matrix of
    // the AR coefficients, R = (1, b_1, …, b_{r-1})), with unit innovation variance. The gains do not depend on the
    // data, so two series can be filtered together; once the state covariance settles they are frozen.
    private sealed class Filter
    {
        private readonly double[] _a;
        private readonly double[] _r;
        private readonly double[,] _p;
        private readonly double[,] _scratch;
        private readonly double[] _gain;
        private bool _steady;
        private double _steadyF;

        internal Filter(double[] a, double[] b)
        {
            Dimension = Math.Max(Math.Max(a.Length, b.Length + 1), 1);
            _a = new double[Dimension];
            Array.Copy(a, _a, a.Length);
            _r = new double[Dimension];
            _r[0] = 1.0;
            Array.Copy(b, 0, _r, 1, b.Length);
            _p = new double[Dimension, Dimension];
            _scratch = new double[Dimension, Dimension];
            _gain = new double[Dimension];
        }

        internal int Dimension { get; }

        // The stationary state covariance, P = T P Tᵀ + R Rᵀ, by doubling: P ← P + A P Aᵀ, A ← A².
        internal bool Initialise()
        {
            int r = Dimension;
            var transition = new double[r, r];
            for (int i = 0; i < r; i++)
            {
                transition[i, 0] = _a[i];
                if (i + 1 < r) transition[i, i + 1] = 1.0;
            }

            for (int i = 0; i < r; i++)
            {
                for (int j = 0; j < r; j++) _p[i, j] = _r[i] * _r[j];
            }

            var temp = new double[r, r];
            var increment = new double[r, r];
            for (int iteration = 0; iteration < MaxDoublings; iteration++)
            {
                // increment = A P Aᵀ
                Multiply(transition, _p, temp, transposeRight: false);
                Multiply(temp, transition, increment, transposeRight: true);
                double change = 0.0, size = 0.0;
                for (int i = 0; i < r; i++)
                {
                    for (int j = 0; j < r; j++)
                    {
                        _p[i, j] += increment[i, j];
                        change = Math.Max(change, Math.Abs(increment[i, j]));
                        size = Math.Max(size, Math.Abs(_p[i, j]));
                    }
                }

                if (!IsFinite(size) || size > 1e12) return false;
                if (change <= 1e-15 * size) return true;

                Multiply(transition, transition, temp, transposeRight: false);
                Array.Copy(temp, transition, temp.Length);
            }

            return false;
        }

        // One filter step for two series sharing the gains: returns their innovations and the innovation variance,
        // and moves each state and the covariance to the next prediction.
        internal bool Step(double[] stateX, double x, double[] stateY, double y, out double vx, out double vy, out double f)
        {
            int r = Dimension;
            vx = x - stateX[0];
            vy = y - stateY[0];
            if (_steady)
            {
                f = _steadyF;
            }
            else
            {
                f = _p[0, 0];
                if (!(f > 0.0) || !IsFinite(f)) return false;

                // gain = T P[:,0] / f
                for (int i = 0; i < r; i++) _gain[i] = (_a[i] * _p[0, 0] + (i + 1 < r ? _p[i + 1, 0] : 0.0)) / f;
            }

            Advance(stateX, vx);
            Advance(stateY, vy);
            if (_steady) return true;

            // M = T P; P' = M Tᵀ + R Rᵀ - gain gainᵀ f
            for (int i = 0; i < r; i++)
            {
                for (int j = 0; j < r; j++) _scratch[i, j] = _a[i] * _p[0, j] + (i + 1 < r ? _p[i + 1, j] : 0.0);
            }

            double change = 0.0, size = 0.0;
            for (int i = 0; i < r; i++)
            {
                for (int j = 0; j < r; j++)
                {
                    double value = _scratch[i, 0] * _a[j] + (j + 1 < r ? _scratch[i, j + 1] : 0.0)
                        + _r[i] * _r[j] - _gain[i] * _gain[j] * f;
                    change = Math.Max(change, Math.Abs(value - _p[i, j]));
                    size = Math.Max(size, Math.Abs(value));
                    _p[i, j] = value;
                }
            }

            if (change <= 1e-14 * size)
            {
                _steady = true;
                _steadyF = _p[0, 0];
                for (int i = 0; i < r; i++) _gain[i] = (_a[i] * _p[0, 0] + (i + 1 < r ? _p[i + 1, 0] : 0.0)) / _steadyF;
            }

            return true;
        }

        // α ← T α, the forecast of the next state with no new observation.
        internal void Propagate(double[] state) => Advance(state, 0.0, useGain: false);

        private void Advance(double[] state, double innovation, bool useGain = true)
        {
            int r = Dimension;
            double first = state[0];
            for (int i = 0; i < r; i++)
            {
                double next = _a[i] * first + (i + 1 < r ? state[i + 1] : 0.0);
                if (useGain) next += _gain[i] * innovation;
                state[i] = next;
            }
        }

        private static void Multiply(double[,] left, double[,] right, double[,] result, bool transposeRight)
        {
            int r = left.GetLength(0);
            for (int i = 0; i < r; i++)
            {
                for (int j = 0; j < r; j++)
                {
                    double sum = 0.0;
                    for (int k = 0; k < r; k++) sum += left[i, k] * (transposeRight ? right[j, k] : right[k, j]);
                    result[i, j] = sum;
                }
            }
        }
    }
}
