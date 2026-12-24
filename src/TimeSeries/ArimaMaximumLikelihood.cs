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

    /// <summary>
    /// The largest state the exact filter is built with. Its initialisation multiplies r x r matrices, O(r³) work
    /// repeated for every likelihood evaluation, so past this size the exact fit is not attempted: <see cref="Fit"/>
    /// returns null, <see cref="FitSeasonal"/> keeps the Hannan-Rissanen fit and reports it as additive, and the
    /// forecast runs the conditional recursion. A model whose lags all share a factor g (a purely seasonal model) is
    /// filtered as g independent subseries, so its state is that of the reduced polynomials, not of lag P·s.
    /// </summary>
    internal const int MaxStateDimension = 128;

    // Observations filtered between checks of the cancellation token.
    private const int CancellationStride = 256;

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
    /// the likelihood cannot be evaluated (a constant series, fewer values than parameters, a state larger than
    /// <see cref="MaxStateDimension"/>) or when <paramref name="cancellationToken"/> fires before any start has been
    /// evaluated.
    /// </summary>
    /// <remarks>
    /// The token is observed inside every likelihood evaluation (the filter's initialisation and its pass over the
    /// series), not only between optimiser iterations. Cancellation does not escape: the search stops at the last
    /// iterate whose evaluation completed, and the better complete candidate is returned, so a caller always commits
    /// a complete fit (this one, or its own fallback when this returns null).
    /// </remarks>
    internal static Result? Fit(
        double[] w, double[] startAr, double[] startSeasonalAr, double[] startMa, double[] startSeasonalMa,
        int period, bool constant, int maxIterations, double tolerance, CancellationToken cancellationToken = default)
    {
        int p = startAr.Length, sp = period >= 2 ? startSeasonalAr.Length : 0;
        int q = startMa.Length, sq = period >= 2 ? startSeasonalMa.Length : 0;
        int parameters = p + sp + q + sq;
        if (w.Length <= parameters + (constant ? 1 : 0) + 1) return null;

        var layout = new Layout(p, sp, q, sq, period);
        if (layout.StateDimension > MaxStateDimension) return null;
        var record = new BestEvaluation<double>();
        Func<double[], double> objective = u =>
        {
            double evaluated = Evaluate(layout, u, w, constant, cancellationToken, out double profiledMean);
            double value = -evaluated / w.Length;
            record.Offer(u, value, evaluated, profiledMean);
            return value;
        };

        var starts = new List<double[]>
        {
            layout.Unconstrain(startAr, startSeasonalAr.Take(sp).ToArray(), startMa, startSeasonalMa.Take(sq).ToArray()),
            new double[parameters],
        };

        double[]? best = Search(objective, starts, parameters, maxIterations, tolerance / w.Length, cancellationToken);
        if (best is null) return null;

        // The committed candidate's profiled mean, from one complete evaluation. A cancelled search commits the best
        // evaluation it completed, with what that evaluation profiled out, instead of filtering the series again
        // after the caller asked it to stop.
        double logLikelihood, mean;
        if (cancellationToken.IsCancellationRequested && record.Point is not null)
        {
            best = record.Point;
            logLikelihood = record.LogLikelihood;
            mean = record.Profile;
        }
        else
        {
            logLikelihood = Evaluate(layout, best, w, constant, CancellationToken.None, out mean);
        }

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

    // Minimises the objective from every start and returns the best optimum, or null when no start could be
    // evaluated. A cancelled evaluation ends the search with the best complete candidate so far.
    private static double[]? Search(
        Func<double[], double> objective, List<double[]> starts, int parameters, int maxIterations, double improvementTolerance,
        CancellationToken cancellationToken)
    {
        double[]? best = null;
        double bestValue = double.PositiveInfinity;
        foreach (double[] start in starts)
        {
            double startValue;
            try
            {
                startValue = objective(start);
            }
            catch (OperationCanceledException)
            {
                break;
            }

            if (!IsFinite(startValue)) continue;
            var (candidate, value) = parameters == 0
                ? (start, startValue)
                : Minimize(objective, start, startValue, Math.Max(1, maxIterations), improvementTolerance);
            if (IsFinite(value) && value < bestValue)
            {
                bestValue = value;
                best = candidate;
            }

            if (cancellationToken.IsCancellationRequested) break;
        }

        return best;
    }

    /// <summary>
    /// The best complete evaluation an objective has made: the point, its objective value, its log-likelihood and
    /// what the evaluation profiled out there (a mean, regression coefficients). A search that is cancelled commits
    /// this record rather than evaluating its result a second time after the caller asked it to stop; every value
    /// in it comes from one evaluation that ran to completion, so it is a consistent fit, and its objective is no
    /// worse than that of any point the search accepted.
    /// </summary>
    /// <typeparam name="TProfile">What an evaluation profiles out of the likelihood.</typeparam>
    private sealed class BestEvaluation<TProfile>
    {
        /// <summary>The unconstrained parameters of the best evaluation, or null before any finite one.</summary>
        internal double[]? Point { get; private set; }

        /// <summary>The objective (the negated log-likelihood per value) at <see cref="Point"/>.</summary>
        internal double Value { get; private set; } = double.PositiveInfinity;

        /// <summary>The log-likelihood at <see cref="Point"/>.</summary>
        internal double LogLikelihood { get; private set; }

        /// <summary>What the evaluation at <see cref="Point"/> profiled out.</summary>
        internal TProfile Profile { get; private set; } = default!;

        /// <summary>Keeps a completed evaluation when its objective is finite and lower than the best so far.</summary>
        internal void Offer(double[] point, double value, double logLikelihood, TProfile profile)
        {
            if (!IsFinite(value) || !(value < Value)) return;
            // The optimiser's gradient probe reuses its array, so the point is copied.
            Point = (double[])point.Clone();
            Value = value;
            LogLikelihood = logLikelihood;
            Profile = profile;
        }
    }

    /// <summary>
    /// Fits the regression with seasonal ARMA errors <c>w[t] = μ + Σ β_j z_j[t] + u[t]</c>,
    /// <c>φ(L) Φ(L^s) u[t] = θ(L) Θ(L^s) e[t]</c>, by exact maximum likelihood, and returns the regression
    /// coefficients <c>β</c>: the estimator of <c>statsmodels</c>' <c>SARIMAX(exog=...)</c> (and R's
    /// <c>Arima(xreg=...)</c>) applied to the differenced series and the identically differenced regressors.
    /// </summary>
    /// <remarks>
    /// <para>
    /// The coefficients and the mean are profiled out of the likelihood by generalised least squares: the series and
    /// every regressor are run through the same exact filter, and the innovations of the series are regressed on
    /// theirs, weighted by the innovation variances. The optimiser then searches only the ARMA coefficients, starting
    /// from the Hannan-Rissanen fit to the ordinary least squares residuals. The profile optimum is the joint optimum.
    /// </para>
    /// <para>
    /// A regressor with no variation (constant, which the mean already carries, or all zero after differencing) or one
    /// that the others determine has no identifiable coefficient and gets zero. When the likelihood cannot be maximised
    /// (too few values, a state larger than <see cref="MaxStateDimension"/>) the ordinary least squares coefficients
    /// are returned.
    /// </para>
    /// </remarks>
    /// <param name="w">The differenced series.</param>
    /// <param name="columns">The regressors, differenced as the series was, one array per regressor.</param>
    internal static double[] FitRegression(
        double[] w, double[][] columns, int p, int q, int seasonalP, int seasonalQ, int period, bool constant,
        int maxIterations, double tolerance, CancellationToken cancellationToken = default)
    {
        if (period < 2)
        {
            seasonalP = 0;
            seasonalQ = 0;
        }

        int n = w.Length;
        var beta = new double[columns.Length];
        int[] used = Enumerable.Range(0, columns.Length).Where(j => HasVariation(columns[j], constant)).ToArray();
        if (n == 0 || used.Length == 0) return beta;

        double[][] design = used.Select(j => columns[j]).ToArray();
        double[] ordinary = LeastSquares(WithOnes(design, constant, n), w, null);
        double[] olsBeta = constant ? ordinary.Skip(1).ToArray() : ordinary;
        for (int i = 0; i < used.Length; i++) beta[used[i]] = olsBeta[i];

        int parameters = p + seasonalP + q + seasonalQ;
        var layout = new Layout(p, seasonalP, q, seasonalQ, period);
        if (n <= parameters + used.Length + (constant ? 1 : 0) + 1 || layout.StateDimension > MaxStateDimension) return beta;

        // The first estimate: the Hannan-Rissanen fit to the ordinary least squares residuals.
        var residuals = new double[n];
        for (int t = 0; t < n; t++)
        {
            double fitted = 0.0;
            for (int i = 0; i < used.Length; i++) fitted += olsBeta[i] * design[i][t];
            residuals[t] = w[t] - fitted;
        }

        ArmaFit first = ArimaEstimation.FitArma(
            residuals, ArimaEstimation.Lags(p, seasonalP, period), ArimaEstimation.Lags(q, seasonalQ, period),
            constant, maxIterations, tolerance);
        double[] startAr = first.Ar.Take(p).ToArray();
        double[] startSeasonalAr = first.Ar.Skip(p).ToArray();
        double[] startMa = first.Ma.Take(q).ToArray();
        double[] startSeasonalMa = first.Ma.Skip(q).ToArray();

        var record = new BestEvaluation<double[]>();
        Func<double[], double> objective = u =>
        {
            double evaluated = EvaluateRegression(layout, u, w, design, constant, cancellationToken, out double[] profiled);
            double value = -evaluated / n;
            record.Offer(u, value, evaluated, profiled);
            return value;
        };
        var starts = new List<double[]>
        {
            layout.Unconstrain(startAr, startSeasonalAr, startMa, startSeasonalMa),
            new double[parameters],
        };

        double[]? best = Search(objective, starts, parameters, maxIterations, tolerance / n, cancellationToken);
        if (best is null) return beta;

        // A cancelled search commits its best completed evaluation instead of filtering every column again.
        double logLikelihood;
        double[] generalised;
        if (cancellationToken.IsCancellationRequested && record.Point is not null)
        {
            logLikelihood = record.LogLikelihood;
            generalised = record.Profile;
        }
        else
        {
            logLikelihood = EvaluateRegression(layout, best, w, design, constant, CancellationToken.None, out generalised);
        }

        if (!IsFinite(logLikelihood)) return beta;
        for (int i = 0; i < used.Length; i++) beta[used[i]] = generalised[i];
        return beta;
    }

    /// <summary>
    /// Fits the regression of <paramref name="y"/> on <paramref name="columns"/> with seasonal ARIMA errors and
    /// returns the regression coefficients. Differencing orders and the seasonal period the caller left open are
    /// chosen from the ordinary least squares residuals (the errors, not the series: a trending regressor would
    /// otherwise call for differencing the regression already explains), then the series and the regressors are
    /// differenced alike and <see cref="FitRegression"/> fits the rest. The mean (drift after one difference) is
    /// fitted when <paramref name="fitIntercept"/> and at most one difference is taken; with
    /// <paramref name="levelOnly"/> (a deterministic part that is a level and no trend) only when no difference is
    /// taken, since differencing turns the constant into a drift, a linear trend that a trending regressor would then
    /// lose its coefficient to.
    /// </summary>
    internal static double[] FitRegressionWithOrders(
        double[] y, double[][] columns, int configuredPeriod, bool detectPeriod, int d, int seasonalD,
        int p, int q, int seasonalP, int seasonalQ, bool fitIntercept, int maxIterations, double tolerance,
        CancellationToken cancellationToken = default, bool levelOnly = false)
    {
        int n = y.Length;
        double[] ordinary = LeastSquares(WithOnes(columns, true, n), y, null);
        var residuals = new double[n];
        for (int t = 0; t < n; t++)
        {
            double fitted = ordinary[0];
            for (int j = 0; j < columns.Length; j++) fitted += ordinary[j + 1] * columns[j][t];
            residuals[t] = y[t] - fitted;
        }

        var (period, fitD, fitSeasonalD) = ArimaEstimation.ResolveOrders(
            residuals, configuredPeriod, detectPeriod, d, d < 0, seasonalD, seasonalD < 0);
        double[] polynomial = ArimaEstimation.DifferencingPolynomial(fitD, fitSeasonalD, period);
        if (n <= polynomial.Length) return ordinary.Skip(1).ToArray();

        return FitRegression(
            ArimaEstimation.ApplyDifferencing(y, polynomial),
            columns.Select(column => ArimaEstimation.ApplyDifferencing(column, polynomial)).ToArray(),
            Math.Max(0, p), Math.Max(0, q),
            period >= 2 ? Math.Max(0, seasonalP) : 0, period >= 2 ? Math.Max(0, seasonalQ) : 0, period,
            fitIntercept && fitD + fitSeasonalD <= (levelOnly ? 0 : 1), maxIterations, tolerance, cancellationToken);
    }

    // The concentrated (σ²) log-likelihood of the regression with ARMA errors at unconstrained parameters u, with the
    // mean (when constant) and the regression coefficients profiled out by generalised least squares; NaN when it
    // cannot be evaluated. beta receives the coefficients of the design columns (the mean excluded). The series is
    // filtered about its sample mean, for the reason given on Evaluate.
    private static double EvaluateRegression(
        Layout layout, double[] u, double[] w, double[][] design, bool constant, CancellationToken cancellationToken, out double[] beta)
    {
        beta = new double[design.Length];
        var (ar, seasonalAr, ma, seasonalMa) = layout.Constrain(u);
        double[] a = Expand(ar, seasonalAr, layout.Period, autoregressive: true);
        double[] b = Expand(ma, seasonalMa, layout.Period, autoregressive: false);

        int n = w.Length;
        double reference = constant && n > 0 ? w.Average() : 0.0;
        var vw = new double[n];
        var v1 = new double[n];
        var variances = new double[n];
        if (RunFilter(a, b, w, reference, constant, cancellationToken, vw, v1, variances, null) is null) return double.NaN;

        // The regressors' innovations share the series' gains: the gains depend on the coefficients alone.
        var regressors = new List<double[]>();
        if (constant) regressors.Add(v1);
        foreach (double[] column in design)
        {
            var vz = new double[n];
            if (RunFilter(a, b, column, 0.0, false, cancellationToken, vz, null, null, null) is null) return double.NaN;
            regressors.Add(vz);
        }

        var weights = new double[n];
        double logF = 0.0;
        for (int t = 0; t < n; t++)
        {
            weights[t] = 1.0 / variances[t];
            logF += Math.Log(variances[t]);
        }

        double[] coefficients = LeastSquares(regressors.ToArray(), vw, weights);
        double sum = 0.0;
        for (int t = 0; t < n; t++)
        {
            double residual = vw[t];
            for (int i = 0; i < regressors.Count; i++) residual -= coefficients[i] * regressors[i][t];
            sum += residual * residual * weights[t];
        }

        for (int i = 0; i < design.Length; i++) beta[i] = coefficients[i + (constant ? 1 : 0)];
        double variance = sum / n;
        if (!(variance > 1e-300) || !IsFinite(variance)) return double.NaN;
        return -0.5 * n * (Math.Log(2.0 * Math.PI) + 1.0 + Math.Log(variance)) - 0.5 * logF;
    }

    // Whether a regressor has a coefficient to identify: with a mean, values that are not all equal; without one,
    // values that are not all zero.
    private static bool HasVariation(double[] column, bool constant)
    {
        if (column.Length == 0) return false;
        double min = column.Min(), max = column.Max();
        double scale = Math.Max(Math.Abs(min), Math.Abs(max));
        return constant ? max - min > 1e-12 * Math.Max(scale, 1e-300) : scale > 0.0;
    }

    internal static double[][] WithOnes(double[][] columns, bool ones, int n)
    {
        if (!ones) return columns;
        var all = new double[columns.Length + 1][];
        all[0] = Enumerable.Repeat(1.0, n).ToArray();
        Array.Copy(columns, 0, all, 1, columns.Length);
        return all;
    }

    /// <summary>
    /// The (weighted) least squares coefficients of <paramref name="y"/> on <paramref name="columns"/>, by the
    /// Cholesky factor of the normal equations. A column the earlier ones determine (its remaining diagonal is
    /// negligible) is dropped and gets a zero coefficient.
    /// </summary>
    internal static double[] LeastSquares(double[][] columns, double[] y, double[]? weights)
    {
        int k = columns.Length, n = y.Length;
        var gram = new double[k, k];
        var rhs = new double[k];
        for (int i = 0; i < k; i++)
        {
            for (int t = 0; t < n; t++)
            {
                double wt = weights is null ? 1.0 : weights[t];
                rhs[i] += wt * columns[i][t] * y[t];
            }

            for (int j = 0; j <= i; j++)
            {
                double sum = 0.0;
                for (int t = 0; t < n; t++) sum += (weights is null ? 1.0 : weights[t]) * columns[i][t] * columns[j][t];
                gram[i, j] = sum;
                gram[j, i] = sum;
            }
        }

        var lower = new double[k, k];
        var keep = new bool[k];
        for (int j = 0; j < k; j++)
        {
            double diagonal = gram[j, j];
            for (int m = 0; m < j; m++) if (keep[m]) diagonal -= lower[j, m] * lower[j, m];
            if (!(gram[j, j] > 0.0) || !(diagonal > 1e-10 * gram[j, j])) continue;
            keep[j] = true;
            lower[j, j] = Math.Sqrt(diagonal);
            for (int i = j + 1; i < k; i++)
            {
                double value = gram[i, j];
                for (int m = 0; m < j; m++) if (keep[m]) value -= lower[i, m] * lower[j, m];
                lower[i, j] = value / lower[j, j];
            }
        }

        var z = new double[k];
        for (int i = 0; i < k; i++)
        {
            if (!keep[i]) continue;
            double value = rhs[i];
            for (int m = 0; m < i; m++) if (keep[m]) value -= lower[i, m] * z[m];
            z[i] = value / lower[i, i];
        }

        var coefficients = new double[k];
        for (int i = k - 1; i >= 0; i--)
        {
            if (!keep[i]) continue;
            double value = z[i];
            for (int m = i + 1; m < k; m++) if (keep[m]) value -= lower[m, i] * coefficients[m];
            coefficients[i] = value / lower[i, i];
        }

        return coefficients;
    }

    /// <summary>A fitted regression with ARMA errors.</summary>
    internal sealed class RegressionResult
    {
        /// <summary>The regression coefficients, one per column, in the order the columns were given.</summary>
        internal double[] Beta { get; set; } = Array.Empty<double>();

        internal double[] Ar { get; set; } = Array.Empty<double>();

        internal double[] Ma { get; set; } = Array.Empty<double>();

        /// <summary>The maximised log-likelihood.</summary>
        internal double LogLikelihood { get; set; }

        /// <summary>
        /// The innovation variance σ² concentrated out of the likelihood at the fit: the mean of the squared
        /// innovations of the regression errors, each scaled by its Kalman prediction variance (statsmodels'
        /// <c>sigma2</c> with <c>concentrate_scale=True</c>).
        /// </summary>
        internal double Variance { get; set; }

        /// <summary>The errors' recursion (no constant: the regression carries the mean).</summary>
        internal ArmaFit Recursion => new ArmaFit
        {
            ArLags = Enumerable.Range(1, Ar.Length).ToArray(),
            Ar = (double[])Ar.Clone(),
            MaLags = Enumerable.Range(1, Ma.Length).ToArray(),
            Ma = (double[])Ma.Clone(),
        };
    }

    /// <summary>
    /// Fits the regression <c>y[t] = Σ β_j x_j[t] + u[t]</c> with stationary ARMA(p, q) errors
    /// <c>φ(L) u[t] = θ(L) e[t]</c> by exact Gaussian maximum likelihood, the estimator of <c>statsmodels</c>'
    /// <c>SARIMAX(endog, exog, order=(p, 0, q))</c> (a <c>trend='c'</c> is a column of ones). The series and every
    /// column are filtered with the same exact Kalman filter, started from the errors' stationary distribution;
    /// <c>β</c> is profiled out by generalised least squares on the innovations and <c>σ²</c> concentrated out, so the
    /// optimiser searches only the ARMA coefficients (in the space mapped onto the stationary and invertible region,
    /// as <see cref="Fit"/>). Starts from ordinary least squares followed by the Hannan-Rissanen fit of its
    /// residuals, and from zero, and keeps the better optimum. Returns null when the likelihood cannot be evaluated
    /// (fewer values than parameters, a perfect fit, a state larger than <see cref="MaxStateDimension"/>).
    /// </summary>
    /// <param name="y">The series.</param>
    /// <param name="columns">The regressors, one array per column, each as long as the series.</param>
    /// <param name="p">The autoregressive order of the errors.</param>
    /// <param name="q">The moving-average order of the errors.</param>
    /// <param name="maxIterations">The most quasi-Newton iterations per start.</param>
    /// <param name="tolerance">The improvement of the log-likelihood below which the search stops.</param>
    /// <param name="cancellationToken">Stops the search at the last complete iterate.</param>
    internal static RegressionResult? FitRegression(
        double[] y, double[][] columns, int p, int q, int maxIterations, double tolerance,
        CancellationToken cancellationToken = default)
    {
        int n = y.Length;
        p = Math.Max(0, p);
        q = Math.Max(0, q);
        if (n <= p + q + columns.Length + 1) return null;

        var layout = new Layout(p, 0, q, 0, 0);
        if (layout.StateDimension > MaxStateDimension) return null;
        var record = new BestEvaluation<(double[] Beta, double Variance)>();
        Func<double[], double> objective = u =>
        {
            double evaluated = EvaluateRegression(layout, u, y, columns, cancellationToken, out double[] profiled, out double variance);
            double value = -evaluated / n;
            record.Offer(u, value, evaluated, (profiled, variance));
            return value;
        };

        double[] ols = ArimaEstimation.LeastSquares(columns, y);
        var residuals = new double[n];
        for (int t = 0; t < n; t++)
        {
            double explained = 0.0;
            for (int j = 0; j < columns.Length; j++) explained += ols[j] * columns[j][t];
            residuals[t] = y[t] - explained;
        }

        var first = ArimaEstimation.FitArma(
            residuals, Enumerable.Range(1, p).ToArray(), Enumerable.Range(1, q).ToArray(), constant: false);
        var starts = new List<double[]>
        {
            layout.Unconstrain(PadTo(first.Ar, p), Array.Empty<double>(), PadTo(first.Ma, q), Array.Empty<double>()),
            new double[p + q],
        };

        double[]? best = null;
        double bestValue = double.PositiveInfinity;
        foreach (double[] start in starts)
        {
            double startValue;
            try
            {
                startValue = objective(start);
            }
            catch (OperationCanceledException)
            {
                break;
            }

            if (!IsFinite(startValue)) continue;
            var (candidate, value) = p + q == 0
                ? (start, startValue)
                : Minimize(objective, start, startValue, Math.Max(1, maxIterations), tolerance / n);
            if (IsFinite(value) && value < bestValue)
            {
                bestValue = value;
                best = candidate;
            }

            if (cancellationToken.IsCancellationRequested) break;
        }

        if (best is null) return null;

        // A cancelled search commits the best evaluation it completed, with the coefficients and variance that
        // evaluation profiled out: filtering the series and every column again would make the caller wait for work
        // whose size the state bound does not limit (it grows with the observations and the regressors). With no
        // completed evaluation best is null above and the caller takes its fallback.
        double logLikelihood, innovationVariance;
        double[] beta;
        if (cancellationToken.IsCancellationRequested && record.Point is not null)
        {
            best = record.Point;
            logLikelihood = record.LogLikelihood;
            (beta, innovationVariance) = record.Profile;
        }
        else
        {
            logLikelihood = EvaluateRegression(layout, best, y, columns, CancellationToken.None, out beta, out innovationVariance);
        }

        var (ar, _, ma, _) = layout.Constrain(best);
        return new RegressionResult { Beta = beta, Ar = ar, Ma = ma, LogLikelihood = logLikelihood, Variance = innovationVariance };
    }

    /// <summary>
    /// Forecasts the errors of a regression with ARMA errors <paramref name="steps"/> values past the end of
    /// <paramref name="errors"/> (the series less its regression part) from the Kalman-filtered state: add the
    /// regression part at the future times to get the forecast of the series. Null where <see cref="Forecast"/> is.
    /// </summary>
    internal static double[]? ForecastErrors(RegressionResult fit, double[] errors, int steps) =>
        Forecast(fit.Recursion, errors, steps);

    private static double[] PadTo(double[] values, int length)
    {
        var padded = new double[length];
        Array.Copy(values, padded, Math.Min(values.Length, length));
        return padded;
    }

    // The concentrated (σ²) and profiled (β) log-likelihood of the regression with ARMA errors at unconstrained
    // parameters u; NaN when it cannot be evaluated. variance receives the concentrated σ² (NaN when it cannot be).
    private static double EvaluateRegression(
        Layout layout, double[] u, double[] y, double[][] columns, CancellationToken cancellationToken, out double[] beta,
        out double variance)
    {
        int n = y.Length, k = columns.Length;
        beta = new double[k];
        variance = double.NaN;
        var (ar, _, ma, _) = layout.Constrain(u);
        var filter = new Filter(ar, ma);
        if (!filter.Initialise(cancellationToken)) return double.NaN;

        int series = k + 1;
        var states = new double[series][];
        for (int s = 0; s < series; s++) states[s] = new double[filter.Dimension];
        var values = new double[series];
        var innovation = new double[series];
        var scaledY = new double[n];
        var scaledX = new double[k][];
        for (int j = 0; j < k; j++) scaledX[j] = new double[n];
        double logF = 0.0;
        for (int t = 0; t < n; t++)
        {
            if ((t + 1) % CancellationStride == 0) cancellationToken.ThrowIfCancellationRequested();
            values[0] = y[t];
            for (int j = 0; j < k; j++) values[j + 1] = columns[j][t];
            if (!filter.StepAll(states, values, innovation, out double f)) return double.NaN;
            double scale = 1.0 / Math.Sqrt(f);
            scaledY[t] = innovation[0] * scale;
            for (int j = 0; j < k; j++) scaledX[j][t] = innovation[j + 1] * scale;
            logF += Math.Log(f);
        }

        beta = ArimaEstimation.LeastSquares(scaledX, scaledY);
        double sum = 0.0;
        for (int t = 0; t < n; t++)
        {
            double residual = scaledY[t];
            for (int j = 0; j < k; j++) residual -= beta[j] * scaledX[j][t];
            sum += residual * residual;
        }

        variance = sum / n;
        if (!(variance > 1e-300) || !IsFinite(variance)) return double.NaN;
        return -0.5 * n * (Math.Log(2.0 * Math.PI) + 1.0 + Math.Log(variance)) - 0.5 * logF;
    }

    /// <summary>
    /// Fits a seasonal ARIMA model to the differenced series <paramref name="w"/>: the Hannan-Rissanen regression
    /// gives the first estimate, exact maximum likelihood the fit. When the likelihood cannot be maximised (too
    /// few values, a constant series) the Hannan-Rissanen fit is kept.
    /// </summary>
    /// <returns>
    /// The regular and seasonal coefficients, the intercept, whether they belong to the multiplicative recursion
    /// (an exact fit) or to the additive one the Hannan-Rissanen regression estimated (the fallback), and the
    /// recursion they compose to. The two forms are different equations, so the caller must keep the flag with the
    /// coefficients and compose them the same way (<see cref="ArimaEstimation.Compose"/>).
    /// </returns>
    internal static (double[] Ar, double[] SeasonalAr, double[] Ma, double[] SeasonalMa, double Constant, bool Multiplicative, ArmaFit Recursion) FitSeasonal(
        double[] w, int p, int q, int seasonalP, int seasonalQ, int period, bool constant, int maxIterations, double tolerance,
        CancellationToken cancellationToken = default)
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

        Result? fit = Fit(w, ar, seasonalAr, ma, seasonalMa, period, constant, maxIterations, tolerance, cancellationToken);
        if (fit is null)
        {
            // The Hannan-Rissanen regression estimated the additive recursion (regular and seasonal lags side by side,
            // with its own intercept); multiplying the factors would add cross lags nothing was fitted for.
            first.Residuals = ArimaEstimation.InnovationsOf(first, w);
            return (ar, seasonalAr, ma, seasonalMa, intercept, false, first);
        }

        ArmaFit recursion = ArimaEstimation.Compose(fit.Ar, fit.SeasonalAr, fit.Ma, fit.SeasonalMa, fit.Constant, period, multiplicative: true);
        recursion.Residuals = ArimaEstimation.InnovationsOf(recursion, w);
        return (fit.Ar, fit.SeasonalAr, fit.Ma, fit.SeasonalMa, fit.Constant, true, recursion);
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
        var phases = RunFilter(a, b, w, mean, withOnes: false, CancellationToken.None, null, null, null, null);
        if (phases is null) return null;

        var forecast = new double[steps];
        for (int h = 0; h < steps; h++) forecast[h] = mean + phases.Next(w.Length + h);
        return forecast;
    }

    /// <summary>
    /// For every value of <paramref name="w"/>, the sum of the forecasts of all later values made at that time, each less the
    /// mean. Returns null where <see cref="Forecast"/> does.
    /// </summary>
    /// <remarks>
    /// In the filter's form of the model the elements of the state add up to the sum of all forecasts times 1 - Î£ Ï†: one step
    /// forward lowers their total by that share of the forecast.
    /// </remarks>
    internal static double[]? SumsAhead(ArmaFit fit, double[] w)
    {
        var (a, b) = Dense(fit);
        double arSum = a.Sum();
        if (Math.Abs(1.0 - arSum) < 1e-10) return null;
        var totals = new double[w.Length];
        if (RunFilter(a, b, w, fit.Constant / (1.0 - arSum), withOnes: false, CancellationToken.None, null, null, null, null, totals) is null) return null;

        // Every phase goes on from its own last state.
        int phases = Reduce(a, b).Period;
        var sums = new double[w.Length];
        for (int t = 0; t < w.Length; t++)
        {
            for (int back = 0; back < phases && back <= t; back++) sums[t] += totals[t - back];
            sums[t] /= 1.0 - arSum;
        }

        return sums;
    }

    /// <summary>
    /// The one-step prediction of every value of <paramref name="w"/> from the values before it, from the same
    /// Kalman filter <see cref="Forecast"/> continues: the first is the stationary mean, each later one the filtered
    /// state before that value is observed. So the prediction of <c>w[t]</c> equals the one-step forecast from the
    /// prefix <c>w[0..t)</c>. Returns null where <see cref="Forecast"/> does (no stationary distribution, or a
    /// state larger than <see cref="MaxStateDimension"/>).
    /// </summary>
    internal static double[]? OneStepPredictions(ArmaFit fit, double[] w)
    {
        var (a, b) = Dense(fit);
        double arSum = a.Sum();
        if (Math.Abs(1.0 - arSum) < 1e-10) return null;
        double mean = fit.Constant / (1.0 - arSum);
        var predictions = new double[w.Length];
        if (RunFilter(a, b, w, mean, withOnes: false, CancellationToken.None, null, null, null, predictions) is null) return null;
        for (int t = 0; t < predictions.Length; t++) predictions[t] += mean;
        return predictions;
    }

    // The concentrated (σ²) and profiled (μ) log-likelihood at unconstrained parameters u; NaN when it cannot be
    // evaluated.
    // With a mean, the series is filtered about its sample mean and the GLS correction is profiled on top of that
    // reference: s1w and the residual sum then stay of the size of the variation, not of the level, so a series far
    // from zero keeps its residual variance instead of losing it to cancellation (sww - s1w·μ with both terms ~ μ²).
    // The residual sum is accumulated from the corrected innovations themselves.
    private static double Evaluate(Layout layout, double[] u, double[] w, bool constant, CancellationToken cancellationToken, out double mean)
    {
        mean = 0.0;
        var (ar, seasonalAr, ma, seasonalMa) = layout.Constrain(u);
        double[] a = Expand(ar, seasonalAr, layout.Period, autoregressive: true);
        double[] b = Expand(ma, seasonalMa, layout.Period, autoregressive: false);

        int n = w.Length;
        double reference = constant && n > 0 ? w.Average() : 0.0;
        var vw = new double[n];
        var v1 = new double[n];
        var variances = new double[n];
        if (RunFilter(a, b, w, reference, constant, cancellationToken, vw, v1, variances, null) is null) return double.NaN;

        double s1w = 0.0, s11 = 0.0, logF = 0.0;
        for (int t = 0; t < n; t++)
        {
            s1w += v1[t] * vw[t] / variances[t];
            s11 += v1[t] * v1[t] / variances[t];
            logF += Math.Log(variances[t]);
        }

        double shift = constant && s11 > 0.0 ? s1w / s11 : 0.0;
        mean = reference + shift;
        double sum = 0.0;
        for (int t = 0; t < n; t++)
        {
            double residual = vw[t] - shift * v1[t];
            sum += residual * residual / variances[t];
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

    // The phase factor of a dense recursion: the largest g dividing every lag with a nonzero coefficient (1 when
    // there is none), and the polynomials in L^g. With g > 1 the subseries x[φ], x[φ + g], ... are independent ARMA
    // processes in the reduced polynomials, so their exact likelihoods and forecasts are those of g small filters.
    private static (int Period, double[] Ar, double[] Ma) Reduce(double[] a, double[] b)
    {
        int g = 0;
        for (int k = 1; k <= a.Length; k++) if (a[k - 1] != 0.0) g = Gcd(g, k);
        for (int k = 1; k <= b.Length; k++) if (b[k - 1] != 0.0) g = Gcd(g, k);
        if (g <= 1) return (1, a, b);

        var ra = new double[a.Length / g];
        for (int j = 1; j <= ra.Length; j++) ra[j - 1] = a[j * g - 1];
        var rb = new double[b.Length / g];
        for (int j = 1; j <= rb.Length; j++) rb[j - 1] = b[j * g - 1];
        return (g, ra, rb);
    }

    private static int Gcd(int x, int y)
    {
        while (y != 0)
        {
            int r = x % y;
            x = y;
            y = r;
        }

        return x;
    }

    // Filters x - level (and, with withOnes, a column of ones sharing the gains) through the exact filter of the
    // recursion (a, b), phase by phase (see Reduce). Fills the innovations, their variances and the one-step
    // predictions of x - level where arrays are given (and the total of each phase's state after every value), and returns the filtered phases for forecasting; null when the
    // filter cannot run (no stationary distribution, or a state larger than MaxStateDimension, which is checked before
    // anything is allocated).
    private static PhaseStates? RunFilter(
        double[] a, double[] b, double[] x, double level, bool withOnes, CancellationToken cancellationToken,
        double[]? innovations, double[]? onesInnovations, double[]? variances, double[]? predictions, double[]? stateTotals = null)
    {
        var (g, ra, rb) = Reduce(a, b);
        int dimension = Math.Max(Math.Max(ra.Length, rb.Length + 1), 1);
        if (dimension > MaxStateDimension) return null;

        int n = x.Length;
        var phases = new PhaseStates(g);
        for (int phase = 0; phase < g; phase++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            var filter = new Filter(ra, rb);
            if (!filter.Initialise(cancellationToken)) return null;

            var state = new double[filter.Dimension];
            var onesState = new double[filter.Dimension];
            int observed = 0;
            for (int t = phase; t < n; t += g)
            {
                if (++observed % CancellationStride == 0) cancellationToken.ThrowIfCancellationRequested();
                if (predictions is not null) predictions[t] = state[0];
                if (!filter.Step(state, x[t] - level, onesState, withOnes ? 1.0 : 0.0, out double v, out double v1, out double f))
                {
                    return null;
                }

                if (innovations is not null) innovations[t] = v;
                if (onesInnovations is not null) onesInnovations[t] = v1;
                if (variances is not null) variances[t] = f;
                if (stateTotals is not null) stateTotals[t] = state.Sum();
            }

            phases.Filters[phase] = filter;
            phases.States[phase] = state;
        }

        return phases;
    }

    // The filtered state of every phase after the last observation, continued forward one time at a time.
    private sealed class PhaseStates
    {
        internal PhaseStates(int period)
        {
            Filters = new Filter[period];
            States = new double[period][];
        }

        internal Filter[] Filters { get; }

        internal double[][] States { get; }

        // The prediction (about the level) of time t, which must follow the last time asked for (or the series' end)
        // directly: each phase's state predicts its next value, and is propagated past it.
        internal double Next(int t)
        {
            int phase = t % States.Length;
            double value = States[phase][0];
            Filters[phase].Propagate(States[phase]);
            return value;
        }
    }

    // Quasi-Newton (BFGS) minimisation with central-difference gradients and a backtracking line search, from x0
    // whose objective value is f0. Stops when an iteration improves the objective by no more than
    // improvementTolerance (Fit passes the configured tolerance as an improvement of the log-likelihood, as
    // ARIMAOptions.Tolerance documents, divided by the series length because the objective is per value), when the largest gradient
    // component is negligible, when the line search finds no lower point, or when the iterations run out. A
    // cancelled evaluation stops the search at the last iterate whose evaluation completed.
    internal static (double[] X, double Value) Minimize(Func<double[], double> f, double[] x0, double f0, int maxIterations, double improvementTolerance)
    {
        var x = (double[])x0.Clone();
        double fx = f0;
        try
        {
            MinimizeFrom(f, ref x, ref fx, maxIterations, improvementTolerance);
        }
        catch (OperationCanceledException)
        {
            // x and fx are only ever replaced together, after the step's evaluations completed.
        }

        return (x, fx);
    }

    private static void MinimizeFrom(Func<double[], double> f, ref double[] x, ref double fx, int maxIterations, double improvementTolerance)
    {
        int k = x.Length;
        double[] g = Gradient(f, x);
        var h = Identity(k);
        // Numerical safeguards, independent of the configured tolerance: a gradient this small is at the noise floor of
        // the central differences, and an improvement this small is rounding.
        const double gradientFloor = 1e-7;
        improvementTolerance = Math.Max(0.0, improvementTolerance);
        for (int iteration = 0; iteration < maxIterations; iteration++)
        {
            if (MaxAbs(g) < gradientFloor) break;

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

            double scale = Math.Max(1.0, Math.Abs(fx));
            if (improvement <= improvementTolerance || improvement <= 1e-15 * scale) break;
        }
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

        // The dimension of the filter the likelihood runs: a purely seasonal model is filtered per phase in its
        // reduced polynomials (see Reduce); any other in the full product's degree.
        internal int StateDimension => _p == 0 && _q == 0 && Period >= 2
            ? Math.Max(Math.Max(_sp, _sq + 1), 1)
            : Math.Max(Math.Max(_p + _sp * Math.Max(Period, 0), _q + _sq * Math.Max(Period, 0) + 1), 1);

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
        internal bool Initialise(CancellationToken cancellationToken = default)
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
                cancellationToken.ThrowIfCancellationRequested();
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

            UpdateCovariance(f);
            return true;
        }

        // One filter step for any number of series sharing the gains (a regression's series and its columns).
        internal bool StepAll(double[][] states, double[] values, double[] innovations, out double f)
        {
            int r = Dimension;
            if (_steady)
            {
                f = _steadyF;
            }
            else
            {
                f = _p[0, 0];
                if (!(f > 0.0) || !IsFinite(f)) return false;
                for (int i = 0; i < r; i++) _gain[i] = (_a[i] * _p[0, 0] + (i + 1 < r ? _p[i + 1, 0] : 0.0)) / f;
            }

            for (int s = 0; s < states.Length; s++)
            {
                innovations[s] = values[s] - states[s][0];
                Advance(states[s], innovations[s]);
            }

            if (!_steady) UpdateCovariance(f);
            return true;
        }

        private void UpdateCovariance(double f)
        {
            int r = Dimension;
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
