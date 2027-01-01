namespace AiDotNet.TimeSeries;

/// <summary>
/// The estimation the autoregressive family shares (AR, ARIMA, SARIMA): choosing what the data needs when the
/// caller has not said (seasonal period, differencing), least squares, the Hannan-Rissanen ARMA fit, and the
/// forecast recursion.
/// </summary>
/// <remarks>
/// Everything works on <c>double[]</c>. A series is hundreds or thousands of scalars and each step here is a
/// recursion over its own previous outputs, so there is no tensor operation to dispatch; the models convert their
/// series once on the way in and their coefficients once on the way out.
/// </remarks>
internal static class ArimaEstimation
{
    /// <summary>The 5% critical value of the KPSS level-stationarity statistic (Kwiatkowski et al. 1992, table 1).</summary>
    private const double KpssCritical = 0.463;

    /// <summary>
    /// The seasonal strength above which one seasonal difference is taken (Wang, Smith and Hyndman 2006; the
    /// default test of <c>forecast::nsdiffs</c>).
    /// </summary>
    private const double SeasonalStrengthThreshold = 0.64;

    /// <summary>
    /// Finds the seasonal period of a series, or 0 when it has none: the lag at which the autocorrelation of the
    /// differenced series peaks, when that peak is strong, stands clear of the lags before it, and the series holds
    /// at least three full cycles.
    /// </summary>
    internal static int DetectSeasonalPeriod(double[] y)
    {
        int n = y.Length;
        if (n < 16)
        {
            return 0;
        }

        // Differencing removes the trend, which would otherwise dominate every lag.
        double[] x = Difference(y, 1);
        int maxLag = Math.Min(x.Length / 3, 400);
        if (maxLag < 3)
        {
            return 0;
        }

        double[] acf = Autocorrelations(x, maxLag + 1);
        if (acf.Length == 0)
        {
            return 0;
        }

        double threshold = Math.Max(0.3, 4.0 / Math.Sqrt(x.Length));
        double lowest = acf[1];
        int best = 0;
        var candidates = new List<int>();
        for (int k = 2; k <= maxLag; k++)
        {
            lowest = Math.Min(lowest, acf[k - 1]);
            bool peak = acf[k] >= acf[k - 1] && acf[k] >= acf[k + 1];
            if (peak && acf[k] > threshold && acf[k] - lowest >= 0.3)
            {
                candidates.Add(k);
                if (best == 0 || acf[k] > acf[best]) best = k;
            }
        }

        if (best == 0)
        {
            return 0;
        }

        // A period also peaks at its multiples; the period is the first of them.
        foreach (int k in candidates)
        {
            if (acf[k] >= 0.8 * acf[best]) return k;
        }

        return best;
    }

    /// <summary>
    /// The number of regular differences (0 to <paramref name="max"/>) that make the series level-stationary by
    /// the KPSS test at 5%: difference while the test rejects stationarity (the rule of <c>forecast::ndiffs</c>).
    /// </summary>
    internal static int RegularDifferences(double[] y, int max = 2)
    {
        int d = 0;
        double[] current = y;
        while (d < max && current.Length >= 8 && KpssStatistic(current) > KpssCritical)
        {
            current = Difference(current, 1);
            d++;
        }

        return d;
    }

    /// <summary>
    /// 1 when the series has a strong seasonal pattern of period <paramref name="period"/> (strength above 0.64),
    /// otherwise 0.
    /// </summary>
    internal static int SeasonalDifferences(double[] y, int period)
    {
        return period >= 2 && y.Length >= 3 * period && SeasonalStrength(y, period) > SeasonalStrengthThreshold ? 1 : 0;
    }

    /// <summary>
    /// The KPSS statistic for stationarity around a level, with the Bartlett-kernel long-run variance at the lag
    /// <c>trunc(4 (n/100)^(1/4))</c>.
    /// </summary>
    internal static double KpssStatistic(double[] y)
    {
        int n = y.Length;
        double mean = Mean(y);
        var e = new double[n];
        double largest = 0.0, magnitude = 0.0;
        for (int t = 0; t < n; t++)
        {
            e[t] = y[t] - mean;
            largest = Math.Max(largest, Math.Abs(e[t]));
            magnitude = Math.Max(magnitude, Math.Abs(y[t]));
        }

        // A constant series is stationary; there is nothing to test. "Constant" is judged against the series' own
        // magnitude, so the answer does not depend on the units the series is measured in.
        if (!(largest > 1e-12 * magnitude))
        {
            return 0.0;
        }

        // The statistic is a ratio and does not change with scale; dividing by the largest deviation keeps every
        // sum well inside double range whatever the units.
        double sumSquares = 0.0;
        for (int t = 0; t < n; t++)
        {
            e[t] /= largest;
            sumSquares += e[t] * e[t];
        }

        double longRun = sumSquares / n;
        int lags = (int)Math.Truncate(4.0 * Math.Pow(n / 100.0, 0.25));
        for (int s = 1; s <= lags && s < n; s++)
        {
            double covariance = 0.0;
            for (int t = s; t < n; t++) covariance += e[t] * e[t - s];
            longRun += 2.0 * (1.0 - s / (lags + 1.0)) * covariance / n;
        }

        if (!(longRun > 0.0))
        {
            return 0.0;
        }

        double partial = 0.0, eta = 0.0;
        for (int t = 0; t < n; t++)
        {
            partial += e[t];
            eta += partial * partial;
        }

        return eta / ((double)n * n * longRun);
    }

    /// <summary>
    /// The strength of seasonality, <c>max(0, 1 - Var(remainder) / Var(seasonal + remainder))</c>, from a classical
    /// decomposition: a centred moving average for the trend and per-phase means for the seasonal component.
    /// </summary>
    internal static double SeasonalStrength(double[] y, int period)
    {
        int n = y.Length;
        int half = period / 2;
        int first = half, last = n - 1 - half;
        if (last - first + 1 < 2 * period)
        {
            return 0.0;
        }

        var detrended = new double[last - first + 1];
        for (int t = first; t <= last; t++)
        {
            double trend = 0.0;
            if (period % 2 == 1)
            {
                for (int j = -half; j <= half; j++) trend += y[t + j];
                trend /= period;
            }
            else
            {
                // 2 x m moving average: half weight on the two ends.
                trend = 0.5 * (y[t - half] + y[t + half]);
                for (int j = -half + 1; j <= half - 1; j++) trend += y[t + j];
                trend /= period;
            }

            detrended[t - first] = y[t] - trend;
        }

        var phaseSum = new double[period];
        var phaseCount = new int[period];
        for (int i = 0; i < detrended.Length; i++)
        {
            int phase = (i + first) % period;
            phaseSum[phase] += detrended[i];
            phaseCount[phase]++;
        }

        var remainder = new double[detrended.Length];
        for (int i = 0; i < detrended.Length; i++)
        {
            int phase = (i + first) % period;
            remainder[i] = detrended[i] - phaseSum[phase] / Math.Max(1, phaseCount[phase]);
        }

        double total = Variance(detrended);
        return total > 0.0 ? Math.Max(0.0, 1.0 - Variance(remainder) / total) : 0.0;
    }

    /// <summary>Converts a series to double precision in one bulk cast.</summary>
    internal static double[] ToDoubles<T>(Vector<T> values)
    {
        int n = values.Length;
        if (n == 0) return Array.Empty<double>();
        if (values is Vector<double> dv)
        {
            var result = new double[n];
            dv.AsSpan().CopyTo(result);
            return result;
        }
        if (values is Vector<float> fv)
        {
            var src = fv.AsSpan();
            var result = new double[n];
            for (int i = 0; i < n; i++) result[i] = src[i];
            return result;
        }
        return Tensor<T>.FromVector(values).Contiguous().Cast<double>().ToArray();
    }

    /// <summary>Converts double-precision values to the model's numeric type in one bulk cast.</summary>
    internal static Vector<T> ToVector<T>(double[] values)
    {
        int n = values.Length;
        if (n == 0) return Vector<T>.Empty();
        if (typeof(T) == typeof(double))
        {
            var copy = new double[n];
            Array.Copy(values, copy, n);
            return (Vector<T>)(object)new Vector<double>(copy);
        }
        if (typeof(T) == typeof(float))
        {
            var result = new float[n];
            for (int i = 0; i < n; i++) result[i] = (float)values[i];
            return (Vector<T>)(object)new Vector<float>(result);
        }
        return new Tensor<double>(new[] { n }, new Vector<double>(values)).Cast<T>().ToVector();
    }

    /// <summary>The first column of a feature matrix, where callers put the time index; empty when there is none.</summary>
    internal static double[] FirstColumn<T>(Matrix<T> x)
    {
        if (x is null || x.Rows == 0 || x.Columns == 0) return Array.Empty<double>();
        int rows = x.Rows;
        int cols = x.Columns;
        if (x is Matrix<double> dm)
        {
            var data = dm.AsSpan();
            var result = new double[rows];
            for (int r = 0; r < rows; r++) result[r] = data[r * cols];
            return result;
        }
        if (x is Matrix<float> fm)
        {
            var data = fm.AsSpan();
            var result = new double[rows];
            for (int r = 0; r < rows; r++) result[r] = data[r * cols];
            return result;
        }
        return ToDoubles(x.GetColumn(0));
    }

    /// <summary>
    /// Learns the time index the training rows were labelled with: the first value and the constant step between
    /// consecutive rows. Fails when the column is not an evenly spaced increasing sequence, in which case the rows
    /// carry no time index to honour.
    /// </summary>
    internal static bool TryLearnTimeIndex(double[] column, out double start, out double step)
    {
        start = 0.0;
        step = 0.0;
        if (column.Length < 2)
        {
            return false;
        }

        double first = column[1] - column[0];
        if (!(first > 0.0) || double.IsInfinity(first) || double.IsInfinity(column[0]))
        {
            return false;
        }

        double tolerance = 1e-6 * first;
        for (int i = 2; i < column.Length; i++)
        {
            // Written so a NaN or infinite value fails the test rather than slipping past it.
            if (!(Math.Abs(column[i] - column[i - 1] - first) <= tolerance))
            {
                return false;
            }
        }

        start = column[0];
        step = first;
        return true;
    }

    /// <summary>
    /// The position in time of each row to predict, counted from the first training observation (position
    /// <c>n</c> is the first step past the end of training). With a learned time index the positions come from the
    /// values in the first column. Without one, as many rows as training observations are those observations, and
    /// any other number of rows are the steps after them: a caller with no times to give asks either about the
    /// series it trained on or about what comes next.
    /// </summary>
    /// <param name="column">The first column of the input.</param>
    /// <param name="rows">The number of rows to predict.</param>
    /// <param name="known">Whether training learned a time index.</param>
    /// <param name="start">The first training time.</param>
    /// <param name="step">The time between observations.</param>
    /// <param name="trained">The number of training observations.</param>
    /// <exception cref="ArgumentException">A row's time index is before the start of training or is not a number.</exception>
    internal static int[] ResolvePositions(double[] column, int rows, bool known, double start, double step, int trained)
    {
        var positions = new int[rows];
        if (!known || column.Length != rows)
        {
            int first = rows == trained ? 0 : trained;
            for (int i = 0; i < rows; i++) positions[i] = first + i;
            return positions;
        }

        for (int i = 0; i < rows; i++)
        {
            // The boundary is tested before rounding: half a step before the start is before the start, not
            // the start. Only floating-point noise around a step is forgiven.
            double offset = (column[i] - start) / step;
            double position = Math.Round(offset);
            if (double.IsNaN(offset) || offset < -1e-6 || position > int.MaxValue / 2)
            {
                throw new ArgumentException(
                    $"Row {i} has time index {column[i]}, which is not a time at or after the start of training ({start}).");
            }

            positions[i] = (int)position;
        }

        return positions;
    }

    /// <summary>
    /// The furthest a row's time index may reach past the end of training. A forecast is computed step by step
    /// from the end of training, so a time far in the future costs that many steps for one value.
    /// </summary>
    internal const int MaxForecastHorizon = 1_000_000;

    /// <summary>Rejects a forecast horizon past <see cref="MaxForecastHorizon"/> before anything is allocated for it.</summary>
    /// <exception cref="ArgumentException">The horizon is longer than the limit.</exception>
    internal static int EnsureHorizon(long horizon)
    {
        if (horizon > MaxForecastHorizon)
        {
            throw new ArgumentException(
                $"A row asks for a time {horizon} steps past the end of training; the limit is {MaxForecastHorizon} steps.");
        }

        return (int)Math.Max(0, horizon);
    }

    /// <summary><c>y[t] - y[t - lag]</c>, shorter than the input by <paramref name="lag"/>.</summary>
    internal static double[] Difference(double[] y, int lag)
    {
        if (y.Length <= lag)
        {
            return Array.Empty<double>();
        }

        var result = new double[y.Length - lag];
        for (int t = lag; t < y.Length; t++) result[t - lag] = y[t] - y[t - lag];
        return result;
    }

    /// <summary>
    /// The coefficients of <c>(1 - B)^d (1 - B^m)^D</c>, constant term first. The differenced series is
    /// <c>w[t] = Σ c[k] y[t - k]</c>, and a forecast is undone with <c>y[t] = w[t] - Σ_{k ≥ 1} c[k] y[t - k]</c>.
    /// </summary>
    internal static double[] DifferencingPolynomial(int d, int seasonalD, int period)
    {
        var polynomial = new[] { 1.0 };
        for (int i = 0; i < d; i++) polynomial = MultiplyByOneMinusLag(polynomial, 1);
        for (int i = 0; i < seasonalD && period > 0; i++) polynomial = MultiplyByOneMinusLag(polynomial, period);
        return polynomial;
    }

    /// <summary>Applies a differencing polynomial; the result is shorter than the input by its degree.</summary>
    internal static double[] ApplyDifferencing(double[] y, double[] polynomial)
    {
        int degree = polynomial.Length - 1;
        if (y.Length <= degree)
        {
            return Array.Empty<double>();
        }

        var w = new double[y.Length - degree];
        for (int t = degree; t < y.Length; t++)
        {
            double value = 0.0;
            for (int k = 0; k <= degree; k++)
            {
                if (polynomial[k] != 0.0) value += polynomial[k] * y[t - k];
            }

            w[t - degree] = value;
        }

        return w;
    }

    /// <summary>
    /// Fits <c>w[t] = c + Σ φ_l w[t - l] + Σ θ_l e[t - l] + e[t]</c> by the Hannan-Rissanen method: a long
    /// autoregression supplies estimates of the innovations, then one least-squares regression on the lags of the
    /// series and of those innovations gives every coefficient together. With no moving-average lags it is
    /// ordinary conditional least squares. With moving-average lags the regression is then repeated on the
    /// innovations of its own fit, up to <paramref name="maxIterations"/> times, for as long as each pass lowers
    /// the conditional sum of squares by more than <paramref name="tolerance"/> of it: the long autoregression's
    /// residuals are only a first estimate of the innovations.
    /// </summary>
    /// <param name="w">The (differenced) series.</param>
    /// <param name="arLags">The autoregressive lags, each at least 1.</param>
    /// <param name="maLags">The moving-average lags, each at least 1.</param>
    /// <param name="constant">Whether to fit the constant.</param>
    /// <param name="maxIterations">The most repeats of the regression on the fit's own innovations; 0 for none.</param>
    /// <param name="tolerance">The relative fall in the conditional sum of squares below which the repeats stop.</param>
    internal static ArmaFit FitArma(
        double[] w, int[] arLags, int[] maLags, bool constant, int maxIterations = 0, double tolerance = 0.0)
    {
        // With a constant, the lags are fitted on the series less its mean and the constant follows from the
        // coefficients, c = mean (1 - Σ φ). A level is then never traded against a lag coefficient: a flat series
        // gets its level and zero coefficients, and shrinking a coefficient later leaves the level where it was.
        double mean = constant ? Mean(w) : 0.0;
        if (constant && w.Length > 0)
        {
            var centred = new double[w.Length];
            for (int t = 0; t < w.Length; t++) centred[t] = w[t] - mean;
            var inner = FitArma(centred, arLags, maLags, constant: false, maxIterations, tolerance);
            double arSum = 0.0;
            for (int i = 0; i < inner.Ar.Length; i++) arSum += inner.Ar[i];
            inner.Constant = mean * (1.0 - arSum);
            inner.Residuals = InnovationsOf(inner, w);
            return inner;
        }

        int n = w.Length;
        int maxAr = arLags.Length == 0 ? 0 : arLags.Max();
        int maxMa = maLags.Length == 0 ? 0 : maLags.Max();
        var fit = new ArmaFit { ArLags = arLags, MaLags = maLags, Ar = new double[arLags.Length], Ma = new double[maLags.Length] };

        double[] innovations = Array.Empty<double>();
        int longOrder = 0;
        if (maLags.Length > 0)
        {
            longOrder = Math.Min(Math.Max(Math.Max(maxAr, maxMa) + (int)Math.Ceiling(Math.Log(Math.Max(n, 2))), 4), n / 3);
            innovations = longOrder >= 1 ? LongAutoregressionResiduals(w, longOrder) : Array.Empty<double>();
        }

        bool useMa = maLags.Length > 0 && innovations.Length > 0;
        int start = useMa ? Math.Max(maxAr, longOrder + maxMa) : maxAr;
        int terms = (constant ? 1 : 0) + arLags.Length + (useMa ? maLags.Length : 0);
        if (useMa && n - start < terms + 2)
        {
            // Too few rows to place the moving-average lags after the long autoregression's burn-in.
            useMa = false;
            start = maxAr;
            terms = (constant ? 1 : 0) + arLags.Length;
        }

        int rows = n - start;
        if (rows < terms + 1 || rows <= 0)
        {
            // Not enough data for the lags asked for: the level alone.
            fit.Constant = constant && n > 0 ? Mean(w) : 0.0;
            fit.Residuals = InnovationsOf(fit, w);
            return fit;
        }

        var columns = new double[terms][];
        int column = 0;
        if (constant)
        {
            columns[column] = new double[rows];
            for (int r = 0; r < rows; r++) columns[column][r] = 1.0;
            column++;
        }

        foreach (int lag in arLags)
        {
            columns[column] = new double[rows];
            for (int r = 0; r < rows; r++) columns[column][r] = w[start + r - lag];
            column++;
        }

        if (useMa)
        {
            foreach (int lag in maLags)
            {
                columns[column] = new double[rows];
                for (int r = 0; r < rows; r++) columns[column][r] = innovations[start + r - lag];
                column++;
            }
        }

        var target = new double[rows];
        Array.Copy(w, start, target, 0, rows);
        double[] beta = LeastSquares(columns, target);

        column = 0;
        if (constant) fit.Constant = beta[column++];
        for (int i = 0; i < arLags.Length; i++) fit.Ar[i] = beta[column++];
        if (useMa)
        {
            for (int i = 0; i < maLags.Length; i++) fit.Ma[i] = beta[column++];
        }

        Stabilize(fit);
        fit.Residuals = InnovationsOf(fit, w);
        if (useMa) Refine(fit, w, maxIterations, tolerance);
        return fit;
    }

    // Repeats the regression of the series on its own lags and the lagged innovations of the current fit. A pass
    // is kept only when it lowers the conditional sum of squares, so the fit never gets worse than the one it
    // started from.
    private static void Refine(ArmaFit fit, double[] w, int maxIterations, double tolerance)
    {
        int maxAr = fit.ArLags.Length == 0 ? 0 : fit.ArLags.Max();
        int start = Math.Max(maxAr, fit.MaLags.Max());
        int terms = fit.ArLags.Length + fit.MaLags.Length;
        int rows = w.Length - start;
        if (rows < terms + 2) return;

        var target = new double[rows];
        Array.Copy(w, start, target, 0, rows);
        double best = SumOfSquares(fit.Residuals, start);
        for (int iteration = 0; iteration < maxIterations; iteration++)
        {
            if (AiDotNet.Helpers.BuildCancellation.Token.IsCancellationRequested) break;
            var columns = new double[terms][];
            int column = 0;
            foreach (int lag in fit.ArLags)
            {
                columns[column] = new double[rows];
                for (int r = 0; r < rows; r++) columns[column][r] = w[start + r - lag];
                column++;
            }

            foreach (int lag in fit.MaLags)
            {
                columns[column] = new double[rows];
                for (int r = 0; r < rows; r++) columns[column][r] = fit.Residuals[start + r - lag];
                column++;
            }

            double[] beta = LeastSquares(columns, target);
            var candidate = new ArmaFit
            {
                ArLags = fit.ArLags,
                MaLags = fit.MaLags,
                Ar = new double[fit.ArLags.Length],
                Ma = new double[fit.MaLags.Length],
                Constant = fit.Constant,
            };
            Array.Copy(beta, 0, candidate.Ar, 0, candidate.Ar.Length);
            Array.Copy(beta, candidate.Ar.Length, candidate.Ma, 0, candidate.Ma.Length);
            Stabilize(candidate);
            candidate.Residuals = InnovationsOf(candidate, w);
            double sum = SumOfSquares(candidate.Residuals, start);
            if (!(sum < best)) return;

            double fall = best - sum;
            fit.Ar = candidate.Ar;
            fit.Ma = candidate.Ma;
            fit.Residuals = candidate.Residuals;
            best = sum;
            if (!(fall > tolerance * best)) return;
        }
    }

    /// <summary>
    /// The one-step innovations of a fit over a series: <c>e[t] = w[t] - c - Σ φ_l w[t - l] - Σ θ_l e[t - l]</c>,
    /// zero until every autoregressive lag is available.
    /// </summary>
    internal static double[] InnovationsOf(ArmaFit fit, double[] w) => Recursion(fit, w, out _);

    /// <summary>
    /// Runs the fitted recursion over a series, returning the innovations and, in <paramref name="predicted"/>,
    /// the one-step prediction of each value (zero until every autoregressive lag is available).
    /// </summary>
    internal static double[] Recursion(ArmaFit fit, double[] w, out double[] predicted)
    {
        int n = w.Length;
        var e = new double[n];
        predicted = new double[n];
        int maxAr = fit.ArLags.Length == 0 ? 0 : fit.ArLags.Max();
        for (int t = maxAr; t < n; t++)
        {
            double value = fit.Constant;
            for (int i = 0; i < fit.ArLags.Length; i++) value += fit.Ar[i] * w[t - fit.ArLags[i]];
            for (int i = 0; i < fit.MaLags.Length; i++)
            {
                int index = t - fit.MaLags[i];
                if (index >= 0) value += fit.Ma[i] * e[index];
            }

            predicted[t] = value;
            e[t] = w[t] - value;
        }

        return e;
    }

    /// <summary>
    /// Forecasts <paramref name="steps"/> values past the end of <paramref name="w"/>; future innovations are zero.
    /// </summary>
    internal static double[] ForecastArma(ArmaFit fit, double[] w, double[] innovations, int steps)
    {
        int n = w.Length;
        var extended = new double[n + steps];
        Array.Copy(w, extended, n);
        for (int h = 0; h < steps; h++)
        {
            int t = n + h;
            double predicted = fit.Constant;
            for (int i = 0; i < fit.ArLags.Length; i++)
            {
                int index = t - fit.ArLags[i];
                if (index >= 0) predicted += fit.Ar[i] * extended[index];
            }

            for (int i = 0; i < fit.MaLags.Length; i++)
            {
                int index = t - fit.MaLags[i];
                if (index >= 0 && index < n) predicted += fit.Ma[i] * innovations[index];
            }

            extended[t] = predicted;
        }

        var forecast = new double[steps];
        Array.Copy(extended, n, forecast, 0, steps);
        return forecast;
    }

    /// <summary>
    /// Turns forecasts of the differenced series back into forecasts of the series itself, continuing from
    /// <paramref name="history"/>.
    /// </summary>
    internal static double[] Integrate(double[] differencedForecast, double[] history, double[] polynomial)
    {
        int degree = polynomial.Length - 1;
        int n = history.Length;
        var extended = new double[n + differencedForecast.Length];
        Array.Copy(history, extended, n);
        for (int h = 0; h < differencedForecast.Length; h++)
        {
            int t = n + h;
            double value = differencedForecast[h];
            for (int k = 1; k <= degree; k++)
            {
                if (polynomial[k] != 0.0 && t - k >= 0) value -= polynomial[k] * extended[t - k];
            }

            extended[t] = value;
        }

        var forecast = new double[differencedForecast.Length];
        Array.Copy(extended, n, forecast, 0, forecast.Length);
        return forecast;
    }

    /// <summary>
    /// The lags of an additive seasonal model: 1 to <paramref name="count"/>, then the first
    /// <paramref name="seasonalCount"/> multiples of <paramref name="period"/>. A seasonal lag that repeats a
    /// regular one stays as its own term; least squares gives one of the pair a zero coefficient.
    /// </summary>
    internal static int[] Lags(int count, int seasonalCount, int period)
    {
        var lags = new List<int>();
        for (int lag = 1; lag <= count; lag++) lags.Add(lag);
        if (period >= 2)
        {
            for (int j = 1; j <= seasonalCount; j++)
            {
                lags.Add(j * period);
            }
        }

        return lags.ToArray();
    }

    /// <summary>
    /// Settles the seasonal period and the two differencing orders, choosing from the data whatever the caller
    /// left open. The seasonal order is chosen first and the regular order on the seasonally differenced series,
    /// the order <c>forecast::auto.arima</c> takes them in.
    /// </summary>
    internal static (int Period, int D, int SeasonalD) ResolveOrders(
        double[] y, int configuredPeriod, bool detectPeriod, int d, bool chooseD, int seasonalD, bool chooseSeasonalD)
    {
        int period = configuredPeriod >= 2 ? configuredPeriod : detectPeriod ? DetectSeasonalPeriod(y) : 0;
        if (period < 2)
        {
            period = 0;
            seasonalD = 0;
        }
        else if (chooseSeasonalD)
        {
            seasonalD = SeasonalDifferences(y, period);
        }

        if (chooseD)
        {
            d = RegularDifferences(seasonalD > 0 ? ApplyDifferencing(y, DifferencingPolynomial(0, seasonalD, period)) : y);
        }

        return (period, Math.Max(0, d), Math.Max(0, seasonalD));
    }

    /// <summary>
    /// Assembles the recursion from a model's stored coefficients. With <paramref name="multiplicative"/> (an exact
    /// maximum-likelihood fit) the regular and seasonal polynomials multiply, <c>φ(L) Φ(L^s)</c> and
    /// <c>θ(L) Θ(L^s)</c>, so the product holds the cross lags <c>i + j s</c> as well. Without it (the Hannan-Rissanen
    /// fallback, which regresses on the regular and seasonal lags side by side) the terms add, on lags
    /// <c>1 … p</c> and <c>s … P s</c> only. The two are different equations for the same coefficients.
    /// </summary>
    internal static ArmaFit Compose(
        double[] ar, double[] seasonalAr, double[] ma, double[] seasonalMa, double constant, int period, bool multiplicative)
    {
        if (period < 2)
        {
            seasonalAr = Array.Empty<double>();
            seasonalMa = Array.Empty<double>();
        }

        if (!multiplicative)
        {
            return new ArmaFit
            {
                ArLags = Lags(ar.Length, seasonalAr.Length, period),
                Ar = ar.Concat(seasonalAr).ToArray(),
                MaLags = Lags(ma.Length, seasonalMa.Length, period),
                Ma = ma.Concat(seasonalMa).ToArray(),
                Constant = constant,
            };
        }

        int[] arLags = ArimaMaximumLikelihood.ProductLags(ar.Length, seasonalAr.Length, period);
        int[] maLags = ArimaMaximumLikelihood.ProductLags(ma.Length, seasonalMa.Length, period);
        double[] arProduct = ArimaMaximumLikelihood.Expand(ar, seasonalAr, period, autoregressive: true);
        double[] maProduct = ArimaMaximumLikelihood.Expand(ma, seasonalMa, period, autoregressive: false);
        return new ArmaFit
        {
            ArLags = arLags,
            Ar = arLags.Select(lag => arProduct[lag - 1]).ToArray(),
            MaLags = maLags,
            Ma = maLags.Select(lag => maProduct[lag - 1]).ToArray(),
            Constant = constant,
        };
    }

    /// <summary>
    /// The prediction at each position in time, counted from the first value of <paramref name="series"/>: inside
    /// the series the one-step prediction from the values before it, past its end the forecast that many steps
    /// ahead.
    /// </summary>
    internal static double[] PredictAt(ArmaFit fit, double[] polynomial, double[] series, int[] positions, bool exact = false)
    {
        int n = series.Length;
        int furthest = positions.Length == 0 ? -1 : positions.Max();
        double[] fitted = positions.Any(position => position < n) ? FittedSeries(fit, polynomial, series, exact) : Array.Empty<double>();
        double[] forecast = furthest >= n
            ? ForecastSeries(fit, polynomial, series, EnsureHorizon((long)furthest - n + 1), exact)
            : Array.Empty<double>();
        var values = new double[positions.Length];
        for (int i = 0; i < positions.Length; i++)
        {
            values[i] = positions[i] < n ? fitted[positions[i]] : forecast[positions[i] - n];
        }

        return values;
    }

    /// <summary>
    /// Forecasts <paramref name="steps"/> values past the end of <paramref name="history"/>: difference, run the
    /// fitted recursion forward from the innovations the history implies, and integrate back. With
    /// <paramref name="exact"/> a stationary recursion is run forward from the Kalman-filtered state instead, the
    /// exact forecast that goes with a maximum-likelihood fit (the conditional innovations start from zero and
    /// differ from it while a moving-average root lies near the unit circle).
    /// </summary>
    /// <exception cref="ArgumentException">The history is not longer than the differencing reaches back.</exception>
    internal static double[] ForecastSeries(ArmaFit fit, double[] polynomial, double[] history, int steps, bool exact = false)
    {
        // Integration reaches back as far as the polynomial's degree, and that much history is enough: with
        // exactly that much the differenced series is empty and the recursion starts from its constant.
        int degree = polynomial.Length - 1;
        if (history.Length < degree)
        {
            throw new ArgumentException(
                $"History length ({history.Length}) must be at least {degree} to support the model's differencing.",
                nameof(history));
        }

        double[] w = ApplyDifferencing(history, polynomial);
        double[]? filtered = exact ? ArimaMaximumLikelihood.Forecast(fit, w, steps) : null;
        return Integrate(filtered ?? ForecastArma(fit, w, InnovationsOf(fit, w), steps), history, polynomial);
    }

    /// <summary>
    /// The one-step-ahead prediction of every value of <paramref name="y"/> from the values before it. Until the
    /// differencing and the lags have enough history there is no model prediction, and the previous value stands in
    /// (the first value stands for itself).
    /// </summary>
    /// <remarks>
    /// With <paramref name="exact"/> the differenced values are predicted by the Kalman filter that
    /// <see cref="ForecastSeries"/> continues in exact mode, so the in-sample prediction of a value is the one-step
    /// forecast from the history before it; the filter needs no autoregressive warm-up, only the differencing. When
    /// that filter cannot run (a non-stationary recursion) the conditional recursion is used, as the forecast does.
    /// </remarks>
    internal static double[] FittedSeries(ArmaFit fit, double[] polynomial, double[] y, bool exact = false)
    {
        int n = y.Length;
        int degree = polynomial.Length - 1;
        var fitted = new double[n];
        double[] w = ApplyDifferencing(y, polynomial);
        double[]? filtered = exact ? ArimaMaximumLikelihood.OneStepPredictions(fit, w) : null;
        double[] predicted;
        if (filtered is null)
        {
            Recursion(fit, w, out predicted);
        }
        else
        {
            predicted = filtered;
        }

        int warmup = filtered is null ? FirstModelledIndex(fit, polynomial) : degree;
        for (int t = 0; t < n; t++)
        {
            if (t >= warmup && t - degree < predicted.Length)
            {
                // The prediction of the differenced value, integrated with the observations before t.
                double value = predicted[t - degree];
                for (int k = 1; k <= degree; k++)
                {
                    if (polynomial[k] != 0.0) value -= polynomial[k] * y[t - k];
                }

                fitted[t] = value;
            }
            else if (t > 0)
            {
                fitted[t] = y[t - 1];
            }
            else
            {
                // Nothing precedes the first value. An undifferenced model predicts its long-run level; a
                // differenced one has no level, and the prediction is zero (what statsmodels reports as the first
                // fitted value of a differenced ARIMA).
                fitted[t] = degree == 0 ? LongRunLevel(fit) : 0.0;
            }
        }

        return fitted;
    }

    /// <summary>
    /// The first position of a series at which the model itself predicts: the differencing and every
    /// autoregressive lag have the history they need. Before it, <see cref="FittedSeries"/> stands in a value.
    /// </summary>
    internal static int FirstModelledIndex(ArmaFit fit, double[] polynomial) =>
        polynomial.Length - 1 + (fit.ArLags.Length == 0 ? 0 : fit.ArLags.Max());

    // The level the recursion settles at: c / (1 - Σ φ).
    private static double LongRunLevel(ArmaFit fit)
    {
        double remainder = 1.0;
        for (int i = 0; i < fit.Ar.Length; i++) remainder -= fit.Ar[i];
        return Math.Abs(remainder) > 1e-8 ? fit.Constant / remainder : fit.Constant;
    }

    /// <summary>
    /// Chooses the deterministic part of a series, <c>level + slope * t + seasonal[t mod period]</c> with
    /// <c>t</c> counted from the first observation: a level, a level with a linear trend, and either with one
    /// level per phase of the season when the series holds two full seasons. The candidates are compared by the
    /// BIC of an autoregression of order <paramref name="arOrder"/> on what each leaves.
    /// </summary>
    /// <param name="period">The seasonal period; below 2 for none.</param>
    /// <param name="regressors">
    /// Further columns the series is regressed on together with the baseline (intervention indicators, exogenous
    /// inputs), each as long as the series; their coefficients are returned in the same order.
    /// </param>
    internal static (double Level, double Slope, double[] Seasonal, double[] Coefficients) ChooseBaseline(
        double[] series, AiDotNet.Enums.AutoRegressiveTrend trend, int period, int arOrder, double[][]? regressors = null)
    {
        regressors ??= Array.Empty<double[]>();
        if (series.Length == 0)
        {
            return (0.0, 0.0, Array.Empty<double>(), new double[regressors.Length]);
        }

        var terms = ChooseBaselineTerms(series, trend, period, arOrder, regressors);
        if (!terms.Constant)
        {
            // No level or trend, but the regressors still explain what they explain.
            double[] only = regressors.Length == 0 ? Array.Empty<double>() : LeastSquares(regressors, series);
            return (0.0, 0.0, Array.Empty<double>(), only);
        }

        return FitBaseline(series, terms.Linear, terms.Period, regressors);
    }

    /// <summary>
    /// The terms <see cref="ChooseBaseline"/> picks: whether there is a level at all (not for
    /// <see cref="AiDotNet.Enums.AutoRegressiveTrend.None"/>), whether a linear trend, and the seasonal period of the
    /// per-phase levels (0 for none).
    /// </summary>
    internal static (bool Constant, bool Linear, int Period) ChooseBaselineTerms(
        double[] series, AiDotNet.Enums.AutoRegressiveTrend trend, int period, int arOrder, double[][]? regressors = null)
    {
        int n = series.Length;
        regressors ??= Array.Empty<double[]>();
        if (trend == AiDotNet.Enums.AutoRegressiveTrend.None || n == 0)
        {
            return (false, false, 0);
        }

        arOrder = Math.Max(1, arOrder);
        // A seasonal level per phase needs at least two full cycles to be more than a copy of the data.
        bool seasonalPossible = period >= 2 && n >= 2L * period + arOrder + 2;
        bool[] trends = trend switch
        {
            AiDotNet.Enums.AutoRegressiveTrend.Constant => new[] { false },
            AiDotNet.Enums.AutoRegressiveTrend.ConstantAndLinear => new[] { true },
            // A trend cannot be told from noise on a handful of points.
            _ => n >= 10 + arOrder ? new[] { false, true } : new[] { false },
        };

        (bool Constant, bool Linear, int Period) best = (true, false, 0);
        double bestScore = double.PositiveInfinity;
        foreach (bool seasonal in seasonalPossible ? new[] { false, true } : new[] { false })
        {
            foreach (bool linear in trends)
            {
                var candidate = FitBaseline(series, linear, seasonal ? period : 0, regressors);
                double score = BaselineBic(series, candidate.Level, candidate.Slope, candidate.Seasonal, arOrder, regressors, candidate.Coefficients);
                if (score < bestScore)
                {
                    bestScore = score;
                    best = (true, linear, seasonal ? period : 0);
                }
            }
        }

        return best;
    }

    /// <summary>
    /// The columns of a baseline's regression, in the order <see cref="BaselineFromCoefficients"/> reads them: a
    /// column of ones (with <paramref name="constant"/>), time from the first observation (with
    /// <paramref name="linear"/>), one dummy per phase after the first (with a period of 2 or more), then the
    /// regressors.
    /// </summary>
    internal static double[][] BaselineColumns(int n, bool constant, bool linear, int period, double[][]? regressors = null)
    {
        var columns = new List<double[]>();
        if (constant)
        {
            var ones = new double[n];
            for (int t = 0; t < n; t++) ones[t] = 1.0;
            columns.Add(ones);
            if (linear)
            {
                var time = new double[n];
                for (int t = 0; t < n; t++) time[t] = t;
                columns.Add(time);
            }

            for (int phase = 1; phase < period; phase++)
            {
                var dummy = new double[n];
                for (int t = phase; t < n; t += period) dummy[t] = 1.0;
                columns.Add(dummy);
            }
        }

        if (regressors is not null) columns.AddRange(regressors);
        return columns.ToArray();
    }

    /// <summary>The baseline the coefficients of <see cref="BaselineColumns"/> describe.</summary>
    internal static (double Level, double Slope, double[] Seasonal, double[] Coefficients) BaselineFromCoefficients(
        double[] beta, bool constant, bool linear, int period, int regressorCount)
    {
        int index = 0;
        double level = constant ? beta[index++] : 0.0;
        double slope = constant && linear ? beta[index++] : 0.0;
        var seasonal = new double[constant && period >= 2 ? period : 0];
        for (int phase = 1; phase < seasonal.Length; phase++) seasonal[phase] = beta[index++];
        var coefficients = new double[regressorCount];
        Array.Copy(beta, index, coefficients, 0, regressorCount);
        return (level, slope, seasonal, coefficients);
    }

    /// <summary>The value of a baseline from <see cref="ChooseBaseline"/> at time <paramref name="time"/>.</summary>
    internal static double BaselineAt(double level, double slope, double[] seasonal, int time)
    {
        double value = level + slope * time;
        if (seasonal.Length > 0)
        {
            value += seasonal[((time % seasonal.Length) + seasonal.Length) % seasonal.Length];
        }

        return value;
    }

    // Least squares of the series on a constant, optionally time, optionally one dummy per phase after the first, and
    // the regressors: the columns of BaselineColumns, decoded by BaselineFromCoefficients, so candidate selection and
    // the joint likelihood fit share one definition of where the seasonal terms end and the regressors begin.
    private static (double Level, double Slope, double[] Seasonal, double[] Coefficients) FitBaseline(
        double[] series, bool trend, int period, double[][] regressors)
    {
        if (!trend && period == 0 && regressors.Length == 0)
        {
            return (Mean(series), 0.0, Array.Empty<double>(), Array.Empty<double>());
        }

        double[] beta = LeastSquares(BaselineColumns(series.Length, true, trend, period, regressors), series);
        return BaselineFromCoefficients(beta, true, trend, period, regressors.Length);
    }

    // BIC of the autoregression fitted on the series less this baseline, on the rows every candidate shares.
    private static double BaselineBic(
        double[] series, double level, double slope, double[] seasonal, int arOrder, double[][] regressors, double[] coefficients)
    {
        int n = series.Length;
        var deviations = new double[n];
        for (int t = 0; t < n; t++)
        {
            double explained = BaselineAt(level, slope, seasonal, t);
            for (int k = 0; k < regressors.Length; k++) explained += coefficients[k] * regressors[k][t];
            deviations[t] = series[t] - explained;
        }

        int rows = n - arOrder;
        if (rows <= 0)
        {
            return double.PositiveInfinity;
        }

        var fit = FitArma(deviations, Enumerable.Range(1, arOrder).ToArray(), Array.Empty<int>(), constant: false);
        double sumSquares = 0.0;
        for (int t = arOrder; t < n; t++) sumSquares += fit.Residuals[t] * fit.Residuals[t];

        int parameters = 1 + (slope != 0.0 ? 1 : 0) + Math.Max(0, seasonal.Length - 1) + arOrder;
        // A perfect fit has no residual variance to compare; the floor leaves the choice to the parameter count.
        double variance = Math.Max(sumSquares / rows, 1e-300);
        return rows * Math.Log(variance) + parameters * Math.Log(rows);
    }

    /// <summary>
    /// Least squares by Householder QR with column pivoting. A column that adds nothing to the ones already used
    /// (a flat series differences to zeros; two dummies can coincide) gets a zero coefficient instead of failing.
    /// </summary>
    /// <remarks>
    /// Every nonzero column is scaled to unit length before the factorisation and its coefficient scaled back after,
    /// so the rank test compares each column with its own size rather than with the largest column's: a regressor
    /// in units of 1e12 next to a column of ones would otherwise make the ones column look negligible and drop the
    /// intercept. Which terms are fitted therefore does not depend on the units of the regressors.
    /// </remarks>
    /// <param name="columns">The regressors, one array per column, all of the target's length.</param>
    /// <param name="target">The values to fit.</param>
    internal static double[] LeastSquares(double[][] columns, double[] target)
    {
        int k = columns.Length;
        int rows = target.Length;
        var beta = new double[k];
        if (k == 0 || rows == 0)
        {
            return beta;
        }

        var a = new double[k][];
        var scale = new double[k];
        for (int j = 0; j < k; j++)
        {
            a[j] = (double[])columns[j].Clone();
            // The largest magnitude first, so the length itself neither overflows nor underflows.
            double magnitude = 0.0;
            for (int t = 0; t < a[j].Length; t++) magnitude = Math.Max(magnitude, Math.Abs(a[j][t]));
            double length = magnitude > 0.0 && !double.IsInfinity(magnitude)
                ? magnitude * Math.Sqrt(SumOfSquares(Scaled(a[j], 1.0 / magnitude), 0))
                : 0.0;
            scale[j] = length > 0.0 && !double.IsInfinity(length) ? length : 1.0;
            if (length > 0.0 && !double.IsInfinity(length))
            {
                for (int t = 0; t < a[j].Length; t++) a[j][t] /= length;
            }
        }

        var b = (double[])target.Clone();
        var order = new int[k];
        var norms = new double[k];
        double largest = 0.0;
        for (int j = 0; j < k; j++)
        {
            order[j] = j;
            norms[j] = SumOfSquares(a[j], 0);
            largest = Math.Max(largest, norms[j]);
        }

        double tolerance = largest * 1e-20 * Math.Max(rows, k);
        int rank = 0;
        int steps = Math.Min(rows, k);
        var diagonal = new double[k];
        for (int step = 0; step < steps; step++)
        {
            int pivot = step;
            for (int j = step + 1; j < k; j++)
            {
                if (norms[j] > norms[pivot]) pivot = j;
            }

            if (!(norms[pivot] > tolerance))
            {
                break;
            }

            if (pivot != step)
            {
                (a[step], a[pivot]) = (a[pivot], a[step]);
                (order[step], order[pivot]) = (order[pivot], order[step]);
                (norms[step], norms[pivot]) = (norms[pivot], norms[step]);
            }

            double[] v = a[step];
            double alpha = Math.Sqrt(SumOfSquares(v, step));
            if (v[step] > 0.0) alpha = -alpha;
            double head = v[step] - alpha;
            double vNorm = head * head + SumOfSquares(v, step + 1);
            diagonal[step] = alpha;
            v[step] = head;
            if (vNorm > 0.0)
            {
                for (int j = step + 1; j < k; j++) Reflect(v, vNorm, a[j], step);
                Reflect(v, vNorm, b, step);
            }

            for (int j = step + 1; j < k; j++) norms[j] = SumOfSquares(a[j], step + 1);
            rank++;
        }

        // Back substitution on the upper triangle: R[i][j] is a[j][i] for j > i, and the diagonal is kept apart.
        var solution = new double[k];
        for (int i = rank - 1; i >= 0; i--)
        {
            double value = b[i];
            for (int j = i + 1; j < rank; j++) value -= a[j][i] * solution[j];
            solution[i] = value / diagonal[i];
        }

        for (int i = 0; i < k; i++) beta[order[i]] = solution[i] / scale[order[i]];
        return beta;
    }

    private static double[] Scaled(double[] x, double factor)
    {
        var scaled = new double[x.Length];
        for (int i = 0; i < x.Length; i++) scaled[i] = x[i] * factor;
        return scaled;
    }

    /// <summary>Sample autocorrelations at lags 0 to <paramref name="maxLag"/>; empty for a constant series.</summary>
    internal static double[] Autocorrelations(double[] x, int maxLag)
    {
        int n = x.Length;
        double mean = Mean(x);
        double denominator = 0.0;
        for (int t = 0; t < n; t++) denominator += (x[t] - mean) * (x[t] - mean);
        if (!(denominator > 0.0))
        {
            return Array.Empty<double>();
        }

        var acf = new double[maxLag + 1];
        for (int k = 0; k <= maxLag && k < n; k++)
        {
            double numerator = 0.0;
            for (int t = k; t < n; t++) numerator += (x[t] - mean) * (x[t - k] - mean);
            acf[k] = numerator / denominator;
        }

        return acf;
    }

    internal static double Mean(double[] x)
    {
        if (x.Length == 0) return 0.0;
        double sum = 0.0;
        for (int i = 0; i < x.Length; i++) sum += x[i];
        return sum / x.Length;
    }

    private static double Variance(double[] x)
    {
        double mean = Mean(x), sum = 0.0;
        for (int i = 0; i < x.Length; i++) sum += (x[i] - mean) * (x[i] - mean);
        return x.Length == 0 ? 0.0 : sum / x.Length;
    }

    private static double SumOfSquares(double[] x, int from)
    {
        double sum = 0.0;
        for (int i = from; i < x.Length; i++) sum += x[i] * x[i];
        return sum;
    }

    // x <- x - 2 v (v . x) / (v . v), on the elements from `from` on.
    private static void Reflect(double[] v, double vNorm, double[] x, int from)
    {
        double dot = 0.0;
        for (int i = from; i < x.Length; i++) dot += v[i] * x[i];
        double scale = 2.0 * dot / vNorm;
        for (int i = from; i < x.Length; i++) x[i] -= scale * v[i];
    }

    private static double[] MultiplyByOneMinusLag(double[] polynomial, int lag)
    {
        var result = new double[polynomial.Length + lag];
        for (int i = 0; i < polynomial.Length; i++)
        {
            result[i] += polynomial[i];
            result[i + lag] -= polynomial[i];
        }

        return result;
    }

    // Residuals of an autoregression of the given order with a constant; zero for the first `order` values.
    private static double[] LongAutoregressionResiduals(double[] w, int order)
    {
        int n = w.Length;
        int rows = n - order;
        if (rows < order + 2)
        {
            return Array.Empty<double>();
        }

        var columns = new double[order + 1][];
        columns[0] = new double[rows];
        for (int r = 0; r < rows; r++) columns[0][r] = 1.0;
        for (int lag = 1; lag <= order; lag++)
        {
            columns[lag] = new double[rows];
            for (int r = 0; r < rows; r++) columns[lag][r] = w[order + r - lag];
        }

        var target = new double[rows];
        Array.Copy(w, order, target, 0, rows);
        double[] beta = LeastSquares(columns, target);
        var residuals = new double[n];
        for (int r = 0; r < rows; r++)
        {
            double predicted = beta[0];
            for (int lag = 1; lag <= order; lag++) predicted += beta[lag] * columns[lag][r];
            residuals[order + r] = target[r] - predicted;
        }

        return residuals;
    }

    /// <summary>
    /// Whether the moving-average polynomial 1 + Σ θ_j L^j is invertible: every root lies strictly outside the unit
    /// circle, so an error enters the innovation recursion e[t] = … - Σ θ_j e[t - j] and dies away instead of growing
    /// without limit (statsmodels' <c>enforce_invertibility</c>). Schur-Cohn step-down: the polynomial is invertible
    /// exactly when each partial autocorrelation the Durbin-Levinson recursion run backwards recovers from it lies
    /// strictly inside (-1, 1).
    /// </summary>
    internal static bool IsInvertibleMa(double[] ma)
    {
        // 1 + Σ θ_j L^j = 1 - Σ φ_j L^j with φ = -θ, the autoregressive form the step-down runs on.
        var current = new double[ma.Length];
        for (int j = 0; j < ma.Length; j++)
        {
            if (double.IsNaN(ma[j]) || double.IsInfinity(ma[j])) return false;
            current[j] = -ma[j];
        }

        for (int k = current.Length - 1; k >= 0; k--)
        {
            double r = current[k];
            if (!(Math.Abs(r) < 1.0)) return false;
            double denominator = 1.0 - r * r;
            var lower = new double[k];
            for (int i = 0; i < k; i++) lower[i] = (current[i] + r * current[k - 1 - i]) / denominator;
            current = lower;
        }

        return true;
    }

    /// <summary>
    /// Keeps the forecast and innovation recursions bounded. Least squares does not constrain the coefficients, and
    /// a fit on a short or nearly non-stationary series can land outside the stationary (autoregressive) or
    /// invertible (moving-average) region, where the recursion grows without limit. The coefficients are shrunk
    /// toward zero until the impulse response of each recursion dies away.
    /// </summary>
    private static void Stabilize(ArmaFit fit)
    {
        Shrink(fit.ArLags, fit.Ar, negate: false);
        Shrink(fit.MaLags, fit.Ma, negate: true);
    }

    // Coefficients that already decay are left exactly as fitted. Otherwise they are scaled down until they do;
    // the scale reaches 1e-12 within the loop, and coefficients that still do not decay there are dropped, which
    // leaves the constant (the level or drift) as the model.
    private static void Shrink(int[] lags, double[] coefficients, bool negate)
    {
        for (int attempt = 0; attempt < 280 && !Decays(lags, coefficients, negate); attempt++)
        {
            for (int i = 0; i < coefficients.Length; i++) coefficients[i] *= 0.9;
        }

        if (!Decays(lags, coefficients, negate))
        {
            Array.Clear(coefficients, 0, coefficients.Length);
        }
    }

    // Whether x[t] = s Σ c_l x[t - l] (s = -1 when negated) started from a unit impulse has died away.
    private static bool Decays(int[] lags, double[] coefficients, bool negate)
    {
        if (lags.Length == 0)
        {
            return true;
        }

        int maxLag = lags.Max();
        int length = Math.Max(20 * maxLag, 400);
        var response = new double[length];
        response[0] = 1.0;
        double sign = negate ? -1.0 : 1.0;
        for (int t = 1; t < length; t++)
        {
            double value = 0.0;
            for (int i = 0; i < lags.Length; i++)
            {
                if (t - lags[i] >= 0) value += sign * coefficients[i] * response[t - lags[i]];
            }

            if (double.IsNaN(value) || Math.Abs(value) > 1e6)
            {
                return false;
            }

            response[t] = value;
        }

        double tail = 0.0;
        for (int t = length - maxLag; t < length; t++) tail = Math.Max(tail, Math.Abs(response[t]));
        return tail < 0.05;
    }
}

/// <summary>A fitted ARMA recursion on a (differenced) series.</summary>
internal sealed class ArmaFit
{
    internal int[] ArLags { get; set; } = Array.Empty<int>();
    internal double[] Ar { get; set; } = Array.Empty<double>();
    internal int[] MaLags { get; set; } = Array.Empty<int>();
    internal double[] Ma { get; set; } = Array.Empty<double>();
    internal double Constant { get; set; }
    internal double[] Residuals { get; set; } = Array.Empty<double>();
}
