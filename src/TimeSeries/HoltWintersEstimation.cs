namespace AiDotNet.TimeSeries;

/// <summary>
/// The fit behind exponential smoothing: the level, trend and seasonal recursion, the starting state, and the
/// search for the smoothing factors and the starting state that minimise the one-step-ahead squared error.
/// </summary>
/// <remarks>
/// Everything works on <c>double[]</c>. The recursion is a scalar walk over the series in which each step
/// depends on the last, so there is no tensor operation to dispatch; the model converts its series once on the
/// way in and its state once on the way out.
/// </remarks>
internal static class HoltWintersEstimation
{
    /// <summary>What a fit learned, and the state it left the series in.</summary>
    internal sealed class Fit
    {
        internal double Alpha { get; set; }
        internal double Beta { get; set; }
        internal double Gamma { get; set; }

        /// <summary>The level before the first observation.</summary>
        internal double InitialLevel { get; set; }

        /// <summary>The trend before the first observation.</summary>
        internal double InitialTrend { get; set; }

        /// <summary>The seasonal factors before the first observation, by position in the season.</summary>
        internal double[] InitialSeasonal { get; set; } = Array.Empty<double>();

        /// <summary>The level after the last observation.</summary>
        internal double Level { get; set; }

        /// <summary>The trend after the last observation.</summary>
        internal double Trend { get; set; }

        /// <summary>The seasonal factors after the last observation, by position in the season.</summary>
        internal double[] Seasonal { get; set; } = Array.Empty<double>();

        /// <summary>The one-step-ahead prediction of every observation.</summary>
        internal double[] Fitted { get; set; } = Array.Empty<double>();

        /// <summary>Whether the seasonal effect is added to the level (true) or multiplies it (false).</summary>
        internal bool Additive { get; set; }

        /// <summary>The mean squared forecast error the fit reached.</summary>
        internal double Score { get; set; } = double.PositiveInfinity;
    }

    /// <summary>
    /// Walks the series once. Each observation is predicted from the state before it,
    /// <c>(level + trend) * season</c> (or <c>level + trend + season</c> for an additive season), and then updates
    /// the level, the trend and its season's effect.
    /// </summary>
    /// <param name="seasonal">The seasonal factors by position in the season; updated in place. Empty for none.</param>
    /// <param name="horizon">
    /// How far ahead the returned error looks. At 1 it is the one-step-ahead error. Above 1, the forecasts 1 to
    /// <paramref name="horizon"/> steps ahead made from the state before an observation are all scored, which
    /// tells a level that chases every observation from one that carries the series forward.
    /// </param>
    /// <returns>The mean squared forecast error, or infinity when the walk leaves the finite numbers.</returns>
    internal static double Run(
        double[] y, double alpha, double beta, double gamma, ref double level, ref double trend, double[] seasonal,
        bool useTrend, double[]? fitted, int horizon = 1, bool additive = false)
    {
        int n = y.Length;
        int period = seasonal.Length;
        // Scoring every horizon from every observation costs n * horizon; on a long series the longer forecasts
        // are scored from evenly spaced observations instead, which keeps a fit linear in the series length.
        int stride = horizon > 1 ? Math.Max(1, (int)((long)n * horizon / MaxScoredForecasts)) : 1;
        double total = 0.0;
        long scored = 0;
        for (int t = 0; t < n; t++)
        {
            double basis = level + trend;
            double season = period > 0 ? seasonal[t % period] : (additive ? 0.0 : 1.0);
            double prediction = additive ? basis + season : basis * season;
            if (fitted is not null) fitted[t] = prediction;
            double error = y[t] - prediction;
            total += error * error;
            scored++;

            if (horizon > 1 && t % stride == 0)
            {
                for (int h = 2; h <= horizon && t + h - 1 < n; h++)
                {
                    int target = t + h - 1;
                    double aheadBasis = level + h * trend;
                    double ahead = period <= 0 ? aheadBasis
                        : additive ? aheadBasis + seasonal[target % period] : aheadBasis * seasonal[target % period];
                    total += (y[target] - ahead) * (y[target] - ahead);
                    scored++;
                }
            }

            double deseasoned = period <= 0 ? y[t] : additive ? y[t] - season : Ratio(y[t], season);
            double newLevel = alpha * deseasoned + (1.0 - alpha) * basis;
            if (useTrend) trend = beta * (newLevel - level) + (1.0 - beta) * trend;
            if (period > 0)
            {
                seasonal[t % period] = gamma * (additive ? y[t] - basis : Ratio(y[t], basis)) + (1.0 - gamma) * season;
            }
            level = newLevel;
        }

        double mean = scored > 0 ? total / scored : 0.0;
        return double.IsNaN(mean) || double.IsInfinity(mean) ? double.PositiveInfinity : mean;
    }

    // The most multi-step forecasts one walk scores.
    internal const int MaxScoredForecasts = 16384;

    // value / divisor, with a vanishing divisor treated as "no seasonal effect" rather than a division by zero.
    private static double Ratio(double value, double divisor) => Math.Abs(divisor) < 1e-300 ? 1.0 : value / divisor;

    /// <summary>
    /// A starting state read off the beginning of the series: for a seasonal series the first season's mean, the
    /// change between the first two seasons and each position's share of the mean; otherwise the straight line
    /// through the first observations. The state is the one before the first observation.
    /// </summary>
    internal static (double Level, double Trend, double[] Seasonal) InitialState(
        double[] y, bool useTrend, int period, bool additive = false)
    {
        int n = y.Length;
        if (n == 0)
        {
            return (0.0, 0.0, period > 0 ? (additive ? new double[period] : Ones(period)) : Array.Empty<double>());
        }

        if (period > 0)
        {
            int seasons = n / period;
            if (seasons <= 0)
            {
                throw new InvalidOperationException(
                    $"Cannot estimate initial seasonal factors: time series length ({n}) is shorter than one " +
                    $"seasonal period ({period}).");
            }

            var seasonal = new double[period];
            double total = 0.0;
            for (int t = 0; t < seasons * period; t++)
            {
                seasonal[t % period] += y[t];
                total += y[t];
            }

            double mean = total / (seasons * period);
            for (int k = 0; k < period; k++)
            {
                // An additive effect is the position's distance from the mean; a multiplicative one its share of it.
                seasonal[k] = additive ? seasonal[k] / seasons - mean
                    : Math.Abs(mean) < 1e-300 ? 1.0 : seasonal[k] / seasons / mean;
            }

            if (additive && useTrend && seasons >= 2)
            {
                // The positions' means carry the trend across the season; take it out so the effects sum to zero
                // around the trend line rather than rising through the season.
                double rise = (Mean(y, period, period) - Mean(y, 0, period)) / period;
                for (int k = 0; k < period; k++) seasonal[k] -= rise * (k - (period - 1) / 2.0);
            }

            double first = Mean(y, 0, period);
            double slope = useTrend && seasons >= 2 ? (Mean(y, period, period) - first) / period : 0.0;
            // The first season's mean sits at its centre; step back to the point before the first observation.
            return (first - slope * ((period - 1) / 2.0 + 1.0), slope, seasonal);
        }

        if (!useTrend || n < 2)
        {
            return (y[0], 0.0, Array.Empty<double>());
        }

        int window = Math.Min(n, 10);
        double meanTime = (window - 1) / 2.0;
        double meanValue = Mean(y, 0, window);
        double covariance = 0.0, variance = 0.0;
        for (int t = 0; t < window; t++)
        {
            covariance += (t - meanTime) * (y[t] - meanValue);
            variance += (t - meanTime) * (t - meanTime);
        }

        double trend = variance > 0.0 ? covariance / variance : 0.0;
        double intercept = meanValue - trend * meanTime;
        return (intercept - trend, trend, Array.Empty<double>());
    }

    /// <summary>
    /// Fits the smoothing factors and the starting level, trend and seasonal factors by minimising the squared
    /// forecast error: a grid over the factors from the read-off starting state, then a box-constrained L-BFGS
    /// search on the exact gradient over the factors and the starting state together, from the best grid points.
    /// </summary>
    /// <param name="horizon">How many steps ahead the fitted error looks; see <see cref="Run"/>.</param>
    internal static Fit Estimate(
        double[] y, bool useTrend, int period, double gridStep, double startAlpha, double startBeta, double startGamma,
        int horizon, bool additive = false)
    {
        if (horizon < 1)
        {
            throw new ArgumentOutOfRangeException(nameof(horizon), horizon, "The fit horizon must be at least 1.");
        }

        if (!(gridStep > 0.0) || gridStep > 1.0)
        {
            throw new ArgumentOutOfRangeException(
                nameof(gridStep), gridStep, "The grid search step must be greater than 0 and at most 1.");
        }

        var (level0, trend0, seasonal0) = InitialState(y, useTrend, period, additive);
        bool seasonalActive = period > 0;

        // Every quantity is a position in one parameter vector [alpha, beta?, gamma?, level, trend?, seasonal...]:
        // the grid scores it, and the gradient search moves all of it at once.
        int smoothing = 1 + (useTrend ? 1 : 0) + (seasonalActive ? 1 : 0);
        int dimensions = smoothing + 1 + (useTrend ? 1 : 0) + period;
        int betaIndex = useTrend ? 1 : -1;
        int gammaIndex = seasonalActive ? smoothing - 1 : -1;
        int levelIndex = smoothing;
        int trendIndex = useTrend ? smoothing + 1 : -1;
        int seasonalStart = smoothing + 1 + (useTrend ? 1 : 0);
        var objective = new HoltWintersObjective(
            y, useTrend, period, horizon, additive, 0, betaIndex, gammaIndex, levelIndex, trendIndex,
            seasonalActive ? seasonalStart : -1, 0.0, 0.0, 0.0, 0.0, 0.0, seasonal0);

        var point = new double[dimensions];
        void Place(double alpha, double beta, double gamma)
        {
            point[0] = alpha;
            if (useTrend) point[betaIndex] = beta;
            if (seasonalActive) point[gammaIndex] = gamma;
            point[levelIndex] = level0;
            if (useTrend) point[trendIndex] = trend0;
            if (seasonalActive) Array.Copy(seasonal0, 0, point, seasonalStart, period);
        }

        double Score(double alpha, double beta, double gamma)
        {
            Place(alpha, beta, gamma);
            return objective.Value(point);
        }

        var grid = new List<double>();
        for (int k = 1; k * gridStep <= 1.0 + 1e-12; k++) grid.Add(Math.Min(1.0, k * gridStep));
        if (grid.Count == 0 || grid[grid.Count - 1] < 1.0) grid.Add(1.0);
        double[] betas = useTrend ? grid.ToArray() : new[] { 0.0 };
        double[] gammas = seasonalActive ? grid.ToArray() : new[] { 0.0 };

        // The best trend and seasonal factor for each level factor on the grid, from the read-off starting state.
        // The squared error has more than one valley (a level that chases every observation fits one step ahead
        // nearly as well as a smooth one and forecasts far worse), so the search starts from several of them.
        double firstAlpha = Clamp01(startAlpha);
        double firstBeta = useTrend ? Clamp01(startBeta) : 0.0;
        double firstGamma = seasonalActive ? Clamp01(startGamma) : 0.0;
        var starts = new List<(double Score, double Alpha, double Beta, double Gamma)>
        {
            (Score(firstAlpha, firstBeta, firstGamma), firstAlpha, firstBeta, firstGamma),
        };
        foreach (double alpha in grid)
        {
            var best = (Score: double.PositiveInfinity, Alpha: alpha, Beta: 0.0, Gamma: 0.0);
            foreach (double beta in betas)
            {
                foreach (double gamma in gammas)
                {
                    double score = Score(alpha, beta, gamma);
                    if (score < best.Score) best = (score, alpha, beta, gamma);
                }
            }

            starts.Add(best);
        }

        starts.Sort((a, b) => a.Score.CompareTo(b.Score));

        // From each of the best starts, a box-constrained L-BFGS over the factors and the starting state together,
        // on the exact gradient of the error (HoltWintersObjective). The factors stay in [0, 1]; a multiplicative
        // seasonal factor multiplies a level, so it stays above zero. The scales are the moves a first step makes.
        double spread = Spread(y);
        var scales = new double[dimensions];
        var lower = new double[dimensions];
        var upper = new double[dimensions];
        for (int k = 0; k < dimensions; k++)
        {
            lower[k] = double.NegativeInfinity;
            upper[k] = double.PositiveInfinity;
        }

        for (int k = 0; k < smoothing; k++)
        {
            scales[k] = 0.05;
            lower[k] = 0.0;
            upper[k] = 1.0;
        }

        scales[levelIndex] = Math.Max(spread * 0.1, 1e-6);
        if (useTrend) scales[trendIndex] = Math.Max(Math.Abs(trend0) * 0.5, Math.Max(spread * 0.01, 1e-6));
        for (int k = 0; k < period; k++)
        {
            scales[seasonalStart + k] = additive ? Math.Max(spread * 0.05, 1e-6) : 0.05;
            if (!additive) lower[seasonalStart + k] = MinimumSeasonalFactor;
        }

        var minimizer = new BoundedLbfgsMinimizer(dimensions);
        BoundedLbfgsMinimizer.Objective withGradient = objective.Evaluate;
        double[] solution = Array.Empty<double>();
        double solutionScore = double.PositiveInfinity;
        int tried = 0;
        foreach (var candidate in starts)
        {
            if (double.IsInfinity(candidate.Score) || tried >= MaxStarts) break;
            tried++;
            var start = new double[dimensions];
            Place(candidate.Alpha, candidate.Beta, candidate.Gamma);
            Array.Copy(point, start, dimensions);

            if (y.Length > dimensions)
            {
                minimizer.Minimize(
                    withGradient, start, lower, upper, scales, FitIterations, FitRelativeTolerance, FitGradientTolerance,
                    ErrorScale(spread));
            }

            double score = objective.Value(start);
            if (score < solutionScore)
            {
                solution = start;
                solutionScore = score;
            }
        }

        var fit = new Fit
        {
            InitialLevel = level0, InitialTrend = useTrend ? trend0 : 0.0, InitialSeasonal = seasonal0,
            Additive = additive, Score = solutionScore,
        };
        if (solution.Length == dimensions)
        {
            int position = 0;
            fit.Alpha = solution[position++];
            fit.Beta = useTrend ? solution[position++] : 0.0;
            fit.Gamma = seasonalActive ? solution[position++] : 0.0;
            fit.InitialLevel = solution[position++];
            fit.InitialTrend = useTrend ? solution[position++] : 0.0;
            var seasonal = new double[period];
            Array.Copy(solution, position, seasonal, 0, period);
            fit.InitialSeasonal = seasonal;
        }
        else
        {
            // No finite start (the series itself is not finite): keep the configured factors.
            fit.Alpha = Clamp01(startAlpha);
            fit.Beta = useTrend ? Clamp01(startBeta) : 0.0;
            fit.Gamma = seasonalActive ? Clamp01(startGamma) : 0.0;
        }

        Replay(fit, y, useTrend);
        return fit;
    }

    // How many valleys of the squared error the fit explores.
    private const int MaxStarts = 4;

    // The gradient search's budget and stopping rules: a step that lowers the error by no more than this fraction
    // of it, or a projected gradient below this fraction of it, ends the search.
    private const int FitIterations = 500;
    private const double FitRelativeTolerance = 1e-13;
    private const double FitGradientTolerance = 1e-10;

    // A multiplicative seasonal factor multiplies the level, so it is kept above zero.
    private const double MinimumSeasonalFactor = 1e-8;

    /// <summary>
    /// The state a history leaves the model in, with the fitted smoothing factors and starting seasonal factors
    /// kept and the starting level and trend chosen to fit that history. For the series the model was fitted on
    /// this is the fitted state.
    /// </summary>
    /// <param name="fittedSeasonal">
    /// The starting seasonal factors of the fit, by position in the season; the history is taken to start at the
    /// same position the fitted series did. When they are missing the factors are read off the history.
    /// </param>
    internal static Fit StateAfter(
        double[] history, double alpha, double beta, double gamma, bool useTrend, int period, double[] fittedSeasonal,
        int horizon, bool additive = false)
    {
        var (level0, trend0, seasonal0) = InitialState(history, useTrend, period, additive);
        if (period > 0 && fittedSeasonal.Length == period)
        {
            seasonal0 = (double[])fittedSeasonal.Clone();
        }

        var fit = new Fit
        {
            Alpha = alpha, Beta = beta, Gamma = gamma, InitialLevel = level0, InitialTrend = trend0,
            InitialSeasonal = seasonal0, Additive = additive,
        };
        int free = useTrend ? 2 : 1;
        if (history.Length > free)
        {
            // The starting level and trend that fit the history best with everything else held: the same
            // gradient search as the fit, over those two alone.
            var objective = new HoltWintersObjective(
                history, useTrend, period, Math.Max(horizon, 1), additive, -1, -1, -1, 0, useTrend ? 1 : -1, -1,
                alpha, beta, gamma, level0, trend0, seasonal0);
            double spread = Spread(history);
            double[] solution = useTrend ? new[] { level0, trend0 } : new[] { level0 };
            double[] scales = useTrend
                ? new[] { Math.Max(spread * 0.1, 1e-6), Math.Max(Math.Abs(trend0) * 0.5, Math.Max(spread * 0.01, 1e-6)) }
                : new[] { Math.Max(spread * 0.1, 1e-6) };
            double[] lower = useTrend ? new[] { double.NegativeInfinity, double.NegativeInfinity } : new[] { double.NegativeInfinity };
            double[] upper = useTrend ? new[] { double.PositiveInfinity, double.PositiveInfinity } : new[] { double.PositiveInfinity };
            new BoundedLbfgsMinimizer(free).Minimize(
                objective.Evaluate, solution, lower, upper, scales, FitIterations, FitRelativeTolerance, FitGradientTolerance,
                ErrorScale(spread));
            fit.InitialLevel = solution[0];
            fit.InitialTrend = useTrend ? solution[1] : 0.0;
        }

        Replay(fit, history, useTrend);
        return fit;
    }

    /// <summary>
    /// The forecast <paramref name="steps"/> ahead of a state reached after <paramref name="observed"/>
    /// observations: <c>(level + h * trend) * season</c>, the season being the one each step falls in.
    /// </summary>
    internal static double[] Forecast(
        double level, double trend, double[] seasonal, int observed, int steps, bool additive = false)
    {
        var forecast = new double[Math.Max(steps, 0)];
        int period = seasonal.Length;
        for (int h = 1; h <= steps; h++)
        {
            double basis = level + h * trend;
            forecast[h - 1] = period <= 0 ? basis
                : additive ? basis + seasonal[(observed + h - 1) % period] : basis * seasonal[(observed + h - 1) % period];
        }

        return forecast;
    }

    /// <summary>
    /// The state the given starting state reaches after <paramref name="history"/>, with no re-estimation.
    /// </summary>
    internal static Fit StateFrom(
        double[] history, double alpha, double beta, double gamma, bool useTrend, double initialLevel,
        double initialTrend, double[] initialSeasonal, bool additive = false)
    {
        var fit = new Fit
        {
            Alpha = alpha, Beta = beta, Gamma = gamma, InitialLevel = initialLevel, InitialTrend = initialTrend,
            InitialSeasonal = (double[])initialSeasonal.Clone(), Additive = additive,
        };
        Replay(fit, history, useTrend);
        return fit;
    }

    private static void Replay(Fit fit, double[] y, bool useTrend)
    {
        double level = fit.InitialLevel, trend = fit.InitialTrend;
        var seasonal = (double[])fit.InitialSeasonal.Clone();
        var fitted = new double[y.Length];
        Run(y, fit.Alpha, fit.Beta, fit.Gamma, ref level, ref trend, seasonal, useTrend, fitted, 1, fit.Additive);
        fit.Level = level;
        fit.Trend = trend;
        fit.Seasonal = seasonal;
        fit.Fitted = fitted;
    }

    // Nelder-Mead from `start` with the given first steps, restarted until a restart no longer improves.
    // `maxIterations` caps the moves of each simplex and `tolerance` is the relative spread of its values at
    // which it stops; left out, they are 400 moves per dimension and 1e-12.
    internal static double[] Minimize(
        Func<double[], double> objective, double[] start, double[] steps, int maxIterations = 0, double tolerance = 1e-12)
    {
        double[] best = start;
        double bestValue = objective(start);
        if (double.IsInfinity(bestValue))
        {
            return start;
        }

        for (int restart = 0; restart < 4; restart++)
        {
            var (candidate, value) = Simplex(objective, best, steps, maxIterations, tolerance);
            bool improved = value < bestValue - 1e-10 * (Math.Abs(bestValue) + 1e-300);
            if (value < bestValue)
            {
                best = candidate;
                bestValue = value;
            }

            if (!improved) break;
        }

        return best;
    }

    /// <summary>
    /// <see cref="Minimize"/> from every start, keeping the lowest objective: a single Nelder-Mead descent stops in
    /// whichever basin its start lies in, and the smoothing-weight objectives of the state-space models have
    /// several (issue #2969: TBATS on the airline series stopped 5.5% above the minimum from its one start).
    /// Starts the objective rejects (infinite) are skipped; the first start wins ties.
    /// </summary>
    internal static double[] MinimizeFromStarts(
        Func<double[], double> objective, IReadOnlyList<double[]> starts, double[] steps, int maxIterations = 0,
        double tolerance = 1e-12)
    {
        if (starts.Count == 0)
        {
            throw new ArgumentException("At least one start is required.", nameof(starts));
        }

        double[] best = starts[0];
        double bestValue = double.PositiveInfinity;
        foreach (var start in starts)
        {
            if (double.IsInfinity(objective(start)))
            {
                continue;
            }

            var candidate = Minimize(objective, start, steps, maxIterations, tolerance);
            double value = objective(candidate);
            if (value < bestValue)
            {
                best = candidate;
                bestValue = value;
            }
        }

        return best;
    }

    private static (double[] Point, double Value) Simplex(
        Func<double[], double> objective, double[] start, double[] steps, int maxIterations, double tolerance)
    {
        int n = start.Length;
        int moves = maxIterations > 0 ? maxIterations : 400 * n;
        double spread = tolerance > 0.0 ? tolerance : 1e-12;
        var points = new double[n + 1][];
        var values = new double[n + 1];
        points[0] = (double[])start.Clone();
        for (int k = 0; k < n; k++)
        {
            points[k + 1] = (double[])start.Clone();
            points[k + 1][k] += steps[k];
            // A step that leaves the feasible region is taken the other way.
            if (double.IsInfinity(objective(points[k + 1]))) points[k + 1][k] = start[k] - steps[k];
        }

        for (int k = 0; k <= n; k++) values[k] = objective(points[k]);

        var order = new int[n + 1];
        var centroid = new double[n];
        for (int iteration = 0; iteration < moves; iteration++)
        {
            for (int k = 0; k <= n; k++) order[k] = k;
            Array.Sort(order, (a, b) => values[a].CompareTo(values[b]));
            int low = order[0], high = order[n], second = order[n - 1];
            if (Math.Abs(values[high] - values[low]) <= spread * (Math.Abs(values[low]) + 1e-300))
            {
                break;
            }

            Array.Clear(centroid, 0, n);
            for (int k = 0; k <= n; k++)
            {
                if (k == high) continue;
                for (int d = 0; d < n; d++) centroid[d] += points[k][d] / n;
            }

            double[] reflected = Along(centroid, points[high], -1.0);
            double reflectedValue = objective(reflected);
            if (reflectedValue < values[low])
            {
                double[] expanded = Along(centroid, points[high], -2.0);
                double expandedValue = objective(expanded);
                if (expandedValue < reflectedValue)
                {
                    points[high] = expanded;
                    values[high] = expandedValue;
                }
                else
                {
                    points[high] = reflected;
                    values[high] = reflectedValue;
                }
            }
            else if (reflectedValue < values[second])
            {
                points[high] = reflected;
                values[high] = reflectedValue;
            }
            else
            {
                double[] contracted = Along(centroid, points[high], 0.5);
                double contractedValue = objective(contracted);
                if (contractedValue < values[high])
                {
                    points[high] = contracted;
                    values[high] = contractedValue;
                }
                else
                {
                    for (int k = 0; k <= n; k++)
                    {
                        if (k == low) continue;
                        for (int d = 0; d < n; d++) points[k][d] = points[low][d] + 0.5 * (points[k][d] - points[low][d]);
                        values[k] = objective(points[k]);
                    }
                }
            }
        }

        int bestIndex = 0;
        for (int k = 1; k <= n; k++)
        {
            if (values[k] < values[bestIndex]) bestIndex = k;
        }

        return (points[bestIndex], values[bestIndex]);
    }

    // centroid + factor * (point - centroid)
    private static double[] Along(double[] centroid, double[] point, double factor)
    {
        var result = new double[centroid.Length];
        for (int d = 0; d < centroid.Length; d++) result[d] = centroid[d] + factor * (point[d] - centroid[d]);
        return result;
    }

    private static double Clamp01(double value) => double.IsNaN(value) ? 0.5 : Math.Min(1.0, Math.Max(0.0, value));

    private static double Mean(double[] values, int start, int count)
    {
        double sum = 0.0;
        for (int t = start; t < start + count; t++) sum += values[t];
        return count > 0 ? sum / count : 0.0;
    }

    // The standard deviation of the series: the scale of the search's first steps. Computed relative to the largest
    // |deviation| so a series near the top of the double range does not overflow it to infinity.
    private static double Spread(double[] values)
    {
        if (values.Length == 0) return 0.0;
        double mean = 0.0;
        foreach (double value in values) mean += value / values.Length;
        double largest = 0.0;
        foreach (double value in values) largest = Math.Max(largest, Math.Abs(value - mean));
        if (!(largest > 0.0) || double.IsInfinity(largest)) return largest > 0.0 ? largest : 0.0;
        double sum = 0.0;
        foreach (double value in values)
        {
            double unit = (value - mean) / largest;
            sum += unit * unit;
        }

        return largest * Math.Sqrt(sum / values.Length);
    }

    // The size of a squared forecast error on this series: the search runs on the error divided by it, so its
    // stopping rules do not depend on the units of the series (1 when the series is constant or not finite).
    private static double ErrorScale(double spread)
    {
        double scale = spread * spread;
        return scale > 0.0 && !double.IsInfinity(scale) ? scale : 1.0;
    }

    private static double[] Ones(int count)
    {
        var ones = new double[count];
        for (int k = 0; k < count; k++) ones[k] = 1.0;
        return ones;
    }
}
