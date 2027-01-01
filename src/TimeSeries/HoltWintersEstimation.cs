namespace AiDotNet.TimeSeries;

/// <summary>Which components an exponential smoothing model has and how they combine.</summary>
internal readonly struct HoltWintersForm
{
    internal HoltWintersForm(AiDotNet.Enums.TrendComponent trend, bool damped, int period, bool additiveSeason)
    {
        HasTrend = trend != AiDotNet.Enums.TrendComponent.None;
        MultiplicativeTrend = trend == AiDotNet.Enums.TrendComponent.Multiplicative;
        DampedTrend = HasTrend && damped;
        Period = Math.Max(period, 0);
        AdditiveSeason = additiveSeason;
    }

    internal bool HasTrend { get; }

    internal bool MultiplicativeTrend { get; }

    internal bool DampedTrend { get; }

    /// <summary>The length of the season; 0 without one.</summary>
    internal int Period { get; }

    internal bool AdditiveSeason { get; }

    /// <summary>Whether the forecast is linear in the state, which gives its error variance in closed form.</summary>
    internal bool IsLinear => !MultiplicativeTrend && (Period == 0 || AdditiveSeason);
}

/// <summary>The position of each quantity in a search's parameter vector; -1 for a quantity that is held fixed.</summary>
internal sealed class HoltWintersLayout
{
    internal int Alpha { get; set; } = -1;
    internal int Beta { get; set; } = -1;
    internal int Gamma { get; set; } = -1;
    internal int Phi { get; set; } = -1;
    internal int Level { get; set; } = -1;
    internal int Trend { get; set; } = -1;
    internal int Seasonal { get; set; } = -1;
}

/// <summary>Smoothing factors and a state (level, trend and one factor per seasonal position).</summary>
internal sealed class HoltWintersPoint
{
    internal double Alpha { get; set; }
    internal double Beta { get; set; }
    internal double Gamma { get; set; }

    /// <summary>The damping of the trend; 1 without damping.</summary>
    internal double Phi { get; set; } = 1.0;

    internal double Level { get; set; }
    internal double Trend { get; set; }
    internal double[] Seasonal { get; set; } = Array.Empty<double>();
}

/// <summary>
/// The fit behind exponential smoothing: the level, trend and seasonal recursion, the starting state, and the
/// search for the smoothing factors and the starting state that minimise the squared forecast error.
/// </summary>
/// <remarks>
/// Everything works on <c>double[]</c>. The recursion is a scalar walk over the series in which each step
/// depends on the last, so there is no tensor operation to dispatch; the model converts its series once on the
/// way in and its state once on the way out.
/// </remarks>
internal static class HoltWintersEstimation
{
    /// <summary>The range statsmodels searches the damping factor in.</summary>
    internal const double MinimumPhi = 0.8, MaximumPhi = 0.995;

    /// <summary>The most multi-step forecasts one walk scores.</summary>
    internal const int MaxScoredForecasts = 16384;

    /// <summary>A divisor smaller than this has no meaningful quotient.</summary>
    internal const double VanishingDivisor = 1e-300;

    /// <summary>What a fit learned: the starting point it chose and the state it left the series in.</summary>
    internal sealed class Fit
    {
        internal HoltWintersForm Form { get; set; }

        /// <summary>The smoothing factors and the state before the first observation.</summary>
        internal HoltWintersPoint Start { get; set; } = new();

        /// <summary>The state after the last observation.</summary>
        internal HoltWintersPoint End { get; set; } = new();

        /// <summary>The one-step prediction made for each observation before seeing it.</summary>
        internal double[] Fitted { get; set; } = Array.Empty<double>();

        /// <summary>The mean squared error over the fitted horizon.</summary>
        internal double Score { get; set; } = double.PositiveInfinity;

        /// <summary>The sum of squared one-step errors.</summary>
        internal double SumOfSquares { get; set; }
    }

    // The trend's contribution after `exponent` damped steps: exponent · b, or b ^ exponent (not a number for a damped
    // negative growth rate, which makes the error of such a fit infinite).
    internal static double Damped(HoltWintersForm form, double trend, double exponent)
        => !form.HasTrend ? 0.0
            : !form.MultiplicativeTrend ? exponent * trend
            : exponent == 1.0 ? trend
            : Math.Pow(trend, exponent);

    // The level moved by the trend's contribution.
    internal static double Combine(HoltWintersForm form, double level, double damped)
        => !form.HasTrend ? level : form.MultiplicativeTrend ? level * damped : level + damped;

    // value / divisor, with a vanishing divisor treated as "no effect" rather than a division by zero.
    internal static double Ratio(double value, double divisor)
        => Math.Abs(divisor) < VanishingDivisor ? 1.0 : value / divisor;

    /// <summary>
    /// Walks the series from the start in <paramref name="point"/> and returns the state after it, writing the
    /// one-step predictions into <paramref name="fitted"/> when given.
    /// </summary>
    internal static HoltWintersPoint Walk(HoltWintersForm form, HoltWintersPoint point, double[] y, double[]? fitted)
    {
        double level = point.Level, trend = point.Trend;
        var seasonal = (double[])point.Seasonal.Clone();
        for (int t = 0; t < y.Length; t++)
        {
            if (fitted is not null) fitted[t] = Predict(form, level, trend, point.Phi, seasonal, t);
            Step(form, point, y[t], t, ref level, ref trend, seasonal);
        }

        return new HoltWintersPoint
        {
            Alpha = point.Alpha, Beta = point.Beta, Gamma = point.Gamma, Phi = point.Phi,
            Level = level, Trend = trend, Seasonal = seasonal,
        };
    }

    private static double Predict(HoltWintersForm form, double level, double trend, double exponent, double[] seasonal, int t)
    {
        double basis = Combine(form, level, Damped(form, trend, exponent));
        return form.Period <= 0 ? basis
            : form.AdditiveSeason ? basis + seasonal[t % form.Period] : basis * seasonal[t % form.Period];
    }

    private static void Step(HoltWintersForm form, HoltWintersPoint factors, double value, int t, ref double level, ref double trend, double[] seasonal)
    {
        double damped = Damped(form, trend, factors.Phi);
        double basis = Combine(form, level, damped);
        double deseasoned = value;
        if (form.Period > 0)
        {
            int position = t % form.Period;
            double season = seasonal[position];
            deseasoned = form.AdditiveSeason ? value - season : Ratio(value, season);
            double share = form.AdditiveSeason ? value - basis : Ratio(value, basis);
            seasonal[position] = factors.Gamma * share + (1.0 - factors.Gamma) * season;
        }

        double newLevel = factors.Alpha * deseasoned + (1.0 - factors.Alpha) * basis;
        if (form.HasTrend)
        {
            double growth = form.MultiplicativeTrend ? Ratio(newLevel, level) : newLevel - level;
            trend = factors.Beta * growth + (1.0 - factors.Beta) * damped;
        }

        level = newLevel;
    }

    /// <summary>The starting state read off the first seasons (or the first observations) of the series.</summary>
    internal static HoltWintersPoint InitialState(double[] y, HoltWintersForm form)
    {
        int n = y.Length, period = form.Period;
        double neutralTrend = form.MultiplicativeTrend ? 1.0 : 0.0;
        if (n == 0)
        {
            return new HoltWintersPoint { Trend = neutralTrend, Seasonal = form.AdditiveSeason ? new double[period] : Ones(period) };
        }

        double level, slope = 0.0;
        double[] seasonal = Array.Empty<double>();
        if (period > 0)
        {
            int seasons = n / period;
            if (seasons <= 0)
            {
                throw new InvalidOperationException(
                    $"Cannot estimate initial seasonal factors: time series length ({n}) is shorter than one " +
                    $"seasonal period ({period}).");
            }

            seasonal = new double[period];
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
                seasonal[k] = form.AdditiveSeason ? seasonal[k] / seasons - mean
                    : Math.Abs(mean) < VanishingDivisor ? 1.0 : seasonal[k] / seasons / mean;
            }

            double first = Mean(y, 0, period);
            if (form.HasTrend && seasons >= 2) slope = (Mean(y, period, period) - first) / period;
            if (form.AdditiveSeason)
            {
                // The positions' means carry the trend across the season; take it out so the effects sum to zero
                // around the trend line rather than rising through the season.
                for (int k = 0; k < period; k++) seasonal[k] -= slope * (k - (period - 1) / 2.0);
            }

            // The first season's mean sits at its centre; step back to the point before the first observation.
            level = first - slope * ((period - 1) / 2.0 + 1.0);
        }
        else if (!form.HasTrend || n < 2)
        {
            level = y[0];
        }
        else
        {
            int window = Math.Min(n, 10);
            double meanTime = (window - 1) / 2.0;
            double meanValue = Mean(y, 0, window);
            double covariance = 0.0, variance = 0.0;
            for (int t = 0; t < window; t++)
            {
                covariance += (t - meanTime) * (y[t] - meanValue);
                variance += (t - meanTime) * (t - meanTime);
            }

            slope = variance > 0.0 ? covariance / variance : 0.0;
            level = meanValue - slope * meanTime - slope;
        }

        if (!form.MultiplicativeTrend) return new HoltWintersPoint { Level = level, Trend = slope, Seasonal = seasonal };

        // The same line as a growth rate. A line that reaches zero before the series has no such rate.
        if (!(level > 0.0) || !(level + slope > 0.0)) return new HoltWintersPoint { Level = Mean(y, 0, Math.Max(1, Math.Min(n, Math.Max(period, 1)))), Trend = 1.0, Seasonal = seasonal };
        return new HoltWintersPoint { Level = level, Trend = (level + slope) / level, Seasonal = seasonal };
    }

    /// <summary>
    /// Chooses the smoothing factors, the damping and the starting state that minimise the mean squared forecast
    /// error over the series.
    /// </summary>
    /// <param name="y">The series.</param>
    /// <param name="form">The components of the model.</param>
    /// <param name="gridStep">The spacing of the smoothing factors tried before the gradient search.</param>
    /// <param name="startAlpha">A level factor to try besides the grid.</param>
    /// <param name="startBeta">A trend factor to try besides the grid.</param>
    /// <param name="startGamma">A seasonal factor to try besides the grid.</param>
    /// <param name="horizon">How many steps ahead the error is measured over.</param>
    internal static Fit Estimate(
        double[] y, HoltWintersForm form, double gridStep, double startAlpha, double startBeta, double startGamma, int horizon)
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

        HoltWintersPoint read = InitialState(y, form);
        int period = form.Period;
        int next = 0;
        var layout = new HoltWintersLayout { Alpha = next++ };
        if (form.HasTrend) layout.Beta = next++;
        if (period > 0) layout.Gamma = next++;
        int factors = next;
        if (form.DampedTrend) layout.Phi = next++;
        layout.Level = next++;
        if (form.HasTrend) layout.Trend = next++;
        if (period > 0) layout.Seasonal = next;
        int dimensions = next + period;
        var objective = new HoltWintersObjective(y, form, horizon, layout, read);

        double[] Place(double alpha, double betaShare, double gammaShare, double phi)
        {
            var point = new double[dimensions];
            point[layout.Alpha] = alpha;
            if (layout.Beta >= 0) point[layout.Beta] = betaShare;
            if (layout.Gamma >= 0) point[layout.Gamma] = gammaShare;
            if (layout.Phi >= 0) point[layout.Phi] = phi;
            point[layout.Level] = read.Level;
            if (layout.Trend >= 0) point[layout.Trend] = read.Trend;
            if (layout.Seasonal >= 0) Array.Copy(read.Seasonal, 0, point, layout.Seasonal, period);
            return point;
        }

        var grid = new List<double>();
        for (int k = 1; k * gridStep <= 1.0 + 1e-12; k++) grid.Add(Math.Min(1.0, k * gridStep));
        if (grid.Count == 0 || grid[grid.Count - 1] < 1.0) grid.Add(1.0);
        double[] betas = form.HasTrend ? grid.ToArray() : new[] { 0.0 };
        double[] gammas = period > 0 ? grid.ToArray() : new[] { 0.0 };

        // The best trend and seasonal factor for each level factor on the grid, from the read-off starting state.
        // The squared error has more than one valley (a level that chases every observation fits one step ahead
        // nearly as well as a smooth one and forecasts far worse), so the search starts from several of them.
        const double startPhi = 0.98;
        double firstAlpha = Clamp01(startAlpha);
        double[] first = Place(
            firstAlpha,
            firstAlpha > 0.0 ? Clamp01(startBeta / firstAlpha) : 0.0,
            firstAlpha < 1.0 ? Clamp01(startGamma / (1.0 - firstAlpha)) : 0.0,
            startPhi);
        var starts = new List<(double Score, double[] Point)> { (objective.Value(first), first) };
        var probe = Place(0.0, 0.0, 0.0, startPhi);
        foreach (double alpha in grid)
        {
            double bestScore = double.PositiveInfinity, bestBeta = 0.0, bestGamma = 0.0;
            foreach (double beta in betas)
            {
                foreach (double gamma in gammas)
                {
                    probe[layout.Alpha] = alpha;
                    if (layout.Beta >= 0) probe[layout.Beta] = beta;
                    if (layout.Gamma >= 0) probe[layout.Gamma] = gamma;
                    double score = objective.Value(probe);
                    if (score < bestScore) (bestScore, bestBeta, bestGamma) = (score, beta, gamma);
                }
            }

            starts.Add((bestScore, Place(alpha, bestBeta, bestGamma, startPhi)));
        }

        starts.Sort((a, b) => a.Score.CompareTo(b.Score));

        // From each of the best starts, a box-constrained L-BFGS over the factors and the starting state together,
        // on the exact gradient of the error. The scales are the moves a first step makes.
        double spread = Spread(y);
        var scales = new double[dimensions];
        var lower = new double[dimensions];
        var upper = new double[dimensions];
        for (int k = 0; k < dimensions; k++)
        {
            lower[k] = k < factors ? 0.0 : double.NegativeInfinity;
            upper[k] = k < factors ? 1.0 : double.PositiveInfinity;
            scales[k] = 0.05;
        }

        if (layout.Phi >= 0) (lower[layout.Phi], upper[layout.Phi], scales[layout.Phi]) = (MinimumPhi, MaximumPhi, 0.02);
        SetStateScales(form, layout, read, spread, lower, scales);

        var minimizer = new BoundedLbfgsMinimizer(dimensions);
        double[] solution = Array.Empty<double>();
        double solutionScore = double.PositiveInfinity;
        for (int k = 0; k < starts.Count && k < MaxStarts && !double.IsInfinity(starts[k].Score); k++)
        {
            double[] candidate = starts[k].Point;
            if (y.Length > dimensions)
            {
                minimizer.Minimize(
                    objective.Evaluate, candidate, lower, upper, scales, FitIterations, FitRelativeTolerance, FitGradientTolerance,
                    ErrorScale(spread));
            }

            double score = objective.Value(candidate);
            if (score < solutionScore) (solution, solutionScore) = (candidate, score);
        }

        if (solution.Length != dimensions)
        {
            throw new InvalidOperationException(
                "Exponential smoothing could not be fitted: no combination of smoothing factors gives a finite error on this series.");
        }

        Fit fit = StateFrom(y, form, objective.Read(solution));
        fit.Score = solutionScore;
        return fit;
    }

    // How many valleys of the squared error the fit explores.
    private const int MaxStarts = 6;

    // The gradient search's budget and stopping rules: a step that lowers the error by no more than this fraction
    // of it, or a projected gradient below this fraction of it, ends the search.
    private const int FitIterations = 1000;
    private const double FitRelativeTolerance = 1e-14;
    private const double FitGradientTolerance = 1e-10;

    // A multiplicative component is multiplied and divided by, so it is kept above zero.
    private const double MinimumMultiplier = 1e-8;

    private static void SetStateScales(
        HoltWintersForm form, HoltWintersLayout layout, HoltWintersPoint start, double spread, double[] lower, double[] scales)
    {
        if (layout.Level >= 0)
        {
            scales[layout.Level] = Math.Max(spread * 0.1, 1e-6);
            if (form.MultiplicativeTrend || (form.Period > 0 && !form.AdditiveSeason))
            {
                lower[layout.Level] = MinimumMultiplier * Math.Abs(start.Level);
            }
        }

        if (layout.Trend >= 0)
        {
            scales[layout.Trend] = form.MultiplicativeTrend ? 0.01
                : Math.Max(Math.Abs(start.Trend) * 0.5, Math.Max(spread * 0.01, 1e-6));
            if (form.MultiplicativeTrend) lower[layout.Trend] = MinimumMultiplier;
        }

        for (int k = 0; layout.Seasonal >= 0 && k < form.Period; k++)
        {
            scales[layout.Seasonal + k] = form.AdditiveSeason ? Math.Max(spread * 0.05, 1e-6) : 0.05;
            if (!form.AdditiveSeason) lower[layout.Seasonal + k] = MinimumMultiplier;
        }
    }

    /// <summary>
    /// The state a history other than the training series leaves, with the fitted smoothing factors, damping and
    /// starting seasonal factors kept: only the starting level and trend are estimated, on that history.
    /// </summary>
    internal static Fit StateAfter(double[] history, HoltWintersForm form, HoltWintersPoint factors, int horizon)
    {
        HoltWintersPoint start = InitialState(history, form);
        start.Alpha = factors.Alpha;
        start.Beta = factors.Beta;
        start.Gamma = factors.Gamma;
        start.Phi = factors.Phi;
        if (factors.Seasonal.Length == form.Period) start.Seasonal = (double[])factors.Seasonal.Clone();

        int free = form.HasTrend ? 2 : 1;
        if (history.Length > free)
        {
            var layout = new HoltWintersLayout { Level = 0, Trend = form.HasTrend ? 1 : -1 };
            var objective = new HoltWintersObjective(history, form, Math.Max(horizon, 1), layout, start);
            double spread = Spread(history);
            double[] solution = form.HasTrend ? new[] { start.Level, start.Trend } : new[] { start.Level };
            var lower = new double[free];
            var upper = new double[free];
            var scales = new double[free];
            for (int k = 0; k < free; k++) (lower[k], upper[k]) = (double.NegativeInfinity, double.PositiveInfinity);
            SetStateScales(form, layout, start, spread, lower, scales);
            new BoundedLbfgsMinimizer(free).Minimize(
                objective.Evaluate, solution, lower, upper, scales, FitIterations, FitRelativeTolerance, FitGradientTolerance,
                ErrorScale(spread));
            start.Level = solution[0];
            if (form.HasTrend) start.Trend = solution[1];
        }

        return StateFrom(history, form, start);
    }

    /// <summary>The state a history leaves when the walk starts from <paramref name="start"/>.</summary>
    internal static Fit StateFrom(double[] history, HoltWintersForm form, HoltWintersPoint start)
    {
        var fit = new Fit { Form = form, Start = start, Fitted = new double[history.Length] };
        fit.End = Walk(form, start, history, fit.Fitted);
        for (int t = 0; t < history.Length; t++)
        {
            double error = history[t] - fit.Fitted[t];
            fit.SumOfSquares += error * error;
        }

        return fit;
    }

    /// <summary>The forecasts 1 to <paramref name="steps"/> steps after <paramref name="observed"/> observations.</summary>
    internal static double[] Forecast(HoltWintersForm form, HoltWintersPoint state, int observed, int steps)
    {
        var forecast = new double[Math.Max(steps, 0)];
        double exponent = 0.0, power = 1.0;
        for (int h = 1; h <= forecast.Length; h++)
        {
            power *= state.Phi;
            exponent += power;
            // Without a season the position is never read, so any index will do.
            int position = form.Period > 0 ? (observed % form.Period + (h - 1) % form.Period) % form.Period : 0;
            forecast[h - 1] = Predict(form, state.Level, state.Trend, exponent, state.Seasonal, position);
        }

        return forecast;
    }

    /// <summary>
    /// The variance of each forecast's error, 1 to <paramref name="steps"/> steps ahead, relative to that of a
    /// one-step error, for a model that is linear in its state: 1 + Σ c_j², where c_j = α + αβ (φ + … + φ^j), plus γ
    /// at whole seasons, is what an error adds to the forecast j steps after it (Hyndman et al. 2008, table 6.1).
    /// </summary>
    internal static double[] RelativeForecastVariance(HoltWintersForm form, HoltWintersPoint factors, int steps)
    {
        var variance = new double[Math.Max(steps, 0)];
        double sum = 1.0, damping = 0.0, power = 1.0;
        for (int h = 1; h <= variance.Length; h++)
        {
            variance[h - 1] = sum;
            power *= factors.Phi;
            damping += power;
            double carried = factors.Alpha;
            if (form.HasTrend) carried += factors.Alpha * factors.Beta * damping;
            if (form.Period > 0 && h % form.Period == 0) carried += factors.Gamma;
            sum += carried * carried;
        }

        return variance;
    }

    /// <summary>
    /// The lower and upper quantiles of simulated futures, for a model that is not linear in its state: each path adds
    /// normal errors of standard deviation <paramref name="sigma"/> and feeds them back through the recursion.
    /// A multiplicative trend conditions the innovation on a positive next level and growth factor, so fractional
    /// damping is defined on every path. Rejection sampling keeps the distribution within that domain.
    /// </summary>
    internal static (double[] Lower, double[] Upper) SimulateIntervals(
        HoltWintersForm form, HoltWintersPoint state, int observed, int steps, double sigma, double confidence, int seed)
    {
        const int paths = 5000;
        var values = new double[steps][];
        for (int h = 0; h < steps; h++) values[h] = new double[paths];
        var random = new Random(seed);
        int offset = form.Period > 0 ? observed % form.Period : 0;
        for (int path = 0; path < paths; path++)
        {
            double level = state.Level, trend = state.Trend;
            var seasonal = (double[])state.Seasonal.Clone();
            for (int h = 0; h < steps; h++)
            {
                int t = offset + h;
                int position = form.Period == 0 ? -1 : t % form.Period;
                double oldSeason = position < 0 ? 0.0 : seasonal[position];
                double mean = Predict(form, level, trend, state.Phi, seasonal, t);
                for (int attempt = 0; ; attempt++)
                {
                    if (attempt == 128)
                        throw new InvalidOperationException("The fitted smoothing model cannot produce a finite forecast path.");
                    double value = mean + sigma * NormalDistribution.Sample(random);
                    if (position >= 0 && !form.AdditiveSeason && !form.MultiplicativeTrend)
                        value = Math.Max(value, VanishingDivisor);
                    double nextLevel = level, nextTrend = trend;
                    Step(form, state, value, t, ref nextLevel, ref nextTrend, seasonal);
                    if (Finite(value) && Finite(nextLevel) && Finite(nextTrend) && (position < 0 || Finite(seasonal[position]))
                        && (!form.MultiplicativeTrend || (value > 0.0 && nextLevel > 0.0 && nextTrend > 0.0)))
                    {
                        values[h][path] = value;
                        level = nextLevel;
                        trend = nextTrend;
                        break;
                    }

                    // Step changes only this season's position. Undo it before drawing a replacement shock.
                    if (position >= 0) seasonal[position] = oldSeason;
                }
            }
        }

        var lower = new double[steps];
        var upper = new double[steps];
        double tail = (1.0 - confidence) / 2.0;
        for (int h = 0; h < steps; h++)
        {
            Array.Sort(values[h]);
            lower[h] = NormalDistribution.SortedQuantile(values[h], tail);
            upper[h] = NormalDistribution.SortedQuantile(values[h], 1.0 - tail);
        }

        return (lower, upper);

        static bool Finite(double x) => !double.IsNaN(x) && !double.IsInfinity(x);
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
            AiDotNet.Helpers.BuildCancellation.ThrowIfRequested();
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
            AiDotNet.Helpers.BuildCancellation.ThrowIfRequested();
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
            AiDotNet.Helpers.BuildCancellation.ThrowIfRequested();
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
