using AiDotNet.Helpers;

namespace AiDotNet.TimeSeries;

/// <summary>
/// The Gaussian maximum likelihood fit of a GARCH variance equation, together with an autoregressive mean, as in Python's
/// arch package.
/// </summary>
/// <remarks>
/// <para>
/// The mean is y[t] = c + sum phi[i] y[t-i] + e[t], conditional on the first values it has no lags for; without lags and
/// constant the series itself is taken as the errors. The variance is s2[t] = omega + sum alpha[i] e[t-i]^2 + sum beta[j] s2[t-j].
/// Shocks and variances from before the first error have one common value, the backcast: a weighted average of the first 75
/// squared errors of the least-squares mean, with weights falling by 0.94 a step.
/// </para>
/// <para>
/// The search runs on the standardised series over coordinates that keep the variance positive and stationary (alpha and beta
/// not negative, summing to less than one), with the exact gradient, from several starting points.
/// </para>
/// </remarks>
internal sealed class GarchEstimation
{
    private const double Log2Pi = 1.8378770664093453;
    private const double CoordinateLimit = 30.0;
    private static readonly (double Alpha, double Beta)[] Starts = { (0.05, 0.90), (0.10, 0.80), (0.20, 0.60), (0.30, 0.30), (0.50, 0.10) };

    private readonly double[] _target;
    private readonly double[][] _regressors;
    private readonly int _p, _q, _means;
    private readonly double _backcast, _floor;

    // Work space of one evaluation: the errors, the variances and the variances' derivatives, one row per coefficient.
    private readonly double[] _errors, _variances;
    private readonly double[][] _slopes;

    private GarchEstimation(double[] target, double[][] regressors, int p, int q, double backcast, double floor)
    {
        _target = target;
        _regressors = regressors;
        _p = p;
        _q = q;
        _means = regressors.Length;
        _backcast = backcast;
        _floor = floor;
        _errors = new double[target.Length];
        _variances = new double[target.Length];
        _slopes = Enumerable.Range(0, _means + 1 + p + q).Select(_ => new double[target.Length]).ToArray();
    }

    /// <summary>A fitted model.</summary>
    internal sealed class Fit
    {
        internal double Constant { get; set; }

        internal double[] Autoregression { get; set; } = Array.Empty<double>();

        internal double Omega { get; set; }

        internal double[] Alpha { get; set; } = Array.Empty<double>();

        internal double[] Beta { get; set; } = Array.Empty<double>();

        internal double Backcast { get; set; }

        internal double LogLikelihood { get; set; }
    }

    /// <summary>Fits the mean and the variance equation together.</summary>
    /// <param name="y">The series, or the errors of another mean model.</param>
    /// <param name="lags">The number of autoregressive lags of the mean.</param>
    /// <param name="constant">Whether the mean has a constant.</param>
    /// <param name="p">The number of squared shocks in the variance equation.</param>
    /// <param name="q">The number of past variances in it.</param>
    /// <param name="floorShare">The smallest omega, as a share of the variance of the series.</param>
    /// <param name="maxIterations">The iterations shared by all starting points.</param>
    /// <param name="tolerance">The gain in log-likelihood below which the search stops.</param>
    /// <param name="cancellation">Stops the search, which then returns the best fit so far.</param>
    internal static Fit Estimate(
        double[] y, int lags, bool constant, int p, int q, double floorShare, int maxIterations, double tolerance, CancellationToken cancellation)
    {
        if (Array.Exists(y, value => double.IsNaN(value) || double.IsInfinity(value)))
        {
            throw new InvalidOperationException("Cannot estimate GARCH parameters from non-finite residuals.");
        }

        int n = y.Length - lags, means = (constant ? 1 : 0) + lags;
        if (n <= Math.Max(p, q) + means)
        {
            throw new ArgumentException(
                $"GARCH({p},{q}) needs more than {Math.Max(p, q) + means + lags} observations to fit its variance equation and its " +
                $"mean, but got {y.Length}.", nameof(y));
        }

        double center = constant ? y.Average() : 0.0;
        double scale = Math.Sqrt(y.Average(value => (value - center) * (value - center)));
        if (!(scale > 0.0) || double.IsInfinity(scale)) scale = 1.0;
        double[] z = Array.ConvertAll(y, value => (value - center) / scale);

        double[] target = z.Skip(lags).ToArray();
        var regressors = new double[means][];
        if (constant) regressors[0] = Enumerable.Repeat(1.0, n).ToArray();
        for (int lag = 1; lag <= lags; lag++) regressors[means - lags + lag - 1] = z.Skip(lags - lag).Take(n).ToArray();

        double[] mean = means == 0 ? Array.Empty<double>() : ArimaEstimation.LeastSquares(regressors, target);
        double[] errors = target.Select((value, t) => value - regressors.Select((column, k) => mean[k] * column[t]).Sum()).ToArray();
        var search = new GarchEstimation(target, regressors, p, q, BackcastOf(errors), floorShare);
        double[] best = search.Search(mean, errors.Average(e => e * e), Math.Max(1, maxIterations), tolerance, cancellation, out double logLikelihood);

        search.Read(best, out double omega, out double[] alpha, out double[] beta);
        double[] phi = best.Skip(means - lags).Take(lags).ToArray();
        return new Fit
        {
            Autoregression = phi,
            Constant = constant ? (scale * best[0]) + (center * (1.0 - phi.Sum())) : 0.0,
            Omega = scale * scale * omega,
            Alpha = alpha,
            Beta = beta,
            Backcast = scale * scale * search._backcast,
            LogLikelihood = logLikelihood - (n * Math.Log(scale)),
        };
    }

    /// <summary>The backcast of a series of errors.</summary>
    internal static double BackcastOf(double[] errors)
    {
        double sum = 0.0, weights = 0.0, weight = 1.0;
        for (int t = 0; t < Math.Min(75, errors.Length); t++, weight *= 0.94)
        {
            sum += weight * errors[t] * errors[t];
            weights += weight;
        }

        return sum / weights;
    }

    /// <summary>The variances of a series of errors.</summary>
    internal static double[] Variances(double[] errors, double omega, double[] alpha, double[] beta, double backcast, double smallest)
    {
        var variances = new double[errors.Length];
        for (int t = 0; t < errors.Length; t++)
        {
            double variance = omega;
            for (int i = 1; i <= alpha.Length; i++) variance += alpha[i - 1] * (t >= i ? errors[t - i] * errors[t - i] : backcast);
            for (int j = 1; j <= beta.Length; j++) variance += beta[j - 1] * (t >= j ? variances[t - j] : backcast);
            variances[t] = Math.Max(variance, smallest);
        }

        return variances;
    }

    private double[] Search(double[] mean, double variance, int maxIterations, double tolerance, CancellationToken cancellation, out double logLikelihood)
    {
        int size = _means + 1 + _p + _q;
        double[] best = Array.Empty<double>();
        double bestValue = double.PositiveInfinity;
        double Tracked(double[] x, double[] gradient)
        {
            cancellation.ThrowIfCancellationRequested();
            double value = Evaluate(x, gradient);
            if (value < bestValue) (best, bestValue) = ((double[])x.Clone(), value);
            return value;
        }

        double[] lower = Enumerable.Range(0, size).Select(k => k < _means ? double.NegativeInfinity : -CoordinateLimit).ToArray();
        double[] upper = Enumerable.Range(0, size).Select(k => k < _means ? double.PositiveInfinity : CoordinateLimit).ToArray();
        double[] scales = Enumerable.Range(0, size).Select(k => k < _means ? 1.0 / Math.Sqrt(_target.Length) : 1.0).ToArray();
        var minimizer = new BoundedLbfgsMinimizer(size);
        try
        {
            var starts = Starts.Select(start =>
            {
                double[] x = StartAt(mean, variance, start.Alpha, start.Beta);
                return (X: x, Value: Tracked(x, new double[size]));
            }).Where(start => !double.IsNaN(start.Value) && !double.IsInfinity(start.Value)).OrderBy(start => start.Value).ToList();

            // The iterations are shared evenly, the most likely starting point taking the remainder.
            for (int k = 0; k < starts.Count; k++)
            {
                int budget = (maxIterations / starts.Count) + (k < maxIterations % starts.Count ? 1 : 0);
                if (budget == 0) break;
                minimizer.Minimize(
                    Tracked, starts[k].X, lower, upper, scales, budget, tolerance / Math.Max(1.0, Math.Abs(starts[k].Value)), 1e-9);
            }
        }
        catch (OperationCanceledException) when (best.Length > 0)
        {
            // The best point whose evaluation finished stands.
        }

        if (best.Length == 0) throw new InvalidOperationException("Initial GARCH Gaussian log-likelihood is non-finite.");
        logLikelihood = -bestValue - (0.5 * Log2Pi * _target.Length);
        return best;
    }

    // Equal shares of alpha over the squared shocks and of beta over the past variances.
    private double[] StartAt(double[] mean, double variance, double alpha, double beta)
    {
        if (_p == 0) alpha = 0.0;
        if (_q == 0) beta = 0.0;
        double rest = 1.0 - alpha - beta;
        var x = new double[_means + 1 + _p + _q];
        Array.Copy(mean, x, _means);
        x[_means] = Math.Log(Math.Max((variance * rest) - _floor, 1e-12));
        for (int i = 0; i < _p; i++) x[_means + 1 + i] = Math.Log(alpha / _p / rest);
        for (int j = 0; j < _q; j++) x[_means + 1 + _p + j] = Math.Log(beta / _q / rest);
        return x;
    }

    // omega = floor + exp(x), and the weights share out 1 as exp(x[k]) / (1 + sum exp(x)).
    private void Read(double[] x, out double omega, out double[] alpha, out double[] beta)
    {
        omega = _floor + Math.Exp(x[_means]);
        double[] shares = x.Skip(_means + 1).Select(Math.Exp).ToArray();
        double total = 1.0 + shares.Sum();
        alpha = shares.Take(_p).Select(share => share / total).ToArray();
        beta = shares.Skip(_p).Select(share => share / total).ToArray();
    }

    // Half the sum of log s2 + e^2 / s2, and its gradient.
    private double Evaluate(double[] x, double[] gradient)
    {
        Read(x, out double omega, out double[] alpha, out double[] beta);
        int n = _target.Length, size = _slopes.Length;
        Array.Copy(_target, _errors, n);
        for (int k = 0; k < _means; k++)
        {
            double weight = x[k];
            double[] column = _regressors[k];
            for (int t = 0; t < n; t++) _errors[t] -= weight * column[t];
        }

        var slopes = new double[size];
        double value = 0.0;
        for (int t = 0; t < n; t++)
        {
            double variance = omega;
            for (int i = 1; i <= _p; i++)
            {
                double square = t >= i ? _errors[t - i] * _errors[t - i] : _backcast;
                variance += alpha[i - 1] * square;
                _slopes[_means + i][t] = square;
            }

            for (int j = 1; j <= _q; j++)
            {
                double past = t >= j ? _variances[t - j] : _backcast;
                variance += beta[j - 1] * past;
                _slopes[_means + _p + j][t] = past;
            }

            _slopes[_means][t] = 1.0;
            for (int k = 0; k < _means; k++)
            {
                double slope = 0.0;
                for (int i = 1; i <= Math.Min(_p, t); i++) slope -= 2.0 * alpha[i - 1] * _errors[t - i] * _regressors[k][t - i];
                _slopes[k][t] = slope;
            }

            for (int j = 1; j <= Math.Min(_q, t); j++)
            {
                double weight = beta[j - 1];
                for (int k = 0; k < size; k++) _slopes[k][t] += weight * _slopes[k][t - j];
            }

            _variances[t] = variance;
            double error = _errors[t], inverse = 1.0 / variance;
            value += Math.Log(variance) + (error * error * inverse);
            double pull = 0.5 * inverse * (1.0 - (error * error * inverse));
            for (int k = 0; k < size; k++) slopes[k] += pull * _slopes[k][t];
            for (int k = 0; k < _means; k++) slopes[k] -= error * inverse * _regressors[k][t];
        }

        // From the natural coefficients to the coordinates of the search.
        Array.Copy(slopes, gradient, _means);
        gradient[_means] = slopes[_means] * (omega - _floor);
        double[] weights = alpha.Concat(beta).ToArray();
        double common = 0.0;
        for (int k = 0; k < weights.Length; k++) common += weights[k] * slopes[_means + 1 + k];
        for (int k = 0; k < weights.Length; k++) gradient[_means + 1 + k] = weights[k] * (slopes[_means + 1 + k] - common);
        return double.IsNaN(value) ? double.PositiveInfinity : 0.5 * value;
    }
}
