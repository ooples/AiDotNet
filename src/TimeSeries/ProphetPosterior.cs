using AiDotNet.Enums;

namespace AiDotNet.TimeSeries;

/// <summary>
/// The density Prophet's fit maximises and its sampler draws from, as in prophet 1.6.0's Stan model.
/// </summary>
/// <remarks>
/// <para>
/// With y scaled and t running from 0 to 1, y ~ N(g(t)·(1 + X·b_m) + X·b_a, s), where the trend g has the rate k and the
/// offset m and changes its rate by d_j at the changepoint t_j. The priors are k, m ~ N(0, 5), d ~ Laplace(0, tau),
/// b ~ N(0, prior scale) and s ~ N(0, 0.5) above zero. The coefficients are held in one array: k, m, d, b.
/// </para>
/// </remarks>
internal sealed class ProphetPosterior
{
    internal const int Rate = 0, Offset = 1, FirstChange = 2;

    private readonly double[] _time, _y, _capacity, _changepoints;
    private readonly int[] _firstAfter;
    private readonly double[][] _features;
    private readonly bool[] _multiplicative;
    private readonly bool _anyMultiplicative;
    private readonly ProphetGrowth _growth;
    private readonly double[] _trendScratch, _factorScratch, _additiveScratch, _curveScratch;

    internal ProphetPosterior(ProphetDesign design, ProphetDesign.Rows rows, double[] scaled)
    {
        _growth = design.Growth;
        _time = rows.Time;
        _y = scaled;
        _capacity = rows.Capacity;
        _changepoints = design.Changepoints;
        _features = rows.Features;
        _multiplicative = design.Multiplicative();
        _anyMultiplicative = Array.Exists(_multiplicative, value => value);
        LaplaceScale = design.ChangepointPrior;
        FirstFeature = FirstChange + _changepoints.Length;
        Count = FirstFeature + _features.Length;
        // The rows are in the order of time, so a changepoint acts on the rows from the first one after it.
        _firstAfter = new int[_changepoints.Length];
        for (int j = 0; j < _changepoints.Length; j++)
        {
            int row = 0;
            while (row < _time.Length && _time[row] <= _changepoints[j]) row++;
            _firstAfter[j] = row;
        }

        Ridge = new double[Count];
        Ridge[Rate] = Ridge[Offset] = 1.0 / 25.0;
        double[] priors = design.Priors();
        for (int c = 0; c < priors.Length; c++) Ridge[FirstFeature + c] = 1.0 / (priors[c] * priors[c]);

        _trendScratch = new double[_time.Length];
        _factorScratch = new double[_time.Length];
        _additiveScratch = new double[_time.Length];
        _curveScratch = new double[_time.Length];
    }

    /// <summary>The number of coefficients, without the noise.</summary>
    internal int Count { get; }

    internal int FirstFeature { get; }

    internal int Rows => _time.Length;

    internal double LaplaceScale { get; }

    /// <summary>The precision of every coefficient's normal prior; 0 for the changes of rate, whose prior is Laplace.</summary>
    internal double[] Ridge { get; }

    /// <summary>Whether the curve is linear in the coefficients.</summary>
    internal bool IsLinear => _growth != ProphetGrowth.Logistic && !_anyMultiplicative;

    internal bool IsChange(int coefficient) => coefficient >= FirstChange && coefficient < FirstFeature;

    /// <summary>Prophet's starting point: a curve through the first and the last observation.</summary>
    internal double[] Start()
    {
        var q = new double[Count];
        int last = Rows - 1;
        double span = _time[last] - _time[0];
        switch (_growth)
        {
            case ProphetGrowth.Flat:
                q[Offset] = _y.Average();
                break;
            case ProphetGrowth.Linear:
                q[Rate] = (_y[last] - _y[0]) / span;
                q[Offset] = _y[0] - q[Rate] * _time[0];
                break;
            default:
                double Ratio(int row) => _capacity[row] / Math.Max(0.01 * _capacity[row], Math.Min(0.99 * _capacity[row], _y[row]));
                double first = Ratio(0), end = Ratio(last);
                if (Math.Abs(first - end) <= 0.01) first *= 1.05;
                double a = Math.Log(first - 1.0), b = Math.Log(end - 1.0);
                q[Offset] = a * span / (a - b);
                q[Rate] = (a - b) / span;
                break;
        }

        return q;
    }

    /// <summary>The trend at every row, on the scale of the fit.</summary>
    internal static double[] Trend(ProphetGrowth growth, double[] time, double[] capacity, double[] changepoints, double[] q)
    {
        var trend = new double[time.Length];
        for (int i = 0; i < trend.Length; i++)
        {
            if (growth == ProphetGrowth.Flat)
            {
                trend[i] = q[Offset];
                continue;
            }

            double t = time[i];
            double sum = growth == ProphetGrowth.Linear ? q[Rate] * t + q[Offset] : q[Rate] * (t - q[Offset]);
            for (int j = 0; j < changepoints.Length; j++)
            {
                if (t > changepoints[j]) sum += q[FirstChange + j] * (t - changepoints[j]);
            }

            trend[i] = growth == ProphetGrowth.Linear ? sum : capacity[i] * Logistic(sum);
        }

        return trend;
    }

    internal static double Logistic(double value) => 1.0 / (1.0 + Math.Exp(-value));

    // The trend at the training rows, by running sums along the changepoints.
    private void Trend(double[] q, double[] trend)
    {
        if (_growth == ProphetGrowth.Flat)
        {
            for (int i = 0; i < trend.Length; i++) trend[i] = q[Offset];
            return;
        }

        bool logistic = _growth == ProphetGrowth.Logistic;
        double rate = q[Rate], offset = logistic ? -q[Rate] * q[Offset] : q[Offset];
        int next = 0;
        for (int i = 0; i < trend.Length; i++)
        {
            for (; next < _changepoints.Length && _firstAfter[next] <= i; next++)
            {
                rate += q[FirstChange + next];
                offset -= q[FirstChange + next] * _changepoints[next];
            }

            double sum = rate * _time[i] + offset;
            trend[i] = logistic ? _capacity[i] * Logistic(sum) : sum;
        }
    }

    private void Curve(double[] q, double[] trend, double[] factor, double[] curve)
    {
        Trend(q, trend);
        for (int i = 0; i < factor.Length; i++) factor[i] = 1.0;
        Array.Clear(_additiveScratch, 0, _additiveScratch.Length);
        for (int c = 0; c < _features.Length; c++) Add(q[FirstFeature + c], _features[c], _multiplicative[c] ? factor : _additiveScratch, 0);
        for (int i = 0; i < curve.Length; i++) curve[i] = trend[i] * factor[i] + _additiveScratch[i];
    }

    /// <summary>The differences between the series and the curve.</summary>
    internal double[] Residuals(double[] q)
    {
        var curve = new double[Rows];
        Curve(q, _trendScratch, _factorScratch, curve);
        for (int i = 0; i < curve.Length; i++) curve[i] = _y[i] - curve[i];
        return curve;
    }

    internal double SquaredError(double[] q)
    {
        Curve(q, _trendScratch, _factorScratch, _curveScratch);
        double sum = 0.0;
        for (int i = 0; i < _curveScratch.Length; i++)
        {
            double diff = _y[i] - _curveScratch[i];
            sum += diff * diff;
        }
        return sum;
    }

    /// <summary>The noise that maximises the density for the given sum of squared residuals: 4s⁴ + n·s² = SSE.</summary>
    internal double BestNoise(double squaredError)
    {
        double n = Rows;
        double root = Math.Sqrt(n * n + 16.0 * squaredError);
        // (root - n) / 8 without the cancellation of a small sum of squares.
        return Math.Max(1e-9, Math.Sqrt(2.0 * squaredError / (root + n)));
    }

    /// <summary>The logarithm of the density, without constants (Stan's <c>lp__</c>).</summary>
    internal double LogDensity(double[] q, double squaredError, double noise)
        => -Rows * Math.Log(noise) - squaredError / (2.0 * noise * noise) - 2.0 * noise * noise - Penalty(q);

    private double Penalty(double[] q)
    {
        double sum = 0.0;
        for (int p = 0; p < q.Length; p++) sum += IsChange(p) ? Math.Abs(q[p]) / LaplaceScale : 0.5 * Ridge[p] * q[p] * q[p];
        return sum;
    }

    /// <summary>The curve's normal equations at the given coefficients: JᵀJ and Jᵀr, and the residuals r.</summary>
    internal (double[][] Normal, double[] Right, double[] Residuals) Linearise(double[] q)
    {
        double[] trend = new double[Rows], factor = new double[Rows], residuals = new double[Rows];
        Curve(q, trend, factor, residuals);
        for (int i = 0; i < residuals.Length; i++) residuals[i] = _y[i] - residuals[i];

        // The columns of J; a changepoint's is zero before it.
        var columns = new double[Count][];
        var from = new int[Count];
        var slope = new double[Rows];
        for (int i = 0; i < slope.Length; i++)
        {
            double share = _growth == ProphetGrowth.Logistic ? trend[i] * (1.0 - trend[i] / _capacity[i]) : 1.0;
            slope[i] = factor[i] * share;
        }

        for (int p = 0; p < FirstFeature; p++) columns[p] = new double[Rows];
        if (_growth == ProphetGrowth.Flat)
        {
            columns[Offset] = factor;
            for (int p = 0; p < FirstFeature; p++) from[p] = p == Offset ? 0 : Rows;
        }
        else
        {
            bool logistic = _growth == ProphetGrowth.Logistic;
            for (int i = 0; i < Rows; i++)
            {
                columns[Rate][i] = slope[i] * (logistic ? _time[i] - q[Offset] : _time[i]);
                columns[Offset][i] = logistic ? -q[Rate] * slope[i] : slope[i];
            }

            for (int j = 0; j < _changepoints.Length; j++)
            {
                double[] column = columns[FirstChange + j];
                from[FirstChange + j] = _firstAfter[j];
                for (int i = _firstAfter[j]; i < Rows; i++) column[i] = slope[i] * (_time[i] - _changepoints[j]);
            }
        }

        for (int c = 0; c < _features.Length; c++)
        {
            double[] feature = _features[c];
            columns[FirstFeature + c] = _multiplicative[c] ? Multiply(feature, trend) : feature;
        }

        var normal = new double[Count][];
        var right = new double[Count];
        for (int a = 0; a < Count; a++) normal[a] = new double[Count];
        for (int a = 0; a < Count; a++)
        {
            right[a] = Dot(columns[a], residuals, from[a]);
            for (int b = 0; b <= a; b++) normal[a][b] = normal[b][a] = Dot(columns[a], columns[b], Math.Max(from[a], from[b]));
        }

        return (normal, right, residuals);
    }

    /// <summary>
    /// The lower triangular factor L of the curvature of the density, L·Lᵀ, for the normal equations at its maximum. The
    /// Laplace prior on the changes of rate has no curvature; a normal prior of the same variance stands in for it.
    /// </summary>
    internal double[][] CurvatureFactor(double[][] normal, double noise)
    {
        double precision = 1.0 / (noise * noise);
        var factor = new double[Count][];
        for (int a = 0; a < Count; a++)
        {
            double[] row = factor[a] = new double[a + 1];
            for (int b = 0; b <= a; b++)
            {
                double value = precision * normal[a][b];
                if (a == b) value = value * (1.0 + 1e-12) + (IsChange(a) ? 0.5 / (LaplaceScale * LaplaceScale) : Ridge[a]);
                for (int c = 0; c < b; c++) value -= row[c] * factor[b][c];
                row[b] = a == b ? Math.Sqrt(Math.Max(value, 1e-300)) : value / factor[b][b];
            }
        }

        return factor;
    }

    /// <summary>
    /// The log density of the coefficients and the logarithm of the noise (the last value of <paramref name="point"/>), with
    /// the change of variable Stan's sampler uses, and its gradient.
    /// </summary>
    internal double LogDensityGradient(double[] point, double[] gradient)
    {
        double[] trend = new double[Rows], factor = new double[Rows], residuals = new double[Rows];
        Curve(point, trend, factor, residuals);
        for (int i = 0; i < residuals.Length; i++) residuals[i] = _y[i] - residuals[i];
        double squares = Dot(residuals, residuals, 0);
        double noise = Math.Exp(point[Count]);
        double precision = 1.0 / (noise * noise);

        for (int c = 0; c < _features.Length; c++)
        {
            gradient[FirstFeature + c] = precision * (_multiplicative[c] ? Dot3(_features[c], trend, residuals) : Dot(_features[c], residuals, 0));
        }

        bool logistic = _growth == ProphetGrowth.Logistic;
        double sum = 0.0, moment = 0.0;
        int change = _changepoints.Length - 1;
        for (int i = Rows - 1; i >= -1; i--)
        {
            for (; change >= 0 && _firstAfter[change] == i + 1; change--)
            {
                gradient[FirstChange + change] = _growth == ProphetGrowth.Flat ? 0.0 : precision * (moment - _changepoints[change] * sum);
            }

            if (i < 0) break;
            double pull = residuals[i] * factor[i] * (logistic ? trend[i] * (1.0 - trend[i] / _capacity[i]) : 1.0);
            sum += pull;
            moment += pull * _time[i];
        }

        gradient[Rate] = _growth == ProphetGrowth.Flat ? 0.0 : precision * (logistic ? moment - point[Offset] * sum : moment);
        gradient[Offset] = precision * (logistic ? -point[Rate] * sum : sum);
        return Finish(point, gradient, squares, noise);
    }

    /// <summary>Adds the priors and the noise to a gradient that holds the likelihood's part.</summary>
    internal double Finish(double[] point, double[] gradient, double squaredError, double noise)
    {
        double penalty = 0.0;
        for (int p = 0; p < Count; p++)
        {
            if (IsChange(p))
            {
                penalty += Math.Abs(point[p]) / LaplaceScale;
                gradient[p] -= Math.Sign(point[p]) / LaplaceScale;
            }
            else
            {
                penalty += 0.5 * Ridge[p] * point[p] * point[p];
                gradient[p] -= Ridge[p] * point[p];
            }
        }

        double scaled = squaredError / (noise * noise), square = noise * noise;
        gradient[Count] = scaled - Rows - 4.0 * square + 1.0;
        return (1.0 - Rows) * point[Count] - 0.5 * scaled - 2.0 * square - penalty;
    }

    private static double[] Multiply(double[] a, double[] b)
    {
        var product = new double[a.Length];
        for (int i = 0; i < product.Length; i++) product[i] = a[i] * b[i];
        return product;
    }

    private static void Add(double weight, double[] values, double[] sum, int from)
    {
        if (weight == 0.0) return;
        for (int i = from; i < values.Length && i < sum.Length; i++) sum[i] += weight * values[i];
    }

    // Four sums side by side: the processor adds them in parallel, which a single running sum prevents.
    internal static double Dot(double[] a, double[] b, int from)
    {
        double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
        int i = from;
        for (; i + 3 < a.Length && i + 3 < b.Length; i += 4)
        {
            s0 += a[i] * b[i];
            s1 += a[i + 1] * b[i + 1];
            s2 += a[i + 2] * b[i + 2];
            s3 += a[i + 3] * b[i + 3];
        }

        for (; i < a.Length && i < b.Length; i++) s0 += a[i] * b[i];
        return s0 + s1 + s2 + s3;
    }

    private static double Dot3(double[] a, double[] b, double[] c)
    {
        double even = 0.0, odd = 0.0;
        int i = 0;
        for (; i + 1 < a.Length; i += 2)
        {
            even += a[i] * b[i] * c[i];
            odd += a[i + 1] * b[i + 1] * c[i + 1];
        }

        return i < a.Length ? even + odd + a[i] * b[i] * c[i] : even + odd;
    }
}
