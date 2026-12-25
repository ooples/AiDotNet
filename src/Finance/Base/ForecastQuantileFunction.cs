using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;

namespace AiDotNet.Finance.Base;

/// <summary>
/// The whole distribution of one forecast value, read from the few quantile levels a model forecasts: interpolated
/// between them and continued beyond the outermost ones as <see cref="ForecastSamplingOptions"/> says.
/// </summary>
internal sealed class ForecastQuantileFunction
{
    private const double MaxEstimatedDegrees = 200;
    private const double MaxEstimatedShape = 0.95;

    private readonly double[] _levels;
    private readonly double[] _scores;
    private readonly ForecastQuantileInterpolation _interpolation;
    private readonly ForecastTailOptions _lower;
    private readonly ForecastTailOptions _upper;

    /// <param name="levels">The model's levels, ascending, each strictly between 0 and 1.</param>
    /// <param name="sampling">Validated settings.</param>
    /// <exception cref="NotSupportedException">The levels are too few for what the settings ask.</exception>
    public ForecastQuantileFunction(double[] levels, ForecastSamplingOptions sampling)
    {
        if (levels.Length < 2)
            throw new NotSupportedException(
                $"Drawing futures takes at least two quantile levels, and the model has {levels.Length}. " +
                "Ask for no more steps than its horizon.");
        for (int i = 0; i < levels.Length; i++)
        {
            if (!(levels[i] > 0 && levels[i] < 1) || i > 0 && levels[i] <= levels[i - 1])
                throw new ArgumentException("The levels must ascend strictly between 0 and 1.", nameof(levels));
        }

        _levels = levels;
        _scores = Array.ConvertAll(levels, StatisticalSpecialFunctions.InverseNormal);
        _interpolation = sampling.Interpolation ?? ForecastQuantileInterpolation.NormalScale;
        _lower = sampling.LowerTail ?? new ForecastTailOptions();
        _upper = sampling.UpperTail ?? new ForecastTailOptions();
        RequireLevels(_lower, nameof(sampling.LowerTail), levels.Count(level => level < 0.5));
        RequireLevels(_upper, nameof(sampling.UpperTail), levels.Count(level => level > 0.5));
    }

    private void RequireLevels(ForecastTailOptions tail, string name, int onThisSide)
    {
        if (tail is { Kind: ForecastTailKind.StudentT, DegreesOfFreedom: null } && _levels.Length < 5)
            throw new NotSupportedException(
                $"Estimating the degrees of freedom of {name} takes at least 5 quantile levels, and the model has " +
                $"{_levels.Length}. Set {nameof(tail.DegreesOfFreedom)}.");
        if (tail is { Kind: ForecastTailKind.GeneralizedPareto, Shape: null } && onThisSide < 3)
            throw new NotSupportedException(
                $"Estimating the shape of {name} takes at least 3 quantile levels on its side of the median, and the model " +
                $"has {onThisSide}. Set {nameof(tail.Shape)}.");
    }

    /// <summary>The value at each level of <paramref name="at"/>.</summary>
    /// <param name="values">The model's forecast for its levels. Sorted here, for a model whose levels cross.</param>
    /// <param name="at">Levels strictly between 0 and 1.</param>
    public double[] Values(double[] values, double[] at)
    {
        var sorted = (double[])values.Clone();
        Array.Sort(sorted);
        if (double.IsNaN(sorted[0]) || double.IsInfinity(sorted[0]) || double.IsInfinity(sorted[sorted.Length - 1]))
            throw new InvalidOperationException("The model forecast a quantile that is not a finite number.");

        // Both estimates depend on the forecast only, so they are made at most once, when a draw first needs them.
        Func<double, double>? lower = null, upper = null;
        var result = new double[at.Length];
        for (int i = 0; i < at.Length; i++)
        {
            double level = at[i];
            if (level < _levels[0] && _lower.CustomTail is { } customLower)
            {
                double value = customLower.Quantile(level, Array.AsReadOnly(_levels), Array.AsReadOnly(sorted));
                result[i] = Checked(customLower, level, value, value <= sorted[0]);
                continue;
            }

            if (level > _levels[_levels.Length - 1] && _upper.CustomTail is { } customUpper)
            {
                double value = customUpper.Quantile(level, Array.AsReadOnly(_levels), Array.AsReadOnly(sorted));
                result[i] = Checked(customUpper, level, value, value >= sorted[sorted.Length - 1]);
                continue;
            }

            result[i] = level < _levels[0] ? (lower ??= LowerTail(sorted))(level)
                : level > _levels[_levels.Length - 1] ? (upper ??= UpperTail(sorted))(level)
                : Inside(sorted, level);
        }

        return result;
    }

    private static double Checked(IForecastTail tail, double level, double value, bool onItsSide)
        => onItsSide && !double.IsInfinity(value)
            ? value
            : throw new InvalidOperationException(
                $"The custom tail {tail.GetType().Name} returned {value} at level {level}: it must be finite and lie beyond " +
                "the model's outermost quantile.");

    private double Inside(double[] values, double level)
    {
        int right = Array.BinarySearch(_levels, level);
        if (right >= 0) return values[right];
        right = ~right;
        double[] axis = _interpolation == ForecastQuantileInterpolation.Linear ? _levels : _scores;
        double position = _interpolation == ForecastQuantileInterpolation.Linear ? level : StatisticalSpecialFunctions.InverseNormal(level);
        double share = (position - axis[right - 1]) / (axis[right] - axis[right - 1]);
        return values[right - 1] + share * (values[right] - values[right - 1]);
    }

    private Func<double, double> UpperTail(double[] values) => Tail(_upper, nameof(ForecastSamplingOptions.UpperTail), _levels, _scores, values);

    // The lower tail is the upper tail of the mirrored distribution: levels 1 - p, values -x.
    private Func<double, double> LowerTail(double[] values)
    {
        var mirrored = Tail(
            _lower,
            nameof(ForecastSamplingOptions.LowerTail),
            Enumerable.Reverse(Array.ConvertAll(_levels, level => 1 - level)).ToArray(),
            Enumerable.Reverse(Array.ConvertAll(_scores, score => -score)).ToArray(),
            Enumerable.Reverse(Array.ConvertAll(values, value => -value)).ToArray());
        return level => -mirrored(1 - level);
    }

    /// <summary>The upper tail of the distribution with the given levels (above the last of them).</summary>
    private static Func<double, double> Tail(
        ForecastTailOptions tail, string name, double[] levels, double[] scores, double[] values)
    {
        int last = levels.Length - 1;
        double edge = values[last];
        double normalSlope = (edge - values[last - 1]) / (scores[last] - scores[last - 1]);
        switch (tail.Kind)
        {
            case ForecastTailKind.Flat:
                return _ => edge;
            case ForecastTailKind.Error:
                return level => throw new InvalidOperationException(
                    $"A sampled future fell beyond the model's outermost quantile level, which {name} = Error forbids. " +
                    "Choose another kind of tail, or train the model with more extreme levels.");
            case ForecastTailKind.StudentT:
            {
                double degrees = tail.DegreesOfFreedom ?? EstimateDegrees(levels, values);
                double start = StatisticalSpecialFunctions.InverseStudentT(levels[last], degrees);
                double before = StatisticalSpecialFunctions.InverseStudentT(levels[last - 1], degrees);
                double slope = (edge - values[last - 1]) / (start - before);
                return level => edge + slope * (StatisticalSpecialFunctions.InverseStudentT(level, degrees) - start);
            }
            case ForecastTailKind.GeneralizedPareto:
            {
                double shape = tail.Shape ?? EstimateShape(levels, values);
                double beyond = 1 - levels[last];
                // The scale that keeps the density continuous with the outermost segment, a normal one.
                double density = Math.Exp(-0.5 * scores[last] * scores[last]) / Math.Sqrt(2 * Math.PI);
                double scale = normalSlope * beyond / density;
                return level =>
                {
                    double excess = Math.Log(beyond / (1 - level));
                    return edge + scale * (Math.Abs(shape) < 1e-9 ? excess : (Math.Exp(shape * excess) - 1) / shape);
                };
            }
            default:
                return level => edge + normalSlope * (StatisticalSpecialFunctions.InverseNormal(level) - scores[last]);
        }
    }

    /// <summary>
    /// The degrees of freedom whose quantiles lie closest to a straight line against the model's, in least squares.
    /// </summary>
    private static double EstimateDegrees(double[] levels, double[] values)
    {
        double Misfit(double logDegrees)
        {
            double[] x = Array.ConvertAll(levels, level => StatisticalSpecialFunctions.InverseStudentT(level, Math.Exp(logDegrees)));
            double meanX = x.Average(), meanY = values.Average(), xx = 0, xy = 0, yy = 0;
            for (int i = 0; i < x.Length; i++)
            {
                xx += (x[i] - meanX) * (x[i] - meanX);
                xy += (x[i] - meanX) * (values[i] - meanY);
                yy += (values[i] - meanY) * (values[i] - meanY);
            }

            return yy - xy * xy / xx;
        }

        // A coarse grid, then a golden-section search around its best point.
        const int points = 25;
        double low = 0, high = Math.Log(MaxEstimatedDegrees), step = (high - low) / (points - 1);
        double best = Enumerable.Range(0, points).Select(i => low + i * step).OrderBy(Misfit).First();
        double a = Math.Max(low, best - step), b = Math.Min(high, best + step);
        double golden = (Math.Sqrt(5) - 1) / 2;
        for (int i = 0; i < 30; i++)
        {
            double left = b - golden * (b - a), right = a + golden * (b - a);
            if (Misfit(left) <= Misfit(right)) b = right;
            else a = left;
        }

        return Math.Exp((a + b) / 2);
    }

    /// <summary>
    /// The shape that gives the three outermost quantiles their spacing. The ratio of the two gaps rises with the shape
    /// and depends on nothing else, so it is found by bisection.
    /// </summary>
    private static double EstimateShape(double[] levels, double[] values)
    {
        int last = levels.Length - 1;
        double inner = values[last - 1] - values[last - 2], outer = values[last] - values[last - 1];
        if (!(inner > 0)) return outer > 0 ? MaxEstimatedShape : 0;

        double Growth(double shape, double from, double to)
        {
            double a = -Math.Log(1 - from), b = -Math.Log(1 - to);
            return Math.Abs(shape) < 1e-9 ? b - a : (Math.Exp(shape * b) - Math.Exp(shape * a)) / shape;
        }

        double low = -MaxEstimatedShape, high = MaxEstimatedShape;
        for (int i = 0; i < 60; i++)
        {
            double middle = (low + high) / 2;
            double ratio = Growth(middle, levels[last - 1], levels[last]) / Growth(middle, levels[last - 2], levels[last - 1]);
            if (ratio < outer / inner) low = middle;
            else high = middle;
        }

        return (low + high) / 2;
    }
}
