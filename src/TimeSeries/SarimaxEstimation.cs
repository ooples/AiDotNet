using AiDotNet.Helpers;

namespace AiDotNet.TimeSeries;

/// <summary>A seasonal ARIMA model with its coefficients: what the filter needs to predict with.</summary>
internal sealed class SarimaxParameters
{
    internal SarimaxParameters(SarimaxForm form) => Form = form;

    internal SarimaxForm Form { get; }
    internal double[] Ar { get; set; } = Array.Empty<double>();
    internal double[] Ma { get; set; } = Array.Empty<double>();
    internal double[] SeasonalAr { get; set; } = Array.Empty<double>();
    internal double[] SeasonalMa { get; set; } = Array.Empty<double>();

    /// <summary>The coefficients of the regressors, on the scale of the series.</summary>
    internal double[] Regression { get; set; } = Array.Empty<double>();

    /// <summary>The state intercept: a constant and a slope on the time counted from 1.</summary>
    internal double Intercept { get; set; }

    internal double InterceptSlope { get; set; }

    /// <summary>The variance of the innovations.</summary>
    internal double Variance { get; set; }

    internal double LogLikelihood { get; set; }

    internal double[] ArWeights() => Form.Product(Ar, SeasonalAr, -1.0);

    internal double[] MaWeights() => Form.Product(Ma, SeasonalMa, 1.0);
}

/// <summary>Maximum likelihood estimation of a seasonal ARIMA model with regressors.</summary>
internal static class SarimaxEstimation
{
    // The coefficients are searched as the inverse hyperbolic tangents of partial autocorrelations, which covers exactly
    // the stationary and invertible models. At this bound a root is within 1e-6 of the unit circle.
    private const double Bound = 7.5;
    private const int RefinedStarts = 3;

    /// <summary>
    /// Fits the model. <paramref name="regressors"/> are on the scale of the series; <paramref name="interceptPowers"/>
    /// are the state intercepts (see <see cref="SarimaxLikelihood"/>). Cancelling ends the search at the best model so far.
    /// </summary>
    /// <exception cref="ArgumentException">There are not enough values, or the regressors do not have one solution.</exception>
    internal static SarimaxParameters Fit(
        SarimaxForm form, double[] series, double[][] regressors, int[] interceptPowers, int maxIterations, double tolerance,
        CancellationToken cancellation = default)
    {
        // Reject an unidentifiable fit before allocating the covariance for the initial levels.
        if (series.Length <= form.Degree || series.All(double.IsNaN))
            throw new ArgumentException("No observations remain for estimation after differencing.", nameof(series));
        var likelihood = new SarimaxLikelihood(form, series, regressors, interceptPowers);
        int unknowns = regressors.Length + interceptPowers.Length;
        if (likelihood.Observed <= unknowns + form.Coefficients)
        {
            throw new ArgumentException(
                $"The series is too short for this model: after differencing it has {Math.Max(likelihood.Observed, 0)} observed values, " +
                $"and {unknowns + form.Coefficients} coefficients and a variance have to be estimated.", nameof(series));
        }

        int count = form.Coefficients;
        var zero = new double[count];
        SarimaxLikelihood.Point white = At(likelihood, form, zero, out _);
        if (double.IsNegativeInfinity(white.LogLikelihood) || white.Regression.Length != unknowns)
        {
            if (unknowns == 0) throw new InvalidOperationException("The initial SARIMAX likelihood could not be evaluated.");
            throw new ArgumentException(
                "The regressors cannot be told apart: after differencing, one of them is constant or a combination of the others.",
                nameof(regressors));
        }

        double[] best = zero;
        if (count > 0 && !double.IsPositiveInfinity(white.LogLikelihood))
        {
            best = Search(likelihood, form, maxIterations, tolerance, cancellation);
        }

        SarimaxLikelihood.Point point = At(likelihood, form, best, out SarimaxParameters fitted);
        if (double.IsNegativeInfinity(point.LogLikelihood) || point.Regression.Length != unknowns)
            throw new InvalidOperationException("The fitted SARIMAX likelihood could not be evaluated.");
        fitted.Regression = point.Regression.Take(regressors.Length).ToArray();
        for (int k = 0; k < interceptPowers.Length; k++)
        {
            double value = point.Regression[regressors.Length + k];
            if (interceptPowers[k] == 0) fitted.Intercept = value;
            else fitted.InterceptSlope = value;
        }

        fitted.Variance = point.Variance;
        fitted.LogLikelihood = point.LogLikelihood;
        return fitted;
    }

    private static double[] Search(
        SarimaxLikelihood likelihood, SarimaxForm form, int maxIterations, double tolerance, CancellationToken cancellation)
    {
        int count = form.Coefficients;
        double Cost(double[] x)
        {
            double value = At(likelihood, form, x, out _).LogLikelihood;
            return double.IsNegativeInfinity(value) ? double.PositiveInfinity : -value / likelihood.Observed;
        }

        // The likelihood can have several peaks (an autoregressive and a moving-average term that nearly cancel), so the
        // leading coefficient of every polynomial is tried low, at zero and high, and the best few points are refined.
        int[] leading = LeadingIndices(form);
        var starts = new List<(double Cost, double[] X)>();
        double[] best = new double[count];
        double bestCost = double.PositiveInfinity;
        int combinations = 1;
        foreach (int _ in leading) combinations *= 3;
        for (int code = 0; code < combinations; code++)
        {
            if (cancellation.IsCancellationRequested) break;
            var x = new double[count];
            int rest = code;
            foreach (int index in leading)
            {
                x[index] = (rest % 3 - 1) * 0.6;
                rest /= 3;
            }

            double cost = Cost(x);
            starts.Add((cost, x));
            if (cost < bestCost) (best, bestCost) = (x, cost);
        }

        var lower = Enumerable.Repeat(-Bound, count).ToArray();
        var upper = Enumerable.Repeat(Bound, count).ToArray();
        var scale = Enumerable.Repeat(1.0, count).ToArray();
        foreach (var (_, start) in starts.OrderBy(entry => entry.Cost).Take(RefinedStarts))
        {
            var x = (double[])start.Clone();
            double cost = new BoundedLbfgsMinimizer(count).Minimize(
                (point, gradient) =>
                {
                    // A cancelled search ends at the best point it has reached, which is a complete model.
                    if (cancellation.IsCancellationRequested) return double.PositiveInfinity;
                    if (gradient is not null) Gradient(Cost, point, gradient);
                    return Cost(point);
                },
                x, lower, upper, scale, maxIterations, 1e-15, tolerance);
            if (cost < bestCost) (best, bestCost) = (x, cost);
            if (cancellation.IsCancellationRequested) break;
        }

        return best;
    }

    // Fourth-order differences: with a likelihood good to about 1e-13 the error is near 1e-10, below the tolerance.
    private static void Gradient(Func<double[], double> cost, double[] point, double[] gradient)
    {
        const double Step = 2e-3;
        var x = (double[])point.Clone();
        for (int i = 0; i < x.Length; i++)
        {
            double At(double offset)
            {
                x[i] = point[i] + offset;
                return cost(x);
            }

            gradient[i] = (8.0 * (At(Step) - At(-Step)) - (At(2.0 * Step) - At(-2.0 * Step))) / (12.0 * Step);
            x[i] = point[i];
        }
    }

    private static int[] LeadingIndices(SarimaxForm form)
    {
        var indices = new List<int>();
        int offset = 0;
        foreach (int size in new[] { form.P, form.Q, form.SeasonalP, form.SeasonalQ })
        {
            if (size > 0) indices.Add(offset);
            offset += size;
        }

        return indices.ToArray();
    }

    private static SarimaxLikelihood.Point At(SarimaxLikelihood likelihood, SarimaxForm form, double[] x, out SarimaxParameters parameters)
    {
        int offset = 0;
        double[] Next(int size, double sign)
        {
            double[] weights = FromPartialAutocorrelations(x, offset, size);
            offset += size;
            return Array.ConvertAll(weights, weight => sign * weight);
        }

        parameters = new SarimaxParameters(form)
        {
            Ar = Next(form.P, 1.0),
            Ma = Next(form.Q, -1.0),
            SeasonalAr = Next(form.SeasonalP, 1.0),
            SeasonalMa = Next(form.SeasonalQ, -1.0),
        };
        return likelihood.Evaluate(parameters.ArWeights(), parameters.MaWeights());
    }

    // The stationary autoregression with the given partial autocorrelations (Monahan 1984).
    private static double[] FromPartialAutocorrelations(double[] x, int offset, int size)
    {
        var weights = new double[size];
        for (int k = 0; k < size; k++)
        {
            double partial = Math.Tanh(x[offset + k]);
            var previous = (double[])weights.Clone();
            for (int i = 0; i < k; i++) weights[i] = previous[i] - partial * previous[k - 1 - i];
            weights[k] = partial;
        }

        return weights;
    }
}
