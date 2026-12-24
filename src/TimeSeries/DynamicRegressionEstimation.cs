namespace AiDotNet.TimeSeries;

/// <summary>A regression whose errors follow an ARIMA(p, d, q) model, fitted in double precision.</summary>
/// <remarks>
/// <para>
/// Without a penalty the regression and the errors are estimated together by exact maximum likelihood, as statsmodels'
/// <c>SARIMAX(y, exog, order=(p, d, q))</c> and R's <c>Arima(y, xreg)</c> do. With a penalty two steps alternate until the
/// slopes settle: the slopes minimise the squared one-step errors of the current error model, over twice their number, plus
/// strength·(ratio·Σ|b| + (1 - ratio)/2·Σb²), which is scikit-learn's elastic net on the whitened data; and the error model
/// is the maximum likelihood one for the current slopes. The mean is never penalised.
/// </para>
/// </remarks>
internal static class DynamicRegressionEstimation
{
    private const int MaxAlternations = 200;
    private const int MaxSweeps = 100000;

    internal sealed class Fit
    {
        internal double Mean { get; set; }
        internal double[] Slopes { get; set; } = Array.Empty<double>();
        internal double[] Ar { get; set; } = Array.Empty<double>();
        internal double[] Ma { get; set; } = Array.Empty<double>();
        internal double Variance { get; set; }

        /// <summary>Whether the series was too short for an error model, so that only the regression was fitted.</summary>
        internal bool ErrorsLeftOut { get; set; }

        /// <summary>The number of observations the error model needs beside these regressors.</summary>
        internal int RowsNeeded { get; set; }
    }

    /// <summary>Fits the model.</summary>
    /// <param name="series">The series; NaN where a value is missing.</param>
    /// <param name="regressors">The columns, as long as the series.</param>
    /// <param name="p">The autoregressive order of the errors.</param>
    /// <param name="d">The number of differences; the mean is fitted only without one, as in R.</param>
    /// <param name="q">The moving-average order of the errors.</param>
    /// <param name="penalty">The strength of the penalty on the slopes and the share of it that is absolute, or null.</param>
    /// <param name="maxIterations">The most iterations of a likelihood search.</param>
    /// <param name="tolerance">The gradient at which a likelihood search stops.</param>
    /// <param name="cancellation">Ends the fit at the best model so far.</param>
    internal static Fit Estimate(
        double[] series, double[][] regressors, int p, int d, int q, (double Strength, double Ratio)? penalty, int maxIterations,
        double tolerance, CancellationToken cancellation = default)
    {
        var form = new SarimaxForm(p, d, q, 0, 0, 0, 0);
        double[][] differenced = Array.ConvertAll(regressors, form.Difference);
        int[] kept = d == 0
            ? Independent(differenced, Enumerable.Repeat(1.0, series.Length).ToArray(), all: penalty is not null)
            : Independent(differenced, null, all: penalty is not null);
        double[][] columns = Array.ConvertAll(kept, k => regressors[k]);
        int observed = form.Difference(series).Count(value => !double.IsNaN(value));
        int unknowns = (d == 0 ? 1 : 0) + (penalty is null ? columns.Length : 0);
        int needed = unknowns + form.Coefficients + 2;
        bool tooShort = form.Coefficients > 0 && observed < needed;
        if (tooShort) form = new SarimaxForm(0, d, 0, 0, 0, 0, 0);

        (double mean, double[] slopes, SarimaxParameters errors) = penalty is not { } some
            ? Unpenalised(form, series, columns, maxIterations, tolerance, cancellation)
            : Penalised(form, series, columns, some, maxIterations, tolerance, cancellation);
        var all = new double[regressors.Length];
        for (int k = 0; k < kept.Length; k++) all[kept[k]] = slopes[k];
        return new Fit
        {
            Mean = mean,
            Slopes = all,
            Ar = tooShort ? new double[p] : errors.Ar,
            Ma = tooShort ? new double[q] : errors.Ma,
            Variance = errors.Variance,
            ErrorsLeftOut = tooShort,
            RowsNeeded = needed + d,
        };
    }

    private static (double Mean, double[] Slopes, SarimaxParameters Errors) Unpenalised(
        SarimaxForm form, double[] series, double[][] columns, int maxIterations, double tolerance, CancellationToken cancellation)
    {
        bool mean = form.D == 0;
        double[][] design = mean ? new[] { Enumerable.Repeat(1.0, series.Length).ToArray() }.Concat(columns).ToArray() : columns;
        SarimaxParameters fitted = SarimaxEstimation.Fit(form, series, design, Array.Empty<int>(), maxIterations, tolerance, cancellation);
        return mean
            ? (fitted.Regression[0], fitted.Regression.Skip(1).ToArray(), fitted)
            : (0.0, fitted.Regression, fitted);
    }

    private static (double Mean, double[] Slopes, SarimaxParameters Errors) Penalised(
        SarimaxForm form, double[] series, double[][] columns, (double Strength, double Ratio) penalty, int maxIterations, double tolerance,
        CancellationToken cancellation)
    {
        double[] y = form.Difference(series);
        // A missing value of the series hides its row of the regressors too.
        double[][] x = Array.ConvertAll(columns, column =>
        {
            double[] values = form.Difference(column);
            return values.Select((value, t) => double.IsNaN(y[t]) ? double.NaN : value).ToArray();
        });
        bool withMean = form.D == 0;
        double[] ones = Array.ConvertAll(y, value => double.IsNaN(value) ? double.NaN : 1.0);
        var stationary = new SarimaxForm(form.P, 0, form.Q, 0, 0, 0, 0);
        var errors = new SarimaxParameters(stationary) { Ar = new double[form.P], Ma = new double[form.Q], Variance = 1.0 };
        // The slopes and then the mean, as the error model is fitted for them and as the regression step answers it.
        int count = columns.Length + 1;
        var taken = new double[count];
        double[] answer = taken, lastAnswer = taken, lastStep = taken;
        for (int round = 0; round < MaxAlternations; round++)
        {
            double[][] whitened = Array.ConvertAll(x, column => Whitened(errors, column));
            double[]? whiteOnes = withMean ? Whitened(errors, ones) : null;
            answer = Descend(Whitened(errors, y), whitened, whiteOnes, penalty, taken);

            // Each step measured by how far it moves the regression line.
            var step = new double[count];
            for (int k = 0; k < columns.Length; k++) step[k] = (answer[k] - taken[k]) * Norm(whitened[k]);
            if (whiteOnes is not null) step[count - 1] = (answer[count - 1] - taken[count - 1]) * Norm(whiteOnes);
            bool settled = Norm(step) <= 1e-10 * Math.Sqrt(y.Length * Math.Max(errors.Variance, 1e-300));

            // Taking turns closes in by the same factor every time, which can be close to 1. Two steps show that factor, and
            // the point where such steps end is taken instead (Anderson's acceleration with one step of memory).
            taken = answer;
            if (round > 1 && !settled && Norm(step) < Norm(lastStep))
            {
                double[] change = step.Zip(lastStep, (now, before) => now - before).ToArray();
                double share = Dot(step, change) / Dot(change, change);
                double[] previous = lastAnswer;
                taken = answer.Select((value, k) => value - share * (value - previous[k])).ToArray();
            }

            (lastAnswer, lastStep) = (answer, step);
            var rest = (double[])series.Clone();
            for (int t = 0; t < rest.Length; t++)
            {
                rest[t] -= taken[count - 1];
                for (int k = 0; k < columns.Length; k++) rest[t] -= taken[k] * columns[k][t];
            }

            SarimaxParameters fitted = SarimaxEstimation.Fit(
                form, rest, Array.Empty<double[]>(), Array.Empty<int>(), maxIterations, tolerance, cancellation);
            errors = new SarimaxParameters(stationary) { Ar = fitted.Ar, Ma = fitted.Ma, Variance = fitted.Variance };
            // The first round weighs the rows as if the errors were white, so what it finds has yet to be fitted under the
            // error model, even where the penalty keeps every slope at zero.
            if (form.Coefficients == 0 || (settled && round > 0) || cancellation.IsCancellationRequested) break;
        }

        return (answer[count - 1], answer.Take(columns.Length).ToArray(), errors);
    }

    // The one-step errors of a column under the error model, each over its standard deviation; missing rows are left out.
    private static double[] Whitened(SarimaxParameters errors, double[] column)
    {
        var filter = SarimaxFilter.Run(errors, column, Array.Empty<double[]>());
        return Enumerable.Range(0, column.Length)
            .Where(t => !double.IsNaN(column[t]))
            .Select(t => (column[t] - filter.Fitted[t]) / Math.Sqrt(filter.FittedVariance[t] / errors.Variance))
            .ToArray();
    }

    // Coordinate descent on the penalised least squares problem, from the given slopes and mean (the last value).
    private static double[] Descend(
        double[] y, double[][] x, double[]? ones, (double Strength, double Ratio) penalty, double[] from)
    {
        var slopes = (double[])from.Clone();
        int n = y.Length;
        double absolute = n * penalty.Strength * penalty.Ratio, square = n * penalty.Strength * (1.0 - penalty.Ratio);
        var residual = (double[])y.Clone();
        void Move(double[] column, double by)
        {
            for (int t = 0; t < n; t++) residual[t] -= by * column[t];
        }

        if (ones is not null) Move(ones, slopes[x.Length]);
        for (int k = 0; k < x.Length; k++) Move(x[k], slopes[k]);
        double[] squares = Array.ConvertAll(x, column => column.Sum(value => value * value));
        double onesSquare = ones is null ? 0.0 : ones.Sum(value => value * value);
        double limit = 1e-13 * Norm(y);
        for (int sweep = 0; sweep < MaxSweeps; sweep++)
        {
            double moved = 0.0;
            if (ones is not null)
            {
                double step = Dot(ones, residual) / onesSquare;
                Move(ones, step);
                slopes[x.Length] += step;
                moved = Math.Abs(step) * Math.Sqrt(onesSquare);
            }

            for (int k = 0; k < x.Length; k++)
            {
                double pull = Dot(x[k], residual) + squares[k] * slopes[k];
                double next = Math.Sign(pull) * Math.Max(Math.Abs(pull) - absolute, 0.0);
                next = next == 0.0 ? 0.0 : next / (squares[k] + square);
                double step = next - slopes[k];
                if (step == 0.0) continue;
                Move(x[k], step);
                slopes[k] = next;
                moved = Math.Max(moved, Math.Abs(step) * Math.Sqrt(squares[k]));
            }

            if (moved <= limit) break;
        }

        return slopes;
    }

    // The columns whose slopes can be told apart. A column that is constant (zero once differenced), which the mean already
    // carries, has none; without a penalty neither has a combination of the columns before it.
    private static int[] Independent(double[][] columns, double[]? ones, bool all)
    {
        var basis = new List<double[]>();
        if (ones is { Length: > 0 }) basis.Add(Array.ConvertAll(ones, value => value / Math.Sqrt(ones.Length)));
        var kept = new List<int>();
        for (int k = 0; k < columns.Length; k++)
        {
            double size = Norm(columns[k]);
            var rest = (double[])columns[k].Clone();
            // Twice, because one pass of Gram and Schmidt leaves rounding of the size of what it removes.
            for (int pass = 0; pass < 2; pass++)
            {
                foreach (double[] direction in basis)
                {
                    double along = Dot(direction, rest);
                    for (int t = 0; t < rest.Length; t++) rest[t] -= along * direction[t];
                }
            }

            double left = Norm(rest);
            if (!(left > 1e-10 * size)) continue;
            kept.Add(k);
            if (!all) basis.Add(Array.ConvertAll(rest, value => value / left));
        }

        return kept.ToArray();
    }

    private static double Dot(double[] a, double[] b)
    {
        double sum = 0.0;
        for (int i = 0; i < a.Length; i++) sum += a[i] * b[i];
        return sum;
    }

    private static double Norm(double[] a) => Math.Sqrt(Dot(a, a));
}
