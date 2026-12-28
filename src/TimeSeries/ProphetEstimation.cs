using AiDotNet.Enums;

namespace AiDotNet.TimeSeries;

/// <summary>
/// Finds the maximum of Prophet's posterior density.
/// </summary>
/// <remarks>
/// <para>
/// The prior on the changes of rate has a corner at zero, so most of them are exactly zero at the maximum. prophet's own
/// optimiser takes derivatives across that corner and stops a little short; here the corner is part of the problem. Each
/// step linearises the curve (it is linear already unless growth is logistic or an effect multiplicative) and solves the
/// remaining problem, squares plus absolute values, exactly with the feature-sign search of Lee et al. (2007). The best
/// noise for given coefficients has a closed form.
/// </para>
/// </remarks>
internal static class ProphetEstimation
{
    private const int MaximumSteps = 2000;

    /// <summary>The coefficients and the noise at the maximum.</summary>
    /// <param name="posterior">The density.</param>
    /// <param name="cancellation">When it fires, the best coefficients so far are returned.</param>
    internal static (double[] Coefficients, double Noise) Maximise(ProphetPosterior posterior, CancellationToken cancellation)
    {
        double[] q = posterior.Start();
        double squares = posterior.SquaredError(q);
        double noise = posterior.BestNoise(squares);
        double[][]? normal = null;
        double[] right = Array.Empty<double>();
        int still = 0;
        for (int step = 0; step < MaximumSteps && !cancellation.IsCancellationRequested; step++)
        {
            if (normal is null || !posterior.IsLinear)
            {
                (normal, right, _) = posterior.Linearise(q);
                // Around zero instead of around q: J'(r + J q).
                for (int p = 0; p < right.Length; p++) right[p] += ProphetPosterior.Dot(normal[p], q, 0);
            }

            double[] target = Solve(posterior, normal, right, q, noise * noise, cancellation);
            if (cancellation.IsCancellationRequested || AiDotNet.Helpers.BuildCancellation.Token.IsCancellationRequested) break;
            double density = posterior.LogDensity(q, squares, noise);
            double[] next = target;
            double nextSquares = posterior.SquaredError(next);
            // A linearised step can overshoot; along it the density rises at first, so a shorter one will do.
            for (double share = 0.5; !(posterior.LogDensity(next, nextSquares, noise) >= density - 1e-13 * Math.Abs(density)); share *= 0.5)
            {
                if (share < 1e-12)
                {
                    (next, nextSquares) = (q, squares);
                    break;
                }

                next = new double[q.Length];
                for (int p = 0; p < q.Length; p++) next[p] = q[p] + share * (target[p] - q[p]);
                nextSquares = posterior.SquaredError(next);
            }

            noise = posterior.BestNoise(nextSquares);
            (q, squares) = (next, nextSquares);
            // Within 1e-10 of the maximum the coefficients are within 1e-5 of their own uncertainty.
            double gain = posterior.LogDensity(q, squares, noise) - density;
            still = gain <= Math.Max(1e-10, 1e-14 * Math.Abs(density)) ? still + 1 : 0;
            if (still == 2) break;
        }

        return (q, noise);
    }

    /// <summary>
    /// Minimises |J z - J q - r|²/2 + v·(Σ ridge·z²/2 + Σ|changes|/tau), v the squared noise, from the coefficients
    /// <paramref name="q"/>.
    /// </summary>
    private static double[] Solve(ProphetPosterior posterior, double[][] normal, double[] right, double[] q, double variance, CancellationToken cancellation)
    {
        int count = q.Length;
        double limit = variance / posterior.LaplaceScale;
        var system = new double[count][];
        for (int a = 0; a < count; a++)
        {
            system[a] = (double[])normal[a].Clone();
            system[a][a] += variance * posterior.Ridge[a];
        }

        double[] z = (double[])q.Clone();
        var sign = new int[count];
        var active = new bool[count];
        for (int p = 0; p < count; p++)
        {
            sign[p] = posterior.IsChange(p) ? Math.Sign(z[p]) : 0;
            active[p] = !posterior.IsChange(p) || sign[p] != 0;
        }

        // Every change of the active set lowers the objective, so the search ends; the bound is for rounding.
        for (int round = 0; round < 20 * count + 100; round++)
        {
            if (cancellation.IsCancellationRequested || AiDotNet.Helpers.BuildCancellation.Token.IsCancellationRequested) return q;
            double[] target = SolveActive(system, right, active, sign, limit);
            int first = -1;
            double share = 1.0;
            for (int p = 0; p < count; p++)
            {
                // A change of rate that would pass zero stops there.
                if (!active[p] || sign[p] == 0 || target[p] * sign[p] >= 0.0) continue;
                double reach = z[p] / (z[p] - target[p]);
                if (reach < share || first < 0) (first, share) = (p, reach);
            }

            if (first >= 0)
            {
                for (int p = 0; p < count; p++) if (active[p]) z[p] += share * (target[p] - z[p]);
                z[first] = 0.0;
                sign[first] = 0;
                active[first] = false;
                continue;
            }

            z = target;
            int worst = -1;
            double strongest = limit * (1.0 + 1e-9), direction = 0.0;
            for (int p = ProphetPosterior.FirstChange; p < posterior.FirstFeature; p++)
            {
                if (active[p]) continue;
                double pull = right[p] - ProphetPosterior.Dot(system[p], z, 0);
                if (Math.Abs(pull) > strongest) (worst, strongest, direction) = (p, Math.Abs(pull), pull);
            }

            if (worst < 0) break;
            active[worst] = true;
            sign[worst] = Math.Sign(direction);
        }

        return z;
    }

    // The coefficients of the active set that solve system·z = right - limit·sign; the others are zero.
    private static double[] SolveActive(double[][] system, double[] right, bool[] active, int[] sign, double limit)
    {
        int[] index = Enumerable.Range(0, active.Length).Where(p => active[p]).ToArray();
        int n = index.Length;
        var scale = new double[n];
        // Columns brought to length 1, with the diagonal raised a hair: two equal columns then share their coefficient
        // instead of dividing by zero. The refinement below takes the effect of the raise out where it matters.
        for (int a = 0; a < n; a++)
        {
            double diagonal = system[index[a]][index[a]];
            scale[a] = diagonal > 0.0 ? 1.0 / Math.Sqrt(diagonal) : 0.0;
        }

        var factor = new double[n][];
        for (int a = 0; a < n; a++)
        {
            double[] row = factor[a] = new double[a + 1];
            for (int b = 0; b <= a; b++)
            {
                double value = a == b ? 1.0 + 1e-13 : system[index[a]][index[b]] * scale[a] * scale[b];
                for (int c = 0; c < b; c++) value -= row[c] * factor[b][c];
                row[b] = a == b ? Math.Sqrt(Math.Max(value, 1e-14)) : value / factor[b][b];
            }
        }

        var solution = new double[active.Length];
        var rest = new double[n];
        for (int pass = 0; pass < 3; pass++)
        {
            for (int a = 0; a < n; a++) rest[a] = scale[a] * (right[index[a]] - limit * sign[index[a]] - ProphetPosterior.Dot(system[index[a]], solution, 0));
            for (int a = 0; a < n; a++)
            {
                for (int c = 0; c < a; c++) rest[a] -= factor[a][c] * rest[c];
                rest[a] /= factor[a][a];
            }

            for (int a = n - 1; a >= 0; a--)
            {
                rest[a] /= factor[a][a];
                for (int c = 0; c < a; c++) rest[c] -= factor[a][c] * rest[a];
            }

            for (int a = 0; a < n; a++) solution[index[a]] += scale[a] * rest[a];
        }

        return solution;
    }
}
