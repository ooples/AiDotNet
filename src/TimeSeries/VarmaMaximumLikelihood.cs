using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading;

namespace AiDotNet.TimeSeries;

/// <summary>
/// Exact Gaussian maximum likelihood for a VARMA(p, q) model with an intercept,
/// y_t = c + A_1 y_{t-1} + ... + A_p y_{t-p} + e_t + M_1 e_{t-1} + ... + M_q e_{t-q}, e_t ~ N(0, S): the model
/// statsmodels' VARMAX(order=(p, q), trend='c') fits.
/// </summary>
/// <remarks>
/// The likelihood comes from a Kalman filter on Harvey's state-space form (state dimension m * max(p, q + 1)),
/// started from the stationary distribution; the search is BFGS over the intercepts, the AR and MA matrices and the
/// Cholesky factor of S (its diagonal on a log scale). Parameters that make the process nonstationary or its moving
/// average non-invertible are rejected, as statsmodels' default enforce_stationarity and enforce_invertibility do.
/// </remarks>
internal static class VarmaMaximumLikelihood
{
    internal sealed class Fit
    {
        public double[] Intercepts = Array.Empty<double>();
        /// <summary>Row i: the AR coefficients of equation i, lag-major (lag 1 columns first).</summary>
        public double[][] Ar = Array.Empty<double[]>();
        /// <summary>Row i: the MA coefficients of equation i, lag-major.</summary>
        public double[][] Ma = Array.Empty<double[]>();
        public double[,] Covariance = new double[0, 0];
        public double LogLikelihood;
    }

    // The exact fit's budget: BFGS keeps a dense inverse Hessian (parameters^2 doubles) and its first central-difference
    // gradient alone is 2 x parameters likelihood evaluations, each a filter pass of about rows x states^3 operations.
    // 2,048 parameters is a 32 MiB Hessian; 2e10 operations is seconds of gradient on one core.
    private const int MaxExactParameters = 2048;
    private const double MaxGradientOperations = 2e10;

    /// <summary>The number of parameters the search runs over: intercepts, AR and MA matrices, and the Cholesky factor of S.</summary>
    internal static long ParameterCount(int m, int p, int q)
        => m + ((long)m * m * (p + q)) + ((long)m * (m + 1) / 2);

    /// <summary>
    /// Whether the exact fit's working set (the dense inverse Hessian) and its first gradient (2 x parameters filter
    /// passes) fit the budget. Checked before the optimizer starts, because neither cost is bounded once it has:
    /// 100 series with p = q = 1 have 25,150 parameters, a 4.7 GiB Hessian and 50,300 evaluations per gradient.
    /// </summary>
    internal static bool WithinExactBudget(int m, int p, int q, int n)
    {
        long parameters = ParameterCount(m, p, q);
        double states = (double)m * Math.Max(p, q + 1);
        double gradient = 2.0 * parameters * Math.Max(n, 1) * states * states * states;
        return parameters <= MaxExactParameters && gradient <= MaxGradientOperations;
    }

    /// <summary>
    /// The exact maximum likelihood estimate from the best of <paramref name="starts"/> (a start outside the
    /// stationary and invertible region is moved into it first). Null when no start has a
    /// finite likelihood, when the model is over the exact fit's budget (<see cref="WithinExactBudget"/>), or when
    /// <paramref name="cancellationToken"/> is cancelled before every start's search completed (a partial search is
    /// not the estimate).
    /// </summary>
    internal static Fit? Estimate(
        double[][] rows, int p, int q, IEnumerable<Fit> starts, int maxIterations, double tolerance,
        CancellationToken cancellationToken = default)
    {
        int n = rows.Length;
        if (n == 0) return null;
        int m = rows[0].Length;
        if (!WithinExactBudget(m, p, q, n)) return null;
        double Objective(double[] u) => Negative(u, rows, m, p, q, cancellationToken);
        Fit? best = null;
        foreach (var start in AdmissibleStarts(starts, rows, m, p, q, cancellationToken))
        {
            if (cancellationToken.IsCancellationRequested) return null;
            double[] x0 = Pack(start, m, p, q);
            double f0;
            try
            {
                f0 = Objective(x0);
            }
            catch (OperationCanceledException)
            {
                return null;
            }

            if (!IsFinite(f0)) continue;

            // Minimize ends at its last complete iterate when an evaluation is cancelled; that is not a converged fit.
            var (x, value) = ArimaMaximumLikelihood.Minimize(Objective, x0, f0, maxIterations, tolerance);
            if (cancellationToken.IsCancellationRequested) return null;
            if (!IsFinite(value) || (best is not null && -value <= best.LogLikelihood)) continue;
            best = Unpack(x, m, p, q);
            best.LogLikelihood = -value;
        }

        return best;
    }

    /// <summary>
    /// The starts the search can run from: each one whose AR part is stationary and whose MA part is invertible, and
    /// for each other one a copy pulled inside that region plus a start without any dynamics.
    /// </summary>
    /// <remarks>
    /// A trending or short series gives least-squares estimates outside the region, where the likelihood does not
    /// exist. Without an admissible start there was no estimate at all, and the explosive least-squares fit was left to
    /// forecast. statsmodels' VARMAX.start_params replaces such coefficients by zeros. Multiplying the lag-l matrix by
    /// c^l multiplies every eigenvalue of the companion matrix by c, so a c below one always gets inside.
    /// </remarks>
    private static IEnumerable<Fit> AdmissibleStarts(
        IEnumerable<Fit> starts, double[][] rows, int m, int p, int q, CancellationToken cancellationToken)
    {
        bool replaced = false;
        double[] mean = Enumerable.Range(0, m).Select(i => rows.Average(row => row[i])).ToArray();
        foreach (var start in starts)
        {
            bool inside = ReferenceEquals(Admissible(start, rows, p, q), start);
            replaced |= !inside;
            if (inside) yield return start;
            else
            {
                foreach (var pulled in PulledInsideStarts(start, rows, m, p, q, cancellationToken)) yield return pulled;
            }
        }

        if (!replaced) yield break;
        var covariance = new double[m, m];
        for (int i = 0; i < m; i++)
        {
            for (int j = 0; j < m; j++) covariance[i, j] = rows.Average(row => (row[i] - mean[i]) * (row[j] - mean[j]));
        }

        yield return new Fit
        {
            Intercepts = mean,
            Ar = Enumerable.Range(0, m).Select(_ => new double[m * p]).ToArray(),
            Ma = Enumerable.Range(0, m).Select(_ => new double[m * q]).ToArray(),
            Covariance = covariance,
        };
    }

    // How far inside matters for where the search ends: a smooth series needs roots close to the boundary, a noisy one
    // does not. So several distances are tried, each with its best error variance, the likeliest first. The likeliest start
    // need not lead to the likeliest end, and which of two ends one start reaches can hang on the last digit of a sum, which
    // differs between processors. So every one is searched and the best end wins.
    private static IEnumerable<Fit> PulledInsideStarts(Fit fit, double[][] rows, int m, int p, int q, CancellationToken cancellationToken)
    {
        double Likelihood(Fit candidate)
        {
            try
            {
                return -Negative(Pack(candidate, m, p, q), rows, m, p, q, cancellationToken);
            }
            catch (OperationCanceledException)
            {
                return double.NegativeInfinity;
            }
        }

        var found = new List<(Fit Start, double Value)>();
        foreach (double shrink in new[] { 0.9999, 0.999, 0.99, 0.97, 0.95, 0.9, 0.8 })
        {
            Fit candidate = Admissible(fit, rows, p, q, shrink);
            double value = Likelihood(candidate);
            if (!IsFinite(value)) continue;

            // log L(k S) = log L(S) - (n m / 2) log k + (Q / 2) (1 - 1 / k), Q the weighted squared errors, is highest at
            // k = Q / (n m). The likelihood at S and at 4 S gives Q.
            double count = rows.Length * m;
            double quadratic = (Likelihood(Scaled(candidate, 4.0)) - value + (0.5 * count * Math.Log(4.0))) * 8.0 / 3.0;
            if (IsFinite(quadratic) && quadratic > 0.0)
            {
                candidate = Scaled(candidate, quadratic / count);
                value = Likelihood(candidate);
            }

            if (IsFinite(value)) found.Add((candidate, value));
        }

        return found.Count == 0 ? new[] { Admissible(fit, rows, p, q) } : found.OrderByDescending(s => s.Value).Select(s => s.Start);
    }

    private static Fit Scaled(Fit fit, double factor)
    {
        var covariance = (double[,])fit.Covariance.Clone();
        for (int i = 0; i < covariance.GetLength(0); i++)
        {
            for (int j = 0; j < covariance.GetLength(1); j++) covariance[i, j] *= factor;
        }

        return new Fit { Intercepts = fit.Intercepts, Ar = fit.Ar, Ma = fit.Ma, Covariance = covariance };
    }

    /// <summary>
    /// <paramref name="fit"/> itself when it is stationary and invertible, otherwise a copy pulled inside that region
    /// whose mean is the mean of <paramref name="rows"/>. A forecast from it cannot grow without bound.
    /// </summary>
    internal static Fit Admissible(Fit fit, double[][] rows, int p, int q, double shrink = 0.95)
    {
        int m = fit.Intercepts.Length;
        double[][] ar = PulledInside(fit.Ar, m, p, negate: false, shrink);
        double[][] ma = PulledInside(fit.Ma, m, q, negate: true, shrink);
        if (ReferenceEquals(ar, fit.Ar) && ReferenceEquals(ma, fit.Ma)) return fit;
        double[] mean = Enumerable.Range(0, m).Select(i => rows.Average(row => row[i])).ToArray();
        return new Fit { Intercepts = InterceptsFor(ar, mean, m, p), Ar = ar, Ma = ma, Covariance = fit.Covariance };
    }

    // The same array when its companion matrix is stable; otherwise the lag-l coefficients times c^l for the first
    // c = shrink, shrink^2, ... that makes it stable. Coefficients that are not finite become zeros.
    private static double[][] PulledInside(double[][] coefficients, int m, int order, bool negate, double shrink)
    {
        if (order == 0 || Stable(Companion(coefficients, m, order, negate), m * order)) return coefficients;
        if (coefficients.All(row => row.All(IsFinite)))
        {
            for (double c = shrink; c > 0.02; c = c > 0.9 ? c * shrink : c * Math.Min(shrink, 0.95))
            {
                double factor = c;
                double[][] scaled = coefficients
                    .Select(row => row.Select((value, index) => value * Math.Pow(factor, index / m + 1)).ToArray())
                    .ToArray();
                if (Stable(Companion(scaled, m, order, negate), m * order)) return scaled;
            }
        }

        return coefficients.Select(row => new double[row.Length]).ToArray();
    }

    // The intercepts that give the process the mean of the data: c = (I - A_1 - ... - A_p) mean.
    private static double[] InterceptsFor(double[][] ar, double[] mean, int m, int p)
        => Enumerable.Range(0, m)
            .Select(i => mean[i] - Enumerable.Range(0, m * p).Sum(index => ar[i][index] * mean[index % m]))
            .ToArray();

    /// <summary>
    /// The one-step predictions of every observed row (from the rows before it) followed by the forecasts of the
    /// next <paramref name="steps"/> rows, all from the exact Kalman filter.
    /// </summary>
    internal static double[][]? Predict(Fit fit, double[][] rows, int steps)
    {
        int m = fit.Intercepts.Length;
        int p = m == 0 ? 0 : fit.Ar[0].Length / m;
        int q = m == 0 ? 0 : fit.Ma[0].Length / m;
        var system = BuildSystem(fit, m, p, q);
        if (system is null) return null;
        var predictions = new double[rows.Length + steps][];
        double? logLikelihood = Filter(system, rows, predictions, steps, CancellationToken.None);
        if (logLikelihood is null) return null;

        // A finite covariance does not make the predictions finite: a huge but finite row can make the filtered
        // state's dot products add opposite infinities. Such a result is no prediction, so the caller falls back.
        foreach (double[] row in predictions)
        {
            foreach (double value in row)
            {
                if (!IsFinite(value)) return null;
            }
        }

        return predictions;
    }

    private sealed class StateSystem
    {
        public int M;
        public int K;
        public double[] Mean = Array.Empty<double>();
        public double[,] Transition = new double[0, 0];
        public double[,] StateNoise = new double[0, 0];
        public double[,] Initial = new double[0, 0];
    }

    private static double Negative(double[] u, double[][] rows, int m, int p, int q, CancellationToken cancellationToken)
    {
        cancellationToken.ThrowIfCancellationRequested();
        var system = BuildSystem(Unpack(u, m, p, q), m, p, q);
        if (system is null) return double.PositiveInfinity;
        double? logLikelihood = Filter(system, rows, null, 0, cancellationToken);
        return logLikelihood is null ? double.PositiveInfinity : -logLikelihood.Value;
    }

    private static StateSystem? BuildSystem(Fit fit, int m, int p, int q)
    {
        int r = Math.Max(p, q + 1);
        int k = m * r;

        // The MA polynomial must be invertible: its companion matrix must be stable.
        if (q > 0 && !Stable(Companion(fit.Ma, m, q, negate: true), m * q)) return null;

        var transition = new double[k, k];
        for (int lag = 0; lag < p; lag++)
        {
            for (int i = 0; i < m; i++)
            {
                for (int j = 0; j < m; j++) transition[lag * m + i, j] = fit.Ar[i][lag * m + j];
            }
        }

        for (int block = 0; block + 1 < r; block++)
        {
            for (int i = 0; i < m; i++) transition[block * m + i, (block + 1) * m + i] = 1.0;
        }

        // R = [I; M_1; ...; M_{r-1}], and the state noise R S R'.
        var loading = new double[k, m];
        for (int i = 0; i < m; i++) loading[i, i] = 1.0;
        for (int lag = 0; lag < q; lag++)
        {
            for (int i = 0; i < m; i++)
            {
                for (int j = 0; j < m; j++) loading[(lag + 1) * m + i, j] = fit.Ma[i][lag * m + j];
            }
        }

        var noise = new double[k, k];
        for (int a = 0; a < k; a++)
        {
            for (int b = 0; b < k; b++)
            {
                double sum = 0.0;
                for (int i = 0; i < m; i++)
                {
                    if (loading[a, i] == 0.0) continue;
                    for (int j = 0; j < m; j++) sum += loading[a, i] * fit.Covariance[i, j] * loading[b, j];
                }

                noise[a, b] = sum;
            }
        }

        double[,]? initial = Lyapunov(transition, noise, k);
        if (initial is null) return null;

        // The mean, (I - A_1 - ... - A_p)^-1 c.
        var system = new double[m][];
        for (int i = 0; i < m; i++)
        {
            system[i] = new double[m];
            system[i][i] = 1.0;
            for (int lag = 0; lag < p; lag++)
            {
                for (int j = 0; j < m; j++) system[i][j] -= fit.Ar[i][lag * m + j];
            }
        }

        double[]? mean = Solve(system, fit.Intercepts);
        if (mean is null) return null;
        return new StateSystem { M = m, K = k, Mean = mean, Transition = transition, StateNoise = noise, Initial = initial };
    }

    // Runs the filter; fills one-step predictions (and then forecasts) when asked. Null when a step's covariance is
    // not positive definite. Throws OperationCanceledException when the token is cancelled (checked every row).
    private static double? Filter(StateSystem s, double[][] rows, double[][]? predictions, int steps, CancellationToken cancellationToken)
    {
        int m = s.M, k = s.K;
        var state = new double[k];
        var nextState = new double[k];
        var covariance = (double[,])s.Initial.Clone();
        var filteredCovariance = new double[k, k];
        var tp = new double[k, k];
        double logLikelihood = 0.0;
        var innovation = new double[m];
        var solved = new double[m];
        var cholZ = new double[m];
        var f = new double[m][];
        var chol = new double[m][];
        for (int i = 0; i < m; i++)
        {
            f[i] = new double[m];
            chol[i] = new double[m];
        }

        var pz = new double[k][];
        var gain = new double[k][];
        for (int a = 0; a < k; a++)
        {
            pz[a] = new double[m];
            gain[a] = new double[m];
        }

        var filtered = new double[k];
        double mLog2Pi = m * Math.Log(2.0 * Math.PI);

        for (int t = 0; t < rows.Length; t++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            double[] rowT = rows[t];
            double[]? predT = null;
            if (predictions is not null)
            {
                predT = predictions[t] ?? new double[m];
                predictions[t] = predT;
            }

            for (int i = 0; i < m; i++)
            {
                double predicted = s.Mean[i] + state[i];
                if (predT is not null) predT[i] = predicted;
                innovation[i] = rowT[i] - predicted;
                double[] fi = f[i];
                for (int j = 0; j < m; j++) fi[j] = covariance[i, j];
            }

            if (!CholeskyInto(f, chol, m)) return null;
            double logDet = 0.0;
            for (int i = 0; i < m; i++) logDet += 2.0 * Math.Log(chol[i][i]);
            CholeskySolveInto(chol, innovation, cholZ, solved, m);
            logLikelihood -= 0.5 * (mLog2Pi + logDet + Dot(innovation, solved));

            // Filtered state and covariance: a + P Z' F^-1 v, P - P Z' F^-1 Z P (Z selects the first m states).
            for (int a = 0; a < k; a++)
            {
                double[] pza = pz[a];
                for (int i = 0; i < m; i++) pza[i] = covariance[a, i];
                CholeskySolveInto(chol, pza, cholZ, gain[a], m);
                filtered[a] = state[a] + Dot(gain[a], innovation);
            }

            for (int a = 0; a < k; a++)
            {
                double[] ga = gain[a];
                for (int b = 0; b < k; b++) filteredCovariance[a, b] = covariance[a, b] - Dot(ga, pz[b]);
            }

            MultiplyInto(s.Transition, filtered, nextState, k);
            (state, nextState) = (nextState, state);
            PropagateInto(s.Transition, filteredCovariance, s.StateNoise, tp, covariance, k);
        }

        if (predictions is not null)
        {
            for (int h = 0; h < steps; h++)
            {
                var row = new double[m];
                for (int i = 0; i < m; i++) row[i] = s.Mean[i] + state[i];
                predictions[rows.Length + h] = row;
                MultiplyInto(s.Transition, state, nextState, k);
                (state, nextState) = (nextState, state);
            }
        }

        return logLikelihood;
    }

    private static bool CholeskyInto(double[][] a, double[][] l, int m)
    {
        for (int i = 0; i < m; i++)
        {
            double[] li = l[i];
            double[] ai = a[i];
            for (int j = 0; j <= i; j++)
            {
                double[] lj = l[j];
                double sum = ai[j];
                for (int c = 0; c < j; c++) sum -= li[c] * lj[c];
                if (i == j)
                {
                    if (!(sum > 0.0)) return false;
                    li[i] = Math.Sqrt(sum);
                }
                else
                {
                    li[j] = sum / lj[j];
                }
            }
        }

        return true;
    }

    private static void CholeskySolveInto(double[][] l, double[] b, double[] z, double[] x, int m)
    {
        for (int i = 0; i < m; i++)
        {
            double[] li = l[i];
            double sum = b[i];
            for (int c = 0; c < i; c++) sum -= li[c] * z[c];
            z[i] = sum / li[i];
        }

        for (int i = m - 1; i >= 0; i--)
        {
            double sum = z[i];
            for (int c = i + 1; c < m; c++) sum -= l[c][i] * x[c];
            x[i] = sum / l[i][i];
        }
    }

    private static void MultiplyInto(double[,] matrix, double[] vector, double[] result, int k)
    {
        for (int a = 0; a < k; a++)
        {
            double sum = 0.0;
            for (int b = 0; b < k; b++) sum += matrix[a, b] * vector[b];
            result[a] = sum;
        }
    }

    private static void PropagateInto(double[,] t, double[,] p, double[,]? q, double[,] tp, double[,] result, int k)
    {
        Array.Clear(tp, 0, tp.Length);
        for (int a = 0; a < k; a++)
        {
            for (int c = 0; c < k; c++)
            {
                double l = t[a, c];
                if (l == 0.0) continue;
                for (int b = 0; b < k; b++) tp[a, b] += l * p[c, b];
            }
        }

        for (int a = 0; a < k; a++)
        {
            for (int b = 0; b < k; b++)
            {
                double sum = q is null ? 0.0 : q[a, b];
                for (int c = 0; c < k; c++) sum += tp[a, c] * t[b, c];
                result[a, b] = sum;
            }
        }
    }

    private static double[] Pack(Fit fit, int m, int p, int q)
    {
        var values = new List<double>(fit.Intercepts);
        for (int i = 0; i < m; i++) values.AddRange(fit.Ar[i].Take(m * p));
        for (int i = 0; i < m; i++) values.AddRange(fit.Ma[i].Take(m * q));
        double[][]? chol = Cholesky(Enumerable.Range(0, m).Select(i => Enumerable.Range(0, m).Select(j => fit.Covariance[i, j]).ToArray()).ToArray(), m);
        for (int i = 0; i < m; i++)
        {
            for (int j = 0; j <= i; j++)
            {
                double value = chol is null ? (i == j ? 1.0 : 0.0) : chol[i][j];
                values.Add(i == j ? Math.Log(Math.Max(value, 1e-8)) : value);
            }
        }

        return values.ToArray();
    }

    private static Fit Unpack(double[] u, int m, int p, int q)
    {
        int offset = 0;
        var intercepts = new double[m];
        Array.Copy(u, offset, intercepts, 0, m);
        offset += m;
        int mp = m * p;
        var ar = new double[m][];
        for (int i = 0; i < m; i++, offset += mp)
        {
            var row = new double[mp];
            Array.Copy(u, offset, row, 0, mp);
            ar[i] = row;
        }

        int mq = m * q;
        var ma = new double[m][];
        for (int i = 0; i < m; i++, offset += mq)
        {
            var row = new double[mq];
            Array.Copy(u, offset, row, 0, mq);
            ma[i] = row;
        }

        var fit = new Fit { Intercepts = intercepts, Ar = ar, Ma = ma };
        var lower = new double[m, m];
        for (int i = 0; i < m; i++)
        {
            for (int j = 0; j <= i; j++) lower[i, j] = i == j ? Math.Exp(u[offset++]) : u[offset++];
        }

        fit.Covariance = new double[m, m];
        for (int i = 0; i < m; i++)
        {
            for (int j = 0; j < m; j++)
            {
                double sum = 0.0;
                for (int l = 0; l <= Math.Min(i, j); l++) sum += lower[i, l] * lower[j, l];
                fit.Covariance[i, j] = sum;
            }
        }

        return fit;
    }

    private static double[,] Companion(double[][] coefficients, int m, int order, bool negate)
    {
        int k = m * order;
        var companion = new double[k, k];
        for (int lag = 0; lag < order; lag++)
        {
            for (int i = 0; i < m; i++)
            {
                for (int j = 0; j < m; j++) companion[i, lag * m + j] = (negate ? -1.0 : 1.0) * coefficients[i][lag * m + j];
            }
        }

        for (int i = m; i < k; i++) companion[i, i - m] = 1.0;
        return companion;
    }

    /// <summary>
    /// Whether the matrix's spectral radius is below one, by repeated squaring, A^N with N = 2^j, without a
    /// threshold on the size of its entries: the power is kept normalised and its log scale tracked.
    /// </summary>
    /// <remarks>
    /// Two bounds decide it. Stable when k max|A^N| &lt; 1, since rho^N &lt;= ||A^N||_2 &lt;= k max|A^N|. Unstable when
    /// |trace(A^N)| &gt; k, since |trace(A^N)| = |sum of lambda^N| &lt;= k rho^N. A power that is exactly zero is
    /// nilpotent at any scale. (Fixed cutoffs of 1e-12 and 1e12 on the power's entries rejected a nilpotent MA
    /// companion with entries of 1e7, invertible at every scale, because its first square had entries of 1e14.)
    /// </remarks>
    private static bool Stable(double[,] matrix, int k)
    {
        double logK = Math.Log(Math.Max(1, k));
        var power = (double[,])matrix.Clone();
        double logScale = 0.0; // A^N = power x exp(logScale)
        for (int iteration = 0; iteration < 64; iteration++)
        {
            double norm = 0.0;
            foreach (double value in power) norm = Math.Max(norm, Math.Abs(value));
            if (norm == 0.0) return true;
            if (!IsFinite(norm)) return false;
            if (Math.Log(norm) + logScale < -logK) return true;
            double trace = 0.0;
            for (int i = 0; i < k; i++) trace += power[i, i];
            if (trace != 0.0 && Math.Log(Math.Abs(trace)) + logScale > logK) return false;

            // A^(2N) = (power / norm)^2 x exp(2 (logScale + log norm)): the normalised square cannot overflow.
            var normalised = new double[k, k];
            for (int i = 0; i < k; i++)
            {
                for (int j = 0; j < k; j++) normalised[i, j] = power[i, j] / norm;
            }

            power = Product(normalised, normalised, k);
            logScale = 2.0 * (logScale + Math.Log(norm));
        }

        return false;
    }

    // The stationary covariance, P = T P T' + Q, by doubling: P = sum_j T^j Q T'^j. Null when T is not stable.
    private static double[,]? Lyapunov(double[,] transition, double[,] noise, int k)
    {
        var p = (double[,])noise.Clone();
        var power = (double[,])transition.Clone();
        for (int iteration = 0; iteration < 60; iteration++)
        {
            p = Add(p, Propagate(power, p, null, k), k);
            power = Product(power, power, k);
            double norm = 0.0;
            foreach (double value in power) norm = Math.Max(norm, Math.Abs(value));
            if (norm < 1e-14) return p;
            if (norm > 1e12 || double.IsNaN(norm)) return null;
        }

        return null;
    }

    private static double[,] Propagate(double[,] t, double[,] p, double[,]? q, int k)
    {
        var tp = Product(t, p, k);
        var result = new double[k, k];
        for (int a = 0; a < k; a++)
        {
            for (int b = 0; b < k; b++)
            {
                double sum = q is null ? 0.0 : q[a, b];
                for (int c = 0; c < k; c++) sum += tp[a, c] * t[b, c];
                result[a, b] = sum;
            }
        }

        return result;
    }

    private static double[,] Product(double[,] left, double[,] right, int k)
    {
        var result = new double[k, k];
        for (int a = 0; a < k; a++)
        {
            for (int c = 0; c < k; c++)
            {
                double l = left[a, c];
                if (l == 0.0) continue;
                for (int b = 0; b < k; b++) result[a, b] += l * right[c, b];
            }
        }

        return result;
    }

    private static double[,] Add(double[,] left, double[,] right, int k)
    {
        var result = new double[k, k];
        for (int a = 0; a < k; a++)
        {
            for (int b = 0; b < k; b++) result[a, b] = left[a, b] + right[a, b];
        }

        return result;
    }

    private static double[] Multiply(double[,] matrix, double[] vector, int k)
    {
        var result = new double[k];
        for (int a = 0; a < k; a++)
        {
            double sum = 0.0;
            for (int b = 0; b < k; b++) sum += matrix[a, b] * vector[b];
            result[a] = sum;
        }

        return result;
    }

    private static double[][]? Cholesky(double[][] a, int m)
    {
        var l = new double[m][];
        for (int i = 0; i < m; i++) l[i] = new double[m];
        for (int i = 0; i < m; i++)
        {
            for (int j = 0; j <= i; j++)
            {
                double sum = a[i][j];
                for (int c = 0; c < j; c++) sum -= l[i][c] * l[j][c];
                if (i == j)
                {
                    if (!(sum > 0.0)) return null;
                    l[i][i] = Math.Sqrt(sum);
                }
                else
                {
                    l[i][j] = sum / l[j][j];
                }
            }
        }

        return l;
    }

    private static double[] CholeskySolve(double[][] l, double[] b, int m)
    {
        var z = new double[m];
        for (int i = 0; i < m; i++)
        {
            double sum = b[i];
            for (int c = 0; c < i; c++) sum -= l[i][c] * z[c];
            z[i] = sum / l[i][i];
        }

        var x = new double[m];
        for (int i = m - 1; i >= 0; i--)
        {
            double sum = z[i];
            for (int c = i + 1; c < m; c++) sum -= l[c][i] * x[c];
            x[i] = sum / l[i][i];
        }

        return x;
    }

    private static double[]? Solve(double[][] a, double[] b)
    {
        int m = b.Length;
        var matrix = a.Select(row => (double[])row.Clone()).ToArray();
        var x = (double[])b.Clone();
        for (int col = 0; col < m; col++)
        {
            int pivot = col;
            for (int i = col + 1; i < m; i++)
            {
                if (Math.Abs(matrix[i][col]) > Math.Abs(matrix[pivot][col])) pivot = i;
            }

            if (Math.Abs(matrix[pivot][col]) < 1e-12) return null;
            (matrix[col], matrix[pivot]) = (matrix[pivot], matrix[col]);
            (x[col], x[pivot]) = (x[pivot], x[col]);
            for (int i = col + 1; i < m; i++)
            {
                double factor = matrix[i][col] / matrix[col][col];
                for (int j = col; j < m; j++) matrix[i][j] -= factor * matrix[col][j];
                x[i] -= factor * x[col];
            }
        }

        for (int i = m - 1; i >= 0; i--)
        {
            double sum = x[i];
            for (int j = i + 1; j < m; j++) sum -= matrix[i][j] * x[j];
            x[i] = sum / matrix[i][i];
        }

        return x;
    }

    private static double Dot(double[] x, double[] y)
    {
        double sum = 0.0;
        for (int i = 0; i < x.Length; i++) sum += x[i] * y[i];
        return sum;
    }

    private static bool IsFinite(double value) => !double.IsNaN(value) && !double.IsInfinity(value);
}
