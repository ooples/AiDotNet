using System;
using System.Collections.Generic;
using System.Linq;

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

    internal static Fit? Estimate(double[][] rows, int p, int q, IEnumerable<Fit> starts, int maxIterations, double tolerance)
    {
        int n = rows.Length;
        if (n == 0) return null;
        int m = rows[0].Length;
        Fit? best = null;
        foreach (var start in starts)
        {
            double[] x0 = Pack(start, m, p, q);
            double f0 = Negative(x0, rows, m, p, q);
            if (!IsFinite(f0)) continue;
            var (x, value) = ArimaMaximumLikelihood.Minimize(u => Negative(u, rows, m, p, q), x0, f0, maxIterations, tolerance);
            if (!IsFinite(value) || (best is not null && -value <= best.LogLikelihood)) continue;
            best = Unpack(x, m, p, q);
            best.LogLikelihood = -value;
        }

        return best;
    }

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
        double? logLikelihood = Filter(system, rows, predictions, steps);
        return logLikelihood is null ? null : predictions;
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

    private static double Negative(double[] u, double[][] rows, int m, int p, int q)
    {
        var system = BuildSystem(Unpack(u, m, p, q), m, p, q);
        if (system is null) return double.PositiveInfinity;
        double? logLikelihood = Filter(system, rows, null, 0);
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
    // not positive definite.
    private static double? Filter(StateSystem s, double[][] rows, double[][]? predictions, int steps)
    {
        int m = s.M, k = s.K;
        var state = new double[k];
        var covariance = (double[,])s.Initial.Clone();
        double logLikelihood = 0.0;
        var innovation = new double[m];
        var f = new double[m][];
        for (int i = 0; i < m; i++) f[i] = new double[m];
        for (int t = 0; t < rows.Length; t++)
        {
            for (int i = 0; i < m; i++)
            {
                double predicted = s.Mean[i] + state[i];
                if (predictions is not null) predictions[t] = predictions[t] ?? new double[m];
                if (predictions is not null) predictions[t][i] = predicted;
                innovation[i] = rows[t][i] - predicted;
                for (int j = 0; j < m; j++) f[i][j] = covariance[i, j];
            }

            double[][]? chol = Cholesky(f, m);
            if (chol is null) return null;
            double logDet = 0.0;
            for (int i = 0; i < m; i++) logDet += 2.0 * Math.Log(chol[i][i]);
            double[] solved = CholeskySolve(chol, innovation, m);
            logLikelihood -= 0.5 * (m * Math.Log(2.0 * Math.PI) + logDet + Dot(innovation, solved));

            // Filtered state and covariance: a + P Z' F^-1 v, P - P Z' F^-1 Z P (Z selects the first m states).
            var pz = new double[k][];
            for (int a = 0; a < k; a++)
            {
                pz[a] = new double[m];
                for (int i = 0; i < m; i++) pz[a][i] = covariance[a, i];
            }

            var gain = new double[k][];
            for (int a = 0; a < k; a++) gain[a] = CholeskySolve(chol, pz[a], m);
            var filtered = new double[k];
            for (int a = 0; a < k; a++) filtered[a] = state[a] + Dot(gain[a], innovation);
            var filteredCovariance = new double[k, k];
            for (int a = 0; a < k; a++)
            {
                for (int b = 0; b < k; b++) filteredCovariance[a, b] = covariance[a, b] - Dot(gain[a], pz[b]);
            }

            state = Multiply(s.Transition, filtered, k);
            covariance = Propagate(s.Transition, filteredCovariance, s.StateNoise, k);
        }

        if (predictions is not null)
        {
            for (int h = 0; h < steps; h++)
            {
                var row = new double[m];
                for (int i = 0; i < m; i++) row[i] = s.Mean[i] + state[i];
                predictions[rows.Length + h] = row;
                state = Multiply(s.Transition, state, k);
            }
        }

        return logLikelihood;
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
        var fit = new Fit { Intercepts = u.Take(m).ToArray() };
        offset += m;
        fit.Ar = new double[m][];
        for (int i = 0; i < m; i++, offset += m * p) fit.Ar[i] = u.Skip(offset).Take(m * p).ToArray();
        fit.Ma = new double[m][];
        for (int i = 0; i < m; i++, offset += m * q) fit.Ma[i] = u.Skip(offset).Take(m * q).ToArray();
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

    // A matrix is stable when its powers vanish: square it until its norm is tiny or, for an unstable one, large.
    private static bool Stable(double[,] matrix, int k)
    {
        var power = (double[,])matrix.Clone();
        for (int iteration = 0; iteration < 60; iteration++)
        {
            double norm = 0.0;
            foreach (double value in power) norm = Math.Max(norm, Math.Abs(value));
            if (norm < 1e-12) return true;
            if (norm > 1e12 || double.IsNaN(norm)) return false;
            power = Product(power, power, k);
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
