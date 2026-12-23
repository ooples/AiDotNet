using System;
using System.Collections.Generic;
using System.Linq;

namespace AiDotNet.TimeSeries;

/// <summary>
/// Maximum likelihood for the linear Gaussian state-space model x_t = A x_{t-1} + w_t, y_t = H x_t + v_t,
/// w_t ~ N(0, Q), v_t ~ N(0, R), with the state before the first observation known in distribution,
/// x_0 ~ N(mu_0, I), by the EM algorithm of Shumway and Stoffer (1982) (Durbin and Koopman, 2012, section 7.3.4).
/// </summary>
/// <remarks>
/// The E-step is the Kalman filter and the Rauch-Tung-Striebel smoother over x_0, ..., x_n with the lag-one
/// covariances Cov(x_t, x_{t-1} | y) = P_{t|n} J_{t-1}' (de Jong, 1988); the M-step is the closed-form maximiser of
/// the expected complete-data log-likelihood. Each pass raises the likelihood, and a fixed point is a stationary
/// point of it: the maximum likelihood estimate.
/// </remarks>
internal static class LinearGaussianStateSpaceEm
{
    internal sealed class Fit
    {
        internal double[,] A { get; set; } = new double[0, 0];
        internal double[,] H { get; set; } = new double[0, 0];
        internal double[,] Q { get; set; } = new double[0, 0];
        internal double[,] R { get; set; } = new double[0, 0];
        internal double LogLikelihood { get; set; } = double.NaN;
        internal double[][] Smoothed { get; set; } = Array.Empty<double[]>();

        /// <summary>The state at every time as predicted from the observations before it.</summary>
        internal double[][] Predicted { get; set; } = Array.Empty<double[]>();
        internal int Iterations { get; set; }
    }

    /// <summary>
    /// Runs EM from the given matrices until a pass raises the log-likelihood by no more than
    /// <paramref name="tolerance"/> x (|log-likelihood| + 1), or the passes run out. The smoothed states returned
    /// (one per observation) are those of the final parameters.
    /// </summary>
    /// <remarks>
    /// Only matrices whose smoothing pass succeeded are returned, always together with that pass's likelihood and
    /// states: when an M-step produces matrices the filter cannot use (for example H = 0 and R = 0 from an all-zero
    /// observation column), EM stops at the last matrices that did smooth.
    /// </remarks>
    /// <exception cref="InvalidOperationException">The filter cannot run with the starting matrices.</exception>
    internal static Fit Estimate(double[][] y, double[] mean0, double[,] a, double[,] h, double[,] q, double[,] r, int maxIterations, double tolerance)
    {
        Fit? fit = null;
        double[,] currentA = a, currentH = h, currentQ = q, currentR = r;
        int passes = Math.Max(1, maxIterations);

        // Pass i smooths the matrices after i M-steps; the last pass only smooths, so the states, likelihood and
        // matrices returned always belong together.
        for (int iteration = 0; iteration <= passes; iteration++)
        {
            var pass = Smooth(y, mean0, currentA, currentH, currentQ, currentR);
            if (pass is null) break;
            double previous = fit?.LogLikelihood ?? double.NaN;
            fit = new Fit
            {
                A = currentA,
                H = currentH,
                Q = currentQ,
                R = currentR,
                LogLikelihood = pass.LogLikelihood,
                Smoothed = pass.States.Skip(1).ToArray(),
                Predicted = pass.Predicted.Skip(1).ToArray(),
                Iterations = iteration,
            };
            if (iteration == passes) break;
            if (iteration > 0 && Math.Abs(pass.LogLikelihood - previous) <= tolerance * (Math.Abs(previous) + 1.0)) break;
            var next = MStep(y, currentA, pass);
            if (next is null) break;
            (currentA, currentH, currentQ, currentR) = next.Value;
        }

        return fit ?? throw new InvalidOperationException(
            "The Kalman filter cannot run with the starting state-space matrices: an innovation covariance is not positive definite.");
    }

    /// <summary>
    /// The smoothed state at every observation and the state predicted from the observations before it, for fixed
    /// matrices, or null when an innovation covariance is not positive definite.
    /// </summary>
    internal static (double[][] Smoothed, double[][] Predicted)? StatesFor(
        double[][] y, double[] mean0, double[,] a, double[,] h, double[,] q, double[,] r) =>
        Smooth(y, mean0, a, h, q, r) is { } pass ? (pass.States.Skip(1).ToArray(), pass.Predicted.Skip(1).ToArray()) : null;

    private sealed class Pass
    {
        internal double LogLikelihood { get; set; }
        internal double[][] States { get; set; } = Array.Empty<double[]>();      // x_{t|n}, t = 0..n
        internal double[][,] Covariances { get; set; } = Array.Empty<double[,]>(); // P_{t|n}, t = 0..n
        internal double[][,] Lagged { get; set; } = Array.Empty<double[,]>();      // Cov(x_t, x_{t-1} | y), t = 1..n (index t)
        internal double[][] Predicted { get; set; } = Array.Empty<double[]>();   // x_{t|t-1}, t = 1..n (index t)
    }

    private static Pass? Smooth(double[][] y, double[] mean0, double[,] a, double[,] h, double[,] q, double[,] r)
    {
        int n = y.Length, k = mean0.Length, m = h.GetLength(0);
        var xf = new double[n + 1][];
        var pf = new double[n + 1][,];
        var xp = new double[n + 1][];
        var pp = new double[n + 1][,];
        xf[0] = (double[])mean0.Clone();
        pf[0] = Identity(k);
        double logLikelihood = 0.0;
        var at = Transpose(a);
        var ht = Transpose(h);
        for (int t = 1; t <= n; t++)
        {
            xp[t] = Multiply(a, xf[t - 1]);
            pp[t] = Symmetric(Add(Multiply(Multiply(a, pf[t - 1]), at), q));
            var predicted = Multiply(h, xp[t]);
            var innovation = new double[m];
            for (int i = 0; i < m; i++) innovation[i] = y[t - 1][i] - predicted[i];
            var pht = Multiply(pp[t], ht);
            var f = Symmetric(Add(Multiply(h, pht), r));
            var fInverse = PositiveDefiniteInverse(f, out double logDeterminant);
            if (fInverse is null) return null;
            var gain = Multiply(pht, fInverse);
            var update = Multiply(gain, innovation);
            xf[t] = new double[k];
            for (int i = 0; i < k; i++) xf[t][i] = xp[t][i] + update[i];
            pf[t] = Symmetric(Subtract(pp[t], Multiply(gain, Transpose(pht))));
            double distance = Dot(innovation, Multiply(fInverse, innovation));
            logLikelihood -= 0.5 * ((m * Math.Log(2.0 * Math.PI)) + logDeterminant + distance);
        }

        var xs = new double[n + 1][];
        var ps = new double[n + 1][,];
        var lagged = new double[n + 1][,];
        xs[n] = xf[n];
        ps[n] = pf[n];
        for (int t = n - 1; t >= 0; t--)
        {
            var ppInverse = Inverse(pp[t + 1], out _);
            if (ppInverse is null) return null;
            var j = Multiply(Multiply(pf[t], at), ppInverse);
            var difference = new double[k];
            for (int i = 0; i < k; i++) difference[i] = xs[t + 1][i] - xp[t + 1][i];
            var correction = Multiply(j, difference);
            xs[t] = new double[k];
            for (int i = 0; i < k; i++) xs[t][i] = xf[t][i] + correction[i];
            ps[t] = Symmetric(Add(pf[t], Multiply(Multiply(j, Subtract(ps[t + 1], pp[t + 1])), Transpose(j))));
            lagged[t + 1] = Multiply(ps[t + 1], Transpose(j));
        }

        return new Pass { LogLikelihood = logLikelihood, States = xs, Covariances = ps, Lagged = lagged, Predicted = xp };
    }

    private static (double[,], double[,], double[,], double[,])? MStep(double[][] y, double[,] a, Pass pass)
    {
        int n = y.Length, k = pass.States[0].Length, m = y[0].Length;
        var s11 = new double[k, k];
        var s10 = new double[k, k];
        var s00 = new double[k, k];
        var syx = new double[m, k];
        var syy = new double[m, m];
        for (int t = 1; t <= n; t++)
        {
            double[] x = pass.States[t], xPrevious = pass.States[t - 1];
            for (int i = 0; i < k; i++)
            {
                for (int j = 0; j < k; j++)
                {
                    s11[i, j] += (x[i] * x[j]) + pass.Covariances[t][i, j];
                    s10[i, j] += (x[i] * xPrevious[j]) + pass.Lagged[t][i, j];
                    s00[i, j] += (xPrevious[i] * xPrevious[j]) + pass.Covariances[t - 1][i, j];
                }
            }

            for (int i = 0; i < m; i++)
            {
                for (int j = 0; j < k; j++) syx[i, j] += y[t - 1][i] * x[j];
                for (int j = 0; j < m; j++) syy[i, j] += y[t - 1][i] * y[t - 1][j];
            }
        }

        var s00Inverse = Inverse(s00, out _);
        var s11Inverse = Inverse(s11, out _);
        if (s00Inverse is null || s11Inverse is null) return null;
        var nextA = Multiply(s10, s00Inverse);
        var nextQ = Symmetric(Scale(Subtract(s11, Multiply(nextA, Transpose(s10))), 1.0 / n));
        var nextH = Multiply(syx, s11Inverse);
        var nextR = Symmetric(Scale(Subtract(syy, Multiply(nextH, Transpose(syx))), 1.0 / n));
        return (nextA, nextH, nextQ, nextR);
    }

    private static double[,] Identity(int k)
    {
        var m = new double[k, k];
        for (int i = 0; i < k; i++) m[i, i] = 1.0;
        return m;
    }

    private static double[,] Transpose(double[,] x)
    {
        int rows = x.GetLength(0), columns = x.GetLength(1);
        var result = new double[columns, rows];
        for (int i = 0; i < rows; i++)
        {
            for (int j = 0; j < columns; j++) result[j, i] = x[i, j];
        }

        return result;
    }

    private static double[,] Multiply(double[,] x, double[,] y)
    {
        int rows = x.GetLength(0), inner = x.GetLength(1), columns = y.GetLength(1);
        var result = new double[rows, columns];
        for (int i = 0; i < rows; i++)
        {
            for (int l = 0; l < inner; l++)
            {
                double value = x[i, l];
                for (int j = 0; j < columns; j++) result[i, j] += value * y[l, j];
            }
        }

        return result;
    }

    private static double[] Multiply(double[,] x, double[] v)
    {
        int rows = x.GetLength(0), columns = x.GetLength(1);
        var result = new double[rows];
        for (int i = 0; i < rows; i++)
        {
            for (int j = 0; j < columns; j++) result[i] += x[i, j] * v[j];
        }

        return result;
    }

    private static double[,] Add(double[,] x, double[,] y) => Combine(x, y, 1.0);

    private static double[,] Subtract(double[,] x, double[,] y) => Combine(x, y, -1.0);

    private static double[,] Combine(double[,] x, double[,] y, double sign)
    {
        int rows = x.GetLength(0), columns = x.GetLength(1);
        var result = new double[rows, columns];
        for (int i = 0; i < rows; i++)
        {
            for (int j = 0; j < columns; j++) result[i, j] = x[i, j] + (sign * y[i, j]);
        }

        return result;
    }

    private static double[,] Scale(double[,] x, double factor)
    {
        int rows = x.GetLength(0), columns = x.GetLength(1);
        var result = new double[rows, columns];
        for (int i = 0; i < rows; i++)
        {
            for (int j = 0; j < columns; j++) result[i, j] = x[i, j] * factor;
        }

        return result;
    }

    private static double[,] Symmetric(double[,] x)
    {
        int k = x.GetLength(0);
        var result = new double[k, k];
        for (int i = 0; i < k; i++)
        {
            for (int j = 0; j < k; j++) result[i, j] = 0.5 * (x[i, j] + x[j, i]);
        }

        return result;
    }

    private static double Dot(double[] x, double[] y)
    {
        double total = 0.0;
        for (int i = 0; i < x.Length; i++) total += x[i] * y[i];
        return total;
    }

    /// <summary>
    /// Inverse of a symmetric positive-definite matrix through its Cholesky factor L (F = L L'), with
    /// log det F = 2 sum log L_ii. Null when the matrix is not positive definite or the result is not finite.
    /// </summary>
    /// <remarks>
    /// The log determinant is summed from the factor's diagonal rather than taken of a product of pivots, so a
    /// valid covariance at a tiny scale (diag(1e-170, 1e-170), whose determinant underflows) keeps a finite
    /// likelihood.
    /// </remarks>
    internal static double[,]? PositiveDefiniteInverse(double[,] f, out double logDeterminant)
    {
        int k = f.GetLength(0);
        logDeterminant = 0.0;
        var l = new double[k, k];
        for (int j = 0; j < k; j++)
        {
            double diagonal = f[j, j];
            for (int c = 0; c < j; c++) diagonal -= l[j, c] * l[j, c];
            if (!(diagonal > 0.0) || double.IsInfinity(diagonal)) return null;
            double pivot = Math.Sqrt(diagonal);
            l[j, j] = pivot;
            logDeterminant += 2.0 * Math.Log(pivot);
            for (int i = j + 1; i < k; i++)
            {
                double value = f[i, j];
                for (int c = 0; c < j; c++) value -= l[i, c] * l[j, c];
                l[i, j] = value / pivot;
            }
        }

        // L^{-1} by forward substitution, then F^{-1} = L^{-T} L^{-1}.
        var lInverse = new double[k, k];
        for (int column = 0; column < k; column++)
        {
            for (int i = column; i < k; i++)
            {
                double value = i == column ? 1.0 : 0.0;
                for (int c = column; c < i; c++) value -= l[i, c] * lInverse[c, column];
                lInverse[i, column] = value / l[i, i];
            }
        }

        var inverse = new double[k, k];
        for (int i = 0; i < k; i++)
        {
            for (int j = 0; j <= i; j++)
            {
                double value = 0.0;
                for (int c = i; c < k; c++) value += lInverse[c, i] * lInverse[c, j];
                if (double.IsNaN(value) || double.IsInfinity(value)) return null;
                inverse[i, j] = value;
                inverse[j, i] = value;
            }
        }

        return double.IsNaN(logDeterminant) || double.IsInfinity(logDeterminant) ? null : inverse;
    }

    // Gauss-Jordan inverse with partial pivoting, and the determinant. Null when singular.
    private static double[,]? Inverse(double[,] x, out double determinant)
    {
        int k = x.GetLength(0);
        var work = (double[,])x.Clone();
        var inverse = Identity(k);
        determinant = 1.0;
        for (int c = 0; c < k; c++)
        {
            int pivot = c;
            for (int i = c + 1; i < k; i++)
            {
                if (Math.Abs(work[i, c]) > Math.Abs(work[pivot, c])) pivot = i;
            }

            double value = work[pivot, c];
            if (value == 0.0 || double.IsNaN(value) || double.IsInfinity(value)) return null;
            if (pivot != c)
            {
                determinant = -determinant;
                for (int j = 0; j < k; j++)
                {
                    (work[c, j], work[pivot, j]) = (work[pivot, j], work[c, j]);
                    (inverse[c, j], inverse[pivot, j]) = (inverse[pivot, j], inverse[c, j]);
                }
            }

            determinant *= value;
            for (int j = 0; j < k; j++)
            {
                work[c, j] /= value;
                inverse[c, j] /= value;
            }

            for (int i = 0; i < k; i++)
            {
                if (i == c) continue;
                double factor = work[i, c];
                if (factor == 0.0) continue;
                for (int j = 0; j < k; j++)
                {
                    work[i, j] -= factor * work[c, j];
                    inverse[i, j] -= factor * inverse[c, j];
                }
            }
        }

        return inverse;
    }
}
