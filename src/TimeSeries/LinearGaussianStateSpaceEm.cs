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
        internal int Iterations { get; set; }
    }

    /// <summary>
    /// Runs EM from the given matrices until a pass raises the log-likelihood by no more than
    /// <paramref name="tolerance"/> x (|log-likelihood| + 1), or the passes run out. The smoothed states returned
    /// (one per observation) are those of the final parameters.
    /// </summary>
    internal static Fit Estimate(double[][] y, double[] mean0, double[,] a, double[,] h, double[,] q, double[,] r, int maxIterations, double tolerance)
    {
        var fit = new Fit { A = a, H = h, Q = q, R = r };
        double previous = double.NaN;
        for (int iteration = 0; iteration < Math.Max(1, maxIterations); iteration++)
        {
            var pass = Smooth(y, mean0, fit.A, fit.H, fit.Q, fit.R);
            if (pass is null) break;
            fit.LogLikelihood = pass.LogLikelihood;
            fit.Smoothed = pass.States.Skip(1).ToArray();
            fit.Iterations = iteration;
            if (iteration > 0 && Math.Abs(pass.LogLikelihood - previous) <= tolerance * (Math.Abs(previous) + 1.0)) break;
            previous = pass.LogLikelihood;
            var next = MStep(y, fit.A, pass);
            if (next is null) break;
            (fit.A, fit.H, fit.Q, fit.R) = next.Value;
        }

        // The states of the parameters returned.
        var last = Smooth(y, mean0, fit.A, fit.H, fit.Q, fit.R);
        if (last is not null)
        {
            fit.LogLikelihood = last.LogLikelihood;
            fit.Smoothed = last.States.Skip(1).ToArray();
        }

        return fit;
    }

    private sealed class Pass
    {
        internal double LogLikelihood { get; set; }
        internal double[][] States { get; set; } = Array.Empty<double[]>();      // x_{t|n}, t = 0..n
        internal double[][,] Covariances { get; set; } = Array.Empty<double[,]>(); // P_{t|n}, t = 0..n
        internal double[][,] Lagged { get; set; } = Array.Empty<double[,]>();      // Cov(x_t, x_{t-1} | y), t = 1..n (index t)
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
            var fInverse = Inverse(f, out double determinant);
            if (fInverse is null || !(determinant > 0.0)) return null;
            var gain = Multiply(pht, fInverse);
            var update = Multiply(gain, innovation);
            xf[t] = new double[k];
            for (int i = 0; i < k; i++) xf[t][i] = xp[t][i] + update[i];
            pf[t] = Symmetric(Subtract(pp[t], Multiply(gain, Transpose(pht))));
            double distance = Dot(innovation, Multiply(fInverse, innovation));
            logLikelihood -= 0.5 * ((m * Math.Log(2.0 * Math.PI)) + Math.Log(determinant) + distance);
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

        return new Pass { LogLikelihood = logLikelihood, States = xs, Covariances = ps, Lagged = lagged };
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
