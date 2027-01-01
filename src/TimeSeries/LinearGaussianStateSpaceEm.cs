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
    /// <remarks>
    /// Only matrices whose smoothing pass succeeded are returned, always together with that pass's likelihood and
    /// states: when an M-step produces matrices the filter cannot use (for example H = 0 and R = 0 from an all-zero
    /// observation column), EM stops at the last matrices that did smooth.
    /// </remarks>
    /// <exception cref="InvalidOperationException">The filter cannot run with the starting matrices.</exception>
    internal static Fit Estimate(double[][] y, double[] mean0, double[,] a, double[,] h, double[,] q, double[,] r, int maxIterations, double tolerance, Action<int>? onPassCompleted = null)
    {
        Fit? fit = null;
        double[,] currentA = a, currentH = h, currentQ = q, currentR = r;
        int passes = Math.Max(1, maxIterations);

        // Pass i smooths the matrices after i M-steps; the last pass only smooths, so the states, likelihood and
        // matrices returned always belong together.
        for (int iteration = 0; iteration <= passes; iteration++)
        {
            if (fit is not null && AiDotNet.Helpers.BuildCancellation.Token.IsCancellationRequested) break;
            AiDotNet.Helpers.BuildCancellation.ThrowIfRequested();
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
                Iterations = iteration,
            };
            onPassCompleted?.Invoke(iteration);
            if (iteration == passes || AiDotNet.Helpers.BuildCancellation.Token.IsCancellationRequested) break;
            if (iteration > 0 && Math.Abs(pass.LogLikelihood - previous) <= tolerance * (Math.Abs(previous) + 1.0)) break;
            var next = MStep(y, currentA, pass);
            if (next is null) break;
            (currentA, currentH, currentQ, currentR) = next.Value;
        }

        return fit ?? throw new InvalidOperationException(
            "The Kalman filter cannot run with the starting state-space matrices: an innovation covariance is not positive definite.");
    }

    /// <summary>
    /// The smoothed state at every observation for fixed matrices, or null when an innovation covariance is not positive
    /// definite.
    /// </summary>
    internal static double[][]? SmoothStates(double[][] y, double[] mean0, double[,] a, double[,] h, double[,] q, double[,] r) =>
        Smooth(y, mean0, a, h, q, r)?.States.Skip(1).ToArray();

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

        // Preallocate per-step scratch buffers to avoid ~25 heap allocations per time step.
        var tmpKK1 = new double[k, k];
        var tmpKK2 = new double[k, k];
        var pht = new double[k, m];
        var f = new double[m, m];
        var fInverse = new double[m, m];
        var cholL = new double[m, m];
        var cholLInv = new double[m, m];
        var gain = new double[k, m];
        var predicted = new double[m];
        var innovation = new double[m];
        var fInvInnov = new double[m];
        var update = new double[k];
        double mLog2Pi = m * Math.Log(2.0 * Math.PI);

        for (int t = 1; t <= n; t++)
        {
            var xpt = new double[k];
            MultiplyInto(a, xf[t - 1], xpt);
            xp[t] = xpt;

            var ppt = new double[k, k];
            MultiplyInto(a, pf[t - 1], tmpKK1);
            MultiplyInto(tmpKK1, at, ppt);
            AddInPlace(ppt, q);
            SymmetricInPlace(ppt);
            pp[t] = ppt;

            MultiplyInto(h, xpt, predicted);
            double[] yt = y[t - 1];
            for (int i = 0; i < m; i++) innovation[i] = yt[i] - predicted[i];

            MultiplyInto(ppt, ht, pht);
            MultiplyInto(h, pht, f);
            AddInPlace(f, r);
            SymmetricInPlace(f);

            if (!PositiveDefiniteInverseInto(f, cholL, cholLInv, fInverse, out double logDeterminant)) return null;

            MultiplyInto(pht, fInverse, gain);
            MultiplyInto(gain, innovation, update);
            var xft = new double[k];
            for (int i = 0; i < k; i++) xft[i] = xpt[i] + update[i];
            xf[t] = xft;

            var pft = new double[k, k];
            MultiplyTransposeBInto(gain, pht, tmpKK1);
            SubtractInto(ppt, tmpKK1, pft);
            SymmetricInPlace(pft);
            pf[t] = pft;

            MultiplyInto(fInverse, innovation, fInvInnov);
            double distance = Dot(innovation, fInvInnov);
            logLikelihood -= 0.5 * (mLog2Pi + logDeterminant + distance);
        }

        var xs = new double[n + 1][];
        var ps = new double[n + 1][,];
        var lagged = new double[n + 1][,];
        xs[n] = xf[n];
        ps[n] = pf[n];

        var ppInvWork = new double[k, k];
        var ppInverse = new double[k, k];
        var jMat = new double[k, k];
        var diff = new double[k];
        var corr = new double[k];

        for (int t = n - 1; t >= 0; t--)
        {
            if (!InverseInto(pp[t + 1], ppInvWork, ppInverse, out _)) return null;
            MultiplyInto(pf[t], at, tmpKK1);
            MultiplyInto(tmpKK1, ppInverse, jMat);

            double[] xsNext = xs[t + 1];
            double[] xpNext = xp[t + 1];
            for (int i = 0; i < k; i++) diff[i] = xsNext[i] - xpNext[i];
            MultiplyInto(jMat, diff, corr);
            var xst = new double[k];
            double[] xft = xf[t];
            for (int i = 0; i < k; i++) xst[i] = xft[i] + corr[i];
            xs[t] = xst;

            SubtractInto(ps[t + 1], pp[t + 1], tmpKK1);
            MultiplyInto(jMat, tmpKK1, tmpKK2);
            var pst = new double[k, k];
            MultiplyTransposeBInto(tmpKK2, jMat, pst);
            AddInPlace(pst, pf[t]);
            SymmetricInPlace(pst);
            ps[t] = pst;

            var laggedNext = new double[k, k];
            MultiplyTransposeBInto(ps[t + 1], jMat, laggedNext);
            lagged[t + 1] = laggedNext;
        }

        return new Pass { LogLikelihood = logLikelihood, States = xs, Covariances = ps, Lagged = lagged };
    }

    private static void MultiplyInto(double[,] x, double[,] y, double[,] result)
    {
        int rows = x.GetLength(0), inner = x.GetLength(1), columns = y.GetLength(1);
        Array.Clear(result, 0, result.Length);
        for (int i = 0; i < rows; i++)
        {
            for (int l = 0; l < inner; l++)
            {
                double value = x[i, l];
                if (value == 0.0) continue;
                for (int j = 0; j < columns; j++) result[i, j] += value * y[l, j];
            }
        }
    }

    private static void MultiplyTransposeBInto(double[,] x, double[,] y, double[,] result)
    {
        int rows = x.GetLength(0), inner = x.GetLength(1), columns = y.GetLength(0);
        for (int i = 0; i < rows; i++)
        {
            for (int j = 0; j < columns; j++)
            {
                double sum = 0.0;
                for (int l = 0; l < inner; l++) sum += x[i, l] * y[j, l];
                result[i, j] = sum;
            }
        }
    }

    private static void MultiplyInto(double[,] x, double[] v, double[] result)
    {
        int rows = x.GetLength(0), columns = x.GetLength(1);
        for (int i = 0; i < rows; i++)
        {
            double sum = 0.0;
            for (int j = 0; j < columns; j++) sum += x[i, j] * v[j];
            result[i] = sum;
        }
    }

    private static void AddInPlace(double[,] target, double[,] addend)
    {
        int rows = target.GetLength(0), columns = target.GetLength(1);
        for (int i = 0; i < rows; i++)
        {
            for (int j = 0; j < columns; j++) target[i, j] += addend[i, j];
        }
    }

    private static void SubtractInto(double[,] x, double[,] y, double[,] result)
    {
        int rows = x.GetLength(0), columns = x.GetLength(1);
        for (int i = 0; i < rows; i++)
        {
            for (int j = 0; j < columns; j++) result[i, j] = x[i, j] - y[i, j];
        }
    }

    private static void SymmetricInPlace(double[,] x)
    {
        int k = x.GetLength(0);
        for (int i = 0; i < k; i++)
        {
            for (int j = i + 1; j < k; j++)
            {
                double avg = 0.5 * (x[i, j] + x[j, i]);
                x[i, j] = avg;
                x[j, i] = avg;
            }
        }
    }

    private static bool PositiveDefiniteInverseInto(double[,] f, double[,] l, double[,] lInverse, double[,] inverse, out double logDeterminant)
    {
        int k = f.GetLength(0);
        logDeterminant = 0.0;
        Array.Clear(l, 0, l.Length);
        for (int j = 0; j < k; j++)
        {
            double diagonal = f[j, j];
            for (int c = 0; c < j; c++) diagonal -= l[j, c] * l[j, c];
            if (!(diagonal > 0.0) || double.IsInfinity(diagonal)) return false;
            double pivot = Math.Sqrt(diagonal);
            l[j, j] = pivot;
            logDeterminant += 2.0 * Math.Log(pivot);
            double invPivot = 1.0 / pivot;
            for (int i = j + 1; i < k; i++)
            {
                double value = f[i, j];
                for (int c = 0; c < j; c++) value -= l[i, c] * l[j, c];
                l[i, j] = value * invPivot;
            }
        }

        Array.Clear(lInverse, 0, lInverse.Length);
        for (int column = 0; column < k; column++)
        {
            for (int i = column; i < k; i++)
            {
                double value = i == column ? 1.0 : 0.0;
                for (int c = column; c < i; c++) value -= l[i, c] * lInverse[c, column];
                lInverse[i, column] = value / l[i, i];
            }
        }

        for (int i = 0; i < k; i++)
        {
            for (int j = 0; j <= i; j++)
            {
                double value = 0.0;
                for (int c = i; c < k; c++) value += lInverse[c, i] * lInverse[c, j];
                if (double.IsNaN(value) || double.IsInfinity(value)) return false;
                inverse[i, j] = value;
                inverse[j, i] = value;
            }
        }

        return !(double.IsNaN(logDeterminant) || double.IsInfinity(logDeterminant));
    }

    private static bool InverseInto(double[,] x, double[,] work, double[,] inverse, out double determinant)
    {
        int k = x.GetLength(0);
        Array.Copy(x, work, x.Length);
        Array.Clear(inverse, 0, inverse.Length);
        for (int i = 0; i < k; i++) inverse[i, i] = 1.0;
        determinant = 1.0;
        for (int c = 0; c < k; c++)
        {
            int pivot = c;
            for (int i = c + 1; i < k; i++)
            {
                if (Math.Abs(work[i, c]) > Math.Abs(work[pivot, c])) pivot = i;
            }

            double value = work[pivot, c];
            if (value == 0.0 || double.IsNaN(value) || double.IsInfinity(value)) return false;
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
            double invValue = 1.0 / value;
            for (int j = 0; j < k; j++)
            {
                work[c, j] *= invValue;
                inverse[c, j] *= invValue;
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

        return true;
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
