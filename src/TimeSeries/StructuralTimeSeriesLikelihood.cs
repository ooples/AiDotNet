using System;
using System.Collections.Generic;
using System.Linq;

namespace AiDotNet.TimeSeries;

/// <summary>
/// Harvey's basic structural model as statsmodels' <c>UnobservedComponents(level='local linear trend',
/// seasonal=s, cycle=..., stochastic_cycle=True)</c> writes it, and its exact Gaussian likelihood:
/// y_t = mu_t + gamma_t + c_t + e_t, mu_{t+1} = mu_t + beta_t + eta_t, beta_{t+1} = beta_t + zeta_t,
/// gamma_{t+1} = -(gamma_t + ... + gamma_{t-s+2}) + omega_t, and an undamped stochastic cycle c_t of frequency
/// lambda with both of its states disturbed by the cycle variance.
/// </summary>
/// <remarks>
/// <para>
/// The parameters are, in order, the variances of the irregular, the level, the trend (slope), the seasonal (when
/// the period is at least 2) and the cycle (when there is one), then the cycle's frequency: statsmodels' order.
/// </para>
/// <para>
/// Every state starts diffuse and the likelihood is the exact diffuse one of Koopman (1997) (Durbin and Koopman,
/// 2012, section 5.2): the observations that only locate the diffuse states contribute nothing, as statsmodels
/// computes it with <c>initialization='diffuse'</c>. statsmodels' own default is an approximate diffuse start
/// (variance 1e6, the first k_states observations burned), whose forecasts at the same variances differ from the
/// exact ones by rounding of the large starting variance (1.6e-5 standard deviations on the airline series).
/// </para>
/// </remarks>
internal static class StructuralTimeSeriesLikelihood
{
    internal sealed class Structure
    {
        internal Structure(int period, bool cycle, double minFrequency, double maxFrequency)
        {
            Period = period >= 2 ? period : 0;
            Cycle = cycle;
            MinFrequency = Math.Min(minFrequency, maxFrequency);
            MaxFrequency = Math.Max(minFrequency, maxFrequency);
        }

        internal int Period { get; }

        internal bool Cycle { get; }

        internal double MinFrequency { get; }

        internal double MaxFrequency { get; }

        internal int SeasonalStates => Period >= 2 ? Period - 1 : 0;

        internal int CycleStart => 2 + SeasonalStates;

        internal int StateCount => CycleStart + (Cycle ? 2 : 0);

        internal int ParameterCount => 3 + (Period >= 2 ? 1 : 0) + (Cycle ? 2 : 0);

        internal int SeasonalVarianceIndex => Period >= 2 ? 3 : -1;

        internal int CycleVarianceIndex => Cycle ? 3 + (Period >= 2 ? 1 : 0) : -1;

        internal int FrequencyIndex => Cycle ? CycleVarianceIndex + 1 : -1;

        internal int VarianceCount => Cycle ? ParameterCount - 1 : ParameterCount;
    }

    // Below this (relative to the diffuse covariance) an observation carries no information about the diffuse states.
    private const double DiffuseTolerance = 1e-8;

    /// <summary>The states the observation loads on: the level, the current seasonal and the cycle.</summary>
    internal static double[] Loading(Structure s)
    {
        var z = new double[s.StateCount];
        z[0] = 1.0;
        if (s.Period >= 2) z[2] = 1.0;
        if (s.Cycle) z[s.CycleStart] = 1.0;
        return z;
    }

    /// <summary>One step of the transition, in place.</summary>
    internal static void Advance(Structure s, double[] parameters, double[] state)
    {
        double cos = 0.0, sin = 0.0;
        if (s.Cycle)
        {
            double lambda = parameters[s.FrequencyIndex];
            cos = Math.Cos(lambda);
            sin = Math.Sin(lambda);
        }

        Advance(s, cos, sin, state);
    }

    private static void Advance(Structure s, double cos, double sin, double[] state)
    {
        state[0] += state[1];
        int w = s.SeasonalStates;
        if (w > 0)
        {
            double sum = 0.0;
            for (int j = 0; j < w; j++) sum += state[2 + j];
            for (int j = w - 1; j >= 1; j--) state[2 + j] = state[1 + j];
            state[2] = -sum;
        }

        if (s.Cycle)
        {
            int c = s.CycleStart;
            double a = state[c], b = state[c + 1];
            state[c] = (cos * a) + (sin * b);
            state[c + 1] = (-sin * a) + (cos * b);
        }
    }

    /// <summary>The transposed transition, in place.</summary>
    private static void AdvanceTransposed(Structure s, double cos, double sin, double[] r)
    {
        r[1] += r[0];
        int w = s.SeasonalStates;
        if (w > 0)
        {
            double head = r[2];
            for (int j = 0; j < w - 1; j++) r[2 + j] = r[3 + j] - head;
            r[1 + w] = -head;
        }

        if (s.Cycle)
        {
            int c = s.CycleStart;
            double a = r[c], b = r[c + 1];
            r[c] = (cos * a) - (sin * b);
            r[c + 1] = (sin * a) + (cos * b);
        }
    }

    // T P T' in place (P symmetric): the transition applied to every column, then to every row.
    private static void Propagate(Structure s, double cos, double sin, double[][] p, double[] column)
    {
        int k = p.Length;
        for (int j = 0; j < k; j++)
        {
            for (int i = 0; i < k; i++) column[i] = p[i][j];
            Advance(s, cos, sin, column);
            for (int i = 0; i < k; i++) p[i][j] = column[i];
        }

        for (int i = 0; i < k; i++) Advance(s, cos, sin, p[i]);
    }

    private static void AddStateNoise(Structure s, double[] parameters, double[][] p)
    {
        p[0][0] += parameters[1];
        p[1][1] += parameters[2];
        if (s.Period >= 2) p[2][2] += parameters[s.SeasonalVarianceIndex];
        if (s.Cycle)
        {
            int c = s.CycleStart;
            p[c][c] += parameters[s.CycleVarianceIndex];
            p[c + 1][c + 1] += parameters[s.CycleVarianceIndex];
        }
    }

    private static double[][] Square(int k, double diagonal)
    {
        var m = new double[k][];
        for (int i = 0; i < k; i++)
        {
            m[i] = new double[k];
            m[i][i] = diagonal;
        }

        return m;
    }

    private static double LoadDot(Structure s, double[] v)
    {
        double total = v[0];
        if (s.Period >= 2) total += v[2];
        if (s.Cycle) total += v[s.CycleStart];
        return total;
    }

    private static void LoadTimes(Structure s, double[][] p, double[] result)
    {
        bool hasSeason = s.Period >= 2;
        bool hasCycle = s.Cycle;
        int cycleStart = s.CycleStart;
        for (int i = 0; i < p.Length; i++)
        {
            double[] row = p[i];
            double total = row[0];
            if (hasSeason) total += row[2];
            if (hasCycle) total += row[cycleStart];
            result[i] = total;
        }
    }

    private static double Dot(double[] a, double[] b)
    {
        double total = 0.0;
        for (int i = 0; i < a.Length; i++) total += a[i] * b[i];
        return total;
    }

    private static double MaxAbs(double[][] p)
    {
        double max = 0.0;
        for (int i = 0; i < p.Length; i++)
        {
            double[] row = p[i];
            for (int j = 0; j < row.Length; j++)
            {
                double abs = Math.Abs(row[j]);
                if (abs > max) max = abs;
            }
        }

        return max;
    }

    /// <summary>
    /// The exact diffuse Kalman filter: the log-likelihood of <paramref name="y"/> (the observations after the
    /// diffuse ones), and the predicted state and covariance of the time after the last observation. NaN when a
    /// prediction variance is not positive.
    /// </summary>
    internal static double LogLikelihood(Structure s, double[] parameters, double[] y, out double[] state, out double[][] covariance)
    {
        int k = s.StateCount;
        var a = new double[k];
        var pStar = Square(k, 0.0);
        var pInf = Square(k, 1.0);
        var mStar = new double[k];
        var mInf = new double[k];
        var column = new double[k];
        double cos = 0.0, sin = 0.0;
        if (s.Cycle)
        {
            double lambda = parameters[s.FrequencyIndex];
            cos = Math.Cos(lambda);
            sin = Math.Sin(lambda);
        }

        bool diffuse = true;
        int diffuseUpdates = 0;
        double h = parameters[0];
        double logLikelihood = 0.0;
        const double Log2Pi = 1.8378770664093454835606594728112;
        for (int t = 0; t < y.Length; t++)
        {
            double v = y[t] - LoadDot(s, a);
            LoadTimes(s, pStar, mStar);
            double fStar = LoadDot(s, mStar) + h;
            double fInf = 0.0;
            if (diffuse)
            {
                LoadTimes(s, pInf, mInf);
                fInf = LoadDot(s, mInf);
            }

            if (diffuse && fInf > DiffuseTolerance * Math.Max(1.0, MaxAbs(pInf)))
            {
                // Durbin and Koopman (2012), (5.12)-(5.14) with F_inf > 0.
                double invFInf = 1.0 / fInf;
                double vOverFInf = v * invFInf;
                for (int i = 0; i < k; i++) a[i] += mInf[i] * vOverFInf;
                double ratio = fStar * invFInf * invFInf;
                for (int i = 0; i < k; i++)
                {
                    double[] pStarRow = pStar[i];
                    double[] pInfRow = pInf[i];
                    double mInfI = mInf[i];
                    double mStarI = mStar[i];
                    for (int j = 0; j < k; j++)
                    {
                        double mInfJ = mInf[j];
                        pStarRow[j] += (mInfI * mInfJ * ratio) - (((mStarI * mInfJ) + (mInfI * mStar[j])) * invFInf);
                        pInfRow[j] -= mInfI * mInfJ * invFInf;
                    }
                }

                if (++diffuseUpdates >= k) diffuse = false;
            }
            else
            {
                if (!(fStar > 0.0) || double.IsInfinity(fStar))
                {
                    state = a;
                    covariance = pStar;
                    return double.NaN;
                }

                double invFStar = 1.0 / fStar;
                if (double.IsInfinity(invFStar))
                {
                    logLikelihood -= 0.5 * (Log2Pi + Math.Log(fStar) + (v * v / fStar));
                    double vOverFStar = v / fStar;
                    for (int i = 0; i < k; i++) a[i] += mStar[i] * vOverFStar;
                    for (int i = 0; i < k; i++)
                    {
                        double[] pStarRow = pStar[i];
                        double mStarIOverF = mStar[i] / fStar;
                        for (int j = 0; j < k; j++) pStarRow[j] -= mStarIOverF * mStar[j];
                    }
                }
                else
                {
                    logLikelihood -= 0.5 * (Log2Pi + Math.Log(fStar) + (v * v * invFStar));
                    double vOverFStar = v * invFStar;
                    for (int i = 0; i < k; i++) a[i] += mStar[i] * vOverFStar;
                    for (int i = 0; i < k; i++)
                    {
                        double[] pStarRow = pStar[i];
                        double mStarIOverF = mStar[i] * invFStar;
                        for (int j = 0; j < k; j++) pStarRow[j] -= mStarIOverF * mStar[j];
                    }
                }
            }

            Advance(s, cos, sin, a);
            Propagate(s, cos, sin, pStar, column);
            AddStateNoise(s, parameters, pStar);
            if (diffuse) Propagate(s, cos, sin, pInf, column);
        }

        state = a;
        covariance = pStar;
        return logLikelihood;
    }

    /// <summary>The forecasts of the next <paramref name="steps"/> observations from a predicted state.</summary>
    internal static double[] Forecast(Structure s, double[] parameters, double[] predictedState, int steps)
    {
        var state = (double[])predictedState.Clone();
        var forecast = new double[steps];
        double cos = 0.0, sin = 0.0;
        if (s.Cycle)
        {
            double lambda = parameters[s.FrequencyIndex];
            cos = Math.Cos(lambda);
            sin = Math.Sin(lambda);
        }

        for (int h = 0; h < steps; h++)
        {
            forecast[h] = LoadDot(s, state);
            Advance(s, cos, sin, state);
        }

        return forecast;
    }

    /// <summary>
    /// The smoothed states at every time (de Jong's backward recursion). The filter starts from a vague state
    /// (variance <paramref name="vague"/>), a numerical stand-in for the exact diffuse start that only the
    /// smoothed components, never the likelihood or the forecasts, are computed with.
    /// </summary>
    internal static double[][] Smooth(Structure s, double[] parameters, double[] y, double vague)
    {
        int n = y.Length, k = s.StateCount;
        var a = new double[k];
        var p = Square(k, vague);
        var m = new double[k];
        var column = new double[k];
        double cos = 0.0, sin = 0.0;
        if (s.Cycle)
        {
            double lambda = parameters[s.FrequencyIndex];
            cos = Math.Cos(lambda);
            sin = Math.Sin(lambda);
        }

        var states = new double[n][];
        var covariances = new double[n][][];
        var gains = new double[n][];
        var innovations = new double[n];
        var spreads = new double[n];
        double h = parameters[0];
        for (int t = 0; t < n; t++)
        {
            var stateCopy = new double[k];
            Array.Copy(a, stateCopy, k);
            states[t] = stateCopy;

            var covCopy = new double[k][];
            for (int i = 0; i < k; i++)
            {
                var rowCopy = new double[k];
                Array.Copy(p[i], rowCopy, k);
                covCopy[i] = rowCopy;
            }

            covariances[t] = covCopy;
            LoadTimes(s, p, m);
            double f = LoadDot(s, m) + h;
            double v = y[t] - LoadDot(s, a);
            if (!(f > 0.0)) f = double.Epsilon;
            innovations[t] = v;
            spreads[t] = f;
            double invF = 1.0 / f;
            var gain = new double[k];
            for (int i = 0; i < k; i++) gain[i] = m[i] * invF;
            gains[t] = gain;

            double vOverF = v * invF;
            for (int i = 0; i < k; i++) a[i] += m[i] * vOverF;
            for (int i = 0; i < k; i++)
            {
                double[] pRow = p[i];
                double gainI = gain[i];
                for (int j = 0; j < k; j++) pRow[j] -= gainI * m[j];
            }

            Advance(s, cos, sin, a);
            Propagate(s, cos, sin, p, column);
            AddStateNoise(s, parameters, p);
        }

        var smoothed = new double[n][];
        var r = new double[k];
        bool hasSeason = s.Period >= 2;
        bool hasCycle = s.Cycle;
        int cycleStart = s.CycleStart;
        for (int t = n - 1; t >= 0; t--)
        {
            AdvanceTransposed(s, cos, sin, r);
            double weight = (innovations[t] / spreads[t]) - Dot(gains[t], r);
            r[0] += weight;
            if (hasSeason) r[2] += weight;
            if (hasCycle) r[cycleStart] += weight;
            var smoothedRow = new double[k];
            double[] stateRow = states[t];
            double[][] covRow = covariances[t];
            for (int i = 0; i < k; i++) smoothedRow[i] = stateRow[i] + Dot(covRow[i], r);
            smoothed[t] = smoothedRow;
        }

        return smoothed;
    }

    /// <summary>
    /// The maximum likelihood estimate from the best of <paramref name="starts"/>: BFGS over the log variances
    /// (relative to <paramref name="scale"/>) and the logit of the cycle frequency within its bounds, restarted
    /// from its own result until a restart no longer improves it. Null when no start has a finite likelihood.
    /// </summary>
    internal static double[]? Estimate(
        Structure s, double[] y, IEnumerable<double[]> starts, double scale, int maxIterations, double tolerance)
    {
        double Objective(double[] u)
        {
            double value = -LogLikelihood(s, Constrain(s, u, scale), y, out _, out _) / Math.Max(1, y.Length);
            return double.IsNaN(value) ? double.PositiveInfinity : value;
        }

        double[]? best = null;
        double bestValue = double.PositiveInfinity;
        foreach (double[] start in starts)
        {
            double[] x = Unconstrain(s, start, scale);
            double value = Objective(x);
            if (double.IsInfinity(value)) continue;
            for (int restart = 0; restart < 4; restart++)
            {
                var (next, nextValue) = ArimaMaximumLikelihood.Minimize(Objective, x, value, maxIterations, tolerance / Math.Max(1, y.Length));
                bool improved = nextValue < value - (1e-12 * Math.Max(1.0, Math.Abs(value)));
                x = next;
                value = nextValue;
                if (!improved) break;
            }

            if (value < bestValue)
            {
                bestValue = value;
                best = x;
            }
        }

        return best is null ? null : Constrain(s, best, scale);
    }

    // The variances on a log scale relative to the series' scale (bounded, so a variance at zero is a very small
    // one rather than an overflow), the frequency as the logit of its place between its bounds.
    private const double LogBound = 60.0;

    internal static double[] Constrain(Structure s, double[] u, double scale)
    {
        var parameters = new double[u.Length];
        for (int i = 0; i < s.VarianceCount; i++) parameters[i] = scale * Math.Exp(Math.Max(-LogBound, Math.Min(LogBound, u[i])));
        if (s.Cycle)
        {
            double position = 1.0 / (1.0 + Math.Exp(-u[s.FrequencyIndex]));
            parameters[s.FrequencyIndex] = s.MinFrequency + ((s.MaxFrequency - s.MinFrequency) * position);
        }

        return parameters;
    }

    internal static double[] Unconstrain(Structure s, double[] parameters, double scale)
    {
        var u = new double[parameters.Length];
        for (int i = 0; i < s.VarianceCount; i++)
        {
            u[i] = Math.Max(-LogBound, Math.Min(LogBound, Math.Log(Math.Max(parameters[i], 1e-300) / scale)));
        }

        if (s.Cycle)
        {
            double width = s.MaxFrequency - s.MinFrequency;
            double position = width > 0.0 ? (parameters[s.FrequencyIndex] - s.MinFrequency) / width : 0.5;
            position = Math.Max(1e-6, Math.Min(1.0 - 1e-6, position));
            u[s.FrequencyIndex] = Math.Log(position / (1.0 - position));
        }

        return u;
    }
}
