namespace AiDotNet.TimeSeries;

/// <summary>
/// STL, the seasonal-trend decomposition by loess of Cleveland, Cleveland, McRae and Terpenning (1990), as in their
/// Fortran (netlib stl), R's stl and statsmodels' STL: an inner loop of cycle-subseries loess, a low-pass filter of
/// the smoothed subseries and loess of the deseasonalised series, run <c>innerPasses</c> times; an outer loop re-runs
/// it with bisquare robustness weights from the residuals. Windows are made odd and at least 3 (the Fortran's rule).
/// </summary>
internal static class StlLoess
{
    /// <summary>The trend and seasonal components of <paramref name="y"/>.</summary>
    internal static (double[] Trend, double[] Seasonal) Decompose(
        double[] y, int period, int seasonalWindow, int trendWindow, int lowPassWindow,
        int seasonalDegree, int trendDegree, int lowPassDegree, int seasonalJump, int trendJump, int lowPassJump,
        int innerPasses, int robustPasses, double robustCutoff)
    {
        int n = y.Length;
        int np = Math.Max(2, period);
        int ns = OddWindow(seasonalWindow);
        int nt = OddWindow(trendWindow);
        int nl = OddWindow(lowPassWindow);
        int nsjump = Math.Max(1, seasonalJump), ntjump = Math.Max(1, trendJump), nljump = Math.Max(1, lowPassJump);
        int inner = Math.Max(1, innerPasses);

        var trend = new double[n];
        var season = new double[n];
        var rw = new double[n];
        var detrended = new double[n];
        var deseasonalised = new double[n];
        var cycle = new double[n + 2 * np];
        int ma1Len = Math.Max(0, cycle.Length - np + 1);
        var ma1 = new double[ma1Len];
        int ma2Len = Math.Max(0, ma1Len - np + 1);
        var ma2 = new double[ma2Len];
        int ma3Len = Math.Max(0, ma2Len - 3 + 1);
        var ma3 = new double[ma3Len];
        var lowPass = new double[ma3Len];
        var work = new double[Math.Max(n, ma3Len)];
        int maxSubK = n > 0 ? (n - 1) / np + 1 : 0;
        var sub = new double[maxSubK];
        var subWeights = new double[maxSubK];
        var subSmoothed = new double[maxSubK];
        var subWork = new double[maxSubK];
        double[]? fit = robustPasses > 0 ? new double[n] : null;
        double[]? rBuf = robustPasses > 0 ? new double[n] : null;
        double[]? sortedBuf = robustPasses > 0 ? new double[n] : null;

        bool userw = false;
        for (int pass = 0; ; pass++)
        {
            for (int j = 0; j < inner; j++)
            {
                for (int i = 0; i < n; i++) detrended[i] = y[i] - trend[i];
                CycleSubseriesLoessInto(detrended, np, ns, seasonalDegree, nsjump, userw, rw, cycle, sub, subWeights, subSmoothed, subWork);
                MovingAverageValidInto(cycle, cycle.Length, np, ma1);
                MovingAverageValidInto(ma1, ma1Len, np, ma2);
                MovingAverageValidInto(ma2, ma2Len, 3, ma3);
                LoessFitInto(ma3, ma3Len, nl, lowPassDegree, nljump, false, rw, lowPass, work);
                for (int i = 0; i < n; i++)
                {
                    season[i] = cycle[np + i] - lowPass[i];
                    deseasonalised[i] = y[i] - season[i];
                }

                LoessFitInto(deseasonalised, n, nt, trendDegree, ntjump, userw, rw, trend, work);
            }

            if (pass >= robustPasses) break;
            for (int i = 0; i < n; i++) fit![i] = trend[i] + season[i];
            BisquareWeightsInto(y, fit!, robustCutoff, rBuf!, sortedBuf!, rw);
            userw = true;
        }

        return (trend, season);
    }

    internal static int OddWindow(int window)
    {
        int w = Math.Max(3, window);
        return w % 2 == 0 ? w + 1 : w;
    }

    /// <summary>Loess of each cycle-subseries, extended one point before and after: n + 2 * period values.</summary>
    internal static double[] CycleSubseriesLoess(double[] y, int np, int ns, int deg, int jump, bool userw, double[] rw)
    {
        int n = y.Length;
        var season = new double[n + 2 * np];
        int maxSubK = n > 0 ? (n - 1) / np + 1 : 0;
        CycleSubseriesLoessInto(y, np, ns, deg, jump, userw, rw, season,
            new double[maxSubK], new double[maxSubK], new double[maxSubK], new double[maxSubK]);
        return season;
    }

    private static void CycleSubseriesLoessInto(
        double[] y, int np, int ns, int deg, int jump, bool userw, double[] rw,
        double[] season, double[] sub, double[] subWeights, double[] smoothed, double[] work)
    {
        int n = y.Length;
        for (int j = 0; j < np && j < n; j++)
        {
            int k = (n - 1 - j) / np + 1;
            for (int i = 0; i < k; i++)
            {
                int idx = i * np + j;
                sub[i] = y[idx];
                subWeights[i] = rw[idx];
            }

            LoessFitInto(sub, k, ns, deg, jump, userw, subWeights, smoothed, work);
            double before = LoessAt(sub, k, ns, deg, -1, 0, Math.Min(ns, k) - 1, userw, subWeights, work, out bool ok);
            if (!ok) before = smoothed[0];
            double after = LoessAt(sub, k, ns, deg, k, Math.Max(0, k - ns), k - 1, userw, subWeights, work, out ok);
            if (!ok) after = smoothed[k - 1];

            season[j] = before;
            for (int i = 0; i < k; i++) season[(i + 1) * np + j] = smoothed[i];
            season[(k + 1) * np + j] = after;
        }
    }

    /// <summary>The moving average of each run of <paramref name="len"/> values: x.Length - len + 1 values.</summary>
    internal static double[] MovingAverageValid(double[] x, int len)
    {
        int count = x.Length - len + 1;
        var ave = new double[Math.Max(0, count)];
        MovingAverageValidInto(x, x.Length, len, ave);
        return ave;
    }

    private static void MovingAverageValidInto(double[] x, int xLen, int len, double[] ave)
    {
        int count = xLen - len + 1;
        if (count <= 0) return;
        double invLen = 1.0 / len;
        double v = 0;
        for (int i = 0; i < len; i++) v += x[i];
        ave[0] = v * invLen;
        for (int j = 1; j < count; j++)
        {
            v = v - x[j - 1] + x[len + j - 1];
            ave[j] = v * invLen;
        }
    }

    /// <summary>Loess of y on 0..n-1 with span <paramref name="len"/> points, evaluated every
    /// <paramref name="jump"/> points and linearly interpolated between them (the Fortran's stless).</summary>
    internal static double[] LoessFit(double[] y, int len, int deg, int jump, bool userw, double[] rw)
    {
        int n = y.Length;
        var ys = new double[n];
        if (n < 2)
        {
            if (n == 1) ys[0] = y[0];
            return ys;
        }

        LoessFitInto(y, n, len, deg, jump, userw, rw, ys, new double[n]);
        return ys;
    }

    private static void LoessFitInto(double[] y, int n, int len, int deg, int jump, bool userw, double[] rw, double[] ys, double[] work)
    {
        if (n < 2)
        {
            if (n == 1) ys[0] = y[0];
            return;
        }

        int newnj = Math.Min(jump, n - 1);
        int nleft = 0, nright = n - 1;
        bool ok;
        if (len >= n)
        {
            for (int i = 0; i < n; i += newnj)
            {
                ys[i] = LoessAt(y, n, len, deg, i, 0, n - 1, userw, rw, work, out ok);
                if (!ok) ys[i] = y[i];
            }
        }
        else if (newnj == 1)
        {
            int nsh = (len + 1) / 2;
            nleft = 0;
            nright = len - 1;
            for (int i = 0; i < n; i++)
            {
                if (i + 1 > nsh && nright != n - 1)
                {
                    nleft++;
                    nright++;
                }

                ys[i] = LoessAt(y, n, len, deg, i, nleft, nright, userw, rw, work, out ok);
                if (!ok) ys[i] = y[i];
            }
        }
        else
        {
            int nsh = (len + 1) / 2;
            for (int i = 0; i < n; i += newnj)
            {
                if (i + 1 < nsh)
                {
                    nleft = 0;
                    nright = len - 1;
                }
                else if (i + 1 >= n - nsh + 1)
                {
                    nleft = n - len;
                    nright = n - 1;
                }
                else
                {
                    nleft = i - nsh + 1;
                    nright = len + i - nsh;
                }

                ys[i] = LoessAt(y, n, len, deg, i, nleft, nright, userw, rw, work, out ok);
                if (!ok) ys[i] = y[i];
            }
        }

        if (newnj != 1)
        {
            double invNewnj = 1.0 / newnj;
            for (int i = 0; i < n - newnj; i += newnj)
            {
                double delta = (ys[i + newnj] - ys[i]) * invNewnj;
                double baseVal = ys[i];
                for (int j = i + 1; j < i + newnj; j++) ys[j] = baseVal + delta * (j - i);
            }

            int k = ((n - 1) / newnj) * newnj;
            if (k != n - 1)
            {
                ys[n - 1] = LoessAt(y, n, len, deg, n - 1, nleft, nright, userw, rw, work, out ok);
                if (!ok) ys[n - 1] = y[n - 1];
                if (k != n - 2)
                {
                    double delta = (ys[n - 1] - ys[k]) / (n - 1 - k);
                    double baseVal = ys[k];
                    for (int j = k + 1; j < n - 1; j++) ys[j] = baseVal + delta * (j - k);
                }
            }
        }
    }

    /// <summary>The loess estimate at <paramref name="xs"/> from the points nleft..nright (tri-cube weights,
    /// times the robustness weights when <paramref name="userw"/>; local linear when <paramref name="deg"/> > 0).
    /// <paramref name="ok"/> is false when every weight is zero (the Fortran's stlest).</summary>
    internal static double LoessAt(double[] y, int len, int deg, double xs, int nleft, int nright, bool userw,
        double[] rw, double[] w, out bool ok) =>
        LoessAt(y, y.Length, len, deg, xs, nleft, nright, userw, rw, w, out ok);

    private static double LoessAt(double[] y, int n, int len, int deg, double xs, int nleft, int nright, bool userw,
        double[] rw, double[] w, out bool ok)
    {
        double range = n - 1;
        double h = Math.Max(xs - nleft, nright - xs);
        if (len > n) h += (len - n) / 2;
        double h9 = 0.999 * h, h1 = 0.001 * h;
        double invH = h > 0 ? 1.0 / h : 0.0;
        double a = 0;
        for (int j = nleft; j <= nright; j++)
        {
            double wj = 0;
            double r = Math.Abs(j - xs);
            if (r <= h9)
            {
                if (r <= h1)
                {
                    wj = 1;
                }
                else
                {
                    double q = r * invH;
                    double t = 1 - q * q * q;
                    wj = t * t * t;
                }

                if (userw) wj *= rw[j];
                a += wj;
            }

            w[j] = wj;
        }

        if (a <= 0)
        {
            ok = false;
            return 0;
        }

        ok = true;
        double invA = 1.0 / a;
        if (h > 0 && deg > 0)
        {
            double meanJ = 0;
            for (int j = nleft; j <= nright; j++)
            {
                double wj = w[j] * invA;
                w[j] = wj;
                meanJ += wj * j;
            }

            double b = xs - meanJ;
            double c = 0;
            for (int j = nleft; j <= nright; j++)
            {
                double d = j - meanJ;
                c += w[j] * d * d;
            }

            if (Math.Sqrt(c) > 0.001 * range)
            {
                b /= c;
                double ys = 0;
                for (int j = nleft; j <= nright; j++) ys += w[j] * (b * (j - meanJ) + 1.0) * y[j];
                return ys;
            }

            double ys0 = 0;
            for (int j = nleft; j <= nright; j++) ys0 += w[j] * y[j];
            return ys0;
        }

        double ysConst = 0;
        for (int j = nleft; j <= nright; j++) ysConst += w[j] * y[j];
        return ysConst * invA;
    }

    /// <summary>Bisquare robustness weights B(|r| / h), h = 6 median |r|; residuals within
    /// <paramref name="cutoff"/> h of zero get weight 1 and those within it of h get 0 (the Fortran's stlrwt).</summary>
    internal static double[] BisquareWeights(double[] y, double[] fit, double cutoff)
    {
        int n = y.Length;
        var rw = new double[n];
        BisquareWeightsInto(y, fit, cutoff, new double[n], new double[n], rw);
        return rw;
    }

    private static void BisquareWeightsInto(double[] y, double[] fit, double cutoff, double[] r, double[] sorted, double[] rw)
    {
        int n = y.Length;
        for (int i = 0; i < n; i++)
        {
            double absR = Math.Abs(y[i] - fit[i]);
            r[i] = absR;
            sorted[i] = absR;
        }

        Array.Sort(sorted, 0, n);
        double cmad = 3.0 * (sorted[n / 2] + sorted[n - 1 - n / 2]);
        double c9 = (1 - cutoff) * cmad, c1 = cutoff * cmad;
        double invCmad = cmad > 0 ? 1.0 / cmad : 0.0;
        for (int i = 0; i < n; i++)
        {
            double ri = r[i];
            if (ri <= c1)
            {
                rw[i] = 1;
            }
            else if (ri <= c9)
            {
                double u = ri * invCmad;
                double t = 1 - u * u;
                rw[i] = t * t;
            }
            else
            {
                rw[i] = 0;
            }
        }
    }
}
