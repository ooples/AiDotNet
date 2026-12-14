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
        bool userw = false;
        for (int pass = 0; ; pass++)
        {
            for (int j = 0; j < inner; j++)
            {
                var detrended = new double[n];
                for (int i = 0; i < n; i++) detrended[i] = y[i] - trend[i];
                double[] cycle = CycleSubseriesLoess(detrended, np, ns, seasonalDegree, nsjump, userw, rw);
                double[] lowPass = LoessFit(
                    MovingAverageValid(MovingAverageValid(MovingAverageValid(cycle, np), np), 3),
                    nl, lowPassDegree, nljump, false, rw);
                var deseasonalised = new double[n];
                for (int i = 0; i < n; i++)
                {
                    season[i] = cycle[np + i] - lowPass[i];
                    deseasonalised[i] = y[i] - season[i];
                }

                trend = LoessFit(deseasonalised, nt, trendDegree, ntjump, userw, rw);
            }

            if (pass >= robustPasses) break;
            var fit = new double[n];
            for (int i = 0; i < n; i++) fit[i] = trend[i] + season[i];
            rw = BisquareWeights(y, fit, robustCutoff);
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
        for (int j = 0; j < np && j < n; j++)
        {
            int k = (n - 1 - j) / np + 1;
            var sub = new double[k];
            var subWeights = new double[k];
            for (int i = 0; i < k; i++)
            {
                sub[i] = y[i * np + j];
                subWeights[i] = rw[i * np + j];
            }

            double[] smoothed = LoessFit(sub, ns, deg, jump, userw, subWeights);
            var work = new double[k];
            double before = LoessAt(sub, ns, deg, -1, 0, Math.Min(ns, k) - 1, userw, subWeights, work, out bool ok);
            if (!ok) before = smoothed[0];
            double after = LoessAt(sub, ns, deg, k, Math.Max(0, k - ns), k - 1, userw, subWeights, work, out ok);
            if (!ok) after = smoothed[k - 1];

            season[j] = before;
            for (int i = 0; i < k; i++) season[(i + 1) * np + j] = smoothed[i];
            season[(k + 1) * np + j] = after;
        }

        return season;
    }

    /// <summary>The moving average of each run of <paramref name="len"/> values: x.Length - len + 1 values.</summary>
    internal static double[] MovingAverageValid(double[] x, int len)
    {
        int count = x.Length - len + 1;
        var ave = new double[Math.Max(0, count)];
        if (count <= 0) return ave;
        double v = 0;
        for (int i = 0; i < len; i++) v += x[i];
        ave[0] = v / len;
        for (int j = 1; j < count; j++)
        {
            v = v - x[j - 1] + x[len + j - 1];
            ave[j] = v / len;
        }

        return ave;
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

        var work = new double[n];
        int newnj = Math.Min(jump, n - 1);
        int nleft = 0, nright = n - 1;
        bool ok;
        if (len >= n)
        {
            for (int i = 0; i < n; i += newnj)
            {
                ys[i] = LoessAt(y, len, deg, i, 0, n - 1, userw, rw, work, out ok);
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

                ys[i] = LoessAt(y, len, deg, i, nleft, nright, userw, rw, work, out ok);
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

                ys[i] = LoessAt(y, len, deg, i, nleft, nright, userw, rw, work, out ok);
                if (!ok) ys[i] = y[i];
            }
        }

        if (newnj != 1)
        {
            for (int i = 0; i < n - newnj; i += newnj)
            {
                double delta = (ys[i + newnj] - ys[i]) / newnj;
                for (int j = i + 1; j < i + newnj; j++) ys[j] = ys[i] + delta * (j - i);
            }

            int k = ((n - 1) / newnj) * newnj;
            if (k != n - 1)
            {
                ys[n - 1] = LoessAt(y, len, deg, n - 1, nleft, nright, userw, rw, work, out ok);
                if (!ok) ys[n - 1] = y[n - 1];
                if (k != n - 2)
                {
                    double delta = (ys[n - 1] - ys[k]) / (n - 1 - k);
                    for (int j = k + 1; j < n - 1; j++) ys[j] = ys[k] + delta * (j - k);
                }
            }
        }

        return ys;
    }

    /// <summary>The loess estimate at <paramref name="xs"/> from the points nleft..nright (tri-cube weights,
    /// times the robustness weights when <paramref name="userw"/>; local linear when <paramref name="deg"/> > 0).
    /// <paramref name="ok"/> is false when every weight is zero (the Fortran's stlest).</summary>
    internal static double LoessAt(double[] y, int len, int deg, double xs, int nleft, int nright, bool userw,
        double[] rw, double[] w, out bool ok)
    {
        int n = y.Length;
        double range = n - 1;
        double h = Math.Max(xs - nleft, nright - xs);
        if (len > n) h += (len - n) / 2;
        double h9 = 0.999 * h, h1 = 0.001 * h;
        double a = 0;
        for (int j = nleft; j <= nright; j++)
        {
            w[j] = 0;
            double r = Math.Abs(j - xs);
            if (r <= h9)
            {
                if (r <= h1)
                {
                    w[j] = 1;
                }
                else
                {
                    double q = r / h;
                    double t = 1 - q * q * q;
                    w[j] = t * t * t;
                }

                if (userw) w[j] *= rw[j];
                a += w[j];
            }
        }

        if (a <= 0)
        {
            ok = false;
            return 0;
        }

        ok = true;
        for (int j = nleft; j <= nright; j++) w[j] /= a;
        if (h > 0 && deg > 0)
        {
            a = 0;
            for (int j = nleft; j <= nright; j++) a += w[j] * j;
            double b = xs - a;
            double c = 0;
            for (int j = nleft; j <= nright; j++) c += w[j] * (j - a) * (j - a);
            if (Math.Sqrt(c) > 0.001 * range)
            {
                b /= c;
                for (int j = nleft; j <= nright; j++) w[j] *= b * (j - a) + 1;
            }
        }

        double ys = 0;
        for (int j = nleft; j <= nright; j++) ys += w[j] * y[j];
        return ys;
    }

    /// <summary>Bisquare robustness weights B(|r| / h), h = 6 median |r|; residuals within
    /// <paramref name="cutoff"/> h of zero get weight 1 and those within it of h get 0 (the Fortran's stlrwt).</summary>
    internal static double[] BisquareWeights(double[] y, double[] fit, double cutoff)
    {
        int n = y.Length;
        var r = new double[n];
        for (int i = 0; i < n; i++) r[i] = Math.Abs(y[i] - fit[i]);
        var sorted = (double[])r.Clone();
        Array.Sort(sorted);
        double cmad = 3.0 * (sorted[n / 2] + sorted[n - 1 - n / 2]);
        double c9 = (1 - cutoff) * cmad, c1 = cutoff * cmad;
        var rw = new double[n];
        for (int i = 0; i < n; i++)
        {
            if (r[i] <= c1)
            {
                rw[i] = 1;
            }
            else if (r[i] <= c9)
            {
                double u = r[i] / cmad;
                rw[i] = (1 - u * u) * (1 - u * u);
            }
        }

        return rw;
    }
}
