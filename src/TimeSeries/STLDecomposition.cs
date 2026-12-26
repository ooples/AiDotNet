using AiDotNet.Attributes;
using AiDotNet.Enums;

namespace AiDotNet.TimeSeries;

/// <summary>
/// Implements Seasonal-Trend decomposition using LOESS (STL) for time series analysis.
/// </summary>
/// <typeparam name="T">The numeric data type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// STL decomposition breaks down a time series into three components: trend, seasonal, and residual.
/// It uses locally weighted regression (LOESS) to extract these components, making it robust to
/// outliers and applicable to a wide range of time series data.
/// </para>
/// <para>
/// <b>For Beginners:</b>
/// STL decomposition is like breaking down a song into its basic elements - the melody (trend),
/// the repeating chorus (seasonal pattern), and the unique variations (residuals).
/// 
/// For example, if you analyze monthly sales data:
/// - The trend component shows the long-term increase or decrease in sales
/// - The seasonal component shows regular patterns that repeat (like higher sales during holidays)
/// - The residual component shows what's left after removing trend and seasonality (like unexpected events)
/// 
/// This decomposition helps you understand what's driving your time series and can improve forecasting.
/// The model offers different algorithms (standard, robust, and fast) to handle various types of data.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// var features = new Matrix&lt;double&gt;(new double[,] { { 1.0 }, { 2.0 }, { 3.0 }, { 4.0 } });
/// var series = new Vector&lt;double&gt;(new double[] { 112, 118, 132, 129 });
///
/// // Decompose a time series into trend, seasonal, and residual components
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new STLDecomposition&lt;double&gt;(new STLDecompositionOptions&lt;double&gt; { SeasonalPeriod = 12 }))
///     .Build(features, series);
///
/// Vector&lt;double&gt; trend = result.GetTrend();
/// Vector&lt;double&gt; seasonal = result.GetSeasonal();
/// </code>
/// </example>
[ModelDomain(ModelDomain.TimeSeries)]
[ModelCategory(ModelCategory.TimeSeriesModel)]
[ModelCategory(ModelCategory.Statistical)]
[ModelTask(ModelTask.Forecasting)]
[ModelTask(ModelTask.FeatureExtraction)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("STL: A Seasonal-Trend Decomposition Procedure Based on Loess", "https://doi.org/10.6028/jres.090.015", Year = 1990, Authors = "Robert B. Cleveland, William S. Cleveland, Jean E. McRae, Irma Terpenning")]
public partial class STLDecomposition<T> : TimeSeriesModelBase<T>
{
    /// <summary>
    /// Configuration options for the STL decomposition.
    /// </summary>
    private STLDecompositionOptions<T> _stlOptions;

    /// <summary>
    /// The trend component of the time series.
    /// </summary>
    [AiDotNet.Attributes.FittedParameter(InputSized = true)]
    private Vector<T> _trend;

    /// <summary>
    /// The seasonal component of the time series.
    /// </summary>
    [AiDotNet.Attributes.FittedParameter(InputSized = true)]
    private Vector<T> _seasonal;

    /// <summary>
    /// The residual component of the time series.
    /// </summary>
    [AiDotNet.Attributes.FittedParameter(InputSized = true)]
    private Vector<T> _residual;

    /// <summary>
    /// Initializes a new instance of the STLDecomposition class with optional configuration options.
    /// </summary>
    /// <param name="options">The configuration options for STL decomposition. If null, default options are used.</param>
    public STLDecomposition(STLDecompositionOptions<T>? options = null)
        : base(options ??= new STLDecompositionOptions<T>())
    {
        _stlOptions = options;
        _trend = Vector<T>.Empty();
        _seasonal = Vector<T>.Empty();
        _residual = Vector<T>.Empty();
    }

    // ---------------------------------------------------------------------------------------------------------
    // Cleveland, Cleveland, McRae and Terpenning (1990), as in their Fortran (netlib stl) and statsmodels' STL:
    // an inner loop of cycle-subseries loess, a low-pass filter of the smoothed subseries, and loess of the
    // deseasonalised series, run `InnerLoopPasses` times; an outer loop re-runs it with bisquare robustness
    // weights from the residuals. Windows are made odd and at least 3 (the Fortran's rule). A setting left null follows
    // statsmodels: 2 inner and 15 outer passes for a robust fit, 5 and 0 otherwise.
    // ---------------------------------------------------------------------------------------------------------

    private int ResolvedInnerPasses(bool robust)
        => _stlOptions.SeasonalPeriod < 2 ? 1 : _stlOptions.InnerLoopPasses ?? (robust ? 2 : 5);

    private void RunCleveland(Vector<T> series, bool robust)
    {
        int robustPasses = _stlOptions.RobustIterations ?? (robust ? 15 : 0);
        double[] y = ArimaEstimation.ToDoubles(series);
        int n = y.Length;
        // A period below two (SeasonalPeriod = 0 means no seasonality) has no cycle to smooth: the seasonal
        // component stays zero and the trend is the loess of the series itself.
        bool hasSeason = _stlOptions.SeasonalPeriod >= 2;
        int np = Math.Max(2, _stlOptions.SeasonalPeriod);
        (int ns, int nt, int nl) = Windows();
        int isdeg = _stlOptions.SeasonalDegree, itdeg = _stlOptions.TrendDegree;
        int nsjump = _stlOptions.SeasonalJump, ntjump = _stlOptions.TrendJump;
        // Without a seasonal component every further inner pass would refit the same trend to the same values.
        int inner = ResolvedInnerPasses(robust);
        var cancellation = TrainingCancellationToken;

        var trend = new double[n];
        var season = new double[n];
        var rw = new double[n];
        bool userw = false;
        bool complete = false;
        for (int pass = 0; ; pass++)
        {
            for (int j = 0; j < inner; j++)
            {
                // A training deadline stops the work between two passes, and trend and season keep the last
                // complete pass; the first pass always runs, so there is a decomposition to keep.
                if (complete && cancellation.IsCancellationRequested) break;
                if (!hasSeason)
                {
                    trend = LoessFit(y, nt, itdeg, ntjump, userw, rw);
                    complete = true;
                    continue;
                }

                var detrended = new double[n];
                for (int i = 0; i < n; i++) detrended[i] = y[i] - trend[i];
                double[] cycle = CycleSubseriesLoess(detrended, np, ns, isdeg, nsjump, userw, rw);
                double[] lowPass = LoessFit(
                    MovingAverageValid(MovingAverageValid(MovingAverageValid(cycle, np), np), 3), nl, _stlOptions.LowPassDegree, _stlOptions.LowPassJump, false, rw);
                var deseasonalised = new double[n];
                for (int i = 0; i < n; i++)
                {
                    season[i] = cycle[np + i] - lowPass[i];
                    deseasonalised[i] = y[i] - season[i];
                }

                trend = LoessFit(deseasonalised, nt, itdeg, ntjump, userw, rw);
                complete = true;
            }

            if (pass >= robustPasses || cancellation.IsCancellationRequested) break;
            var fit = new double[n];
            for (int i = 0; i < n; i++) fit[i] = trend[i] + season[i];
            rw = BisquareWeights(y, fit, _stlOptions.RobustWeightThreshold);
            userw = true;
        }

        var residual = new double[n];
        for (int i = 0; i < n; i++) residual[i] = y[i] - trend[i] - season[i];
        _trend = ArimaEstimation.ToVector<T>(trend);
        _seasonal = ArimaEstimation.ToVector<T>(season);
        _residual = ArimaEstimation.ToVector<T>(residual);
    }

    /// <summary>The seasonal, trend and low-pass windows in use. By default the trend spans the smallest odd number of points
    /// at or above 1.5 periods, corrected for the seasonal window, and the low-pass filter the smallest above one period.</summary>
    private (int Seasonal, int Trend, int LowPass) Windows()
    {
        int period = Math.Max(2, _stlOptions.SeasonalPeriod);
        int seasonal = OddWindow(_stlOptions.SeasonalLoessWindow);
        return (seasonal,
            OddWindow(_stlOptions.TrendLoessWindow ?? (int)Math.Ceiling(1.5 * period / (1.0 - 1.5 / seasonal))),
            OddWindow(_stlOptions.LowPassFilterWindowSize ?? period + 1));
    }

    private static int OddWindow(int window)
    {
        int w = Math.Max(3, window);
        return w % 2 == 0 ? w + 1 : w;
    }

    /// <summary>Loess of each cycle-subseries, extended one point before and after: n + 2 * period values.</summary>
    private static double[] CycleSubseriesLoess(double[] y, int np, int ns, int deg, int jump, bool userw, double[] rw)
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
    private static double[] MovingAverageValid(double[] x, int len)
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
    private static double[] LoessFit(double[] y, int len, int deg, int jump, bool userw, double[] rw)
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
    private static double LoessAt(double[] y, int len, int deg, double xs, int nleft, int nright, bool userw,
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

    /// <summary>Bisquare robustness weights B(|r| / h), h = 6 median |r| (the Fortran's stlrwt, with its fixed
    /// edge tolerances: residuals within 0.001 h of zero get weight 1 and those within 0.001 h of h get 0); a
    /// weight below <paramref name="cutoff"/> (<see cref="STLDecompositionOptions{T}.RobustWeightThreshold"/>, a
    /// minimum weight) is then set to 0, so the observation is treated as a severe outlier.</summary>
    private static double[] BisquareWeights(double[] y, double[] fit, double cutoff)
    {
        int n = y.Length;
        var r = new double[n];
        for (int i = 0; i < n; i++) r[i] = Math.Abs(y[i] - fit[i]);
        var sorted = (double[])r.Clone();
        Array.Sort(sorted);
        double cmad = 3.0 * (sorted[n / 2] + sorted[n - 1 - n / 2]);
        double c9 = 0.999 * cmad, c1 = 0.001 * cmad;
        var rw = new double[n];
        for (int i = 0; i < n; i++)
        {
            double weight = 0.0;
            if (r[i] <= c1)
            {
                weight = 1;
            }
            else if (r[i] <= c9)
            {
                double u = r[i] / cmad;
                weight = (1 - u * u) * (1 - u * u);
            }

            rw[i] = weight < cutoff ? 0.0 : weight;
        }

        return rw;
    }

    /// <summary>
    /// Calculates the residual component by subtracting trend and seasonal components from the original data.
    /// </summary>
    /// <param name="y">The original time series data.</param>
    /// <param name="trend">The trend component.</param>
    /// <param name="seasonal">The seasonal component.</param>
    /// <returns>The residual component.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b>
    /// The residual component represents what's left after removing the trend and seasonal patterns.
    /// It includes random variations, noise, and any patterns not captured by the trend or seasonal components.
    /// 
    /// Calculating it is straightforward: for each point in the time series, subtract both the trend value
    /// and the seasonal value from the original value.
    /// 
    /// Analyzing residuals can help identify unusual events or additional patterns that might need modeling.
    /// </para>
    /// </remarks>
    private Vector<T> CalculateResiduals(Vector<T> y, Vector<T> trend, Vector<T> seasonal)
    {
        // VECTORIZED: Use Engine operations for residual calculation
        var yMinusTrend = (Vector<T>)Engine.Subtract(y, trend);
        return (Vector<T>)Engine.Subtract(yMinusTrend, seasonal);
    }

    /// <summary>
    /// Gets the trend component of the time series.
    /// </summary>
    /// <returns>The trend component.</returns>
    /// <exception cref="InvalidOperationException">Thrown when the model has not been trained.</exception>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b>
    /// The trend component represents the long-term direction of your time series.
    /// It shows whether your data is generally increasing, decreasing, or staying flat over time,
    /// after removing seasonal patterns and random fluctuations.
    /// 
    /// For example, in retail sales data, the trend might show steady growth over several years,
    /// even though there are seasonal peaks during holidays and random variations from month to month.
    /// </para>
    /// </remarks>
    public Vector<T> GetTrend() => _trend ?? throw new InvalidOperationException("Model has not been trained.");

    /// <summary>
    /// Gets the seasonal component of the time series.
    /// </summary>
    /// <returns>The seasonal component.</returns>
    /// <exception cref="InvalidOperationException">Thrown when the model has not been trained.</exception>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b>
    /// The seasonal component represents regular patterns that repeat at fixed intervals.
    /// These patterns might be related to time of day, day of week, month of year, or any other
    /// cyclical factor relevant to your data.
    /// 
    /// For example, retail sales might show a seasonal pattern with peaks in December (holiday shopping),
    /// back-to-school season, and other predictable times. The seasonal component captures these
    /// recurring patterns.
    /// </para>
    /// </remarks>
    public Vector<T> GetSeasonal() => _seasonal ?? throw new InvalidOperationException("Model has not been trained.");

    /// <summary>
    /// Gets the residual component of the time series.
    /// </summary>
    /// <returns>The residual component.</returns>
    /// <exception cref="InvalidOperationException">Thrown when the model has not been trained.</exception>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b>
    /// The residual component is what remains after removing both trend and seasonal patterns.
    /// It includes random variations, noise, and any patterns not captured by the other components.
    /// 
    /// Analyzing residuals can help identify:
    /// - Unusual events or outliers
    /// - Additional patterns that might need modeling
    /// - Whether the decomposition has successfully captured the main patterns in the data
    /// 
    /// Ideally, residuals should look like random noise with no obvious patterns.
    /// </para>
    /// </remarks>
    public Vector<T> GetResidual() => _residual ?? throw new InvalidOperationException("Model has not been trained.");

    /// <summary>
    /// Generates forecasts for future time periods based on the decomposed components.
    /// </summary>
    /// <param name="input">The input features matrix specifying the forecast horizon.</param>
    /// <returns>A vector of forecasted values.</returns>
    /// <exception cref="InvalidOperationException">Thrown when the model has not been trained.</exception>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b>
    /// This method predicts future values by:
    /// 
    /// 1. Using the last trend value (assuming the trend continues at the same level)
    /// 2. Adding the appropriate seasonal pattern from the last observed season
    /// 
    /// This simple approach works well for short-term forecasts when the trend is relatively stable.
    /// For example, if we've decomposed monthly sales data and want to forecast the next few months,
    /// we'd use the most recent trend level and add the seasonal pattern from the same months in the previous year.
    /// </para>
    /// </remarks>
    public override Vector<T> Predict(Matrix<T> input)
    {
        if (!IsTrained || _trend == null || _seasonal == null || _trend.Length == 0)
            throw new InvalidOperationException("Model has not been trained.");

        if (input is null)
        {
            throw new ArgumentNullException(nameof(input));
        }

        if (input.Rows == 0)
        {
            return new Vector<T>(0);
        }

        // Each row asks about a time: its own time index when training was given one, otherwise its row number
        // (rows were counted from the start of training whatever time they carried). A time inside training
        // gets the decomposition's trend plus seasonal; a time past the end gets the forecast of the seasonally
        // adjusted series plus the last season, continued in phase.
        int[] positions = TimePositions(input);
        double[] trend = ArimaEstimation.ToDoubles(_trend);
        double[] seasonal = ArimaEstimation.ToDoubles(_seasonal);
        int n = trend.Length;
        int beyond = Math.Max(positions.Max() - n + 1, 0);
        double[] ahead = beyond > 0
            ? AdjustedForecast(ArimaEstimation.ToDoubles(_adjusted), seasonal, ArimaEstimation.EnsureHorizon(beyond))
            : Array.Empty<double>();
        var values = new double[positions.Length];
        for (int i = 0; i < values.Length; i++)
        {
            int position = positions[i];
            values[i] = position < n ? (trend[position] + seasonal[position]) * CalendarFactorAt(position) : ahead[position - n];
        }

        return ArimaEstimation.ToVector<T>(values);
    }

    /// <summary>
    /// Forecasts <paramref name="steps"/> values past the end of <paramref name="history"/>, a series taken to
    /// start where the training series started.
    /// </summary>
    /// <param name="history">The series to continue.</param>
    /// <param name="steps">The number of steps to forecast.</param>
    /// <returns>
    /// The forecast of the history less the fitted seasonal component, plus the last fitted season continued in
    /// phase.
    /// </returns>
    public override Vector<T> Forecast(Vector<T> history, int steps)
    {
        if (!IsTrained || _trend == null || _seasonal == null || _trend.Length == 0)
        {
            throw new InvalidOperationException("The model must be trained before forecasting.");
        }

        if (history is null)
        {
            throw new ArgumentNullException(nameof(history), "History cannot be null.");
        }

        if (steps <= 0)
        {
            throw new ArgumentException("Number of forecast steps must be positive.", nameof(steps));
        }

        double[] seasonal = ArimaEstimation.ToDoubles(_seasonal);
        double[] adjusted = ArimaEstimation.ToDoubles(history);
        double[] fitted = ArimaEstimation.ToDoubles(_adjusted), trend = ArimaEstimation.ToDoubles(_trend), rest = ArimaEstimation.ToDoubles(_residual);
        for (int t = 0; t < adjusted.Length; t++)
        {
            adjusted[t] /= CalendarFactorAt(t);
            // An outlier replaced in training stays replaced when the same value comes back in the history.
            bool replaced = _outliersReplaced > 0 && t < fitted.Length
                && Math.Abs(adjusted[t] - trend[t] - seasonal[t] - rest[t]) <= 1e-6 * Math.Max(Math.Abs(adjusted[t]), 1.0);
            adjusted[t] = replaced ? fitted[t] : adjusted[t] - SeasonalAt(seasonal, t);
        }

        return ArimaEstimation.ToVector<T>(AdjustedForecast(adjusted, seasonal, ArimaEstimation.EnsureHorizon(steps)));
    }

    // The training series less its seasonal component, and the autoregression fitted to what the shared
    // baseline leaves of it: together they forecast the seasonally adjusted series.
    private Vector<T> _adjusted = Vector<T>.Empty();
    [AiDotNet.Attributes.FittedParameter]
    private double[] _adjustedAr = Array.Empty<double>();

    // Keep integer ticks through forecasting so that even one tick across midnight changes the calendar date.
    // Empty or zero without a calendar adjustment.
    private long[] _rowDates = Array.Empty<long>();
    private long _stepTicks;
    private int _stepMonths;
    private int _stepDayOfMonth;
    private bool _stepWorkingDays;
    private double[] _dayOfWeekFactors = Array.Empty<double>();
    private double[] _monthOfYearFactors = Array.Empty<double>();
    private long[] _holidayDates = Array.Empty<long>();
    private double[] _holidayFactors = Array.Empty<double>();
    private int _outliersReplaced;

    /// <inheritdoc/>
    protected override void RegisterState(AiDotNet.Models.ModelStateRegistry<T> state)
    {
        base.RegisterState(state);
        // Files without these fields have no calendar adjustment, whatever an earlier fit of this instance had.
        state.ResetWhenAbsent("STLDecomposition._stepTicks", ClearCalendar);
    }

    // What the series is divided by at a position counted from the start of training: one without a calendar adjustment.
    internal double CalendarFactorAt(int position)
    {
        if (_rowDates.Length == 0) return 1.0;
        DateTime date = position < _rowDates.Length
            ? new DateTime(_rowDates[position])
            : CalendarAdjustment.After(
                new DateTime(_rowDates[_rowDates.Length - 1]),
                new CalendarAdjustment.Step(_stepTicks, _stepMonths, _stepDayOfMonth, _stepWorkingDays),
                position - _rowDates.Length + 1);
        double factor = HolidayFactor(date);
        if (_dayOfWeekFactors.Length > 0) factor *= _dayOfWeekFactors[(int)date.DayOfWeek];
        if (_monthOfYearFactors.Length > 0) factor *= _monthOfYearFactors[date.Month - 1];
        if (double.IsNaN(factor) || double.IsInfinity(factor) || factor <= 0.0)
        {
            throw new ArgumentException(
                $"The combined calendar factor for {date:yyyy-MM-dd} must be finite and positive. Rescale the calendar factors.");
        }
        return factor;
    }

    private double HolidayFactor(DateTime date)
    {
        int index = Array.IndexOf(_holidayDates, date.Date.Ticks);
        return index < 0 ? 1.0 : _holidayFactors[index];
    }

    private void SetUpCalendar(double[] series)
    {
        ClearCalendar();
        STLDecompositionOptions<T> o = _stlOptions;
        if (!o.AdjustForDayOfWeek && !o.AdjustForMonthOfYear && !o.AdjustForHolidays) return;

        DateTime[] dates = RowDates(series.Length);
        if (o.AdjustForHolidays)
        {
            if (o.Holidays.Count == 0)
            {
                throw new ArgumentException("AdjustForHolidays needs the holidays and their factors in Holidays.");
            }

            _holidayDates = o.Holidays.Keys.Select(date => date.Date.Ticks).ToArray();
            _holidayFactors = CheckedFactors(o.Holidays.Values, o.Holidays.Count, nameof(o.Holidays));
        }

        bool estimateDays = o.AdjustForDayOfWeek && o.DayOfWeekFactors is null;
        bool estimateMonths = o.AdjustForMonthOfYear && o.MonthOfYearFactors is null;
        if (o.AdjustForDayOfWeek && o.DayOfWeekFactors is { } days) _dayOfWeekFactors = CheckedFactors(days, 7, nameof(o.DayOfWeekFactors));
        if (o.AdjustForMonthOfYear && o.MonthOfYearFactors is { } months) _monthOfYearFactors = CheckedFactors(months, 12, nameof(o.MonthOfYearFactors));

        _rowDates = dates.Select(date => date.Ticks).ToArray();
        if (estimateDays || estimateMonths)
        {
            double[] known = series.Select((value, t) => value / CalendarFactorAt(t)).ToArray();
            (double[] day, double[] month) = CalendarAdjustment.Estimate(
                known, dates.Take(series.Length).ToArray(), o.SeasonalPeriod, estimateDays, estimateMonths);
            if (estimateDays) _dayOfWeekFactors = day;
            if (estimateMonths) _monthOfYearFactors = month;
        }
    }

    private DateTime[] RowDates(int count)
    {
        TimeSpan? interval = _stlOptions.Interval;
        if (interval is { } given && given <= TimeSpan.Zero)
        {
            throw new ArgumentException($"Interval must be positive, but is {given}.");
        }

        DateTime[] dates = _stlOptions.Dates;
        if (dates.Length == 0)
        {
            if (_stlOptions.StartDate is not { } start)
            {
                throw new ArgumentException("A calendar adjustment needs the dates of the observations. Set Dates, or StartDate and Interval.");
            }

            TimeSpan step = interval ?? TimeSpan.FromDays(1);
            dates = Enumerable.Range(0, count).Select(i => start.AddTicks(checked(step.Ticks * i))).ToArray();
        }

        if (dates.Length < count)
        {
            throw new ArgumentException($"Dates has {dates.Length} entries for {count} observations.");
        }

        for (int i = 1; i < dates.Length; i++)
        {
            if (dates[i] <= dates[i - 1])
            {
                throw new ArgumentException($"Dates must increase, but entry {i} ({dates[i]:d}) does not come after entry {i - 1} ({dates[i - 1]:d}).");
            }
        }

        CalendarAdjustment.Step next = interval is { } length
            ? new CalendarAdjustment.Step(length.Ticks, 0, 0, false)
            : CalendarAdjustment.FindStep(dates);
        _stepTicks = next.Ticks;
        _stepMonths = next.Months;
        _stepDayOfMonth = next.DayOfMonth;
        _stepWorkingDays = next.WorkingDays;
        return dates;
    }

    private double[] CheckedFactors(IEnumerable<T> factors, int count, string option)
    {
        double[] values = factors.Select(NumOps.ToDouble).ToArray();
        if (values.Length != count)
        {
            throw new ArgumentException($"{option} needs {count} factors, but has {values.Length}.");
        }

        foreach (double value in values)
        {
            if (double.IsNaN(value) || double.IsInfinity(value) || value <= 0.0)
            {
                throw new ArgumentException($"The factors in {option} multiply the series and must be positive, but one is {value}. A factor of 1 changes nothing.");
            }
        }

        return values;
    }

    private void ClearCalendar()
    {
        _rowDates = _holidayDates = Array.Empty<long>();
        _dayOfWeekFactors = _monthOfYearFactors = _holidayFactors = Array.Empty<double>();
        _stepTicks = 0;
        _stepMonths = _stepDayOfMonth = 0;
        _stepWorkingDays = false;
        _outliersReplaced = 0;
    }

    // The series with its outliers replaced by the trend and season of a robust decomposition. An outlier is a value whose
    // residual there is far from the others, so a high season or a rising trend is not mistaken for one.
    private double[] WithoutOutliers(double[] series, OutlierDetectionMethod method)
    {
        RunCleveland(ArimaEstimation.ToVector<T>(series), robust: true);
        double[] trend = ArimaEstimation.ToDoubles(_trend), seasonal = ArimaEstimation.ToDoubles(_seasonal);
        int n = series.Length;
        double[] residual = series.Select((value, t) => value - trend[t] - seasonal[t]).ToArray();
        double mean = residual.Average();
        double limit = _stlOptions.ZScoreThreshold * Math.Sqrt(residual.Sum(r => (r - mean) * (r - mean)) / Math.Max(n - 1, 1));
        double[] sorted = residual.OrderBy(r => r).ToArray();
        double q1 = Quantile(sorted, 0.25), q3 = Quantile(sorted, 0.75), reach = _stlOptions.IQRMultiplier * (q3 - q1);
        bool useScore = method != OutlierDetectionMethod.IQR, useQuartiles = method != OutlierDetectionMethod.ZScore;

        var clean = (double[])series.Clone();
        for (int t = 0; t < n; t++)
        {
            bool outlier = (useScore && Math.Abs(residual[t] - mean) > limit)
                || (useQuartiles && (residual[t] < q1 - reach || residual[t] > q3 + reach));
            if (!outlier) continue;
            clean[t] = trend[t] + seasonal[t];
            _outliersReplaced++;
        }

        return clean;
    }

    // Linear between the order statistics, as numpy.quantile.
    private static double Quantile(double[] sorted, double probability)
    {
        double at = probability * (sorted.Length - 1);
        int below = (int)at;
        return below + 1 < sorted.Length ? sorted[below] + (at - below) * (sorted[below + 1] - sorted[below]) : sorted[below];
    }

    private void CheckOptions()
    {
        STLDecompositionOptions<T> o = _stlOptions;
        if (o.SeasonalDegree is not (0 or 1) || o.TrendDegree is not (0 or 1) || o.LowPassDegree is not (0 or 1))
        {
            throw new ArgumentException($"SeasonalDegree, TrendDegree and LowPassDegree must be 0 or 1, but are {o.SeasonalDegree}, {o.TrendDegree} and {o.LowPassDegree}.");
        }

        if (o.SeasonalPeriod < 0 || o.RobustIterations < 0)
        {
            throw new ArgumentException($"SeasonalPeriod and RobustIterations must not be negative, but are {o.SeasonalPeriod} and {o.RobustIterations}.");
        }

        if (o.SeasonalLoessWindow < 1 || o.TrendLoessWindow < 1 || o.LowPassFilterWindowSize < 1 || o.InnerLoopPasses < 1)
        {
            throw new ArgumentException("SeasonalLoessWindow, TrendLoessWindow, LowPassFilterWindowSize and InnerLoopPasses must be positive. "
                + "Leave the last three null to let the seasonal period decide.");
        }

        if (o.SeasonalJump < 1 || o.TrendJump < 1 || o.LowPassJump < 1)
        {
            throw new ArgumentException($"SeasonalJump, TrendJump and LowPassJump must be positive, but are {o.SeasonalJump}, {o.TrendJump} and {o.LowPassJump}.");
        }

        if (o.OutlierDetectionMethod is not null && !(o.ZScoreThreshold > 0.0 && o.IQRMultiplier > 0.0))
        {
            throw new ArgumentException($"ZScoreThreshold and IQRMultiplier must be positive, but are {o.ZScoreThreshold} and {o.IQRMultiplier}.");
        }
    }

    // The differencing polynomial of a series that is not differenced.
    private static readonly double[] NoDifferencing = { 1.0 };

    // The seasonal component at a position counted from the start of training: the fitted one inside training,
    // and past it the last fitted season continued in phase.
    private double SeasonalAt(double[] seasonal, int position)
    {
        int n = seasonal.Length;
        if (position < n)
        {
            return seasonal[position];
        }

        int period = Math.Max(1, Math.Min(_stlOptions.SeasonalPeriod, n));
        return seasonal[n - period + (position - n) % period];
    }

    // Forecasts a seasonally adjusted series that starts where training started, and puts the season back.
    private double[] AdjustedForecast(double[] adjusted, double[] seasonal, int steps)
    {
        var fit = new ArmaFit
        {
            ArLags = Enumerable.Range(1, _adjustedAr.Length).ToArray(),
            Ar = _adjustedAr,
        };
        double[] forecast = ArimaEstimation.ForecastSeries(fit, NoDifferencing, WithoutBaseline(adjusted), steps);
        for (int h = 0; h < steps; h++)
        {
            int position = adjusted.Length + h;
            forecast[h] = (forecast[h] + DeterministicBaselineAt(position) + SeasonalAt(seasonal, position)) * CalendarFactorAt(position);
        }

        return forecast;
    }

    /// <summary>
    /// Evaluates the performance of the trained model on test data.
    /// </summary>
    /// <param name="xTest">The input features matrix for testing.</param>
    /// <param name="yTest">The actual target values for testing.</param>
    /// <returns>A dictionary containing evaluation metrics.</returns>
    /// <exception cref="InvalidOperationException">Thrown when the model has not been trained.</exception>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b>
    /// This method tests how well our model performs by comparing its predictions to actual values.
    /// It calculates two error metrics:
    /// 
    /// - MAE (Mean Absolute Error): The average of the absolute differences between predictions and actual values
    /// - RMSE (Root Mean Squared Error): The square root of the average squared differences, which gives more weight to larger errors
    /// 
    /// Lower values for these metrics indicate better model performance. They help you understand
    /// how accurate your forecasts are likely to be and compare different models or parameter settings.
    /// </para>
    /// </remarks>
    public override Dictionary<string, T> EvaluateModel(Matrix<T> xTest, Vector<T> yTest)
    {
        if (_trend == null || _seasonal == null || _residual == null)
            throw new InvalidOperationException("Model has not been trained.");

        Vector<T> yPred = Predict(xTest);

        Dictionary<string, T> metrics = new Dictionary<string, T>();

        // Calculate Mean Absolute Error (MAE)
        metrics["MAE"] = StatisticsHelper<T>.CalculateMeanAbsoluteError(yTest, yPred);

        // Calculate Root Mean Squared Error (RMSE)
        metrics["RMSE"] = StatisticsHelper<T>.CalculateRootMeanSquaredError(yTest, yPred);

        return metrics;
    }

    /// <summary>
    /// Serializes the model's core parameters to a binary writer.
    /// </summary>
    /// <param name="writer">The binary writer to write to.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b>
    /// Serialization is the process of converting the model's state into a format that can be saved to disk.
    /// This allows you to save a trained model and load it later without having to retrain it.
    /// 
    /// This method saves:
    /// - The STL configuration options (like seasonal period and window sizes)
    /// - The decomposed components (trend, seasonal, and residual)
    /// 
    /// After serializing, you can store the model and later deserialize it to make predictions
    /// or continue analysis without repeating the decomposition process.
    /// </para>
    /// </remarks>


    /// <summary>
    /// Deserializes the model's core parameters from a binary reader.
    /// </summary>
    /// <param name="reader">The binary reader to read from.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b>
    /// Deserialization is the process of loading a previously saved model from disk.
    /// This method reads the model's parameters from a file and reconstructs the model
    /// exactly as it was when it was saved.
    /// 
    /// This allows you to:
    /// - Load a previously trained model without retraining
    /// - Make predictions with consistent results
    /// - Continue analysis from where you left off
    /// 
    /// It's like saving your work in a document and opening it later to continue editing.
    /// </para>
    /// </remarks>


    /// <summary>
    /// Resets the model to its initial state.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This method clears all decomposed components and returns the model to its initial state,
    /// as if it had just been created with the same options but not yet trained.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b>
    /// Resetting a model is like erasing the results of your analysis while keeping the settings.
    /// 
    /// This is useful when you want to:
    /// - Reapply the decomposition to different data
    /// - Try different algorithm types on the same data
    /// - Compare results with different settings
    /// - Start fresh after experimenting
    /// 
    /// For example, you might reset the model after analyzing monthly data to then analyze
    /// daily data with the same settings, or to compare the results of standard versus robust
    /// decomposition approaches on the same dataset.
    /// </para>
    /// </remarks>
    public override void Reset()
    {
        base.Reset();
        ClearCalendar();
        _adjusted = Vector<T>.Empty();
        _adjustedAr = Array.Empty<double>();
        _trend = Vector<T>.Empty();
        _seasonal = Vector<T>.Empty();
        _residual = Vector<T>.Empty();
    }

    /// <summary>
    /// Creates a new instance of the STL decomposition model with the same options.
    /// </summary>
    /// <returns>A new STL decomposition model instance with the same configuration.</returns>
    /// <remarks>
    /// <para>
    /// This method creates a new instance of the STL decomposition model with the same configuration options
    /// as the current instance. The new instance is not trained and will need to be trained on data.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b>
    /// This method creates a fresh copy of your model with the same settings but no results.
    /// 
    /// It's useful when you want to:
    /// - Apply the same decomposition approach to multiple datasets
    /// - Create multiple variations of the model with slight modifications
    /// - Share your model configuration with others
    /// - Preserve your original settings while experimenting with new options
    /// 
    /// Think of it like copying a recipe before making modifications - you keep the original
    /// intact while creating a new version that you can change.
    /// </para>
    /// </remarks>
    protected override IFullModel<T, Matrix<T>, Vector<T>> CreateInstance()
    {
        // Create a new instance with the same options
        return new STLDecomposition<T>(new STLDecompositionOptions<T>(_stlOptions));
    }

    /// <summary>
    /// Gets metadata about the model, including its type, configuration, and information about the decomposed components.
    /// </summary>
    /// <returns>A ModelMetaData object containing information about the model.</returns>
    /// <remarks>
    /// <para>
    /// This method returns detailed metadata about the model, including its type, configuration options,
    /// and information about the decomposed components. This metadata can be used for model selection,
    /// comparison, and documentation.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b>
    /// This method provides a summary of your model's configuration and what it has learned.
    /// 
    /// It includes information like:
    /// - The type of model (STL Decomposition)
    /// - The algorithm used (Standard, Robust, or Fast)
    /// - The seasonal period and window sizes
    /// - Details about the decomposed components (sizes, statistics)
    /// 
    /// This metadata is useful for:
    /// - Comparing different decomposition approaches
    /// - Documenting your analysis process
    /// - Understanding what the model has extracted from your data
    /// - Sharing model information with others
    /// 
    /// Think of it like getting a detailed report card for your decomposition analysis.
    /// </para>
    /// </remarks>
    public override ModelMetadata<T> GetModelMetadata()
    {
        (int seasonalWindow, int trendWindow, int lowPassWindow) = Windows();
        bool robust = _stlOptions.AlgorithmType == STLAlgorithmType.Robust;
        var metadata = new ModelMetadata<T>
        {
            AdditionalInfo = new Dictionary<string, object>
            {
                // Include configuration options
                { "AlgorithmType", _stlOptions.AlgorithmType },
                { "SeasonalPeriod", _stlOptions.SeasonalPeriod },
                { "SeasonalLoessWindow", seasonalWindow },
                { "TrendLoessWindow", trendWindow },
                { "LowPassFilterWindowSize", lowPassWindow },
                { "InnerLoopPasses", ResolvedInnerPasses(robust) },
                { "RobustIterations", _stlOptions.RobustIterations ?? (robust ? 15 : 0) },
                { "DayOfWeekFactors", (double[])_dayOfWeekFactors.Clone() },
                { "MonthOfYearFactors", (double[])_monthOfYearFactors.Clone() },
                { "OutliersReplaced", _outliersReplaced },
            
                // Include information about decomposed components
                { "ComponentsAvailable", _trend != null && _seasonal != null && _residual != null },
                { "ComponentsLength", _trend?.Length ?? 0 },
                { "SeasonalStrength", Convert.ToDouble(CalculateSeasonalStrength()) },
                { "TrendStrength", Convert.ToDouble(CalculateTrendStrength()) }
            },
            ModelDataProvider = () => SerializeForMetadata()
        };

        return metadata;
    }

    /// <summary>
    /// Calculates the seasonal strength of the time series.
    /// </summary>
    /// <returns>A measure of how strong the seasonal pattern is (between 0 and 1).</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b>
    /// Seasonal strength measures how much of the variation in your data is explained by
    /// seasonal patterns. A value close to 1 means seasonality is very important, while
    /// a value close to 0 means seasonality contributes little to the overall pattern.
    /// 
    /// For example:
    /// - Retail sales data might have high seasonal strength (0.8+) due to holiday patterns
    /// - Stock market data might have low seasonal strength (0.2-) as it's influenced more by other factors
    /// 
    /// This metric helps you understand how important the seasonal component is in your data.
    /// </para>
    /// </remarks>
    private T CalculateSeasonalStrength()
    {
        if (_seasonal == null || _residual == null)
            return NumOps.Zero;

        // VECTORIZED: Use Engine addition for seasonal + residual
        Vector<T> seasonalPlusResidual = (Vector<T>)Engine.Add(_seasonal, _residual);

        T varSeasonal = StatisticsHelper<T>.CalculateVariance(_seasonal);
        T varSeasonalPlusResidual = StatisticsHelper<T>.CalculateVariance(seasonalPlusResidual);

        if (NumOps.LessThanOrEquals(varSeasonalPlusResidual, NumOps.Zero))
            return NumOps.Zero;

        T strength = NumOps.Subtract(NumOps.One, NumOps.Divide(StatisticsHelper<T>.CalculateVariance(_residual), varSeasonalPlusResidual));

        // Ensure the value is between 0 and 1
        if (NumOps.LessThan(strength, NumOps.Zero))
            return NumOps.Zero;
        if (NumOps.GreaterThan(strength, NumOps.One))
            return NumOps.One;

        return strength;
    }

    /// <summary>
    /// Calculates the trend strength of the time series.
    /// </summary>
    /// <returns>A measure of how strong the trend pattern is (between 0 and 1).</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b>
    /// Trend strength measures how much of the variation in your data is explained by
    /// the long-term trend. A value close to 1 means the trend is very important, while
    /// a value close to 0 means the trend contributes little to the overall pattern.
    /// 
    /// For example:
    /// - Data showing population growth might have high trend strength (0.9+)
    /// - Data with random fluctuations around a constant value would have low trend strength (0.1-)
    /// 
    /// This metric helps you understand how important the trend component is in your data.
    /// </para>
    /// </remarks>
    private T CalculateTrendStrength()
    {
        if (_trend == null || _residual == null)
            return NumOps.Zero;

        // VECTORIZED: Use Engine addition for seasonal + residual
        Vector<T> detrended;
        if (_seasonal != null)
        {
            detrended = (Vector<T>)Engine.Add(_seasonal, _residual);
        }
        else
        {
            detrended = _residual;
        }

        T varDetrended = StatisticsHelper<T>.CalculateVariance(detrended);
        T varResidual = StatisticsHelper<T>.CalculateVariance(_residual);

        if (NumOps.LessThanOrEquals(varDetrended, NumOps.Zero))
            return NumOps.One;

        T strength = NumOps.Subtract(NumOps.One, NumOps.Divide(varResidual, varDetrended));

        // Ensure the value is between 0 and 1
        if (NumOps.LessThan(strength, NumOps.Zero))
            return NumOps.Zero;
        if (NumOps.GreaterThan(strength, NumOps.One))
            return NumOps.One;

        return strength;
    }

    /// <summary>
    /// Implements the model-specific training logic for STL decomposition.
    /// </summary>
    /// <param name="x">The input features matrix (not used in STL decomposition).</param>
    /// <param name="y">The time series data to decompose.</param>
    /// <exception cref="ArgumentException">Thrown when the time series is too short for the specified seasonal period.</exception>
    /// <remarks>
    /// <para>
    /// This method handles the STL-specific training logic. It validates inputs and delegates to the
    /// appropriate algorithm implementation based on the configured algorithm type.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b>
    /// This is the core method that actually performs the decomposition of your time series into
    /// trend, seasonal, and residual components. It works behind the scenes to:
    ///
    /// 1. Check that your data meets the required conditions (like having enough points)
    /// 2. Choose the right algorithm based on your settings
    /// 3. Break down your data into its components using that algorithm
    ///
    /// The method is called automatically when you train the model, so you don't need to
    /// call it directly. Instead, you interact with the higher-level `Train` method
    /// that handles validation and preparation before calling this method.
    /// </para>
    /// </remarks>
    protected override void TrainCore(Matrix<T> x, Vector<T> y)
    {
        IsTrained = false;
        CheckOptions();

        // Validate that we have enough data for the seasonal period
        if (_stlOptions.SeasonalPeriod > y.Length / 2)
        {
            throw new ArgumentException($"Time series is too short for the specified seasonal period. Need at least {2L * _stlOptions.SeasonalPeriod} observations for seasonal period {_stlOptions.SeasonalPeriod}, but got {y.Length}.", nameof(y));
        }

        int n = y.Length;

        // Initialize component vectors
        _trend = new Vector<T>(n);
        _seasonal = new Vector<T>(n);
        _residual = new Vector<T>(n);

        double[] observed = ArimaEstimation.ToDoubles(y);
        for (int t = 0; t < n; t++)
        {
            if (double.IsNaN(observed[t]) || double.IsInfinity(observed[t]))
            {
                throw new ArgumentException($"STL needs a complete series, but the value at index {t} is missing or infinite.", nameof(y));
            }
        }

        // Divide the calendar effects out, and leave the outliers out of the fit; both are off unless asked for.
        SetUpCalendar(observed);
        double[] series = _rowDates.Length == 0 ? observed : observed.Select((value, t) => value / CalendarFactorAt(t)).ToArray();
        double[] clean = _stlOptions.OutlierDetectionMethod is { } method ? WithoutOutliers(series, method) : series;
        Vector<T> fitted = ArimaEstimation.ToVector<T>(clean);
        switch (_stlOptions.AlgorithmType)
        {
            case STLAlgorithmType.Standard:
                RunCleveland(fitted, robust: false);
                break;
            case STLAlgorithmType.Robust:
                RunCleveland(fitted, robust: true);
                break;
            default:
                throw new ArgumentException($"Unsupported STL algorithm type: {_stlOptions.AlgorithmType}.", nameof(_stlOptions.AlgorithmType));
        }

        // STL's seasonal component is not constrained to sum to zero over the series. An outlier left out of the fit shows in the residual.
        _residual = CalculateResiduals(ArimaEstimation.ToVector<T>(series), _trend, _seasonal);
        if (_trend.Any(IsInvalidValue) || _seasonal.Any(IsInvalidValue) || _residual.Any(IsInvalidValue))
        {
            throw new InvalidOperationException($"The STL decomposition overflowed {typeof(T).Name}. Rescale the series.");
        }

        // The seasonally adjusted series is what gets forecast: a level or a line chosen by the shared baseline, with AR(1)
        // errors, fitted together by exact maximum likelihood. This is statsmodels' STLForecast(y, ARIMA, order=(1, 0, 0),
        // trend='c' or 'ct'). (A separate least-squares coefficient was shrunk when it came close to 1, as it does for
        // most economic series, and the forecast then dropped back to the line at once.)
        double[] adjusted = ArimaEstimation.ToDoubles((Vector<T>)Engine.Subtract(fitted, _seasonal));
        _adjusted = ArimaEstimation.ToVector<T>(adjusted);
        double[] ar = FitBaselineWithArmaErrors(adjusted, 1, 0, null, ArmaFitMaxIterations, ArmaFitTolerance).Ar;
        _adjustedAr = new[] { ar.Length > 0 ? ar[0] : 0.0 };

        // The autoregression is the one coefficient a forecast reads; the components are fitted state, not parameters.
        ModelParameters = ArimaEstimation.ToVector<T>(_adjustedAr);
    }

    /// <summary>
    /// Checks if a value is invalid (NaN or Infinity).
    /// </summary>
    /// <param name="value">The value to check.</param>
    /// <returns>True if the value is NaN or Infinity, false otherwise.</returns>
    private bool IsInvalidValue(T value)
    {
        try
        {
            double doubleValue = Convert.ToDouble(value);
            return double.IsNaN(doubleValue) || double.IsInfinity(doubleValue);
        }
        catch (InvalidCastException)
        {
            // If conversion fails for non-numeric types, assume valid (not invalid)
            // This is expected behavior for types that cannot be converted to double
            return false;
        }
        catch (FormatException)
        {
            // If format conversion fails, assume valid for non-numeric types
            return false;
        }
        catch (OverflowException)
        {
            // If value is too large or small for double, it's invalid
            return true;
        }
    }

    // Predict(history, horizon) is Forecast(history, horizon): PredictSingle does not take a history (it takes one feature row),
    // so the generic recursion, which hands PredictSingle the history, is not this model's history prediction.
    private protected override bool LookbackPredictIsForecast => true;

    /// <summary>
    /// Predicts a single value based on the decomposed components.
    /// </summary>
    /// <param name="input">One row of the feature matrix <c>Predict</c> takes, with as many values as the training feature matrix had columns (for a model trained on a time index, the one time to predict). It is not a history of values: use <c>Forecast(history, steps)</c> for the values after a history.</param>
    /// <returns>The predicted value.</returns>
    /// <exception cref="InvalidOperationException">Thrown when the model has not been trained.</exception>
    /// <remarks>
    /// <para>
    /// This method generates a prediction for a single future time point by combining
    /// the trend and seasonal components from the decomposition.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b>
    /// This method predicts a value for a single future time point by:
    /// 
    /// 1. Using the last known trend value (assuming the trend continues)
    /// 2. Adding the appropriate seasonal pattern for that time point
    /// 
    /// For example, if you're forecasting sales for next January based on historical
    /// monthly data, it would:
    /// - Use the most recent trend level (overall sales level)
    /// - Add the January seasonal effect (how much January typically differs from average)
    /// 
    /// The input vector should contain the forecast horizon (how many steps ahead)
    /// and any other relevant information.
    /// </para>
    /// </remarks>
    public override T PredictSingle(Vector<T> input)
    {
        ValidateFeatureRow(input);
        if (_trend == null || _seasonal == null)
        {
            throw new InvalidOperationException("Model has not been trained. Call Train before making predictions.");
        }

        // One row: the time it asks about.
        return Predict(Matrix<T>.CreateFromVector(input))[0];
    }

    /// <summary>
    /// Analyzes how the seasonal pattern evolves over time.
    /// </summary>
    /// <returns>A vector measuring seasonal pattern changes between consecutive cycles.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b>
    /// This method examines how the seasonal pattern changes from one cycle to the next.
    /// For example, in retail data, it might check if the holiday shopping peak is
    /// getting stronger or weaker over the years.
    /// 
    /// A high change score indicates the seasonal pattern is evolving significantly.
    /// </para>
    /// </remarks>
    private Vector<T> AnalyzeSeasonalEvolution()
    {
        int period = _stlOptions.SeasonalPeriod;
        int cycles = _seasonal.Length / period;

        var changes = new Vector<T>(cycles - 1);
        if (cycles < 2)
        {
            return changes;
        }

        // Euclidean distance between each pair of consecutive cycles in the [cycles, period] grid
        var grid = Tensor<T>.FromVector(_seasonal.GetSubVector(0, cycles * period), new[] { cycles, period }).Cast<double>();
        var next = Engine.TensorSlice(grid, new[] { 1, 0 }, new[] { cycles - 1, period });
        var previous = Engine.TensorSlice(grid, new[] { 0, 0 }, new[] { cycles - 1, period });
        var diff = Engine.TensorSubtract(next, previous);
        var sums = Engine.ReduceSum(Engine.TensorMultiply(diff, diff), new[] { 1 }, keepDims: false);
        return Engine.TensorSqrt(sums).Cast<T>().ToVector();
    }
}
