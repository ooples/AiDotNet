using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;

namespace AiDotNet.TimeSeries;

/// <summary>
/// Represents a Prophet model for time series forecasting.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// The Prophet model is a procedure for forecasting time series data based on an additive model 
/// where non-linear trends are fit with yearly, weekly, and daily seasonality, plus holiday effects.
/// </para>
/// <para><b>For Beginners:</b> Think of the Prophet model as a smart crystal ball for predicting future values 
/// in a series of data points over time. It's like predicting weather, but for any kind of data that changes 
/// over time, such as sales, website traffic, or stock prices. The model looks at past patterns, including 
/// seasonal changes (like how sales might increase during holidays) and overall trends, to make educated 
/// guesses about future values.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// var dateFeatures = new Matrix&lt;double&gt;(new double[,] { { 1.0, 2.0 }, { 3.0, 4.0 }, { 5.0, 6.0 }, { 7.0, 8.0 } });
/// var futureDateFeatures = new Matrix&lt;double&gt;(new double[,] { { 1.0, 2.0 }, { 3.0, 4.0 }, { 5.0, 6.0 }, { 7.0, 8.0 } });
/// var values = new Vector&lt;double&gt;(new double[] { 0.0, 1.0, 0.0, 1.0 });
/// // Create a Prophet-style model for time series with trend and seasonality
/// var options = new ProphetOptions&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;();
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new ProphetModel&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;(options))
///     .Build(dateFeatures, values);
/// Vector&lt;double&gt; forecast = result.Predict(futureDateFeatures);
/// </code>
/// </example>
[ModelDomain(ModelDomain.TimeSeries)]
[ModelCategory(ModelCategory.TimeSeriesModel)]
[ModelCategory(ModelCategory.Bayesian)]
[ModelTask(ModelTask.Forecasting)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Forecasting at Scale", "https://doi.org/10.1080/00031305.2017.1380080", Year = 2018, Authors = "Sean J. Taylor, Benjamin Letham")]
public partial class ProphetModel<T, TInput, TOutput> : TimeSeriesModelBase<T>
{
    /// <summary>
    /// The number of potential trend changepoints laid out across the history when the caller has
    /// not supplied their own.
    /// </summary>
    /// <remarks>
    /// Taylor and Letham's reference implementation uses <c>n_changepoints = 25</c>. It controls how
    /// flexible the piecewise-linear trend is allowed to be: more changepoints fit sharper turns and
    /// risk following noise, fewer produce a stiffer trend.
    /// </remarks>
    private const int DefaultChangepointCount = 25;

    /// <summary>
    /// Stores the configuration options for the Prophet model.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This field holds all user-configurable settings for the model, including seasonal periods,
    /// holidays, changepoint settings, regressor configurations, and optimization parameters.
    /// </para>
    /// <para><b>For Beginners:</b> This is like the model's instruction manual. It contains
    /// all the settings that control how the model works, such as which seasonal patterns to look for,
    /// which holidays to consider, and how the model should learn from your data.
    /// </para>
    /// </remarks>
    private ProphetOptions<T, TInput, TOutput> _prophetOptions;

    /// <summary>
    /// Gets whether parameter optimization succeeded during the most recent training run.
    /// </summary>
    /// <remarks>
    /// When <see cref="ProphetOptions{T, TInput, TOutput}.OptimizeParameters"/> is disabled or optimization fails,
    /// this value is <see langword="false"/>.
    /// </remarks>
    public bool IsOptimized { get; private set; }

    /// <summary>
    /// Represents the overall trend component of the time series.
    /// </summary>
    /// <remarks>
    /// <para>
    /// The trend component captures the long-term increase or decrease in the time series data.
    /// It's one of the fundamental components of the Prophet decomposition.
    /// </para>
    /// <para><b>For Beginners:</b> This is like the main direction your data is heading in over time.
    /// For example, if you're tracking sales over many years, this captures whether sales are generally
    /// increasing, decreasing, or staying flat over the long term, ignoring seasonal ups and downs.
    /// </para>
    /// <para>
    /// The trend follows the paper's piecewise-linear growth model
    /// <c>g(t) = (k + a(t)·delta)·t + (m + a(t)·gamma)</c> with <c>gamma_j = -s_j·delta_j</c>, which is
    /// equivalent to the continuous hinge form <c>g(t) = m + k·t + Σ_j delta_j·max(0, t - s_j)</c>.
    /// </para>
    /// </remarks>
    // Fitted state the parameter vector carries: without the mark the growth rate and offset were missing from
    // GetParameters, so SetParameters could not set the trend and a copy restored from the vector lost it.
    [AiDotNet.Attributes.FittedParameter]
    private T _k;

    /// <summary>The trend offset (intercept) <c>m</c> in <c>g(t) = m + k·t + Σ_j delta_j·max(0, t - s_j)</c>.</summary>
    [AiDotNet.Attributes.FittedParameter]
    private T _m;

    /// <summary>
    /// The per-changepoint rate adjustments <c>delta</c>. Each entry is the change in slope applied from the
    /// corresponding changepoint time onward, giving the trend its piecewise-linear (time-varying) shape.
    /// </summary>
    [AiDotNet.Attributes.FittedParameter]
    private Vector<T> _delta;

    /// <summary>
    /// The changepoint locations <c>s_j</c> (in the same units as the time feature). These are fixed during
    /// fitting (placed uniformly over the first 80% of the training range, or taken from the options) and the
    /// magnitude of each trend change is learned into <see cref="_delta"/>.
    /// </summary>
    [Buffer]
    private Vector<T> _changepointTimes;

    /// <summary>
    /// The seasonal periods actually used by the fit (in time-feature units), captured at training time so
    /// prediction and serialization index <see cref="_seasonalComponents"/> in exactly the same order.
    /// </summary>
    private double[] _effectiveSeasonalPeriods;
    private int _fittedFourierOrder;

    // Files written before the fitted order existed were predicted with the configured one.
    private int FittedFourierOrder => _fittedFourierOrder > 0 ? _fittedFourierOrder : Math.Max(1, _prophetOptions.FourierOrder);

    // The first time of the training series and the spacing of its observations.
    private double _timeStart;
    private double _timeStep = 1.0;

    /// <summary>
    /// Stores the coefficients for all seasonal components.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This vector contains coefficients for the Fourier series representation of all seasonal components.
    /// Each seasonal period (yearly, monthly, weekly, etc.) is represented by multiple sine and cosine terms.
    /// </para>
    /// <para><b>For Beginners:</b> This holds information about repeating patterns in your data.
    /// For example, ice cream sales might go up every summer and down every winter, or website traffic
    /// might be higher on weekends than weekdays. These coefficients help the model capture these
    /// regular patterns at different time scales (daily, weekly, yearly, etc.).
    /// </para>
    /// </remarks>
    [AiDotNet.Attributes.FittedParameter]
    private Vector<T> _seasonalComponents;

    /// <summary>
    /// Stores the effect of each holiday on the time series.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This vector contains coefficients representing how much each defined holiday affects the
    /// time series values. Each element corresponds to a holiday defined in ProphetOptions.Holidays.
    /// </para>
    /// <para><b>For Beginners:</b> This tracks how special days like holidays affect your data.
    /// For example, retail sales might spike before Christmas or drop on certain holidays.
    /// Each number in this list tells the model how much a specific holiday tends to
    /// increase or decrease the values in your data.
    /// </para>
    /// </remarks>
    [AiDotNet.Attributes.FittedParameter]
    private Vector<T> _holidayComponents;

    /// <summary>
    /// Stores the coefficients for additional regressor variables.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This vector contains coefficients for external regressor variables that may influence
    /// the time series but are not part of the core seasonal or trend components.
    /// </para>
    /// <para><b>For Beginners:</b> This holds information about how external factors affect your data.
    /// For example, if you're predicting ice cream sales, temperature might be a regressor because
    /// hot weather leads to more ice cream sales. These numbers tell the model exactly how much
    /// each external factor influences your data.
    /// </para>
    /// </remarks>
    [AiDotNet.Attributes.FittedParameter]
    private Vector<T> _regressors;

    /// <summary>
    /// The anomaly detection threshold computed during training.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> This value determines when a prediction error is large enough
    /// to be considered an anomaly. It's computed from the training data residuals.
    /// </para>
    /// </remarks>
    private T _anomalyThreshold;
    private bool _hasAnomalyThreshold;

    // Files written before the flag existed carry only the threshold, which was zero without a calibration.
    private bool HasAnomalyThreshold => _hasAnomalyThreshold || !NumOps.Equals(_anomalyThreshold, NumOps.Zero);

    /// <summary>
    /// The standard deviation of residuals computed during training.
    /// </summary>
    private T _residualStdDev;

    /// <summary>
    /// The mean of residuals computed during training.
    /// </summary>
    private T _residualMean;

    /// <summary>
    /// Initializes a new instance of the <see cref="ProphetModel{T}"/> class.
    /// </summary>
    /// <param name="options">The options for configuring the Prophet model. If null, default options are used.</param>
    /// <remarks>
    /// <para>
    /// This constructor sets up the Prophet model with the specified options or default options if none are provided.
    /// It initializes all the components of the model, including trend, seasonal components, holiday effects, 
    /// changepoints, and regressors.
    /// </para>
    /// <para><b>For Beginners:</b> This is like setting up your prediction tool. You can customize how it works 
    /// by providing options, or let it use default settings. The model prepares itself to handle different aspects 
    /// of your data, such as overall direction (trend), repeating patterns (seasonal components), special events 
    /// (holidays), sudden changes (changepoints), and other factors that might affect your predictions (regressors).
    /// </para>
    /// </remarks>
    public ProphetModel(ProphetOptions<T, TInput, TOutput>? options = null)
        : base(options ??= new ProphetOptions<T, TInput, TOutput>())
    {
        _prophetOptions = options;

        // Initialize model components (piecewise-linear trend g(t) = m + k*t + sum_j delta_j*max(0, t - s_j))
        _m = NumOps.FromDouble(_prophetOptions.InitialTrendValue);
        _k = NumOps.Zero;
        _delta = new Vector<T>(0);
        _changepointTimes = new Vector<T>(0);
        _effectiveSeasonalPeriods = Array.Empty<double>();
        _seasonalComponents = new Vector<T>(0);
        _holidayComponents = new Vector<T>(_prophetOptions.Holidays.Count);
        _regressors = new Vector<T>(Math.Max(0, _prophetOptions.RegressorCount));

        // Initialize anomaly detection components
        _anomalyThreshold = NumOps.Zero;
        _residualStdDev = NumOps.Zero;
        _residualMean = NumOps.Zero;
    }

    /// <summary>
    /// Fits every component of the decomposable Prophet model to the training data by (ridge-regularized)
    /// least squares / MAP estimation.
    /// </summary>
    /// <param name="x">The input matrix. Column 0 is the time feature; columns 1.. are optional regressors.</param>
    /// <param name="y">The observed target values.</param>
    /// <remarks>
    /// <para>
    /// The additive Prophet model is <c>y(t) = g(t) + s(t) + h(t) + epsilon</c> (Taylor &amp; Letham 2018):
    /// </para>
    /// <list type="bullet">
    /// <item><description>
    /// <b>Trend g(t)</b> — piecewise-linear growth with changepoints:
    /// <c>g(t) = (k + a(t)·delta)·t + (m + a(t)·gamma)</c> with <c>gamma_j = -s_j·delta_j</c> (which keeps
    /// g continuous). This is equivalent to the hinge form <c>g(t) = m + k·t + Σ_j delta_j·max(0, t - s_j)</c>,
    /// which is linear in the parameters <c>[m, k, delta_1..delta_S]</c>.
    /// </description></item>
    /// <item><description>
    /// <b>Seasonality s(t)</b> — a Fourier series per period P:
    /// <c>Σ_{n=1}^{N} (a_n·cos(2πnt/P) + b_n·sin(2πnt/P))</c>, linear in the coefficients <c>a_n, b_n</c>.
    /// </description></item>
    /// <item><description><b>Holidays h(t)</b> and <b>extra regressors</b> — additive indicator/linear terms.</description></item>
    /// </list>
    /// <para>
    /// Because every component is linear in its parameters, the whole model is a single linear regression over
    /// the design matrix <c>[1, t, max(0,t-s_j) …, cos/sin … , holidays … , regressors …]</c>, and the fit is
    /// the maximum a posteriori estimate under Prophet's priors, on Prophet's scales: time runs from 0 to 1 over
    /// the training range and the targets are divided by their range.
    /// </para>
    /// <list type="bullet">
    /// <item><description>The changepoint magnitudes have a Laplace prior of scale <c>ChangePointPriorScale</c>,
    /// which is what makes most of them exactly zero: the trend bends at a few points, not a little at all of
    /// them. Its estimate is found by iteratively reweighted least squares (each pass is a ridge solve whose
    /// penalty on a changepoint is the inverse of its current magnitude).</description></item>
    /// <item><description>The seasonal and holiday coefficients have Normal priors of scale
    /// <c>SeasonalityPriorScale</c> and <c>HolidayPriorScale</c>.</description></item>
    /// <item><description>The offset <c>m</c> and base rate <c>k</c> are not penalised, and the target scale is
    /// its range, so the fit is exactly translation- and scale-equivariant in the targets.</description></item>
    /// </list>
    /// <para>
    /// A plain ridge penalty on unscaled time and targets, which this used, spreads the trend change over every
    /// changepoint and ties the strength of the prior to the units of the data: on the airline passengers
    /// series it forecast two years out with an error of 8.1% where the estimate above has 6.6%.
    /// </para>
    /// <para><b>For Beginners:</b> this is the step where the model actually learns from your data. It writes
    /// the forecast as a sum of simple building blocks (a sloped line that can bend at a few points, repeating
    /// seasonal waves, holiday bumps) and then solves one big "line of best fit" that picks the best strength
    /// for every block at once.</para>
    /// </remarks>
    private void FitLeastSquares(Matrix<T> x, Vector<T> y)
    {
        int n = y.Length;
        double[] time = ArimaEstimation.FirstColumn(x);
        double[] target = ArimaEstimation.ToDoubles(y);

        // --- Time range (places the changepoints and scales time to [0, 1]) ---
        double tMin = double.MaxValue, tMax = double.MinValue;
        foreach (double ti in time)
        {
            if (ti < tMin) tMin = ti;
            if (ti > tMax) tMax = ti;
        }

        if (!(tMax > tMin)) tMax = tMin + 1.0;
        double span = tMax - tMin;

        // Where the training series starts and how far apart its observations are: what Forecast needs to place
        // the steps after a history on the time axis.
        _timeStart = tMin;
        _timeStep = n > 1 ? span / (n - 1) : 1.0;

        // --- Target scale: the range, so a shifted or rescaled series gives the shifted or rescaled fit ---
        double yMin = double.MaxValue, yMax = double.MinValue;
        foreach (double value in target)
        {
            if (value < yMin) yMin = value;
            if (value > yMax) yMax = value;
        }

        double scale = yMax > yMin ? yMax - yMin : 1.0;
        var scaled = new double[n];
        for (int i = 0; i < n; i++) scaled[i] = target[i] / scale;

        // --- Fixed structure of the model (changepoint locations, seasonal periods) ---
        _changepointTimes = BuildChangepointTimes(n, tMin, tMax);
        double[] changepoints = ArimaEstimation.ToDoubles(_changepointTimes);
        int changepointCount = changepoints.Length;

        _effectiveSeasonalPeriods = ComputeEffectiveSeasonalPeriods(span, y);
        _fittedFourierOrder = Math.Max(1, _prophetOptions.FourierOrder);
        int order = _fittedFourierOrder;
        int[] harmonicsPerPeriod = new int[_effectiveSeasonalPeriods.Length];
        int seasonalLen = 0;
        for (int pi = 0; pi < _effectiveSeasonalPeriods.Length; pi++)
        {
            harmonicsPerPeriod[pi] = HarmonicCount(_effectiveSeasonalPeriods[pi], order);
            seasonalLen += 2 * harmonicsPerPeriod[pi];
        }

        int holidayCount = _prophetOptions.Holidays?.Count ?? 0;
        int regressorCount = Math.Max(0, _prophetOptions.RegressorCount);

        // --- Column layout: [m | k | delta(S) | seasonal | holidays | regressors] ---
        int p = 2 + changepointCount + seasonalLen + holidayCount + regressorCount;
        var columns = new double[p][];
        for (int c = 0; c < p; c++) columns[c] = new double[n];

        DateTime?[] dates = Array.Empty<DateTime?>();
        if (holidayCount > 0)
        {
            // Each row's time is converted to a date once, not once per holiday.
            T[] rawTime = x.GetColumn(0).ToArray();
            dates = Array.ConvertAll(rawTime, TryToDate);
        }

        var regressorColumns = new double[regressorCount][];
        for (int r = 0; r < regressorCount; r++)
        {
            regressorColumns[r] = (1 + r) < x.Columns ? ArimaEstimation.ToDoubles(x.GetColumn(1 + r)) : new double[n];
        }

        for (int i = 0; i < n; i++)
        {
            double ti = time[i];
            int col = 0;

            // Offset m and base rate k.
            columns[col++][i] = 1.0;
            columns[col++][i] = (ti - tMin) / span;

            // Changepoint hinges: max(0, t - s_j), which turn k*t into a piecewise-linear trend.
            for (int j = 0; j < changepointCount; j++)
            {
                columns[col++][i] = Math.Max(0.0, (ti - changepoints[j]) / span);
            }

            // Fourier seasonality: cos then sin for each harmonic of each period.
            for (int pi = 0; pi < _effectiveSeasonalPeriods.Length; pi++)
            {
                double period = _effectiveSeasonalPeriods[pi];
                for (int h = 1; h <= harmonicsPerPeriod[pi]; h++)
                {
                    double angle = 2.0 * Math.PI * h / period * ti;
                    columns[col++][i] = Math.Cos(angle);
                    columns[col++][i] = Math.Sin(angle);
                }
            }

            for (int hc = 0; hc < holidayCount; hc++)
            {
                bool onHoliday = dates[i].HasValue
                    && _prophetOptions.Holidays is not null
                    && dates[i] == _prophetOptions.Holidays[hc].Date;
                columns[col++][i] = onHoliday ? 1.0 : 0.0;
            }

            // Extra regressors (columns 1.. of the input).
            for (int r = 0; r < regressorCount; r++)
            {
                columns[col++][i] = regressorColumns[r][i];
            }
        }

        double[] beta = SolveMaximumAPosteriori(columns, scaled, changepointCount, seasonalLen, holidayCount, regressorCount);

        // Unpack the solution into the model's components, back in the units of the data: the trend
        // coefficients were fitted against (t - tMin) / span.
        int idx = 0;
        double offset = beta[idx++] * scale;
        double rate = beta[idx++] * scale / span;
        _k = NumOps.FromDouble(rate);
        _m = NumOps.FromDouble(offset - rate * tMin);

        var delta = new double[changepointCount];
        for (int j = 0; j < changepointCount; j++) delta[j] = beta[idx++] * scale / span;
        _delta = ArimaEstimation.ToVector<T>(delta);

        var seasonal = new double[seasonalLen];
        for (int k = 0; k < seasonalLen; k++) seasonal[k] = beta[idx++] * scale;
        _seasonalComponents = ArimaEstimation.ToVector<T>(seasonal);

        var holidays = new double[holidayCount];
        for (int hc = 0; hc < holidayCount; hc++) holidays[hc] = beta[idx++] * scale;
        _holidayComponents = ArimaEstimation.ToVector<T>(holidays);

        var regressors = new double[regressorCount];
        for (int r = 0; r < regressorCount; r++) regressors[r] = beta[idx++] * scale;
        _regressors = ArimaEstimation.ToVector<T>(regressors);
    }

    // How many reweighting passes the Laplace prior on the changepoints is given; the weights settle in a few.
    private const int ChangepointReweightingPasses = 30;

    /// <summary>
    /// The maximum a posteriori coefficients for the design <paramref name="columns"/>: a Laplace prior on the
    /// changepoint magnitudes (iteratively reweighted least squares), Normal priors on the seasonal and holiday
    /// coefficients, none on the offset and base rate.
    /// </summary>
    /// <remarks>
    /// Each pass solves a penalised least squares problem by QR on the design with one extra row per penalised
    /// coefficient, which stays well conditioned where the normal equations do not. The penalties are in units
    /// of the noise variance, re-estimated from each pass's residuals.
    /// </remarks>
    private double[] SolveMaximumAPosteriori(
        double[][] columns, double[] target, int changepointCount, int seasonalLen, int holidayCount, int regressorCount)
    {
        int p = columns.Length;
        int n = target.Length;
        double changepointScale = Math.Max(1e-8, _prophetOptions.ChangePointPriorScale);
        double seasonalScale = Math.Max(1e-8, _prophetOptions.SeasonalityPriorScale);
        double holidayScale = Math.Max(1e-8, _prophetOptions.HolidayPriorScale);
        const double regressorPenalty = 1e-8; // keeps a constant or collinear regressor column solvable

        var changepointWeights = new double[changepointCount];
        for (int j = 0; j < changepointCount; j++) changepointWeights[j] = 1.0;
        double noise = 1e-3;
        double[] beta = new double[p];
        var penalty = new double[p];
        var augmentedTarget = new double[n + p];
        Array.Copy(target, augmentedTarget, n);
        var augmented = new double[p][];
        for (int c = 0; c < p; c++)
        {
            augmented[c] = new double[n + p];
            Array.Copy(columns[c], augmented[c], n);
        }

        int passes = changepointCount > 0 ? ChangepointReweightingPasses : 2;
        for (int pass = 0; pass < passes; pass++)
        {
            int col = 2;
            for (int j = 0; j < changepointCount; j++) penalty[col++] = noise * changepointWeights[j] / changepointScale;
            for (int k = 0; k < seasonalLen; k++) penalty[col++] = noise / (seasonalScale * seasonalScale);
            for (int hc = 0; hc < holidayCount; hc++) penalty[col++] = noise / (holidayScale * holidayScale);
            for (int r = 0; r < regressorCount; r++) penalty[col++] = regressorPenalty;

            // minimise ||D b - y||^2 + sum_c penalty_c b_c^2: row n + c holds sqrt(penalty_c) in column c.
            for (int c = 0; c < p; c++) augmented[c][n + c] = Math.Sqrt(penalty[c]);

            beta = ArimaEstimation.LeastSquares(augmented, augmentedTarget);

            double residual = 0.0;
            for (int i = 0; i < n; i++)
            {
                double fitted = 0.0;
                for (int c = 0; c < p; c++) fitted += columns[c][i] * beta[c];
                residual += (target[i] - fitted) * (target[i] - fitted);
            }

            noise = Math.Max(residual / Math.Max(n, 1), 1e-12);
            for (int j = 0; j < changepointCount; j++) changepointWeights[j] = 1.0 / (Math.Abs(beta[2 + j]) + 1e-6);
        }

        return beta;
    }

    /// <summary>
    /// Builds the fixed changepoint locations <c>s_j</c>. Uses the user-supplied changepoints when provided,
    /// otherwise places up to 25 of them uniformly over the first 80% of the training time range (the Prophet
    /// default), so the model can bend its trend but not overfit the very end of the series.
    /// </summary>
    private Vector<T> BuildChangepointTimes(int n, double tMin, double tMax)
    {
        var configured = _prophetOptions.Changepoints;
        if (configured != null && configured.Count > 0)
        {
            return new Vector<T>(configured);
        }

        int count = Math.Min(DefaultChangepointCount, Math.Max(0, n - 2));
        if (count <= 0) return new Vector<T>(0);

        // Evenly spaced over the first 80% of the time range: tMin + span · j / count for j = 1..count
        double span = 0.8 * (tMax - tMin);
        var steps = new Tensor<int>(new[] { count }, new Vector<int>(Enumerable.Range(1, count).ToArray())).Cast<T>();
        var fractions = Engine.TensorDivideScalar(steps, NumOps.FromDouble(count));
        return Engine.TensorAddScalar(
            Engine.TensorMultiplyScalar(fractions, NumOps.FromDouble(span)), NumOps.FromDouble(tMin)).ToVector();
    }

    /// <summary>
    /// Determines which seasonal periods to model. Uses the explicit <see cref="ProphetOptions{T, TInput, TOutput}.SeasonalPeriods"/>
    /// when supplied; otherwise falls back to the enabled standard seasonalities (weekly/yearly/daily), keeping
    /// only periods the training window actually covers (at least two full cycles) so seasonality is identifiable.
    /// </summary>
    /// <param name="timeSpan">
    /// The observed span in the SAME units as the periods, <c>tMax - tMin</c>.
    /// </param>
    /// <remarks>
    /// The guard compares durations, not a duration against a row COUNT. SeasonalPeriods are
    /// documented in days, the standard seasonalities are durations in days, and FitLeastSquares
    /// reads column 0 as the time value -- so comparing them against y.Length only coincided with the
    /// right answer for daily-sampled data. Sub-daily OADate input admitted periods the window does
    /// not cover (a week of hourly data is 168 rows but only 7 days, so a yearly period passed a row
    /// count of 168 &gt;= 2 * 365.25 nowhere near a two-cycle span... and conversely 3000 hourly rows
    /// admitted yearly seasonality over 125 days of data), and any coarser scale dropped periods it
    /// did cover.
    ///
    /// The two-cycle threshold now applies to explicit periods as well. One cycle cannot separate a
    /// seasonal term from the trend, so admitting a period the window covers only once reports
    /// seasonality that the data cannot identify.
    /// </remarks>
    private double[] ComputeEffectiveSeasonalPeriods(double timeSpan, Vector<T> y)
    {
        var periods = new List<double>();
        var configured = _prophetOptions.SeasonalPeriods;
        if (configured != null && configured.Count > 0)
        {
            foreach (int period in configured)
            {
                if (period >= 2 && 2.0 * period <= timeSpan) periods.Add(period);
            }
        }
        else
        {
            if (_prophetOptions.WeeklySeasonality && 2 * 7 <= timeSpan) periods.Add(7.0);
            if (_prophetOptions.YearlySeasonality && 2 * 365.25 <= timeSpan) periods.Add(365.25);
            if (_prophetOptions.DailySeasonality && 2 * 24 <= timeSpan) periods.Add(24.0);

            // The calendar periods above assume the time column counts days. A series indexed any other way
            // (months numbered 0, 1, 2, ...) has its cycle at some other length, so the cycle the data shows is
            // added when none of the calendar periods already is that cycle.
            if (_prophetOptions.AutoDetectSeasonality)
            {
                double detected = ArimaEstimation.DetectSeasonalPeriod(ArimaEstimation.ToDoubles(y)) * _timeStep;
                if (detected >= 2.0 * _timeStep && 2.0 * detected <= timeSpan
                    && !periods.Exists(period => Math.Abs(period - detected) <= 0.02 * detected))
                {
                    periods.Add(detected);
                }
            }
        }
        return periods.ToArray();
    }

    /// <summary>
    /// How many Fourier harmonics a period of length <paramref name="period"/> contributes, given a
    /// configured Fourier <paramref name="order"/>.
    /// </summary>
    /// <remarks>
    /// ONE definition, called from both the design-matrix layout and the seasonal evaluation. The
    /// mapping from (period, order) to positions in <c>_seasonalComponents</c> depends on both sites
    /// producing the same count, and serialization stores the periods and the order rather than the
    /// counts, so deserialization reproduces the layout through this formula too. If two copies ever
    /// disagreed, the bounds check in the evaluation would not report it -- it would return a
    /// truncated seasonal term and the model would forecast wrongly with no diagnostic.
    ///
    /// Capped at floor(period / 2) because harmonics above the Nyquist limit of the period are not
    /// separately identifiable, and floored at 1 so a period shorter than 2 still contributes its
    /// fundamental.
    /// </remarks>
    private static int HarmonicCount(double period, int order)
        => Math.Min(order, Math.Max(1, (int)Math.Floor(period / 2.0)));

    /// <summary>
    /// Converts a model time value to its calendar date, or null when it is outside the OLE
    /// Automation date range.
    /// </summary>
    /// <remarks>
    /// Catches only ArgumentException, which is what DateTime.FromOADate raises for an
    /// out-of-range value. The previous IsHoliday caught every exception type, so an out-of-range
    /// holiday index was reported as "not a holiday" and the design matrix silently lost that
    /// column's indicator instead of failing.
    /// </remarks>
    private static DateTime? TryToDate(T t)
    {
        try
        {
            return DateTime.FromOADate(Convert.ToDouble(t)).Date;
        }
        catch (ArgumentException)
        {
            return null;
        }
    }

    /// <summary>
    /// Evaluates the piecewise-linear trend <c>g(t) = m + k·t + Σ_j delta_j·max(0, t - s_j)</c> at a single time.
    /// </summary>
    private T GetTrendComponent(T t)
    {
        T trend = NumOps.Add(_m, NumOps.Multiply(_k, t));
        int count = Math.Min(_delta.Length, _changepointTimes.Length);
        if (count == 0)
        {
            return trend;
        }

        // + Σ_j δ_j · max(0, t - s_j) over the changepoints already passed
        var diff = Tensor<T>.FromVector(Engine.Subtract(Engine.Fill(count, t), _changepointTimes.GetSubVector(0, count)));
        var hinge = Engine.TensorWhere(Engine.TensorGreaterThan(diff, NumOps.Zero), diff, Engine.TensorZerosLike(diff)).ToVector();
        return NumOps.Add(trend, Engine.DotProduct(_delta.GetSubVector(0, count), hinge));
    }

    /// <summary>
    /// Optimizes the model parameters using the specified or default optimizer.
    /// </summary>
    /// <param name="x">The input matrix.</param>
    /// <param name="y">The output vector.</param>
    /// <remarks>
    /// <para>
    /// This method performs the main optimization of the model parameters. It initializes the parameters,
    /// prepares the optimization input data, runs the optimization process, and updates the model parameters
    /// with the optimized values.
    /// </para>
    /// <para><b>For Beginners:</b> This is where the model really learns from the data. It starts with initial
    /// guesses for all its parameters, then uses an optimization algorithm to adjust these parameters to better
    /// fit the data. It's like fine-tuning all the knobs of the model to make its predictions as accurate as possible.
    /// </para>
    /// </remarks>
    private void OptimizeParameters(Matrix<T> x, Vector<T> y)
    {
        int n = x.Rows;
        int p = x.Columns;
        int regressorCount = Math.Max(0, _prophetOptions.RegressorCount);

        if (regressorCount > 0 && regressorCount > Math.Max(0, p - 1))
        {
            throw new ArgumentException(
                $"RegressorCount ({regressorCount}) exceeds available input columns ({p}). The input matrix must include time plus regressors.",
                nameof(x));
        }

        if (_regressors == null || _regressors.Length != regressorCount)
        {
            _regressors = new Vector<T>(regressorCount);
        }

        // Use the user-defined optimizer if provided, otherwise use LFGSOptimizer as default
        var optimizer = _prophetOptions.Optimizer ?? new LBFGSOptimizer<T, Matrix<T>, Vector<T>>(this);

        // Prepare the optimization input data
        var inputData = new OptimizationInputData<T, Matrix<T>, Vector<T>>()
        {
            XTrain = x,
            YTrain = y,
            XValidation = x,
            YValidation = y,
            XTest = x,
            YTest = y
        };

        // Run optimization
        var result = optimizer.Optimize(inputData);

        // The best solution's vector is in the parameter manifest's layout (GetParameters), which SetParameters
        // distributes; ApplyParameters reads GetCurrentState's layout, a different order and length.
        var optimizedParameters = (result.BestSolution as IParameterizable<T, Matrix<T>, Vector<T>>)?.GetParameters();
        if (optimizedParameters != null && optimizedParameters.Length > 0)
        {
            SetParameters(optimizedParameters);
        }
    }

    /// <summary>
    /// Predicts output values for the given input matrix.
    /// </summary>
    /// <param name="input">The input matrix to make predictions for.</param>
    /// <returns>A vector of predicted values.</returns>
    /// <remarks>
    /// <para>
    /// This method generates predictions for each row in the input matrix by calling PredictSingle for each row.
    /// </para>
    /// <para><b>For Beginners:</b> This method takes a bunch of input data and produces predictions for each piece
    /// of that data. It's like running many individual predictions all at once.
    /// </para>
    /// </remarks>
    public override Vector<T> Predict(Matrix<T> input)
    {
        return TimeSeriesEngineOps<T>.PredictRows(input, PredictSingle);
    }

    /// <summary>
    /// Predicts a single output value for the given input vector.
    /// </summary>
    /// <param name="x">The input vector to make a prediction for.</param>
    /// <returns>The predicted value.</returns>
    /// <remarks>
    /// <para>
    /// This method combines all components of the Prophet model (trend, seasonal, holiday, changepoint, and regressor effects)
    /// to produce a single prediction.
    /// </para>
    /// <para><b>For Beginners:</b> This method makes a prediction for a single point in time. It adds up all the
    /// different effects our model has learned (like overall trends, seasonal patterns, holiday effects, and so on)
    /// to come up with a final prediction.
    /// </para>
    /// </remarks>
    private T PredictSingleInternal(Vector<T> x)
    {
        // y(t) = g(t) + s(t) + h(t) + regressors. The trend g(t) already includes the changepoint
        // (piecewise-linear) effect, so there is no separate changepoint term to add here.
        T prediction = GetTrendComponent(x[0]);
        prediction = NumOps.Add(prediction, GetSeasonalComponent(x));
        prediction = NumOps.Add(prediction, GetHolidayComponent(x));
        prediction = NumOps.Add(prediction, GetRegressorEffect(x));

        return prediction;
    }

    /// <summary>
    /// Calculates the seasonal component of the time series for a given input vector.
    /// </summary>
    /// <param name="x">The input vector containing the time index.</param>
    /// <returns>The calculated seasonal component.</returns>
    /// <remarks>
    /// <para>
    /// This method computes the seasonal effect using Fourier series for each seasonal period defined in the model options.
    /// It combines sine and cosine terms to represent cyclical patterns in the data.
    /// </para>
    /// <para><b>For Beginners:</b> This method calculates how much the prediction should be adjusted based on seasonal patterns.
    /// For example, it might account for weekly or yearly cycles in your data. It uses mathematical functions (sine and cosine)
    /// to create smooth, repeating patterns that match the seasonality in your data.
    /// </para>
    /// </remarks>
    private T GetSeasonalComponent(Vector<T> x)
    {
        T seasonal = NumOps.Zero;
        if (_effectiveSeasonalPeriods == null || _seasonalComponents == null || _seasonalComponents.Length == 0)
        {
            return seasonal;
        }

        T t = x[0]; // The time value is the first element of x.
        int order = FittedFourierOrder;
        int idx = 0;

        for (int pi = 0; pi < _effectiveSeasonalPeriods.Length; pi++)
        {
            double period = _effectiveSeasonalPeriods[pi];
            int harmonics = HarmonicCount(period, order);
            for (int h = 1; h <= harmonics; h++)
            {
                if (idx + 1 >= _seasonalComponents.Length) return seasonal;
                T angle = NumOps.Multiply(NumOps.FromDouble(2.0 * Math.PI * h / period), t);
                seasonal = NumOps.Add(seasonal, NumOps.Multiply(_seasonalComponents[idx], MathHelper.Cos(angle)));
                idx++;
                seasonal = NumOps.Add(seasonal, NumOps.Multiply(_seasonalComponents[idx], MathHelper.Sin(angle)));
                idx++;
            }
        }

        return seasonal;
    }

    /// <summary>
    /// Calculates the holiday component of the time series for a given input vector.
    /// </summary>
    /// <param name="x">The input vector containing the date information.</param>
    /// <returns>The calculated holiday component.</returns>
    /// <remarks>
    /// <para>
    /// This method checks if the current date is a holiday and returns the corresponding holiday effect.
    /// It assumes that only one holiday can occur on a given day.
    /// </para>
    /// <para><b>For Beginners:</b> This method adjusts the prediction based on whether the current date is a holiday.
    /// Holidays often have unique patterns that differ from regular days, so this helps the model account for those special days.
    /// </para>
    /// </remarks>
    private T GetHolidayComponent(Vector<T> x)
    {
        // No holidays, or a time that is not a calendar date (an index, a forecast step): no holiday effect.
        if (_prophetOptions.Holidays is null || _prophetOptions.Holidays.Count == 0 || _holidayComponents.Length == 0)
        {
            return NumOps.Zero;
        }

        DateTime? current = TryToDate(x[0]); // The date is the first element of x
        if (!current.HasValue)
        {
            return NumOps.Zero;
        }

        // Assume only one holiday per day: the first matching holiday contributes
        DateTime date = current.Value;
        int holiday = _prophetOptions.Holidays.FindIndex(h => date == h.Date);
        return holiday >= 0 && holiday < _holidayComponents.Length ? _holidayComponents[holiday] : NumOps.Zero;
    }

    /// <summary>
    /// Forecasts the steps that follow a history.
    /// </summary>
    /// <param name="history">
    /// The series so far, taken to start where the training series started and to be spaced as it was; only its
    /// length is used, to find where on the time axis the forecast begins.
    /// </param>
    /// <param name="steps">The number of steps to forecast.</param>
    /// <returns>The model's value at each of the next <paramref name="steps"/> times.</returns>
    /// <remarks>
    /// <para>
    /// This model is a curve over time (trend, seasonality, holidays), not a recursion over past values, so a
    /// forecast is the curve read at the times after the history. The base forecast built lag features from the
    /// history and passed a past value where this model expects a time.
    /// </para>
    /// <para><b>For Beginners:</b> Give the series you trained on and how many steps you want; you get the
    /// model's values for the steps right after it.</para>
    /// </remarks>
    /// <exception cref="InvalidOperationException">
    /// The model is not trained, or it was trained with extra regressors, whose future values a history does not
    /// give; call <see cref="Predict"/> with the future times and regressor values instead.
    /// </exception>
    public override Vector<T> Forecast(Vector<T> history, int steps)
    {
        if (!IsTrained)
        {
            throw new InvalidOperationException("The model must be trained before forecasting.");
        }

        if (history == null)
        {
            throw new ArgumentNullException(nameof(history), "History cannot be null.");
        }

        if (steps <= 0)
        {
            throw new ArgumentException("Number of forecast steps must be positive.", nameof(steps));
        }

        if (_regressors.Length > 0)
        {
            throw new InvalidOperationException(
                $"This model was trained with {_regressors.Length} extra regressor(s). A forecast needs their future " +
                "values, which a history does not give; call Predict with the future times and regressor values.");
        }

        var times = new double[steps];
        for (int h = 0; h < steps; h++) times[h] = _timeStart + _timeStep * (history.Length + h);
        var input = Tensor<T>.FromVector(ArimaEstimation.ToVector<T>(times)).Reshape(steps, 1).ToMatrix();
        return Predict(input);
    }

    /// <summary>
    /// Calculates the regressor effect of the time series for a given input vector.
    /// </summary>
    /// <param name="x">The input vector containing the regressor values.</param>
    /// <returns>The calculated regressor effect.</returns>
    /// <remarks>
    /// <para>
    /// This method computes the combined effect of all regressors on the prediction.
    /// Regressors are external factors that can influence the time series.
    /// </para>
    /// <para><b>For Beginners:</b> Regressors are additional pieces of information that can help explain changes in your data.
    /// For example, if you're predicting ice cream sales, temperature could be a regressor because it affects how much ice cream people buy.
    /// This method calculates how all these extra factors combine to influence the prediction.
    /// </para>
    /// </remarks>
    private T GetRegressorEffect(Vector<T> x)
    {
        T _regressorEffect = NumOps.Zero;

        // Assume regressors start from the second element of x
        if (_regressors.Length > 0)
        {
            _regressorEffect = NumOps.Add(_regressorEffect,
                Engine.DotProduct(_regressors, x.GetSubVector(1, _regressors.Length)));
        }

        return _regressorEffect;
    }

    /// <summary>
    /// Calculates the total size of the model's state vector.
    /// </summary>
    /// <returns>The size of the state vector.</returns>
    /// <remarks>
    /// <para>
    /// This method determines the total number of parameters in the model, including trend, seasonal components,
    /// holiday components, changepoint, and regressors.
    /// </para>
    /// <para><b>For Beginners:</b> This method counts how many different pieces of information the model is using to make predictions.
    /// It's like counting all the ingredients in a recipe. This count helps the model know how much information it needs to keep track of.
    /// </para>
    /// </remarks>
    private int GetStateSize()
    {
        // [m, k] + delta(changepoints) + seasonal + holiday + regressors
        return 2 + _delta.Length + _seasonalComponents.Length + _holidayComponents.Length + _regressors.Length;
    }

    /// <summary>
    /// Retrieves the current state of the model as a vector.
    /// </summary>
    /// <returns>A vector representing the current state of the model.</returns>
    /// <remarks>
    /// <para>
    /// This method collects all current parameter values into a single vector, including trend, seasonal components,
    /// holiday components, changepoint, and regressors.
    /// </para>
    /// <para><b>For Beginners:</b> This method gathers all the current settings of the model into one list.
    /// It's like taking a snapshot of the model at a specific moment. This is useful for saving the model's state
    /// or for certain types of calculations that need all the model's information at once.
    /// </para>
    /// </remarks>
    private Vector<T> GetCurrentState()
    {
        // [m, k, delta(changepoints), seasonal, holiday, regressors] (GetStateSize elements)
        return Vector<T>.Concatenate(
            new Vector<T>(new[] { _m, _k }), _delta, _seasonalComponents, _holidayComponents, _regressors);
    }

    /// <summary>
    /// Evaluates the performance of the Prophet model on a test dataset.
    /// </summary>
    /// <param name="xTest">The input matrix containing the test features.</param>
    /// <param name="yTest">The vector containing the true target values for the test set.</param>
    /// <returns>A dictionary containing various performance metrics.</returns>
    /// <remarks>
    /// <para>
    /// This method calculates several common regression metrics to assess the model's performance:
    /// - Mean Absolute Error (MAE): Measures the average magnitude of errors in the predictions.
    /// - Mean Squared Error (MSE): Measures the average squared difference between predictions and actual values.
    /// - Root Mean Squared Error (RMSE): The square root of MSE, providing a metric in the same units as the target variable.
    /// - R-squared (R2): Represents the proportion of variance in the dependent variable that is predictable from the independent variable(s).
    /// </para>
    /// <para><b>For Beginners:</b> This method helps us understand how well our model is performing. 
    /// It compares the model's predictions to the actual values we know are correct, and calculates 
    /// several numbers that tell us how close our predictions are:
    /// - MAE: On average, how far off are our predictions? (in the same units as our data)
    /// - MSE: Similar to MAE, but punishes big mistakes more (in squared units)
    /// - RMSE: Like MSE, but back in the original units of our data
    /// - R2: How much of the changes in our data does our model explain? (from 0 to 1, where 1 is perfect)
    /// 
    /// These numbers help us decide if our model is good enough or if we need to improve it.
    /// </para>
    /// </remarks>
    public override Dictionary<string, T> EvaluateModel(Matrix<T> xTest, Vector<T> yTest)
    {
        Vector<T> predictions = Predict(xTest);
        Dictionary<string, T> metrics = new Dictionary<string, T>();

        // Mean Absolute Error (MAE)
        metrics["MAE"] = StatisticsHelper<T>.CalculateMeanAbsoluteError(yTest, predictions);

        // Mean Squared Error (MSE)
        metrics["MSE"] = StatisticsHelper<T>.CalculateMeanSquaredError(yTest, predictions);

        // Root Mean Squared Error (RMSE)
        metrics["RMSE"] = StatisticsHelper<T>.CalculateRootMeanSquaredError(yTest, predictions);

        // R-squared (R2)
        metrics["R2"] = StatisticsHelper<T>.CalculateR2(yTest, predictions);

        return metrics;
    }

    /// <summary>
    /// Serializes the core components of the Prophet model.
    /// </summary>
    /// <param name="writer">The BinaryWriter to write the serialized data to.</param>
    /// <remarks>
    /// <para>
    /// This method writes the model's parameters and options to a binary stream. It includes the trend,
    /// seasonal components, holiday components, changepoint, regressors, and various model options.
    /// </para>
    /// <para><b>For Beginners:</b> This method saves all the important parts of our model to a file.
    /// It's like taking a snapshot of the model's current state, including all the patterns it has learned.
    /// This allows us to save our trained model and use it later without having to retrain it.
    /// </para>
    /// </remarks>


    /// <summary>
    /// Deserializes the core components of the Prophet model.
    /// </summary>
    /// <param name="reader">The BinaryReader to read the serialized data from.</param>
    /// <remarks>
    /// <para>
    /// This method reads the model's parameters and options from a binary stream. It reconstructs
    /// the trend, seasonal components, holiday components, changepoint, regressors, and various model options.
    /// </para>
    /// <para><b>For Beginners:</b> This method loads a previously saved model from a file.
    /// It's like restoring a snapshot of the model's state, including all the patterns it had learned.
    /// This allows us to use a trained model without having to retrain it every time we want to use it.
    /// </para>
    /// </remarks>


    /// <summary>
    /// Core implementation of the training logic for the Prophet model.
    /// </summary>
    /// <param name="x">The input features matrix.</param>
    /// <param name="y">The target vector containing the values to be predicted.</param>
    /// <remarks>
    /// <para>
    /// This protected method contains the actual implementation of the training process.
    /// It's called by the public Train method and handles the core training logic.
    /// </para>
    /// <para><b>For Beginners:</b> This is where the real learning happens for the model.
    /// The method carefully validates your data, then initializes the model components
    /// (like trend and seasonal patterns), and finally optimizes all the parameters to
    /// best fit your data. If anything goes wrong during this process, it provides clear
    /// error messages to help you understand and fix the issue.
    /// </para>
    /// <para>
    /// If <see cref="ProphetOptions{T, TInput, TOutput}.OptimizeParameters"/> is enabled, the model will attempt
    /// parameter optimization. If optimization fails, training continues using the initial parameter estimates,
    /// a warning is emitted via <see cref="System.Diagnostics.Trace"/>, and <see cref="IsOptimized"/> remains
    /// <see langword="false"/>.
    /// </para>
    /// </remarks>
    protected override void TrainCore(Matrix<T> x, Vector<T> y)
    {
        // Validate inputs
        if (x == null)
        {
            throw new ArgumentNullException(nameof(x), "Input matrix cannot be null");
        }

        if (y == null)
        {
            throw new ArgumentNullException(nameof(y), "Target vector cannot be null");
        }

        if (x.Rows != y.Length)
        {
            throw new ArgumentException($"Input matrix rows ({x.Rows}) must match target vector length ({y.Length})");
        }

        if (x.Rows == 0)
        {
            throw new ArgumentException("Cannot train on empty dataset");
        }

        // Fit every component (piecewise-linear trend, Fourier seasonality, holidays, regressors)
        // to the (t, y) training pairs by ridge-regularized least squares / MAP estimation.
        FitLeastSquares(x, y);

        int n = y.Length;
        Matrix<T> states = new Matrix<T>(n, GetStateSize());

        SyncModelParametersFromState();

        IsOptimized = false;
        if (_prophetOptions.OptimizeParameters)
        {
            try
            {
                OptimizeParameters(x, y);
                IsOptimized = true;
            }
            catch (InvalidOperationException ex)
            {
                System.Diagnostics.Trace.TraceWarning($"[ProphetModel] Parameter optimization failed; using initial estimates. {ex}");
            }
            catch (ArgumentException ex)
            {
                System.Diagnostics.Trace.TraceWarning($"[ProphetModel] Parameter optimization failed; using initial estimates. {ex}");
            }
            catch (ArithmeticException ex)
            {
                System.Diagnostics.Trace.TraceWarning($"[ProphetModel] Parameter optimization failed; using initial estimates. {ex}");
            }
        }

        // Store final state for future reference
        states.SetRow(n - 1, GetCurrentState());

        // Compute residual statistics if anomaly detection or prediction intervals are enabled
        // _residualStdDev is needed for both features
        if (_prophetOptions.EnableAnomalyDetection || _prophetOptions.ComputePredictionIntervals)
        {
            ComputeAnomalyThresholdFromTraining(x, y);
            _hasAnomalyThreshold = true;
        }
    }

    /// <summary>
    /// Computes the anomaly detection threshold from training data residuals.
    /// </summary>
    /// <param name="x">The training input matrix.</param>
    /// <param name="y">The training target vector.</param>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method calculates what counts as "normal" variation in your data
    /// by looking at how far off the model's predictions were during training. The threshold is computed
    /// so that only unusually large prediction errors get flagged as anomalies.
    /// </para>
    /// </remarks>
    private void ComputeAnomalyThresholdFromTraining(Matrix<T> x, Vector<T> y)
    {
        // Compute predictions for training data
        Vector<T> predictions = TimeSeriesEngineOps<T>.PredictRows(x, PredictFittedRow);

        if (y.Length == 0)
        {
            _residualMean = NumOps.Zero;
            _residualStdDev = NumOps.One;
            _anomalyThreshold = NumOps.FromDouble(_prophetOptions.AnomalyThresholdSigma);
            return;
        }

        // Mean and standard deviation of the absolute residuals (one per observation), summed in double
        var fitted = predictions.Length == y.Length ? predictions : predictions.Slice(0, y.Length);
        (_residualMean, _residualStdDev) = AbsoluteResidualStatistics((Vector<T>)Engine.Subtract(y, fitted));

        // If std dev is zero (all residuals are the same), use a small default
        if (NumOps.Equals(_residualStdDev, NumOps.Zero))
        {
            _residualStdDev = NumOps.FromDouble(0.001);
        }

        // Threshold = mean + (sigma * stddev)
        _anomalyThreshold = NumOps.Add(
            _residualMean,
            NumOps.Multiply(NumOps.FromDouble(_prophetOptions.AnomalyThresholdSigma), _residualStdDev)
        );
    }

    private void SyncModelParametersFromState()
    {
        base.ApplyParameters(GetCurrentState());
    }

    /// <inheritdoc />
    protected override void ApplyParameters(Vector<T> parameters)
    {
        if (parameters == null)
        {
            throw new ArgumentNullException(nameof(parameters), "Parameters vector cannot be null.");
        }

        int expectedLength = GetStateSize();
        if (parameters.Length != expectedLength)
        {
            throw new ArgumentException($"Expected {expectedLength} parameters, but got {parameters.Length}.", nameof(parameters));
        }

        // Layout must match GetCurrentState: [m, k, delta(changepoints), seasonal, holiday, regressors].
        int index = 0;
        _m = parameters[index++];
        _k = parameters[index++];

        // Written into the existing component vectors, in layout order
        foreach (var component in new[] { _delta, _seasonalComponents, _holidayComponents, _regressors })
        {
            parameters.AsSpan().Slice(index, component.Length).CopyTo(component.AsWritableSpan());
            index += component.Length;
        }

        base.ApplyParameters(parameters);
    }

    /// <summary>
    /// Re-derives Prophet's internal state after a restore has written the parameter vector.
    /// </summary>
    /// <remarks>
    /// This was a SetParameters override that called ApplyParameters and nothing else, which meant
    /// it replaced the base's distribution rather than following it. OnParametersRestored is the
    /// hook the base calls AFTER the vector has been distributed, so the redistribution still
    /// happens and the fold above it is no longer bypassed.
    /// </remarks>
    protected override void OnParametersRestored()
    {
        base.OnParametersRestored();

        // The registry has already written every component (m, k, the changepoint deltas and times, the
        // seasonal, holiday and regressor coefficients) from the manifest-ordered vector. Re-reading that vector
        // as GetCurrentState's [m, k, delta, ...] layout threw on its different length, so SetParameters failed
        // on every trained model. The model always registers components (m, k and the fitted vectors), so
        // SetParameters always distributes through the registry and nothing is left to apply here.
    }


    /// <summary>
    /// Predicts a single value based on the input vector.
    /// </summary>
    /// <param name="input">One row of the feature matrix <c>Predict</c> takes: the time to predict, followed by the values of the extra regressors at that time (at least 1 + RegressorCount values).</param>
    /// <returns>The predicted value for the given input.</returns>
    /// <remarks>
    /// <para>
    /// This method generates a prediction for a single input vector by combining the effects
    /// of trend, seasonality, holidays, changepoints, and regressors as learned during training.
    /// </para>
    /// <para><b>For Beginners:</b> This is the method that makes a prediction for a single point in time.
    /// It takes all the patterns the model has learned (trends, seasons, holiday effects, etc.)
    /// and combines them to predict what value we should expect at the given time point.
    /// 
    /// The input vector should contain:
    /// - Time information (typically the first element)
    /// - Any additional regressor values that the model was trained with
    /// </para>
    /// </remarks>
    public override T PredictSingle(Vector<T> input)
    {
        // Validate the input
        if (input == null)
        {
            throw new ArgumentNullException(nameof(input), "Input vector cannot be null");
        }

        // Check if model has been trained
        if (!IsTrained)
        {
            throw new InvalidOperationException("Model must be trained before making predictions");
        }

        return PredictFittedRow(input);
    }

    // Calibration runs after fitting, before Train marks the public prediction API available.
    private T PredictFittedRow(Vector<T> input)
    {
        // Check if input has the right dimensions
        int expectedLength = 1 + _prophetOptions.RegressorCount; // Time plus regressors
        if (input.Length < expectedLength)
        {
            throw new ArgumentException(
                $"Input vector length ({input.Length}) is too short. Expected at least {expectedLength} elements: the time to predict followed by {_prophetOptions.RegressorCount} regressor value(s).",
                nameof(input));
        }

        // Use the private implementation to make the actual prediction
        T prediction = PredictSingleInternal(input);

        // Apply any post-processing logic if needed
        if (_prophetOptions.ApplyTransformation)
        {
            prediction = _prophetOptions.TransformPrediction(prediction);
        }

        return prediction;
    }

    /// <summary>
    /// Gets metadata about the model, including its type, parameters, and configuration.
    /// </summary>
    /// <returns>A ModelMetaData object containing information about the model.</returns>
    /// <remarks>
    /// <para>
    /// This method provides detailed information about the model's configuration, learned parameters,
    /// and operational statistics. It's useful for model versioning, comparison, and documentation.
    /// </para>
    /// <para><b>For Beginners:</b> This method creates a detailed report card about the model.
    /// It includes information about how the model was set up and what it learned during training.
    /// This is useful for:
    /// - Keeping track of different models you've created
    /// - Comparing models to see which one works better
    /// - Documenting what your model does for other people to understand
    /// - Saving the model's configuration for future reference
    /// </para>
    /// </remarks>
    public override ModelMetadata<T> GetModelMetadata()
    {
        var metadata = new ModelMetadata<T>
        {
            AdditionalInfo = []
        };

        // Add basic information
        metadata.AdditionalInfo["ModelName"] = "Prophet Time Series Model";
        metadata.AdditionalInfo["Version"] = "1.0";

        // Add trend information (piecewise-linear: offset m, base rate k)
        metadata.AdditionalInfo["TrendOffset"] = Convert.ToDouble(_m);
        metadata.AdditionalInfo["TrendRate"] = Convert.ToDouble(_k);

        // Add seasonal information
        metadata.AdditionalInfo["SeasonalPeriodCount"] = _prophetOptions.SeasonalPeriods.Count;
        for (int i = 0; i < _prophetOptions.SeasonalPeriods.Count; i++)
        {
            metadata.AdditionalInfo[$"SeasonalPeriod_{i}"] = _prophetOptions.SeasonalPeriods[i];
        }
        metadata.AdditionalInfo["FourierOrder"] = IsTrained ? FittedFourierOrder : _prophetOptions.FourierOrder;
        metadata.AdditionalInfo["SeasonalComponentsCount"] = _seasonalComponents.Length;

        // Add holiday information
        metadata.AdditionalInfo["HolidayCount"] = _prophetOptions.Holidays.Count;
        metadata.AdditionalInfo["HolidayComponentsCount"] = _holidayComponents.Length;

        // Add changepoint information (number of trend rate-adjustments fitted)
        metadata.AdditionalInfo["ChangepointCount"] = _delta.Length;

        // Add regressor information
        metadata.AdditionalInfo["RegressorCount"] = _prophetOptions.RegressorCount;
        if (_prophetOptions.RegressorCount > 0 && _regressors != null)
        {
            int shown = Math.Min(_prophetOptions.RegressorCount, _regressors.Length);
            foreach (var (coefficient, i) in _regressors.Take(shown).Select((coefficient, i) => (coefficient, i)))
            {
                metadata.AdditionalInfo[$"RegressorCoefficient_{i}"] = Convert.ToDouble(coefficient);
            }
        }

        // Include optimizer information if available
        if (_prophetOptions.Optimizer != null)
        {
            metadata.AdditionalInfo["OptimizerType"] = _prophetOptions.Optimizer.GetType().Name;
        }

        // Add model state size
        metadata.AdditionalInfo["StateSize"] = GetStateSize();

        // Include serialized model data
        // Deferred: the metadata object already exists here, so this is the
        // SetModelDataProvider form of ModelDataProvider = () => ... (#2096).
        metadata.SetModelDataProvider(() => SerializeForMetadata());

        return metadata;
    }

    /// <summary>
    /// Creates a new instance of the Prophet model with the same options.
    /// </summary>
    /// <returns>A new instance of the Prophet model.</returns>
    /// <remarks>
    /// <para>
    /// This method creates a fresh copy of the model with the same configuration options
    /// but without any trained parameters. It's used for creating new models with similar configurations.
    /// </para>
    /// <para><b>For Beginners:</b> This method makes a fresh copy of the model with the same settings,
    /// but without any of the learned information. It's like creating a new recipe book with the same 
    /// instructions but no completed recipes yet. This is useful when you want to:
    /// - Train the same type of model on different data
    /// - Create multiple similar models for comparison
    /// - Start over with the same configuration but different training
    /// </para>
    /// </remarks>
    protected override IFullModel<T, Matrix<T>, Vector<T>> CreateInstance()
    {
        // Every setting is copied, and the lists are the copy's own.
        var newOptions = TimeSeriesRegressionOptions<T>.CopyForModel(_prophetOptions);

        // Deep copy seasonal periods
        newOptions.SeasonalPeriods = [.. _prophetOptions.SeasonalPeriods];

        // Deep copy holidays
        newOptions.Holidays = [.. _prophetOptions.Holidays];

        // Deep copy changepoints
        newOptions.Changepoints = [.. _prophetOptions.Changepoints];

        // Create a new instance with the copied options
        return new ProphetModel<T, TInput, TOutput>(newOptions);
    }

    /// <summary>
    /// Computes the average seasonal effect for JIT approximation.
    /// </summary>
    private T ComputeAverageSeasonalEffect()
    {
        T avgEffect = NumOps.Zero;
        int fourierTerms = FittedFourierOrder * 2;

        // Compute average over all Fourier terms
        // Average contribution of sin/cos terms is approximately 0.5 * coefficient
        int terms = Math.Min(fourierTerms, _seasonalComponents.Length);
        if (terms > 0)
        {
            avgEffect = NumOps.Add(avgEffect,
                Engine.Sum(Engine.Multiply(_seasonalComponents.GetSubVector(0, terms), NumOps.FromDouble(0.5))));
        }

        return avgEffect;
    }

    /// <summary>
    /// Computes the average holiday effect for JIT approximation.
    /// </summary>
    private T ComputeAverageHolidayEffect()
    {
        if (_holidayComponents == null || _holidayComponents.Length == 0)
            return NumOps.Zero;

        T sum = Engine.Sum(_holidayComponents);

        // Average holiday effect weighted by probability of holiday
        // Assumes holidays are relatively rare (approx 10-15 days per year)
        T holidayProbability = NumOps.FromDouble(15.0 / 365.0);
        return NumOps.Multiply(NumOps.Divide(sum, NumOps.FromDouble(_holidayComponents.Length)), holidayProbability);
    }

    /// <summary>
    /// Computes the average changepoint effect for JIT approximation.
    /// </summary>
    private T ComputeAverageChangepointEffect()
    {
        // For JIT, approximate the cumulative changepoint (piecewise-linear) effect at an average time
        // as half the sum of the fitted per-changepoint rate adjustments.
        if (_delta == null || _delta.Length == 0)
            return NumOps.Zero;

        T sum = Engine.Sum(_delta);

        return NumOps.Multiply(sum, NumOps.FromDouble(0.5));
    }

    /// <summary>
    /// Detects anomalies in a time series by comparing predictions to actual values.
    /// </summary>
    /// <param name="x">The input matrix containing time indices and any regressors.</param>
    /// <param name="y">The actual time series values.</param>
    /// <returns>A boolean array where true indicates an anomaly at that position.</returns>
    /// <remarks>
    /// <para>
    /// This method uses the Prophet model to predict each point in the time series based on
    /// trend, seasonality, holidays, and regressors, then flags points where the prediction error
    /// exceeds the anomaly threshold computed during training.
    /// </para>
    /// <para><b>For Beginners:</b> This method identifies unusual data points by comparing
    /// what actually happened to what the model predicted should happen, accounting for trends,
    /// seasons, and holidays.
    ///
    /// Prophet is particularly good at detecting contextual anomalies - values that are unusual
    /// given the current context. For example:
    /// - A high sales value in July that would be normal in December might be flagged
    /// - A normal weekday value occurring on a holiday might be flagged
    ///
    /// The result tells you which points are unusual enough to warrant investigation.
    /// </para>
    /// </remarks>
    /// <exception cref="InvalidOperationException">
    /// Thrown when the model hasn't been trained or anomaly detection wasn't enabled.
    /// </exception>
    public bool[] DetectAnomalies(Matrix<T> x, Vector<T> y)
    {
        if (!IsTrained)
        {
            throw new InvalidOperationException("Model must be trained before detecting anomalies.");
        }

        if (!_prophetOptions.EnableAnomalyDetection || !HasAnomalyThreshold)
        {
            throw new InvalidOperationException("Anomaly detection was not enabled during training. " +
                "Set EnableAnomalyDetection = true in ProphetOptions and retrain the model.");
        }

        var scores = ComputeAnomalyScores(x, y);
        return TimeSeriesEngineOps<T>.GreaterThan(scores, _anomalyThreshold);
    }

    /// <summary>
    /// Computes anomaly scores for each point in a time series.
    /// </summary>
    /// <param name="x">The input matrix containing time indices and any regressors.</param>
    /// <param name="y">The actual time series values.</param>
    /// <returns>A vector of anomaly scores (absolute prediction errors) for each point.</returns>
    /// <remarks>
    /// <para>
    /// The anomaly score is the absolute difference between the actual value and the predicted value.
    /// The predicted value accounts for trend, seasonality, holidays, and regressor effects,
    /// so the score represents how much the actual value deviates from the contextual expectation.
    /// </para>
    /// <para><b>For Beginners:</b> This method tells you exactly how unusual each point is,
    /// considering all the patterns Prophet has learned:
    /// - A score of 0 means the value matched the prediction perfectly
    /// - Higher scores mean the value was more unexpected
    ///
    /// Unlike simple anomaly detection that just looks at absolute values, Prophet considers:
    /// - Is this value unusual for this time of year?
    /// - Is this value unusual for this day of the week?
    /// - Is this value unusual given the overall trend?
    /// - Is this value unusual for a holiday/non-holiday?
    /// </para>
    /// </remarks>
    /// <exception cref="InvalidOperationException">Thrown when the model hasn't been trained.</exception>
    public Vector<T> ComputeAnomalyScores(Matrix<T> x, Vector<T> y)
    {
        if (!IsTrained)
        {
            throw new InvalidOperationException("Model must be trained before computing anomaly scores.");
        }

        if (x.Rows != y.Length)
        {
            throw new ArgumentException($"Input rows ({x.Rows}) must match target length ({y.Length}).");
        }

        // Get predictions for all points
        Vector<T> predictions = Predict(x);
        return Engine.Abs(Engine.Subtract(y, predictions.GetSubVector(0, y.Length)));
    }

    /// <summary>
    /// Detects anomalies and returns detailed information about each detected anomaly.
    /// </summary>
    /// <param name="x">The input matrix containing time indices and any regressors.</param>
    /// <param name="y">The actual time series values.</param>
    /// <returns>A list of tuples containing (index, actual value, predicted value, score) for each anomaly.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method not only tells you which points are anomalies,
    /// but also provides context to help you understand why:
    /// - Index: The position of the anomaly in the time series
    /// - Actual: What the value actually was
    /// - Predicted: What Prophet expected based on trends, seasons, and holidays
    /// - Score: How far off the prediction was
    ///
    /// The difference between Actual and Predicted tells you the direction of the anomaly:
    /// - Actual > Predicted: Unexpectedly high value
    /// - Actual &lt; Predicted: Unexpectedly low value
    /// </para>
    /// </remarks>
    public List<(int Index, T Actual, T Predicted, T Score)> DetectAnomaliesDetailed(Matrix<T> x, Vector<T> y)
    {
        if (!IsTrained)
        {
            throw new InvalidOperationException("Model must be trained before detecting anomalies.");
        }

        if (!_prophetOptions.EnableAnomalyDetection || !HasAnomalyThreshold)
        {
            throw new InvalidOperationException("Anomaly detection was not enabled during training.");
        }

        Vector<T> predictions = Predict(x).GetSubVector(0, y.Length);
        var scores = Engine.Abs(Engine.Subtract(y, predictions));
        var flagged = TimeSeriesEngineOps<T>.GreaterThan(scores, _anomalyThreshold);
        return TimeSeriesEngineOps<T>.SelectFlagged(y, predictions, scores, flagged, 0);
    }

    /// <summary>
    /// Gets the current anomaly detection threshold.
    /// </summary>
    /// <returns>The anomaly threshold computed during training.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> This tells you the cutoff value used to decide whether
    /// a prediction error is large enough to be an anomaly. Values with scores above this
    /// threshold are considered anomalies.
    /// </para>
    /// </remarks>
    public T GetAnomalyThreshold()
    {
        if (!_prophetOptions.EnableAnomalyDetection || !HasAnomalyThreshold)
        {
            throw new InvalidOperationException("Anomaly detection was not enabled during training.");
        }
        return _anomalyThreshold;
    }

    /// <summary>
    /// Sets a custom anomaly detection threshold.
    /// </summary>
    /// <param name="threshold">The new threshold value.</param>
    /// <remarks>
    /// <para><b>For Beginners:</b> If the automatic threshold is flagging too many or too few
    /// anomalies, you can set your own:
    /// - Higher threshold = fewer anomalies detected (only extreme values)
    /// - Lower threshold = more anomalies detected (more sensitive)
    ///
    /// Tip: Look at the scores from ComputeAnomalyScores to decide on a good threshold
    /// for your specific use case.
    /// </para>
    /// </remarks>
    public void SetAnomalyThreshold(T threshold)
    {
        _anomalyThreshold = threshold;
        _hasAnomalyThreshold = true;
    }

    /// <inheritdoc/>
    protected override void RegisterState(AiDotNet.Models.ModelStateRegistry<T> state)
    {
        base.RegisterState(state);
        // A file saved before the flag existed must not inherit a previous fit's threshold.
        state.ResetWhenAbsent("ProphetModel._hasAnomalyThreshold", () =>
        {
            _hasAnomalyThreshold = false;
            _anomalyThreshold = NumOps.Zero;
        });
        state.ResetWhenAbsent("ProphetModel._fittedFourierOrder", () => _fittedFourierOrder = 0);
    }

    /// <inheritdoc/>
    public override void Reset()
    {
        base.Reset();
        _hasAnomalyThreshold = false;
        _anomalyThreshold = _residualMean = _residualStdDev = NumOps.Zero;
    }

    /// <summary>
    /// Computes prediction intervals for future forecasts.
    /// </summary>
    /// <param name="x">The input matrix for forecasting.</param>
    /// <returns>A tuple containing (predictions, lower bounds, upper bounds).</returns>
    /// <remarks>
    /// <para>
    /// Prediction intervals provide uncertainty bounds around the point predictions.
    /// Points outside these intervals are likely anomalies. The width of the interval
    /// is controlled by the PredictionIntervalWidth option.
    /// </para>
    /// <para><b>For Beginners:</b> Instead of just getting a single predicted value,
    /// this method gives you a range where the actual value is likely to fall:
    /// - Lower bound: The low end of the expected range
    /// - Upper bound: The high end of the expected range
    ///
    /// If an actual value falls outside this range, it's probably an anomaly.
    /// For example, if the predicted range for sales is $800-$1200 and actual sales were $2000,
    /// that's clearly unusual.
    /// </para>
    /// </remarks>
    public (Vector<T> Predictions, Vector<T> LowerBound, Vector<T> UpperBound) PredictWithIntervals(Matrix<T> x)
    {
        if (!IsTrained)
        {
            throw new InvalidOperationException("Model must be trained before making predictions.");
        }

        // Check that residual statistics were computed during training
        if (NumOps.Equals(_residualStdDev, NumOps.Zero))
        {
            throw new InvalidOperationException(
                "Prediction intervals require residual statistics. " +
                "Enable ComputePredictionIntervals or EnableAnomalyDetection in ProphetOptions before training.");
        }

        Vector<T> predictions = Predict(x);

        // Calculate z-score from confidence level using inverse normal CDF
        // For confidence level c, z = Φ^(-1)((1 + c) / 2)
        // Examples: 95% → 1.96, 90% → 1.645, 80% → 1.28
        T probability = NumOps.Divide(
            NumOps.Add(NumOps.One, NumOps.FromDouble(_prophetOptions.PredictionIntervalWidth)),
            NumOps.FromDouble(2.0));
        T zScore = StatisticsHelper<T>.CalculateInverseNormalCDF(probability);

        T halfWidth = NumOps.Multiply(zScore, _residualStdDev);
        var halfWidths = Engine.Fill(predictions.Length, halfWidth);
        Vector<T> lowerBound = Engine.Subtract(predictions, halfWidths);
        Vector<T> upperBound = Engine.Add(predictions, halfWidths);

        return (predictions, lowerBound, upperBound);
    }
}
