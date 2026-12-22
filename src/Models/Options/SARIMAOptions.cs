using AiDotNet.Attributes;

namespace AiDotNet.Models.Options;

/// <summary>
/// Configuration options for Seasonal Autoregressive Integrated Moving Average (SARIMA) models,
/// which extend ARIMA models to incorporate seasonal components in time series data.
/// </summary>
/// <typeparam name="T">The data type used in matrix operations for the time series model.</typeparam>
/// <remarks>
/// <para>
/// SARIMA (Seasonal Autoregressive Integrated Moving Average) is a sophisticated time series forecasting model 
/// that extends the ARIMA (Autoregressive Integrated Moving Average) framework to handle seasonal patterns in data. 
/// It is particularly useful for time series that exhibit both trend and seasonality, such as monthly sales data, 
/// quarterly economic indicators, or daily web traffic with weekly patterns. The model is denoted as 
/// SARIMA(p,d,q)(P,D,Q)m, where p, d, q are the non-seasonal parameters (autoregressive order, differencing order, 
/// and moving average order), P, D, Q are the corresponding seasonal parameters, and m is the seasonal period. 
/// This class provides configuration options for all these parameters, allowing fine-tuning of the SARIMA model 
/// to best capture the specific characteristics of the time series being analyzed.
/// </para>
/// <para><b>For Beginners:</b> SARIMA helps predict future values in time series data that has seasonal patterns.
/// 
/// Time series data shows how values change over time, like:
/// - Monthly sales figures
/// - Daily temperature readings
/// - Quarterly company earnings
/// 
/// Many time series have seasonal patterns:
/// - Retail sales spike during holidays
/// - Ice cream consumption increases in summer
/// - Energy usage follows daily and yearly cycles
/// 
/// SARIMA is designed to capture both:
/// - The overall trend in your data
/// - The repeating seasonal patterns
/// 
/// It does this by combining:
/// - Regular ARIMA components that handle short-term patterns and trends
/// - Seasonal components that handle repeating patterns at fixed intervals
/// 
/// This class lets you configure exactly how the SARIMA model analyzes your time series data,
/// including how many past values to consider and how to handle seasonality.
/// </para>
/// </remarks>
public class SARIMAOptions<T> : TimeSeriesRegressionOptions<T>
{
    /// <summary>Initializes a new instance with the SARIMA defaults.</summary>
    public SARIMAOptions()
    {
    }

    /// <summary>Initializes a new instance as a copy of <paramref name="other"/>, with every setting copied.</summary>
    /// <param name="other">The options to copy.</param>
    /// <exception cref="ArgumentNullException"><paramref name="other"/> is null.</exception>
    public SARIMAOptions(SARIMAOptions<T> other)
        : base(other ?? throw new ArgumentNullException(nameof(other)))
    {
        P = other.P;
        D = other.D;
        Q = other.Q;
        ExogenousCount = other.ExogenousCount;
        SeasonalP = other.SeasonalP;
        SeasonalD = other.SeasonalD;
        AutoDetectSeasonality = other.AutoDetectSeasonality;
        SeasonalQ = other.SeasonalQ;
        MaxIterations = other.MaxIterations;
        Tolerance = other.Tolerance;
    }

    /// <summary>
    /// Gets or sets the autoregressive order (p) of the non-seasonal component.
    /// </summary>
    /// <value>A non-negative integer, defaulting to 1.</value>
    /// <remarks>
    /// <para>
    /// The autoregressive order (p) determines how many lagged observations are included in the model. It 
    /// represents the number of past time points that directly influence the current value. A higher p value 
    /// allows the model to capture more complex autocorrelation patterns but increases the risk of overfitting 
    /// and computational complexity. The default value of 1 means that the model includes the influence of the 
    /// immediately preceding observation, which is sufficient for many time series with simple autocorrelation 
    /// structures. For time series with more complex dependencies on past values, a higher p value might be 
    /// appropriate. Model selection techniques like AIC (Akaike Information Criterion) or BIC (Bayesian Information 
    /// Criterion) are often used to determine the optimal p value.
    /// </para>
    /// <para><b>For Beginners:</b> This setting controls how many previous time points directly influence the current prediction.
    /// 
    /// The P value determines:
    /// - How many past observations the model uses to predict the current value
    /// - How directly the model captures the relationship between current and past values
    /// 
    /// The default value of 1 means:
    /// - The model considers the immediate previous value (t-1) when predicting the current value (t)
    /// - This works well for many simple time series
    /// 
    /// Think of it like this:
    /// - P=1: Today's temperature depends on yesterday's temperature
    /// - P=2: Today's temperature depends on both yesterday's and the day before's temperatures
    /// - P=3: Extends this pattern to three previous days
    /// 
    /// When to adjust this value:
    /// - Increase it (to 2, 3, etc.) when you believe values depend on multiple previous time points
    /// - Keep it low (0 or 1) for simpler patterns or to avoid overfitting with limited data
    /// 
    /// For example, in stock price prediction, a P value of 2 or 3 might capture short-term momentum
    /// effects where recent price movements influence current price changes.
    /// </para>
    /// </remarks>
    [PaperDefault(1, Source = "statsmodels 0.15.0, SARIMAX: order=(1, 0, 0), seasonal_order=(0, 0, 0, 0)")]
    public int P { get; set; } = 1;

    /// <summary>
    /// Gets or sets the differencing order, or -1 to let the model choose it from the data.
    /// </summary>
    /// <value>The order, 0 or more, or -1 to choose it from the data. Default is 0, as statsmodels.</value>
    /// <remarks>
    /// <para>
    /// With -1, the series is differenced while the KPSS test rejects level stationarity at 5%, at most twice (the rule of R's <c>forecast::ndiffs</c>), after any seasonal difference has been taken. Any value of 0 or more is used exactly as given; 0 means no differencing of this kind.
    /// This setting covers only the regular order: <see cref="SeasonalD"/> is
    /// settled separately, so pin both to fix the differencing completely. The order the fit used is reported
    /// in the model metadata.
    /// </para>
    /// <para><b>For Beginners:</b> Differencing subtracts from each value the one before it, which removes a trend. Set -1 and the model works out whether
    /// it is needed. Leave it at 0 for none, or set 1 when you already know the series needs it.</para>
    /// </remarks>
    [PaperDefault(0, Source = "statsmodels 0.15.0, SARIMAX: order=(1, 0, 0), seasonal_order=(0, 0, 0, 0)")]
    public int D { get; set; } = 0;

    /// <summary>
    /// Gets or sets the moving average order (q) of the non-seasonal component.
    /// </summary>
    /// <value>The MA order, 0 by default, as statsmodels' SARIMAX.</value>
    /// <remarks>
    /// <para>
    /// The moving average order (q) determines how many lagged forecast errors are included in the model. It 
    /// represents the number of past random shocks (unexpected events or innovations) that influence the current 
    /// value. A higher q value allows the model to capture more complex patterns in the residuals but increases 
    /// the risk of overfitting and computational complexity. A value of 1 means that the model includes 
    /// the influence of the immediately preceding forecast error, which is sufficient for many time series with 
    /// simple error structures. For time series with more complex error patterns, a higher q value might be 
    /// appropriate. As with the autoregressive order, model selection techniques like AIC or BIC are often used 
    /// to determine the optimal q value.
    /// </para>
    /// <para><b>For Beginners:</b> This setting controls how the model handles unexpected events or shocks in your data.
    /// 
    /// The Q value determines:
    /// - How many past "surprises" or errors influence the current prediction
    /// - How the model accounts for unexpected events that caused previous predictions to be off
    /// 
    /// A value of 1 means:
    /// - The model considers the most recent prediction error when making new predictions
    /// - This helps adjust for recent unexpected events
    /// 
    /// Think of it like this:
    /// - Q=1: If yesterday's weather was unexpectedly rainy, today's forecast adjusts for that surprise
    /// - Q=2: Adjusts for surprises from both yesterday and the day before
    /// - Q=3: Extends this pattern to three previous days
    /// 
    /// When to adjust this value:
    /// - Increase it when unexpected events have lingering effects over multiple time periods
    /// - Keep it low when shocks to the system are quickly absorbed
    /// 
    /// For example, in retail sales, a Q value of 2 might help account for how unexpected events
    /// (like a promotion or supply shortage) affect sales for a couple of periods afterward.
    /// </para>
    /// </remarks>
    [PaperDefault(0, Source = "statsmodels 0.15.0, SARIMAX: order=(1, 0, 0), seasonal_order=(0, 0, 0, 0)")]
    public int Q { get; set; } = 0;

    /// <summary>
    /// Gets or sets the seasonal autoregressive order (P) of the model.
    /// </summary>
    /// <value>The seasonal AR order, 0 by default, as statsmodels' SARIMAX.</value>
    /// <remarks>
    /// <para>
    /// The seasonal autoregressive order (P) determines how many seasonally lagged observations are included in 
    /// the model. It represents the number of past seasonal time points that directly influence the current value. 
    /// For example, with monthly data and a seasonal period of 12, a P value of 1 means that the value from the 
    /// same month in the previous year influences the current value. A higher P value allows the model to capture 
    /// more complex seasonal autocorrelation patterns but increases the risk of overfitting and computational 
    /// complexity. A value of 1 is sufficient for many seasonal time series with simple seasonal 
    /// autocorrelation structures. For time series with more complex seasonal dependencies, a higher P value 
    /// might be appropriate.
    /// </para>
    /// <para><b>For Beginners:</b> This setting controls how previous seasons influence the current prediction.
    /// 
    /// The SeasonalP value determines:
    /// - How many previous seasonal periods directly influence the current value
    /// - How the model captures year-over-year (or season-over-season) patterns
    /// 
    /// A value of 1 means:
    /// - The model considers the same time point from the previous season
    /// - For monthly data with 12-month seasonality, January 2023 is influenced by January 2022
    /// 
    /// Think of it like this:
    /// - SeasonalP=1: This month's sales depend on the same month last year
    /// - SeasonalP=2: This month's sales depend on the same month from both last year and two years ago
    /// 
    /// When to adjust this value:
    /// - Increase it when you believe multiple previous seasons influence the current season
    /// - Keep it at 1 for most seasonal patterns, as one previous season is often sufficient
    /// 
    /// For example, in tourism data, a SeasonalP of 1 would capture how summer tourism this year
    /// is related to summer tourism last year.
    /// </para>
    /// </remarks>
    [PaperDefault(0, Source = "statsmodels 0.15.0, SARIMAX: order=(1, 0, 0), seasonal_order=(0, 0, 0, 0)")]
    public int SeasonalP { get; set; } = 0;

    /// <summary>
    /// Gets or sets the seasonal differencing order, or -1 to let the model choose it from the data.
    /// </summary>
    /// <value>The order, 0 or more, or -1 to choose it from the data. Default is 0, as statsmodels.</value>
    /// <remarks>
    /// <para>
    /// With -1, one seasonal difference is taken when the seasonal pattern is strong (seasonal strength above 0.64, the rule of R's <c>forecast::nsdiffs</c>). Any value of 0 or more is used exactly as given; 0 means no differencing of this kind.
    /// This setting covers only the seasonal order: <see cref="D"/> is
    /// settled separately, so pin both to fix the differencing completely. The order the fit used is reported
    /// in the model metadata.
    /// </para>
    /// <para><b>For Beginners:</b> Differencing subtracts from each value the value one full season earlier (the same month last year), which removes a repeating yearly pattern. Set -1 and the model works out whether
    /// it is needed. Leave it at 0 for none, or set 1 when you already know the series needs it.</para>
    /// </remarks>
    [PaperDefault(0, Source = "statsmodels 0.15.0, SARIMAX: order=(1, 0, 0), seasonal_order=(0, 0, 0, 0)")]
    public int SeasonalD { get; set; } = 0;

    /// <summary>
    /// Gets or sets the seasonal moving average order (Q) of the model.
    /// </summary>
    /// <value>The seasonal MA order, 0 by default, as statsmodels' SARIMAX.</value>
    /// <remarks>
    /// <para>
    /// The seasonal moving average order (Q) determines how many seasonally lagged forecast errors are included in 
    /// the model. It represents the number of past seasonal random shocks that influence the current value. For 
    /// example, with monthly data and a seasonal period of 12, a Q value of 1 means that the forecast error from 
    /// the same month in the previous year influences the current value. A higher Q value allows the model to 
    /// capture more complex seasonal error patterns but increases the risk of overfitting and computational 
    /// complexity. A value of 1 is sufficient for many seasonal time series with simple seasonal error 
    /// structures. For time series with more complex seasonal error patterns, a higher Q value might be appropriate.
    /// </para>
    /// <para><b>For Beginners:</b> This setting controls how unexpected seasonal events influence the current prediction.
    /// 
    /// The SeasonalQ value determines:
    /// - How many past seasonal "surprises" or errors influence the current prediction
    /// - How the model accounts for unexpected events that happened in previous seasons
    /// 
    /// A value of 1 means:
    /// - The model considers the prediction error from the same time in the previous season
    /// - For monthly data, an unexpected spike last December affects this December's prediction
    /// 
    /// Think of it like this:
    /// - SeasonalQ=1: If last Christmas had unexpectedly high sales, this Christmas's forecast adjusts for that
    /// - SeasonalQ=2: Adjusts for surprises from both last Christmas and the Christmas before that
    /// 
    /// When to adjust this value:
    /// - Increase it when seasonal shocks have effects that persist across multiple years
    /// - Keep it at 1 for most cases, as one seasonal period is often sufficient
    /// 
    /// For example, in energy consumption data, a SeasonalQ of 1 would help account for how an
    /// unusually cold winter last year might inform predictions for this winter.
    /// </para>
    /// </remarks>
    [PaperDefault(0, Source = "statsmodels 0.15.0, SARIMAX: order=(1, 0, 0), seasonal_order=(0, 0, 0, 0)")]
    public int SeasonalQ { get; set; } = 0;

    /// <summary>
    /// Gets or sets the maximum number of iterations for the parameter estimation algorithm.
    /// </summary>
    /// <value>A positive integer, defaulting to 1000.</value>
    /// <remarks>
    /// <para>
    /// This property specifies the maximum number of iterations allowed for the numerical optimization algorithm 
    /// used to estimate the SARIMA model parameters. SARIMA models are typically fitted using maximum likelihood 
    /// estimation, which requires an iterative optimization procedure. This parameter prevents the algorithm from 
    /// running indefinitely in cases where convergence is difficult to achieve. The default value of 1000 is 
    /// sufficient for most applications to achieve convergence. However, for particularly complex models or 
    /// difficult datasets, more iterations may be required. Conversely, for simpler models or when approximate 
    /// solutions are acceptable, fewer iterations may be sufficient. If the algorithm reaches this maximum without 
    /// converging according to the Tolerance criterion, it will return the best solution found so far, possibly 
    /// with a warning.
    /// </para>
    /// <para><b>For Beginners:</b> This setting limits how long the algorithm will try to find the best model parameters.
    /// 
    /// SARIMA uses an iterative process to find the optimal parameters:
    /// - It starts with initial estimates and gradually improves them
    /// - Each iteration refines the parameters to better fit your data
    /// - The process continues until the improvements become very small or the maximum iterations is reached
    /// 
    /// The default value of 1000 means:
    /// - The algorithm will try up to 1000 rounds of refinement
    /// - This is usually more than enough for most time series
    /// - If it reaches this limit without converging, it returns the best solution found so far
    /// 
    /// When to adjust this value:
    /// - Increase it (e.g., to 2000 or 5000) for complex seasonal patterns or if you get convergence warnings
    /// - Decrease it (e.g., to 500) when you need faster results and approximate solutions are acceptable
    /// 
    /// For example, when fitting a SARIMA model to complex economic data with multiple seasonal
    /// patterns, you might need to increase this value to ensure the algorithm finds the optimal solution.
    /// </para>
    /// </remarks>
    public int MaxIterations { get; set; } = 1000;

    /// <summary>
    /// Gets or sets the convergence tolerance for the parameter estimation algorithm.
    /// </summary>
    /// <value>The search stops when no coefficient can change the log-likelihood per observation by more than this per unit. Default is 1e-8, as statsmodels.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> A larger value (such as 1e-5) stops the search earlier with slightly less exact
    /// coefficients. The default is precise enough that a smaller one rarely changes a forecast.</para>
    /// </remarks>
    public double Tolerance { get; set; } = 1e-8;

    /// <summary>
    /// Gets or sets how many input columns after the first are regressors of the series (statsmodels' <c>exog</c>).
    /// </summary>
    /// <value>0 by default: the input holds only the time.</value>
    /// <remarks>
    /// <para>The series is then a regression on those columns with errors that follow this model, all estimated together.
    /// Every regressor value must be present, and a forecast needs the regressors of each step up to it.</para>
    /// <para><b>For Beginners:</b> Use this when something you know in advance drives the series, such as price or
    /// temperature. Column 0 stays the time; put the drivers in the columns after it.</para>
    /// </remarks>
    public int ExogenousCount { get; set; } = 0;

    /// <summary>
    /// Gets or sets whether a seasonal period is looked for when <c>SeasonalPeriod</c> is 0.
    /// </summary>
    /// <value><c>false</c> (the default) to treat a period of 0 as no seasonality; <c>true</c> to detect the period from the data.</value>
    /// <remarks>
    /// <para>The period is the lag at which the autocorrelation of the differenced series peaks, when that peak is
    /// strong and the series holds at least three full cycles.</para>
    /// <para>A <c>SeasonalPeriod</c> of 2 or more is used as given.</para>
    /// <para><b>For Beginners:</b> If you know the length of the cycle, set <c>SeasonalPeriod</c> to it (12 for monthly data
    /// with a yearly pattern). If you do not, turn this on and the model looks for one.</para>
    /// </remarks>
    public bool AutoDetectSeasonality { get; set; } = false;
}
