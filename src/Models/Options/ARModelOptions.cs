using AiDotNet.Attributes;

namespace AiDotNet.Models.Options;

/// <summary>
/// Configuration options for the AR (AutoRegressive) time series forecasting model.
/// </summary>
/// <typeparam name="T">The data type of the time series values.</typeparam>
/// <remarks>
/// <para>
/// The AR model is a statistical approach for analyzing and forecasting time series data. It predicts future values
/// based on a linear combination of previous values in the time series.
/// </para>
/// <para><b>For Beginners:</b> An AutoRegressive (AR) model is one of the simplest methods for predicting future values 
/// in a time series (data collected over time, like daily temperatures or monthly sales). It works on the principle that 
/// future values can be predicted by looking at past values. Think of it like predicting tomorrow's weather primarily based 
/// on what the weather has been like for the past few days. Unlike more complex models like ARMA or ARIMA, the AR model 
/// focuses solely on the relationship between current values and previous values, without considering prediction errors 
/// or trends.</para>
/// </remarks>
[AiDotNet.Attributes.PaperDefault(nameof(Trend), AiDotNet.Enums.AutoRegressiveTrend.Constant, Source = "Box, Jenkins & Reinsel (2015), Ch. 3: stationary AR fits around a constant mean")]
public class ARModelOptions<T> : TimeSeriesRegressionOptions<T>
{
    /// <summary>
    /// Creates the options with the reference implementation's defaults: a constant and no
    /// trend, as statsmodels' <c>AutoReg(trend='c', seasonal=False)</c>.
    /// </summary>
    public ARModelOptions()
    {
        Trend = AiDotNet.Enums.AutoRegressiveTrend.Constant;
    }

    /// <summary>
    /// Gets or sets the order of the AutoRegressive (AR) component.
    /// </summary>
    /// <value>The AR order, defaulting to 1.</value>
    /// <remarks>
    /// <para>
    /// The AR order specifies how many previous time steps are used to predict the current value.
    /// For example, AROrder=1 means the model uses only the immediately preceding value.
    /// </para>
    /// <para><b>For Beginners:</b> This controls how many past data points the model looks at to make predictions.
    /// With the default value of 1, the model only considers what happened in the previous time period. If you set it to 2,
    /// it would look at the last two time periods, and so on. Think of it like predicting tomorrow's sales based on
    /// today's sales (AROrder=1) versus considering both today and yesterday (AROrder=2). Higher values can capture more complex
    /// patterns but might make the model unnecessarily complicated for simple data.</para>
    /// </remarks>
    public int AROrder { get; set; } = 1;

    /// <summary>
    /// Gets or sets whether a repeating seasonal pattern is looked for when <c>SeasonalPeriod</c> is 0.
    /// </summary>
    /// <value><c>true</c> to detect the period from the data; <c>false</c> (the default) to fit no seasonal pattern
    /// unless <c>SeasonalPeriod</c> names one.</value>
    /// <remarks>
    /// <para>When a period is found or given, the model fits one level per position in the cycle (a seasonal
    /// dummy per month, for monthly data with a yearly cycle), as statsmodels <c>AutoReg(seasonal=True)</c> does,
    /// and keeps them only when they improve the fit by more than their cost (BIC).</para>
    /// <para><b>For Beginners:</b> Sales that peak every December have a seasonal pattern with period 12. Switched on,
    /// the model finds such a pattern by itself.</para>
    /// </remarks>
    [PaperDefault(false, Source = "statsmodels 0.15.0, tsa.ar_model.AutoReg: seasonal=False")]
    public bool AutoDetectSeasonality { get; set; } = false;
}
