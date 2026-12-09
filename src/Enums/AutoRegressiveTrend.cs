namespace AiDotNet.Enums;

/// <summary>
/// The deterministic part an autoregressive model fits alongside its lags.
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> An autoregressive model predicts the next value from the previous ones, measured
/// from a baseline. This chooses the baseline: nothing, a flat level, or a level that rises or falls steadily over
/// time. Without a trend in the baseline the model's forecasts drift back to the average of the training data,
/// which is wrong for a series that keeps growing.</para>
/// </remarks>
public enum AutoRegressiveTrend
{
    /// <summary>Chosen from the data: a linear trend is added to the level only when it improves the fit by more than its cost (BIC).</summary>
    Auto,

    /// <summary>No deterministic part; the series is modelled around zero.</summary>
    None,

    /// <summary>A constant level (the series mean): statsmodels <c>AutoReg(trend='c')</c>.</summary>
    Constant,

    /// <summary>A constant level and a linear time trend: statsmodels <c>AutoReg(trend='ct')</c>.</summary>
    ConstantAndLinear,
}
