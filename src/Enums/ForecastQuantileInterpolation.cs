namespace AiDotNet.Enums;

/// <summary>
/// How a sampled forecast reads a value between two quantile levels a model was trained on.
/// </summary>
public enum ForecastQuantileInterpolation
{
    /// <summary>A straight line over the z-scores of the levels. Exact when the forecast is normal.</summary>
    NormalScale = 0,

    /// <summary>A straight line over the levels themselves: every value between two levels is equally likely.</summary>
    Linear = 1,
}
