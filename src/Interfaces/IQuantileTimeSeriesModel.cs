using AiDotNet.LinearAlgebra;
using AiDotNet.Models.Options;

namespace AiDotNet.Interfaces;

/// <summary>
/// A time-series model on tables that forecasts any number of steps and, when it learned quantile levels, how uncertain
/// each step is.
/// </summary>
/// <typeparam name="T">The numeric type of the model.</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> A 90% quantile of 120 for tomorrow means the model expects a value of at most 120 with 90%
/// probability. The 10% and 90% quantiles together give a range that should hold the real value 8 times out of 10.</para>
/// </remarks>
public interface IQuantileTimeSeriesModel<T> : ITimeSeriesModel<T>
{
    /// <summary>The quantile levels the model was trained on, ascending. Empty for a model with point forecasts only.</summary>
    IReadOnlyList<double> QuantileLevels { get; }

    /// <summary>How quantile forecasts past the trained horizon are sampled. Saved and cloned with the model.</summary>
    ForecastSamplingOptions ForecastSampling { get; set; }

    /// <summary>
    /// Forecasts <paramref name="steps"/> values after <paramref name="history"/>, past the trained horizon by feeding the
    /// model its own forecasts.
    /// </summary>
    /// <param name="history">The series so far, oldest value first.</param>
    /// <param name="steps">The number of steps to forecast.</param>
    /// <param name="exogenousVariables">
    /// For a model trained with covariates, one column for each: a row for every step after the training series
    /// when the history is that series or goes on from it, and otherwise a row per value of the history followed by those.
    /// </param>
    Vector<T> Forecast(Vector<T> history, int steps, Matrix<T>? exogenousVariables = null);

    /// <summary>The quantiles of what <c>Predict</c> forecasts for each row of <paramref name="input"/>.</summary>
    /// <param name="input">The rows, read as <c>Predict</c> reads them.</param>
    /// <param name="quantiles">The levels to return, each one of <see cref="QuantileLevels"/>; null for all of them.</param>
    /// <returns>One row per input row and one column per level.</returns>
    /// <exception cref="NotSupportedException">The model forecasts no quantiles, or not the ones asked for.</exception>
    Matrix<T> PredictQuantiles(Matrix<T> input, double[]? quantiles = null);

    /// <summary>
    /// Forecasts quantiles of the <paramref name="steps"/> values after <paramref name="history"/>: the model's own up to
    /// its horizon, and past it the quantiles over sampled futures.
    /// </summary>
    /// <param name="history">The series so far, oldest value first.</param>
    /// <param name="steps">The number of steps to forecast.</param>
    /// <param name="quantiles">The levels to return, each one of <see cref="QuantileLevels"/>; null for all of them.</param>
    /// <param name="sampling">Settings for this call; null for <see cref="ForecastSampling"/>.</param>
    /// <param name="exogenousVariables">
    /// For a model trained with covariates, one column for each: a row for every step after the training series
    /// when the history is that series or goes on from it, and otherwise a row per value of the history followed by those.
    /// </param>
    /// <returns>One row per step and one column per level.</returns>
    /// <exception cref="NotSupportedException">The model forecasts no quantiles, or not the ones asked for.</exception>
    Matrix<T> ForecastQuantiles(
        Vector<T> history, int steps, double[]? quantiles = null, ForecastSamplingOptions? sampling = null,
        Matrix<T>? exogenousVariables = null);
}
