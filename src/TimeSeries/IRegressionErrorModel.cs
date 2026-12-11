namespace AiDotNet.TimeSeries;

/// <summary>
/// A univariate time series model that can serve as the error process of a regression: it estimates the regression
/// coefficients jointly with its own parameters, by the likelihood of the regression with errors of its form.
/// </summary>
internal interface IRegressionErrorModel
{
    /// <summary>
    /// Estimates the coefficients of <paramref name="y"/> on <paramref name="columns"/> (one array per regressor, no
    /// intercept: the model's own mean or drift carries it) with errors following this model's configuration. The
    /// model itself is not trained: the caller trains it on the regression's errors afterwards.
    /// </summary>
    double[] EstimateRegression(double[][] columns, double[] y);
}
