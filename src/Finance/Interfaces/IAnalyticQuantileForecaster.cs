namespace AiDotNet.Finance.Interfaces;

// An analytic univariate distribution with a [horizon, level] forecast.
// A continuous head can evaluate levels beyond its default reporting grid.
internal interface IAnalyticQuantileForecaster<T> : IForecastingModel<T>
{
    IReadOnlyList<double> NativeQuantiles { get; }

    // The active prediction route (possibly a compiled graph) supplies the
    // distribution's location in the same target units as the native head.
    Tensor<T> ForecastAtLocation(Tensor<T> features, Tensor<T> location, double[] levels);
}
