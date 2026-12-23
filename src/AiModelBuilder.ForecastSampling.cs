using AiDotNet.Interfaces;
using AiDotNet.Models.Options;

namespace AiDotNet;

public partial class AiModelBuilder<T, TInput, TOutput>
{
    private ForecastSamplingOptions? _forecastSampling;

    /// <inheritdoc/>
    public IAiModelBuilder<T, TInput, TOutput> ConfigureForecastSampling(ForecastSamplingOptions options)
    {
        if (options is null) throw new ArgumentNullException(nameof(options));
        options.Validate();
        _forecastSampling = new ForecastSamplingOptions(options);
        return this;
    }

    private void ApplyForecastSampling()
    {
        if (_forecastSampling is null) return;
        if (_model is not IQuantileTimeSeriesModel<T> { QuantileLevels.Count: > 0 } forecaster)
            throw new InvalidOperationException(
                $"ConfigureForecastSampling needs a model that forecasts quantiles, used through AsTimeSeriesModel(); the " +
                $"configured model is {_model?.GetType().Name ?? "missing"}.");
        forecaster.ForecastSampling = new ForecastSamplingOptions(_forecastSampling);
    }
}
