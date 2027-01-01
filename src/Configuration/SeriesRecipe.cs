using AiDotNet.Models.Options;
using YamlDotNet.Serialization;
using YamlDotNet.Serialization.NamingConventions;

namespace AiDotNet.Configuration;

/// <summary>Constructs matrix series models from the same settings at training and reload.</summary>
internal static class SeriesRecipe<T>
{
    internal static TimeSeries.TimeSeriesModelBase<T> RestoreSeries(string recipe)
    {
        var reader = new DeserializerBuilder().WithNamingConvention(CamelCaseNamingConvention.Instance)
            .WithDuplicateKeyChecking().Build();
        var spec = reader.Deserialize<ModelRecipeConfig>(recipe);
        if (spec is null || !string.Equals(spec.Family, "forecast", StringComparison.OrdinalIgnoreCase) ||
            string.IsNullOrWhiteSpace(spec.Type))
            throw new InvalidDataException("Invalid series settings in the saved result.");
        return CreateSeries(spec, new SerializerBuilder().Build(), reader);
    }

    internal static TimeSeries.TimeSeriesModelBase<T> CreateSeries(ModelRecipeConfig spec, ISerializer writer, IDeserializer reader)
    {
        TOptions Options<TOptions>() where TOptions : ModelOptions, new() =>
            spec.Options is null ? new TOptions() : reader.Deserialize<TOptions>(writer.Serialize(spec.Options));

        TimeSeries.TimeSeriesModelBase<T> series = spec.Type.Trim().ToUpperInvariant() switch
        {
            "DLINEARMODEL" => new TimeSeries.DLinearModel<T>(Options<DLinearOptions<T>>()),
            "NLINEARMODEL" => new TimeSeries.NLinearModel<T>(Options<NLinearOptions<T>>()),
            "TIDEMODEL" => new TimeSeries.TiDEModel<T>(Options<TiDEOptions<T>>()),
            "NHITSMODEL" => new TimeSeries.NHiTSModel<T>(Options<NHiTSOptions<T>>()),
            "NBEATSMODEL" => new TimeSeries.NBEATSModel<T>(Options<NBEATSModelOptions<T>>()),
            "DEEPARMODEL" => new TimeSeries.DeepARModel<T>(Options<DeepAROptions<T>>()),
            "TEMPORALFUSIONTRANSFORMER" => new TimeSeries.TemporalFusionTransformer<T>(Options<TemporalFusionTransformerOptions<T>>()),
            "INFORMERMODEL" => new TimeSeries.InformerModel<T>(Options<InformerOptions<T>>()),
            "AUTOFORMERMODEL" => new TimeSeries.AutoformerModel<T>(Options<AutoformerOptions<T>>()),
            _ => throw new ArgumentException($"Unknown matrix forecasting model '{spec.Type}'.", nameof(spec))
        };
        // Keep the selected constructor arguments, including custom widths and lookback, with the fitted state.
        series.ForecastRecipe = new SerializerBuilder().WithNamingConvention(CamelCaseNamingConvention.Instance)
            .Build().Serialize(spec);
        return series;
    }
}
