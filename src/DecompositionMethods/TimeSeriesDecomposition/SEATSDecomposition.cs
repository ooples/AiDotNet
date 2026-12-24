using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.TimeSeries;

namespace AiDotNet.DecompositionMethods.TimeSeriesDecomposition;

/// <summary>
/// Splits a time series into trend, season and irregular component by the ARIMA model that describes it, with the method SEATS
/// (Signal Extraction in ARIMA Time Series).
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// The model is fitted by exact maximum likelihood and split into models for the components. Each component is the best linear
/// estimate under its model. The results are those of the SEATS part of the U.S. Census Bureau's X-13ARIMA-SEATS for the same
/// coefficients.
/// </para>
/// <para>
/// Some models also have a transitory component, <see cref="DecompositionComponentType.Transitory"/>: autoregressive terms that
/// fade quickly, or more moving-average than autoregressive terms.
/// </para>
/// <para>
/// Some models can't be split, because the irregular component would need a negative variance. The constructor then throws, as
/// the program stops by default. The program's option to replace such a model by a similar one (<c>noadmiss</c>) isn't offered.
/// The program's preparation of the series, such as removing holidays, trading days and outliers, isn't part of this class.
/// </para>
/// <para>
/// <b>For Beginners:</b> SEATS learns from the data how fast its trend and its season change, and separates them accordingly.
/// <see cref="X11Decomposition{T}"/> uses fixed moving averages for the same task. Statistical offices use both to publish
/// "seasonally adjusted" numbers: <see cref="SeasonallyAdjusted"/>.
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelDomain(ModelDomain.TimeSeries)]
[ModelDomain(ModelDomain.Finance)]
[ModelCategory(ModelCategory.TimeSeriesModel)]
[ModelCategory(ModelCategory.Statistical)]
[ModelTask(ModelTask.DimensionalityReduction)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Vector<>), typeof(Vector<>))]
[ResearchPaper("SEATS: Signal Extraction in ARIMA Time Series", "https://www.bde.es/f/webbde/SES/Secciones/Publicaciones/PublicacionesSeriadas/DocumentosTrabajo/01/Fich/dt0109e.pdf")]
public class SEATSDecomposition<T> : TimeSeriesDecompositionBase<T>
{
    private readonly SEATSDecompositionOptions<T> _options;
    private readonly Dictionary<DecompositionComponentType, Vector<T>> _forecasts = new();
    private bool _multiplicative;

    /// <summary>
    /// Decomposes a series.
    /// </summary>
    /// <param name="timeSeries">The series, without a missing value.</param>
    /// <param name="options">The settings. Null uses the defaults, for monthly data.</param>
    /// <exception cref="ArgumentException">The series is too short, a value is missing or infinite, a value is 0 or negative where
    /// logarithms are taken, or the ARIMA model can't be fitted or split.</exception>
    /// <exception cref="ArgumentOutOfRangeException">A setting is out of range.</exception>
    /// <remarks>
    /// <para><b>For Beginners:</b> The decomposition is ready when the object is created. Read a component with
    /// <see cref="TimeSeriesDecompositionBase{T}.GetComponentAsVector"/>.</para>
    /// </remarks>
    public SEATSDecomposition(Vector<T> timeSeries, SEATSDecompositionOptions<T>? options = null)
        : base(timeSeries)
    {
        _options = options is null ? new SEATSDecompositionOptions<T>() : new SEATSDecompositionOptions<T>(options);
        _options.Validate();
        SeasonallyAdjusted = new Vector<T>(0);
        Decompose();
    }

    /// <summary>Decomposes a series by a model that is already known.</summary>
    internal SEATSDecomposition(Vector<T> timeSeries, SEATSDecompositionOptions<T> options, SeasonalArima model)
        : base(timeSeries)
    {
        _options = options;
        double[] series = CompleteSeries(0);
        _multiplicative = options.Transformation == SEATSTransformation.Log;
        SeasonallyAdjusted = new Vector<T>(0);
        Split(series, _multiplicative ? Array.ConvertAll(series, Math.Log) : series, model, "given");
    }

    /// <summary>
    /// Gets the series without its seasonal component.
    /// </summary>
    /// <value>The series minus the seasonal component, or divided by it when logarithms are used.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Compare neighbouring months with these numbers: a December is no longer high just because it
    /// is December.</para>
    /// </remarks>
    public Vector<T> SeasonallyAdjusted { get; private set; }

    /// <summary>
    /// Gets the future values of a component.
    /// </summary>
    /// <param name="componentType">Trend, Seasonal, Irregular or, if the model has one, Transitory.</param>
    /// <returns>The next <see cref="SEATSDecompositionOptions{T}.ForecastHorizon"/> values. They add up to the forecast of the
    /// series, or multiply to it when logarithms are used.</returns>
    /// <exception cref="InvalidOperationException">No forecasts were asked for.</exception>
    /// <exception cref="ArgumentException">The decomposition has no such component.</exception>
    /// <remarks>
    /// <para><b>For Beginners:</b> The forecast of the season tells how much above or below the trend each coming month will
    /// probably be. The irregular component can't be foreseen: its forecast is 0, or 1 as a factor.</para>
    /// </remarks>
    public Vector<T> GetForecast(DecompositionComponentType componentType)
    {
        if (_options.ForecastHorizon == 0)
        {
            throw new InvalidOperationException("There are no forecasts. Set ForecastHorizon in the options.");
        }

        return _forecasts.TryGetValue(componentType, out Vector<T>? forecast)
            ? forecast.Clone()
            : throw new ArgumentException($"The decomposition has no component {componentType}. It has {string.Join(", ", _forecasts.Keys)}.", nameof(componentType));
    }

    internal override ITimeSeriesDecomposition<T> OnSeries(Vector<T> series) => new SEATSDecomposition<T>(series, _options);

    internal override bool IsMultiplicative => _multiplicative;

    /// <inheritdoc/>
    protected override void Decompose()
    {
        double[] series = CompleteSeries(0);
        SARIMAOptions<T> settings = _options.SarimaOptions ?? new SARIMAOptions<T>
        {
            P = 0, D = 1, Q = 1, SeasonalP = 0, SeasonalD = 1, SeasonalQ = 1, SeasonalPeriod = 12, AutoDetectSeasonality = false,
        };
        (int period, int d, int seasonalD) = ArimaEstimation.ResolveOrders(
            series, settings.SeasonalPeriod, settings.AutoDetectSeasonality,
            Math.Max(0, settings.D), settings.D < 0, Math.Max(0, settings.SeasonalD), settings.SeasonalD < 0);
        bool cyclic = period >= 2;
        (int P, int D, int Q) regular = (settings.P, d, settings.Q);
        (int P, int D, int Q) seasonal = cyclic ? (settings.SeasonalP, seasonalD, settings.SeasonalQ) : (0, 0, 0);
        string name = $"({regular.P},{regular.D},{regular.Q})" + (cyclic ? $"({seasonal.P},{seasonal.D},{seasonal.Q}) with period {period}" : string.Empty);
        if (regular.D + seasonal.D == 0)
        {
            throw new ArgumentException($"The model {name} has no difference, so the series would have no trend. Set D or SeasonalD to 1.");
        }

        long needed = regular.D + regular.P + regular.Q + 2L + (long)Math.Max(period, 1) * (seasonal.D + seasonal.P + seasonal.Q);
        if (series.Length < needed || (cyclic && series.Length / 2 < period))
        {
            throw new ArgumentException($"The model {name} needs at least {Math.Max(needed, cyclic ? 2L * period : 0L)} observations, but the series has {series.Length}.");
        }

        _multiplicative = TakesLogarithms(series, period, regular, seasonal, settings, name);
        double[] values = _multiplicative ? Array.ConvertAll(series, Math.Log) : series;
        SeasonalArima model = SeasonalArima.Fit(values, period, regular, seasonal, settings.MaxIterations, settings.Tolerance) ?? throw NoFit(name);
        Split(series, values, model, name);
    }

    private bool TakesLogarithms(
        double[] series, int period, (int P, int D, int Q) regular, (int P, int D, int Q) seasonal, SARIMAOptions<T> settings, string name)
    {
        if (_options.Transformation == SEATSTransformation.None) return false;
        int low = Array.FindIndex(series, value => value <= 0.0);
        if (_options.Transformation == SEATSTransformation.Log)
        {
            return low < 0 ? true : throw new ArgumentException(
                $"Logarithms need positive values, but the value at index {low} is {series[low]}. Set Transformation to None for this series.");
        }

        return low < 0 && SeasonalArima.PrefersLogarithms(
            SeasonalArima.TransformationCriteria(series, period, regular, seasonal, settings.MaxIterations, settings.Tolerance) ?? throw NoFit(name));
    }

    private static ArgumentException NoFit(string model) => new(
        $"The ARIMA model {model} can't be fitted to this series: the series follows a trend and a season exactly, or the model reaches back more than 127 observations. Use X11Decomposition or STLTimeSeriesDecomposition.");

    private void Split(double[] series, double[] values, SeasonalArima model, string name)
    {
        SeatsFilters split = SeatsFilters.Split(values, model, _options.ForecastHorizon, _options.RootLimit, _options.SeasonalFrequencyTolerance)
            ?? throw new ArgumentException(
                $"The fitted model {name} can't be split into components: the irregular one would need a negative variance. Try the model (0,1,1)(0,1,1), fewer autoregressive terms, or another Transformation.");
        int n = series.Length, all = n + _options.ForecastHorizon;
        double[] trend = split.Trend, seasonal = split.Seasonal ?? new double[all];
        double[]? transitory = split.Transitory;

        // The irregular component is the rest, and nothing is known about its future.
        double[] irregular = new double[all];
        for (int t = 0; t < n; t++) irregular[t] = values[t] - trend[t] - seasonal[t] - (transitory?[t] ?? 0.0);
        if (_multiplicative)
        {
            trend = Array.ConvertAll(trend, Math.Exp);
            seasonal = Array.ConvertAll(seasonal, Math.Exp);
            irregular = Array.ConvertAll(irregular, Math.Exp);
            transitory = transitory is null ? null : Array.ConvertAll(transitory, Math.Exp);

            // Factors whose logarithms average 0 average more than 1. The program moves the difference into the trend: that of
            // the season over full years, that of the irregular component over the series.
            int years = n / Math.Max(model.Period, 1) * Math.Max(model.Period, 1);
            double season = split.Seasonal is null ? 1.0 : seasonal.Take(years).Average(), noise = irregular.Take(n).Average();
            for (int t = 0; t < all; t++)
            {
                seasonal[t] /= season;
                trend[t] *= t < n ? season * noise : season;
                if (t < n) irregular[t] /= noise;
            }
        }

        Store(DecompositionComponentType.Trend, trend, n);
        Store(DecompositionComponentType.Seasonal, seasonal, n);
        Store(DecompositionComponentType.Irregular, irregular, n);
        if (transitory is not null) Store(DecompositionComponentType.Transitory, transitory, n);
        SeasonallyAdjusted = ArimaEstimation.ToVector<T>(
            series.Select((value, t) => _multiplicative ? value / seasonal[t] : value - seasonal[t]).ToArray());
    }

    private void Store(DecompositionComponentType type, double[] values, int length)
    {
        AddComponent(type, ArimaEstimation.ToVector<T>(values.Take(length).ToArray()));
        _forecasts[type] = ArimaEstimation.ToVector<T>(values.Skip(length).ToArray());
    }
}
