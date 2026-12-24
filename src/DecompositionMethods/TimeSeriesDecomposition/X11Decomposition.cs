using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.TimeSeries;

namespace AiDotNet.DecompositionMethods.TimeSeriesDecomposition;

/// <summary>
/// Splits a time series into trend, season and irregular component with the X-11 method of the U.S. Census Bureau.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// X-11 smooths the series with moving averages in three passes. The first two find extreme values, so that they don't distort
/// the season and the trend of the last one. The results are those of the X-11 part of the Bureau's program X-13ARIMA-SEATS,
/// for monthly and quarterly series. The program refuses other periods. Here they work the same way, but there is nothing to
/// compare their results with.
/// </para>
/// <para>
/// The program can also extend the series with an ARIMA model, or remove effects of holidays and trading days first. This class
/// does neither.
/// </para>
/// <para>
/// <b>For Beginners:</b> Shops sell more in December every year. X-11 finds this yearly pattern and removes it, so that you see
/// whether business really improved. Statistical offices publish unemployment and retail sales this way, as "seasonally
/// adjusted" numbers: <see cref="SeasonallyAdjusted"/>.
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelDomain(ModelDomain.TimeSeries)]
[ModelDomain(ModelDomain.Finance)]
[ModelCategory(ModelCategory.TimeSeriesModel)]
[ModelCategory(ModelCategory.Statistical)]
[ModelTask(ModelTask.DimensionalityReduction)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Vector<>), typeof(Vector<>))]
[ResearchPaper("Seasonal Adjustment with the X-11 Method", "https://doi.org/10.1007/978-1-4613-0175-2", Year = 2001, Authors = "Dominique Ladiray, Benoit Quenneville")]
public class X11Decomposition<T> : TimeSeriesDecompositionBase<T>
{
    private readonly X11DecompositionOptions<T> _options;
    private bool _multiplicative;

    /// <summary>
    /// Decomposes a series.
    /// </summary>
    /// <param name="timeSeries">The series, at least three seasonal cycles without a missing value.</param>
    /// <param name="options">The settings. Null uses the defaults, for monthly data.</param>
    /// <exception cref="ArgumentException">The series is too short, a value is missing or infinite, or a value is 0 or negative
    /// where the adjustment needs positive ones.</exception>
    /// <exception cref="ArgumentOutOfRangeException">A setting is out of range.</exception>
    /// <remarks>
    /// <para><b>For Beginners:</b> The decomposition is ready when the object is created. Read a component with
    /// <see cref="TimeSeriesDecompositionBase{T}.GetComponentAsVector"/>.</para>
    /// </remarks>
    public X11Decomposition(Vector<T> timeSeries, X11DecompositionOptions<T>? options = null)
        : base(timeSeries)
    {
        _options = options is null ? new X11DecompositionOptions<T>() : new X11DecompositionOptions<T>(options);
        _options.Validate();
        SeasonallyAdjusted = new Vector<T>(0);
        Decompose();
    }

    /// <summary>
    /// Gets the series without its seasonal component.
    /// </summary>
    /// <value>The series divided by the seasonal factors, or for an additive adjustment minus the seasonal component.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Compare neighbouring months with these numbers: a December is no longer high just because it
    /// is December.</para>
    /// </remarks>
    public Vector<T> SeasonallyAdjusted { get; private set; }

    internal override ITimeSeriesDecomposition<T> OnSeries(Vector<T> series) => new X11Decomposition<T>(series, _options);

    internal override bool IsMultiplicative => _multiplicative;

    /// <inheritdoc/>
    protected override void Decompose()
    {
        int period = _options.SeasonalPeriod;
        double[] series = CompleteSeries(period);
        if (series.Length / X11Filters.MinimumYears < period)
        {
            throw new ArgumentException(
                $"X-11 needs {X11Filters.MinimumYears} seasonal cycles, {(long)X11Filters.MinimumYears * period} observations, but the series has {series.Length}.");
        }

        if (_options.TrendWindow is { } window && window > series.Length)
        {
            throw new ArgumentException($"The trend window of {window} observations is longer than the series, which has {series.Length}.");
        }

        X11AlgorithmType algorithm = _options.AlgorithmType;
        int low = Array.FindIndex(series, value => value <= 0.0);
        if (algorithm == X11AlgorithmType.Auto)
        {
            bool additive = low >= 0;
            if (!additive)
            {
                (double Plain, double Log) criteria = SeasonalArima.TransformationCriteria(series, period, (0, 1, 1), (0, 1, 1), 1000, 1e-10)
                    ?? throw new ArgumentException(
                        "Auto can't choose between the additive and the multiplicative adjustment, because no ARIMA model fits the series: it follows its season exactly, or a cycle has more than 126 observations. Choose the algorithm yourself.");
                additive = !SeasonalArima.PrefersLogarithms(criteria);
            }

            algorithm = additive ? X11AlgorithmType.AdditiveAdjustment : X11AlgorithmType.MultiplicativeAdjustment;
        }
        else if (algorithm != X11AlgorithmType.AdditiveAdjustment && low >= 0)
        {
            throw new ArgumentException(
                $"{algorithm} needs positive values, but the value at index {low} is {series[low]}. Use AdditiveAdjustment for this series.");
        }

        _multiplicative = algorithm != X11AlgorithmType.AdditiveAdjustment;
        bool logarithms = algorithm == X11AlgorithmType.LogAdditiveAdjustment;
        var result = new X11Filters(
            logarithms ? Array.ConvertAll(series, Math.Log) : series, period, _options.FirstSeason - 1,
            algorithm == X11AlgorithmType.MultiplicativeAdjustment, _options.TrendWindow, _options.SeasonalFilter,
            _options.LowerSigma, _options.UpperSigma, _options.CarryOverTrendEndRatio);
        double[] trend = result.Trend, seasonal = result.Seasonal, irregular = result.Irregular, adjusted = result.Adjusted;
        if (logarithms)
        {
            trend = Array.ConvertAll(trend, Math.Exp);
            seasonal = Array.ConvertAll(seasonal, Math.Exp);
            adjusted = Array.ConvertAll(adjusted, Math.Exp);
            if (_options.LogAdditiveBiasCorrection)
            {
                double[] correction = X11Filters.BiasCorrection(seasonal, result.SecondIrregular, period);
                trend = trend.Zip(correction, (value, factor) => value * factor).ToArray();
            }

            irregular = adjusted.Zip(trend, (value, level) => value / level).ToArray();
        }

        AddComponent(DecompositionComponentType.Trend, ArimaEstimation.ToVector<T>(trend));
        AddComponent(DecompositionComponentType.Seasonal, ArimaEstimation.ToVector<T>(seasonal));
        AddComponent(DecompositionComponentType.Irregular, ArimaEstimation.ToVector<T>(irregular));
        SeasonallyAdjusted = ArimaEstimation.ToVector<T>(adjusted);
    }
}
