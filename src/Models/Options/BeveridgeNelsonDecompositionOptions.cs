namespace AiDotNet.Models.Options;

/// <summary>
/// Settings for <see cref="AiDotNet.DecompositionMethods.TimeSeriesDecomposition.BeveridgeNelsonDecomposition{T}"/>.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> The defaults need no decision. Choose another <see cref="Algorithm"/> to set the model yourself, or
/// to look at several series together.</para>
/// </remarks>
public class BeveridgeNelsonDecompositionOptions<T> : ModelOptions
{
    /// <summary>Initializes the settings with their defaults.</summary>
    public BeveridgeNelsonDecompositionOptions()
    {
    }

    /// <summary>Initializes the settings as a copy of <paramref name="other"/>.</summary>
    /// <param name="other">The settings to copy.</param>
    /// <exception cref="ArgumentNullException"><paramref name="other"/> is null.</exception>
    public BeveridgeNelsonDecompositionOptions(BeveridgeNelsonDecompositionOptions<T> other)
        : base(other ?? throw new ArgumentNullException(nameof(other)))
    {
        Algorithm = other.Algorithm;
        MultivariateSeries = other.MultivariateSeries?.Clone();
        // The settings of the model that a decomposition reads.
        ArimaOptions = other.ArimaOptions is not { } arima ? null : new ARIMAOptions<T>
        {
            P = arima.P,
            D = arima.D,
            Q = arima.Q,
            SeasonalP = arima.SeasonalP,
            SeasonalD = arima.SeasonalD,
            SeasonalQ = arima.SeasonalQ,
            SeasonalPeriod = arima.SeasonalPeriod,
            AutoDetectSeasonality = arima.AutoDetectSeasonality,
            FitIntercept = arima.FitIntercept,
            MaxIterations = arima.MaxIterations,
            Tolerance = arima.Tolerance,
        };
    }

    /// <summary>
    /// Gets or sets the model of the changes of the series.
    /// </summary>
    /// <value>Standard by default: an autoregression by least squares, its number of lags chosen by BIC. ARIMA is fitted by
    /// maximum likelihood. Multivariate is an autoregression of several series together.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Start with Standard. Use Multivariate when other series, such as unemployment next to output,
    /// tell where the main one is heading.</para>
    /// </remarks>
    public BeveridgeNelsonAlgorithmType Algorithm { get; set; } = BeveridgeNelsonAlgorithmType.Standard;

    /// <summary>
    /// Gets or sets the ARIMA model.
    /// </summary>
    /// <value>Only for the ARIMA variant. The default, null, uses the defaults of <see cref="ARIMAOptions{T}"/>. The series is
    /// always differenced once: D may be 1 or left to the model (-1), and SeasonalD 0 or -1.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> P and Q set how many past changes and past surprises matter for the next change.</para>
    /// </remarks>
    public ARIMAOptions<T>? ArimaOptions { get; set; }

    /// <summary>
    /// Gets or sets the other series for the multivariate variant.
    /// </summary>
    /// <value>One column for each series and one row for each time. The multivariate variant needs it, the others refuse it.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Add series that move ahead of the main one. The main series is not repeated here.</para>
    /// </remarks>
    public Matrix<T>? MultivariateSeries { get; set; }

    /// <summary>Checks the settings that do not depend on the series.</summary>
    /// <exception cref="ArgumentException">A setting is out of range, or does not go with the variant.</exception>
    public virtual void Validate()
    {
        if (Algorithm is not (BeveridgeNelsonAlgorithmType.Standard or BeveridgeNelsonAlgorithmType.ARIMA or BeveridgeNelsonAlgorithmType.Multivariate))
        {
            throw new ArgumentOutOfRangeException(nameof(Algorithm), Algorithm, "Unknown algorithm.");
        }

        if (MultivariateSeries is null == (Algorithm == BeveridgeNelsonAlgorithmType.Multivariate))
        {
            throw new ArgumentException(MultivariateSeries is null
                ? "The multivariate variant needs MultivariateSeries, one column for each other series."
                : $"MultivariateSeries is only used by the multivariate variant, not by {Algorithm}.");
        }

        if (ArimaOptions is not { } arima) return;
        if (Algorithm != BeveridgeNelsonAlgorithmType.ARIMA)
        {
            throw new ArgumentException($"ArimaOptions is only used by the ARIMA variant, not by {Algorithm}.");
        }

        if (arima.P < 0 || arima.Q < 0 || arima.SeasonalP < 0 || arima.SeasonalQ < 0)
        {
            throw new ArgumentException("The numbers of lags in ArimaOptions must not be negative.");
        }

        if (arima.D is not (-1 or 1) || arima.SeasonalD is not (-1 or 0))
        {
            throw new ArgumentException(
                $"The method is defined for a series that is differenced once, so D must be 1 (or -1) and SeasonalD 0 (or -1), but they are {arima.D} and {arima.SeasonalD}.");
        }
    }
}
