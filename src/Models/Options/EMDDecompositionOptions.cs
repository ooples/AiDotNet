using AiDotNet.Attributes;

namespace AiDotNet.Models.Options;

/// <summary>
/// Settings for <see cref="AiDotNet.DecompositionMethods.TimeSeriesDecomposition.EMDDecomposition{T}"/>.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> Start with the standard algorithm. If one mode mixes fast and slow oscillations,
/// try averaging noisy copies with one of the ensemble algorithms.</para>
/// <para><b>Reference.</b> Huang et al. (1998) describe
/// <a href="https://doi.org/10.1098/rspa.1998.0193">empirical mode decomposition</a>.
/// The stopping thresholds and ensemble defaults here follow PyEMD 1.10.16.</para>
/// <para><b>Architecture and size.</b> Each sifting round subtracts the mean of the upper and lower envelopes.
/// The data determine how many intrinsic mode functions emerge. There are no trained weights.
/// For N observations and C channels, each retained mode holds N × C values, including the primary series.
/// Longer series require longer envelope fits. Extra channels add projection and reconstruction work in
/// the multivariate algorithm. Ensemble variants repeat the analysis on <see cref="EnsembleSize"/> noisy copies.
/// Use <see cref="MaxImf"/> to bound the number of modes and <see cref="MaxSiftingIterations"/> to limit each sift.</para>
/// </remarks>
public class EMDDecompositionOptions<T> : ModelOptions
{
    /// <summary>Initializes the settings with their defaults.</summary>
    public EMDDecompositionOptions()
    {
    }

    /// <summary>Initializes the settings as a copy of <paramref name="other"/>.</summary>
    /// <param name="other">The settings to copy.</param>
    /// <exception cref="ArgumentNullException"><paramref name="other"/> is null.</exception>
    public EMDDecompositionOptions(EMDDecompositionOptions<T> other)
        : base(other ?? throw new ArgumentNullException(nameof(other)))
    {
        Algorithm = other.Algorithm;
        MaxImf = other.MaxImf;
        MaxSiftingIterations = other.MaxSiftingIterations;
        Envelope = other.Envelope;
        EnergyRatioThreshold = other.EnergyRatioThreshold;
        StandardDeviationThreshold = other.StandardDeviationThreshold;
        ScaledVarianceThreshold = other.ScaledVarianceThreshold;
        RangeThreshold = other.RangeThreshold;
        TotalPowerThreshold = other.TotalPowerThreshold;
        EnsembleSize = other.EnsembleSize;
        NoiseWidth = other.NoiseWidth;
        ModeAverage = other.ModeAverage;
        MultivariateSeries = other.MultivariateSeries?.Clone();
    }

    /// <summary>
    /// Gets or sets the variant of the method.
    /// </summary>
    /// <value>Standard by default.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Standard is fast. Use Ensemble or CompleteEnsemble when one part mixes slow and fast
    /// oscillations, and Multivariate for several series that belong together.</para>
    /// </remarks>
    public EMDAlgorithmType Algorithm { get; set; } = EMDAlgorithmType.Standard;

    /// <summary>
    /// Gets or sets how many oscillations are split off at most.
    /// </summary>
    /// <value>At least 1. The default, null, goes on until none is left.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> The fastest oscillation comes first, so a small number leaves the slow ones in the trend.</para>
    /// </remarks>
    public int? MaxImf { get; set; }

    /// <summary>
    /// Gets or sets after how many rounds the sifting of one oscillation ends, even if no other limit is reached.
    /// </summary>
    /// <value>At least 2; 1000 by default.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Usually fewer than 20 rounds are needed; this only stops the rare case that never settles.</para>
    /// </remarks>
    [PaperDefault(1000, Source = "PyEMD 1.10.16, EMD: MAX_ITERATION=1000")]
    public int MaxSiftingIterations { get; set; } = 1000;

    /// <summary>
    /// Gets or sets the kind of curve that is drawn through the maxima and through the minima.
    /// </summary>
    /// <value>Cubic by default, as in the original method.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> A cubic spline is smooth but can swing past the points. Akima and Pchip swing less.</para>
    /// </remarks>
    public EMDEnvelopeType Envelope { get; set; } = EMDEnvelopeType.Cubic;

    /// <summary>
    /// Gets or sets how small the change of one sifting, as a share of the energy, must be to stop.
    /// </summary>
    /// <value>Not negative; 0.2 by default. It applies to the series divided by its standard deviation.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> A larger value stops earlier and keeps more of the shape of the series.</para>
    /// </remarks>
    [PaperDefault(0.2, Source = "PyEMD 1.10.16, EMD: energy_ratio_thr=0.2")]
    public double EnergyRatioThreshold { get; set; } = 0.2;

    /// <summary>
    /// Gets or sets the limit for the sum of the squared relative changes of one sifting.
    /// </summary>
    /// <value>Not negative; 0.2 by default. It applies to the series divided by its standard deviation.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Any one of the three limits is enough to stop.</para>
    /// </remarks>
    [PaperDefault(0.2, Source = "PyEMD 1.10.16, EMD: std_thr=0.2")]
    public double StandardDeviationThreshold { get; set; } = 0.2;

    /// <summary>
    /// Gets or sets the limit for the squared change of one sifting divided by the range.
    /// </summary>
    /// <value>Not negative; 0.001 by default. It applies to the series divided by its standard deviation.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> It matters mostly for very regular oscillations.</para>
    /// </remarks>
    [PaperDefault(0.001, Source = "PyEMD 1.10.16, EMD: svar_thr=0.001")]
    public double ScaledVarianceThreshold { get; set; } = 0.001;

    /// <summary>
    /// Gets or sets the range below which the rest of the series is not split any further.
    /// </summary>
    /// <value>Not negative. The default, null, is PyEMD's value: 0.001, or 0.01 for CompleteEnsemble. It applies to the series
    /// divided by its standard deviation.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> What is this small compared with the whole series is no longer worth looking at.</para>
    /// </remarks>
    public double? RangeThreshold { get; set; }

    /// <summary>
    /// Gets or sets the sum of absolute values below which the rest of the series is not split any further.
    /// </summary>
    /// <value>Not negative. The default, null, is PyEMD's value: 0.005, or 0.05 for CompleteEnsemble. It applies to the series
    /// divided by its standard deviation.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Like <see cref="RangeThreshold"/>, but for the size of all values together.</para>
    /// </remarks>
    public double? TotalPowerThreshold { get; set; }

    /// <summary>
    /// Gets or sets how many noisy copies the two ensemble variants average.
    /// </summary>
    /// <value>At least 1; 100 by default. The other variants do not use it.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> More copies leave less of the added noise in the result and take longer.</para>
    /// </remarks>
    [PaperDefault(100, Source = "PyEMD 1.10.16, EEMD and CEEMDAN: trials=100")]
    public int EnsembleSize { get; set; } = 100;

    /// <summary>
    /// Gets or sets how strong the noise added by the two ensemble variants is.
    /// </summary>
    /// <value>Not negative. The default, null, is PyEMD's value: 0.05 times the range of the series for Ensemble, and 0.005
    /// times the standard deviation of what is left for CompleteEnsemble.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> The noise helps to keep fast and slow oscillations apart. Too much of it hides weak ones.</para>
    /// </remarks>
    public double? NoiseWidth { get; set; }

    /// <summary>
    /// Gets or sets how the two ensemble variants average an oscillation that not every noisy copy has.
    /// </summary>
    /// <value>CopiesWithMode by default, as in PyEMD. The other variants do not use it.</value>
    /// <remarks>
    /// <para>Wu and Huang (2009) assume that every copy has the oscillation and do not say what to do otherwise. With either value
    /// the trend is the series less the averaged oscillations, so the oscillations and the trend add up to the original series.
    /// In CompleteEnsemble it matters for the first oscillation only; the later ones come from the mean over all copies.</para>
    /// <para><b>For Beginners:</b> The two values differ only when some copies have fewer oscillations than others. AllCopies then
    /// keeps an oscillation that few copies have from counting in full and from being missing in the trend.</para>
    /// </remarks>
    [PaperDefault(EnsembleModeAverage.CopiesWithMode, Source = "PyEMD 1.10.16, EEMD.ensemble_mean: the mean over the trials that have the row")]
    public EnsembleModeAverage ModeAverage { get; set; } = EnsembleModeAverage.CopiesWithMode;

    /// <summary>
    /// Gets or sets the other series for the multivariate variant.
    /// </summary>
    /// <value>One column for each series and one row for each time. The multivariate variant needs it, the others refuse it.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> For example the temperature and the wind speed measured together with the main series. The
    /// method then finds oscillations of the same speed in all of them.</para>
    /// </remarks>
    public Matrix<T>? MultivariateSeries { get; set; }

    /// <summary>Checks the settings that do not depend on the series.</summary>
    /// <exception cref="ArgumentException">A setting is out of range, or does not go with the variant.</exception>
    public virtual void Validate()
    {
        if (!Enum.IsDefined(typeof(EMDAlgorithmType), Algorithm))
            throw new ArgumentOutOfRangeException(nameof(Algorithm), Algorithm, "Unknown EMD algorithm.");
        if (!Enum.IsDefined(typeof(EMDEnvelopeType), Envelope))
            throw new ArgumentOutOfRangeException(nameof(Envelope), Envelope, "Unknown EMD envelope.");
        if (!Enum.IsDefined(typeof(EnsembleModeAverage), ModeAverage))
            throw new ArgumentOutOfRangeException(nameof(ModeAverage), ModeAverage, "Unknown way to average oscillations.");

        if (MaxImf < 1)
        {
            throw new ArgumentOutOfRangeException(nameof(MaxImf), MaxImf, "At least 1 oscillation must be allowed.");
        }

        if (MaxSiftingIterations < 2)
        {
            throw new ArgumentOutOfRangeException(nameof(MaxSiftingIterations), MaxSiftingIterations, "At least 2 rounds are needed.");
        }

        if (EnsembleSize < 1)
        {
            throw new ArgumentOutOfRangeException(nameof(EnsembleSize), EnsembleSize, "At least 1 copy is needed.");
        }

        foreach (double? limit in new[] { EnergyRatioThreshold, StandardDeviationThreshold, ScaledVarianceThreshold, RangeThreshold, TotalPowerThreshold, NoiseWidth })
        {
            if (limit is < 0.0 or double.NaN or double.PositiveInfinity)
            {
                throw new ArgumentException($"The thresholds and the noise width must be finite and not negative, but one is {limit}.");
            }
        }

        if (MultivariateSeries is null == (Algorithm == EMDAlgorithmType.Multivariate))
        {
            throw new ArgumentException(MultivariateSeries is null
                ? "The multivariate variant needs MultivariateSeries, one column for each other series."
                : $"MultivariateSeries is only used by the multivariate variant, not by {Algorithm}.");
        }
    }
}
