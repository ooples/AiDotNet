using AiDotNet.Enums;

namespace AiDotNet.TimeSeries;

/// <summary>A fitted Prophet: the design learned from the data and the coefficients.</summary>
internal sealed class ProphetFit
{
    internal ProphetFit(ProphetDesign design, double[] coefficients, double noise, double[][]? draws, double[] curvature, double logDensity)
        => (Design, Coefficients, Noise, Draws, Curvature, LogDensity) = (design, coefficients, noise, draws, curvature, logDensity);

    internal ProphetDesign Design { get; }

    /// <summary>The rate, the offset, the changes of rate and the feature coefficients; with draws, their means.</summary>
    internal double[] Coefficients { get; }

    internal double Noise { get; }

    /// <summary>The draws from the posterior (the coefficients, then the noise), or null when only its maximum was found.</summary>
    internal double[][]? Draws { get; }

    /// <summary>
    /// The rows, one after another, of the lower triangular factor of the coefficients' precision, when the settings ask for
    /// the uncertainty of the curve and there are no draws, which carry it themselves; otherwise empty.
    /// </summary>
    internal double[] Curvature { get; }

    /// <summary>The log density at the maximum, without constants, as Stan reports it.</summary>
    internal double LogDensity { get; }

    /// <summary>Fits Prophet to a series.</summary>
    /// <param name="settings">The settings.</param>
    /// <param name="input">The columns of the input, the time in days first.</param>
    /// <param name="series">The series; NaN where a value is missing.</param>
    /// <param name="samples">prophet's <c>mcmc_samples</c>; 0 finds the maximum only.</param>
    /// <param name="seed">The seed of the sampler.</param>
    /// <param name="cancellation">Stops the fit at the best coefficients so far.</param>
    internal static ProphetFit Create(
        ProphetSettings settings, double[][] input, double[] series, int samples, int seed, CancellationToken cancellation)
    {
        (ProphetDesign design, ProphetDesign.Rows rows, double[] scaled) = ProphetDesign.Learn(settings, input, series);
        var posterior = new ProphetPosterior(design, rows, scaled);

        double[] coefficients;
        double noise;
        double[][]? draws = null;
        if (design.Growth != ProphetGrowth.Logistic && Array.TrueForAll(scaled, value => value == scaled[0]))
        {
            // The density of a constant series has no maximum; prophet keeps its starting point.
            (coefficients, noise) = (posterior.Start(), 1e-9);
        }
        else
        {
            (coefficients, noise) = ProphetEstimation.Maximise(posterior, cancellation);
            if (samples > 0) draws = ProphetSampler.Draw(posterior, coefficients, noise, samples, seed, cancellation);
        }

        double density = posterior.LogDensity(coefficients, posterior.SquaredError(coefficients), noise);
        if (design.NoChangepoints)
        {
            // The placeholder at the first time acts on every row, so its change belongs to the rate.
            foreach (double[] point in draws ?? new[] { coefficients })
            {
                double rate = point[ProphetPosterior.Rate], change = point[ProphetPosterior.FirstChange];
                point[ProphetPosterior.FirstChange] = 0.0;
                if (design.Growth == ProphetGrowth.Flat) continue;
                point[ProphetPosterior.Rate] = rate + change;
                // A logistic offset is a time, which moves when the rate changes at another one.
                if (design.Growth == ProphetGrowth.Logistic && rate + change != 0.0) point[ProphetPosterior.Offset] *= rate / (rate + change);
            }
        }

        if (draws is not null)
        {
            coefficients = new double[posterior.Count];
            for (int p = 0; p < coefficients.Length; p++) coefficients[p] = draws.Average(draw => draw[p]);
            noise = draws.Average(draw => draw[posterior.Count]);
        }

        double[] curvature = settings.CurveUncertainty && draws is null
            ? posterior.CurvatureFactor(posterior.Linearise(coefficients).Normal, noise).SelectMany(row => row).ToArray()
            : Array.Empty<double>();
        return new ProphetFit(design, coefficients, noise, draws, curvature, density);
    }
}
