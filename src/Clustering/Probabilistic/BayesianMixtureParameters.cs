using AiDotNet.Clustering.Options;

namespace AiDotNet.Clustering.Probabilistic;

/// <summary>
/// The variational posterior of a Bayesian Gaussian mixture, in double: a Dirichlet or a stick-breaking distribution over the
/// weights, and a Gaussian-Wishart distribution over the mean and precision of each component.
/// </summary>
/// <remarks>
/// The weights, means and covariances of the base are point estimates from it. The densities of the E step also account for
/// the spread of the posterior, which <see cref="LogWeight"/> adds as one constant per component.
/// </remarks>
internal sealed class BayesianMixtureParameters : GaussianMixtureParameters
{
    private readonly double[] _logWeights;

    /// <param name="type">The covariance type.</param>
    /// <param name="concentration">
    /// The parameters of the weights: one per component for a Dirichlet distribution, or two for the Beta distributions of a
    /// Dirichlet process [components, 2].
    /// </param>
    /// <param name="meanPrecision">The precision of each mean, in units of the component's precision.</param>
    /// <param name="degreesOfFreedom">The degrees of freedom of each component.</param>
    /// <param name="means">The means [components, features].</param>
    /// <param name="covariances">The covariances in the shape of the covariance type.</param>
    public BayesianMixtureParameters(
        CovarianceType type, double[] concentration, double[] meanPrecision, double[] degreesOfFreedom, double[] means,
        double[] covariances)
        : base(type, ExpectedWeights(concentration, meanPrecision.Length), means, covariances)
    {
        Concentration = concentration;
        MeanPrecision = meanPrecision;
        DegreesOfFreedom = degreesOfFreedom;
        _logWeights = ExpectedLogWeights(concentration, Components);
        for (int c = 0; c < Components; c++)
        {
            double logPrecision = Features * Math.Log(2.0);
            for (int j = 0; j < Features; j++)
            {
                logPrecision += StatisticalSpecialFunctions.Digamma(0.5 * (degreesOfFreedom[c] - j));
            }

            _logWeights[c] += 0.5 * (logPrecision - Features / meanPrecision[c] - Features * Math.Log(degreesOfFreedom[c]));
        }
    }

    public double[] Concentration { get; }

    public double[] MeanPrecision { get; }

    public double[] DegreesOfFreedom { get; }

    /// <inheritdoc />
    protected override double LogWeight(int component) => _logWeights[component];

    /// <summary>
    /// The evidence lower bound without its constant terms, as scikit-learn computes it.
    /// </summary>
    /// <param name="entropy">The entropy of the responsibilities behind these parameters.</param>
    public double LowerBound(double entropy)
    {
        double bound = entropy;
        for (int c = 0; c < Components; c++)
        {
            double freedom = DegreesOfFreedom[c];
            bound += freedom * (LogDeterminantOfFactor(c) - 0.5 * Features * Math.Log(freedom))
                + 0.5 * freedom * Features * Math.Log(2.0) - 0.5 * Features * Math.Log(MeanPrecision[c]);
            for (int j = 0; j < Features; j++) bound += StatisticalSpecialFunctions.LogGamma(0.5 * (freedom - j));
        }

        if (Concentration.Length == Components)
        {
            return bound - StatisticalSpecialFunctions.LogGamma(Concentration.Sum())
                + Concentration.Sum(StatisticalSpecialFunctions.LogGamma);
        }

        for (int c = 0; c < Components; c++)
        {
            bound += StatisticalSpecialFunctions.LogBeta(Concentration[2 * c], Concentration[2 * c + 1]);
        }

        return bound;
    }

    /// <summary>These parameters without some components, whose weight goes to the others.</summary>
    public BayesianMixtureParameters Keep(int[] components, CovarianceType type)
    {
        double[] Rows(double[] values, int width)
            => components.SelectMany(c => Enumerable.Range(c * width, width)).Select(i => values[i]).ToArray();

        return new BayesianMixtureParameters(
            type, Rows(Concentration, Concentration.Length / Components), Rows(MeanPrecision, 1), Rows(DegreesOfFreedom, 1),
            Rows(Means, Features),
            type == CovarianceType.Tied ? Covariances : Rows(Covariances, Covariances.Length / Components));
    }

    /// <summary>
    /// The log density of each row when the means and covariances are averaged over their posterior: a mixture of Student t
    /// densities.
    /// </summary>
    /// <param name="x">The data [rows, columns].</param>
    /// <param name="type">The covariance type.</param>
    /// <param name="fittedComponents">The number of components of the fit, which share a tied covariance.</param>
    public double[] PredictiveLogDensities(double[] x, CovarianceType type, int fittedComponents)
    {
        int n = x.Length / Features;
        bool perFeature = type == CovarianceType.Diagonal;
        // Each entry is one t density: per component, and for diagonal covariances also per feature.
        int width = perFeature ? Features : 1;
        int size = perFeature ? 1 : Features;
        var distances = perFeature ? StandardizedSquares(x) : new double[n * Components];
        if (!perFeature) SquaredDistances(x, n, distances);

        var constants = new double[Components];
        var scales = new double[Components];
        var exponents = new double[Components];
        for (int c = 0; c < Components; c++)
        {
            // The updates of the fit are those of a precision that pools all features (spherical) or all components (tied),
            // with the evidence divided by their number, so that number multiplies the degrees of freedom.
            double evidence = DegreesOfFreedom[c] * type switch
            {
                CovarianceType.Spherical => Features,
                CovarianceType.Tied => fittedComponents,
                _ => 1
            };
            double freedom = type is CovarianceType.Full or CovarianceType.Tied ? evidence + 1 - Features : evidence;
            scales[c] = evidence * (1.0 + 1.0 / MeanPrecision[c]);
            exponents[c] = 0.5 * (freedom + size);
            constants[c] = Math.Log(Weights[c]) + LogDeterminantOfFactor(c) + width * (
                StatisticalSpecialFunctions.LogGamma(exponents[c]) - StatisticalSpecialFunctions.LogGamma(0.5 * freedom)
                - 0.5 * size * Math.Log(Math.PI * scales[c]));
        }

        var densities = new double[n];
        var logs = new double[Components];
        for (int i = 0; i < n; i++)
        {
            for (int c = 0; c < Components; c++)
            {
                double sum = 0.0;
                int first = (i * Components + c) * width;
                for (int j = first; j < first + width; j++) sum += Math.Log(1.0 + distances[j] / scales[c]);
                logs[c] = constants[c] - exponents[c] * sum;
            }

            double highest = logs.Max();
            densities[i] = highest + Math.Log(logs.Sum(value => Math.Exp(value - highest)));
        }

        return densities;
    }

    private static double[] ExpectedWeights(double[] concentration, int components)
    {
        var weights = new double[components];
        if (concentration.Length == components)
        {
            double total = concentration.Sum();
            for (int c = 0; c < components; c++) weights[c] = concentration[c] / total;
            return weights;
        }

        double left = 1.0;
        for (int c = 0; c < components; c++)
        {
            double sum = concentration[2 * c] + concentration[2 * c + 1];
            weights[c] = concentration[2 * c] / sum * left;
            left *= concentration[2 * c + 1] / sum;
        }

        double all = weights.Sum();
        for (int c = 0; c < components; c++) weights[c] /= all;
        return weights;
    }

    private static double[] ExpectedLogWeights(double[] concentration, int components)
    {
        var logs = new double[components];
        if (concentration.Length == components)
        {
            double total = StatisticalSpecialFunctions.Digamma(concentration.Sum());
            for (int c = 0; c < components; c++) logs[c] = StatisticalSpecialFunctions.Digamma(concentration[c]) - total;
            return logs;
        }

        double left = 0.0;
        for (int c = 0; c < components; c++)
        {
            double sum = StatisticalSpecialFunctions.Digamma(concentration[2 * c] + concentration[2 * c + 1]);
            logs[c] = StatisticalSpecialFunctions.Digamma(concentration[2 * c]) - sum + left;
            left += StatisticalSpecialFunctions.Digamma(concentration[2 * c + 1]) - sum;
        }

        return logs;
    }
}
