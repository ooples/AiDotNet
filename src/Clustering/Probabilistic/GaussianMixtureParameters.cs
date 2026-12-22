using AiDotNet.Clustering.Options;

namespace AiDotNet.Clustering.Probabilistic;

/// <summary>
/// The parameters of a Gaussian mixture in double, with the expectation and maximization steps, as in scikit-learn's
/// <c>GaussianMixture</c>. Covariances are kept in the shape of their type: [k, d, d] full, [d, d] tied, [k, d] diagonal
/// and [k] spherical, all row-major.
/// </summary>
internal sealed class GaussianMixtureParameters
{
    private const string IllDefined =
        "A component's covariance is not positive definite, for instance because it holds a single row or copies of one row. " +
        "Use fewer components, raise RegularizationCovariance, or scale the data; with float data, double may also help.";

    private readonly CovarianceType _type;
    private readonly int _k;
    private readonly int _d;

    // Factors P with P P^T = the precision matrix (its square roots for the diagonal types), and log det P per component.
    private readonly double[] _factors;
    private readonly double[] _logDeterminants;

    public GaussianMixtureParameters(CovarianceType type, double[] weights, double[] means, double[] covariances)
        : this(type, weights, means, covariances, FactorsOfInverse(type, covariances, means.Length / weights.Length))
    {
    }

    private GaussianMixtureParameters(
        CovarianceType type, double[] weights, double[] means, double[] covariances, double[] factors)
    {
        _type = type;
        _k = weights.Length;
        _d = means.Length / weights.Length;
        Weights = weights;
        Means = means;
        Covariances = covariances;
        _factors = factors;
        _logDeterminants = new double[_k];
        for (int c = 0; c < _k; c++) _logDeterminants[c] = LogDeterminant(c);
    }

    public double[] Weights { get; }

    public double[] Means { get; }

    public double[] Covariances { get; }

    /// <summary>The number of values a covariance or precision of this type has.</summary>
    public static int[] ShapeOf(CovarianceType type, int k, int d) => type switch
    {
        CovarianceType.Full => new[] { k, d, d },
        CovarianceType.Tied => new[] { d, d },
        CovarianceType.Diagonal => new[] { k, d },
        CovarianceType.Spherical => new[] { k },
        _ => throw new ArgumentOutOfRangeException(nameof(type), type, "Unknown covariance type.")
    };

    /// <summary>Parameters given by their precisions (inverse covariances) instead of covariances.</summary>
    public static GaussianMixtureParameters FromPrecisions(
        CovarianceType type, double[] weights, double[] means, double[] precisions)
        => new(type, weights, means, Inverse(type, precisions, means.Length / weights.Length));

    /// <summary>The inverses of covariances or precisions of the given type.</summary>
    public static double[] Inverse(CovarianceType type, double[] matrices, int d)
    {
        var factors = FactorsOfInverse(type, matrices, d);
        if (type is CovarianceType.Diagonal or CovarianceType.Spherical) return Array.ConvertAll(factors, f => f * f);

        // The inverse is P P^T, with P upper triangular.
        var inverse = new double[factors.Length];
        for (int offset = 0; offset < factors.Length; offset += d * d)
        {
            for (int i = 0; i < d; i++)
            {
                for (int j = 0; j <= i; j++)
                {
                    double sum = 0.0;
                    for (int m = i; m < d; m++) sum += factors[offset + i * d + m] * factors[offset + j * d + m];
                    inverse[offset + i * d + j] = sum;
                    inverse[offset + j * d + i] = sum;
                }
            }
        }

        return inverse;
    }

    /// <summary>
    /// The E step: log responsibilities [n, k] in <paramref name="logResponsibilities"/>, and the log density of each row.
    /// </summary>
    public double[] Expect(double[] x, double[] logResponsibilities)
    {
        int n = x.Length / _d;
        var logDensities = new double[n];
        if (n == 0) return logDensities;
        double constant = -0.5 * _d * Math.Log(2.0 * Math.PI);
        SquaredDistances(x, n, logResponsibilities);
        var offsets = new double[_k];
        for (int c = 0; c < _k; c++) offsets[c] = constant + _logDeterminants[c] + Math.Log(Weights[c]);
        for (int i = 0; i < n; i++)
        {
            int row = i * _k;
            double highest = double.NegativeInfinity;
            for (int c = 0; c < _k; c++)
            {
                double value = offsets[c] - 0.5 * logResponsibilities[row + c];
                logResponsibilities[row + c] = value;
                if (value > highest) highest = value;
            }

            double sum = 0.0;
            for (int c = 0; c < _k; c++) sum += Math.Exp(logResponsibilities[row + c] - highest);
            double logDensity = highest + Math.Log(sum);
            logDensities[i] = logDensity;
            for (int c = 0; c < _k; c++) logResponsibilities[row + c] -= logDensity;
        }

        return logDensities;
    }

    /// <summary>
    /// The M step from the responsibilities [n, k]. The weights are the summed responsibilities, not yet divided by their
    /// total: the caller does that.
    /// </summary>
    public static GaussianMixtureParameters Maximize(
        double[] x, double[] responsibilities, int k, CovarianceType type, double regularization, Func<double[], double[]> toWeights)
    {
        int n = responsibilities.Length / k;
        int d = x.Length / n;
        var engine = AiDotNetEngine.Current;
        var totals = new double[k];
        for (int i = 0; i < responsibilities.Length; i++) totals[i % k] += responsibilities[i];
        for (int c = 0; c < k; c++) totals[c] += 10 * 2.220446049250313e-16;

        var transposed = new double[responsibilities.Length];
        for (int i = 0; i < n; i++)
        {
            for (int c = 0; c < k; c++) transposed[c * n + i] = responsibilities[i * k + c];
        }

        var memberships = new Tensor<double>(transposed, new[] { k, n });
        var means = engine.TensorMatMul(memberships, new Tensor<double>(x, new[] { n, d })).ToArray();
        for (int i = 0; i < means.Length; i++) means[i] /= totals[i / d];

        double[] covariances;
        switch (type)
        {
            case CovarianceType.Full:
                covariances = new double[k * d * d];
                for (int c = 0; c < k; c++)
                {
                    var scatter = Scatter(x, n, d, means, c, transposed);
                    for (int i = 0; i < scatter.Length; i++) covariances[c * d * d + i] = scatter[i] / totals[c];
                }

                break;
            case CovarianceType.Tied:
                covariances = TiedScatter(x, n, d, means, totals);
                double all = totals.Sum();
                for (int i = 0; i < covariances.Length; i++) covariances[i] /= all;
                break;
            default:
                var variances = new double[k * d];
                for (int c = 0; c < k; c++)
                {
                    for (int i = 0; i < n; i++)
                    {
                        double share = transposed[c * n + i];
                        if (share == 0.0) continue;
                        for (int j = 0; j < d; j++)
                        {
                            double difference = x[i * d + j] - means[c * d + j];
                            variances[c * d + j] += share * difference * difference;
                        }
                    }

                    for (int j = 0; j < d; j++) variances[c * d + j] /= totals[c];
                }

                covariances = type == CovarianceType.Diagonal
                    ? variances
                    : Enumerable.Range(0, k).Select(c => variances.Skip(c * d).Take(d).Average()).ToArray();
                for (int i = 0; i < covariances.Length; i++) covariances[i] += regularization;
                break;
        }

        if (type is CovarianceType.Full or CovarianceType.Tied)
        {
            for (int offset = 0; offset < covariances.Length; offset += d * d)
            {
                for (int j = 0; j < d; j++) covariances[offset + j * d + j] += regularization;
            }
        }

        return new GaussianMixtureParameters(type, toWeights(totals), means, covariances);
    }

    /// <summary>
    /// Fills <paramref name="samples"/> [count, d], which holds standard normal draws, with draws from the components
    /// given by <paramref name="components"/>.
    /// </summary>
    public void Shape(double[] samples, int[] components)
    {
        var roots = _type is CovarianceType.Full or CovarianceType.Tied ? Cholesky(Covariances, _d) : Array.Empty<double>();
        var drawn = new double[_d];
        for (int i = 0; i < components.Length; i++)
        {
            int c = components[i];
            Array.Copy(samples, i * _d, drawn, 0, _d);
            for (int j = 0; j < _d; j++)
            {
                double value;
                if (_type == CovarianceType.Diagonal) value = Math.Sqrt(Covariances[c * _d + j]) * drawn[j];
                else if (_type == CovarianceType.Spherical) value = Math.Sqrt(Covariances[c]) * drawn[j];
                else
                {
                    value = 0.0;
                    int root = (_type == CovarianceType.Full ? c * _d * _d : 0) + j * _d;
                    for (int m = 0; m <= j; m++) value += roots[root + m] * drawn[m];
                }

                samples[i * _d + j] = Means[c * _d + j] + value;
            }
        }
    }

    /// <summary>Squared Mahalanobis distances [n, k] of the rows to the components.</summary>
    private void SquaredDistances(double[] x, int n, double[] distances)
    {
        if (_type is CovarianceType.Diagonal or CovarianceType.Spherical)
        {
            for (int i = 0; i < n; i++)
            {
                for (int c = 0; c < _k; c++)
                {
                    double sum = 0.0;
                    for (int j = 0; j < _d; j++)
                    {
                        double difference = (x[i * _d + j] - Means[c * _d + j])
                            * _factors[_type == CovarianceType.Diagonal ? c * _d + j : c];
                        sum += difference * difference;
                    }

                    distances[i * _k + c] = sum;
                }
            }

            return;
        }

        var engine = AiDotNetEngine.Current;
        for (int c = 0; c < _k; c++)
        {
            var centered = new double[x.Length];
            for (int i = 0; i < centered.Length; i++) centered[i] = x[i] - Means[c * _d + i % _d];
            var factor = new double[_d * _d];
            Array.Copy(_factors, _type == CovarianceType.Full ? c * _d * _d : 0, factor, 0, factor.Length);
            var whitened = engine.TensorMatMul(
                new Tensor<double>(centered, new[] { n, _d }), new Tensor<double>(factor, new[] { _d, _d })).ToArray();
            for (int i = 0; i < n; i++)
            {
                double sum = 0.0;
                for (int j = 0; j < _d; j++) sum += whitened[i * _d + j] * whitened[i * _d + j];
                distances[i * _k + c] = sum;
            }
        }
    }

    /// <summary>
    /// X^T X minus the sum of total_c mean_c mean_c^T, which is the scatter within the components when every row's
    /// responsibilities sum to one. It is evaluated around the column means, so that a large offset of the data does not
    /// cancel its spread; the terms with <c>shift</c> make it the same value.
    /// </summary>
    private static double[] TiedScatter(double[] x, int n, int d, double[] means, double[] totals)
    {
        var shift = new double[d];
        for (int i = 0; i < x.Length; i++) shift[i % d] += x[i];
        for (int j = 0; j < d; j++) shift[j] /= n;
        var scatter = Scatter(x, n, d, shift, 0, null);
        var pull = new double[d];
        for (int c = 0; c < totals.Length; c++)
        {
            for (int j = 0; j < d; j++) pull[j] += totals[c] * (means[c * d + j] - shift[j]);
        }

        double surplus = n - totals.Sum();
        for (int a = 0; a < d; a++)
        {
            for (int b = 0; b < d; b++)
            {
                double between = 0.0;
                for (int c = 0; c < totals.Length; c++)
                {
                    between += totals[c] * (means[c * d + a] - shift[a]) * (means[c * d + b] - shift[b]);
                }

                scatter[a * d + b] += surplus * shift[a] * shift[b] - shift[a] * pull[b] - pull[a] * shift[b] - between;
            }
        }

        return scatter;
    }

    /// <summary>For component c, or for its mean with equal shares, the sum of r_ic (x_i - mean_c)(x_i - mean_c)^T.</summary>
    private static double[] Scatter(double[] x, int n, int d, double[] means, int c, double[]? transposed)
    {
        var centered = new double[x.Length];
        var weighted = new double[x.Length];
        for (int i = 0; i < n; i++)
        {
            double share = transposed is null ? 1.0 : transposed[c * n + i];
            for (int j = 0; j < d; j++)
            {
                double value = x[i * d + j] - means[c * d + j];
                centered[i * d + j] = value;
                weighted[j * n + i] = share * value;
            }
        }

        return AiDotNetEngine.Current.TensorMatMul(
            new Tensor<double>(weighted, new[] { d, n }), new Tensor<double>(centered, new[] { n, d })).ToArray();
    }

    private double LogDeterminant(int c)
    {
        double sum = 0.0;
        for (int j = 0; j < _d; j++)
        {
            sum += Math.Log(_type switch
            {
                CovarianceType.Full => _factors[c * _d * _d + j * _d + j],
                CovarianceType.Tied => _factors[j * _d + j],
                CovarianceType.Diagonal => _factors[c * _d + j],
                _ => _factors[c]
            });
        }

        return sum;
    }

    /// <summary>P with P P^T = the inverse of each matrix: upper triangular, or the reciprocal square roots.</summary>
    private static double[] FactorsOfInverse(CovarianceType type, double[] matrices, int d)
    {
        if (type is CovarianceType.Diagonal or CovarianceType.Spherical)
        {
            return Array.ConvertAll(matrices, value =>
                value > 0.0 && !double.IsInfinity(value) ? 1.0 / Math.Sqrt(value) : throw new InvalidOperationException(IllDefined));
        }

        var lower = Cholesky(matrices, d);
        var factors = new double[lower.Length];
        for (int offset = 0; offset < lower.Length; offset += d * d)
        {
            // Column c of L^-1 by forward substitution, stored as row c: the transpose of L^-1.
            for (int c = 0; c < d; c++)
            {
                for (int i = c; i < d; i++)
                {
                    double value = i == c ? 1.0 : 0.0;
                    for (int m = c; m < i; m++) value -= lower[offset + i * d + m] * factors[offset + c * d + m];
                    factors[offset + c * d + i] = value / lower[offset + i * d + i];
                }
            }
        }

        return factors;
    }

    /// <summary>The lower Cholesky factor of each [d, d] block.</summary>
    private static double[] Cholesky(double[] matrices, int d)
    {
        var lower = new double[matrices.Length];
        for (int offset = 0; offset < matrices.Length; offset += d * d)
        {
            for (int i = 0; i < d; i++)
            {
                for (int j = 0; j <= i; j++)
                {
                    double value = matrices[offset + i * d + j];
                    for (int m = 0; m < j; m++) value -= lower[offset + i * d + m] * lower[offset + j * d + m];
                    if (i != j)
                    {
                        lower[offset + i * d + j] = value / lower[offset + j * d + j];
                        continue;
                    }

                    if (!(value > 0.0) || double.IsInfinity(value)) throw new InvalidOperationException(IllDefined);
                    lower[offset + i * d + i] = Math.Sqrt(value);
                }
            }
        }

        return lower;
    }
}
