using AiDotNet.Helpers;

namespace AiDotNet.CausalDiscovery.Bayesian;

/// <summary>
/// The Bayesian Gaussian equivalent (BGe) marginal likelihood log p(D | G) of linear Gaussian networks (Geiger and
/// Heckerman 1994, 2002), as corrected by Kuipers, Moffa and Heckerman (2014). It is a sum over the variables, each given
/// its parents, and is the same for all graphs that imply the same conditional independences.
/// </summary>
/// <remarks>
/// The Normal-Wishart prior has the usual parameters: mean 0, alpha_mu = 1, alpha_w = d + 2 and the scale matrix t I with
/// t = alpha_mu (alpha_w - d - 1) / (alpha_mu + 1). The data are taken as standardized, so the score doesn't depend on
/// their units. An instance keeps computed scores and must not be used by two threads at once.
/// </remarks>
internal sealed class BgeScore
{
    private const double PriorScale = 0.5;

    /// <summary>The scores kept for one variable; beyond this number they are dropped and collected again.</summary>
    private const int MaxKnownScores = 50000;

    private readonly GaussianStatistics _statistics;
    private readonly double[] _constants;
    private readonly Dictionary<ulong[], double>[] _known;
    private readonly ulong[] _key;
    private readonly int[] _family;
    private readonly double[] _factor;

    public BgeScore(GaussianStatistics statistics)
    {
        _statistics = statistics;
        int n = statistics.Samples, d = statistics.Variables;
        _key = new ulong[(d + 63) / 64];
        _family = new int[d];
        _factor = new double[d * d];
        _known = new Dictionary<ulong[], double>[d];
        for (int j = 0; j < d; j++) _known[j] = new Dictionary<ulong[], double>(new ParentSets());

        // Everything that depends on the number of parents only; alpha_w - d = 2.
        _constants = new double[d];
        for (int parents = 0; parents < d; parents++)
        {
            _constants[parents] = (-0.5 * Math.Log(n + 1.0)) - (0.5 * n * Math.Log(Math.PI))
                + StatisticalSpecialFunctions.LogGamma((n + 3.0 + parents) / 2)
                - StatisticalSpecialFunctions.LogGamma((3.0 + parents) / 2)
                + (0.5 * (3 + (2 * parents)) * Math.Log(PriorScale));
        }
    }

    /// <summary>log p(D | G) for a row-major [d x d] graph in which entry [i, j] is the edge i -> j.</summary>
    public double LogLikelihood(bool[] graph)
    {
        double sum = 0;
        for (int j = 0; j < _statistics.Variables; j++) sum += Local(graph, j);
        return sum;
    }

    private double Local(bool[] graph, int variable)
    {
        int d = _statistics.Variables, parents = 0;
        Array.Clear(_key, 0, _key.Length);
        for (int i = 0; i < d; i++)
        {
            if (!graph[(i * d) + variable]) continue;
            _family[parents++] = i;
            _key[i / 64] |= 1UL << (i % 64);
        }

        var known = _known[variable];
        if (known.TryGetValue(_key, out double score)) return score;

        // Cholesky factorization of the posterior scale matrix of the parents followed by the variable.
        int n = _statistics.Samples;
        _family[parents] = variable;
        double logParents = 0, logPivot = 0;
        for (int r = 0; r <= parents; r++)
        {
            for (int c = 0; c <= r; c++)
            {
                double value = (n * _statistics.Correlation(_family[r], _family[c])) + (r == c ? PriorScale : 0);
                for (int m = 0; m < c; m++) value -= _factor[(r * d) + m] * _factor[(c * d) + m];
                if (r != c)
                {
                    _factor[(r * d) + c] = value / _factor[(c * d) + c];
                    continue;
                }

                // The matrix is at least PriorScale I, so a smaller pivot is rounding.
                value = Math.Max(value, PriorScale);
                _factor[(r * d) + r] = Math.Sqrt(value);
                logPivot = Math.Log(value);
                if (r < parents) logParents += logPivot;
            }
        }

        score = _constants[parents] + (0.5 * (n + 2 + parents) * logParents)
            - (0.5 * (n + 3 + parents) * (logParents + logPivot));
        if (known.Count >= MaxKnownScores) known.Clear();
        known[(ulong[])_key.Clone()] = score;
        return score;
    }

    private sealed class ParentSets : IEqualityComparer<ulong[]>
    {
        public bool Equals(ulong[]? x, ulong[]? y)
        {
            if (x is null || y is null) return ReferenceEquals(x, y);
            for (int i = 0; i < x.Length; i++)
                if (x[i] != y[i]) return false;
            return true;
        }

        public int GetHashCode(ulong[] set)
        {
            ulong hash = 14695981039346656037UL;
            foreach (ulong part in set) hash = (hash ^ part ^ (part >> 32)) * 1099511628211UL;
            return (int)(hash ^ (hash >> 32));
        }
    }
}
