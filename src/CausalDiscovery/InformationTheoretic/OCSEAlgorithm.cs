using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Models.Options;

namespace AiDotNet.CausalDiscovery.InformationTheoretic;

/// <summary>
/// oCSE — optimal Causation Entropy for causal network inference.
/// </summary>
/// <remarks>
/// <para>
/// oCSE uses causation entropy — how much the present of one variable tells about the next value of another,
/// beyond what a set of other variables already tells — to find the direct causes of every variable of a
/// time series. The rows of the data are consecutive time points.
/// </para>
/// <para>
/// <b>Algorithm:</b> for every target Y,
/// <list type="number">
/// <item>Causation entropy: CE(X→Y|K) = I(Y[t+1]; X[t] | K[t]), here with its closed form for Gaussian variables.</item>
/// <item>Aggregative discovery (Algorithm 2.1): starting from the empty set, add the variable with the largest
///   causation entropy given the ones already found, as long as that entropy is significant. Y's own present is a
///   candidate like every other variable.</item>
/// <item>Progressive removal (Algorithm 2.2): drop, one at a time, every variable whose causation entropy given the
///   remaining ones is not significant.</item>
/// <item>Significance (Section 4.2) comes from a permutation test: the entropy must exceed the 1 - alpha quantile of
///   the entropies obtained after shuffling the candidate's time points.</item>
/// </list>
/// </para>
/// <para>
/// <b>The graph can have cycles.</b> An edge X → Y says that X at one time point drives Y at the next, so X → Y → X is
/// an ordinary feedback loop and not a contradiction; directed loops are one of the network classes the paper
/// analyzes (Section 3.3.2). The effect of a variable on its own next value is conditioned on, but not reported: the
/// diagonal of the graph is zero.
/// </para>
/// <para>
/// <b>For Beginners:</b> oCSE asks "does knowing X today improve my forecast of Y tomorrow, given everything else I
/// already use for the forecast, Y itself included?" Only the variables that still help are reported as causes.
/// </para>
/// <para>
/// Reference: Sun et al. (2015), "Causal Network Inference by Optimal Causation Entropy",
/// SIAM Journal on Applied Dynamical Systems.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelDomain(ModelDomain.Causal)]
[ModelDomain(ModelDomain.TimeSeries)]
[ModelCategory(ModelCategory.CausalModel)]
[ModelCategory(ModelCategory.Statistical)]
[ModelTask(ModelTask.CausalInference)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Matrix<>), typeof(Matrix<>))]
[ResearchPaper("Causal Network Inference by Optimal Causation Entropy", "https://doi.org/10.1137/140956166", Year = 2015, Authors = "Jie Sun, Dane Taylor, Erik M. Bollt")]
public class OCSEAlgorithm<T> : InfoTheoreticBase<T>
{
    /// <summary>The number r of random permutations of a test (Section 4.4 uses 1000).</summary>
    private const int Permutations = 1000;

    /// <summary>Share of a column's variance below which nothing of it is left after conditioning.</summary>
    private const double RedundantShare = 1e-10;

    /// <inheritdoc/>
    public override string Name => "oCSE";

    /// <inheritdoc/>
    public override bool SupportsNonlinear => false;

    /// <inheritdoc/>
    public override bool SupportsTimeSeries => true;

    private readonly double _minimumEntropy;
    private readonly double _alpha = 0.01;
    private readonly int _seed;

    /// <summary>
    /// Initializes oCSE with optional configuration.
    /// </summary>
    /// <param name="options">
    /// <see cref="CausalDiscoveryOptions.SignificanceLevel"/> (default 0.01, the paper's threshold of 99 %),
    /// <see cref="CausalDiscoveryOptions.EdgeThreshold"/>, a causation entropy in nats that an edge has to exceed in
    /// addition to being significant (default 0), and <see cref="CausalDiscoveryOptions.Seed"/> of the permutations
    /// (default 42) are used.
    /// </param>
    public OCSEAlgorithm(CausalDiscoveryOptions? options = null)
    {
        ApplyInfoOptions(options);
        _minimumEntropy = Math.Max(0, options?.EdgeThreshold ?? 0);
        _seed = options?.Seed ?? 42;
        if (options?.SignificanceLevel is not { } alpha) return;
        if (!(alpha > 0 && alpha < 1))
            throw new ArgumentOutOfRangeException(nameof(options), alpha, "SignificanceLevel must be between 0 and 1.");
        _alpha = alpha;
    }

    /// <inheritdoc/>
    private protected override void OnStructureDiscovered(Matrix<T> data, CausalGraph<T> graph) => graph.IsLaggedSummary = true;

    /// <inheritdoc/>
    protected override Matrix<T> DiscoverStructureCore(Matrix<T> data)
    {
        int n = data.Rows;
        int d = data.Columns;
        int transitions = n - 1;

        if (d < 2)
            throw new ArgumentException($"oCSE requires at least 2 variables, got {d}.");
        if (transitions < d + 3)
            throw new ArgumentException($"oCSE requires at least {d + 4} time points for {d} variables, got {n}.");

        double[] values = CausalTensorHelpers.ToDoubles(Tensor<T>.FromMatrix(data));
        var present = new double[d][];
        var next = new double[d][];
        for (int j = 0; j < d; j++)
        {
            present[j] = UnitColumn(values, d, j, transitions);
            next[j] = UnitColumn(values, d, d + j, transitions);
        }

        var random = Tensors.Helpers.RandomHelper.CreateSeededRandom(_seed);
        var weights = new double[d * d];
        for (int target = 0; target < d; target++)
        {
            foreach (var (cause, entropy) in CausesOf(next[target], present, random))
                if (cause != target) weights[cause * d + target] = entropy;
        }

        return new Tensor<T>(ConversionsHelper.FromDoubles<T>(weights), new[] { d, d }).ToMatrix();
    }

    /// <summary>
    /// The direct causes of one variable, given as its values at the next time point, with the causation entropy of each
    /// given all the others.
    /// </summary>
    private List<(int Cause, double Entropy)> CausesOf(double[] next, double[][] present, Random random)
    {
        var causes = new List<int>();
        var remaining = Enumerable.Range(0, present.Length).ToList();

        // Algorithm 2.1. The conditioning set must leave degrees of freedom for the correlation that is tested.
        while (remaining.Count > 0 && causes.Count < next.Length - 3)
        {
            var given = new Conditioning(next, causes.Select(c => present[c]));
            int best = remaining[0];
            double largest = -1;
            foreach (int candidate in remaining)
            {
                double entropy = given.Entropy(present[candidate]);
                if (entropy <= largest) continue;
                largest = entropy;
                best = candidate;
            }

            if (!IsSignificant(given, present[best], largest, random)) break;
            causes.Add(best);
            remaining.Remove(best);
        }

        // Algorithm 2.2.
        foreach (int candidate in causes.ToArray())
        {
            var given = new Conditioning(next, causes.Where(c => c != candidate).Select(c => present[c]));
            if (!IsSignificant(given, present[candidate], given.Entropy(present[candidate]), random))
                causes.Remove(candidate);
        }

        return causes
            .Select(cause => (cause, new Conditioning(next, causes.Where(c => c != cause).Select(c => present[c]))
                .Entropy(present[cause])))
            .ToList();
    }

    /// <summary>
    /// The permutation test of Section 4.2: whether more than a share of 1 - alpha of the causation entropies computed
    /// with the candidate's time points shuffled, and everything else unchanged, lies below the observed one.
    /// </summary>
    private bool IsSignificant(Conditioning given, double[] candidate, double observed, Random random)
    {
        if (observed <= _minimumEntropy) return false;

        // Observed is insignificant as soon as this many permutations reach it.
        int allowed = (int)Math.Ceiling(_alpha * Permutations) - 1;
        var shuffled = (double[])candidate.Clone();
        for (int permutation = 0, reached = 0; permutation < Permutations; permutation++)
        {
            for (int i = shuffled.Length - 1; i > 0; i--)
            {
                int other = random.Next(i + 1);
                (shuffled[i], shuffled[other]) = (shuffled[other], shuffled[i]);
            }

            if (given.Entropy(shuffled) >= observed && ++reached > allowed) return false;
        }

        return true;
    }

    /// <summary>
    /// One variable at <paramref name="count"/> consecutive time points, centered and with unit length; all zeros when it is
    /// constant.
    /// </summary>
    private static double[] UnitColumn(double[] values, int stride, int first, int count)
    {
        var column = new double[count];
        CausalColumns.Center(values, stride, first, column);
        double length = Math.Sqrt(Dot(column, column));
        for (int i = 0; i < count && length > 0; i++) column[i] /= length;
        return column;
    }

    private static double Dot(double[] a, double[] b)
    {
        double sum = 0;
        for (int i = 0; i < a.Length; i++) sum += a[i] * b[i];
        return sum;
    }

    /// <summary>
    /// Gaussian causation entropies CE(X→Y|K) = -1/2 log(1 - r²) for one target Y and one conditioning set K, where r is
    /// the partial correlation of the next Y and the present X given the present K (Eq. 3.21).
    /// </summary>
    private sealed class Conditioning
    {
        /// <summary>An orthonormal basis of the conditioning columns.</summary>
        private readonly List<double[]> _basis = new();

        /// <summary>What the conditioning columns leave of the target, with unit length; null when nothing is left.</summary>
        private readonly double[]? _target;

        public Conditioning(double[] target, IEnumerable<double[]> given)
        {
            foreach (var column in given)
                if (Remainder(column) is { } direction) _basis.Add(direction);
            _target = Remainder(target);
        }

        public double Entropy(double[] source)
        {
            if (_target is null) return 0;
            double left = 1;
            foreach (var direction in _basis)
            {
                double share = Dot(direction, source);
                left -= share * share;
            }

            if (left <= RedundantShare) return 0;

            // The target has no component along the basis, so the source need not be projected.
            double covariance = Dot(_target, source);
            double unexplained = Math.Max(1 - (covariance * covariance / left), 1e-15);
            return -0.5 * Math.Log(unexplained);
        }

        /// <summary>The unit vector of what the basis leaves of a unit column (Gram-Schmidt, repeated for accuracy).</summary>
        private double[]? Remainder(double[] column)
        {
            var rest = (double[])column.Clone();
            for (int pass = 0; pass < 2; pass++)
            {
                foreach (var direction in _basis)
                {
                    double share = Dot(direction, rest);
                    for (int i = 0; i < rest.Length; i++) rest[i] -= share * direction[i];
                }
            }

            double squares = Dot(rest, rest);
            if (squares <= RedundantShare) return null;
            double length = Math.Sqrt(squares);
            for (int i = 0; i < rest.Length; i++) rest[i] /= length;
            return rest;
        }
    }
}
