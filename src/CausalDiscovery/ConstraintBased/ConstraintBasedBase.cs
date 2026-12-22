using AiDotNet.Enums;
using AiDotNet.Extensions;
using AiDotNet.Helpers;

namespace AiDotNet.CausalDiscovery.ConstraintBased;

/// <summary>
/// Base class for constraint-based causal discovery algorithms (PC, FCI, MMPC, etc.).
/// </summary>
/// <remarks>
/// <para>
/// Constraint-based methods learn causal structure by performing conditional independence (CI) tests.
/// They start with a complete graph and remove edges between variables that are found to be
/// conditionally independent given some set of other variables.
/// </para>
/// <para>
/// <b>For Beginners:</b> These algorithms work by asking "Are variables X and Y still related
/// after we account for other variables?" If not, there's no direct causal link between them.
/// By systematically testing all variable pairs, the algorithm builds a causal graph.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
public abstract class ConstraintBasedBase<T> : CausalDiscoveryBase<T>
{
    /// <inheritdoc/>
    public override CausalDiscoveryCategory Category => CausalDiscoveryCategory.ConstraintBased;

    /// <summary>
    /// Two-way weights in this family's output are undirected edges: the skeleton or CPDAG edges whose
    /// direction the data do not identify.
    /// </summary>
    private protected override bool TwoWayWeightsAreUndirected => true;

    /// <summary>
    /// Significance level (alpha) for conditional independence tests, between 0 and 1.
    /// </summary>
    protected double Alpha { get; set; } = 0.05;

    /// <summary>
    /// Maximum size of conditioning sets to test.
    /// </summary>
    protected int MaxConditioningSetSize { get; set; } = 3;

    /// <summary>
    /// Applies options from CausalDiscoveryOptions.
    /// </summary>
    protected void ApplyConstraintOptions(Models.Options.CausalDiscoveryOptions? options)
    {
        RejectForeignOptions(options);
        if (options == null) return;
        if (options.SignificanceLevel is { } alpha)
        {
            if (!(alpha > 0 && alpha < 1))
                throw new ArgumentOutOfRangeException(nameof(options), alpha, "SignificanceLevel must be between 0 and 1.");
            Alpha = alpha;
        }

        if (options.MaxConditioningSetSize is { } size)
        {
            if (size < 0)
                throw new ArgumentOutOfRangeException(nameof(options), size, "MaxConditioningSetSize must not be negative.");
            MaxConditioningSetSize = size;
        }

        if (options.IndependenceTest is { } test)
        {
            if (!Enum.IsDefined(typeof(ConditionalIndependenceTest), test))
                throw new ArgumentOutOfRangeException(nameof(options), test, "Unknown IndependenceTest.");
            _independenceTest = test;
        }

        Knowledge = new EdgeKnowledge(options.RequiredEdges, options.ForbiddenEdges);
    }

    private ConditionalIndependenceTest _independenceTest = ConditionalIndependenceTest.FisherZ;

    /// <summary>The edges the caller requires or forbids.</summary>
    private protected EdgeKnowledge Knowledge { get; private set; } = new(null, null);

    /// <summary>The configured independence test on <paramref name="data"/>.</summary>
    private protected IIndependenceTest IndependenceTestOf(Matrix<T> data)
    {
        if (_independenceTest == ConditionalIndependenceTest.FisherZ) return StatisticsOf(data);
        var values = new double[data.Rows * data.Columns];
        for (int i = 0; i < data.Rows; i++)
            for (int j = 0; j < data.Columns; j++)
                values[(i * data.Columns) + j] = NumOps.ToDouble(data[i, j]);
        return _independenceTest == ConditionalIndependenceTest.Kernel
            ? new KernelIndependence(values, data.Rows, data.Columns)
            : new CountIndependence(values, data.Rows, data.Columns,
                likelihoodRatio: _independenceTest == ConditionalIndependenceTest.GSquare);
    }

    /// <summary>
    /// Computes Pearson correlation between two columns of data; 0 when either column is constant.
    /// </summary>
    protected double ComputeCorrelation(Matrix<T> data, int col1, int col2) => StatisticsOf(data).Correlation(col1, col2);

    /// <summary>
    /// Signed linear effects for the edges of <paramref name="mask"/> (row-major [d x d]; an edge set in both
    /// directions is undirected).
    /// </summary>
    private protected Matrix<T> WeighEdges(Matrix<T> data, bool[] mask) => StructuralWeights(StatisticsOf(data), mask);

    /// <summary>
    /// Tests conditional independence between variables i and j given conditioning set,
    /// using Fisher's z-transform of partial correlation.
    /// </summary>
    protected bool TestCI(Matrix<T> data, int i, int j, List<int> condSet, double alpha)
        => StatisticsOf(data).FisherZPValue(i, j, condSet.ToArray(), condSet.Count) > alpha;

    /// <summary>
    /// Computes partial correlation between variables i and j given conditioning set; 0 when the conditioning set
    /// determines either of them exactly.
    /// </summary>
    protected double ComputePartialCorr(Matrix<T> data, int i, int j, List<int> condSet)
    {
        double r = StatisticsOf(data).PartialCorrelation(i, j, condSet.ToArray(), condSet.Count);
        return double.IsNaN(r) ? 0 : r;
    }

    /// <summary>
    /// The adjacency search of the PC and FCI algorithms in its order-independent ("stable") form (Colombo and
    /// Maathuis 2014): starting from the complete graph, an edge x - y is removed when x and y are independent given
    /// some subset of the current neighbours of x, or of y, for subsets of growing size. Edges are removed only after
    /// all tests of one size. An edge that is forbidden in both directions is removed without a test.
    /// </summary>
    /// <param name="test">The independence test on the data.</param>
    /// <returns>
    /// The adjacencies, and for each removed pair (smaller index first) the union of the sets that separated it.
    /// </returns>
    private protected (bool[,] Adjacent, Dictionary<(int, int), HashSet<int>> Separators) StableSkeleton(
        IIndependenceTest test)
    {
        int d = test.Variables;
        Knowledge.CheckVariables(d);
        var adjacent = new bool[d, d];
        for (int i = 0; i < d; i++)
            for (int j = 0; j < d; j++)
                adjacent[i, j] = i != j;

        var separators = new Dictionary<(int, int), HashSet<int>>();
        var given = new int[d];
        for (int size = 0; size <= MaxConditioningSetSize; size++)
        {
            var neighbours = new int[d][];
            int largestDegree = 0;
            for (int x = 0; x < d; x++)
            {
                neighbours[x] = Adjacencies(adjacent, x);
                largestDegree = Math.Max(largestDegree, neighbours[x].Length);
            }

            if (largestDegree - 1 < size) break;

            var separated = new HashSet<(int, int)>();
            for (int x = 0; x < d; x++)
            {
                foreach (int y in neighbours[x])
                {
                    if (size == 0 && Knowledge.Separates(x, y))
                    {
                        var forbidden = x < y ? (x, y) : (y, x);
                        separators[forbidden] = new HashSet<int>();
                        separated.Add(forbidden);
                        continue;
                    }

                    var candidates = neighbours[x].Where(z => z != y).ToArray();
                    foreach (int[] subset in Subsets(candidates.Length, size))
                    {
                        for (int s = 0; s < size; s++) given[s] = candidates[subset[s]];
                        if (test.PValue(x, y, given, size) <= Alpha) continue;

                        var pair = x < y ? (x, y) : (y, x);
                        if (!separators.TryGetValue(pair, out var separator))
                            separators[pair] = separator = new HashSet<int>();
                        for (int s = 0; s < size; s++) separator.Add(given[s]);
                        separated.Add(pair);
                    }
                }
            }

            foreach (var (x, y) in separated)
            {
                adjacent[x, y] = false;
                adjacent[y, x] = false;
            }
        }

        return (adjacent, separators);
    }

    private static int[] Adjacencies(bool[,] adjacent, int x)
    {
        var result = new List<int>();
        for (int y = 0; y < adjacent.GetLength(0); y++)
            if (adjacent[x, y]) result.Add(y);
        return result.ToArray();
    }

    /// <summary>
    /// Every way to choose <paramref name="size"/> of the indices 0 to <paramref name="count"/> - 1, in lexicographic
    /// order. The same array is returned each time with new content.
    /// </summary>
    private protected static IEnumerable<int[]> Subsets(int count, int size)
    {
        if (size > count) yield break;
        var chosen = new int[size];
        for (int i = 0; i < size; i++) chosen[i] = i;
        while (true)
        {
            yield return chosen;
            int position = size - 1;
            while (position >= 0 && chosen[position] == count - size + position) position--;
            if (position < 0) yield break;
            chosen[position]++;
            for (int i = position + 1; i < size; i++) chosen[i] = chosen[i - 1] + 1;
        }
    }

    /// <summary>
    /// Standard normal cumulative distribution function.
    /// </summary>
    protected static double NormalCDF(double x) => StatisticalSpecialFunctions.NormalCdf(x);

    /// <summary>
    /// Generates all combinations of size k from the given list.
    /// </summary>
    protected static IEnumerable<List<int>> GetCombinations(List<int> items, int size)
    {
        if (size == 0) { yield return []; yield break; }
        for (int i = 0; i <= items.Count - size; i++)
        {
            foreach (var rest in GetCombinations(items.Skip(i + 1).ToList(), size - 1))
            {
                var combination = new List<int> { items[i] };
                combination.AddRange(rest);
                yield return combination;
            }
        }
    }
}
