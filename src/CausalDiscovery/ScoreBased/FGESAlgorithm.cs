using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Models.Options;

namespace AiDotNet.CausalDiscovery.ScoreBased;

/// <summary>
/// FGES (Fast Greedy Equivalence Search) — greedy equivalence-class search with BIC score caching.
/// </summary>
/// <remarks>
/// <para>
/// This implementation runs the GES Insert (forward) and Delete (backward) operators of Chickering (2002)
/// over CPDAGs, with cached local BIC scores so the same (node, parent set) score is never computed
/// twice. It returns the CPDAG: edges whose direction is not identifiable appear in both directions.
/// </para>
/// <para>
/// <b>For Beginners:</b> FGES searches for the best graph by first greedily adding edges
/// that improve the score, then removing edges that improve the score. Caching remembered
/// scores avoids recalculating the same parent-set configurations.
/// </para>
/// <para>
/// Reference: Ramsey et al. (2017), "A Million Variables and More", International Journal of Data Science and Analytics.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelDomain(ModelDomain.Causal)]
[ModelCategory(ModelCategory.CausalModel)]
[ModelCategory(ModelCategory.Statistical)]
[ModelTask(ModelTask.CausalInference)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Matrix<>), typeof(Matrix<>))]
[ResearchPaper("A Million Variables and More: The Fast Greedy Equivalence Search Algorithm", "https://doi.org/10.1007/s41060-016-0032-z")]
public class FGESAlgorithm<T> : ScoreBasedBase<T>
{
    /// <inheritdoc/>
    public override string Name => "FGES";

    /// <inheritdoc/>
    public override bool SupportsNonlinear => false;

    public FGESAlgorithm(CausalDiscoveryOptions? options = null)
    {
        ApplyScoreOptions(options);
    }

    /// <inheritdoc/>
    /// <remarks>
    /// Returns the CPDAG found by the equivalence-class search: a compelled edge i -&gt; j has a weight only
    /// at [i, j], and an undirected edge i — j has a weight at both [i, j] and [j, i], the same convention
    /// as the PC algorithm. Weights are max(|corr|, 1e-10).
    /// </remarks>
    protected override Matrix<T> DiscoverStructureCore(Matrix<T> data)
    {
        int d = data.Columns;
        var scoreCache = new Dictionary<string, double>();
        var incoming = GreedyEquivalenceSearch(d, (node, parents) => GetCachedBIC(data, node, parents, scoreCache));
        return CorrelationWeightedAdjacency(data, incoming, 1e-10);
    }

    private double GetCachedBIC(Matrix<T> data, int target, HashSet<int> parents,
        Dictionary<string, double> cache)
    {
        string key = $"{target}:{string.Join(",", parents.OrderBy(p => p))}";
        if (cache.TryGetValue(key, out double cached))
            return cached;

        double score = ComputeBIC(data, target, parents);
        cache[key] = score;
        return score;
    }
}
