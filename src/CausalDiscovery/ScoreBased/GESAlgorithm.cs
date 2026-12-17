using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Models.Options;

namespace AiDotNet.CausalDiscovery.ScoreBased;

/// <summary>
/// GES (Greedy Equivalence Search) — score-based causal discovery over equivalence classes.
/// </summary>
/// <remarks>
/// <para>
/// GES searches over Markov equivalence classes of DAGs using two phases:
/// <list type="number">
/// <item><b>Forward phase:</b> Greedily applies the Insert operator (over equivalence classes) that most improves the BIC score.</item>
/// <item><b>Backward phase:</b> Greedily applies the Delete operator that most improves the BIC score.</item>
/// </list>
/// The result is the CPDAG of the selected equivalence class: edges whose direction is not identifiable
/// from observational data are returned in both directions.
/// </para>
/// <para>
/// <b>For Beginners:</b> GES builds a causal graph by first adding edges that improve the
/// model fit, then removing edges that are unnecessary. It uses a score (BIC) that rewards
/// fitting the data well while penalizing too many edges.
/// </para>
/// <para>
/// Reference: Chickering (2002), "Optimal Structure Identification with Greedy Search", JMLR.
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
[ResearchPaper("Optimal Structure Identification with Greedy Search", "https://jmlr.org/papers/v3/chickering02b.html", Year = 2002, Authors = "David Maxwell Chickering")]
public class GESAlgorithm<T> : ScoreBasedBase<T>
{
    /// <inheritdoc/>
    public override string Name => "GES";

    /// <inheritdoc/>
    public override bool SupportsNonlinear => false;

    public GESAlgorithm(CausalDiscoveryOptions? options = null)
    {
        ApplyScoreOptions(options);
    }

    /// <inheritdoc/>
    /// <remarks>
    /// Returns the CPDAG found by the equivalence-class search: a compelled edge i -&gt; j has a weight only
    /// at [i, j], and an edge whose direction the data cannot identify (i — j) has a weight at both [i, j]
    /// and [j, i], the same convention as the PC algorithm. Weights are max(|simple regression slope|, 0.01).
    /// </remarks>
    protected override Matrix<T> DiscoverStructureCore(Matrix<T> data)
    {
        int d = data.Columns;
        var incoming = GreedyEquivalenceSearch(d, (node, parents) => ComputeBIC(data, node, parents));

        // Build weighted adjacency using Matrix<T>
        var W = new Matrix<T>(d, d);
        for (int to = 0; to < d; to++)
        {
            foreach (int from in incoming[to])
            {
                double weight = Math.Abs(ComputeRegCoef(data, from, to));
                W[from, to] = NumOps.FromDouble(Math.Max(weight, 0.01));
            }
        }

        return W;
    }

    private double ComputeRegCoef(Matrix<T> data, int from, int to)
    {
        return NumOps.ToDouble(CausalTensorHelpers.RegressionSlope(data, from, to));
    }
}
