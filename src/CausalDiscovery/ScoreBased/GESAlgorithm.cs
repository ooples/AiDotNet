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
/// from observational data are returned in both directions. An edge weight is the signed linear effect: the
/// coefficient of the cause in the regression of the effect on all its parents.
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
        MaxIterations = int.MaxValue;
        ApplyScoreOptions(options);
    }

    /// <inheritdoc/>
    protected override Matrix<T> DiscoverStructureCore(Matrix<T> data)
        => WeighParents(data, GreedyEquivalenceSearch(data.Columns, (node, parents) => ComputeBIC(data, node, parents)));
}
