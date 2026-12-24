using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Models.Options;

namespace AiDotNet.CausalDiscovery.ScoreBased;

/// <summary>
/// FGES (Fast Greedy Equivalence Search) — greedy equivalence-class search on the correlation matrix.
/// </summary>
/// <remarks>
/// <para>
/// This implementation runs the GES Insert (forward) and Delete (backward) operators of Chickering (2002)
/// over CPDAGs. Every score is computed from the correlation matrix, not from the samples. It returns the CPDAG:
/// edges whose direction is not identifiable appear in both directions. An edge weight is the signed linear effect.
/// </para>
/// <para>
/// <b>For Beginners:</b> FGES searches for the best graph by first greedily adding edges
/// that improve the score, then removing edges that improve the score.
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
        MaxIterations = int.MaxValue;
        ApplyScoreOptions(options);
    }

    /// <inheritdoc/>
    protected override Matrix<T> DiscoverStructureCore(Matrix<T> data)
        => WeighParents(data, GreedyEquivalenceSearch(data.Columns, (node, parents) => ComputeBIC(data, node, parents)));
}
