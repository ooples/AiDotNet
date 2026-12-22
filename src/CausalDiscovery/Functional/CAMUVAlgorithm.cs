using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Models.Options;

namespace AiDotNet.CausalDiscovery.Functional;

/// <summary>
/// CAM-UV — Causal Additive Models with Unobserved Variables.
/// </summary>
/// <remarks>
/// <para>
/// <b>Algorithm:</b>
/// <list type="number">
/// <item>For every small set of dependent variables, model each one as a sum of smooth curves of the others and of the
/// parents found so far. The one whose residual is the most independent of the others becomes their child, if that
/// independence holds. Repeat until nothing changes.</item>
/// <item>Remove a parent when the residual without it is still independent of it.</item>
/// <item>Two dependent variables without an edge whose unexplained parts are dependent have a hidden common cause, or a
/// hidden variable between them.</item>
/// </list>
/// The edges are those of <c>CAMUV</c> in the Python package lingam with its defaults. Where lingam writes NaN for a pair
/// with a hidden variable, the graph here has an edge with two arrowheads.
/// </para>
/// <para>
/// The curves have no single slope. The weight of an edge is the coefficient of a linear regression on all parents, in the
/// units of the data, so it can be close to 0 for a strong but symmetric effect (lingam only reports 1 for an edge).
/// </para>
/// <para>
/// <b>For Beginners:</b> Two things can move together because one causes the other, or because something that you did
/// not measure drives both. CAM-UV tells these cases apart, also when the effects are curved: it draws an arrow for the
/// first and a two-headed edge for the second.
/// </para>
/// <para>Reference: Maeda and Shimizu (2021), "Causal Additive Models with Unobserved Variables".</para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelDomain(ModelDomain.Causal)]
[ModelCategory(ModelCategory.CausalModel)]
[ModelCategory(ModelCategory.Statistical)]
[ModelTask(ModelTask.CausalInference)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Matrix<>), typeof(Matrix<>))]
// Citation URL corrected. arXiv 2005.09042 is "BLAZE: Blazing Fast Privacy-Preserving Machine
// Learning", unrelated. This paper is UAI 2021 (PMLR v161, pp. 97-106); the title and authors were
// already right, so the canonical proceedings URL replaces the invented preprint id. (A related
// extended treatment exists as arXiv 2106.02234 under a different title, "Discovery of Causal Additive
// Models in the Presence of Unobserved Variables" — deliberately not used here, since the recorded
// title matches the UAI paper exactly.)
[ResearchPaper("Causal Additive Models with Unobserved Variables",
    "https://proceedings.mlr.press/v161/maeda21a.html",
    Year = 2021,
    Authors = "Takashi Nicholas Maeda, Shohei Shimizu")]
public class CAMUVAlgorithm<T> : FunctionalBase<T>
{
    private readonly double _threshold;
    private readonly int _maxExplanatory;
    private readonly ResidualIndependenceTest _independence;
    private readonly EdgeKnowledge _knowledge;

    /// <inheritdoc/>
    public override string Name => "CAM-UV";

    /// <inheritdoc/>
    public override bool SupportsLatentConfounders => true;

    /// <inheritdoc/>
    public override bool SupportsNonlinear => true;

    /// <summary>
    /// Initializes CAM-UV with optional configuration.
    /// </summary>
    /// <param name="options">
    /// Used here: <see cref="CausalDiscoveryOptions.MaxExplanatoryVariables"/> (default 2),
    /// <see cref="CausalDiscoveryOptions.SignificanceLevel"/> of the independence test (default 0.01),
    /// <see cref="CausalDiscoveryOptions.ResidualIndependence"/> (default Hsic),
    /// <see cref="CausalDiscoveryOptions.FCorrelationLimit"/> (default 0.5),
    /// <see cref="CausalDiscoveryOptions.ForbiddenEdges"/> (default none; a hidden common cause stays possible) and
    /// <see cref="CausalDiscoveryOptions.EdgeThreshold"/>, compared with linear effects between standardized variables
    /// (default 0: every edge is kept).
    /// </param>
    public CAMUVAlgorithm(CausalDiscoveryOptions? options = null)
    {
        RejectForeignOptions(options);
        _threshold = EdgeThresholdOf(options);
        _maxExplanatory = MaxExplanatoryOf(options);
        _independence = ResidualIndependenceTest.From(options);
        _knowledge = new EdgeKnowledge(null, options?.ForbiddenEdges);
    }

    /// <inheritdoc/>
    private protected override MethodSpecificOptions HonouredOptions
        => MethodSpecificOptions.MaxExplanatoryVariables | MethodSpecificOptions.ResidualIndependence
            | MethodSpecificOptions.FCorrelationLimit | MethodSpecificOptions.ForbiddenEdges;

    /// <inheritdoc/>
    protected override Matrix<T> DiscoverStructureCore(Matrix<T> data)
    {
        _knowledge.CheckVariables(data.Columns);
        var (parents, confounded) =
            new CamUvSearch(ColumnsForIndependenceTests(data), _maxExplanatory, _independence, _knowledge).Run();
        return GraphWithHiddenCauses(data, parents, confounded, _threshold);
    }
}
