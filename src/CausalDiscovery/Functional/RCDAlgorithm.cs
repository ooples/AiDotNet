using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Models.Options;

namespace AiDotNet.CausalDiscovery.Functional;

/// <summary>
/// RCD (Repetitive Causal Discovery) — a LiNGAM method for data with hidden common causes.
/// </summary>
/// <remarks>
/// <para>
/// <b>Algorithm:</b>
/// <list type="number">
/// <item>For every small set of variables, remove what their common ancestors explain. When the remainders are non-normal
/// and correlated, and exactly one of them leaves a residual that is independent of the others, the others are its
/// ancestors. Repeat until nothing changes.</item>
/// <item>An ancestor is a parent when it is still correlated with the variable once the other ancestors are removed.</item>
/// <item>Two variables without an edge whose unexplained parts are correlated have a hidden common cause.</item>
/// <item>The weight of an edge is the regression coefficient on all parents, in the units of the data.</item>
/// </list>
/// The result is that of <c>RCD</c> in the Python package lingam with its defaults. Where lingam writes NaN for a pair with
/// a hidden common cause, the graph here has an edge with two arrowheads.
/// </para>
/// <para>
/// One option can differ: with <see cref="CausalDiscoveryOptions.MaximizeResidualIndependence"/> both programs search for a
/// minimum numerically. The kernel width that lingam uses there can pass through 0, where the searches can end in
/// different minima.
/// </para>
/// <para>
/// <b>For Beginners:</b> Two things can move together because one causes the other, or because something that you did
/// not measure drives both. RCD tells these cases apart: it draws an arrow for the first and a two-headed edge for the
/// second. It assumes straight-line effects and noise that is not bell-shaped.
/// </para>
/// <para>
/// Reference: Maeda and Shimizu (2020), "RCD: Repetitive Causal Discovery of
/// Linear Non-Gaussian Acyclic Models with Latent Confounders", AISTATS.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelDomain(ModelDomain.Causal)]
[ModelCategory(ModelCategory.CausalModel)]
[ModelCategory(ModelCategory.Statistical)]
[ModelTask(ModelTask.CausalInference)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Matrix<>), typeof(Matrix<>))]
[ResearchPaper("RCD: Repetitive Causal Discovery of Linear Non-Gaussian Acyclic Models with Latent Confounders", "https://proceedings.mlr.press/v108/maeda20a.html", Year = 2020, Authors = "Takashi Nicholas Maeda, Shohei Shimizu")]
public class RCDAlgorithm<T> : FunctionalBase<T>
{
    private readonly double _threshold;
    private readonly int _maxExplanatory;
    private readonly double _correlationLevel;
    private readonly double _normalityLevel;
    private readonly ResidualIndependenceTest _independence;
    private readonly bool _maximizeIndependence;

    /// <inheritdoc/>
    public override string Name => "RCD";

    /// <inheritdoc/>
    public override bool SupportsLatentConfounders => true;

    /// <inheritdoc/>
    public override bool SupportsNonlinear => false;

    /// <summary>
    /// Initializes RCD with optional configuration.
    /// </summary>
    /// <param name="options">
    /// Used here: <see cref="CausalDiscoveryOptions.MaxExplanatoryVariables"/> (default 2),
    /// <see cref="CausalDiscoveryOptions.CorrelationLevel"/>, <see cref="CausalDiscoveryOptions.NonGaussianityLevel"/> and,
    /// for the independence test, <see cref="CausalDiscoveryOptions.SignificanceLevel"/> (default 0.01 each),
    /// <see cref="CausalDiscoveryOptions.ResidualIndependence"/> (default Hsic),
    /// <see cref="CausalDiscoveryOptions.FCorrelationLimit"/> (default 0.5),
    /// <see cref="CausalDiscoveryOptions.KernelWidth"/> (default MedianDistance),
    /// <see cref="CausalDiscoveryOptions.MaximizeResidualIndependence"/> (default false) and
    /// <see cref="CausalDiscoveryOptions.EdgeThreshold"/>, compared with effects between standardized variables (default 0:
    /// every edge is kept).
    /// </param>
    public RCDAlgorithm(CausalDiscoveryOptions? options = null)
    {
        RejectForeignOptions(options);
        _threshold = EdgeThresholdOf(options);
        _maxExplanatory = MaxExplanatoryOf(options);
        _correlationLevel = ResidualIndependenceTest.Level(options?.CorrelationLevel, "CorrelationLevel");
        _normalityLevel = ResidualIndependenceTest.Level(options?.NonGaussianityLevel, "NonGaussianityLevel");
        _independence = ResidualIndependenceTest.From(options);
        _maximizeIndependence = options?.MaximizeResidualIndependence ?? false;
        if (_maximizeIndependence && _maxExplanatory < 2)
        {
            throw new ArgumentException(
                "MaximizeResidualIndependence only affects regressions on two variables or more, and "
                + "MaxExplanatoryVariables is 1.", nameof(options));
        }
    }

    /// <inheritdoc/>
    private protected override MethodSpecificOptions HonouredOptions
        => MethodSpecificOptions.MaxExplanatoryVariables | MethodSpecificOptions.CorrelationLevel
            | MethodSpecificOptions.NonGaussianityLevel | MethodSpecificOptions.ResidualIndependence
            | MethodSpecificOptions.FCorrelationLimit | MethodSpecificOptions.KernelWidth
            | MethodSpecificOptions.MaximizeResidualIndependence;

    /// <inheritdoc/>
    protected override Matrix<T> DiscoverStructureCore(Matrix<T> data)
    {
        var (parents, confounded) = new RcdSearch(ColumnsForIndependenceTests(data), _maxExplanatory, _correlationLevel,
            _normalityLevel, _independence, _maximizeIndependence).Run();
        return GraphWithHiddenCauses(data, parents, confounded, _threshold);
    }
}
