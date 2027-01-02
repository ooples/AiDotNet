using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Extensions;
using AiDotNet.Helpers;
using AiDotNet.Models.Options;

namespace AiDotNet.CausalDiscovery.Functional;

/// <summary>
/// ANM (Additive Noise Model) — pairwise causal discovery via independence of residuals.
/// </summary>
/// <remarks>
/// <para>
/// ANM determines causal direction between variable pairs by fitting Y = f(X) + N
/// in both directions and checking which direction yields residuals N that are independent
/// of the cause. If the residuals from X → Y are more independent of X than the residuals
/// from Y → X are of Y, then X → Y is the inferred causal direction.
/// </para>
/// <para>
/// <b>For Beginners:</b> If X truly causes Y, then the "noise" left over after predicting
/// Y from X should have nothing to do with X. But if you try predicting X from Y, the
/// leftover noise will still be related to Y. ANM uses this asymmetry to figure out
/// which variable causes which.
/// </para>
/// <para>
/// Reference: Hoyer et al. (2008), "Nonlinear Causal Discovery with Additive Noise Models",
/// NIPS.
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
[ResearchPaper("Nonlinear Causal Discovery with Additive Noise Models", "https://papers.nips.cc/paper/2008/hash/f7664060cc52bc6f3d620bcedc94a4b6-Abstract.html", Year = 2008, Authors = "Patrik O. Hoyer, Dominik Janzing, Joris M. Mooij, Jonas Peters, Bernhard Scholkopf")]
public class ANMAlgorithm<T> : FunctionalBase<T>
{
    private double _threshold = 0.1;

    /// <inheritdoc/>
    public override string Name => "ANM";

    /// <inheritdoc/>
    public override bool SupportsNonlinear => true;

    public ANMAlgorithm(CausalDiscoveryOptions? options = null)
    {
        RejectForeignOptions(options);
        if (options?.EdgeThreshold.HasValue == true) _threshold = options.EdgeThreshold.Value;
    }

    /// <inheritdoc/>
    protected override Matrix<T> DiscoverStructureCore(Matrix<T> data)
    {
        int d = data.Columns;
        if (d == 0) return new Matrix<T>(0, 0);

        var standardized = StandardizeData(data);

        var weights = new double[d * d];

        // Pairwise ANM test for all variable pairs
        for (int i = 0; i < d; i++)
        {
            for (int j = i + 1; j < d; j++)
            {
                var xi = standardized.GetColumn(i);
                var xj = standardized.GetColumn(j);

                double weight = Math.Abs(ComputeCorrelation(xi, xj));
                if (weight < _threshold) continue;

                // ANM uses nonlinear (kernel) regression per Hoyer et al. (2008).
                // Linear regression would produce zero residuals on perfectly linear data,
                // destroying the asymmetry signal that ANM relies on.
                var residIJ = KernelRegressOut(xi, xj);
                double depIJ = Math.Abs(GaussianMI(residIJ, xi));

                var residJI = KernelRegressOut(xj, xi);
                double depJI = Math.Abs(GaussianMI(residJI, xj));

                // The direction with lower residual dependence is preferred
                double asymmetry = depJI - depIJ; // positive means i → j
                double asymmetryThreshold = _threshold * 0.1;

                if (Math.Abs(asymmetry) > asymmetryThreshold)
                {
                    // Clear asymmetry detected — ANM can determine direction
                    if (asymmetry > 0)
                        weights[i * d + j] = weight;
                    else
                        weights[j * d + i] = weight;
                }
                else
                {
                    // No clear direction (deterministic or near-deterministic relationship).
                    // Variables are strongly correlated but ANM can't orient the edge.
                    // Record the relationship as i → j (lower index convention).
                    weights[i * d + j] = weight;
                }
            }
        }

        return new Tensor<T>(ConversionsHelper.FromDoubles<T>(weights), new[] { d, d }).ToMatrix();
    }
}
