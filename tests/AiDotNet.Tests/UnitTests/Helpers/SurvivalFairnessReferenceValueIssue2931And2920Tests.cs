using AiDotNet.Models.Options;
using AiDotNet.Evaluation.Engines;
using AiDotNet.SurvivalAnalysis;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Helpers;

/// <summary>
/// Issue #2931 (concordance index with event/censored ties, lifelines reference) and issue #2920 (Theil index,
/// AIF360 reference).
/// </summary>
public class SurvivalFairnessReferenceValueIssue2931And2920Tests
{
    [Fact]
    public void ConcordanceIndex_CountsEventVersusCensoredAtTheSameTime()
    {
        var t = new Vector<double>(new[] { 1.0, 2, 2, 3, 3, 4, 5, 5 });
        var e = new Vector<int>(new[] { 1, 1, 0, 1, 1, 0, 1, 0 });
        var x = new Matrix<double>(8, 1);
        double[] xs = { 2, 1, 1, 0.5, 0.5, 0.5, 0, 0.2 };
        for (int i = 0; i < 8; i++) x[i, 0] = xs[i];

        // One Newton step from zero: beta > 0, so the risk order is the x order.
        var cox = new CoxProportionalHazards<double>(
            new CoxProportionalHazardsOptions { MaxIterations = 1, Tolerance = 1e-9, L2Penalty = 0, Seed = 1 });
        cox.FitSurvival(x, t, e);

        // lifelines concordance_index(t, -x, e) = 17.5 / 20.
        Assert.Equal(0.875, cox.CalculateConcordanceIndex(x, t, e), 12);
    }

    [Fact]
    public void TheilIndex_UsesAif360Benefit()
    {
        var r = new FairnessEngine<double>().Analyze(
            new double[] { 1, 1, 0, 0, 1, 0, 1, 1 },
            new double[] { 1, 0, 1, 0, 1, 1, 0, 1 },
            new int[] { 0, 0, 0, 0, 1, 1, 1, 1 });

        // b = yhat - y + 1, mean((b/mu) ln(b/mu)) = 0.5 ln 2.
        Assert.Equal(0.5 * Math.Log(2.0), r.TheilIndex, 12);
        Assert.Equal(0.25, r.DemographicParityDifference, 12);
        Assert.Equal(0.5, r.EqualizedOddsDifference, 12);
    }
}
