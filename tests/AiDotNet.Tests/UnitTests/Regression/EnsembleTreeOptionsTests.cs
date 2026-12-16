using System;
using System.Linq;
using AiDotNet.Enums;
using AiDotNet.Models.Options;
using AiDotNet.Regression;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Regression;

/// <summary>
/// Issue #2970 bug 7: ensembles copied only some DecisionTreeOptions fields into their member trees, so AdaBoostR2
/// dropped MinSamplesLeaf, MinImpurityDecrease and UseSoftTree, QuantileRegressionForests dropped MinImpurityDecrease,
/// and ExtremelyRandomizedTrees dropped SplitCriterion (each gave predictions identical to the defaults). As in
/// scikit-learn, a leaf minimum above half the rows, or an impurity-decrease floor above the total variance, leaves every
/// member tree a single leaf, so the ensemble predicts one constant.
/// </summary>
public class EnsembleTreeOptionsTests
{
    private static (Matrix<double> X, Vector<double> Y) Data()
    {
        var rng = new ReferenceLcg(7);
        var x = new Matrix<double>(120, 2);
        var y = new Vector<double>(120);
        for (int i = 0; i < 120; i++)
        {
            x[i, 0] = rng.Normal();
            x[i, 1] = rng.Normal();
            y[i] = 50 + 20 * x[i, 0] - 10 * x[i, 1] + 5 * rng.Normal();
        }

        return (x, y);
    }

    private static double Spread(Vector<double> predictions) => predictions.ToArray().Max() - predictions.ToArray().Min();

    [Fact]
    [Trait("category", "unit")]
    public void AdaBoostR2_HonorsMinSamplesLeaf()
    {
        var (x, y) = Data();
        var model = new AdaBoostR2Regression<double>(new AdaBoostR2RegressionOptions { MinSamplesLeaf = 61, NumberOfEstimators = 10, Seed = 7 });
        model.Train(x, y);
        Assert.Equal(0.0, Spread(model.Predict(x)), 9);
    }

    [Fact]
    [Trait("category", "unit")]
    public void AdaBoostR2_HonorsMinImpurityDecrease()
    {
        var (x, y) = Data();
        var model = new AdaBoostR2Regression<double>(new AdaBoostR2RegressionOptions { MinImpurityDecrease = 1e6, NumberOfEstimators = 10, Seed = 7 });
        model.Train(x, y);
        Assert.Equal(0.0, Spread(model.Predict(x)), 9);
    }

    [Fact]
    [Trait("category", "unit")]
    public void QuantileRegressionForests_HonorsMinImpurityDecrease()
    {
        var (x, y) = Data();
        var model = new QuantileRegressionForests<double>(new QuantileRegressionForestsOptions { MinImpurityDecrease = 1e6, NumberOfTrees = 10, Seed = 7 });
        model.Train(x, y);
        var unconstrained = new QuantileRegressionForests<double>(new QuantileRegressionForestsOptions { NumberOfTrees = 10, Seed = 7 });
        unconstrained.Train(x, y);

        // Single-leaf trees send every row to the same leaf, so every row gets the same prediction.
        Assert.Equal(0.0, Spread(model.Predict(x)), 9);
        Assert.True(Spread(unconstrained.Predict(x)) > 10);
    }

    [Fact]
    [Trait("category", "unit")]
    public void ExtremelyRandomizedTrees_HonorsSplitCriterion()
    {
        var (x, y) = Data();
        var defaults = new ExtremelyRandomizedTreesRegression<double>(new ExtremelyRandomizedTreesRegressionOptions { NumberOfTrees = 10, Seed = 7 });
        defaults.Train(x, y);
        var absolute = new ExtremelyRandomizedTreesRegression<double>(new ExtremelyRandomizedTreesRegressionOptions
        {
            NumberOfTrees = 10,
            Seed = 7,
            SplitCriterion = SplitCriterion.MeanAbsoluteError
        });
        absolute.Train(x, y);

        var a = defaults.Predict(x);
        var b = absolute.Predict(x);
        Assert.True(Enumerable.Range(0, a.Length).Any(i => Math.Abs(a[i] - b[i]) > 1e-9),
            "MeanAbsoluteError gave the same forest as the default variance-reduction criterion");

        double r2 = ReferenceLcg.RSquared(y.ToArray(), b.ToArray());
        Assert.True(r2 > 0.7, $"MeanAbsoluteError forest training R^2 {r2:F4}");
    }
}
