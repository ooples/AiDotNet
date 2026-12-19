using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Regression;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;
using Xunit;

namespace AiDotNet.Tests.ModelFamilyTests.Regression;

public class DARTRegressionTests : RegressionModelTestBase
{
    /// <summary>Not equivariant under a shift of the targets (issue #2809); see the reason.</summary>
    protected override TargetEquivariance TranslationEquivariance => TargetEquivariance.NotEquivariant(
        "Splits with equal variance reduction in exact arithmetic (any split of a two-row node, for one) are broken by floating-point rounding, which a shift of the targets changes, so the fitted trees can differ at such ties; correctness is checked by the scikit-learn reference instead");

    /// <summary>Not equivariant under a rescaling of the targets (issue #2809); see the reason.</summary>
    protected override TargetEquivariance ScaleEquivariance => TargetEquivariance.NotEquivariant(
        "Splits with equal variance reduction in exact arithmetic (any split of a two-row node, for one) are broken by floating-point rounding, which a rescaling of the targets changes, so the fitted trees can differ at such ties; correctness is checked by the scikit-learn reference instead");

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new DARTRegression<double>();

    protected override string? Reference => "sklearn.ensemble.GradientBoostingRegressor(n_estimators=100, learning_rate=0.1, max_depth=6, min_samples_leaf=20) [DART with DropoutRate=0]";

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateReferenceModel(RegressionReference reference, int featureCount)
        => new DARTRegression<double>(new DARTOptions { NumberOfIterations = 100, LearningRate = 0.1, MaxDepth = 6, MinSamplesLeaf = 20, DropoutRate = 0.0, Seed = 0 });

    // Dropout rate 1 drops every earlier boosted tree each round, so the drop sets are deterministic and the tree
    // weights depend only on the normalization rule. Expected weights: LightGBM 4.7.0 dart (drop_rate=1, skip_drop=0,
    // max_drop=-1, uniform_drop=True, boost_from_average=False, learning_rate=0.1, 4 rounds), dump_model() tree
    // "shrinkage"; XGBoost 3.4.1 dart (rate_drop=1, skip_drop=0, normalize_type="forest", eta=0.1, 4 rounds),
    // eta * weight_drop. Script: scratchpad dart_ref.py for issue #3012.
    private static DARTRegression<double> FitAllDropped(DARTNormalization normalization, double skipDropRate = 0.0)
    {
        var x = new Matrix<double>(40, 2);
        var y = new Vector<double>(40);
        for (int i = 0; i < 40; i++)
        {
            x[i, 0] = Math.Sin(0.7 * i);
            x[i, 1] = Math.Cos(1.3 * i);
            y[i] = 2 * x[i, 0] - x[i, 1];
        }

        var model = new DARTRegression<double>(new DARTOptions
        {
            NumberOfIterations = 4,
            LearningRate = 0.1,
            MaxDepth = 2,
            MinSamplesLeaf = 5,
            DropoutRate = 1.0,
            Normalization = normalization,
            SkipDropRate = skipDropRate,
            Seed = 1,
        });
        model.Train(x, y);
        return model;
    }

    [Fact]
    public void TreeNormalization_MatchesLightGbmDartShrinkage()
    {
        var weights = FitAllDropped(DARTNormalization.Tree).GetTreeWeights();

        // Index 0 is the constant base prediction, which is never dropped.
        double[] expected = { 1.0, 0.025, 0.025, 0.025, 0.025 };
        Assert.Equal(expected.Length, weights.Length);
        for (int i = 0; i < expected.Length; i++) Assert.Equal(expected[i], weights[i], 12);
    }

    [Fact]
    public void ForestNormalization_MatchesXgboostForestWeights()
    {
        var weights = FitAllDropped(DARTNormalization.Forest).GetTreeWeights();

        double[] expected = { 1.0, 0.07513148009015778, 0.07513148009015778, 0.08264462809917356, 0.09090909090909091 };
        Assert.Equal(expected.Length, weights.Length);
        for (int i = 0; i < expected.Length; i++) Assert.Equal(expected[i], weights[i], 7);
    }

    [Theory]
    [InlineData(double.NaN)]
    [InlineData(-0.1)]
    [InlineData(1.1)]
    public void SkipDropRate_RejectsNonProbabilities(double value)
    {
        var options = new DARTOptions();
        Assert.Throws<ArgumentOutOfRangeException>(() => options.SkipDropRate = value);
        // Both endpoints stay valid.
        options.SkipDropRate = 0.0;
        options.SkipDropRate = 1.0;
        Assert.Equal(1.0, options.SkipDropRate);
    }

    [Fact]
    public void SkipDropRateOne_IsPlainBoosting()
    {
        // LightGBM / XGBoost skip_drop = 1: no round drops, every tree keeps the learning rate as its weight.
        var weights = FitAllDropped(DARTNormalization.Tree, skipDropRate: 1.0).GetTreeWeights();

        double[] expected = { 1.0, 0.1, 0.1, 0.1, 0.1 };
        Assert.Equal(expected.Length, weights.Length);
        for (int i = 0; i < expected.Length; i++) Assert.Equal(expected[i], weights[i], 12);
    }
}
