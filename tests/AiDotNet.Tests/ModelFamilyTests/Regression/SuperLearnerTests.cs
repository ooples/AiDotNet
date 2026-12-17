using AiDotNet.Models.Options;
using AiDotNet.Interfaces;
using AiDotNet.Regression;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;
using Xunit;

namespace AiDotNet.Tests.ModelFamilyTests.Regression;

public class SuperLearnerTests : RegressionModelTestBase
{
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new SuperLearner<double>();

    protected override string? Reference =>
        "SuperLearner(LinearRegression, Ridge(alpha=1), KNeighbors(5); 5-fold CV; convex least-squares weights)";

    /// <summary>
    /// The reference's base learners, 5 folds, and the convex (non-negative, sum-to-one) least-squares meta-learner,
    /// solved to the reference's precision; the fold shuffle is the only randomness (seed spread).
    /// </summary>
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateReferenceModel(RegressionReference reference, int featureCount, int seed)
        => new SuperLearner<double>(
            new IFullModel<double, Matrix<double>, Vector<double>>[]
            {
                new MultipleRegression<double>(),
                new RidgeRegression<double>(new RidgeRegressionOptions<double> { Alpha = 1.0 }),
                new KNearestNeighborsRegression<double>(new KNearestNeighborsOptions { K = 5 })
            },
            new SuperLearnerOptions
            {
                NumFolds = 5,
                MetaLearnerType = SuperLearnerMetaLearner.NonNegativeLeastSquares,
                MetaLearnerTolerance = 1e-12,
                Seed = seed
            });

    private static (Matrix<double> X, Vector<double> Y) ExactLinearData()
    {
        var x = new Matrix<double>(40, 2);
        var y = new Vector<double>(40);
        for (int i = 0; i < 40; i++)
        {
            x[i, 0] = Math.Sin(0.7 * i) * 2;
            x[i, 1] = Math.Cos(0.31 * i) + 0.05 * i;
            y[i] = 3 * x[i, 0] - 2 * x[i, 1];
        }

        return (x, y);
    }

    private static SuperLearner<double> StumpLearner(bool includeOriginalFeatures, SuperLearnerMetaLearner metaLearner)
        => new SuperLearner<double>(
            new IFullModel<double, Matrix<double>, Vector<double>>[]
            {
                new DecisionTreeRegression<double>(new DecisionTreeOptions { MaxDepth = 1 })
            },
            new SuperLearnerOptions
            {
                NumFolds = 5,
                MetaLearnerType = metaLearner,
                IncludeOriginalFeatures = includeOriginalFeatures,
                Seed = 2
            });

    // Expected: scikit-learn 1.10.0 StackingRegressor([DecisionTreeRegressor(max_depth=1)],
    // final_estimator=LinearRegression(fit_intercept=False), passthrough=True, cv=5) on the same data predicts
    // [-0.5, -8.6, 6.3] (meta coefficients [0, 3, -2]); without passthrough it can only rescale the stump and predicts
    // [1.2696, -5.3825, 1.2696] (scratchpad sl_ref.py, issue #3012).
    [Fact]
    public void IncludeOriginalFeatures_GivesMetaLearnerTheFeatures_AsStackingPassthrough()
    {
        var (x, y) = ExactLinearData();
        var model = StumpLearner(includeOriginalFeatures: true, SuperLearnerMetaLearner.LinearRegression);
        model.Train(x, y);

        var test = new Matrix<double>(new double[,] { { 0.5, 1.0 }, { -1.2, 2.5 }, { 1.9, -0.3 } });
        var predictions = model.Predict(test);
        double[] expected = { -0.5, -8.6, 6.3 };
        for (int i = 0; i < expected.Length; i++) Assert.Equal(expected[i], predictions[i], 4);

        // One base-model weight plus one coefficient per original feature; only the base model is a contribution.
        Assert.Equal(3, model.GetMetaWeights().Length);
        Assert.Equal(1, model.GetModelContributions().Length);

        var without = StumpLearner(includeOriginalFeatures: false, SuperLearnerMetaLearner.LinearRegression);
        without.Train(x, y);
        Assert.Equal(1, without.GetMetaWeights().Length);
        Assert.True(Math.Abs(without.Predict(test)[1] - expected[1]) > 1.0);
    }

    [Fact]
    public void IncludeOriginalFeatures_WithConvexMetaLearner_Throws()
    {
        var (x, y) = ExactLinearData();
        var model = StumpLearner(includeOriginalFeatures: true, SuperLearnerMetaLearner.NonNegativeLeastSquares);
        Assert.Throws<InvalidOperationException>(() => model.Train(x, y));
    }

    // Stratification on binned targets as scikit-learn's StratifiedKFold over the labels "rank // NumFolds": every
    // consecutive block of NumFolds samples in target order lands in NumFolds distinct folds (sl_ref.py checks the
    // same property for StratifiedKFold on this target).
    [Theory]
    [InlineData(0, true)]
    [InlineData(1, true)]
    [InlineData(-3, false)]
    public void GenerateFoldIndices_RejectsFewerThanTwoFolds(int numFolds, bool stratified)
    {
        var learner = new SuperLearner<double>(
            new IFullModel<double, Matrix<double>, Vector<double>>[] { new RidgeRegression<double>() },
            new SuperLearnerOptions { NumFolds = numFolds, UseStratifiedFolds = stratified, Seed = 0 });
        Assert.Throws<InvalidOperationException>(() => learner.GenerateFoldIndices(new Vector<double>(new[] { 1.0, 2.0, 3.0 })));
    }

    [Fact]
    public void UseStratifiedFolds_DealsEachTargetBinAcrossAllFolds()
    {
        var y = new Vector<double>(23);
        for (int i = 0; i < 23; i++) y[i] = Math.Sin(i * 1.7) * 4;
        var order = Enumerable.Range(0, 23).OrderBy(i => y[i]).ToArray();

        var stratified = new SuperLearner<double>(
            new IFullModel<double, Matrix<double>, Vector<double>>[] { new RidgeRegression<double>() },
            new SuperLearnerOptions { NumFolds = 5, UseStratifiedFolds = true, Seed = 0 });
        var folds = stratified.GenerateFoldIndices(y);
        for (int start = 0; start < 23; start += 5)
        {
            var block = order.Skip(start).Take(5).Select(i => folds[i]).ToArray();
            Assert.Equal(block.Length, block.Distinct().Count());
        }

        Assert.All(Enumerable.Range(0, 5), f => Assert.InRange(folds.Count(v => v == f), 4, 5));

        // Plain shuffled folds do not keep that structure for this seed.
        var plain = new SuperLearner<double>(
            new IFullModel<double, Matrix<double>, Vector<double>>[] { new RidgeRegression<double>() },
            new SuperLearnerOptions { NumFolds = 5, UseStratifiedFolds = false, Seed = 0 });
        var plainFolds = plain.GenerateFoldIndices(y);
        bool allBlocksDistinct = Enumerable.Range(0, 5).All(b =>
        {
            var block = order.Skip(b * 5).Take(5).Select(i => plainFolds[i]).ToArray();
            return block.Length == block.Distinct().Count();
        });
        Assert.False(allBlocksDistinct);
    }
}
