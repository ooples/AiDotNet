using AiDotNet.Models.Options;
using AiDotNet.Interfaces;
using AiDotNet.Regression;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;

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
}
