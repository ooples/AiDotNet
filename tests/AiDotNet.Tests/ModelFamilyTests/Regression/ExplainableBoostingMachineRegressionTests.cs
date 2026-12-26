using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Regression;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;
using Xunit;

namespace AiDotNet.Tests.ModelFamilyTests.Regression;

public class ExplainableBoostingMachineRegressionTests : RegressionModelTestBase
{
    protected override bool AcceptsMissingFeatures => true;

    /// <summary>
    /// Squared-error boosting from the mean commutes with an affine map of the targets: the cuts compare gains that all
    /// scale by the same factor and the leaves are mean residuals (issue #2809). Only a cut whose gain ties another one
    /// exactly could resolve differently after rounding.
    /// </summary>
    protected override TargetEquivariance TranslationEquivariance => TargetEquivariance.WithinSolverTolerance(1e-6,
        "The intercept is mean(y) and every update is a mean residual, so a shift cancels; rounding of the residuals "
        + "can only matter where two cuts' gains tie exactly.");

    /// <summary>See <see cref="TranslationEquivariance"/>.</summary>
    protected override TargetEquivariance ScaleEquivariance => TargetEquivariance.WithinSolverTolerance(1e-6,
        "Every gain scales by k^2 and every leaf by k, so the cuts are unchanged and the fit scales; rounding can only "
        + "matter where two cuts' gains tie exactly.");

    // Seeded: the default fit draws validation rows, random cuts and the order of the features, so two fits compared by an
    // invariant would otherwise differ by their draws.
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new ExplainableBoostingMachineRegression<double>(new ExplainableBoostingMachineOptions { Seed = 42 });

    /// <summary>
    /// Exact-answer check in place of a reference-library comparison: the reference implementation (InterpretML) is not
    /// available to the fixture generator, so the boosting rule is checked by hand on a case small enough to follow.
    /// </summary>
    /// <remarks>
    /// One feature with four distinct values and room for a bin per value gives edges halfway between them (0.5, 1.5, 2.5). The
    /// intercept is mean(y) = 4, so the residuals start at (-3, -2, -1, 6). Each round fits a tree of at most three leaves
    /// to the bins' residuals, grown best-first by squared-error gain, and moves every bin by lr times its leaf's mean
    /// residual (lr = 0.5):
    /// round 1 cuts {0, 1, 2 | 3} then {0 | 1, 2}: update (-1.5, -0.75, -0.75, 3), residuals (-1.5, -1.25, -0.25, 3);
    /// round 2 cuts {0, 1, 2 | 3} then {0, 1 | 2}: update (-0.6875, -0.6875, -0.125, 1.5);
    /// round 3 the same cuts: update (-0.34375, -0.34375, -0.0625, 0.75).
    /// The shape values sum to (-2.53125, -1.78125, -0.9375, 5.25), so the predictions are 4 plus those.
    /// </remarks>
    [Fact]
    public void CyclicShallowTreeBoosting_MatchesClosedForm()
    {
        var model = new ExplainableBoostingMachineRegression<double>(new ExplainableBoostingMachineOptions
        {
            NumberOfOuterIterations = 3,
            NumberOfInnerIterations = 1,
            LearningRate = 0.5,
            MinSamplesLeaf = 1,
            MaxLeaves = 3,
            SmoothingRounds = 0,
            GreedyRatio = 0,
            SubsampleRatio = 1.0,
            CyclicTraining = true,
            DetectInteractions = false,
            ShapeSmoothing = 0.0,
            EarlyStoppingRounds = null
        });
        model.Train(new Matrix<double>(new double[,] { { 0 }, { 1 }, { 2 }, { 3 } }), new Vector<double>(new double[] { 1, 2, 3, 10 }));

        var predictions = model.Predict(new Matrix<double>(new double[,] { { 0 }, { 1 }, { 2 }, { 3 }, { 0.4 }, { 2.7 } }));

        // Unseen values take the bin of the nearest seen one: 0.4 that of 0, and 2.7 that of 3.
        var expected = new[] { 1.46875, 2.21875, 3.0625, 9.25, 1.46875, 9.25 };
        for (int i = 0; i < expected.Length; i++)
        {
            Assert.Equal(expected[i], predictions[i], 12);
        }
    }
}
