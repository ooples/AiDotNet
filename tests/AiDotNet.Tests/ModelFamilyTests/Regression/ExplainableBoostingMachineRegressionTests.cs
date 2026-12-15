using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Regression;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;
using Xunit;

namespace AiDotNet.Tests.ModelFamilyTests.Regression;

public class ExplainableBoostingMachineRegressionTests : RegressionModelTestBase
{
    /// <summary>Not equivariant under a shift of the targets (issue #2809); see the reason.</summary>
    protected override TargetEquivariance TranslationEquivariance => TargetEquivariance.NotEquivariant(
        "Early stopping compares validation-loss improvements with an absolute tolerance and the bins are boosted with a fixed regularization strength, both in target units");

    /// <summary>Not equivariant under a rescaling of the targets (issue #2809); see the reason.</summary>
    protected override TargetEquivariance ScaleEquivariance => TargetEquivariance.NotEquivariant(
        "Early stopping compares validation-loss improvements with an absolute tolerance and the bins are boosted with a fixed regularization strength, both in target units");

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new ExplainableBoostingMachineRegression<double>();

    /// <summary>
    /// Exact-answer check in place of a reference-library comparison: the reference implementation (InterpretML) is not
    /// available to the fixture generator, and AiDotNet's cyclic per-bin boosting is not InterpretML's bagged
    /// shallow-tree boosting, so no independent library computes the same answer.
    /// </summary>
    /// <remarks>
    /// One feature with four distinct values and MinSamplesPerBin = 1 gives one bin per value (edges at 1, 2, 3). The
    /// intercept is mean(y) = 4, so the residuals start at (-3, -2, -1, 6); each round adds lr times the bin's mean
    /// residual to its shape value and shrinks that residual by (1 - lr). After K rounds every bin holds
    /// r0 * (1 - (1 - lr)^K) = 0.875 * r0 for lr = 0.5 and K = 3, so the predictions are 4 + 0.875 * r0.
    /// </remarks>
    [Fact]
    public void CyclicBinBoosting_MatchesClosedForm()
    {
        var model = new ExplainableBoostingMachineRegression<double>(new ExplainableBoostingMachineOptions
        {
            NumberOfOuterIterations = 3,
            NumberOfInnerIterations = 1,
            LearningRate = 0.5,
            MinSamplesPerBin = 1,
            SubsampleRatio = 1.0,
            CyclicTraining = true,
            DetectInteractions = false,
            RegularizationStrength = 0.0
        });
        model.Train(new Matrix<double>(new double[,] { { 0 }, { 1 }, { 2 }, { 3 } }), new Vector<double>(new double[] { 1, 2, 3, 10 }));

        var predictions = model.Predict(new Matrix<double>(new double[,] { { 0 }, { 1 }, { 2 }, { 3 }, { 0.5 }, { 2.7 } }));

        // 0.5 falls in the first bin (below edge 1) and 2.7 in the third (edges 2 <= x < 3).
        var expected = new[] { 1.375, 2.25, 3.125, 9.25, 1.375, 3.125 };
        for (int i = 0; i < expected.Length; i++)
        {
            Assert.Equal(expected[i], predictions[i], 12);
        }
    }
}
