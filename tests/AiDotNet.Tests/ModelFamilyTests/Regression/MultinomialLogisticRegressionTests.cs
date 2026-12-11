using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Regression;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;
using Xunit;

namespace AiDotNet.Tests.ModelFamilyTests.Regression;

public class MultinomialLogisticRegressionTests : RegressionModelTestBase
{
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new MultinomialLogisticRegression<double>();

    /// <summary>
    /// Multinomial logistic regression classifies, so it is trained on discrete class labels rather than
    /// on the unrestricted continuous target this harness generates.
    /// </summary>
    /// <remarks>
    /// The target is binned into four equal-width ordered classes, which keeps the label monotone in the
    /// original target so the structural invariants still mean what they meant. The model used to do a
    /// binning of its own, silently and invisibly to the caller, whenever it decided the target had too
    /// many distinct values; that has been removed, so the harness now states the discretization it wants.
    /// </remarks>
    protected override Vector<double> ToTarget(Vector<double> y) => ToT(BinIntoClasses(y, 4));

    /// <summary>
    /// Predictions are class labels from a softmax link, not values on the target's own scale.
    /// </summary>
    /// <remarks>
    /// Shifting or rescaling the target produces the same equal-width bins and therefore the same class
    /// labels, so translation and scaling equivariance cannot hold. Predictions are drawn from the finite
    /// label set, so residual-mean-zero and R-squared against the continuous response measure the
    /// discretization rather than the estimator.
    /// </remarks>
    protected override bool IdentityLinkInvariantsApplicable => false;

    protected override string? Reference => "statsmodels.MNLogit(bins [100, 200]) [labels]";

    protected override IEnumerable<string> AdditionalReferences =>
        new[] { 0, 1, 2 }.Select(c => $"statsmodels.MNLogit(bins [100, 200]) [P(class {c})]");

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateReferenceModel(RegressionReference reference, int featureCount)
        => new MultinomialLogisticRegression<double>(new MultinomialLogisticRegressionOptions<double> { Tolerance = 1e-12, MaxIterations = 1000 });

    /// <summary>
    /// The class labels above only show the arg-max agrees; the softmax probabilities of the same fit must match
    /// statsmodels' MNLogit row by row.
    /// </summary>
    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    [InlineData(2)]
    public void ReferenceImplementation_ReproducesHeldOutClassProbabilities(int classIndex)
    {
        var reference = RegressionReferenceFixtures.Get($"statsmodels.MNLogit(bins [100, 200]) [P(class {classIndex})]");
        var data = reference.LoadData();
        var model = (MultinomialLogisticRegression<double>)CreateReferenceModel(reference, data.TrainX.Columns);
        model.Train(data.TrainX, data.TrainY);
        reference.AssertMatches(model.PredictProbabilities(data.TestX).GetColumn(classIndex), data.TestY);
    }
}
