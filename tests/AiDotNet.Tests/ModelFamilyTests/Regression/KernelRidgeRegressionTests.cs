using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Regression;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.Regression;

public class KernelRidgeRegressionTests : RegressionModelTestBase
{
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new KernelRidgeRegression<double>();

    protected override string? Reference => "sklearn.kernel_ridge.KernelRidge(kernel='rbf', gamma=10, alpha=0.1) on y - mean(y)";

    /// <summary>Issue #2817's own case: the defaults (RBF, gamma = 1 / (columns * Var(X)), LambdaKRR = 1) on all ten features.</summary>
    private const string IssueCase = "sklearn.kernel_ridge.KernelRidge(alpha=1, kernel='rbf', gamma=1/(columns*Var(X))) on y - mean(y), default options (#2817)";

    protected override IEnumerable<string> FurtherReferences => new[] { IssueCase };

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateReferenceModel(RegressionReference reference, int featureCount)
        => reference.Reference == IssueCase
            ? new KernelRidgeRegression<double>()
            : new KernelRidgeRegression<double>(new KernelRidgeRegressionOptions { KernelType = KernelType.RBF, Gamma = 10.0, LambdaKRR = 0.1 });

    /// <summary>
    /// The default kernel is RBF, whose influence decays away from the training points, so a probe outside the
    /// training support relaxes toward the target mean instead of continuing to rise (scikit-learn's KernelRidge
    /// behaves the same). The model used to blend in an ordinary least-squares fit that extrapolated linearly; that
    /// blend was not kernel ridge and is gone. The replacement check is
    /// <see cref="RegressionModelTestBase{T}.ReferenceImplementation_ReproducesHeldOutPredictions"/>.
    /// </summary>
    protected override bool MonotonicResponseInvariantApplicable => false;
}
