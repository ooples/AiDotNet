using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Regression;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.Regression;

public class LocallyWeightedRegressionTests : RegressionModelTestBase
{
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new LocallyWeightedRegression<double>();

    protected override string? Reference => "statsmodels.nonparametric.lowess(frac=0.75, it=0) [bmi]";

    /// <summary>Issue #2820's own case: local linear LOESS on all ten features with the defaults (span 0.75, tricube).</summary>
    private const string IssueCase = "Local linear LOESS: tricube weights over the floor(0.75 n) nearest rows, numpy lstsq, all 10 features, default options (#2820)";

    protected override IEnumerable<string> FurtherReferences => new[] { IssueCase };

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateReferenceModel(RegressionReference reference, int featureCount)
        => reference.Reference == IssueCase
            ? new LocallyWeightedRegression<double>()
            : new LocallyWeightedRegression<double>(new LocallyWeightedRegressionOptions { Span = 0.75 });
}
