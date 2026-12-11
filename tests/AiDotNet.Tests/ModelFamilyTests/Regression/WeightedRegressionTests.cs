using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Regression;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.Regression;

public class WeightedRegressionTests : RegressionModelTestBase
{
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new WeightedRegression<double>();

    protected override string? Reference => "sklearn.linear_model.LinearRegression().fit(sample_weight=1+(i%3))";

    /// <summary>Issue #2820's own case: the defaults (unit weights), which is ordinary least squares.</summary>
    private const string IssueCase = "sklearn.linear_model.LinearRegression() as WeightedRegression with default unit weights (#2820)";

    protected override IEnumerable<string> FurtherReferences => new[] { IssueCase };

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateReferenceModel(RegressionReference reference, int featureCount)
        => reference.Reference == IssueCase
            ? new WeightedRegression<double>()
            : new WeightedRegression<double>(new WeightedRegressionOptions<double> { Order = 1, Weights = new Vector<double>(reference.SampleWeights!) });
}
