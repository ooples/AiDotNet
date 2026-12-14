using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Regression;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.Regression;

public class OrthogonalRegressionTests : RegressionModelTestBase
{
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new OrthogonalRegression<double>();

    protected override string? Reference => "Total least squares: scipy.linalg.svd of standardized [X | y], smallest singular vector [age, bmi, bp, s5]";

    /// <summary>Issue #2815's own case: all ten features, the parameterless constructor.</summary>
    private const string IssueCase = "Total least squares: scipy.linalg.svd of standardized [X | y], smallest singular vector, all 10 features, default options (#2815)";

    protected override IEnumerable<string> FurtherReferences => new[] { IssueCase };

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateReferenceModel(RegressionReference reference, int featureCount)
        => reference.Reference == IssueCase
            ? new OrthogonalRegression<double>()
            : new OrthogonalRegression<double>(new OrthogonalRegressionOptions<double> { ScaleVariables = true });
}
