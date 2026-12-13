using AiDotNet.Models.Options;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Regression;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.Regression;

public class KNearestNeighborsRegressionTests : RegressionModelTestBase
{
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new KNearestNeighborsRegression<double>();

    protected override string? Reference => "sklearn.neighbors.KNeighborsRegressor(n_neighbors=5)";

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateReferenceModel(RegressionReference reference, int featureCount)
        => new KNearestNeighborsRegression<double>(new KNearestNeighborsOptions { K = 5, Weights = WeightingScheme.Uniform });

    /// <summary>
    /// KNN averages the targets of the nearest training rows, so it cannot extrapolate: the probes at -5 and 15
    /// lie outside the [0, 10] training support and share their neighbors with the probes at 0 and 10, so the
    /// prediction is flat (up to the neighbors' noise) there rather than rising. The linear-extrapolation
    /// invariant does not apply.
    /// </summary>
    protected override bool MonotonicResponseInvariantApplicable => false;
}
