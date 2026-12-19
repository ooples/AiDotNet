using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Regression;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;
using Xunit;

namespace AiDotNet.Tests.ModelFamilyTests.Regression;

public class KNearestNeighborsRegressionTests : RegressionModelTestBase
{
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new KNearestNeighborsRegression<double>();

    protected override string? Reference => "sklearn.neighbors.KNeighborsRegressor(n_neighbors=5)";

    /// <summary>
    /// The reference is scikit-learn's estimator at its defaults, so the model is built at AiDotNet's defaults: a
    /// default that differs from the documented one (issue #2800) fails the reference check (issue #2809).
    /// </summary>
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateReferenceModel(RegressionReference reference, int featureCount)
        => new KNearestNeighborsRegression<double>();

    /// <summary>
    /// KNN averages the targets of the nearest training rows, so it cannot extrapolate: the probes at -5 and 15
    /// lie outside the [0, 10] training support and share their neighbors with the probes at 0 and 10, so the
    /// prediction is flat (up to the neighbors' noise) there rather than rising. The linear-extrapolation
    /// invariant does not apply.
    /// </summary>
    protected override bool MonotonicResponseInvariantApplicable => false;

    [Fact]
    public void DistanceWeighting_OnlyExactZeroDistanceNeighborsOverrideTheRatioWeights()
    {
        // The second row is 5e-11 from the query: positive, so it keeps its ratio weight (0 / 5e-11 = 0)
        // instead of joining the exact match with weight 1. The prediction is the exact match's target.
        var model = new KNearestNeighborsRegression<double>(new KNearestNeighborsOptions
        {
            K = 2,
            Weights = WeightingScheme.Distance
        });
        var x = new Matrix<double>(new double[,] { { 0.0 }, { 5e-11 } });
        model.Train(x, new Vector<double>(new[] { 10.0, 30.0 }));

        var prediction = model.Predict(new Matrix<double>(new double[,] { { 0.0 } }));

        Assert.Equal(10.0, prediction[0], 12);
    }
}
