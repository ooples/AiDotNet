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

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateReferenceModel(RegressionReference reference, int featureCount)
        => new WeightedRegression<double>(new WeightedRegressionOptions<double> { Order = 1, Weights = new Vector<double>(reference.SampleWeights!) });
}
