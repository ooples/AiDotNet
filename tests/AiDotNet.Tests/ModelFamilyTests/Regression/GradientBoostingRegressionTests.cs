using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Regression;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.Regression;

public class GradientBoostingRegressionTests : RegressionModelTestBase
{
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new GradientBoostingRegression<double>();

    protected override string? Reference => "sklearn.ensemble.GradientBoostingRegressor(n_estimators=100, learning_rate=0.1, max_depth=3, min_samples_leaf=10)";

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateReferenceModel(RegressionReference reference, int featureCount)
        => new GradientBoostingRegression<double>(new GradientBoostingRegressionOptions { NumberOfTrees = 100, LearningRate = 0.1, MaxDepth = 3, MinSamplesLeaf = 10, SubsampleRatio = 1.0, Seed = 0 });
}
