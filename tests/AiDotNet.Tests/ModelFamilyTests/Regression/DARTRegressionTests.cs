using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Regression;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.Regression;

public class DARTRegressionTests : RegressionModelTestBase
{
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new DARTRegression<double>();

    protected override string? Reference => "sklearn.ensemble.GradientBoostingRegressor(n_estimators=100, learning_rate=0.1, max_depth=6, min_samples_leaf=20) [DART with DropoutRate=0]";

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateReferenceModel(RegressionReference reference, int featureCount)
        => new DARTRegression<double>(new DARTOptions { NumberOfIterations = 100, LearningRate = 0.1, MaxDepth = 6, MinSamplesLeaf = 20, DropoutRate = 0.0, Seed = 0 });
}
