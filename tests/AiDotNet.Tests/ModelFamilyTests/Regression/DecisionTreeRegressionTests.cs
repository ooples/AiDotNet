using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Regression;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.Regression;

public class DecisionTreeRegressionTests : RegressionModelTestBase
{
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new DecisionTreeRegression<double>();

    protected override string? Reference => "sklearn.tree.DecisionTreeRegressor(max_depth=6, min_samples_leaf=5)";

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateReferenceModel(RegressionReference reference, int featureCount)
        => new DecisionTreeRegression<double>(new DecisionTreeOptions { MaxDepth = 6, MinSamplesLeaf = 5, MaxFeatures = 1.0, Seed = 0 });
}
