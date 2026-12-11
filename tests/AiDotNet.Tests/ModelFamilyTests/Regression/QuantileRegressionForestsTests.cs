using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Regression;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.Regression;

public class QuantileRegressionForestsTests : RegressionModelTestBase
{
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new QuantileRegressionForests<double>();

    protected override string? Reference => "Meinshausen (2006) quantile regression forest, median: leaf co-membership weights of the training targets over sklearn.ensemble.RandomForestRegressor(n_estimators=100, max_depth=10, max_features=1.0)";

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateReferenceModel(RegressionReference reference, int featureCount, int seed)
        => new QuantileRegressionForests<double>(new QuantileRegressionForestsOptions { NumberOfTrees = 100, MaxDepth = 10, MaxFeatures = 1.0, Seed = seed });
}
