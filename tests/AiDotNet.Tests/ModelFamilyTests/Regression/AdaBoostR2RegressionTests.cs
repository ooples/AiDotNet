using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Regression;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.Regression;

public class AdaBoostR2RegressionTests : RegressionModelTestBase
{
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new AdaBoostR2Regression<double>();

    protected override string? Reference => "sklearn.ensemble.AdaBoostRegressor(DecisionTreeRegressor(max_depth=3), n_estimators=50, loss='linear')";

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateReferenceModel(RegressionReference reference, int featureCount, int seed)
        => new AdaBoostR2Regression<double>(new AdaBoostR2RegressionOptions { NumberOfEstimators = 50, MaxDepth = 3, Seed = seed });
}
