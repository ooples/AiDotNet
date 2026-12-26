using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Regression;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.Regression;

public class HistGradientBoostingRegressionTests : RegressionModelTestBase
{
    protected override bool AcceptsMissingFeatures => true;

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new HistGradientBoostingRegression<double>();

    protected override string? Reference => "sklearn.ensemble.HistGradientBoostingRegressor(max_iter=100, max_depth=6, early_stopping=False)";

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateReferenceModel(RegressionReference reference, int featureCount)
        => new HistGradientBoostingRegression<double>(new HistGradientBoostingOptions { NumberOfIterations = 100, LearningRate = 0.1, MaxDepth = 6, MaxLeafNodes = 31, MinSamplesLeaf = 20, MaxBins = 255, L2Regularization = 0, UseEarlyStopping = false, Seed = 0 });
}
