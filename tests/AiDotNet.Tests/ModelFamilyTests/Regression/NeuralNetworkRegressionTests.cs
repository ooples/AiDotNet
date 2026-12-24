using AiDotNet.Models.Options;
using AiDotNet.Interfaces;
using AiDotNet.Regression;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.Regression;

public class NeuralNetworkRegressionTests : RegressionModelTestBase
{
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new NeuralNetworkRegression<double>(new NeuralNetworkRegressionOptions<double, Matrix<double>, Vector<double>> { Seed = 42 });

    protected override string? Reference =>
        "sklearn.neural_network.MLPRegressor((10,), relu, adam lr=0.001, batch 32, 100 epochs, shuffle=True) on raw X, standardized y";

    /// <summary>One hidden layer of 10 ReLU units, Adam at 0.001, batches of 32, 100 epochs (the reference's schedule).</summary>
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateReferenceModel(RegressionReference reference, int featureCount, int seed)
        => new NeuralNetworkRegression<double>(new NeuralNetworkRegressionOptions<double, Matrix<double>, Vector<double>>
        {
            LayerSizes = new List<int> { featureCount, 10, 1 },
            Epochs = 100,
            BatchSize = 32,
            LearningRate = 0.001,
            Seed = seed
        });
}
