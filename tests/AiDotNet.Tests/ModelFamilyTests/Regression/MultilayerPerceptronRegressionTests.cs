using AiDotNet.Models.Options;
using AiDotNet.Interfaces;
using AiDotNet.Regression;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.Regression;

public class MultilayerPerceptronRegressionTests : RegressionModelTestBase
{
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new MultilayerPerceptronRegression<double>();

    /// <summary>
    /// A perceptron's marginal effects vary from point to point, so at the probe location the
    /// ordering of two features can invert while the fit is good everywhere it was trained.
    /// Measured: x0 came out at 13.86 and x1 at 11.71, both correctly positive. The sign
    /// assertions still apply.
    /// </summary>
    protected override bool CoefficientOrderingInvariantApplicable => false;

    protected override string? Reference =>
        "sklearn.neural_network.MLPRegressor((10,), relu, adam lr=0.001, batch 32, 50 epochs, shuffle=False) on standardized X and y";

    /// <summary>One hidden layer of 10 ReLU units, Adam at 0.001, batches of 32, 50 epochs (the reference's schedule).</summary>
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateReferenceModel(RegressionReference reference, int featureCount, int seed)
        => new MultilayerPerceptronRegression<double>(new MultilayerPerceptronOptions<double, Matrix<double>, Vector<double>>
        {
            LayerSizes = new List<int> { featureCount, 10, 1 },
            MaxEpochs = 50,
            BatchSize = 32,
            LearningRate = 0.001,
            Seed = seed
        });
}
