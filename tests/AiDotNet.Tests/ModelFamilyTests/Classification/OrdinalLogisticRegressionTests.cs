using AiDotNet.Interfaces;
using AiDotNet.Classification.Ordinal;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;
using Xunit;

namespace AiDotNet.Tests.ModelFamilyTests.Classification;

[Collection("NonParallelClassification")]
public class OrdinalLogisticRegressionTests : ClassificationModelTestBase
{
    protected override string Reference => "statsmodels.miscmodels.ordinal_model.OrderedModel(y, X, distr='logit')";

    // Run to the maximum-likelihood optimum the reference reports (statsmodels BFGS at gtol 1e-10); the default
    // 1000 iterations stop short of it.
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateReferenceModel()
        => new OrdinalLogisticRegression<double>(learningRate: 0.05, maxIterations: 100000, tolerance: 1e-14, regularization: 0.0, seed: 0);

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new OrdinalLogisticRegression<double>();
}
