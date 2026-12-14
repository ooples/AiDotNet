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

    // Run to the maximum-likelihood optimum the reference reports (statsmodels BFGS at gtol 1e-10), with a
    // tolerance far below the default so the Newton fit stops only at that optimum.
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateReferenceModel()
        => new OrdinalLogisticRegression<double>(
            new AiDotNet.Models.Options.OrdinalLogisticRegressionOptions<double> { MaxIterations = 100000, Tolerance = 1e-14, Regularization = 0.0 });

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new OrdinalLogisticRegression<double>();
}
