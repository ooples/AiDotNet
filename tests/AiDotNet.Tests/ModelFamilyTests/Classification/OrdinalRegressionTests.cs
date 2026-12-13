using AiDotNet.Models.Options;
using AiDotNet.Interfaces;
using AiDotNet.Classification;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.Classification;

public class OrdinalRegressionTests : ClassificationModelTestBase
{
    protected override string Reference => "statsmodels.miscmodels.ordinal_model.OrderedModel(y, X, distr='logit')";

    // Run to the maximum-likelihood optimum the reference reports (statsmodels BFGS at gtol 1e-10): no likelihood-change
    // stop, only the iteration cap or a step that no longer improves the likelihood.
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateReferenceModel()
        => new OrdinalRegression<double>(new OrdinalRegressionOptions<double>
        {
            MaxIterations = 100000,
            Tolerance = 0.0,
            RegularizationStrength = 0.0,
            FitIntercept = true,
        });

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new OrdinalRegression<double>();
}
