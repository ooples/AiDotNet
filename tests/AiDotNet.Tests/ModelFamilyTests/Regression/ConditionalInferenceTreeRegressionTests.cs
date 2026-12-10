using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Regression;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.Regression;

public class ConditionalInferenceTreeRegressionTests : RegressionModelTestBase
{
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new ConditionalInferenceTreeRegression<double>();

    protected override string? Reference => "Conditional inference tree (Hothorn et al. 2006, Algorithm 1): Strasser-Weber permutation test, chi-square(1) via scipy.stats.chi2, Bonferroni, alpha=0.05, minsplit=20, minbucket=7";

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateReferenceModel(RegressionReference reference, int featureCount)
        => new ConditionalInferenceTreeRegression<double>(new ConditionalInferenceTreeOptions
        {
            MinSamplesSplit = 20,
            MinSamplesLeaf = 7,
            MaxDepth = 30,
            SignificanceLevel = 0.05
        });
}
