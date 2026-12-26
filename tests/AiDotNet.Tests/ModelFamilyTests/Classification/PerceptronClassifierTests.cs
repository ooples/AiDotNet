using AiDotNet.Models.Options;
using AiDotNet.Interfaces;
using AiDotNet.Classification.Linear;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.Classification;

public class PerceptronClassifierTests : ClassificationModelTestBase
{
    protected override string Reference => "sklearn.linear_model.Perceptron(max_iter=1000, tol=0.001)";

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new PerceptronClassifier<double>();
}
