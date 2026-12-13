using AiDotNet.Models.Options;
using AiDotNet.Interfaces;
using AiDotNet.Classification.Linear;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.Classification;

public class PerceptronClassifierTests : ClassificationModelTestBase
{
    protected override string Reference => "sklearn.linear_model.Perceptron(max_iter=1000, tol=None)";

    // scikit-learn's Perceptron: eta0=1, no penalty (AiDotNet's defaults are a 0.01 rate and an L2 penalty).
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateReferenceModel()
        => new PerceptronClassifier<double>(new LinearClassifierOptions<double>
        {
            LearningRate = 1.0,
            Penalty = LinearPenalty.None,
            MaxIterations = 1000,
            FitIntercept = true,
            Shuffle = true,
            Seed = 0,
        });

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new PerceptronClassifier<double>();
}
