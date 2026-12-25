using AiDotNet.Interfaces;
using AiDotNet.Classification.Linear;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;
using Xunit;

namespace AiDotNet.Tests.ModelFamilyTests.Classification;

public class StackingLogisticClassifierTests : ClassificationModelTestBase
{
    protected override string Reference => "sklearn.linear_model.LogisticRegression(C=1.0, solver='newton-cholesky', tol=1e-10, max_iter=10000)";

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new StackingLogisticClassifier<double>();

    [Fact]
    public void AVeryLargeConstantColumnDoesNotChangeTheProbabilities()
    {
        double[] signal = [-2.0, -1.0, -0.5, 0.5, 1.0, 2.0, 0.2];
        double[] labels = [0, 0, 1, 0, 1, 1, 1];
        var plain = new Matrix<double>(signal.Length, 1);
        var withLarge = new Matrix<double>(signal.Length, 2);
        for (int i = 0; i < signal.Length; i++)
        {
            plain[i, 0] = withLarge[i, 0] = signal[i];
            withLarge[i, 1] = 1e308;
        }

        var expected = Probabilities(plain);
        var actual = Probabilities(withLarge);
        for (int i = 0; i < signal.Length; i++) Assert.Equal(expected[i, 1], actual[i, 1], 10);

        Matrix<double> Probabilities(Matrix<double> x)
        {
            var model = new StackingLogisticClassifier<double>();
            model.Train(x, new Vector<double>(labels));
            return model.PredictProbabilities(x);
        }
    }
}
