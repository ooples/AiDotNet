using AiDotNet.Regression;
using AiDotNet.Regression.MultiOutput;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;
using Xunit;

namespace AiDotNet.Tests.ModelFamilyTests.Regression;

/// <summary>
/// MultiOutputRegressor maps a matrix to a matrix, so it does not fit <see cref="RegressionModelTestBase"/>; its
/// reference check fits one least-squares head per output and compares every output with scikit-learn's
/// MultiOutputRegressor(LinearRegression()) on the same rows.
/// </summary>
public class MultiOutputRegressorTests
{
    /// <summary>The reference for the first output; <see cref="SecondOutput"/> is the second.</summary>
    public string Reference => "sklearn.multioutput.MultiOutputRegressor(LinearRegression()) [output 0: y]";

    private const string SecondOutput = "sklearn.multioutput.MultiOutputRegressor(LinearRegression()) [output 1: y > 140]";

    public IEnumerable<string> AdditionalReferences => new[] { SecondOutput };

    [Fact]
    public void ReferenceImplementation_ReproducesHeldOutPredictions()
    {
        var references = new[] { RegressionReferenceFixtures.Get(Reference), RegressionReferenceFixtures.Get(SecondOutput) };
        var data = references.Select(r => r.LoadData()).ToArray();
        int rows = data[0].TrainX.Rows;
        var targets = new Matrix<double>(rows, references.Length);
        for (int output = 0; output < references.Length; output++)
        {
            Assert.Equal("MultiOutputRegressor", references[output].Model);
            targets.SetColumn(output, data[output].TrainY);
        }

        var model = new MultiOutputRegressor<double>(() => new MultipleRegression<double>());
        model.Train(data[0].TrainX, targets);
        var predictions = model.Predict(data[0].TestX);

        for (int output = 0; output < references.Length; output++)
        {
            references[output].AssertMatches(predictions.GetColumn(output), data[output].TestY);
        }
    }
}
