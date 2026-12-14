using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Regression;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;
using Xunit;

namespace AiDotNet.Tests.ModelFamilyTests.Regression;

public class SymbolicRegressionTests : RegressionModelTestBase
{
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new SymbolicRegression<double>(new SymbolicRegressionOptions
        {
            // The library default (100 x 1000) takes seconds per fit; the family invariants train many times.
            PopulationSize = 50,
            MaxGenerations = 40,
            Seed = 0
        });

    /// <summary>
    /// Exact-answer check in place of a reference-library comparison (see RegressionReferenceCoverageTests): the target
    /// y = x0 * x1 + 2 is an expression of the function set, so genetic programming with linear scaling must find
    /// x0 * x1 (or x1 * x0), whose least-squares scaling is exactly a = 2, b = 1, and reproduce y on held-out rows to
    /// rounding.
    /// </summary>
    [Fact]
    public void NoiseFreeProductTarget_RecoversTheExpressionExactly()
    {
        var random = new Random(1);
        Matrix<double> Rows(int n)
        {
            var m = new Matrix<double>(n, 2);
            for (int i = 0; i < n; i++)
            {
                m[i, 0] = random.NextDouble() * 4 - 2;
                m[i, 1] = random.NextDouble() * 4 - 2;
            }

            return m;
        }

        var train = Rows(40);
        var test = Rows(20);
        var y = new Vector<double>(40);
        for (int i = 0; i < 40; i++) y[i] = train[i, 0] * train[i, 1] + 2;

        var model = new SymbolicRegression<double>(new SymbolicRegressionOptions
        {
            PopulationSize = 100,
            MaxGenerations = 50,
            FitnessThreshold = 1e-20,
            Seed = 0
        });
        model.Train(train, y);

        var predictions = model.Predict(test);
        for (int i = 0; i < test.Rows; i++)
        {
            Assert.Equal(test[i, 0] * test[i, 1] + 2, predictions[i], 9);
        }

        Assert.Equal(new[] { 0, 1 }, model.GetActiveFeatureIndices().ToArray());
    }
}
