using System;
using System.Linq;
using AiDotNet.Classification.Ordinal;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.ModelFamilyTests.Classification;

/// <summary>The borders between the grades of <see cref="OrdinalRidgeRegression{T}"/>.</summary>
public class OrdinalCutPointsTests
{
    private const int Rows = 80;

    // Grades 2, 3, 5 and 8, most of them 3.
    private static readonly double[] Labels = { 2.0, 3.0, 5.0, 8.0 };

    private static (Matrix<double> X, Vector<double> Y) Data()
    {
        var x = new Matrix<double>(Rows, 2);
        var y = new Vector<double>(Rows);
        for (int i = 0; i < Rows; i++)
        {
            x[i, 0] = i * 37 % 80 / 8.0;
            x[i, 1] = i * 11 % 17 / 17.0;
            double size = x[i, 0] + 3.0 * (i * 29 % 7 / 7.0 - 0.5);
            y[i] = Labels[size < 1.0 ? 0 : size < 7.0 ? 1 : size < 9.0 ? 2 : 3];
        }

        return (x, y);
    }

    private static int Errors(double[] predictions, int[] grades, double[] borders)
        => predictions.Where((p, i) => borders.Count(b => p > b) != grades[i]).Count();

    [Fact]
    public void Borders_HaveTheFewestErrorsOfAll()
    {
        var random = new Random(3);
        for (int round = 0; round < 40; round++)
        {
            // One decimal gives equal predictions, which must share a grade.
            var predictions = Enumerable.Range(0, 14).Select(_ => Math.Round(random.NextDouble() * 2.0, 1)).ToArray();
            var grades = predictions.Select(_ => random.Next(3)).ToArray();
            var borders = OrdinalCutPointFit.Fit(predictions, grades, 3);
            Assert.True(borders[0] <= borders[1]);

            var places = Enumerable.Range(-1, 23).Select(k => k / 10.0 + 0.05).ToArray();
            int lowest = places.SelectMany(a => places.Where(b => b >= a).Select(b => Errors(predictions, grades, new[] { a, b }))).Min();
            Assert.Equal(lowest, Errors(predictions, grades, borders));
        }
    }

    [Fact]
    public void SkewedGrades_GetTheFewestErrorsPossibleWithScikitLearnsRidge()
    {
        // On the predictions of scikit-learn's Ridge(alpha=1.0), a search over all borders finds 7 errors as the fewest.
        // Borders midway between the average predictions of two grades, which favor the rare grades, make 19.
        var (x, y) = Data();
        var model = new OrdinalRidgeRegression<double>();
        model.Train(x, y);
        var predicted = model.Predict(x);
        Assert.Equal(7, Enumerable.Range(0, Rows).Count(i => predicted[i] != y[i]));
    }

    [Fact]
    public void TheBorders_SurviveSavingAndCopying()
    {
        var (x, y) = Data();
        var model = new OrdinalRidgeRegression<double>(40.0);
        model.Train(x, y);
        var expected = model.Predict(x).ToArray();
        var loaded = new OrdinalRidgeRegression<double>();
        loaded.Deserialize(model.Serialize());
        Assert.Equal(expected, loaded.Predict(x).ToArray());
        Assert.Equal(expected, model.Clone().Predict(x).ToArray());
    }

    [Theory]
    [InlineData(-1.0)]
    [InlineData(double.NaN)]
    [InlineData(double.PositiveInfinity)]
    public void UnusableRidgeStrength_IsRefused(double alpha)
        => Assert.Throws<ArgumentOutOfRangeException>(() => new OrdinalRidgeRegression<double>(alpha));
}
