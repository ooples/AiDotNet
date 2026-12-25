using System;
using System.Linq;
using AiDotNet.Classification.Ordinal;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.ModelFamilyTests.Classification;

/// <summary>The borders between the grades of <see cref="OrdinalRidgeRegression{T}"/>.</summary>
public class OrdinalRidgeBordersTests
{
    private const int Rows = 80;

    // Most rows have grade 1.
    private static (Matrix<double> X, Vector<double> Y) Data()
    {
        var x = new Matrix<double>(Rows, 2);
        var y = new Vector<double>(Rows);
        for (int i = 0; i < Rows; i++)
        {
            x[i, 0] = i * 37 % 80 / 8.0;
            x[i, 1] = i * 11 % 17 / 17.0;
            double size = x[i, 0] + 3.0 * (i * 29 % 7 / 7.0 - 0.5);
            y[i] = size < 1.0 ? 0 : size < 7.0 ? 1 : size < 9.0 ? 2 : 3;
        }

        return (x, y);
    }

    [Fact]
    public void Grades_MatchTheRoundedRidgeOfScikitLearn()
    {
        // np.clip(np.round(p), 0, 3) with p = Ridge(alpha=1.0).fit(x, y).predict(x) of scikit-learn 1.10.0, which is what
        // mord's OrdinalRidge predicts. Borders midway between the average predictions of two grades made more errors.
        const string expected = "01212121201010121212120101012121212020101212121212010121212121201012121212120101";
        var (x, y) = Data();
        var model = new OrdinalRidgeRegression<double>();
        model.Train(x, y);
        Assert.Equal(expected, string.Concat(model.Predict(x).ToArray().Select(grade => ((int)grade).ToString())));
    }

    [Fact]
    public void UnevenGrades_GetTheNearestOne()
    {
        // The target is the feature itself, so without a penalty the regression returns it. Borders: 2.5, 4 and 6.5.
        var x = new Matrix<double>(new[,] { { 2.0 }, { 3.0 }, { 5.0 }, { 8.0 } });
        var model = new OrdinalRidgeRegression<double>(alpha: 0.0);
        model.Train(x, new Vector<double>(new[] { 2.0, 3.0, 5.0, 8.0 }));
        var queries = new Matrix<double>(new[,] { { -9.0 }, { 2.4 }, { 2.6 }, { 3.9 }, { 4.1 }, { 6.4 }, { 6.6 }, { 90.0 } });
        Assert.Equal(new[] { 2.0, 2.0, 3.0, 3.0, 5.0, 5.0, 8.0, 8.0 }, model.Predict(queries).ToArray());
    }

    [Fact]
    public void GradesNearTheLimitOfTheType_GetAFiniteBorder()
    {
        // The regression returns about -6.7e307 and 6.7e307, and the border between the grades is 0.
        var x = new Matrix<double>(new[,] { { -1.0 }, { 1.0 } });
        var model = new OrdinalRidgeRegression<double>(alpha: 1.0);
        model.Train(x, new Vector<double>(new[] { -1e308, 1e308 }));
        Assert.Equal(new[] { -1e308, 1e308 }, model.Predict(x).ToArray());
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
