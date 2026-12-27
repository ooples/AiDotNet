using System;
using System.IO;
using System.Linq;
using System.Text.Json;
using AiDotNet.Finance.Volatility;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Finance;

/// <summary>
/// HAR-RV against an ordinary least squares fit of Corsi's (2009) regression in numpy
/// (tools/reference-data/har_rv_reference.py): the regressors, the coefficients, the fit and the forecast.
/// </summary>
public class HarRvReferenceTests
{
    private static readonly Lazy<JsonElement> Fixture = new(() =>
    {
        const string name = "har_rv_reference.json";
        string relative = Path.Combine("UnitTests", "Finance", "ReferenceData", name);
        string path = Path.Combine(AppContext.BaseDirectory, relative);
        if (!File.Exists(path))
        {
            var dir = new DirectoryInfo(AppContext.BaseDirectory);
            while (dir is not null && !File.Exists(Path.Combine(dir.FullName, "tests", "AiDotNet.Tests", relative))) dir = dir.Parent;
            path = Path.Combine(dir?.FullName ?? throw new FileNotFoundException(name), "tests", "AiDotNet.Tests", relative);
        }

        return JsonDocument.Parse(File.ReadAllText(path)).RootElement;
    });

    private static double[] Values(JsonElement element) => element.EnumerateArray().Select(v => v.GetDouble()).ToArray();

    private static double[] Series() => Values(Fixture.Value.GetProperty("series"));

    private static void AssertClose(double[] expected, double[] actual, double tolerance)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
            Assert.True(Math.Abs(expected[i] - actual[i]) <= tolerance, $"{i}: {expected[i]:R} vs {actual[i]:R}");
    }

    private static HarRvModel<double> Fitted(bool intercept)
    {
        var model = new HarRvModel<double>(new RegressionOptions<double> { UseIntercept = intercept });
        model.FitRealizedVariance(Series());
        return model;
    }

    [Fact]
    public void TheRegressorsAreTheDailyWeeklyAndMonthlyMeans()
    {
        var (x, y) = new HarRvModel<double>().BuildHarDesign(Series());

        double[] expected = Values(Fixture.Value.GetProperty("design"));
        Assert.Equal(3, x.Columns);
        Assert.Equal(expected.Length / 3, x.Rows);
        var actual = new double[expected.Length];
        for (int i = 0; i < x.Rows; i++)
            for (int j = 0; j < 3; j++) actual[(i * 3) + j] = x[i, j];
        AssertClose(expected, actual, 1e-12);
        AssertClose(Values(Fixture.Value.GetProperty("target")), y.ToArray(), 0.0);
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void CoefficientsFitAndForecastMatchOrdinaryLeastSquares(bool intercept)
    {
        var expected = Fixture.Value.GetProperty(intercept ? "intercept" : "no_intercept");
        var model = Fitted(intercept);

        var coefficients = model.Coefficients.ToArray();
        AssertClose(Values(expected.GetProperty("coefficients")),
            intercept ? new[] { model.Intercept }.Concat(coefficients).ToArray() : coefficients, 1e-9);
        AssertClose(Values(expected.GetProperty("fitted")),
            model.Predict(model.BuildHarDesign(Series()).X).ToArray(), 1e-9);
        Assert.Equal(expected.GetProperty("forecast").GetDouble(), model.ForecastNextVariance(Series()), 9);
        Assert.Equal(expected.GetProperty("annualized").GetDouble(), model.ForecastAnnualizedVol(Series()), 8);
    }

    [Fact]
    public void TheDefaultModelFitsTheConstantOfThePaper()
    {
        var model = new HarRvModel<double>();
        model.FitRealizedVariance(Series());
        Assert.Equal(Fixture.Value.GetProperty("intercept").GetProperty("forecast").GetDouble(), model.ForecastNextVariance(Series()), 9);
    }

    [Fact]
    public void SavingAndCloningKeepTheForecast()
    {
        var model = Fitted(true);
        double expected = model.ForecastNextVariance(Series());

        var loaded = new HarRvModel<double>();
        loaded.Deserialize(model.Serialize());

        Assert.Equal(expected, loaded.ForecastNextVariance(Series()));
        Assert.Equal(expected, ((HarRvModel<double>)model.Clone()).ForecastNextVariance(Series()));
    }

    [Fact]
    public void UnusableInputIsRefused()
    {
        var model = new HarRvModel<double>();
        Assert.Throws<InvalidOperationException>(() => model.ForecastNextVariance(Series()));
        Assert.Throws<ArgumentException>(() => model.FitRealizedVariance(new double[HarRvModel<double>.MonthlyWindow]));
        Assert.Throws<ArgumentException>(() => Fitted(true).ForecastNextVariance(Array.Empty<double>()));
    }
}
