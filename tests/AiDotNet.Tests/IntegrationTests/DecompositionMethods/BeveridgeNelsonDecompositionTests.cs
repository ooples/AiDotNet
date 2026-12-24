using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using AiDotNet.DecompositionMethods.TimeSeriesDecomposition;
using AiDotNet.Enums;
using AiDotNet.Enums.AlgorithmTypes;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.TimeSeries;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.DecompositionMethods;

/// <summary>
/// The Beveridge-Nelson decomposition against the forecasts of statsmodels (scripts/reference-fixtures/beveridge_nelson.py).
/// </summary>
public class BeveridgeNelsonDecompositionTests
{
    private static readonly Lazy<JsonElement> Reference = new(() => JsonDocument.Parse(File.ReadAllText(Path.Combine(
        AppContext.BaseDirectory, "IntegrationTests", "DecompositionMethods", "ReferenceData", "beveridge_nelson.json"))).RootElement);

    private static JsonElement Case(int index) => Reference.Value.GetProperty("cases")[index];

    private static double[] Numbers(JsonElement values) => values.EnumerateArray().Select(v => v.GetDouble()).ToArray();

    private static double[] Doubles<T>(Vector<T> values) => values.ToArray().Select(v => Convert.ToDouble(v)).ToArray();

    private static double[] Trend<T>(TimeSeriesDecompositionBase<T> decomposition) => Doubles(decomposition.GetComponentAsVector(DecompositionComponentType.Trend));

    private static double[] Cycle<T>(TimeSeriesDecompositionBase<T> decomposition) => Doubles(decomposition.GetComponentAsVector(DecompositionComponentType.Cycle));

    private static double Gap(double[] a, double[] b)
    {
        Assert.Equal(a.Length, b.Length);
        double[] gaps = a.Zip(b, (x, y) => Math.Abs(x - y)).ToArray();
        // Max leaves NaN out.
        Assert.DoesNotContain(gaps, gap => double.IsNaN(gap));
        return gaps.Max();
    }

    private static BeveridgeNelsonDecompositionOptions<double> Arima(int p, int q) => new()
    {
        Algorithm = BeveridgeNelsonAlgorithmType.ARIMA,
        ArimaOptions = new ARIMAOptions<double> { P = p, Q = q, SeasonalP = 0, SeasonalQ = 0, Tolerance = 1e-13, MaxIterations = 5000 },
    };

    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    [InlineData(2)]
    public void The_autoregression_gives_the_far_forecasts_of_statsmodels(int index)
    {
        double[] y = Numbers(Case(index).GetProperty("series"));
        double[] expected = Numbers(Case(index).GetProperty("standard").GetProperty("trend")[0]);

        var exact = new BeveridgeNelsonDecomposition<double>(new Vector<double>(y));
        var single = new BeveridgeNelsonDecomposition<float>(new Vector<float>(y.Select(v => (float)v).ToArray()));

        Assert.True(Gap(expected, Trend(exact)) < 1e-9, $"off by {Gap(expected, Trend(exact))}");
        Assert.True(Gap(expected, Trend(single)) < 1e-4, $"off by {Gap(expected, Trend(single))} in float");
        Assert.True(Gap(y, Trend(exact).Zip(Cycle(exact), (a, b) => a + b).ToArray()) < 1e-12);
        Assert.Equal(0, exact.MultivariateTrend.Rows);
    }

    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    public void The_ARIMA_model_gives_the_far_forecasts_of_statsmodels(int index)
    {
        double[] y = Numbers(Case(index).GetProperty("series"));
        foreach (JsonElement model in Case(index).GetProperty("arima").EnumerateArray())
        {
            int p = model.GetProperty("p").GetInt32(), q = model.GetProperty("q").GetInt32();
            var decomposition = new BeveridgeNelsonDecomposition<double>(new Vector<double>(y), Arima(p, q));

            // Both searches for the largest likelihood stop close to it, not on it.
            double gap = Gap(Numbers(model.GetProperty("trend")), Trend(decomposition));
            Assert.True(gap < 1e-4, $"ARIMA({p}, 1, {q}) is off by {gap}");
        }
    }

    [Theory]
    [InlineData(2, 0, 0, 0)]
    [InlineData(1, 1, 0, 0)]
    [InlineData(1, 0, 1, 1)]
    [InlineData(0, 0, 1, 0)]
    public void The_last_trend_value_is_where_the_forecasts_of_the_model_lead(int p, int q, int seasonalP, int seasonalQ)
    {
        double[] y = Numbers(Case(0).GetProperty("series"));
        BeveridgeNelsonDecompositionOptions<double> options = Arima(p, q);
        var arima = options.ArimaOptions ?? throw new InvalidOperationException();
        (arima.SeasonalP, arima.SeasonalQ, arima.SeasonalPeriod, arima.D, arima.SeasonalD) = (seasonalP, seasonalQ, 4, 1, 0);
        var model = new ARIMAModel<double>(arima);
        model.Train(new Matrix<double>(Enumerable.Range(0, y.Length).Select(t => new[] { (double)t }).ToArray()), new Vector<double>(y));

        const int far = 2000;
        double[] ahead = model.Forecast(new Vector<double>(y), far).ToArray();
        double growth = (ahead[far - 1] - ahead[far - 1001]) / 1000;

        double level = Trend(new BeveridgeNelsonDecomposition<double>(new Vector<double>(y), options)).Last();
        Assert.Equal(ahead[far - 1] - far * growth, level, 1e-7);
        Assert.True(Math.Abs(level - y[y.Length - 1]) > 1e-3);
    }

    [Fact]
    public void Several_series_give_the_far_forecasts_of_statsmodels()
    {
        JsonElement test = Reference.Value.GetProperty("several");
        double[][] series = test.GetProperty("series").EnumerateArray().Select(Numbers).ToArray();
        var options = new BeveridgeNelsonDecompositionOptions<double>
        {
            Algorithm = BeveridgeNelsonAlgorithmType.Multivariate, MultivariateSeries = Matrix<double>.FromColumns(new Vector<double>(series[1])),
        };

        var decomposition = new BeveridgeNelsonDecomposition<double>(new Vector<double>(series[0]), options);

        for (int c = 0; c < 2; c++)
        {
            double[] trend = decomposition.MultivariateTrend.GetColumn(c).ToArray();
            double size = c == 0 ? 1.0 : 40.0;
            Assert.True(Gap(Numbers(test.GetProperty("trend")[c]), trend) < 1e-9 * size, $"series {c}");
            Assert.True(Gap(series[c], trend.Zip(decomposition.MultivariateCycle.GetColumn(c).ToArray(), (a, b) => a + b).ToArray()) < 1e-11 * size);
        }

        Assert.Equal(decomposition.MultivariateTrend.GetColumn(0).ToArray(), Trend(decomposition));
        Assert.True(Gap(Trend(decomposition), Trend(new BeveridgeNelsonDecomposition<double>(new Vector<double>(series[0])))) > 0.01, "The other series changes nothing.");
    }

    [Theory]
    [InlineData(BeveridgeNelsonAlgorithmType.Standard)]
    [InlineData(BeveridgeNelsonAlgorithmType.ARIMA)]
    public void A_straight_line_is_its_own_trend(BeveridgeNelsonAlgorithmType algorithm)
    {
        foreach (double slope in new[] { 0.0, 0.3 })
        {
            double[] y = Enumerable.Range(0, 40).Select(t => 7 + slope * t).ToArray();
            var decomposition = new BeveridgeNelsonDecomposition<double>(new Vector<double>(y), new BeveridgeNelsonDecompositionOptions<double> { Algorithm = algorithm });
            Assert.Equal(y, Trend(decomposition));
        }
    }

    [Fact]
    public void The_settings_are_copied_and_the_series_stays_as_it_is()
    {
        double[] y = Numbers(Case(0).GetProperty("series"));
        var series = new Vector<double>(y);
        BeveridgeNelsonDecompositionOptions<double> options = Arima(1, 1);
        var copy = new BeveridgeNelsonDecompositionOptions<double>(options);
        if (options.ArimaOptions is { } arima) arima.P = 3;

        Assert.Equal(1, copy.ArimaOptions?.P);
        Assert.Equal(1e-13, copy.ArimaOptions?.Tolerance);
        _ = new BeveridgeNelsonDecomposition<double>(series, copy);
        Assert.Equal(y, series.ToArray());
    }

    [Fact]
    public void What_cannot_be_decomposed_says_why()
    {
        double[] y = Numbers(Case(0).GetProperty("series"));
        string Message(Action<BeveridgeNelsonDecompositionOptions<double>> set, double[]? other = null)
        {
            var options = new BeveridgeNelsonDecompositionOptions<double>();
            set(options);
            return Assert.ThrowsAny<ArgumentException>(() => new BeveridgeNelsonDecomposition<double>(new Vector<double>(other ?? y), options)).Message;
        }

        void Model(BeveridgeNelsonDecompositionOptions<double> options, int d, int seasonalD, int p = 1)
            => (options.Algorithm, options.ArimaOptions) = (BeveridgeNelsonAlgorithmType.ARIMA, new ARIMAOptions<double> { P = p, D = d, SeasonalD = seasonalD });

        Assert.Contains("Unknown algorithm", Message(o => o.Algorithm = (BeveridgeNelsonAlgorithmType)9));
        Assert.Contains("needs MultivariateSeries", Message(o => o.Algorithm = BeveridgeNelsonAlgorithmType.Multivariate));
        Assert.Contains("only used by the multivariate", Message(o => o.MultivariateSeries = new Matrix<double>(120, 1)));
        Assert.Contains("one row for each of the 120", Message(o => (o.Algorithm, o.MultivariateSeries) = (BeveridgeNelsonAlgorithmType.Multivariate, new Matrix<double>(119, 1))));
        Assert.Contains("only used by the ARIMA", Message(o => o.ArimaOptions = new ARIMAOptions<double>()));
        Assert.Contains("differenced once", Message(o => Model(o, 0, 0)));
        Assert.Contains("differenced once", Message(o => Model(o, 1, 1)));
        Assert.Contains("must not be negative", Message(o => Model(o, 1, 0, -1)));
        Assert.Contains("needs at least", Message(o => Model(o, 1, 0), new[] { 1.0, 2.0, 4.0, 3.0 }));
        Assert.Contains("index 3", Message(_ => { }, y.Select((v, t) => t == 3 ? double.NaN : v).ToArray()));
        // A wave without noise repeats for ever, and a doubling series grows ever faster.
        Assert.Contains("do not settle", Message(_ => { }, Enumerable.Range(0, 36).Select(t => 5 + 0.3 * t + 2 * Math.Sin(2 * Math.PI * t / 12)).ToArray()));
        Assert.Contains("do not settle", Message(_ => { }, Enumerable.Range(0, 40).Select(t => Math.Pow(1.2, t)).ToArray()));
    }
}
