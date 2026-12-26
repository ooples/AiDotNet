using System;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet;
using AiDotNet.Enums;
using AiDotNet.Finance.Forecasting.Neural;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Models.Results;
using AiDotNet.NeuralNetworks;
using AiDotNet.Preprocessing.DataPreparation.Splitting.Basic;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNetTests.IntegrationTests.Finance;

/// <summary>DeepAR on a table: covariates, the age feature and forecasts drawn from its own distribution.</summary>
public class DeepARTimeSeriesViewTests
{
    private const int Lookback = 8, Horizon = 3, Length = 80;

    private static DeepAR<double> Network(int covariates, bool age = true, string likelihood = "Gaussian") => new(
        new NeuralNetworkArchitecture<double>(InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: 1, outputSize: 1),
        new DeepAROptions<double>
        {
            LookbackWindow = Lookback, ForecastHorizon = Horizon, HiddenSize = 6, NumLayers = 1, DropoutRate = 0, NumSamples = 60,
            Epochs = 3, BatchSize = 16, LearningRate = 0.01, CovariateSize = covariates, UseAgeFeature = age,
            LikelihoodType = likelihood, Seed = 4,
        });

    // Two covariates, the first of which lifts the series.
    private static Matrix<double> Covariates(int from, int count)
    {
        var x = new Matrix<double>(count, 2);
        for (int i = 0; i < count; i++)
        {
            x[i, 0] = (from + i) % 5 == 0 ? 100 : 0;
            x[i, 1] = Math.Sin(from + i);
        }

        return x;
    }

    private static Vector<double> Series(int count = Length)
        => new(Enumerable.Range(0, count).Select(i => 20 + 3 * Math.Sin(0.6 * i) + (i % 5 == 0 ? 6 : 0)).ToArray());

    private static AiModelResult<double, Matrix<double>, Vector<double>> Trained(
        DeepAR<double> network, TimeSeriesRegressionOptions<double>? options = null)
    {
        // 60 rows train the first fit and 10 each validate and test it, in time order. The builder then trains the
        // forecaster again on all 80, so the history below is all of them.
        var x = network.CovariateCount == 0 ? new Matrix<double>(Length, 1) : Covariates(0, Length);
        return new AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigureModel(network.AsTimeSeriesModel(options))
            .ConfigureDataSplitter(new TrainValTestSplitter<double>(trainSize: 0.75, validationSize: 0.125, shuffle: false))
            .Build(x, Series());
    }

    [Theory(Timeout = 120000)]
    [InlineData("Gaussian")]
    [InlineData("StudentT")]
    public async Task WithCovariates_ItTrainsForecastsSavesLoadsAndClones(string likelihood)
    {
        await Task.Yield();
        var network = Network(2, likelihood: likelihood);
        double[] untrained = network.GetParameters().ToArray();
        var result = Trained(network);
        Assert.NotEqual(untrained, network.GetParameters().ToArray());
        var future = Covariates(Length, 5);

        double[] expected = result.Predict(future).ToArray();

        Assert.Equal(5, expected.Length);
        Assert.Equal(expected, result.Forecast(Series(), 5, future).ToArray());
        var loaded = new AiModelBuilder<double, Matrix<double>, Vector<double>>().DeserializeModel(result.Serialize());
        Assert.Equal(expected, loaded.Forecast(Series(), 5, future).ToArray());
        var copy = Assert.IsType<AiDotNet.Models.Results.AiModelResult<double, Matrix<double>, Vector<double>>>(result.Clone());
        Assert.Equal(expected, copy.Forecast(Series(), 5, future).ToArray());
    }

    [Fact(Timeout = 120000)]
    public async Task FutureCovariates_ChangeOnlyTheStepsFromThere()
    {
        await Task.Yield();
        var result = Trained(Network(2));
        var changed = Covariates(Length, 5);
        changed[2, 0] = 500;

        double[] before = result.Forecast(Series(), 5, Covariates(Length, 5)).ToArray(), after = result.Forecast(Series(), 5, changed).ToArray();

        Assert.Equal(before.Take(2), after.Take(2));
        Assert.NotEqual(before[2], after[2]);
    }

    [Fact(Timeout = 120000)]
    public async Task AnotherHistory_NeedsItsOwnCovariates()
    {
        await Task.Yield();
        var result = Trained(Network(2));
        var other = new Vector<double>(Series().Select(value => value + 4).ToArray());

        var missing = Assert.Throws<ArgumentException>(() => result.Forecast(other, 4, Covariates(Length, 4)));
        Assert.Contains("not the training series", missing.Message);
        Assert.Equal(4, result.Forecast(other, 4, Covariates(0, Length + 4)).Length);
        // The rows of the first fit alone are not what the returned model was trained on, nor are more rows than it had.
        Assert.Throws<ArgumentException>(() => result.Forecast(Series(Length - 20), 4, Covariates(Length - 20, 4)));
        Assert.Throws<ArgumentException>(() => result.Forecast(Series(Length + 20), 4, Covariates(Length + 20, 4)));

        // For the training series both forms say the same.
        Assert.Equal(
            result.Forecast(Series(), 4, Covariates(Length, 4)).ToArray(), result.Forecast(Series(), 4, Covariates(0, Length + 4)).ToArray());
    }

    [Fact(Timeout = 120000)]
    public async Task MissingOrUnusableCovariates_AreAClearError()
    {
        await Task.Yield();
        var with = Trained(Network(2));
        Assert.Contains("trained with 2 covariates", Assert.Throws<ArgumentException>(() => with.Forecast(Series(), 3)).Message);
        Assert.Contains("trained with 2 covariates", Assert.Throws<ArgumentException>(() => with.ForecastQuantiles(Series(), 3)).Message);
        Assert.Throws<ArgumentException>(() => with.Forecast(Series(), 3, new Matrix<double>(3, 1)));

        var without = Trained(Network(0));
        Assert.Contains("without covariates", Assert.Throws<ArgumentException>(
            () => without.Forecast(Series(), 3, Covariates(Length, 3))).Message);
    }

    [Fact(Timeout = 120000)]
    public async Task AnyQuantileOverAnyLength_ComesFromItsOwnDistribution()
    {
        await Task.Yield();
        var network = Network(2);
        var training = Covariates(0, Length);
        var result = Trained(network, new TimeSeriesRegressionOptions<double> { Trend = AutoRegressiveTrend.None });
        int steps = 2 * Horizon + 1;
        var future = Covariates(Length, steps);

        var quantiles = result.ForecastQuantiles(Series(), steps, new[] { 0.03, 0.5, 0.97 }, exogenousVariables: future);

        Assert.Equal((steps, 3), (quantiles.Rows, quantiles.Columns));
        for (int h = 0; h < steps; h++) Assert.True(quantiles[h, 0] < quantiles[h, 1] && quantiles[h, 1] < quantiles[h, 2]);
        Assert.Equal(9, result.ForecastQuantiles(Series(), steps, exogenousVariables: future).Columns);

        // Drawing the futures in batches gives the same ones; more of them, or another seed, does not.
        double[] Medians(int samples, int perBatch, int seed) => result.ForecastQuantiles(
            Series(), steps, new[] { 0.5 }, new ForecastSamplingOptions { Samples = samples, MaxPathsPerBatch = perBatch, Seed = seed }, future)
            .GetColumn(0).ToArray();
        Assert.Equal(Medians(40, 64, 1), Medians(40, 40, 1));
        Assert.NotEqual(Medians(40, 64, 1), Medians(40, 64, 2));
        Assert.NotEqual(Medians(40, 64, 1), Medians(41, 64, 1));

        // Check the uneven final batch against the seeded tensor API. There is no fitted trend,
        // so the sampled values use the series units. Age and both covariates are standardized
        // from the training rows, all 80 of them, including when the value is known for a future step.
        var input = new Tensor<double>(new[] { 1, Lookback + steps, 4 });
        var history = Series();
        var known = Covariates(0, Length + steps);
        for (int t = 0; t < Lookback + steps; t++)
        {
            int index = Length - Lookback + t;
            if (t < Lookback) input[0, t, 0] = history[index];
            input[0, t, 1] = (index - (Length - 1) / 2.0) / Math.Sqrt((Length * Length - 1) / 12.0);
        }
        for (int c = 0; c < 2; c++)
        {
            var values = training.GetColumn(c).ToArray();
            double mean = values.Average();
            double deviation = Math.Sqrt(values.Average(v => (v - mean) * (v - mean)));
            for (int t = 0; t < Lookback + steps; t++) input[0, t, 2 + c] = (known[Length - Lookback + t, c] - mean) / deviation;
        }
        var expected = network.SampleQuantiles(input, steps, new[] { 0.5 },
            new ForecastSamplingOptions { Samples = 40, MaxPathsPerBatch = 7, Seed = 1 }).ToArray();
        var actual = Medians(40, 7, 1);
        Assert.Equal(steps, actual.Length);
        for (int h = 0; h < steps; h++) Assert.Equal(expected[h], actual[h], 9);
    }

    [Fact(Timeout = 120000)]
    public async Task SettingsThatFillInQuantiles_AreRefused()
    {
        await Task.Yield();
        var result = Trained(Network(0));

        Assert.Throws<NotSupportedException>(() => result.ForecastQuantiles(
            Series(), 3, sampling: new ForecastSamplingOptions { Interpolation = ForecastQuantileInterpolation.Linear }));
        Assert.Throws<ArgumentOutOfRangeException>(() => result.ForecastQuantiles(Series(), 3, new[] { 1.0 }));
    }

    [Fact(Timeout = 120000)]
    public async Task Counts_StayWholeNumbersAndKeepTheirTrend()
    {
        await Task.Yield();
        var counts = new Vector<double>(Enumerable.Range(0, Length).Select(i => Math.Round(5 + 0.3 * i + 2 * Math.Sin(i))).ToArray());
        var model = Network(0, likelihood: "NegativeBinomial").AsTimeSeriesModel();
        model.Train(new Matrix<double>(Length, 1), counts);

        var quantiles = model.ForecastQuantiles(counts, 4, new[] { 0.1, 0.9 });

        for (int h = 0; h < 4; h++)
            for (int q = 0; q < 2; q++)
                Assert.True(quantiles[h, q] >= 0 && quantiles[h, q] == Math.Round(quantiles[h, q]), $"{quantiles[h, q]} is not a count.");
    }

    [Fact(Timeout = 120000)]
    public async Task PredictingTheTrainingRows_ReadsTheirCovariates()
    {
        await Task.Yield();
        var model = Network(2).AsTimeSeriesModel();
        model.Train(Covariates(0, Length), Series());
        var changed = Covariates(0, Length);
        changed[30, 0] += 300;

        double[] before = model.Predict(Covariates(0, Length)).ToArray(), after = model.Predict(changed).ToArray();

        Assert.Equal(Length, before.Length);
        Assert.Equal(before.Take(30), after.Take(30));
        Assert.NotEqual(before[30], after[30]);
    }
}
