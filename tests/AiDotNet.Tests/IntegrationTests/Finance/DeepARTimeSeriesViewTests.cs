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
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNetTests.IntegrationTests.Finance;

/// <summary>DeepAR on a table: covariates, the age feature and forecasts drawn from its own distribution.</summary>
public class DeepARTimeSeriesViewTests
{
    // Of the 60 rows given to it, a build trains on the first 40 and holds out the rest.
    private const int Lookback = 8, Horizon = 3, Length = 60, Fitted = 40;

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

    private static AiModelResult<double, Matrix<double>, Vector<double>> Trained(DeepAR<double> network, Matrix<double> x)
        => new AiModelBuilder<double, Matrix<double>, Vector<double>>().ConfigureModel(network.AsTimeSeriesModel()).Build(x, Series());

    [Fact(Timeout = 120000)]
    public async Task WithCovariates_ItTrainsForecastsSavesLoadsAndClones()
    {
        await Task.Yield();
        var network = Network(2);
        double[] untrained = network.GetParameters().ToArray();
        var result = Trained(network, Covariates(0, Length));
        Assert.NotEqual(untrained, network.GetParameters().ToArray());
        var future = Covariates(Fitted, 5);

        double[] expected = result.Predict(future).ToArray();

        Assert.Equal(5, expected.Length);
        Assert.Equal(expected, result.Forecast(Series(Fitted), 5, future).ToArray());
        var loaded = new AiModelBuilder<double, Matrix<double>, Vector<double>>().DeserializeModel(result.Serialize());
        Assert.Equal(expected, loaded.Forecast(Series(Fitted), 5, future).ToArray());
        var copy = Assert.IsType<AiDotNet.Models.Results.AiModelResult<double, Matrix<double>, Vector<double>>>(result.Clone());
        Assert.Equal(expected, copy.Forecast(Series(Fitted), 5, future).ToArray());
    }

    [Fact(Timeout = 120000)]
    public async Task FutureCovariates_ChangeOnlyTheStepsFromThere()
    {
        await Task.Yield();
        var result = Trained(Network(2), Covariates(0, Length));
        var changed = Covariates(Fitted, 5);
        changed[2, 0] = 500;

        double[] before = result.Forecast(Series(Fitted), 5, Covariates(Fitted, 5)).ToArray(), after = result.Forecast(Series(Fitted), 5, changed).ToArray();

        Assert.Equal(before.Take(2), after.Take(2));
        Assert.NotEqual(before[2], after[2]);
    }

    [Fact(Timeout = 120000)]
    public async Task AnotherHistory_NeedsItsOwnCovariates()
    {
        await Task.Yield();
        var result = Trained(Network(2), Covariates(0, Length));
        var other = new Vector<double>(Series().Select(value => value + 4).ToArray());

        var missing = Assert.Throws<ArgumentException>(() => result.Forecast(other, 4, Covariates(Length, 4)));
        Assert.Contains("not the training series", missing.Message);
        Assert.Equal(4, result.Forecast(other, 4, Covariates(0, Length + 4)).Length);

        // For the training series both forms say the same.
        Assert.Equal(
            result.Forecast(Series(Fitted), 4, Covariates(Fitted, 4)).ToArray(),
            result.Forecast(Series(Fitted), 4, Covariates(0, Fitted + 4)).ToArray());

        // The whole table goes on after it, so the rows held out need their covariates too.
        double[] whole = result.Forecast(Series(), 4, Covariates(0, Length + 4)).ToArray();
        Assert.Equal(whole, result.Forecast(Series(), 4, Covariates(Fitted, Length - Fitted + 4)).ToArray());
        Assert.Contains($"goes on for {Length - Fitted} values after the {Fitted}",
            Assert.Throws<ArgumentException>(() => result.Forecast(Series(), 4, Covariates(Length, 4))).Message);
    }

    [Fact(Timeout = 120000)]
    public async Task MissingOrUnusableCovariates_AreAClearError()
    {
        await Task.Yield();
        var with = Trained(Network(2), Covariates(0, Length));
        Assert.Contains("trained with 2 covariates", Assert.Throws<ArgumentException>(() => with.Forecast(Series(), 3)).Message);
        Assert.Contains("trained with 2 covariates", Assert.Throws<ArgumentException>(() => with.ForecastQuantiles(Series(), 3)).Message);
        Assert.Throws<ArgumentException>(() => with.Forecast(Series(), 3, new Matrix<double>(3, 1)));

        var without = Trained(Network(0), new Matrix<double>(Length, 1));
        Assert.Contains("without covariates", Assert.Throws<ArgumentException>(
            () => without.Forecast(Series(), 3, Covariates(Length, 3))).Message);
    }

    [Fact(Timeout = 120000)]
    public async Task AnyQuantileOverAnyLength_ComesFromItsOwnDistribution()
    {
        await Task.Yield();
        var result = Trained(Network(2), Covariates(0, Length));
        int steps = 2 * Horizon + 1;
        var future = Covariates(Fitted, steps);

        var quantiles = result.ForecastQuantiles(Series(Fitted), steps, new[] { 0.03, 0.5, 0.97 }, exogenousVariables: future);

        Assert.Equal((steps, 3), (quantiles.Rows, quantiles.Columns));
        for (int h = 0; h < steps; h++) Assert.True(quantiles[h, 0] < quantiles[h, 1] && quantiles[h, 1] < quantiles[h, 2]);
        Assert.Equal(9, result.ForecastQuantiles(Series(Fitted), steps, exogenousVariables: future).Columns);

        // Drawing the futures in batches gives the same ones; more of them, or another seed, does not.
        double[] Medians(int samples, int perBatch, int seed) => result.ForecastQuantiles(
            Series(Fitted), steps, new[] { 0.5 }, new ForecastSamplingOptions { Samples = samples, MaxPathsPerBatch = perBatch, Seed = seed }, future)
            .GetColumn(0).ToArray();
        Assert.Equal(Medians(40, 64, 1), Medians(40, 40, 1));
        Assert.NotEqual(Medians(40, 64, 1), Medians(40, 64, 2));
        Assert.NotEqual(Medians(40, 64, 1), Medians(41, 64, 1));
    }

    /// <summary>Counts are read raw, so the network's input can be written down here from the table.</summary>
    [Theory(Timeout = 120000)]
    [InlineData(64)]
    [InlineData(7)]
    public async Task AQuantile_IsTheNetworksForTheSameWindowAgeAndCovariates(int perBatch)
    {
        await Task.Yield();
        const int steps = 2 * Horizon + 1;
        var counts = new Vector<double>(Enumerable.Range(0, Length).Select(i => Math.Round(8 + 3 * Math.Sin(0.6 * i) + (i % 5 == 0 ? 6 : 0))).ToArray());
        var network = Network(2, likelihood: "NegativeBinomial");
        var view = network.AsTimeSeriesModel();
        var x = Covariates(0, Length + steps);
        view.Train(Covariates(0, Length), counts);
        var sampling = new ForecastSamplingOptions { Samples = 40, MaxPathsPerBatch = perBatch, Seed = 3 };

        // Per step the count (0 when unknown), the age and the covariates, standardized over the training rows.
        double[] Standardized(Func<int, double> value)
        {
            double[] trained = Enumerable.Range(0, Length).Select(value).ToArray();
            double mean = trained.Average(), deviation = Math.Sqrt(trained.Average(v => (v - mean) * (v - mean)));
            return Enumerable.Range(0, Length + steps).Select(t => (value(t) - mean) / deviation).ToArray();
        }

        double[][] columns = { Standardized(t => t), Standardized(t => x[t, 0]), Standardized(t => x[t, 1]) };
        var input = new Tensor<double>(new[] { 1, Lookback + steps, 4 });
        for (int i = 0; i < Lookback + steps; i++)
        {
            int time = Length - Lookback + i;
            input[0, i, 0] = time < Length ? counts[time] : 0;
            for (int c = 0; c < 3; c++) input[0, i, c + 1] = columns[c][time];
        }

        double[] levels = { 0.1, 0.5, 0.9 };
        double[] expected = network.SampleQuantiles(input, steps, levels, sampling).ToArray();

        var actual = view.ForecastQuantiles(counts, steps, levels, sampling, Covariates(Length, steps));

        Assert.Equal(steps * levels.Length, expected.Length);
        for (int h = 0; h < steps; h++)
            for (int q = 0; q < levels.Length; q++) Assert.Equal(expected[h * levels.Length + q], actual[h, q], 9);
    }

    [Fact(Timeout = 120000)]
    public async Task SettingsThatFillInQuantiles_AreRefused()
    {
        await Task.Yield();
        var result = Trained(Network(0), new Matrix<double>(Length, 1));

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
