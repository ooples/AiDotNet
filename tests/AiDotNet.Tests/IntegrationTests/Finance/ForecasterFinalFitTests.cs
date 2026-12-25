using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using AiDotNet;
using AiDotNet.Data.Loaders;
using AiDotNet.Enums;
using AiDotNet.Finance.Forecasting.Neural;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.TimeSeries;
using Xunit;
using Adam = AiDotNet.Optimizers.AdamOptimizer<double, AiDotNet.Tensors.LinearAlgebra.Tensor<double>, AiDotNet.Tensors.LinearAlgebra.Tensor<double>>;
using AdamOptions = AiDotNet.Models.Options.AdamOptimizerOptions<double, AiDotNet.Tensors.LinearAlgebra.Tensor<double>, AiDotNet.Tensors.LinearAlgebra.Tensor<double>>;

namespace AiDotNetTests.IntegrationTests.Finance;

/// <summary>
/// One build of a forecaster chooses the passes on later rows and then learns from all rows; and what the network learns
/// of the series is a choice.
/// </summary>
public class ForecasterFinalFitTests
{
    private const int Lookback = 8;
    private const int Horizon = 3;
    private const int Length = 80;

    private static TCNOptions<double> Settings() => new()
    {
        LookbackWindow = Lookback, ForecastHorizon = Horizon, NumChannels = 4, KernelSize = 2, NumLayers = 2, DropoutRate = 0, Seed = 3,
    };

    private static NeuralNetworkArchitecture<double> Architecture()
        => new(InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: 1, outputSize: Horizon);

    private static Adam Optimizer(int epochs) => new(null, new AdamOptions
    {
        InitialLearningRate = 0.01, MaxIterations = epochs, BatchSize = 16, UseAdaptiveLearningRate = false,
    });

    private static TCN<double> Network(int epochs, TCNOptions<double>? settings = null)
        => new(Architecture(), settings ?? Settings(), Optimizer(epochs));

    private static (Matrix<double> Times, Vector<double> Series) Data(int length = Length)
    {
        var times = new Matrix<double>(length, 1);
        var series = new Vector<double>(length);
        for (int t = 0; t < length; t++)
        {
            times[t, 0] = t;
            series[t] = 50 + 0.4 * t + 5 * Math.Sin(t * Math.PI / 4);
        }

        return (times, series);
    }

    private static void AssertClose(double[] expected, double[] actual, double tolerance)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++) Assert.InRange(actual[i], expected[i] - tolerance, expected[i] + tolerance);
    }

    [Fact(Timeout = 120000)]
    public async Task ABuild_ReturnsTheNetworkTrainedOnAllRows_ForThePassesThatDidBest()
    {
        var (times, series) = Data();
        var network = Network(epochs: 6);
        var epochs = new List<int>();
        var result = await new AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigureTrainingCallback(progress => { epochs.Add(progress.Epoch); return true; })
            .ConfigureModel(network.AsTimeSeriesModel()).BuildAsync(times, series);

        int passes = result.ReturnedEpoch ?? 0;
        Assert.InRange(passes, 1, 6);
        Assert.Equal(Enumerable.Range(0, 6 + passes), epochs);

        // The same network, trained only once: on all rows, for that number of passes.
        var alone = Network(passes);
        alone.AsTimeSeriesModel().Train(times, series);
        AssertClose(alone.GetParameters().ToArray(), network.GetParameters().ToArray(), 1e-9);

        // The scores are still those of rows the scored model had not seen.
        Assert.True(Assert.IsType<Vector<double>>(result.OptimizationResult.TrainingResult.Y).Length < Length);
    }

    [Fact(Timeout = 120000)]
    public async Task AFinalFitThatIsStopped_ReturnsTheFinishedFirstOne()
    {
        var (times, series) = Data();
        var network = Network(epochs: 2);
        var result = await new AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigureTrainingCallback(progress => progress.Epoch < 2)
            .ConfigureModel(network.AsTimeSeriesModel()).BuildAsync(times, series);

        int rows = Assert.IsType<Vector<double>>(result.OptimizationResult.TrainingResult.Y).Length;
        var first = Network(result.ReturnedEpoch ?? 0);
        first.AsTimeSeriesModel().Train(times.GetSubMatrix(0, 0, rows, 1), series.GetSubVector(0, rows));
        AssertClose(first.GetParameters().ToArray(), result.GetParameters().ToArray(), 1e-9);
    }

    [Fact]
    public void EarlyStopping_WatchesTheLatestRows_AndThenLearnsFromAll()
    {
        var (times, series) = Data();
        var network = Network(epochs: 5);
        var view = Assert.IsAssignableFrom<TimeSeriesModelBase<double>>(network.AsTimeSeriesModel(
            new TimeSeriesRegressionOptions<double> { UseEarlyStopping = true, EarlyStoppingPatience = 5 }));
        int epochs = 0;
        view.TrainingEpochCallback = _ => { epochs++; return true; };
        view.Train(times, series);

        var alone = Network(epochs - 5);
        alone.AsTimeSeriesModel().Train(times, series);
        AssertClose(alone.GetParameters().ToArray(), network.GetParameters().ToArray(), 1e-9);
    }

    [Fact(Timeout = 120000)]
    public async Task AStatisticalModel_IsFittedToAllRows()
    {
        var (times, series) = Data();
        ExponentialSmoothingModel<double> Model() => new(new ExponentialSmoothingOptions<double>());
        var result = await new AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigureModel(Model()).BuildAsync(times, series);

        var alone = Model();
        alone.Train(times, series);
        AssertClose(alone.Forecast(series, 6).ToArray(),
            Assert.IsAssignableFrom<TimeSeriesModelBase<double>>(result.Model).Forecast(series, 6).ToArray(), 1e-9);
    }

    /// <summary>Counts the windows it is trained on.</summary>
    private sealed class CountingNetwork(int epochs) : TCN<double>(Architecture(), Settings(), Optimizer(epochs))
    {
        public int Windows { get; private set; }

        public Action? AfterBatch { get; set; }

        public override void Train(Tensor<double> input, Tensor<double> expectedOutput)
        {
            Windows += input.Shape[0];
            base.Train(input, expectedOutput);
            AfterBatch?.Invoke();
        }
    }

    private static (Tensor<double> X, Tensor<double> Y) Windows(int count)
    {
        var (_, series) = Data(count + Lookback + Horizon);
        var x = new Tensor<double>(new[] { count, Lookback, 1 });
        var y = new Tensor<double>(new[] { count, Horizon, 1 });
        for (int i = 0; i < count; i++)
        {
            for (int t = 0; t < Lookback; t++) x[i, t, 0] = (series[i + t] - 70) / 20;
            for (int t = 0; t < Horizon; t++) y[i, t, 0] = (series[i + Lookback + t] - 70) / 20;
        }

        return (x, y);
    }

    [Fact(Timeout = 120000)]
    public async Task ANetworkOnWindows_IsScoredOnLaterOnes_AndTrainedAgainOnAll()
    {
        const int count = 60;
        var (x, y) = Windows(count);
        var network = new CountingNetwork(4);
        int epochs = 0;
        var result = await new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureTrainingCallback(_ => { epochs++; return true; })
            .ConfigureModel(network).ConfigureDataLoader(DataLoaders.FromTensors(x, y)).BuildAsync();

        int passes = result.ReturnedEpoch ?? 0;
        Assert.InRange(passes, 1, 4);
        Assert.Equal(4 + passes, epochs);
        int rows = result.OptimizationResult.TrainingResult.X.Shape[0];
        Assert.True(rows < count);
        Assert.Equal(4 * rows + passes * count, network.Windows);

        // Windows overlap, so the first fit takes the earliest ones.
        Assert.Equal(x.ToArray().Take(rows * Lookback), result.OptimizationResult.TrainingResult.X.ToArray());
    }

    [Fact(Timeout = 120000)]
    public async Task AConfiguredOptimizer_TakesBothFits_AndTheTestRowsAreScored()
    {
        var (x, y) = Windows(60);
        int epochs = 0;
        var result = await new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureTrainingCallback(_ => { epochs++; return true; })
            .ConfigureOptimizer(Optimizer(4))
            .ConfigureModel(Network(1)).ConfigureDataLoader(DataLoaders.FromTensors(x, y)).BuildAsync();

        Assert.Equal(4 + result.ReturnedEpoch, epochs);
        var test = result.OptimizationResult.TestResult;
        Assert.Equal(test.Y.Length, test.Predictions.Length);
        Assert.True(test.Y.Length > 0);
        Assert.True(test.ErrorStats.MSE > 0);
    }

    [Fact(Timeout = 120000)]
    public async Task ACancelledBuild_StopsAfterTheRunningBatch()
    {
        var (x, y) = Windows(100);
        using var stop = new CancellationTokenSource();
        var network = new CountingNetwork(50) { AfterBatch = stop.Cancel };
        var result = await new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureModel(network).ConfigureDataLoader(DataLoaders.FromTensors(x, y)).BuildAsync(stop.Token);

        Assert.Equal(16, network.Windows);
        Assert.True(result.EarlyStopTriggered);
    }

    private static TimeSeriesRegressionOptions<double> Learning(ForecastTarget target)
        => new() { Trend = AutoRegressiveTrend.None, Target = target };

    [Fact]
    public void LearningChanges_ForecastsAHigherSeriesHigherByTheSame()
    {
        var (times, series) = Data();
        var raised = new Vector<double>(series.Select(value => value + 1000).ToArray());

        double[] Difference(ForecastTarget target)
        {
            var view = Network(epochs: 3).AsTimeSeriesModel(Learning(target));
            view.Train(times, series);
            // More steps than the horizon: each part goes on from the forecasts before it.
            return view.Forecast(raised, 8).Zip(view.Forecast(series, 8), (high, low) => high - low).ToArray();
        }

        Assert.All(Difference(ForecastTarget.ChangeFromLastValue), difference => Assert.InRange(difference, 1000 - 1e-6, 1000 + 1e-6));
        Assert.Contains(Difference(ForecastTarget.Value), difference => Math.Abs(difference - 1000) > 1);
    }

    [Fact]
    public void LearningChanges_FollowsASeriesPastItsTrainingRange()
    {
        var (times, series) = Data(200);
        double Error(ForecastTarget target)
        {
            var view = Network(epochs: 30).AsTimeSeriesModel(Learning(target));
            view.Train(times.GetSubMatrix(0, 0, 160, 1), series.GetSubVector(0, 160));
            double sum = 0;
            for (int end = 160; end < 200; end++) sum += Math.Abs(view.Forecast(series.GetSubVector(0, end), 1)[0] - series[end]);
            return sum;
        }

        double changes = Error(ForecastTarget.ChangeFromLastValue), values = Error(ForecastTarget.Value);
        Assert.True(changes < values, $"The error is {changes} for changes and {values} for values.");
    }

    [Fact]
    public void TheNetworksOwnOptions_SetTheTarget_UnlessTheSeriesOptionsDo()
    {
        var (times, series) = Data();
        double[] Forecast(ForecastTarget? ofNetwork, TimeSeriesRegressionOptions<double>? options)
        {
            var settings = Settings();
            if (ofNetwork is { } target) settings.Target = target;
            var view = Network(epochs: 2, settings).AsTimeSeriesModel(options);
            view.Train(times, series);
            return view.Forecast(series, 5).ToArray();
        }

        double[] values = Forecast(null, null);
        double[] changes = Forecast(null, new TimeSeriesRegressionOptions<double> { Target = ForecastTarget.ChangeFromLastValue });
        Assert.NotEqual(values, changes);
        Assert.Equal(changes, Forecast(ForecastTarget.ChangeFromLastValue, null));
        Assert.Equal(values, Forecast(ForecastTarget.ChangeFromLastValue, new TimeSeriesRegressionOptions<double> { Target = ForecastTarget.Value }));
    }

    [Fact(Timeout = 120000)]
    public async Task ASavedModel_KeepsItsTarget()
    {
        var (times, series) = Data();
        var result = await new AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigureModel(Network(epochs: 2).AsTimeSeriesModel(Learning(ForecastTarget.ChangeFromLastValue))).BuildAsync(times, series);
        var next = new Matrix<double>(5, 1);
        for (int i = 0; i < 5; i++) next[i, 0] = Length + i;
        double[] expected = result.Predict(next).ToArray();
        var loaded = new AiModelBuilder<double, Matrix<double>, Vector<double>>().DeserializeModel(result.Serialize());
        Assert.Equal(expected, loaded.Predict(next).ToArray());
    }

    [Fact]
    public void AModelThatLearnsValues_RefusesAnotherTarget()
    {
        var (times, series) = Data();
        var model = new ExponentialSmoothingModel<double>(
            new ExponentialSmoothingOptions<double> { Target = ForecastTarget.ChangeFromLastValue });
        Assert.Contains("Target", Assert.Throws<NotSupportedException>(() => model.Train(times, series)).Message);
    }

    [Fact]
    public void ACopyOfTheOptions_KeepsWhetherATargetWasSet()
    {
        Assert.Null(new TimeSeriesRegressionOptions<double>(new TimeSeriesRegressionOptions<double>()).ConfiguredTarget);
        Assert.Equal(ForecastTarget.ChangeFromLastValue,
            new TimeSeriesRegressionOptions<double>(Learning(ForecastTarget.ChangeFromLastValue)).Target);
    }
}
