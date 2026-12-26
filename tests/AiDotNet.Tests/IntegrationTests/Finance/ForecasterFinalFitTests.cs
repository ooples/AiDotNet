using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using AiDotNet;
using AiDotNet.Data.Loaders;
using AiDotNet.Enums;
using AiDotNet.Finance.Forecasting.Neural;
using AiDotNet.Interfaces;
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
    public async Task ANetworkOnWindows_CanKeepToItsTrainingRows()
    {
        var (x, y) = Windows(60);
        var optimizer = Optimizer(4);
        optimizer.GetOptions().RefitOnAllRows = false;
        int epochs = 0;
        await new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureTrainingCallback(_ => { epochs++; return true; })
            .ConfigureModel(new TCN<double>(Architecture(), Settings(), optimizer))
            .ConfigureDataLoader(DataLoaders.FromTensors(x, y)).BuildAsync();
        Assert.Equal(4, epochs);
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

    private sealed class Recorder(Func<TrainingProgress<double>, bool> onEpoch) : ITrainingCallback<double>
    {
        public TrainingProgress<double>? LastEpoch { get; private set; }

        public TrainingProgress<double>? End { get; private set; }

        public void OnTrainBegin(TrainingProgress<double> progress)
        {
        }

        public bool OnEpochEnd(TrainingProgress<double> progress)
        {
            LastEpoch = progress;
            return onEpoch(progress);
        }

        public void OnTrainEnd(TrainingProgress<double> progress) => End = progress;
    }

    [Theory(Timeout = 120000)]
    [InlineData(false)]
    [InlineData(true)]
    public async Task TheEndOfTraining_ReportsTheEpochsOfBothFits(bool stops)
    {
        var (x, y) = Windows(60);
        var recorder = new Recorder(progress => !stops || progress.Epoch < 2);
        var result = await new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureTrainingCallback(recorder).ConfigureOptimizer(Optimizer(2))
            .ConfigureModel(Network(1)).ConfigureDataLoader(DataLoaders.FromTensors(x, y)).BuildAsync();

        Assert.NotNull(recorder.End);
        Assert.NotNull(recorder.LastEpoch);
        Assert.Equal(2 + result.ReturnedEpoch, recorder.End.TotalEpochs);
        Assert.Equal(recorder.LastEpoch.TotalEpochs, recorder.End.TotalEpochs);
        Assert.Equal(recorder.LastEpoch.Epoch, recorder.End.Epoch);
    }

    /// <summary>A checkpoint of the first fit needs the optimizer of the first fit.</summary>
    [Fact(Timeout = 120000)]
    public async Task AStoppedFinalFit_LeavesTheOptimizerOfTheFirstOne()
    {
        var (x, y) = Windows(60);
        var optimizer = Optimizer(3);
        int steps = 0;
        await new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureTrainingCallback(progress =>
            {
                if (progress.Epoch == 2) steps = optimizer.CurrentStep;
                return progress.Epoch < 3;
            })
            .ConfigureOptimizer(optimizer)
            .ConfigureModel(Network(1)).ConfigureDataLoader(DataLoaders.FromTensors(x, y)).BuildAsync();

        Assert.True(steps > 0);
        Assert.Equal(steps, optimizer.CurrentStep);
    }

    [Fact]
    public async Task AStoppedFinalFitOfASeries_LeavesTheOptimizerOfTheFirstOne()
    {
        // The network went back to its first fit, but its optimizer kept the steps of the second.
        var (times, series) = Data();
        var optimizer = Optimizer(4);
        int steps = 0, stepsOfTheSecond = 0;
        await new AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigureTrainingCallback(progress =>
            {
                if (progress.Epoch == 3) steps = optimizer.CurrentStep;
                if (progress.Epoch == 4) stepsOfTheSecond = optimizer.CurrentStep;
                return progress.Epoch < 4;
            })
            .ConfigureModel(new TCN<double>(Architecture(), Settings(), optimizer).AsTimeSeriesModel()).BuildAsync(times, series);

        Assert.True(steps > 0);
        Assert.InRange(stepsOfTheSecond, 1, steps - 1);
        Assert.Equal(steps, optimizer.CurrentStep);
    }

    [Fact]
    public void AnUnknownTarget_IsRefused()
    {
        var options = new TimeSeriesRegressionOptions<double> { Target = ForecastTarget.ChangeFromLastValue };
        Assert.Equal("Target", Assert.Throws<ArgumentOutOfRangeException>(() => options.Target = (ForecastTarget)123).ParamName);
        Assert.Equal(ForecastTarget.ChangeFromLastValue, options.Target);
    }

    [Fact]
    public void TheReasonOfAnEarlyStop_CountsEpochsFromOne()
    {
        var optimizer = new Adam(null, new AdamOptions { UseEarlyStopping = true, EarlyStoppingPatience = 3, MaxIterations = 50 });
        int epoch = 0;
        while (!AiDotNet.Optimizers.OptimizerBase<double, Tensor<double>, Tensor<double>>.RecordLossAndCheckEarlyStopping(
                   optimizer, epoch, () => 1.0))
            Assert.True(++epoch < 50);
        Assert.StartsWith($"early stopping at epoch {epoch + 1}:", optimizer.EarlyStopReason);
    }

    [Fact]
    public void ACancellationWithinAnEpoch_ReturnsTheBestCompletedOne()
    {
        var (times, series) = Data();
        using var stop = new CancellationTokenSource();
        var network = new CountingNetwork(5);
        double[]? afterFirst = null;
        network.AfterBatch = () => { if (afterFirst is not null) stop.Cancel(); };
        var view = Assert.IsAssignableFrom<TimeSeriesModelBase<double>>(network.AsTimeSeriesModel(
            new TimeSeriesRegressionOptions<double> { UseEarlyStopping = true, EarlyStoppingPatience = 5 }));
        view.TrainingEpochCallback = _ => { afterFirst ??= network.GetParameters().ToArray(); return true; };
        using (AiDotNet.Helpers.BuildCancellation.Enter(stop.Token)) view.Train(times, series);

        Assert.True(view.StoppedFromOutside);
        Assert.NotNull(afterFirst);
        Assert.Equal(afterFirst, network.GetParameters().ToArray());
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void AStoppedFinalFitWithoutABuilder_LeavesTheNetworkAndOptimizerOfTheFirstOne(bool betweenEpochs)
    {
        // A cancellation between two epochs passed for a finished fit, and the optimizer kept the steps of the second.
        const int passes = 4;
        var (times, series) = Data();
        using var stop = new CancellationTokenSource();
        var optimizer = Optimizer(passes);
        var network = new TCN<double>(Architecture(), Settings(), optimizer);
        var weights = new List<double[]>();
        int steps = 0, epochs = 0, stepsOfTheSecond = 0;
        var view = Assert.IsAssignableFrom<AiDotNet.Finance.Base.ForecasterTimeSeriesView<double>>(network.AsTimeSeriesModel(
            new TimeSeriesRegressionOptions<double> { UseEarlyStopping = true, EarlyStoppingPatience = 50 }));
        view.TrainingEpochCallback = _ =>
        {
            if (++epochs <= passes)
            {
                weights.Add(network.GetParameters().ToArray());
                steps = optimizer.CurrentStep;
                return true;
            }

            stepsOfTheSecond = optimizer.CurrentStep;
            if (betweenEpochs) stop.Cancel();
            return betweenEpochs;
        };
        using (AiDotNet.Helpers.BuildCancellation.Enter(stop.Token)) view.Train(times, series);

        Assert.Equal(passes + 1, epochs);
        Assert.InRange(stepsOfTheSecond, 1, steps - 1);
        Assert.Equal(steps, optimizer.CurrentStep);
        Assert.Equal(weights[view.BestPass!.Value - 1], network.GetParameters().ToArray());
    }

    /// <summary>An AutoML trial has no use for a partly trained model, so there the same stop ends the trial.</summary>
    [Fact]
    public void ACancellationInAnAutoMLTrial_EndsTheTrial()
    {
        var (times, series) = Data();
        using var stop = new CancellationTokenSource();
        var network = new CountingNetwork(5) { AfterBatch = stop.Cancel };
        var view = Assert.IsAssignableFrom<TimeSeriesModelBase<double>>(network.AsTimeSeriesModel(
            new TimeSeriesRegressionOptions<double> { UseEarlyStopping = true, EarlyStoppingPatience = 5 }));

        using (AiDotNet.Helpers.BuildCancellation.Enter(stop.Token))
            Assert.ThrowsAny<OperationCanceledException>(() =>
                AiDotNet.NeuralNetworks.NeuralBatchHelper.TrainMaybeBatched<double, Matrix<double>, Vector<double>>(view, times, series));
    }

    /// <summary>A shuffled split of a series that repeats its value has the values of an ordered one, but not its rows.</summary>
    [Fact]
    public void AShuffledSplitOfEqualValues_IsNotTakenForTheStartOfTheSeries()
    {
        var times = new Matrix<double>(6, 1);
        for (int t = 0; t < 6; t++) times[t, 0] = t;
        var values = new Vector<double>(Enumerable.Repeat(7.0, 6).ToArray());

        (Matrix<double>, Vector<double>) Part(params int[] rows)
        {
            var x = new Matrix<double>(rows.Length, 1);
            for (int i = 0; i < rows.Length; i++) x[i, 0] = rows[i];
            return (x, new Vector<double>(rows.Select(_ => 7.0).ToArray()));
        }

        int? Rows((Matrix<double>, Vector<double>) train, (Matrix<double>, Vector<double>) test)
            => AiModelBuilder<double, Matrix<double>, Vector<double>>.RowsBeforeTest((times, values), train, test).Y?.Length;

        Assert.Equal(5, Rows(Part(0, 1, 2), Part(5)));
        Assert.Null(Rows(Part(0, 4, 2), Part(5)));
        Assert.Null(Rows(Part(0, 1, 2), Part(3)));
    }

    /// <summary>Takes both fits itself, because it cannot be copied, and is stopped at the end of the second.</summary>
    private sealed class Uncopyable(CancellationTokenSource stop) : ExponentialSmoothingModel<double>(new ExponentialSmoothingOptions<double>())
    {
        private int _fits;

        public override IFullModel<double, Matrix<double>, Vector<double>> DeepCopy() => throw new NotSupportedException("no copy");

        protected override void TrainCore(Matrix<double> x, Vector<double> y)
        {
            base.TrainCore(x, y);
            if (++_fits < 2) return;
            stop.Cancel();
            TrainingCancellationToken.ThrowIfCancellationRequested();
        }
    }

    [Fact(Timeout = 120000)]
    public async Task AModelThatCannotBeCopied_GoesBackToItsFirstFitWhenTheSecondIsStopped()
    {
        var (times, series) = Data();
        using var stop = new CancellationTokenSource();
        var result = await new AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigureModel(new Uncopyable(stop)).BuildAsync(times, series, stop.Token);

        Assert.True(stop.IsCancellationRequested);
        int rows = Assert.IsType<Vector<double>>(result.OptimizationResult.TrainingResult.Y).Length;
        var first = new ExponentialSmoothingModel<double>(new ExponentialSmoothingOptions<double>());
        first.Train(times.GetSubMatrix(0, 0, rows, 1), series.GetSubVector(0, rows));
        AssertClose(first.Forecast(series, 6).ToArray(),
            Assert.IsAssignableFrom<TimeSeriesModelBase<double>>(result.Model).Forecast(series, 6).ToArray(), 1e-9);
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
