using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet;
using AiDotNet.Enums;
using AiDotNet.Finance.Base;
using AiDotNet.Finance.Forecasting.Neural;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.TimeSeries;
using Xunit;
using Adam = AiDotNet.Optimizers.AdamOptimizer<double, AiDotNet.Tensors.LinearAlgebra.Tensor<double>, AiDotNet.Tensors.LinearAlgebra.Tensor<double>>;
using AdamOptions = AiDotNet.Models.Options.AdamOptimizerOptions<double, AiDotNet.Tensors.LinearAlgebra.Tensor<double>, AiDotNet.Tensors.LinearAlgebra.Tensor<double>>;

namespace AiDotNetTests.IntegrationTests.Finance;

/// <summary>A neural forecaster used on a table through <c>AsTimeSeriesModel()</c>.</summary>
public class ForecasterTimeSeriesViewTests
{
    private const int Lookback = 8;
    private const int Horizon = 3;
    private const int Length = 80;

    private static NeuralNetworkArchitecture<double> Architecture(int features = 1)
        => new(InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: features, outputSize: Horizon * features);

    private static TCNOptions<double> Settings() => new()
    {
        LookbackWindow = Lookback, ForecastHorizon = Horizon, NumChannels = 4, KernelSize = 2, NumLayers = 2, DropoutRate = 0, Seed = 3,
    };

    private static Adam Optimizer(int epochs) => new(null, new AdamOptions
    {
        InitialLearningRate = 0.01, MaxIterations = epochs, BatchSize = 16, UseAdaptiveLearningRate = false,
    });

    private static TCN<double> Network(int epochs = 3) => new(Architecture(), Settings(), Optimizer(epochs));

    [Fact]
    public void Tcn_recipe_uses_the_configured_rate_epochs_and_batch_size()
    {
        var settings = Settings();
        settings.LearningRate = 0.0007;
        settings.Epochs = 3;
        settings.BatchSize = 7;
        using var network = new TCN<double>(Architecture(), settings);
        var active = Assert.IsType<Adam>(((IOwnTrainingSetup<double>)network).ResolveTrainingOptimizer());
        var options = Assert.IsType<AdamOptions>(active.GetOptions());
        Assert.Equal(settings.LearningRate, options.InitialLearningRate);
        Assert.Equal(settings.Epochs, options.MaxIterations);
        Assert.Equal(settings.BatchSize, options.BatchSize);

        var (times, series) = Data();
        var view = Assert.IsAssignableFrom<TimeSeriesModelBase<double>>(network.AsTimeSeriesModel());
        int completed = 0;
        view.TrainingEpochCallback = _ => { completed++; return true; };
        view.Train(times, series);
        Assert.Equal(settings.Epochs, completed);
        int windows = Length - Lookback - Horizon + 1;
        Assert.Equal(settings.Epochs * (windows / settings.BatchSize), active.CurrentStep);
    }

    [Theory]
    [InlineData(0, 8)]
    [InlineData(2, 0)]
    public void Tcn_rejects_an_empty_training_schedule(int epochs, int batchSize)
    {
        var settings = Settings();
        settings.Epochs = epochs;
        settings.BatchSize = batchSize;
        Assert.Throws<ArgumentException>(() => new TCN<double>(Architecture(), settings));
    }

    [Fact(Timeout = 120000)]
    public async Task Tcn_default_rate_is_stable_during_the_first_two_updates()
    {
        await Task.Yield();
        // Reproduce the old MoreData probe's 512 uniform samples, data seed 42 and network seed 1234.
        // The current input contract requires the context length and feature axis explicitly.
        var options = new TCNOptions<double> { LookbackWindow = 512, Seed = 1234 };
        var architecture = new NeuralNetworkArchitecture<double>(InputType.OneDimensional,
            NeuralNetworkTaskType.Regression, inputSize: 1, outputSize: options.ForecastHorizon);
        using var network = new TCN<double>(architecture, options);
        var optimizer = ((IOwnTrainingSetup<double>)network).ResolveTrainingOptimizer();
        Assert.Equal(0.002, Assert.IsType<AdamOptions>(optimizer.GetOptions()).InitialLearningRate);

        var random = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(42);
        double[] Samples(int count) => Enumerable.Range(0, count).Select(_ => random.NextDouble()).ToArray();
        var input = new Tensor<double>(Samples(options.LookbackWindow), new[] { 1, options.LookbackWindow, 1 });
        var expected = Samples(options.ForecastHorizon);
        var target = new Tensor<double>(expected, network.Predict(input).Shape.ToArray());
        double Error() => network.Predict(input).ToArray().Zip(expected, (a, b) => (a - b) * (a - b)).Average();
        double initial = Error();
        network.Train(input, target);
        double first = Error();
        network.Train(input, target);
        double second = Error();
        Assert.True(NumericalStabilityHelper.IsFinite(initial) && first < initial && second < first,
            $"Cold-start MSE should decrease on both updates. Measured {initial:R}, {first:R}, {second:R}.");
    }

    [Fact]
    public void Tcn_uses_the_builder_optimizer_only_for_the_duration_of_its_override()
    {
        var supplied = Optimizer(3);
        var configured = Optimizer(1);
        var settings = Settings();
        settings.LearningRate = 0.007;
        settings.Epochs = 5;
        settings.BatchSize = 8;
        using var network = new TCN<double>(Architecture(), settings, supplied);
        var suppliedOptions = Assert.IsType<AdamOptions>(supplied.GetOptions());
        Assert.Equal(0.01, suppliedOptions.InitialLearningRate);
        Assert.Equal(3, suppliedOptions.MaxIterations);
        Assert.Equal(16, suppliedOptions.BatchSize);
        var setup = (IOwnTrainingSetup<double>)network;
        Assert.Same(supplied, network.TrainingOptimizer);
        Assert.Same(supplied, setup.ResolveTrainingOptimizer());
        network.SetBaseTrainOptimizer(configured);
        Assert.Same(configured, setup.ResolveTrainingOptimizer());
        var (times, series) = Data();
        var view = Assert.IsAssignableFrom<TimeSeriesModelBase<double>>(network.AsTimeSeriesModel());
        view.Train(times, series);
        Assert.Equal(4, configured.CurrentStep); // one epoch, four full batches of 16 windows
        Assert.Equal(0, supplied.CurrentStep);
        network.SetBaseTrainOptimizer(null);
        Assert.Same(supplied, setup.ResolveTrainingOptimizer());
        view.Train(times, series);
        Assert.Equal(12, supplied.CurrentStep); // three epochs of four batches
        Assert.Equal(4, configured.CurrentStep);
    }

    /// <summary>A forecaster with known quantiles: the network's forecast plus a normal spread of 2 scaled units.</summary>
    private sealed class QuantileNetwork : TCN<double>
    {
        public QuantileNetwork()
            : base(Architecture(), Settings(), Optimizer(1))
        {
        }

        internal override IReadOnlyList<double> ForecastQuantileLevels { get; } = new[] { 0.1, 0.5, 0.9 };

        protected override Tensor<double> ForecastCore(Tensor<double> historicalData, double[]? quantiles)
        {
            var point = base.ForecastCore(historicalData, null);
            if (quantiles is null) return point;
            var values = point.ToArray()
                .SelectMany(value => quantiles.Select(level => value + 2 * StatisticalSpecialFunctions.InverseNormal(level))).ToArray();
            return new Tensor<double>(new[] { historicalData.Shape[0], Horizon, quantiles.Length }, new Vector<double>(values));
        }
    }

    private static (Matrix<double> Times, Vector<double> Series) Data()
    {
        var times = new Matrix<double>(Length, 1);
        var series = new Vector<double>(Length);
        for (int t = 0; t < Length; t++)
        {
            times[t, 0] = t;
            series[t] = 50 + 0.4 * t + 5 * Math.Sin(t * Math.PI / 4);
        }

        return (times, series);
    }

    private static Matrix<double> Times(int start, int count)
    {
        var times = new Matrix<double>(count, 1);
        for (int i = 0; i < count; i++) times[i, 0] = start + i;
        return times;
    }

    /// <summary>The parameters of the view are the network's, each once, before and after training.</summary>
    [Fact(Timeout = 120000)]
    public async Task ItsParameters_AreTheNetworks()
    {
        await Task.Yield();
        var (times, series) = Data();
        var network = Network();
        var view = network.AsTimeSeriesModel();
        Assert.Equal(network.GetParameters().ToArray(), view.GetParameters().ToArray());

        view.Train(times, series);
        double[] trained = network.GetParameters().ToArray();
        Assert.Equal(trained, view.GetParameters().ToArray());
        Assert.Equal(network.ParameterCount, view.ParameterCount);

        double[] halved = trained.Select(value => value / 2).ToArray();
        view.SetParameters(new Vector<double>(halved));
        Assert.Equal(halved, network.GetParameters().ToArray());
    }

    [Fact]
    public void EmbeddedModel_RequiresAnExactRegisteredForecasterName()
    {
        var type = typeof(TCN<>);
        foreach (string name in new[]
        {
            type.Name, type.AssemblyQualifiedName!, "Unknown.Namespace." + type.Name,
            typeof(ForecasterTimeSeriesView<>).FullName!, // A registered model, but not a forecast network.
        })
            Assert.Throws<System.IO.InvalidDataException>(() =>
                ModelTypeRegistry.CreateRegistered<double, ForecastingModelBase<double>>(name));
    }

    [Fact(Timeout = 120000)]
    public async Task ThroughTheBuilder_ItTrainsPredictsSavesLoadsAndClones()
    {
        var (times, series) = Data();
        var network = Network();
        double[] before = network.GetParameters().ToArray();

        var result = await new AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigureModel(network.AsTimeSeriesModel()).BuildAsync(times, series);

        Assert.NotEqual(before, network.GetParameters().ToArray());
        double[] expected = result.Predict(Times(20, 40)).ToArray();
        Assert.Equal(40, expected.Length);
        Assert.All(expected, value => Assert.InRange(value, 0, 200));

        var loaded = new AiModelBuilder<double, Matrix<double>, Vector<double>>().DeserializeModel(result.Serialize());
        Assert.Equal(network.GetParameters().ToArray(), loaded.GetParameters().ToArray());
        Assert.Equal(expected, loaded.Predict(Times(20, 40)).ToArray());
        Assert.Equal(expected, result.Clone().Predict(Times(20, 40)).ToArray());
    }

    [Fact(Timeout = 120000)]
    public async Task AnUnsetLength_IsReportedOnce_AndASetOneIsNot()
    {
        var (times, series) = Data();
        using var trace = new System.IO.StringWriter();
        using var listener = new System.Diagnostics.TextWriterTraceListener(trace);
        var unset = new TCN<double>(Architecture(), Settings(), new Adam(null, new AdamOptions { BatchSize = 32 }));
        var view = Assert.IsAssignableFrom<TimeSeriesModelBase<double>>(unset.AsTimeSeriesModel());
        view.TrainingEpochCallback = _ => false; // one epoch is enough here
        System.Diagnostics.Trace.Listeners.Add(listener);
        try
        {
            var result = await new AiModelBuilder<double, Matrix<double>, Vector<double>>().ConfigureModel(view).BuildAsync(times, series);
            string notice = Assert.Single(result.TrainingNotices);
            Assert.Contains("TCN", notice);
            Assert.Equal(2, trace.ToString().Split(new[] { notice }, StringSplitOptions.None).Length);
        }
        finally
        {
            System.Diagnostics.Trace.Listeners.Remove(listener);
        }

        var set = await new AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigureModel(Network(epochs: 1).AsTimeSeriesModel()).BuildAsync(times, series);
        Assert.Empty(set.TrainingNotices);
    }

    /// <summary>A pretrained forecaster: it repeats the last value and records the window it was given.</summary>
    private sealed class FailingFitNetwork(bool pretrained) : TCN<double>(Architecture(), Settings(), Optimizer(1))
    {
        public bool FailAfterBatch { get; set; } = true;
        internal override bool ForecastsWithoutTraining => pretrained;
        internal override IReadOnlyList<double> ForecastQuantileLevels { get; } = new[] { 0.1, 0.5, 0.9 };

        public override void Train(Tensor<double> input, Tensor<double> expectedOutput)
        {
            base.Train(input, expectedOutput);
            if (FailAfterBatch) throw new InvalidOperationException("Stopped after an update.");
        }
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void AnIncompleteFit_BlocksAllForecastsUntilRetrained(bool pretrained)
    {
        var (times, series) = Data();
        using var network = new FailingFitNetwork(pretrained);
        var view = network.AsTimeSeriesModel(new TimeSeriesRegressionOptions<double> { UseEarlyStopping = false });
        var error = Assert.Throws<InvalidOperationException>(() => view.Train(times, series));
        Assert.Contains("Stopped after an update", error.Message);
        Assert.Throws<InvalidOperationException>(() => view.Forecast(series, 3));
        Assert.Throws<InvalidOperationException>(() => view.ForecastQuantiles(series, 3));
        Assert.Throws<InvalidOperationException>(() => view.Predict(times));
        Assert.Throws<InvalidOperationException>(() => view.PredictQuantiles(times));

        network.FailAfterBatch = false;
        view.Train(times, series);
        Assert.Equal(3, view.Forecast(series, 3).Length);
        network.FailAfterBatch = true;
        Assert.Throws<InvalidOperationException>(() => view.Train(times, series));
        Assert.Throws<InvalidOperationException>(() => view.Forecast(series, 3));
    }

    private sealed class PretrainedNetwork : TCN<double>
    {
        public PretrainedNetwork()
            : base(Architecture(), Settings(), Optimizer(1))
        {
        }

        public double[] Window { get; private set; } = Array.Empty<double>();

        internal override bool ForecastsWithoutTraining => true;

        internal override bool ReadsMissingValues => true;

        protected override Tensor<double> ForecastCore(Tensor<double> historicalData, double[]? quantiles)
        {
            Window = historicalData.ToArray();
            double last = Window[Window.Length - 1];
            return new Tensor<double>(new[] { 1, Horizon, 1 }, new Vector<double>(Enumerable.Repeat(last, Horizon).ToArray()));
        }
    }

    [Fact]
    public void APretrainedModel_ForecastsRawHistoriesUntrained_WithMissingValuesMarked()
    {
        var network = new PretrainedNetwork();
        var model = network.AsTimeSeriesModel();
        var history = new Vector<double>(new double[] { 40, 41, 43 });

        Assert.Equal(new[] { 43.0, 43, 43 }, model.Forecast(history, 3).ToArray());
        Assert.All(network.Window.Take(Lookback - 3), value => Assert.True(double.IsNaN(value)));
        Assert.Equal(new[] { 40.0, 41, 43 }, network.Window.Skip(Lookback - 3).ToArray());
        Assert.Equal(5, model.Forecast(history, 5).Length);
        Assert.Throws<InvalidOperationException>(() => model.Predict(Times(0, 4)));
        Assert.Throws<InvalidOperationException>(() => Network().AsTimeSeriesModel().Forecast(history, 3));
    }

    /// <summary>A forecaster that prepares its windows itself; it records what it is trained and asked on.</summary>
    private sealed class RawNetwork : TCN<double>
    {
        public RawNetwork()
            : base(Architecture(), Settings(), Optimizer(1))
        {
        }

        public List<double> Trained { get; } = new();

        public double[] Window { get; private set; } = Array.Empty<double>();

        internal override bool ReadsRawValues => true;

        public override void Train(Tensor<double> input, Tensor<double> expectedOutput)
        {
            Trained.AddRange(input.ToArray());
            Trained.AddRange(expectedOutput.ToArray());
            base.Train(input, expectedOutput);
        }

        protected override Tensor<double> ForecastCore(Tensor<double> historicalData, double[]? quantiles)
        {
            Window = historicalData.ToArray();
            return base.ForecastCore(historicalData, quantiles);
        }
    }

    [Fact]
    public void AModelThatReadsRawValues_GetsThemInTrainingAndForecasts()
    {
        var (times, series) = Data();
        var network = new RawNetwork();
        var model = network.AsTimeSeriesModel();
        model.Train(times, series);

        var known = new HashSet<double>(series.ToArray());
        Assert.NotEmpty(network.Trained);
        Assert.All(network.Trained, value => Assert.Contains(value, known));

        double[] forecast = model.Forecast(series, Horizon).ToArray();
        Assert.Equal(series.ToArray().Skip(Length - Lookback).ToArray(), network.Window);
        var window = new Tensor<double>(new[] { 1, Lookback, 1 }, new Vector<double>(network.Window));
        Assert.Equal(network.Forecast(window).ToArray(), forecast);

        Assert.Throws<ArgumentException>(() => new RawNetwork().AsTimeSeriesModel(
            new TimeSeriesRegressionOptions<double> { Trend = AutoRegressiveTrend.Constant }));
    }

    [Fact(Timeout = 120000)]
    public async Task ItLearnsTheSeries_AndForecastsAnyNumberOfSteps()
    {
        await Task.Yield();
        var (times, series) = Data();
        var model = Network(epochs: 150).AsTimeSeriesModel();
        model.Train(times, series);

        // Better than repeating the last value, inside training and past its end.
        double[] fitted = model.Predict(times).ToArray();
        double Error(Func<int, double> forecast) => Enumerable.Range(Lookback, Length - Lookback)
            .Average(t => Math.Pow(forecast(t) - series[t], 2));
        Assert.True(Error(t => fitted[t]) < 0.5 * Error(t => series[t - 1]));

        double[] ahead = model.Forecast(series, 8).ToArray();
        Assert.Equal(8, ahead.Length);
        Assert.Equal(ahead, model.Predict(Times(Length, 8)).ToArray());
        double Truth(int t) => 50 + 0.4 * t + 5 * Math.Sin(t * Math.PI / 4);
        double last = series[Length - 1];
        Assert.True(Enumerable.Range(0, 8).Average(i => Math.Abs(ahead[i] - Truth(Length + i)))
            < Enumerable.Range(0, 8).Average(i => Math.Abs(last - Truth(Length + i))));
    }

    [Theory]
    [InlineData(null)]
    [InlineData(7)]
    public void Window_shuffle_uses_the_network_seed_unless_the_view_has_its_own(int? seed)
    {
        var (times, series) = Data();
        using var network = Network(epochs: 1);
        var options = new TimeSeriesRegressionOptions<double> { Seed = seed };
        var view = Assert.IsAssignableFrom<TimeSeriesModelBase<double>>(network.AsTimeSeriesModel(options));
        view.Train(times, series);
        Assert.Equal(3, network.UsedSeed);
        Assert.Equal(seed ?? network.UsedSeed, view.UsedSeed);
        Assert.Equal(seed, options.Seed);
    }

    [Theory]
    [InlineData(0)]
    [InlineData(600)]
    public void ATimeLimit_DoesNotReplaceTheEpochs(int seconds)
    {
        var (times, series) = Data();
        var view = Assert.IsAssignableFrom<TimeSeriesModelBase<double>>(
            Network(epochs: 2).AsTimeSeriesModel(new TimeSeriesRegressionOptions<double> { MaxTrainingTimeSeconds = seconds }));
        int epochs = 0;
        view.TrainingEpochCallback = _ => { epochs++; return true; };
        view.Train(times, series);
        Assert.Equal(2, epochs);
    }

    [Fact(Timeout = 120000)]
    public async Task AConfiguredLoss_TrainsTheNetwork()
    {
        var (times, series) = Data();
        async Task<double[]> Forecast(ILossFunction<double>? viaBuilder, ILossFunction<double>? viaNetwork)
        {
            var network = new TCN<double>(Architecture(), Settings(), Optimizer(3), viaNetwork);
            var builder = new AiModelBuilder<double, Matrix<double>, Vector<double>>().ConfigureModel(network.AsTimeSeriesModel());
            if (viaBuilder is not null) builder.ConfigureLossFunction(viaBuilder);
            return (await builder.BuildAsync(times, series)).Predict(times).ToArray();
        }

        double[] configured = await Forecast(new MeanAbsoluteErrorLoss<double>(), null);
        Assert.Equal(await Forecast(null, new MeanAbsoluteErrorLoss<double>()), configured);
        Assert.NotEqual(await Forecast(null, new MeanSquaredErrorLoss<double>()), configured);
    }

    [Fact]
    public void ASeasonalPeriod_ChangesTheFittedTrend_AndIsRefusedWithoutOne()
    {
        var (times, series) = Data();
        double[] Forecast(int period)
        {
            var model = Network(epochs: 1).AsTimeSeriesModel(new TimeSeriesRegressionOptions<double>
            {
                Trend = AutoRegressiveTrend.ConstantAndLinear, SeasonalPeriod = period,
            });
            model.Train(times, series);
            return model.Forecast(series, 5).ToArray();
        }

        double[] seasonal = Forecast(8);
        Assert.Equal(seasonal, Forecast(8));
        Assert.NotEqual(Forecast(0), seasonal);
        Assert.Throws<ArgumentException>(() => Network().AsTimeSeriesModel(
            new TimeSeriesRegressionOptions<double> { Trend = AutoRegressiveTrend.None, SeasonalPeriod = 8 }));
    }

    [Fact]
    public void AShortHistory_IsFilledOnTheLeftWithItsFirstValue()
    {
        var (times, series) = Data();
        var model = Network(epochs: 1).AsTimeSeriesModel(new TimeSeriesRegressionOptions<double> { Trend = AutoRegressiveTrend.None });
        model.Train(times, series);
        var filled = new Vector<double>(new double[] { 60, 60, 60, 60, 60, 60, 61, 62 });
        Assert.Equal(model.Forecast(filled, 5).ToArray(), model.Forecast(new Vector<double>(new double[] { 60, 61, 62 }), 5).ToArray());
    }

    [Fact]
    public void Quantiles_AreTheModelsOwnUpToTheHorizonAndSampledPastIt()
    {
        var (times, series) = Data();
        var model = new QuantileNetwork().AsTimeSeriesModel();
        model.Train(times, series);
        Assert.Equal(new[] { 0.1, 0.5, 0.9 }, model.QuantileLevels);
        model.ForecastSampling = new ForecastSamplingOptions { Samples = 200, Seed = 5 };

        var forecast = model.ForecastQuantiles(series, 6);
        Assert.Equal((6, 3), (forecast.Rows, forecast.Columns));
        double[] point = model.Forecast(series, Horizon).ToArray();
        for (int h = 0; h < Horizon; h++) Assert.Equal(point[h], forecast[h, 1], 8);
        for (int h = 0; h < 6; h++) Assert.True(forecast[h, 0] < forecast[h, 1] && forecast[h, 1] < forecast[h, 2]);

        var same = model.PredictQuantiles(Times(Length, 6), new[] { 0.9 });
        Assert.Equal((6, 1), (same.Rows, same.Columns));
        for (int h = 0; h < 6; h++) Assert.Equal(forecast[h, 2], same[h, 0], 10);
        Assert.Contains("0.8", Assert.Throws<NotSupportedException>(() => model.ForecastQuantiles(series, 2, new[] { 0.8 })).Message);
    }

    [Fact(Timeout = 120000)]
    public async Task SamplingSettings_GoThroughTheBuilder_AndAPointModelRefusesThem()
    {
        var (times, series) = Data();
        var sampling = new ForecastSamplingOptions { Samples = 50, Seed = 8 };
        var view = new QuantileNetwork().AsTimeSeriesModel(
            new TimeSeriesRegressionOptions<double> { ForecastSampling = sampling });
        var result = await new AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigureModel(view).BuildAsync(times, series);
        Assert.Equal((50, 8), (view.ForecastSampling.Samples, view.ForecastSampling.Seed));
        Assert.Equal(5, result.ForecastQuantiles(series, 5).Rows);

        Assert.Throws<InvalidOperationException>(() =>
            Network(epochs: 1).AsTimeSeriesModel(
                new TimeSeriesRegressionOptions<double> { ForecastSampling = sampling }));
        var pointOnly = Network(epochs: 1).AsTimeSeriesModel();
        Assert.Contains("TCN", Assert.Throws<NotSupportedException>(() => pointOnly.ForecastQuantiles(series, 2)).Message);
    }

    private sealed class NoTail : IForecastTail
    {
        public double Quantile(double level, IReadOnlyList<double> levels, IReadOnlyList<double> values)
            => level < levels[0] ? values[0] : values[values.Count - 1];
    }

    [Fact]
    public void ACustomTail_IsSharedByCloning_AndAskedForAfterLoading()
    {
        var (times, series) = Data();
        var model = Network(epochs: 1).AsTimeSeriesModel();
        model.Train(times, series);
        var tail = new NoTail();
        model.ForecastSampling = new ForecastSamplingOptions
        {
            Samples = 7,
            LowerTail = new ForecastTailOptions { Kind = ForecastTailKind.StudentT, DegreesOfFreedom = 4 },
            UpperTail = new ForecastTailOptions { Kind = ForecastTailKind.Custom, CustomTail = tail },
        };

        var clone = Assert.IsAssignableFrom<IQuantileTimeSeriesModel<double>>(model.Clone());
        Assert.Same(tail, clone.ForecastSampling.UpperTail?.CustomTail);

        var loaded = Network(epochs: 1).AsTimeSeriesModel();
        loaded.Deserialize(model.Serialize());
        Assert.Equal(7, loaded.ForecastSampling.Samples);
        Assert.Equal(4, loaded.ForecastSampling.LowerTail?.DegreesOfFreedom);
        Assert.Contains("NoTail", Assert.Throws<InvalidOperationException>(() => loaded.ForecastSampling.Validate()).Message);
        Assert.Equal(model.Forecast(series, 5).ToArray(), loaded.Forecast(series, 5).ToArray());
    }

    // The same settings on the network's own options act as they do when passed to the view.
    [Fact]
    public void SeriesSettingsOfTheNetworksOwnOptions_Apply()
    {
        var (times, series) = Data();
        double[] Forecast(Action<TimeSeriesRegressionOptions<double>> set, bool onNetwork)
        {
            var own = Settings();
            var passed = new TimeSeriesRegressionOptions<double>();
            set(onNetwork ? own : passed);
            var model = new TCN<double>(Architecture(), own, Optimizer(2)).AsTimeSeriesModel(onNetwork ? null : passed);
            model.Train(times, series);
            return model.Forecast(series, 5).ToArray();
        }

        double[] plain = Forecast(_ => { }, onNetwork: true);
        foreach (var set in new Action<TimeSeriesRegressionOptions<double>>[]
        {
            o => o.Trend = AutoRegressiveTrend.None,
            o => { o.Trend = AutoRegressiveTrend.ConstantAndLinear; o.SeasonalPeriod = 5; },
            o => o.MaxPredictionAbsValue = 0.01,
        })
        {
            double[] applied = Forecast(set, onNetwork: true);
            Assert.Equal(Forecast(set, onNetwork: false), applied);
            Assert.NotEqual(plain, applied);
        }

        foreach (var set in new Action<TimeSeriesRegressionOptions<double>>[]
        {
            o => o.LagOrder = 4,
            o => o.IncludeTrend = false,
            o => o.AutocorrelationCorrection = false,
            o => o.ModelType = TimeSeriesModelType.SARIMA,
            o => o.UseIntercept = false,
        })
            Assert.Throws<ArgumentException>(() => Forecast(set, onNetwork: true));
    }

    // Early stopping holds back the end of the series, which only happens when the setting arrives.
    [Fact]
    public void EarlyStoppingOfTheNetworksOwnOptions_StopsTheTraining()
    {
        var (times, series) = Data();
        int Epochs(bool stops)
        {
            var own = Settings();
            own.UseEarlyStopping = stops;
            own.EarlyStoppingPatience = 1;
            own.EarlyStoppingMinDelta = 1e6;
            var view = Assert.IsAssignableFrom<TimeSeriesModelBase<double>>(
                new TCN<double>(Architecture(), own, Optimizer(12)).AsTimeSeriesModel());
            int epochs = 0;
            view.TrainingEpochCallback = _ => { epochs++; return true; };
            view.Train(times, series);
            return epochs;
        }

        Assert.Equal(12, Epochs(stops: false));
        Assert.InRange(Epochs(stops: true), 1, 11);
    }

    [Fact]
    public void WhatTheViewCannotHonour_IsRefused()
    {
        var two = new TCN<double>(
            new NeuralNetworkArchitecture<double>(InputType.TwoDimensional, NeuralNetworkTaskType.Regression,
                inputHeight: Lookback, inputWidth: 2, outputSize: Horizon * 2),
            Settings(), Optimizer(1));
        Assert.Throws<NotSupportedException>(() => two.AsTimeSeriesModel());
        foreach (var options in new[]
        {
            new TimeSeriesRegressionOptions<double> { LagOrder = 4 },
            new TimeSeriesRegressionOptions<double> { LossFunction = new MeanAbsoluteErrorLoss<double>() },
            new TimeSeriesRegressionOptions<double> { IncludeTrend = false },
            new TimeSeriesRegressionOptions<double> { NumFeatures = 2 },
            new TimeSeriesRegressionOptions<double> { AutocorrelationCorrection = false },
            new TimeSeriesRegressionOptions<double> { ModelType = TimeSeriesModelType.SARIMA },
            new TimeSeriesRegressionOptions<double> { UseIntercept = false },
        })
            Assert.Throws<ArgumentException>(() => Network().AsTimeSeriesModel(options));
        var (times, series) = Data();
        Assert.Throws<ArgumentException>(() => Network().AsTimeSeriesModel()
            .Train(times.GetSubMatrix(0, 0, 5, 1), series.GetSubVector(0, 5)));
    }
}
