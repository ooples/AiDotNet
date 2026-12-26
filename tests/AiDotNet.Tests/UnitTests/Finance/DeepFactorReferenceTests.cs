using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using System.Threading.Tasks;
using AiDotNet.Data.Loaders;
using AiDotNet.Enums;
using AiDotNet.Finance.Forecasting.Neural;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Models.Inputs;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Onnx;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Finance;

/// <summary>
/// DeepFactor against the DF-RNN network and training step of its released code, written out in PyTorch
/// (tools/reference-data/deepfactor_reference.py).
/// </summary>
public class DeepFactorReferenceTests
{
    // Phi^-1(0.975), scipy.stats.norm.ppf.
    private const double Z975 = 1.959963984540054;

    private static readonly Lazy<JsonElement> Fixture = new(() =>
    {
        const string name = "deepfactor_reference.json";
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

    private static double[] Values(string name) =>
        Fixture.Value.GetProperty(name).EnumerateArray().Select(v => v.GetDouble()).ToArray();

    private static double Setting(string name) => Fixture.Value.GetProperty("config").GetProperty(name).GetDouble();

    private static int Batch => (int)Setting("batch");
    private static int Steps => (int)Setting("steps");
    private static int Horizon => (int)Setting("horizon");

    // The features and, as the last one, the index of the series.
    private static Tensor<double> Window() =>
        new(new[] { Batch, Steps, (int)Setting("features") + 1 }, new Vector<double>(Values("window")));

    private static Tensor<double> Target() => new(new[] { Batch, Steps }, new Vector<double>(Values("target")));

    private static DeepFactorOptions<double> Options(int horizon) => Options<double>(horizon);

    private static DeepFactorOptions<T> Options<T>(int horizon) => new()
    {
        LookbackWindow = Steps,
        ForecastHorizon = horizon,
        NumSeries = (int)Setting("series"),
        SeriesEmbeddingDimension = (int)Setting("embedding"),
        NumFactors = (int)Setting("factors"),
        FactorHiddenDimension = (int)Setting("factor_hidden"),
        LocalHiddenDimension = (int)Setting("local_hidden"),
        LearningRate = Setting("learning_rate"),
        WeightDecay = Setting("weight_decay"),
        MaxGradientValue = Setting("clip_value"),
        Seed = 1,
    };

    private static NeuralNetworkArchitecture<double> Architecture(int features, int horizon) =>
        new(InputType.OneDimensional, NeuralNetworkTaskType.TimeSeriesForecasting, inputSize: features, outputSize: horizon);

    // The generic single window has no series ID or dataset to batch. Use the paper fixture's
    // two windows with real covariates and a constant, valid series index in each last column.
    internal static void AssertDatasetOption<T>(Type fixtureType, string option)
    {
        static Tensor<T> ConvertFixture(Tensor<double> source) =>
            new(source.Shape.ToArray(), new Vector<T>(ConversionsHelper.FromDoubles<T>(source.ToArray())));

        static DeepFactor<T> Create()
        {
            var options = Options<T>(Horizon);
            options.NumFeatures = Window().Shape[2];
            options.Epochs = 2;
            options.BatchSize = 1;
            var architecture = new NeuralNetworkArchitecture<T>(InputType.OneDimensional,
                NeuralNetworkTaskType.TimeSeriesForecasting, inputSize: Steps, outputSize: Horizon);
            var model = new DeepFactor<T>(architecture, options);
            // The control and perturbed models must both construct Adam from their own options.
            OptionSensitivityFixtureSetup.UseConstructorDefaults(model);
            return model;
        }

        static void Fit(DeepFactor<T> model)
        {
            var setup = (IOwnTrainingSetup<T>)model;
            Assert.True(setup.DeclaresTrainingOptimizer);
            var optimizer = Assert.IsType<AiDotNet.Optimizers.AdamOptimizer<T, Tensor<T>, Tensor<T>>>(setup.ResolveTrainingOptimizer());
            var adam = Assert.IsType<AdamOptimizerOptions<T, Tensor<T>, Tensor<T>>>(optimizer.GetOptions());
            adam.UseTrainingLossAsFitness = true;
            optimizer.Optimize(new OptimizationInputData<T, Tensor<T>, Tensor<T>>
            {
                XTrain = ConvertFixture(Window()), YTrain = ConvertFixture(Target()),
                XValidation = ConvertFixture(Window()), YValidation = ConvertFixture(Target()),
                XTest = ConvertFixture(Window()), YTest = ConvertFixture(Target()),
            });
            var options = Assert.IsType<DeepFactorOptions<T>>(model.GetOptions());
            int batches = (Batch + options.BatchSize - 1) / options.BatchSize;
            Assert.Equal(options.Epochs * batches, optimizer.CurrentStep);
        }

        var probe = new OptionSensitivityProbe<DeepFactor<T>>(Create,
            model => OptionSensitivityHarness.Fingerprint(ConversionsHelper.ToDoubles<T>(model.GetParameters().ToArray())
                .Concat(ConversionsHelper.ToDoubles<T>(model.Predict(ConvertFixture(Window())).ToArray()))),
            Fit, parameterCount: model => model.ParameterCount, controlGroup: "deepfactor-dataset");
        OptionSensitivityHarness.AssertChangesObservableBehaviour(fixtureType, option, probe);
    }

    [Fact]
    public void ConfiguredFeatureCount_SurvivesCopyAndMustAgreeWithArchitecture()
    {
        var options = Options(Horizon);
        options.NumFeatures = Window().Shape[2];
        using var model = new DeepFactor<double>(Architecture(Steps, Horizon), options);
        Assert.Equal(options.NumFeatures, model.NumFeatures);
        Assert.Equal(options.NumFeatures, Assert.IsType<DeepFactorOptions<double>>(model.GetOptions()).NumFeatures);
        Assert.Throws<ArgumentException>(() => new DeepFactor<double>(Architecture(1, Horizon), options));
        options.NumFeatures = 0;
        Assert.Throws<ArgumentException>(() => new DeepFactor<double>(Architecture(Steps, Horizon), options));
    }

    [Theory]
    [InlineData(false, 8)]
    [InlineData(false, 10)]
    [InlineData(true, 8)]
    [InlineData(true, 10)]
    public void OnnxForecastUsesTheGraphsWindowAndJoinsOnTheStepAxis(bool trailingChannel, int steps)
    {
        // This graph predicts the first feature of the first four steps. Sliding the window
        // exposes the next four, then the predictions wrap around to the first four again.
        var graph = new OnnxGraphBuilder(new OnnxExportOptions { OpsetVersion = 17 });
        graph.AddFloatInput("window", new[] { 2, 8, 3 });
        string starts = graph.AddInt64Initializer("starts", new long[] { 0, 0, 0 }, new[] { 3 });
        string ends = graph.AddInt64Initializer("ends", new long[] { 2, 4, 1 }, new[] { 3 });
        graph.AddOp("Slice", new[] { "window", starts, ends }, new[] { "chunk" });
        if (trailingChannel)
            graph.AddFloatOutput("chunk", new[] { 2, 4, 1 });
        else
        {
            string axes = graph.AddInt64Initializer("axes", new long[] { 2 }, new[] { 1 });
            graph.AddOp("Squeeze", new[] { "chunk", axes }, new[] { "forecast" });
            graph.AddFloatOutput("forecast", new[] { 2, 4 });
        }

        string path = Path.Combine(Path.GetTempPath(), $"deepfactor-{Guid.NewGuid():N}.onnx");
        try
        {
            using (var stream = File.Create(path)) graph.WriteTo(stream);
            var options = new DeepFactorOptions<double> { LookbackWindow = 8, NumFeatures = 3, ForecastHorizon = 4 };
            var window = new Tensor<double>(new[] { 2, 8, 3 }, new Vector<double>(
                Enumerable.Range(0, 48).Select(i => (double)i).ToArray()));
            // A placeholder can open the ONNX graph. FinancialModelBase still checks sizes on first use.
            using (var placeholder = new DeepFactor<double>(Architecture(1, 4), path, options))
                Assert.Throws<ArgumentException>(() => placeholder.Forecast(window));

            using var model = new DeepFactor<double>(Architecture(3, 4), path, options);
            var forecast = model.AutoregressiveForecast(window, steps);
            Assert.Equal(trailingChannel ? new[] { 2, steps, 1 } : new[] { 2, steps }, forecast.Shape.ToArray());
            var expected = Enumerable.Range(0, 2).SelectMany(b =>
                Enumerable.Range(0, steps).Select(i => (double)(b * 24 + i % 8 * 3)));
            Assert.Equal(expected.ToArray(), forecast.ToArray());
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Theory]
    [InlineData(0.0)]
    [InlineData(-40.0)]
    [InlineData(-1000.0)]
    public void ZeroMinimumNoiseScaleKeepsFiniteLikelihoodGradientsAndDistinctQuantiles(double bias)
    {
        Check<float>();
        Check<double>();

        void Check<T>()
        {
            var options = new DeepFactorOptions<T>
            {
                LookbackWindow = 4, ForecastHorizon = 2, NumFactors = 2, FactorHiddenDimension = 4,
                LocalHiddenDimension = 4, MinimumNoiseScale = 0, Seed = 1,
            };
            using var model = new DeepFactor<T>(new NeuralNetworkArchitecture<T>(
                InputType.OneDimensional, NeuralNetworkTaskType.TimeSeriesForecasting, inputSize: 1, outputSize: 2), options);
            // Zero the mean and every feature coefficient. The final scalar is the local output bias.
            var parameters = new double[model.GetParameters().Length];
            parameters[parameters.Length - 1] = bias;
            model.SetParameters(new Vector<T>(ConversionsHelper.FromDoubles<T>(parameters)));
            var input = new Tensor<T>(new[] { 1, 4, 1 });
            var target = new Tensor<T>(new[] { 1, 2 }, new Vector<T>(ConversionsHelper.FromDoubles<T>(new[] { 1.0, 1.0 })));
            var bounds = ConversionsHelper.ToDoubles<T>(model.Forecast(input, new[] { 0.025, 0.975 }).ToArray());
            Assert.All(bounds, value => Assert.True(!double.IsNaN(value) && !double.IsInfinity(value)));
            Assert.True(bounds[0] < 0 && bounds[1] > 0);
            // Inspect the gradient before any optimizer clipping or sanitization. At a regular
            // logit the noise bias must still learn. At the floor its derivative is zero.
            var sources = model.CollectModelTrainableTensors();
            using var tape = new GradientTape<T>();
            var loss = model.TrainingLoss(input, target);
            double lossValue = Convert.ToDouble(loss.GetFlat(0));
            Assert.True(!double.IsNaN(lossValue) && !double.IsInfinity(lossValue));
            var gradients = tape.ComputeGradients(loss, sources: sources);
            foreach (var gradient in gradients.Values)
                Assert.All(ConversionsHelper.ToDoubles<T>(gradient.ToArray()), value => Assert.True(!double.IsNaN(value) && !double.IsInfinity(value)));
            var noiseBias = gradients[sources[sources.Count - 1]];
            Assert.Equal(1, noiseBias.Length);
            double derivative = Convert.ToDouble(noiseBias.GetFlat(0));
            if (bias == 0)
                Assert.True(derivative < 0);
            else
                Assert.Equal(0.0, derivative);
        }
    }

    /// <summary>The reference model with the reference's initial weights.</summary>
    private static DeepFactor<double> Model(int horizon, Action<DeepFactorOptions<double>>? change = null)
    {
        var options = Options(horizon);
        change?.Invoke(options);
        var model = new DeepFactor<double>(Architecture((int)Setting("features") + 1, horizon), options);
        double[] weights = Values("parameters");
        Assert.Equal(weights.Length, model.GetParameters().Length);
        model.SetParameters(new Vector<double>(weights));
        return model;
    }

    private static void AssertClose(double[] expected, double[] actual, double tolerance)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
            Assert.True(Math.Abs(expected[i] - actual[i]) <= tolerance * Math.Max(1.0, Math.Abs(expected[i])), $"{i}: {expected[i]} vs {actual[i]}");
    }

    private static double[] LastSteps(double[] values, int horizon) =>
        values.Where((_, i) => i % Steps >= Steps - horizon).ToArray();

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    [Trait("category", "unit")]
    public void MeanAndNoiseScaleMatchTheReleasedCode(bool everyStep)
    {
        int horizon = everyStep ? Steps : Horizon;
        var model = Model(horizon);

        var mean = model.Forecast(Window());
        double[] upper = model.Forecast(Window(), new[] { 0.975 }).ToArray();

        Assert.Equal(new[] { Batch, horizon }, mean.Shape.ToArray());
        AssertClose(LastSteps(Values("mean"), horizon), mean.ToArray(), 1e-12);
        double[] scale = upper.Zip(mean.ToArray(), (u, m) => (u - m) / Z975).ToArray();
        // The inverse normal CDF is an approximation, so the scale read back from a quantile is less exact.
        AssertClose(LastSteps(Values("sigma"), horizon), scale, 1e-8);
    }

    [Fact]
    [Trait("category", "unit")]
    public void TheExponentialFixedEffectMatchesTheReleasedCode()
    {
        var model = Model(Steps, options => options.ExponentialFixedEffect = true);
        AssertClose(Values("exponential_mean"), model.Forecast(Window()).ToArray(), 1e-12);
    }

    [Fact]
    [Trait("category", "unit")]
    public void TheMinimumNoiseScaleIsAddedToTheScale()
    {
        const double floor = 0.25;
        var window = Window();
        double[] without = Model(Horizon).Forecast(window, new[] { 0.975 }).ToArray();
        double[] with = Model(Horizon, options => options.MinimumNoiseScale = floor).Forecast(window, new[] { 0.975 }).ToArray();
        AssertClose(without.Select(value => value + (Z975 * floor)).ToArray(), with, 1e-8);
    }

    [Fact]
    [Trait("category", "unit")]
    public void TrainingStepsMatchTheReleasedCode()
    {
        // Weight decay, clipping by value, then Adam: the losses before each step and every weight after the last one.
        var model = Model(Horizon);
        double[] losses = Values("losses");
        foreach (double expected in losses)
        {
            model.Train(Window(), Target());
            Assert.Equal(expected, model.GetLastLoss(), 10);
        }

        AssertClose(Values("trained_parameters"), model.GetParameters().ToArray(), 1e-9);
    }

    [Fact]
    [Trait("category", "unit")]
    public void ATargetOfOnlyTheForecastStepsIsScoredOnThoseSteps()
    {
        var target = new Tensor<double>(new[] { Batch, Horizon }, new Vector<double>(LastSteps(Values("target"), Horizon)));
        var model = Model(Horizon);

        model.Train(Window(), target);

        Assert.Equal(Fixture.Value.GetProperty("horizon_loss").GetDouble(), model.GetLastLoss(), 10);
        Assert.Throws<ArgumentException>(() => model.Train(Window(), new Tensor<double>(new[] { Batch, Horizon - 1 })));
    }

    [Fact]
    [Trait("category", "unit")]
    public void SavingKeepsTheForecastAndTheSettings()
    {
        var model = Model(Horizon);
        model.Train(Window(), Target());
        double[] expected = model.Forecast(Window(), new[] { 0.1, 0.9 }).ToArray();

        var loaded = new DeepFactor<double>(Architecture((int)Setting("features") + 1, Horizon), Options(Horizon));
        loaded.Deserialize(model.Serialize());

        Assert.Equal(expected, loaded.Forecast(Window(), new[] { 0.1, 0.9 }).ToArray());
        Assert.Equal(expected, ((DeepFactor<double>)model.Clone()).Forecast(Window(), new[] { 0.1, 0.9 }).ToArray());
    }

    [Theory]
    [InlineData(RecurrentCellType.Lstm, 1, 1, 0.0)]
    [InlineData(RecurrentCellType.Gru, 2, 1, 0.0)]
    [InlineData(RecurrentCellType.Gru, 1, 2, 0.1)]
    [Trait("category", "unit")]
    public void EveryNetworkOptionBuildsATrainableModel(RecurrentCellType cell, int factorLayers, int localLayers, double dropout)
    {
        var options = Options(Horizon);
        options.CellType = cell;
        options.NumFactorLayers = factorLayers;
        options.NumLocalLayers = localLayers;
        options.DropoutRate = dropout;
        // A penalty alone can move weights even when recurrent backpropagation returns zero.
        options.WeightDecay = 0;
        using var model = new DeepFactor<double>(Architecture((int)Setting("features") + 1, Horizon), options);
        var before = model.Layers.Select(layer => layer.GetParameters().ToArray()).ToArray();

        model.Train(Window(), Target());

        Assert.Equal(before.Length, model.Layers.Count);
        int trainedLayers = 0;
        for (int i = 0; i < before.Length; i++)
        {
            var after = model.Layers[i].GetParameters().ToArray();
            Assert.Equal(before[i].Length, after.Length);
            if (after.Length == 0) continue;
            Assert.All(after, value => Assert.True(!double.IsNaN(value) && !double.IsInfinity(value)));
            // An unused series receives no embedding gradient. Each trainable layer must still learn.
            Assert.True(before[i].Where((value, j) => value != after[j]).Any(),
                $"Layer {i} ({model.Layers[i].GetType().Name}) did not learn.");
            trainedLayers++;
        }
        Assert.Equal(4 + factorLayers + localLayers, trainedLayers);
    }

    [Fact]
    [Trait("category", "unit")]
    public void LayersFromTheHelperCanBePassedAsCustomLayers()
    {
        var architecture = Architecture((int)Setting("features") + 1, Horizon);
        architecture.Layers.AddRange(LayerHelper<double>.CreateDefaultDeepFactorLayers(
            (int)Setting("series"), (int)Setting("embedding"), (int)Setting("factors"), (int)Setting("factor_hidden"), (int)Setting("local_hidden")));
        var model = new DeepFactor<double>(architecture, Options(Horizon));
        model.Forecast(Window());
        model.SetParameters(new Vector<double>(Values("parameters")));
        AssertClose(LastSteps(Values("mean"), Horizon), model.Forecast(Window()).ToArray(), 1e-12);
    }

    [Fact]
    [Trait("category", "unit")]
    public void ModelSettingsAreIndependentOfTheCallersOptions()
    {
        var options = Options(Horizon);
        options.UseEarlyStopping = true;
        options.MaxGradientValue = 0;
        using var model = new DeepFactor<double>(Architecture((int)Setting("features") + 1, Horizon), options);
        options.Seed = 99;
        options.UseEarlyStopping = false;
        options.CellType = RecurrentCellType.Gru;
        options.NumSeries = 1;
        var captured = Assert.IsType<DeepFactorOptions<double>>(model.GetOptions());
        Assert.Equal(1, captured.Seed);
        Assert.True(captured.UseEarlyStopping);
        Assert.Equal(RecurrentCellType.Lstm, captured.CellType);
        Assert.Equal((int)Setting("series"), captured.NumSeries);
        model.Train(Window(), Target());
        double loss = model.GetLastLoss();
        Assert.False(double.IsNaN(loss) || double.IsInfinity(loss));
    }

    [Theory]
    [InlineData(0.0, 1.0)]
    [InlineData(double.NaN, 1.0)]
    [InlineData(double.PositiveInfinity, 1.0)]
    [InlineData(0.01, double.PositiveInfinity)]
    [InlineData(0.01, -1.0)]
    public void InvalidOptimizerSettingsFailBeforeTraining(double rate, double clip)
    {
        var options = Options(Horizon);
        options.LearningRate = rate;
        options.MaxGradientValue = clip;
        Assert.Throws<ArgumentException>(() =>
            new DeepFactor<double>(Architecture((int)Setting("features") + 1, Horizon), options));
    }

    [Fact]
    [Trait("category", "unit")]
    public void SeveralSeriesNeedAnIndexFeature()
    {
        Assert.Throws<ArgumentException>(() => new DeepFactor<double>(Architecture(1, 4), new DeepFactorOptions<double> { ForecastHorizon = 4, NumSeries = 2 }));
        Assert.Throws<ArgumentException>(() => new DeepFactor<double>(Architecture(1, 9), new DeepFactorOptions<double> { LookbackWindow = 8, ForecastHorizon = 9 }));
    }

    [Theory]
    [InlineData(1)]
    [InlineData(512)]
    [Trait("category", "unit")]
    public void EveryStepOnOneWindowLowersTheLoss_AlsoWithManyFeatures(int features)
    {
        // At the former default rate of 5e-3, one Adam step on 512 features moved the activations so far that the loss
        // rose, from 0.71 to 2.94 for one of four seeds. At the released code's 1e-3 it falls at every step.
        for (int seed = 1; seed <= 3; seed++)
        {
            var model = new DeepFactor<double>(Architecture(features, 24), new DeepFactorOptions<double> { Seed = seed });
            var random = new Random(seed);
            var window = new Tensor<double>(new[] { 1, 168, features },
                new Vector<double>(Enumerable.Range(0, 168 * features).Select(_ => random.NextDouble()).ToArray()));
            var target = new Tensor<double>(new[] { 1, 24 },
                new Vector<double>(Enumerable.Range(0, 24).Select(_ => random.NextDouble()).ToArray()));
            double previous = double.PositiveInfinity;
            for (int step = 0; step < 6; step++)
            {
                model.Train(window, target);
                double loss = model.GetLastLoss();
                Assert.True(loss < previous, $"{features} feature(s), seed {seed}, step {step}: {previous} -> {loss}.");
                previous = loss;
            }
        }
    }

    [Fact]
    public void PredictAcceptsContinuousFeaturesAlongsideTheSeriesIndex()
    {
        using var model = Model(Horizon);
        var window = Window();
        Assert.Equal(LayerInputDomain.Continuous, model.GetInputDomain(window.Shape.ToArray()));
        AssertClose(LastSteps(Values("mean"), Horizon), model.Predict(window).ToArray(), 1e-12);
    }

    [Fact(Timeout = 120000)]
    public async Task TheBuilderTrainsSavesAndLoadsIt()
    {
        const int windows = 12, steps = 8, horizon = 4;
        var x = new Tensor<double>(new[] { windows, steps, 1 });
        var y = new Tensor<double>(new[] { windows, horizon });
        for (int i = 0; i < windows; i++)
        {
            for (int t = 0; t < steps; t++) x[i, t, 0] = Math.Sin(0.5 * (i + t));
            for (int t = 0; t < horizon; t++) y[i, t] = 2.0 + Math.Sin(0.5 * (i + steps - horizon + t));
        }

        var model = new DeepFactor<double>(Architecture(1, horizon), new DeepFactorOptions<double>
        {
            LookbackWindow = steps, ForecastHorizon = horizon, NumFactors = 2, FactorHiddenDimension = 6, Epochs = 2, BatchSize = 4, Seed = 5,
        });
        double[] before = model.GetParameters().ToArray();

        var result = await new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureModel(model)
            .ConfigureDataLoader(new InMemoryDataLoader<double, Tensor<double>, Tensor<double>>(x, y))
            .BuildAsync();

        var trained = Assert.IsType<DeepFactor<double>>(result.Model);
        Assert.NotEqual(before, trained.GetParameters().ToArray());
        double[] forecast = result.Predict(x).ToArray();
        Assert.Equal(windows * horizon, forecast.Length);
        Assert.All(forecast, value => Assert.True(!double.IsNaN(value) && !double.IsInfinity(value)));

        var loaded = new DeepFactor<double>(Architecture(1, horizon), new DeepFactorOptions<double>
        {
            LookbackWindow = steps, ForecastHorizon = horizon, NumFactors = 2, FactorHiddenDimension = 6,
        });
        loaded.Deserialize(trained.Serialize());
        Assert.Equal(trained.Predict(x).ToArray(), loaded.Predict(x).ToArray());
    }

    [Fact(Timeout = 120000)]
    public async Task TheBuilderUsesTheEpochsAndTheBatchSizeOfTheOptions()
    {
        // Use enough windows that, after the chronological split and horizon embargo (4 steps),
        // the training split still has more than 4 rows so BatchSize = 4 and BatchSize = 2 differ.
        const int windows = 24;
        var x = new Tensor<double>(new[] { windows, 8, 1 },
            new Vector<double>(Enumerable.Range(0, windows * 8).Select(i => Math.Sin(0.5 * i)).ToArray()));
        var y = new Tensor<double>(new[] { windows, 4 },
            new Vector<double>(Enumerable.Range(0, windows * 4).Select(i => 2.0 + Math.Cos(0.5 * i)).ToArray()));

        async Task<(double[] Parameters, List<double> Losses, int? Returned)> Train(int epochs, int batchSize)
        {
            var losses = new List<double>();
            var result = await new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
                .ConfigureTrainingCallback(progress => { losses.Add(progress.Loss); return true; })
                .ConfigureModel(new DeepFactor<double>(Architecture(1, 4), new DeepFactorOptions<double>
                {
                    LookbackWindow = 8, ForecastHorizon = 4, NumFactors = 2, FactorHiddenDimension = 6, Epochs = epochs, BatchSize = batchSize, Seed = 5,
                }))
                .ConfigureDataLoader(new InMemoryDataLoader<double, Tensor<double>, Tensor<double>>(x, y))
                .BuildAsync();
            return (Assert.IsType<DeepFactor<double>>(result.Model).GetParameters().ToArray(), losses, result.ReturnedEpoch);
        }

        var control = await Train(2, 4);
        var repeated = await Train(2, 4);
        Assert.Equal(control.Parameters, repeated.Parameters);
        Assert.Equal(control.Losses, repeated.Losses);

        var oneEpoch = await Train(1, 4);
        // The chosen epochs are trained once more, on all rows.
        Assert.Equal(2 + control.Returned, control.Losses.Count);
        Assert.Equal(2, oneEpoch.Losses.Count);
        Assert.Equal(control.Losses[0], oneEpoch.Losses[0]);
        Assert.Equal(1, oneEpoch.Returned);

        // The builder returns the epoch with the best validation score, so two epochs end in the parameters of one
        // exactly when the first was the better one.
        Assert.InRange(control.Returned ?? 0, 1, 2);
        Assert.Equal(control.Returned == 1, control.Parameters.SequenceEqual(oneEpoch.Parameters));

        var smallBatches = await Train(2, 2);
        Assert.Equal(2 + smallBatches.Returned, smallBatches.Losses.Count);
        Assert.NotEqual(control.Losses[0], smallBatches.Losses[0]);
        Assert.NotEqual(control.Parameters, smallBatches.Parameters);
    }
}
