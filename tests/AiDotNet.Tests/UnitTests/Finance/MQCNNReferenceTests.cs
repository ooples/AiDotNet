using System;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.Data.Loaders;
using AiDotNet.Enums;
using AiDotNet.Finance.Forecasting.Neural;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Finance;

/// <summary>
/// MQCNN against the network, loss and training step of GluonTS 0.14.4, written out in PyTorch
/// (tools/reference-data/mqcnn_reference.py).
/// </summary>
public class MQCNNReferenceTests
{
    private static readonly ForecasterReferenceFixture Fixture = new("mqcnn_reference.json");

    private static int Horizon => Fixture.Size("horizon");

    private static double[] Quantiles => Fixture.Values("quantiles");

    private static Tensor<double> Window() =>
        Fixture.Tensor("window", Fixture.Size("batch"), Fixture.Size("steps"), Fixture.Size("features"));

    private static Tensor<double> Target() => Fixture.Tensor("target", Fixture.Size("batch"), Horizon);

    private static MQCNN<double> Model(Action<MQCNNOptions<double>>? change = null)
    {
        var options = new MQCNNOptions<double>
        {
            LookbackWindow = Fixture.Size("steps"), ForecastHorizon = Horizon, Quantiles = Quantiles,
            EncoderChannels = Fixture.Size("encoder_channels"), DecoderChannels = Fixture.Size("decoder_channels"),
            KernelSize = Fixture.Size("kernel"), NumEncoderLayers = Fixture.Size("encoder_layers"),
            NumDecoderLayers = Fixture.Size("decoder_layers"), DropoutRate = 0, LearningRate = Fixture.Setting("learning_rate"), Seed = 1,
        };
        change?.Invoke(options);
        return new MQCNN<double>(
            ForecasterReferenceFixture.Architecture(Fixture.Size("features"), Horizon * options.Quantiles.Length), options);
    }

    private static MQCNN<double> Reference()
    {
        var model = Model();
        Fixture.Install(model);
        return model;
    }

    [Fact]
    [Trait("category", "unit")]
    public void QuantilesMatchTheReleasedCode()
    {
        using var model = Reference();
        var forecast = model.Predict(Window());
        Assert.Equal(new[] { Fixture.Size("batch"), Horizon * Quantiles.Length }, forecast.Shape.ToArray());
        ForecasterReferenceFixture.AssertClose(Fixture.Values("output"), forecast.ToArray(), 1e-12);
    }

    [Fact]
    [Trait("category", "unit")]
    public void LossAndGradientsMatchTheReleasedCode()
    {
        using var model = Reference();
        double loss = 0;
        double[] gradients = ForecasterReferenceFixture.Gradients(model, () =>
        {
            var value = model.TrainingLoss(Window(), Target());
            loss = value.GetFlat(0);
            return value;
        });
        ForecasterReferenceFixture.AssertClose(new[] { Fixture.Values("losses")[0] }, new[] { loss }, 1e-12);
        ForecasterReferenceFixture.AssertClose(Fixture.Values("gradients"), gradients, 1e-10);
    }

    [Fact]
    [Trait("category", "unit")]
    public void TrainingStepsMatchTheReleasedCode()
    {
        using var model = Reference();
        Fixture.AssertTrainingSteps(model, Window(), Target());
    }

    [Fact]
    [Trait("category", "unit")]
    public void ATargetMayRepeatTheValueForEveryQuantileButMustFitTheBatch()
    {
        using var model = Reference();
        var target = Target().ToArray();
        var repeated = new Tensor<double>(new[] { Fixture.Size("batch"), Horizon * Quantiles.Length },
            new Vector<double>(target.SelectMany(value => Enumerable.Repeat(value, Quantiles.Length)).ToArray()));
        model.Train(Window(), repeated);
        ForecasterReferenceFixture.AssertClose(new[] { Fixture.Values("losses")[0] }, new[] { model.GetLastLoss() }, 1e-12);
        Assert.Throws<ArgumentException>(() => model.TrainingLoss(Window(), new Tensor<double>(new[] { 1, Horizon })));
    }

    [Fact]
    [Trait("category", "unit")]
    public void SavingAndCloningKeepTheForecast()
    {
        using var model = Reference();
        model.Train(Window(), Target());
        using var empty = Model();
        ForecasterReferenceFixture.AssertSavesAndClones(model, empty, Window());
    }

    [Fact]
    [Trait("category", "unit")]
    public void ForecastReturnsTheRequestedQuantiles()
    {
        using var model = Reference();
        double[] all = model.Forecast(Window()).ToArray();
        int levels = Quantiles.Length;
        double[] outer = model.Forecast(Window(), new[] { Quantiles[levels - 1], Quantiles[0] }).ToArray();
        Assert.Equal(Enumerable.Range(0, all.Length / levels).SelectMany(row => new[] { all[row * levels + levels - 1], all[row * levels] }), outer);
        Assert.Throws<ArgumentException>(() => model.Forecast(Window(), new[] { 0.123 }));
    }

    [Fact]
    [Trait("category", "unit")]
    public void EveryRowOfABatchRollsForwardAsItDoesAlone()
    {
        using var model = Reference();
        var window = Window();
        int steps = Fixture.Size("steps"), features = Fixture.Size("features"), wanted = 2 * Horizon + 1;
        double[] values = window.ToArray(), together = model.AutoregressiveForecast(window, wanted).ToArray();
        for (int row = 0; row < Fixture.Size("batch"); row++)
        {
            var one = new Tensor<double>(new[] { 1, steps, features },
                new Vector<double>(values.Skip(row * steps * features).Take(steps * features).ToArray()));
            double[] alone = model.AutoregressiveForecast(one, wanted).ToArray();
            Assert.Equal(wanted * Quantiles.Length, alone.Length);
            ForecasterReferenceFixture.AssertClose(alone, together.Skip(row * alone.Length).Take(alone.Length).ToArray(), 1e-12);
        }
    }

    [Fact]
    [Trait("category", "unit")]
    public void OptionsWithoutAMeaningAreRefused()
    {
        Assert.Throws<ArgumentException>(() => Model(options => options.Quantiles = new[] { 0.9, 0.1 }));
        Assert.Throws<ArgumentException>(() => Model(options => options.Quantiles = new[] { 0.5, double.NaN }));
        Assert.Throws<ArgumentException>(() => Model(options => options.KernelSize = 0));
        Assert.Throws<ArgumentException>(() => Model(options => options.LearningRate = 0));
        Assert.Throws<ArgumentException>(() => Model(options => options.BatchSize = 0));
        Assert.Throws<ArgumentException>(() => Model(options => options.Epochs = 0));
    }

    [Fact]
    [Trait("category", "unit")]
    public void AnOlderNetworkGivenAsLayersKeepsRunning()
    {
        // The network this class built before it followed GluonTS: projection, convolutions, context, decoder, output.
        // The convolutions take their input size from the first input: layers given by the caller are checked without the steps axis.
        var architecture = ForecasterReferenceFixture.Architecture(1, 6);
        architecture.Layers.AddRange(new ILayer<double>[]
        {
            new DenseLayer<double>(4), new Conv1DLayer<double>(outputChannels: 4, kernelSize: 3, padding: 0), new Conv1DLayer<double>(outputChannels: 4, kernelSize: 3, dilation: 2, padding: 0),
            new DenseLayer<double>(5), new DenseLayer<double>(5), new DenseLayer<double>(6),
        });
        MQCNNOptions<double> Options() => new()
        {
            LookbackWindow = 8, ForecastHorizon = 2, NumEncoderLayers = 2, NumDecoderLayers = 1, DropoutRate = 0, Seed = 2,
        };
        using var model = new MQCNN<double>(architecture, Options());
        var window = new Tensor<double>(new[] { 3, 8, 1 },
            new Vector<double>(Enumerable.Range(0, 24).Select(i => Math.Sin(0.7 * i)).ToArray()));
        double[] forecast = model.Predict(window).ToArray();
        Assert.Equal(18, forecast.Length);

        // The file replaces the layers of a model that was built with the current network.
        using var loaded = new MQCNN<double>(ForecasterReferenceFixture.Architecture(1, 6), Options());
        loaded.Deserialize(model.Serialize());
        Assert.Equal(forecast, loaded.Predict(window).ToArray());
    }

    [Theory(Timeout = 120000)]
    [InlineData(false)]
    [InlineData(true)]
    public async Task TheBuilderTrainsBatchesOfWindows(bool trailingChannel)
    {
        // A batch of windows used to be refused: the loss accepted the horizon * quantiles values of one window only.
        const int windows = 40, steps = 16, horizon = 4;
        var x = new Tensor<float>(new[] { windows, steps, 1 },
            new Vector<float>(Enumerable.Range(0, windows * steps).Select(i => (float)Math.Sin(0.4 * (i / steps + i % steps))).ToArray()));
        var y = new Tensor<float>(trailingChannel ? new[] { windows, horizon, 1 } : new[] { windows, horizon },
            new Vector<float>(Enumerable.Range(0, windows * horizon).Select(i => (float)Math.Sin(0.4 * (i / horizon + steps + i % horizon))).ToArray()));
        var model = new MQCNN<float>(
            new NeuralNetworkArchitecture<float>(InputType.OneDimensional, NeuralNetworkTaskType.TimeSeriesForecasting, inputSize: 1, outputSize: 3 * horizon),
            new MQCNNOptions<float>
            {
                LookbackWindow = steps, ForecastHorizon = horizon, EncoderChannels = 8, DecoderChannels = 6, Epochs = 3, BatchSize = 8, Seed = 5,
            });
        float[] before = model.GetParameters().ToArray();

        var result = await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(model)
            .ConfigureDataLoader(new InMemoryDataLoader<float, Tensor<float>, Tensor<float>>(x, y))
            .BuildAsync();

        var trained = Assert.IsType<MQCNN<float>>(result.Model);
        Assert.NotEqual(before, trained.GetParameters().ToArray());
        float[] forecast = result.Predict(x).ToArray();
        Assert.Equal(windows * horizon * 3, forecast.Length);
        for (int i = 0; i < forecast.Length; i++)
        {
            Assert.False(float.IsNaN(forecast[i]) || float.IsInfinity(forecast[i]));
            if (i % 3 > 0) Assert.True(forecast[i] >= forecast[i - 1], "The quantiles cross.");
        }
    }
}
