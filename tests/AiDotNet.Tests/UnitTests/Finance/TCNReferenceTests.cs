using System;
using System.Linq;
using AiDotNet.Finance.Forecasting.Neural;
using AiDotNet.Initialization;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Serialization;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Finance;

/// <summary>
/// TCN against the network and training step of its authors (tools/reference-data/tcn_reference.py, which also runs their own
/// TemporalConvNet class).
/// </summary>
public class TCNReferenceTests
{
    private static readonly ForecasterReferenceFixture Fixture = new("tcn_reference.json");

    private static Tensor<double> Window() =>
        Fixture.Tensor("window", Fixture.Size("batch"), Fixture.Size("steps"), Fixture.Size("features"));

    private static Tensor<double> Target() => Fixture.Tensor("target", Fixture.Size("batch"), Fixture.Size("horizon"));

    private static TCN<double> Model(Action<TCNOptions<double>>? change = null)
    {
        var options = new TCNOptions<double>
        {
            LookbackWindow = Fixture.Size("steps"), ForecastHorizon = Fixture.Size("horizon"), NumChannels = Fixture.Size("channels"),
            KernelSize = Fixture.Size("kernel"), NumLayers = Fixture.Size("levels"), DropoutRate = 0,
            LearningRate = Fixture.Setting("learning_rate"), Seed = 1,
        };
        change?.Invoke(options);
        return new TCN<double>(ForecasterReferenceFixture.Architecture(Fixture.Size("features"), Fixture.Size("horizon")), options);
    }

    private static TCN<double> Reference()
    {
        var model = Model();
        Fixture.Install(model);
        return model;
    }

    [Fact]
    [Trait("category", "unit")]
    public void ForecastMatchesTheAuthorsCode()
    {
        using var model = Reference();
        var forecast = model.Predict(Window());
        Assert.Equal(new[] { Fixture.Size("batch"), Fixture.Size("horizon") }, forecast.Shape.ToArray());
        ForecasterReferenceFixture.AssertClose(Fixture.Values("output"), forecast.ToArray(), 1e-12);
    }

    [Fact]
    [Trait("category", "unit")]
    public void GradientsMatchTheAuthorsCode()
    {
        using var model = Reference();
        var loss = new AiDotNet.LossFunctions.MeanSquaredErrorLoss<double>();
        ForecasterReferenceFixture.AssertClose(Fixture.Values("gradients"),
            ForecasterReferenceFixture.Gradients(model, () => loss.ComputeTapeLoss(model.ForwardForTraining(Window()), Target())), 1e-10);
    }

    [Fact]
    [Trait("category", "unit")]
    public void TrainingStepsMatchTheAuthorsCode()
    {
        using var model = Reference();
        Fixture.AssertTrainingSteps(model, Window(), Target());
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

    // A saved layer names the strategy of its starting weights, which a load builds again with its own settings.
    [Fact]
    [Trait("category", "unit")]
    public void TheStartingWeightsOfASavedLayerAreBuiltAgain()
    {
        foreach (var strategy in new IInitializationStrategy<double>[]
        {
            new NormalTorchBiasInitializationStrategy<double>(0.03), new TruncatedNormalInitializationStrategy<double>(0.03, 0.5),
            new ConstantInitializationStrategy<double>(0.3), new TorchDefaultInitializationStrategy<double>(),
            new GlorotUniformInitializationStrategy<double>(), new HeInitializationStrategy<double>(),
            new LeCunInitializationStrategy<double>(), new NormalInitializationStrategy<double>(),
            new UniformInitializationStrategy<double>(), new OrthogonalInitializationStrategy<double>(),
            new NormalizedColumnsInitializationStrategy<double>(), new XavierTorchBiasInitializationStrategy<double>(),
            new OctaveBandpassInitializationStrategy<double>(), new EagerInitializationStrategy<double>(),
            new LazyInitializationStrategy<double>(), new ZeroInitializationStrategy<double>(),
        })
        {
            var saved = new System.Collections.Generic.Dictionary<string, object> { ["strategy"] = LayerStateBag.FormatType(strategy) };
            var loaded = new LayerStateBag(saved, "Conv1DLayer").Component<IInitializationStrategy<double>>("strategy");

            Assert.IsType(strategy.GetType(), loaded);
            foreach (var setting in strategy.GetType().GetProperties()) Assert.Equal(setting.GetValue(strategy), setting.GetValue(loaded));
        }
    }

    [Fact]
    [Trait("category", "unit")]
    public void OnlyAWiderFirstBlockHasAResidualConvolution()
    {
        int channels = Fixture.Size("channels"), features = Fixture.Size("features"), all = Fixture.Values("parameters").Length;
        using var plain = Model(options => options.UseResidualConnections = false);
        Assert.Equal(all - channels * (features + 1), plain.GetParameters().Length);
        using var equalWidth = Model(options => options.NumChannels = features);
        Assert.DoesNotContain(equalWidth.Layers, layer => layer is Conv1DLayer<double>);
        Assert.Equal(Fixture.Size("batch") * Fixture.Size("horizon"), equalWidth.Predict(Window()).Length);
    }

    [Fact]
    [Trait("category", "unit")]
    public void LayersWhoseChannelsDisagreeAreRefused()
    {
        int features = Fixture.Size("features"), horizon = Fixture.Size("horizon");
        var architecture = ForecasterReferenceFixture.Architecture(features, horizon);
        architecture.Layers.AddRange(new ILayer<double>[]
        {
            new DenseLayer<double>(5), new Conv1DLayer<double>(inputChannels: 4, outputChannels: 4, kernelSize: 3, padding: 0), new DenseLayer<double>(horizon),
        });
        Assert.Throws<ArgumentException>(() => new TCN<double>(architecture, new TCNOptions<double>
        {
            LookbackWindow = Fixture.Size("steps"), ForecastHorizon = horizon, NumChannels = 4, KernelSize = 3, NumLayers = 1,
        }));
    }

    [Fact]
    [Trait("category", "unit")]
    public void AnOlderNetworkGivenAsLayersKeepsRunning()
    {
        // The network this class built before: input projection, plain convolutions, output projection.
        int features = Fixture.Size("features"), horizon = Fixture.Size("horizon");
        var architecture = ForecasterReferenceFixture.Architecture(features, horizon);
        architecture.Layers.AddRange(new ILayer<double>[]
        {
            new DenseLayer<double>(4), new Conv1DLayer<double>(inputChannels: 4, outputChannels: 4, kernelSize: 3, padding: 0), new Conv1DLayer<double>(inputChannels: 4, outputChannels: 4, kernelSize: 3, padding: 0),
            new DenseLayer<double>(horizon),
        });
        TCNOptions<double> Options() => new()
        {
            LookbackWindow = Fixture.Size("steps"), ForecastHorizon = horizon, NumChannels = 4, KernelSize = 3, NumLayers = 1, DropoutRate = 0, Seed = 2,
        };
        using var model = new TCN<double>(architecture, Options());
        double[] forecast = model.Predict(Window()).ToArray();

        // The file replaces the layers of a model that was built with the current network.
        using var loaded = new TCN<double>(ForecasterReferenceFixture.Architecture(features, horizon), Options());
        loaded.Deserialize(model.Serialize());
        Assert.Equal(forecast, loaded.Predict(Window()).ToArray());
    }

    [Fact]
    [Trait("category", "unit")]
    public void AMultivariateWindowRollsForwardByWholeSteps()
    {
        // The window used to be shifted by single values, which mixed the features of a step.
        int batch = Fixture.Size("batch"), steps = Fixture.Size("steps"), features = Fixture.Size("features"), horizon = Fixture.Size("horizon");
        using var model = Reference();
        double[] window = Window().ToArray(), first = model.Predict(Window()).ToArray();
        var shifted = new double[window.Length];
        for (int b = 0; b < batch; b++)
        for (int t = 0; t < steps; t++)
        for (int f = 0; f < features; f++)
            shifted[(b * steps + t) * features + f] = t + horizon < steps
                ? window[(b * steps + t + horizon) * features + f]
                : first[b * horizon + t + horizon - steps];
        double[] second = model.Predict(new Tensor<double>(new[] { batch, steps, features }, new Vector<double>(shifted))).ToArray();
        double[] rolled = model.AutoregressiveForecast(Window(), 2 * horizon).ToArray();
        for (int b = 0; b < batch; b++)
        {
            ForecasterReferenceFixture.AssertClose(first.Skip(b * horizon).Take(horizon).ToArray(), rolled.Skip(2 * b * horizon).Take(horizon).ToArray(), 1e-12);
            ForecasterReferenceFixture.AssertClose(second.Skip(b * horizon).Take(horizon).ToArray(), rolled.Skip((2 * b + 1) * horizon).Take(horizon).ToArray(), 1e-12);
        }
    }
}
