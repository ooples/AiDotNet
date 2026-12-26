using System;
using System.Linq;
using AiDotNet.Enums;
using AiDotNet.Finance.Forecasting.Foundation;
using AiDotNet.LossFunctions;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Finance;

/// <summary>GPT4TS against its authors' long-term forecasting model and optimizer step (tools/reference-data/gpt4ts_reference.py).</summary>
public class GPT4TSReferenceTests
{
    private static readonly Lazy<NamedWeightsFixture> Lazy = new(() => new NamedWeightsFixture("gpt4ts_reference.json"));

    private static NamedWeightsFixture Fixture => Lazy.Value;

    private static Tensor<double> Input() => Fixture.Tensor("input", Fixture.Int("batch"), Fixture.Int("context"));

    private static Tensor<double> Target() => Fixture.Tensor("target", Fixture.Int("batch"), Fixture.Int("horizon"));

    private static GPT4TS<double> Build(Action<GPT4TSOptions<double>>? change = null)
    {
        var options = new GPT4TSOptions<double>
        {
            ContextLength = Fixture.Int("context"), ForecastHorizon = Fixture.Int("horizon"), PatchLength = Fixture.Int("patch"),
            HiddenDimension = Fixture.Int("width"), NumLayers = Fixture.Int("layers"), NumHeads = Fixture.Int("heads"),
            DropoutRate = 0, Seed = 1,
        };
        change?.Invoke(options);
        return new GPT4TS<double>(new NeuralNetworkArchitecture<double>(InputType.OneDimensional,
            NeuralNetworkTaskType.TimeSeriesForecasting, inputSize: options.ContextLength,
            outputSize: options.NumFeatures == 1 ? options.ForecastHorizon : 0), options);
    }

    private static GPT4TS<double> Model(Action<GPT4TSOptions<double>>? change = null)
    {
        var model = Build(change);
        Fixture.LoadWeights(model);
        return model;
    }

    [Fact]
    public void ForecastGradientsAndTrainingStepMatchTheAuthorsCode()
    {
        using var model = Model();
        Assert.Equal(Fixture.Int("patch") / 2, model.Stride);

        NamedWeightsFixture.AssertClose(Fixture.Values("forecast"), model.Forecast(Input()).ToArray(), 1e-10);
        NamedWeightsFixture.AssertClose(Fixture.Flatten(model, "gradients"),
            model.ComputeGradients(Input(), Target(), new MeanSquaredErrorLoss<double>()).ToArray(), 1e-9);

        model.Train(Input(), Target());
        Assert.Equal(Fixture.Number("loss"), model.GetLastLoss(), 10);
        NamedWeightsFixture.AssertClose(Fixture.Flatten(model, "stepped"), model.GetParameters().ToArray(), 1e-8);
    }

    [Fact]
    public void FreezingTheBackboneTrainsOnlyNormsPositionsEmbeddingAndHead()
    {
        using var model = Model(options => options.FreezeBackbone = true);
        double[] start = Fixture.Flatten(model, "weights"), stepped = Fixture.Flatten(model, "stepped");
        // The authors leave a parameter trainable when its GPT-2 name holds "ln" or "wpe".
        var network = Assert.IsType<Gpt4TsNetwork<double>>(Assert.Single(model.LayersReadOnly));
        bool[] frozen = network.NamedTensors.SelectMany(entry => Enumerable.Repeat(
            entry.Name.StartsWith("gpt2.", StringComparison.Ordinal) && !entry.Name.Contains("ln") && !entry.Name.Contains("wpe"),
            entry.Tensor.Length)).ToArray();

        model.Train(Input(), Target());

        NamedWeightsFixture.AssertClose(
            start.Select((value, i) => frozen[i] ? value : stepped[i]).ToArray(), model.GetParameters().ToArray(), 1e-8);
    }

    [Fact]
    public void SeveralFeaturesAreForecastAsSeriesOfTheirOwn()
    {
        using var model = Model();
        using var joint = Model(options => options.NumFeatures = 2);
        int context = Fixture.Int("context"), horizon = Fixture.Int("horizon");
        double[] rows = Input().ToArray(), expected = model.Forecast(Input()).ToArray();
        var both = new Tensor<double>(new[] { 1, context, 2 }, new Vector<double>(
            Enumerable.Range(0, 2 * context).Select(i => rows[((i % 2) * context) + (i / 2)]).ToArray()));

        double[] forecast = joint.Forecast(both).ToArray();

        NamedWeightsFixture.AssertClose(
            Enumerable.Range(0, 2 * horizon).Select(i => expected[((i % 2) * horizon) + (i / 2)]).ToArray(), forecast, 1e-12);
    }

    [Fact]
    public void SavingAndCloningKeepTheForecast()
    {
        using var model = Model();
        model.Train(Input(), Target());
        double[] expected = model.Forecast(Input()).ToArray();

        using var loaded = Build();
        loaded.Deserialize(model.Serialize());
        using var copy = (GPT4TS<double>)model.Clone();

        Assert.Equal(expected, loaded.Forecast(Input()).ToArray());
        Assert.Equal(expected, copy.Forecast(Input()).ToArray());
    }

    [Fact]
    public void AFileWithTheFormerLayersKeepsItsOwnAnswers()
    {
        // Before the authors' network was used, a model held the layers of this factory; a file saved then holds them still.
        int context = Fixture.Int("context"), horizon = Fixture.Int("horizon"), width = Fixture.Int("width");
        var architecture = new NeuralNetworkArchitecture<double>(InputType.OneDimensional,
            NeuralNetworkTaskType.TimeSeriesForecasting, inputSize: context, outputSize: horizon);
        architecture.Layers.AddRange(AiDotNet.Helpers.LayerHelper<double>.CreateDefaultGPT4TSLayers(
            architecture, context, horizon, Fixture.Int("patch"), width, 1, Fixture.Int("heads"), 0.0));
        using var former = new GPT4TS<double>(architecture, new GPT4TSOptions<double>
        {
            ContextLength = context, ForecastHorizon = horizon, PatchLength = Fixture.Int("patch"), HiddenDimension = width,
            NumLayers = 1, NumHeads = Fixture.Int("heads"), DropoutRate = 0, Seed = 1,
        });
        double[] expected = former.Forecast(Input()).ToArray();

        using var loaded = Build();
        loaded.Deserialize(former.Serialize());

        Assert.Equal(expected, loaded.Forecast(Input()).ToArray());
    }

    [Fact]
    public void DefaultsAreThePapers()
    {
        var options = new GPT4TSOptions<double>();
        Assert.Equal((512, 96, 16, 768, 6, 12, 0.1), (options.ContextLength, options.ForecastHorizon, options.PatchLength,
            options.HiddenDimension, options.NumLayers, options.NumHeads, options.DropoutRate));
    }

    [Fact]
    public void AWindowOfAnotherLengthIsRefused()
    {
        using var model = Model();
        Assert.Throws<ArgumentException>(() => model.Forecast(new Tensor<double>(new[] { 1, Fixture.Int("context") + 1 })));
    }
}
