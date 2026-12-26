using System;
using System.Linq;
using AiDotNet.Enums;
using AiDotNet.Finance.Forecasting.Foundation;
using AiDotNet.Helpers;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Finance;

/// <summary>
/// TS2Vec against its authors' encoder, hierarchical contrastive loss and optimizer step
/// (tools/reference-data/ts2vec_reference.py).
/// </summary>
public class TS2VecReferenceTests
{
    private static readonly Lazy<NamedWeightsFixture> Lazy = new(() => new NamedWeightsFixture("ts2vec_reference.json"));

    private static NamedWeightsFixture Fixture => Lazy.Value;

    private static int Batch => Fixture.Int("batch");

    private static Tensor<double> Input() => Fixture.Tensor("input", Batch, Fixture.Int("context"));

    private static Tensor<double> Target() => Fixture.Tensor("target", Batch, Fixture.Int("horizon"));

    private static Tensor<double> Series(string name) => Fixture.Tensor(name, Batch, Fixture.Values(name).Length / Batch, 1);

    private static TS2VecOptions<double> Options() => new()
    {
        ContextLength = Fixture.Int("context"), ForecastHorizon = Fixture.Int("horizon"), HiddenDimension = Fixture.Int("hidden"),
        OutputDimension = Fixture.Int("output"), NumLayers = Fixture.Int("depth"), DropoutRate = 0, Seed = 1,
    };

    private static NeuralNetworkArchitecture<double> Architecture() => new(InputType.OneDimensional,
        NeuralNetworkTaskType.TimeSeriesForecasting, inputSize: Fixture.Int("context"), outputSize: Fixture.Int("horizon"));

    private static Ts2VecNetwork<double> Network(NeuralNetworkBase<double> model)
        => Assert.IsType<Ts2VecNetwork<double>>(Assert.Single(model.LayersReadOnly));

    // Trains on the reference's crops and masks instead of drawing its own.
    private sealed class FixedViews : TS2Vec<double>
    {
        public FixedViews() : base(TS2VecReferenceTests.Architecture(), TS2VecReferenceTests.Options())
        {
        }

        internal override Views DrawViews(Tensor<double> window)
        {
            NamedWeightsFixture.AssertClose(Fixture.Values("window"), window.ToArray(), 1e-12);
            return new Views(Series("first"), Series("first_mask"), Series("second"), Series("second_mask"), Fixture.Int("overlap"));
        }
    }

    private static FixedViews Model()
    {
        var model = new FixedViews();
        Fixture.LoadWeights(model);
        return model;
    }

    [Fact]
    public void RepresentationAndForecastMatchTheAuthorsEncoder()
    {
        using var model = Model();

        NamedWeightsFixture.AssertClose(Fixture.Values("representation"),
            Network(model).Encode(Series("window"), null, 0.0).ToArray(), 1e-10);
        NamedWeightsFixture.AssertClose(Fixture.Values("forecast"), model.Forecast(Input()).ToArray(), 1e-10);
    }

    [Theory]
    [InlineData(0.5, 0.5, "contrastive")]
    [InlineData(1.0, 0.0, "instance_only")]
    [InlineData(0.0, 1.0, "temporal_only")]
    public void ContrastiveLossMatchesTheAuthorsCode(double instance, double temporal, string expected)
    {
        using var model = Model();

        var loss = Network(model).ContrastiveLoss(Series("first"), Series("first_mask"), Series("second"), Series("second_mask"),
            Fixture.Int("overlap"), instance, temporal);

        Assert.Equal(Fixture.Number(expected), loss[0], 10);
    }

    [Fact]
    public void ATrainingStepMatchesTheAuthorsCode()
    {
        using var model = Model();

        model.Train(Input(), Target());

        Assert.Equal(Fixture.Number("loss"), model.GetLastLoss(), 10);
        NamedWeightsFixture.AssertClose(Fixture.Flatten(model, "stepped"), model.GetParameters().ToArray(), 1e-8);
    }

    [Fact]
    public void GradientsMatchTheAuthorsCode()
    {
        using var model = Model();
        var network = Network(model);
        var tensors = network.NamedTensors.Where(entry => !entry.Name.StartsWith("forecast_head", StringComparison.Ordinal)).ToArray();

        using var tape = new AiDotNet.Tensors.Engines.Autodiff.GradientTape<double>();
        var loss = network.ContrastiveLoss(Series("first"), Series("first_mask"), Series("second"), Series("second_mask"),
            Fixture.Int("overlap"), 0.5, 0.5);
        var gradients = tape.ComputeGradients(loss, sources: tensors.Select(entry => entry.Tensor).ToArray());

        foreach (var (name, tensor) in tensors)
            NamedWeightsFixture.AssertClose(
                NamedWeightsFixture.Values(Fixture["gradients"].GetProperty(name)), gradients[tensor].ToArray(), 1e-9);
    }

    [Fact]
    public void DrawnCropsOverlapInTheSameSteps()
    {
        // Each step's value names its window and its time.
        int context = Fixture.Int("context");
        using var model = new TS2Vec<double>(Architecture(), Options());
        var window = new Tensor<double>(new[] { 2, context, 1 },
            new Vector<double>(Enumerable.Range(0, 2 * context).Select(i => (double)i).ToArray()));

        for (int draw = 0; draw < 50; draw++)
        {
            var views = model.DrawViews(window);
            int first = views.First.Shape[1], second = views.Second.Shape[1];
            Assert.InRange(views.Overlap, 2, Math.Min(first, second));
            Assert.All(views.FirstMask.ToArray().Concat(views.SecondMask.ToArray()), v => Assert.True(v is 0.0 or 1.0));
            double[] a = views.First.ToArray(), b = views.Second.ToArray();
            for (int row = 0; row < 2; row++)
            {
                Assert.InRange(a[row * first], row * context, ((row + 1) * context) - first);
                Assert.Equal(a.Skip(((row + 1) * first) - views.Overlap).Take(views.Overlap), b.Skip(row * second).Take(views.Overlap));
            }
        }
    }

    [Fact]
    public void SavingAndCloningKeepTheForecast()
    {
        using var model = new TS2Vec<double>(Architecture(), Options());
        model.Train(Input(), Target());
        double[] expected = model.Forecast(Input()).ToArray();

        using var loaded = new TS2Vec<double>(Architecture(), Options());
        loaded.Deserialize(model.Serialize());
        using var copy = (TS2Vec<double>)model.Clone();

        Assert.Equal(expected, loaded.Forecast(Input()).ToArray());
        Assert.Equal(expected, copy.Forecast(Input()).ToArray());
    }

    [Fact]
    public void AFileWithTheFormerLayersKeepsItsOwnAnswers()
    {
        // Before the authors' encoder was used, a model held the layers of this factory; a file saved then holds them still.
        var options = Options();
        var architecture = Architecture();
        architecture.Layers.AddRange(LayerHelper<double>.CreateDefaultTS2VecLayers(options.ContextLength, options.ForecastHorizon,
            options.HiddenDimension, options.OutputDimension, options.NumLayers, 0.0));
        using var former = new TS2Vec<double>(architecture, Options());
        double[] expected = former.Forecast(Input()).ToArray();

        using var loaded = new TS2Vec<double>(Architecture(), Options());
        loaded.Deserialize(former.Serialize());

        Assert.Equal(expected, loaded.Forecast(Input()).ToArray());
    }

    [Fact]
    public void DefaultsAreTheAuthors()
    {
        var options = new TS2VecOptions<double>();
        Assert.Equal((64, 320, 10, 0.1, 0.5, 0.5), (options.HiddenDimension, options.OutputDimension, options.NumLayers,
            options.DropoutRate, options.TemporalContrastiveWeight, options.InstanceContrastiveWeight));
    }

    [Fact]
    public void UnusableOptionsAndWindowsAreRefused()
    {
        var weight = Options();
        weight.InstanceContrastiveWeight = -1;
        Assert.Throws<ArgumentOutOfRangeException>(() => new TS2Vec<double>(Architecture(), weight));

        using var model = Model();
        Assert.Throws<ArgumentException>(() => model.Forecast(new Tensor<double>(new[] { 1, Fixture.Int("context") + 1 })));
    }
}
