using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Finance.Base;
using AiDotNet.Finance.Forecasting.Foundation;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Finance;

/// <summary>CSDI and TimeBridge take the caller's own layers for single parts, train them, copy them and load weights into them.</summary>
public partial class FoundationLayerPartsTests
{
    private const int Context = 16;
    private const int Horizon = 4;
    private const int Features = 3;
    private const int Hidden = 8;

    // Each option with the width its layers must return.
    public static IEnumerable<object[]> Parts() => new[]
    {
        new object[] { "CSDI", "InputProjectionFactory", Hidden },
        new object[] { "CSDI", "DiffusionStepEmbeddingFactory", 6 },
        new object[] { "CSDI", "TimeLayerFactory", Hidden },
        new object[] { "CSDI", "FeatureLayerFactory", Hidden },
        new object[] { "CSDI", "OutputHeadFactory", 1 },
        new object[] { "TimeBridge", "PatchEmbeddingFactory", Hidden },
        new object[] { "TimeBridge", "IntegratedAttentionFactory", Hidden },
        new object[] { "TimeBridge", "PatchSamplingFactory", Hidden },
        new object[] { "TimeBridge", "CointegratedAttentionFactory", Hidden },
        new object[] { "TimeBridge", "ForecastHeadFactory", Horizon },
    };

    private static ILayer<double> Dense(int width) => new DenseLayer<double>(width, (IActivationFunction<double>?)null);

    private static TimeSeriesFoundationModelBase<double> Create(
        string model, string? option = null, Func<IEnumerable<ILayer<double>>>? factory = null,
        int features = Features, int cointegrated = 1, List<ILayer<double>>? architectureLayers = null)
    {
        var architecture = new NeuralNetworkArchitecture<double>(
            InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: Context, layers: architectureLayers);

        void Set(object options)
        {
            if (option is null) return;
            var property = options.GetType().GetProperty(option) ?? throw new InvalidOperationException($"No option {option}.");
            property.SetValue(options, factory);
        }

        if (model == "CSDI")
        {
            var options = new CSDIOptions<double>
            {
                SequenceLength = Context, HiddenDimension = Hidden, NumResidualLayers = 2, NumDiffusionSteps = 4, NumSamples = 2,
                NumHeads = 2, TimeEmbeddingDim = 6, FeatureEmbeddingDim = 4, DropoutRate = 0, NumFeatures = features, Seed = 3,
            };
            Set(options);
            return new CSDI<double>(architecture, options);
        }

        // As many patches after the sampling as before it, so a dense layer can stand in for it.
        var bridge = new TimeBridgeOptions<double>
        {
            ContextLength = Context, ForecastHorizon = Horizon, PatchLength = 4, HiddenDimension = Hidden, NumHeads = 2,
            IntegratedAttentionLayers = 2, PatchSamplingLayers = 1, CointegratedAttentionLayers = cointegrated,
            IntermediateSize = 12, BridgeDimension = 4, AttentionDropoutRate = 0, NumFeatures = features, Seed = 3,
        };
        Set(bridge);
        return new TimeBridge<double>(architecture, bridge);
    }

    private static Tensor<double> Series(int batch, int steps) => new(new[] { batch, steps, Features },
        new Vector<double>(Enumerable.Range(0, batch * steps * Features)
            .Select(i => 5 + 10 * (i % Features) + Math.Sin(0.4 * i) + 0.3 * Math.Cos(1.7 * i)).ToArray()));

    private static void Train(TimeSeriesFoundationModelBase<double> model)
    {
        for (int step = 0; step < 4; step++) model.Train(Series(2, Context), Series(2, model.PredictionHorizon));
    }

    // The message, with those of the errors that caused it.
    private static string Messages(Action action)
    {
        var text = new List<string>();
        for (var error = Record.Exception(action); error is not null; error = error.InnerException) text.Add(error.Message);
        Assert.NotEmpty(text);
        return string.Join(" ", text);
    }

    [Theory]
    [MemberData(nameof(Parts))]
    public void OwnLayers_Train_AndSurviveCloningAndSaving(string name, string option, int width)
    {
        var built = new List<ILayer<double>>();
        IEnumerable<ILayer<double>> Factory()
        {
            var layers = new[] { Dense(width), Dense(width) };
            built.AddRange(layers);
            return layers;
        }

        using var model = Create(name, option, Factory);
        var own = built.ToArray();
        Assert.All(own, layer => Assert.Contains(model.Layers, candidate => ReferenceEquals(candidate, layer)));

        var input = Series(2, Context);
        model.Predict(input);
        var before = own.Select(layer => layer.GetParameters().ToArray()).ToArray();
        Assert.All(before, values => Assert.NotEmpty(values));
        Train(model);
        for (int i = 0; i < own.Length; i++) Assert.NotEqual(before[i], own[i].GetParameters().ToArray());

        var forecast = model.Predict(input).ToArray();
        using var copy = Assert.IsAssignableFrom<TimeSeriesFoundationModelBase<double>>(model.Clone());
        Assert.Equal(forecast, copy.Predict(input).ToArray());
        Assert.DoesNotContain(copy.Layers, layer => own.Any(mine => ReferenceEquals(mine, layer)));

        byte[] saved = model.Serialize();
        using var loaded = Create(name, option, Factory);
        loaded.Deserialize(saved);
        Assert.Equal(forecast, loaded.Predict(input).ToArray());

        // The published model does not have these layers, and this one does not have the published ones.
        using var published = Create(name);
        Assert.Contains($"{name}Options.{option}", Messages(() => published.Deserialize(saved)));
        byte[] publishedFile = published.Serialize();
        Assert.Contains($"{name}Options.{option}", Messages(() => loaded.Deserialize(publishedFile)));

        // A function that builds another number of layers is another network.
        using var shorter = Create(name, option, () => new[] { Dense(width) });
        Assert.Contains($"{name}Options.{option}", Messages(() => shorter.Deserialize(saved)));
    }

    [Theory]
    [MemberData(nameof(Parts))]
    public void OwnLayers_AreChecked(string name, string option, int width)
    {
        string named = $"{name}Options.{option}";
        void Refused(Func<IEnumerable<ILayer<double>>> factory)
            => Assert.Contains(named, Assert.Throws<ArgumentException>(() => Create(name, option, factory)).Message);

        Refused(() => new IEnumerable<ILayer<double>>[1].First());
        Refused(() => Array.Empty<ILayer<double>>());
        Refused(() => new ILayer<double>[1]);
        var twice = Dense(width);
        Refused(() => new[] { twice, twice });

        // One layer in two models would train both.
        var shared = Enumerable.Range(0, 2).Select(_ => Dense(width)).ToArray();
        int call = 0;
        IEnumerable<ILayer<double>> Shared() => new[] { shared[call++ % 2] };
        using var first = Create(name, option, Shared);
        call = 0;
        Refused(Shared);
        GC.KeepAlive(first);

        Assert.Contains(named, Assert.Throws<ArgumentException>(() => Create(
            name, option, () => new[] { Dense(width) }, architectureLayers: new List<ILayer<double>> { Dense(1) })).Message);

        using var wrong = Create(name, option, () => new[] { Dense(width + 1) });
        Assert.Contains(named, Messages(() => wrong.Predict(Series(1, Context))));
    }

    [Theory]
    [InlineData("CSDI", "FeatureLayerFactory", 1, 1)]
    [InlineData("TimeBridge", "CointegratedAttentionFactory", Features, 0)]
    public void OwnLayers_ForAPartThatIsSwitchedOff_AreRefused(string name, string option, int features, int cointegrated)
        => Assert.Contains($"{name}Options.{option}", Assert.Throws<ArgumentException>(
            () => Create(name, option, () => new[] { Dense(Hidden) }, features, cointegrated)).Message);

    [Theory]
    [InlineData("CSDI", "TimeLayerFactory")]
    [InlineData("TimeBridge", "IntegratedAttentionFactory")]
    public void AFile_NeverCreatesTheCallersLayers(string name, string option)
    {
        int calls = 0;
        IEnumerable<ILayer<double>> Factory()
        {
            calls++;
            return new[] { new OwnScaleLayer(Hidden, 1.5) };
        }

        using var model = Create(name, option, Factory);
        Train(model);
        var input = Series(2, Context);
        var forecast = model.Predict(input).ToArray();
        using (var copy = Assert.IsAssignableFrom<TimeSeriesFoundationModelBase<double>>(model.Clone()))
            Assert.Equal(forecast, copy.Predict(input).ToArray());

        byte[] saved = model.Serialize();
        using var loaded = Create(name, option, Factory);
        var mine = loaded.Layers.OfType<OwnScaleLayer>().ToArray();
        Assert.Equal(2, mine.Length);
        int callsBefore = calls;
        loaded.Deserialize(saved);
        Assert.Equal(callsBefore, calls);
        var after = loaded.Layers.OfType<OwnScaleLayer>().ToArray();
        Assert.Equal(2, after.Length);
        for (int i = 0; i < 2; i++) Assert.Same(mine[i], after[i]);
        Assert.Equal(forecast, loaded.Predict(input).ToArray());

        using var otherType = Create(name, option, () => new[] { Dense(Hidden) });
        Assert.Contains($"{name}Options.{option}", Messages(() => otherType.Deserialize(saved)));
    }

    [Theory]
    [InlineData("CSDI", "OutputHeadFactory", 1)]
    [InlineData("TimeBridge", "ForecastHeadFactory", Horizon)]
    public async Task OwnLayers_TrainThroughTheBuilder(string name, string option, int width)
    {
        const int samples = 12;
        var model = Create(name, option, () => new[] { Dense(width) });
        int steps = model.PredictionHorizon;
        var result = await new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureModel(model)
            .ConfigureDataLoader(AiDotNet.Data.Loaders.DataLoaders.FromTensors(Series(samples, Context), Series(samples, steps)))
            .BuildAsync();

        var forecast = result.Predict(Series(2, Context));
        Assert.Equal(new[] { 2, steps, Features }, forecast.Shape.ToArray());
        Assert.All(forecast.ToArray(), value => Assert.False(double.IsNaN(value) || double.IsInfinity(value)));
    }

    /// <summary>A layer of the caller's own assembly: x times one trained scale per channel.</summary>
    [ElementWiseShape]
    [AutoParameters]
    internal sealed partial class OwnScaleLayer : LayerBase<double>
    {
        [TrainableParameter(Role = PersistentTensorRole.Weights)]
        private readonly Tensor<double> _scale;

        public OwnScaleLayer(int width, double scale) : base(new[] { width }, new[] { width })
        {
            _scale = new Tensor<double>(new[] { width }, new Vector<double>(Enumerable.Repeat(scale, width).ToArray()));
        }

        public override bool SupportsTraining => true;

        public override void ResetState()
        {
        }

        protected override Tensor<double> ForwardTraced(Tensor<double> input)
            => Engine.TensorMultiply(input, Engine.TensorBroadcastTo(_scale, input.Shape.ToArray()));
    }
}
