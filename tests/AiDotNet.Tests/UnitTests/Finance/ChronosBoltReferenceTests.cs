using System;
using System.Linq;
using AiDotNet.Finance.Forecasting.Foundation;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Finance;

/// <summary>
/// ChronosBolt against the official ChronosBoltModelForForecasting and its pipeline
/// (tools/reference-data/chronosbolt_reference.py).
/// </summary>
public class ChronosBoltReferenceTests
{
    private const double Tolerance = 1e-9;
    private static readonly PublishedNetworkFixture Reference = new("chronosbolt_reference.json");

    private static int Context => Reference.Setting("context");
    private static int Horizon => Reference.Setting("horizon");

    private static Tensor<double> Window() => Reference.Tensor("window", 2, Context);

    private static Tensor<double> Target() => Reference.Tensor("target", 2, Horizon);

    private static ChronosBoltOptions<double> Options() => new()
    {
        ContextLength = Context,
        ForecastHorizon = Horizon,
        PatchLength = Reference.Setting("patch"),
        EncoderHiddenDim = Reference.Setting("width"),
        DecoderHiddenDim = Reference.Setting("width"),
        NumEncoderLayers = Reference.Setting("encoder_layers"),
        NumDecoderLayers = Reference.Setting("decoder_layers"),
        NumHeads = Reference.Setting("heads"),
        NumQuantiles = Reference.Setting("quantiles"),
        DropoutRate = 0,
        TotalSteps = 10,
        Seed = 1,
    };

    private static ChronosBoltNetwork<double> Network(ChronosBolt<double> model) =>
        Assert.IsType<ChronosBoltNetwork<double>>(Assert.Single(model.Layers));

    private static ChronosBolt<double> Model(Action<ChronosBoltOptions<double>>? change = null)
    {
        var options = Options();
        change?.Invoke(options);
        var model = new ChronosBolt<double>(PublishedNetworkFixture.Architecture(Context, Horizon), options);
        Reference.Load(Network(model));
        return model;
    }

    // Forecast returns the levels in order, as the official pipeline does; the network itself may cross them.
    private static double[] Sorted(string output) => Reference.Values(output)
        .Select((value, i) => (value, i)).GroupBy(p => p.i / 3).SelectMany(step => step.Select(p => p.value).OrderBy(v => v)).ToArray();

    // Predict reads [batch, context, 1]; Forecast also reads [batch, length] of another length.
    private static Tensor<double> WithFeature(Tensor<double> series) =>
        new(new[] { series.Shape[0], series.Shape[1], 1 }, new Vector<double>(series.ToArray()));

    [Fact]
    [Trait("category", "unit")]
    public void QuantilesMatchTheOfficialModel()
    {
        using var model = Model();
        Assert.Equal(Reference.ParameterCount, model.GetParameters().Length);

        var output = model.Predict(WithFeature(Window()));

        Assert.Equal(new[] { 2, Horizon, Reference.Setting("quantiles") }, output.Shape.ToArray());
        PublishedNetworkFixture.AssertClose(Reference.Values("output"), output.ToArray(), Tolerance, "output");
    }

    [Fact]
    [Trait("category", "unit")]
    public void ShorterLongerAndConstantContextsMatchTheOfficialModel()
    {
        using var model = Model();
        double[] window = Reference.Values("window");
        var shorter = new Tensor<double>(new[] { 2, 10 }, new Vector<double>(
            Enumerable.Range(0, 2).SelectMany(b => window.Skip(b * Context + Context - 10).Take(10)).ToArray()));
        var constant = new Tensor<double>(new[] { 1, Context });
        constant.Fill(3.0);

        PublishedNetworkFixture.AssertClose(Sorted("short_output"), model.Forecast(shorter, new[] { 0.25, 0.5, 0.75 }).ToArray(), Tolerance, "short");
        PublishedNetworkFixture.AssertClose(Sorted("long_output"),
            model.Forecast(Reference.Tensor("history", 2, 20), new[] { 0.25, 0.5, 0.75 }).ToArray(), Tolerance, "long");
        PublishedNetworkFixture.AssertClose(Reference.Values("constant_output"), model.Predict(WithFeature(constant)).ToArray(), Tolerance, "constant");
    }

    [Fact]
    [Trait("category", "unit")]
    public void QuantileLevelsAndTheLongForecastMatchTheOfficialPipeline()
    {
        using var model = Model();
        PublishedNetworkFixture.AssertClose(Reference.Values("level_forecast"),
            model.Forecast(Window(), Reference.Values("levels")).ToArray(), Tolerance, "levels");
        var forecast = model.AutoregressiveForecast(Window(), 8);
        Assert.Equal(new[] { 2, 8 }, forecast.Shape.ToArray());
        PublishedNetworkFixture.AssertClose(Reference.Values("rollout_median"), forecast.ToArray(), Tolerance, "rollout");
    }

    [Fact]
    [Trait("category", "unit")]
    public void LossAndGradientsMatchTheOfficialModel()
    {
        using var model = Model();
        model.SetTrainingMode(true);
        Reference.AssertLossAndGradients(Network(model), () => model.TrainingLoss(Window(), Target()), Tolerance);
    }

    [Fact]
    [Trait("category", "unit")]
    public void TrainingStepsMatchTheOfficialRecipe()
    {
        using var model = Model();
        double[] losses = Reference.Values("losses");
        for (int step = 0; step < losses.Length; step++)
        {
            model.Train(Window(), Target());
            PublishedNetworkFixture.AssertClose(new[] { losses[step] }, new[] { model.GetLastLoss() }, 1e-7, $"loss {step}");
            if (step == 0) Reference.AssertWeights("stepped", Network(model), 1e-8);
        }
    }

    [Fact]
    [Trait("category", "unit")]
    public void SavingAndCloningKeepTheForecast()
    {
        using var model = Model();
        model.Train(Window(), Target());
        double[] expected = model.Predict(WithFeature(Window())).ToArray();

        using var loaded = new ChronosBolt<double>(PublishedNetworkFixture.Architecture(Context, Horizon), Options());
        loaded.Deserialize(model.Serialize());

        Assert.Equal(expected, loaded.Predict(WithFeature(Window())).ToArray());
        Assert.Equal(expected, ((ChronosBolt<double>)model.Clone()).Predict(WithFeature(Window())).ToArray());
    }

    [Theory]
    [InlineData(0)]
    [InlineData(3)]
    [Trait("category", "unit")]
    public void TheLearningRateMovesTheFirstStep(int warmup)
    {
        double[] After(double rate)
        {
            using var model = Model(options => { options.LearningRate = rate; options.WarmupSteps = warmup; });
            model.Train(Window(), Target());
            return model.GetParameters().ToArray();
        }

        Assert.NotEqual(After(1e-3), After(2e-3));
    }

    [Fact]
    [Trait("category", "unit")]
    public void UnusableSettingsAndInputsAreRefused()
    {
        Assert.Throws<ArgumentException>(() => Model(options => options.DecoderHiddenDim *= 2));
        Assert.Throws<ArgumentException>(() => Model(options => options.NumHeads = 3));
        Assert.Throws<ArgumentOutOfRangeException>(() => Model(options => options.LearningRate = 0));
        Assert.Throws<ArgumentOutOfRangeException>(() => Model(options => options.TotalSteps = 0));
        using var model = Model();
        Assert.Throws<ArgumentException>(() => model.TrainingLoss(Window(), new Tensor<double>(new[] { 2, Horizon + 1 })));
        Assert.Throws<InputContractViolationException>(() => model.Predict(new Tensor<double>(new[] { 2, Context, 2 })));
    }
}
