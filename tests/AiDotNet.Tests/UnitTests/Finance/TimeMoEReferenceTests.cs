using System;
using System.Linq;
using AiDotNet.Finance.Forecasting.Foundation;
using AiDotNet.Models.Options;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Finance;

/// <summary>
/// TimeMoE against the official TimeMoeForPrediction (tools/reference-data/timemoe_reference.py).
/// </summary>
public class TimeMoEReferenceTests
{
    private const double Tolerance = 1e-9;
    private static readonly PublishedNetworkFixture Reference = new("timemoe_reference.json");
    private static readonly PublishedNetworkFixture Patched = Reference.Part("patched");

    private static Tensor<double> Window(PublishedNetworkFixture run) => run.Tensor("window", 2, run.Setting("context"));

    private static Tensor<double> Target(PublishedNetworkFixture run) => run.Tensor("target", 2, run.Setting("horizon"));

    private static TimeMoEOptions<double> Options(PublishedNetworkFixture run, int patch) => new()
    {
        ContextLength = run.Setting("context"),
        ForecastHorizon = run.Setting("horizon"),
        PatchLength = patch,
        HiddenDimension = run.Setting("width"),
        NumLayers = run.Setting("layers"),
        NumHeads = run.Setting("heads"),
        IntermediateSize = run.Setting("feed_forward"),
        NumExperts = run.Setting("experts"),
        NumActiveExperts = run.Setting("active"),
        Seed = 1,
    };

    private static TimeMoENetwork<double> Network(TimeMoE<double> model) =>
        Assert.IsType<TimeMoENetwork<double>>(Assert.Single(model.Layers));

    private static AdamWOptimizer<double, Tensor<double>, Tensor<double>> AdamW() =>
        new(null, new AdamWOptimizerOptions<double, Tensor<double>, Tensor<double>>
        {
            InitialLearningRate = 1e-3,
            Beta1 = 0.9,
            Beta2 = 0.95,
            WeightDecay = 0.1,
            ExcludeBiasAndNormFromWeightDecay = true,
        });

    private static TimeMoE<double> Model(PublishedNetworkFixture run, int patch = 1,
        AdamWOptimizer<double, Tensor<double>, Tensor<double>>? optimizer = null, Action<TimeMoEOptions<double>>? change = null)
    {
        var options = Options(run, patch);
        change?.Invoke(options);
        var model = new TimeMoE<double>(
            PublishedNetworkFixture.Architecture(run.Setting("context"), run.Setting("horizon")), options, optimizer);
        run.Load(Network(model));
        return model;
    }

    [Fact]
    [Trait("category", "unit")]
    public void ForecastsMatchTheOfficialModel()
    {
        using var model = Model(Reference);
        Assert.Equal(Reference.ParameterCount, model.GetParameters().Length);

        var forecast = model.Predict(Window(Reference));

        Assert.Equal(new[] { 2, Reference.Setting("horizon") }, forecast.Shape.ToArray());
        PublishedNetworkFixture.AssertClose(Reference.Values("output"), forecast.ToArray(), Tolerance, "forecast");
        PublishedNetworkFixture.AssertClose(Reference.Values("long_output"),
            model.AutoregressiveForecast(Window(Reference), 11).ToArray(), Tolerance, "long forecast");
    }

    [Fact]
    [Trait("category", "unit")]
    public void TokensOfSeveralValuesMatchTheOfficialModel()
    {
        using var model = Model(Patched, Patched.Setting("patch"));
        PublishedNetworkFixture.AssertClose(Patched.Values("output"), model.Predict(Window(Patched)).ToArray(), Tolerance, "forecast");
        PublishedNetworkFixture.AssertClose(new[] { Patched.Number("loss") },
            new[] { model.TrainingLoss(Window(Patched), Target(Patched)).GetFlat(0) }, Tolerance, "loss");
    }

    [Fact]
    [Trait("category", "unit")]
    public void LossAndGradientsMatchTheOfficialModel()
    {
        using var model = Model(Reference);
        model.SetTrainingMode(true);
        Reference.AssertLossAndGradients(Network(model), () => model.TrainingLoss(Window(Reference), Target(Reference)), Tolerance);
    }

    [Fact]
    [Trait("category", "unit")]
    public void TrainingStepsMatchTheOfficialRecipe()
    {
        using var model = Model(Reference, optimizer: AdamW());
        double[] losses = Reference.Values("losses");
        for (int step = 0; step < losses.Length; step++)
        {
            model.Train(Window(Reference), Target(Reference));
            PublishedNetworkFixture.AssertClose(new[] { losses[step] }, new[] { model.GetLastLoss() }, 1e-7, $"loss {step}");
            if (step == 0) Reference.AssertWeights("stepped", Network(model), 1e-8);
        }
    }

    [Fact]
    [Trait("category", "unit")]
    public void SavingAndCloningKeepTheForecast()
    {
        using var model = Model(Reference);
        model.Train(Window(Reference), Target(Reference));
        double[] expected = model.Predict(Window(Reference)).ToArray();

        using var loaded = new TimeMoE<double>(
            PublishedNetworkFixture.Architecture(Reference.Setting("context"), Reference.Setting("horizon")), Options(Reference, 1));
        loaded.Deserialize(model.Serialize());

        Assert.Equal(expected, loaded.Predict(Window(Reference)).ToArray());
        Assert.Equal(expected, ((TimeMoE<double>)model.Clone()).Predict(Window(Reference)).ToArray());
    }

    [Fact]
    [Trait("category", "unit")]
    public void TheBalanceWeightScalesOnlyTheBalanceTerm()
    {
        double Loss(double weight)
        {
            using var model = Model(Reference, change: options => options.RouterAuxLossWeight = weight);
            return model.TrainingLoss(Window(Reference), Target(Reference)).GetFlat(0);
        }

        double without = Loss(0), once = Loss(1), twice = Loss(2);
        Assert.True(once > without);
        Assert.Equal(2 * (once - without), twice - without, 10);
    }

    [Fact]
    [Trait("category", "unit")]
    public void AConstantSeriesHasAFiniteForecastAndUnusableInputIsRefused()
    {
        using var model = Model(Reference);
        var constant = new Tensor<double>(new[] { 1, Reference.Setting("context") });
        constant.Fill(3.0);
        // Centered, every token is zero, and a network without a bias on its embeddings and heads continues with zeros.
        Assert.All(model.Predict(constant).ToArray(), value => Assert.Equal(3.0, value, 10));

        Assert.Throws<ArgumentException>(() => model.TrainingLoss(Window(Reference), new Tensor<double>(new[] { 2, 5 })));
        Assert.Throws<ArgumentException>(() => model.Predict(new Tensor<double>(new[] { 2, 14, 2 })));
        Assert.Throws<ArgumentException>(() => Model(Reference, change: options => options.PatchLength = 15));
    }
}
