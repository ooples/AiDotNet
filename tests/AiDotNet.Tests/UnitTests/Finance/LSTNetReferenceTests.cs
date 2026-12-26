using System;
using System.Linq;
using AiDotNet.Finance.Forecasting.Neural;
using AiDotNet.LossFunctions;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Finance;

/// <summary>
/// LSTNet against the network, loss and training step of its authors (tools/reference-data/lstnet_reference.py, which also
/// runs their own Model class).
/// </summary>
public class LSTNetReferenceTests
{
    private static readonly ForecasterReferenceFixture Fixture = new("lstnet_reference.json");

    private static Tensor<double> Window() =>
        Fixture.Tensor("window", Fixture.Size("batch"), Fixture.Size("steps"), Fixture.Size("features"));

    private static Tensor<double> Target() =>
        Fixture.Tensor("target", Fixture.Size("batch"), Fixture.Size("horizon"), Fixture.Size("features"));

    private static LSTNet<double> Model(Action<LSTNetOptions<double>>? change = null, MeanSquaredErrorLoss<double>? loss = null)
    {
        var options = new LSTNetOptions<double>
        {
            LookbackWindow = Fixture.Size("steps"), ForecastHorizon = Fixture.Size("horizon"), ConvolutionFilters = Fixture.Size("filters"),
            ConvolutionKernelSize = Fixture.Size("kernel"), HiddenRecurrentSize = Fixture.Size("hidden"),
            HiddenSkipSize = Fixture.Size("skip_hidden"), SkipPeriod = Fixture.Size("skip"), AutoregressiveWindow = Fixture.Size("highway"),
            DropoutRate = 0, LearningRate = Fixture.Setting("learning_rate"), Seed = 1,
        };
        change?.Invoke(options);
        return new LSTNet<double>(ForecasterReferenceFixture.Architecture(
            Fixture.Size("features"), Fixture.Size("horizon") * Fixture.Size("features")), options, lossFunction: loss);
    }

    private static LSTNet<double> Reference()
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
        Assert.Equal(new[] { Fixture.Size("batch"), Fixture.Size("horizon"), Fixture.Size("features") }, forecast.Shape.ToArray());
        ForecasterReferenceFixture.AssertClose(Fixture.Values("output"), forecast.ToArray(), 1e-12);
    }

    [Fact]
    [Trait("category", "unit")]
    public void GradientsMatchTheAuthorsCode()
    {
        using var model = Reference();
        ForecasterReferenceFixture.AssertClose(Fixture.Values("gradients"),
            ForecasterReferenceFixture.Gradients(model, () => model.TrainingLoss(Window(), Target())), 1e-10);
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

    [Fact]
    [Trait("category", "unit")]
    public void TheHighwayExistsOnlyWhenItIsUsed()
    {
        int weights = Fixture.Values("parameters").Length, highway = (Fixture.Size("highway") + 1) * Fixture.Size("horizon");
        using var switchedOff = Model(options => options.UseHighway = false);
        using var noWindow = Model(options => options.AutoregressiveWindow = 0);
        Assert.Equal(weights - highway, switchedOff.GetParameters().Length);
        Assert.Equal(weights - highway, noWindow.GetParameters().Length);
        switchedOff.Train(Window(), Target());
        using var empty = Model(options => options.UseHighway = false);
        ForecasterReferenceFixture.AssertSavesAndClones(switchedOff, empty, Window());
    }

    [Fact]
    [Trait("category", "unit")]
    public void SkipLayersCanBeStacked()
    {
        using var model = Model(options => options.SkipRecurrentLayers = 2);
        int hidden = Fixture.Size("skip_hidden");
        Assert.Equal(Fixture.Values("parameters").Length + 3 * (2 * hidden * hidden + hidden), model.GetParameters().Length);
        model.Train(Window(), Target());
        using var empty = Model(options => options.SkipRecurrentLayers = 2);
        ForecasterReferenceFixture.AssertSavesAndClones(model, empty, Window());
    }

    [Fact]
    [Trait("category", "unit")]
    public void AGivenLossFunctionIsTheOneTrained()
    {
        using var model = Model(loss: new MeanSquaredErrorLoss<double>());
        Fixture.Install(model);
        double[] output = Fixture.Values("output"), target = Fixture.Values("target");
        model.Train(Window(), Target());
        ForecasterReferenceFixture.AssertClose(
            new[] { output.Zip(target, (a, b) => (a - b) * (a - b)).Average() }, new[] { model.GetLastLoss() }, 1e-12);
    }

    [Fact]
    [Trait("category", "unit")]
    public void OptionsWithoutAMeaningAreRefused()
    {
        Assert.Throws<ArgumentException>(() => Model(options => options.SkipRecurrentLayers = 0));
        Assert.Throws<ArgumentException>(() => Model(options => options.AutoregressiveWindow = -1));
        Assert.Throws<ArgumentException>(() => Model(options => options.LearningRate = 0));
        Assert.Throws<ArgumentException>(() => Model(options => options.BatchSize = 0));
        Assert.Throws<ArgumentException>(() => Model(options => options.Epochs = 0));
        using var model = Reference();
        Assert.Throws<ArgumentException>(() => model.TrainingLoss(Window(), new Tensor<double>(new[] { 1, 1 })));
    }
}
