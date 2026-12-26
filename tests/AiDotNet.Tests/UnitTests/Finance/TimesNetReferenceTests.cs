using System;
using System.Linq;
using AiDotNet.Enums;
using AiDotNet.Finance.Forecasting.Transformers;
using AiDotNet.LossFunctions;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Finance;

/// <summary>
/// TimesNet against its authors' forecasting network of thuml/Time-Series-Library, instance normalization included
/// (tools/reference-data/timesnet_reference.py).
/// </summary>
public class TimesNetReferenceTests
{
    private static readonly Lazy<ForecastReference> Reference = new(() => new ForecastReference("timesnet_reference.json"));

    private static TimesNet<double> Create(Action<TimesNetOptions<double>>? change = null)
    {
        var r = Reference.Value;
        var options = new TimesNetOptions<double>
        {
            SequenceLength = r.Setting("seq_len"),
            PredictionHorizon = r.Setting("pred_len"),
            NumFeatures = r.Setting("enc_in"),
            ModelDimension = r.Setting("d_model"),
            FeedForwardDimension = r.Setting("d_ff"),
            NumLayers = r.Setting("e_layers"),
            TopK = r.Setting("top_k"),
            ConvKernelSize = (2 * r.Setting("num_kernels")) - 1,
            Dropout = 0,
            LearningRate = r.LearningRate,
            Seed = 3,
        };
        change?.Invoke(options);
        return new TimesNet<double>(new NeuralNetworkArchitecture<double>(InputType.TwoDimensional, NeuralNetworkTaskType.Regression,
            inputHeight: options.SequenceLength, inputWidth: options.NumFeatures, outputSize: options.PredictionHorizon), options);
    }

    private static TimesNet<double> Loaded(Action<TimesNetOptions<double>>? change = null)
    {
        var model = Create(change);
        Reference.Value.LoadInto(model);
        return model;
    }

    [Fact]
    public void Forecasts_match_the_reference()
    {
        using var model = Loaded();
        Reference.Value.AssertForecasts(model);
    }

    [Fact]
    public void Gradients_match_the_reference()
    {
        using var model = Loaded();
        Reference.Value.AssertGradients(model);
    }

    [Fact]
    public void Adam_steps_match_the_reference()
    {
        // The two batches have different strongest periods, so a step replayed with the first batch's periods fails.
        using var model = Loaded();
        Reference.Value.AssertTraining(model);
    }

    [Fact]
    public void A_saved_or_cloned_model_forecasts_the_same()
    {
        using var model = Loaded();
        using var fresh = Create();
        Reference.Value.AssertSaving(model, fresh);
    }

    [Fact]
    public void Defaults_are_the_authors()
    {
        var options = new TimesNetOptions<double>();
        Assert.Equal((32, 32, 2, 5, 11), (options.ModelDimension, options.FeedForwardDimension, options.NumLayers, options.TopK, options.ConvKernelSize));
        Assert.Equal((0.1, 1e-4), (options.Dropout, options.LearningRate));
    }

    [Fact]
    public void Dropout_reaches_training_only()
    {
        double Loss(double dropout)
        {
            using var model = Loaded(options => options.Dropout = dropout);
            Reference.Value.AssertForecasts(model);
            model.Train(Reference.Value.Input(0), Reference.Value.Target(0));
            return model.GetLastLoss();
        }

        Assert.NotEqual(Loss(0), Loss(0.3));
    }

    [Fact]
    public void The_loss_of_the_options_is_trained_and_evaluation_forecasts_the_inputs()
    {
        using var model = Loaded(options => options.LossFunction = new MeanAbsoluteErrorLoss<double>());
        var input = Reference.Value.Input(0);
        var target = Reference.Value.Target(0);
        double expected = model.Predict(input).ToArray().Zip(target.ToArray(), (a, b) => Math.Abs(a - b)).Average();
        Assert.Equal(expected, model.Evaluate(input, target)["MAE"], 9);
        model.Train(input, target);
        Assert.Equal(expected, model.GetLastLoss(), 9);
    }

    [Fact]
    public void Unusable_input_and_options_are_refused()
    {
        using var model = Create();
        Assert.ThrowsAny<ArgumentException>(() => model.Predict(new Tensor<double>(new[] { 1, Reference.Value.Setting("seq_len") + 1, 3 })));
        Assert.ThrowsAny<ArgumentException>(() => Create(options => options.Dropout = 1));
        Assert.ThrowsAny<ArgumentException>(() => Create(options => options.ConvKernelSize = 2));
    }
}
