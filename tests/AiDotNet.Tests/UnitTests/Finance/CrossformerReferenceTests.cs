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
/// Crossformer against the official Thinklab-SJTU/Crossformer network (tools/reference-data/crossformer_reference.py).
/// </summary>
public class CrossformerReferenceTests
{
    private static readonly Lazy<ForecastReference> Reference = new(() => new ForecastReference("crossformer_reference.json"));

    private static Crossformer<double> Create(Action<CrossformerOptions<double>>? change = null)
    {
        var r = Reference.Value;
        var options = new CrossformerOptions<double>
        {
            SequenceLength = r.Setting("seq_len"),
            PredictionHorizon = r.Setting("pred_len"),
            NumFeatures = r.Setting("enc_in"),
            SegmentLength = r.Setting("seg_len"),
            RouterTopK = r.Setting("factor"),
            ModelDimension = r.Setting("d_model"),
            NumHeads = r.Setting("n_heads"),
            FeedForwardDimension = r.Setting("d_ff"),
            NumLayers = r.Setting("e_layers"),
            Dropout = 0,
            AttentionDropout = 0,
            LearningRate = r.LearningRate,
            Seed = 3,
        };
        change?.Invoke(options);
        return new Crossformer<double>(new NeuralNetworkArchitecture<double>(InputType.TwoDimensional, NeuralNetworkTaskType.Regression,
            inputHeight: options.SequenceLength, inputWidth: options.NumFeatures, outputSize: options.PredictionHorizon), options);
    }

    private static Crossformer<double> Loaded(Action<CrossformerOptions<double>>? change = null)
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
        var options = new CrossformerOptions<double>();
        Assert.Equal((6, 10, 256, 512), (options.SegmentLength, options.RouterTopK, options.ModelDimension, options.FeedForwardDimension));
        Assert.Equal((4, 3, 0.2, 0.2), (options.NumHeads, options.NumLayers, options.Dropout, options.AttentionDropout));
        Assert.Equal(1e-4, options.LearningRate);
        Assert.False(options.UseInstanceNormalization);
        Assert.True(options.UsePreNorm);
    }

    [Fact]
    public void Routers_feed_forward_width_and_embedding_norm_size_the_network()
    {
        using var reference = Create();
        int Count(Action<CrossformerOptions<double>> change)
        {
            using var model = Create(change);
            model.Predict(Reference.Value.Input(0));
            return model.GetParameters().Length - reference.GetParameters().Length;
        }

        // 5 and 3 input segments and three decoder layers of 2 forecast segments: 14 segments, each with its routers.
        int width = Reference.Value.Setting("d_model");
        Assert.Equal(14 * width, Count(options => options.RouterTopK++));
        // Two perceptrons in each of the 5 two-stage attentions: a row, a column and a bias.
        Assert.Equal(5 * 2 * ((2 * width) + 1), Count(options => options.FeedForwardDimension++));
        Assert.Equal(-2 * width, Count(options => options.UsePreNorm = false));
    }

    [Fact]
    public void Each_dropout_reaches_training_only()
    {
        double Loss(double dropout, double attentionDropout)
        {
            using var model = Loaded(options => { options.Dropout = dropout; options.AttentionDropout = attentionDropout; });
            Reference.Value.AssertForecasts(model);
            model.Train(Reference.Value.Input(0), Reference.Value.Target(0));
            return model.GetLastLoss();
        }

        double none = Loss(0, 0);
        Assert.NotEqual(none, Loss(0.3, 0));
        Assert.NotEqual(none, Loss(0, 0.3));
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
        Assert.ThrowsAny<ArgumentException>(() => Create(options => options.RouterTopK = 0));
    }
}
