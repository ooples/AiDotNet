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
/// iTransformer against the official thuml/iTransformer network, instance normalization included
/// (tools/reference-data/itransformer_reference.py).
/// </summary>
public class ITransformerReferenceTests
{
    private static readonly Lazy<ForecastReference> Reference = new(() => new ForecastReference("itransformer_reference.json"));

    private static ITransformer<double> Create(Action<ITransformerOptions<double>>? change = null)
    {
        var r = Reference.Value;
        var options = new ITransformerOptions<double>
        {
            SequenceLength = r.Setting("seq_len"),
            PredictionHorizon = r.Setting("pred_len"),
            NumFeatures = r.Setting("enc_in"),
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
        return new ITransformer<double>(new NeuralNetworkArchitecture<double>(InputType.TwoDimensional, NeuralNetworkTaskType.Regression,
            inputHeight: options.SequenceLength, inputWidth: options.NumFeatures, outputSize: options.PredictionHorizon), options: options);
    }

    private static ITransformer<double> Loaded(Action<ITransformerOptions<double>>? change = null)
    {
        var model = Create(change);
        Reference.Value.LoadInto(model, Assert.IsType<InvertedTransformerNetwork<double>>(Assert.Single(model.Layers)).NamedTensors);
        return model;
    }

    [Fact]
    public void Forecasts_match_the_reference()
    {
        using var model = Loaded();
        Assert.Equal(Reference.Value.ParameterCount, model.GetParameters().Length);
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
        var options = new ITransformerOptions<double>();
        Assert.False(options.UsePreNorm);
        Assert.Equal(0.1, options.Dropout);
        Assert.Equal(0.1, options.AttentionDropout);
        Assert.Equal(512, options.FeedForwardDimension);
    }

    [Fact]
    public void The_position_of_the_norms_changes_the_forecast()
    {
        using var reference = Loaded();
        using var preNorm = Loaded(options => options.UsePreNorm = true);
        var input = Reference.Value.Input(0);
        Assert.NotEqual(reference.Predict(input).ToArray(), preNorm.Predict(input).ToArray());
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void Only_attention_across_variables_lets_one_series_change_another(bool attention)
    {
        using var model = Create(options => options.UseChannelAttention = attention);
        int features = Reference.Value.Setting("enc_in");
        var input = Reference.Value.Input(0);
        double[] changed = input.ToArray();
        // The last series only, and not by a mere scaling, which instance normalization removes.
        for (int i = features - 1; i < changed.Length; i += features) changed[i] = Math.Cos(i * i);
        double[] First(Tensor<double> x) => model.Predict(x).ToArray().Where((_, i) => i % features == 0).ToArray();
        double[] before = First(input);
        double[] after = First(new Tensor<double>(input.Shape.ToArray(), new Vector<double>(changed)));
        double difference = before.Zip(after, (a, b) => Math.Abs(a - b)).Max();
        Assert.True(attention ? difference > 1e-6 : difference < 1e-12, $"attention {attention}: {difference}");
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
    public void The_loss_of_the_options_is_trained()
    {
        using var model = Loaded(options => options.LossFunction = new MeanAbsoluteErrorLoss<double>());
        var target = Reference.Value.Target(0);
        double expected = model.Predict(Reference.Value.Input(0)).ToArray().Zip(target.ToArray(), (a, b) => Math.Abs(a - b)).Average();
        model.Train(Reference.Value.Input(0), target);
        Assert.Equal(expected, model.GetLastLoss(), 9);
    }

    [Fact]
    public void Unusable_input_and_options_are_refused()
    {
        using var model = Create();
        Assert.ThrowsAny<ArgumentException>(() => model.Predict(new Tensor<double>(new[] { 1, Reference.Value.Setting("seq_len") + 1, 3 })));
        Assert.ThrowsAny<ArgumentException>(() => Create(options => options.Dropout = 1));
        Assert.ThrowsAny<ArgumentException>(() => Create(options => options.FeedForwardDimension = 0));
    }
}
