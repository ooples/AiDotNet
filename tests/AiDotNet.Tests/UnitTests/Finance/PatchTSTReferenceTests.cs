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
/// PatchTST against the official yuqinie98/PatchTST network, with its norms after and before each sublayer
/// (tools/reference-data/patchtst_reference.py).
/// </summary>
public class PatchTSTReferenceTests
{
    private static readonly Lazy<ForecastReference> PostNorm = new(() => new ForecastReference("patchtst_reference.json"));
    private static readonly Lazy<ForecastReference> PreNorm = new(() => new ForecastReference("patchtst_prenorm_reference.json"));

    private static ForecastReference Reference(bool preNorm) => preNorm ? PreNorm.Value : PostNorm.Value;

    private static PatchTST<double> Create(bool preNorm = false, Action<PatchTSTOptions<double>>? change = null)
    {
        var r = Reference(preNorm);
        var options = new PatchTSTOptions<double>
        {
            SequenceLength = r.Setting("seq_len"),
            PredictionHorizon = r.Setting("pred_len"),
            NumFeatures = r.Setting("enc_in"),
            PatchSize = r.Setting("patch_len"),
            Stride = r.Setting("stride"),
            ModelDimension = r.Setting("d_model"),
            NumHeads = r.Setting("n_heads"),
            FeedForwardDimension = r.Setting("d_ff"),
            NumLayers = r.Setting("e_layers"),
            Dropout = 0,
            UsePreNorm = preNorm,
            LearningRate = r.LearningRate,
            Seed = 3,
        };
        change?.Invoke(options);
        return new PatchTST<double>(new NeuralNetworkArchitecture<double>(InputType.TwoDimensional, NeuralNetworkTaskType.Regression,
            inputHeight: options.SequenceLength, inputWidth: options.NumFeatures, outputSize: options.PredictionHorizon), options: options);
    }

    private static PatchTST<double> Loaded(bool preNorm = false, Action<PatchTSTOptions<double>>? change = null)
    {
        var model = Create(preNorm, change);
        Reference(preNorm).LoadInto(model);
        return model;
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void Forecasts_match_the_reference(bool preNorm)
    {
        using var model = Loaded(preNorm);
        Reference(preNorm).AssertForecasts(model);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void Gradients_match_the_reference(bool preNorm)
    {
        using var model = Loaded(preNorm);
        Reference(preNorm).AssertGradients(model);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void Adam_steps_match_the_reference(bool preNorm)
    {
        // The running statistics of the batch normalizations are among the compared state.
        using var model = Loaded(preNorm);
        Reference(preNorm).AssertTraining(model);
    }

    [Fact]
    public void A_saved_or_cloned_model_forecasts_the_same()
    {
        using var model = Loaded();
        using var fresh = Create();
        PostNorm.Value.AssertSaving(model, fresh);
    }

    [Fact]
    public void Defaults_are_the_papers()
    {
        var options = new PatchTSTOptions<double>();
        Assert.Equal((3, 16, 128, 256), (options.NumLayers, options.NumHeads, options.ModelDimension, options.FeedForwardDimension));
        Assert.Equal((16, 8, 0.2, 0.0), (options.PatchSize, options.Stride, options.Dropout, options.AttentionDropout));
        Assert.Equal(1e-4, options.LearningRate);
        Assert.False(options.UsePreNorm);
    }

    [Fact]
    public void Each_dropout_reaches_training_only()
    {
        double Loss(double dropout, double attentionDropout)
        {
            using var model = Loaded(change: options => { options.Dropout = dropout; options.AttentionDropout = attentionDropout; });
            PostNorm.Value.AssertForecasts(model);
            model.Train(PostNorm.Value.Input(0), PostNorm.Value.Target(0));
            return model.GetLastLoss();
        }

        double none = Loss(0, 0);
        Assert.NotEqual(none, Loss(0.3, 0));
        Assert.NotEqual(none, Loss(0, 0.3));
    }

    [Fact]
    public void The_loss_of_the_options_is_trained()
    {
        double Loss(LossChoice choice)
        {
            using var model = Loaded(change: options =>
            {
                if (choice == LossChoice.Absolute) options.LossFunction = new MeanAbsoluteErrorLoss<double>();
            });
            model.Train(PostNorm.Value.Input(0), PostNorm.Value.Target(0));
            return model.GetLastLoss();
        }

        Assert.NotEqual(Loss(LossChoice.Squared), Loss(LossChoice.Absolute));
    }

    private enum LossChoice { Squared, Absolute }

    [Fact]
    public void Every_row_of_a_batch_is_forecast_further_by_itself()
    {
        using var model = Loaded();
        var r = PostNorm.Value;
        var input = r.Input(0);
        int batch = input.Shape[0], length = input.Shape[1] * input.Shape[2], steps = (2 * r.Setting("pred_len")) + 1;
        double[] together = model.AutoregressiveForecast(input, steps).ToArray();
        double[] apart = Enumerable.Range(0, batch).SelectMany(row => model.AutoregressiveForecast(
            new Tensor<double>(new[] { 1, input.Shape[1], input.Shape[2] },
                new Vector<double>(input.ToArray().Skip(row * length).Take(length).ToArray())), steps).ToArray()).ToArray();
        ForecastReference.AssertClose("rows", apart, together, 1e-9);
    }

    [Fact]
    public void Unusable_input_and_options_are_refused()
    {
        using var model = Create();
        Assert.ThrowsAny<ArgumentException>(() => model.Predict(new Tensor<double>(new[] { 1, PostNorm.Value.Setting("seq_len") + 1, 3 })));
        Assert.ThrowsAny<ArgumentException>(() => Create(change: options => options.Dropout = 1));
        Assert.ThrowsAny<ArgumentException>(() => Create(change: options => options.FeedForwardDimension = 0));
    }
}
