using AiDotNet.Diffusion;
using AiDotNet.Diffusion.Control;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Diffusion.PaperFidelity;

/// <summary>
/// ControlNet-Lite: a reduced branch reading the latent and the control image, with zero convolutions into the U-Net's
/// skips and middle block.
/// </summary>
[Collection("FoundationScaleSerial")]
public class ControlNetLiteWiringTests : ControlWiringTestBase
{
    internal override DiffusionModelBase<float> CreateModel() =>
        new ControlNetLiteModel<float>(baseUNet: SmallControlParts.UNet(), vae: SmallControlParts.Vae(), seed: 42);

    internal override IParameterSource<float> ControlWeights(DiffusionModelBase<float> model) =>
        ((ControlNetLiteModel<float>)model).ControlNet;

    internal override Tensor<float> PredictWithControl(
        DiffusionModelBase<float> model, Tensor<float> latent, Tensor<float> control, double strength) =>
        ((ControlNetLiteModel<float>)model).PredictNoiseWithControl(latent, 10, null, control, strength);

    internal override Tensor<float> GenerateWithControl(DiffusionModelBase<float> model, Tensor<float> control) =>
        ((ControlNetLiteModel<float>)model).GenerateWithControl(
            "", control, width: 128, height: 128, numInferenceSteps: 1, guidanceScale: 1.0, seed: 7);

    internal override int[] LatentShape => new[] { 1, 4, 16, 16 };
    internal override int[] ControlShape => new[] { 1, 1, 128, 128 };

    [Fact]
    public void LiteBranch_IsMuchSmallerThanAFullControlNet()
    {
        var lite = (ControlNetLiteModel<float>)CreateModel();
        var full = ControlNetResidualInjectionTests.SmallModel();
        Assert.True(lite.ControlNet.ReadsLatent);
        // At this tiny width the shared control-image encoder (16..256 channels) is most of either branch; the Lite
        // branch still holds well under half of a full ControlNet, which also copies every residual and attention block.
        Assert.True(lite.ControlNet.ParameterCount * 2 < full.PrimaryControlNet.ParameterCount,
            $"Lite branch {lite.ControlNet.ParameterCount} vs ControlNet {full.PrimaryControlNet.ParameterCount}.");
    }
}

/// <summary>
/// ControlAR (Li et al. 2024): control tokens from the control image alone are fused into the generator's features
/// through zero-initialized projections.
/// </summary>
[Collection("FoundationScaleSerial")]
public class ControlARWiringTests : ControlWiringTestBase
{
    internal override DiffusionModelBase<float> CreateModel() =>
        new ControlARModel<float>(
            baseUNet: SmallControlParts.UNet(inputChannels: 16, outputChannels: 16), vae: SmallControlParts.Vae(16), seed: 42);

    internal override IParameterSource<float> ControlWeights(DiffusionModelBase<float> model) =>
        ((ControlARModel<float>)model).ControlNet;

    internal override Tensor<float> PredictWithControl(
        DiffusionModelBase<float> model, Tensor<float> latent, Tensor<float> control, double strength) =>
        ((ControlARModel<float>)model).PredictNoiseWithControl(latent, 10, null, control, strength);

    internal override Tensor<float> GenerateWithControl(DiffusionModelBase<float> model, Tensor<float> control) =>
        ((ControlARModel<float>)model).GenerateWithControl(
            "", control, width: 128, height: 128, numInferenceSteps: 1, guidanceScale: 1.0, seed: 7);

    internal override int[] LatentShape => new[] { 1, 16, 16, 16 };
    internal override int[] ControlShape => new[] { 1, 1, 128, 128 };

    [Fact]
    public void ControlTokens_DoNotReadTheLatent()
    {
        // ControlAR's control encoder sees only the control image: the residuals are the same for any latent.
        var model = (ControlARModel<float>)CreateModel();
        SetTrainedLikeWeights(model);
        Assert.False(model.ControlNet.ReadsLatent);
        var hint = model.ControlNet.EncodeHint(Control(vertical: true));
        var (first, _) = model.ControlNet.ComputeResiduals(Latent(6), hint);
        var (second, _) = model.ControlNet.ComputeResiduals(Latent(7), hint);
        Assert.Equal(first[0].ToArray(), second[0].ToArray());
    }
}

/// <summary>
/// ControlNeXt (Peng et al. 2024): a light module's output, cross-normalized to the U-Net's features, is added after the
/// input convolution. The module is not zero-initialized, so it acts from the start and a scale of zero turns it off.
/// </summary>
[Collection("FoundationScaleSerial")]
public class ControlNeXtWiringTests : ControlWiringTestBase
{
    internal override DiffusionModelBase<float> CreateModel() =>
        new ControlNeXtModel<float>(baseUNet: SmallControlParts.UNet(), vae: SmallControlParts.Vae(), seed: 42);

    internal override IParameterSource<float> ControlWeights(DiffusionModelBase<float> model) =>
        ((ControlNeXtModel<float>)model).ControlNet;

    internal override Tensor<float> PredictWithControl(
        DiffusionModelBase<float> model, Tensor<float> latent, Tensor<float> control, double strength) =>
        ((ControlNeXtModel<float>)model).PredictNoiseWithControl(latent, 10, null, control, strength);

    internal override Tensor<float> GenerateWithControl(DiffusionModelBase<float> model, Tensor<float> control) =>
        ((ControlNeXtModel<float>)model).GenerateWithControl(
            "", control, width: 128, height: 128, numInferenceSteps: 1, guidanceScale: 1.0, seed: 7);

    [Theory]
    [InlineData(null, 0, 20)]
    [InlineData(null, 3, 3)]
    [InlineData(2, 3, 2)]
    public void GenerateWithControl_TakesTheCallsStepsThenTheOptionsThenThePublished(int? requested, int inOptions, int expected)
    {
        var model = new ControlNeXtModel<float>(
            options: new DiffusionModelOptions<float> { DefaultInferenceSteps = inOptions },
            baseUNet: SmallControlParts.UNet(), vae: SmallControlParts.Vae(), seed: 42);
        model.GenerateWithControl("", Control(vertical: true), width: 128, height: 128,
            numInferenceSteps: requested, guidanceScale: 1.0, seed: 7);
        Assert.Equal(expected, model.Scheduler.Timesteps.Length);
    }

    internal override int[] LatentShape => new[] { 1, 4, 16, 16 };
    internal override int[] ControlShape => new[] { 1, 1, 128, 128 };
    internal override bool ZeroInitialized => false;

    [Fact]
    public void CrossNormalization_MatchesTheFeatureStatistics()
    {
        // c' = (c - mean(c)) * std(x) / std(c) + mean(x): the added control has the U-Net features' mean and spread.
        var features = Random(new[] { 1, 2, 4, 4 }, seed: 8);
        var control = Random(new[] { 1, 2, 4, 4 }, seed: 9);
        var sum = ControlNeXtModule<float>.AddCrossNormalized(features, control, 1.0).ToArray();
        var x = features.ToArray();
        var added = new double[x.Length];
        for (int i = 0; i < x.Length; i++) added[i] = sum[i] - x[i];

        static (double Mean, double Std) Stats(System.Collections.Generic.IReadOnlyList<double> v)
        {
            double mean = 0;
            foreach (var a in v) mean += a;
            mean /= v.Count;
            double squares = 0;
            foreach (var a in v) squares += (a - mean) * (a - mean);
            return (mean, System.Math.Sqrt(squares / (v.Count - 1)));
        }

        var expected = Stats(System.Array.ConvertAll(x, v => (double)v));
        var actual = Stats(added);
        Assert.Equal(expected.Mean, actual.Mean, 4);
        Assert.Equal(expected.Std, actual.Std, 4);
    }
}
