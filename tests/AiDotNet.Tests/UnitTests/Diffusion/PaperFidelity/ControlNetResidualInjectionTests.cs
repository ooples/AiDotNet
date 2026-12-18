using System.Linq;
using AiDotNet.Diffusion.Control;
using AiDotNet.Diffusion.NoisePredictors;
using AiDotNet.Diffusion.VAE;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Diffusion.PaperFidelity;

/// <summary>
/// ControlNet (Zhang et al. 2023, sections 3.2-3.3): a trainable copy of the U-Net encoder reads the noisy latent, the
/// timestep, the text and the control image, and its zero-convolution outputs are added to the locked U-Net's skip
/// connections and middle block. The control therefore acts inside the U-Net, through every decoder level.
/// </summary>
[Collection("FoundationScaleSerial")]
public class ControlNetResidualInjectionTests
{
    internal static ControlNetModel<float> SmallModel() =>
        new(
            baseUNet: new UNetNoisePredictor<float>(
                inputChannels: 4, outputChannels: 4, baseChannels: 32,
                channelMultipliers: new[] { 1, 2 }, numResBlocks: 1,
                attentionResolutions: new[] { 1 }, contextDim: 768, numHeads: 4, inputHeight: 16,
                seed: 42),
            vae: new StandardVAE<float>(
                inputChannels: 3, latentChannels: 4, baseChannels: 16,
                channelMultipliers: new[] { 1, 2 }, numResBlocksPerLevel: 1, seed: 42),
            seed: 42);

    /// <summary>
    /// Moves every weight of the model away from its initial value, as training would: the zero convolutions become
    /// non-zero while the other layers keep the scale of their initialization.
    /// </summary>
    internal static void SetTrainedLikeWeights<TModel>(TModel model) where TModel : AiDotNet.Diffusion.DiffusionModelBase<float>
    {
        var current = model.GetParameters();
        var values = new float[current.Length];
        for (int i = 0; i < values.Length; i++)
            values[i] = current[i] + 0.05f * (float)System.Math.Sin(i * 0.37 + 1.0);
        model.SetParameters(new Vector<float>(values));
    }

    internal static Tensor<float> EdgeMap(int size, bool vertical)
    {
        var map = new Tensor<float>(new[] { 1, 1, size, size });
        for (int y = 0; y < size; y++)
            for (int x = 0; x < size; x++)
                map[0, 0, y, x] = ((vertical ? x : y) % 16) < 2 ? 1f : 0f;
        return map;
    }

    [Fact]
    public void TrainedControlBranch_ChangesTheGeneratedImage()
    {
        // The control branch is part of the model: its weights are the model's weights. Before the fix it was not
        // registered, so setting the model's parameters left its zero convolutions at zero and no control image could
        // change anything.
        var model = SmallModel();
        SetTrainedLikeWeights(model);

        var vertical = model.GenerateWithControl(
            "", EdgeMap(128, vertical: true), width: 128, height: 128, numInferenceSteps: 1, guidanceScale: 1.0, seed: 7);
        var horizontal = model.GenerateWithControl(
            "", EdgeMap(128, vertical: false), width: 128, height: 128, numInferenceSteps: 1, guidanceScale: 1.0, seed: 7);

        Assert.All(vertical.ToArray(), v => Assert.True(!float.IsNaN(v) && !float.IsInfinity(v)));
        Assert.All(horizontal.ToArray(), v => Assert.True(!float.IsNaN(v) && !float.IsInfinity(v)));
        double largest = 0;
        var a = vertical.ToArray();
        var b = horizontal.ToArray();
        for (int i = 0; i < a.Length; i++) largest = System.Math.Max(largest, System.Math.Abs(a[i] - b[i]));
        Assert.True(largest > 1e-6, "Two different control images produced the same image.");
    }

    private static Tensor<float> Latent(int seed)
    {
        var latent = new Tensor<float>(new[] { 1, 4, 16, 16 });
        var random = new System.Random(seed);
        for (int c = 0; c < 4; c++)
            for (int y = 0; y < 16; y++)
                for (int x = 0; x < 16; x++)
                    latent[0, c, y, x] = (float)(random.NextDouble() * 2 - 1);
        return latent;
    }

    private static float[] Difference(Tensor<float> a, Tensor<float> b)
    {
        var x = a.ToArray();
        var y = b.ToArray();
        Assert.Equal(x.Length, y.Length);
        var d = new float[x.Length];
        for (int i = 0; i < x.Length; i++) d[i] = x[i] - y[i];
        return d;
    }

    private static double LargestGap(float[] a, float[] b)
    {
        double largest = 0;
        for (int i = 0; i < a.Length; i++) largest = System.Math.Max(largest, System.Math.Abs(a[i] - b[i]));
        return largest;
    }

    [Fact]
    public void UntrainedControlNet_LeavesThePredictionUnchanged()
    {
        // Zero convolutions start at zero (section 3.2), so before training the control adds exactly nothing.
        var model = SmallModel();
        var latent = Latent(1);
        var plain = model.NoisePredictor.PredictNoise(latent, 10, null).ToArray();
        var controlled = model.PredictNoiseWithControl(latent, 10, null, EdgeMap(128, vertical: true)).ToArray();
        Assert.Equal(plain, controlled);
    }

    [Fact]
    public void UntrainedControlNet_OnAPretrainedUNet_LeavesThePredictionExactlyUnchanged()
    {
        // With a fresh U-Net the output convolution is zero, so any two paths agree trivially. With the U-Net moved off
        // its initialization, the controlled path must still equal the U-Net's own prediction bit for bit: it runs the
        // U-Net in the same inference mode, and the zero convolutions add exactly zero (section 3.2).
        var model = SmallModel();
        ControlWiringTestBase.SetPretrainedBase(model);
        var latent = Latent(11);
        var plain = model.NoisePredictor.PredictNoise(latent, 10, null).ToArray();
        Assert.Contains(plain, v => v != 0f);

        var controlled = model.PredictNoiseWithControl(latent, 10, null, EdgeMap(128, vertical: true)).ToArray();

        Assert.Equal(plain, controlled);
    }

    [Fact]
    public void Residuals_HaveTheShapesOfTheUNetsSkipFeatures()
    {
        // The residuals land on intermediate U-Net activations: one per skip connection plus the middle block, each
        // with that feature's channels and resolution, not the output's.
        var model = SmallModel();
        var unet = Assert.IsType<UNetNoisePredictor<float>>(model.NoisePredictor);
        var branch = model.PrimaryControlNet;
        var hint = branch.EncodeHint(EdgeMap(128, vertical: true));
        Assert.Equal(new[] { 1, 32, 16, 16 }, hint.Shape.ToArray());

        var (skips, middle) = branch.ComputeResiduals(unet, Latent(2), 10, null, hint);

        // diffusers' down_block_res_samples for two levels of one residual block each: the input convolution (32 at
        // 16x16), the level-0 residual block (32 at 16x16), the downsampler (32 at 8x8) and the level-1 residual block
        // (64 at 8x8); the middle block is 64 at 8x8.
        Assert.Equal(4, skips.Count);
        Assert.Equal(new[] { 1, 32, 16, 16 }, skips[0].Shape.ToArray());
        Assert.Equal(new[] { 1, 32, 16, 16 }, skips[1].Shape.ToArray());
        Assert.Equal(new[] { 1, 32, 8, 8 }, skips[2].Shape.ToArray());
        Assert.Equal(new[] { 1, 64, 8, 8 }, skips[3].Shape.ToArray());
        Assert.Equal(new[] { 1, 64, 8, 8 }, middle.Shape.ToArray());
    }

    [Fact]
    public void ControlEffect_DependsOnTheNoisyLatent_SoItIsNotAnOutputOffset()
    {
        // Injected into the U-Net, the control's effect passes through the decoder together with the latent's own
        // features. An offset added to the output would be the same for every latent.
        var model = SmallModel();
        SetTrainedLikeWeights(model);
        var vertical = EdgeMap(128, vertical: true);
        var horizontal = EdgeMap(128, vertical: false);

        float[] Effect(Tensor<float> latent) => Difference(
            model.PredictNoiseWithControl(latent, 10, null, vertical),
            model.PredictNoiseWithControl(latent, 10, null, horizontal));

        var first = Effect(Latent(3));
        var second = Effect(Latent(4));
        Assert.All(first, v => Assert.True(!float.IsNaN(v) && !float.IsInfinity(v)));
        Assert.True(LargestGap(first, new float[first.Length]) > 1e-6, "The control image had no effect.");
        Assert.True(LargestGap(first, second) > 1e-6, "The control effect was identical for two different latents.");
    }

    [Fact]
    public void ControlEffect_IsNotLinearInTheStrength()
    {
        // The residuals scale linearly, but they enter the decoder's nonlinear blocks: twice the strength does not give
        // twice the change in the prediction, as it would if the control were added to the output.
        var model = SmallModel();
        SetTrainedLikeWeights(model);
        var latent = Latent(5);
        var edges = EdgeMap(128, vertical: true);
        var plain = model.NoisePredictor.PredictNoise(latent, 10, null);

        var once = Difference(model.PredictNoiseWithControl(latent, 10, null, edges, strength: 1.0), plain);
        var twice = Difference(model.PredictNoiseWithControl(latent, 10, null, edges, strength: 2.0), plain);
        var doubled = new float[once.Length];
        for (int i = 0; i < once.Length; i++) doubled[i] = 2 * once[i];

        Assert.True(LargestGap(twice, doubled) > 1e-6, "The control acted as a linear output offset.");
    }

    [Fact]
    public void Clone_CarriesTheControlNetWeights()
    {
        var model = SmallModel();
        SetTrainedLikeWeights(model);
        var clone = Assert.IsType<ControlNetModel<float>>(model.Clone());

        Assert.Equal(model.GetParameters().ToArray(), clone.GetParameters().ToArray());
        Assert.Equal(model.PrimaryControlNet.GetParameters().ToArray(), clone.PrimaryControlNet.GetParameters().ToArray());
        var latent = Latent(6);
        var edges = EdgeMap(128, vertical: true);
        Assert.Equal(
            model.PredictNoiseWithControl(latent, 10, null, edges).ToArray(),
            clone.PredictNoiseWithControl(latent, 10, null, edges).ToArray());
    }

    [Fact]
    public void SerializeRoundTrip_CarriesTheControlNetWeights()
    {
        var model = SmallModel();
        SetTrainedLikeWeights(model);
        var restored = SmallModel();

        restored.Deserialize(model.Serialize());

        Assert.Equal(model.PrimaryControlNet.GetParameters().ToArray(), restored.PrimaryControlNet.GetParameters().ToArray());
        var latent = Latent(7);
        var edges = EdgeMap(128, vertical: true);
        Assert.Equal(
            model.PredictNoiseWithControl(latent, 10, null, edges).ToArray(),
            restored.PredictNoiseWithControl(latent, 10, null, edges).ToArray());
    }

    private static void AssertCopiesTheUNet(ControlNetBranch<float> branch)
    {
        var pairs = branch.CopiedLayers();
        Assert.NotEmpty(pairs);
        foreach (var (source, copy) in pairs)
        {
            var expected = source.GetParameters().ToArray();
            Assert.NotEmpty(expected);
            Assert.Equal(expected, copy.GetParameters().ToArray());
        }
    }

    private static void AssertZeroConvolutionsAreZero(ControlNetBranch<float> branch)
    {
        foreach (var conv in branch.ZeroConvolutions.Append(branch.MiddleZeroConvolution))
            Assert.All(conv.GetParameters().ToArray(), v => Assert.Equal(0f, v));
    }

    [Fact]
    public void FreshControlNet_StartsAsACopyOfTheUNetsEncoder_WithZeroConvolutionsAtZero()
    {
        // Section 3.2: the trainable copy is the locked U-Net's encoder and middle block with its weights, not a fresh
        // draw, and the zero convolutions start at zero. Construction takes no copy (it would materialize the U-Net);
        // the first use does.
        var model = SmallModel();
        var branch = model.PrimaryControlNet;
        Assert.False(branch.IsInitialized);

        model.PredictNoiseWithControl(Latent(8), 10, null, EdgeMap(128, vertical: true));

        Assert.True(branch.IsInitialized);
        AssertCopiesTheUNet(branch);
        AssertZeroConvolutionsAreZero(branch);
    }

    [Fact]
    public void FreshControlNet_PredictsWhatTheUNetPredicts()
    {
        var model = SmallModel();
        var latent = Latent(9);
        var controlled = model.PredictNoiseWithControl(latent, 10, null, EdgeMap(128, vertical: false)).ToArray();
        var plain = model.NoisePredictor.PredictNoise(latent, 10, null).ToArray();

        AssertCopiesTheUNet(model.PrimaryControlNet);
        Assert.Equal(plain, controlled);
    }

    [Fact]
    public void Copy_TakesTheUNetsWeightsAsLoaded_WhenTheBranchIsFirstUsed()
    {
        // A pretrained U-Net loaded after construction is what the copy starts from, which is why the copy waits for
        // first use instead of reading the U-Net's initial weights at construction.
        var model = SmallModel();
        var unet = Assert.IsType<UNetNoisePredictor<float>>(model.NoisePredictor);
        var weights = unet.GetParameters();
        var loaded = new float[weights.Length];
        for (int i = 0; i < loaded.Length; i++) loaded[i] = weights[i] + 0.01f * (float)System.Math.Cos(i * 0.13);
        unet.SetParameters(new Vector<float>(loaded));

        var branch = model.PrimaryControlNet;
        branch.GetParameters();

        AssertCopiesTheUNet(branch);
        var (source, copy) = branch.CopiedLayers()[0];
        Assert.NotEqual(weights.ToArray().Take(source.GetParameters().Length).ToArray(), copy.GetParameters().ToArray());
    }

    [Fact]
    public void GivenWeights_AreNotReplacedByTheCopy()
    {
        // A checkpoint restored into the branch before its first use is the branch's state; the copy must not
        // overwrite it later.
        var model = SmallModel();
        var branch = model.PrimaryControlNet;
        var given = new float[branch.ParameterCount];
        for (int i = 0; i < given.Length; i++) given[i] = 0.02f * (float)System.Math.Sin(i * 0.29 + 0.5);
        branch.SetParameters(new Vector<float>(given));

        model.PredictNoiseWithControl(Latent(10), 10, null, EdgeMap(128, vertical: true));

        Assert.Equal(given, branch.GetParameters().ToArray());
    }

    [Fact]
    public void AdditionalControlTypes_EachGetTheirOwnControlNet()
    {
        var single = SmallModel();
        var multi = new ControlNetModel<float>(
            baseUNet: new UNetNoisePredictor<float>(
                inputChannels: 4, outputChannels: 4, baseChannels: 32,
                channelMultipliers: new[] { 1, 2 }, numResBlocks: 1,
                attentionResolutions: new[] { 1 }, contextDim: 768, numHeads: 4, inputHeight: 16,
                seed: 42),
            vae: new StandardVAE<float>(
                inputChannels: 3, latentChannels: 4, baseChannels: 16,
                channelMultipliers: new[] { 1, 2 }, numResBlocksPerLevel: 1, seed: 42),
            controlType: ControlType.Canny,
            additionalControlTypes: new[] { ControlType.Depth },
            seed: 42);

        // Depth maps are single-channel like edge maps, so the second ControlNet is the same size as the first.
        Assert.Equal(single.ParameterCount + single.PrimaryControlNet.ParameterCount, multi.ParameterCount);
        Assert.Throws<System.ArgumentException>(() => multi.GenerateWithMultiControl(
            "", new[] { EdgeMap(128, true) }, new[] { ControlType.Pose }, width: 128, height: 128, numInferenceSteps: 1));
    }
}
