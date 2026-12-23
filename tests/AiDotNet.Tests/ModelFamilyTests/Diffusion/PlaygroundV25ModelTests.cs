using AiDotNet.Interfaces;
using AiDotNet.Diffusion.TextToImage;
using AiDotNet.Diffusion.NoisePredictors;
using AiDotNet.Diffusion.VAE;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;
using System.Threading.Tasks;
using Xunit;

namespace AiDotNet.Tests.ModelFamilyTests.Diffusion;

public class PlaygroundV25ModelTests : DiffusionModelTestBase<float>
{
    protected override int[] InputShape => [1, 4, 16, 16];
    protected override int[] OutputShape => [1, 4, 16, 16];

    protected override IDiffusionModel<float> CreateModel()
    {
        var unet = new UNetNoisePredictor<float>(
            inputChannels: 4, outputChannels: 4,
            baseChannels: 64, channelMultipliers: [1, 2, 4],
            numResBlocks: 1, attentionResolutions: [1, 2],
            contextDim: 0, numHeads: 4, inputHeight: 16, seed: 42);

        var vae = new StandardVAE<float>(
            inputChannels: 3, latentChannels: 4,
            baseChannels: 32, channelMultipliers: [1, 2, 4],
            numResBlocksPerLevel: 1, latentScaleFactor: 0.18215, seed: 42);

        return new PlaygroundV25Model<float>(unet: unet, vae: vae, seed: 42);
    }

    /// <summary>
    /// The shared training check measures this model's own denoising loss, so it must still fail when training diverges.
    /// </summary>
    [ScaledFact(120000)]
    public async Task Training_ShouldReducePredictionError_FailsWhenTrainingDiverges()
        => await Assert.ThrowsAnyAsync<Xunit.Sdk.XunitException>(
            () => new WrongWayTraining().Training_ShouldReducePredictionError());

    // Every step moves the weights a thousand times as far as the real one, and in the opposite direction.
    private sealed class WrongWayTraining : PlaygroundV25ModelTests
    {
        protected override void TrainModel(IDiffusionModel<float> model, Tensor<float> input, Tensor<float> expectedOutput)
        {
            float[] before = model.GetParameters().ToArray();
            base.TrainModel(model, input, expectedOutput);
            float[] after = model.GetParameters().ToArray();
            for (int i = 0; i < after.Length; i++) after[i] = before[i] - 1000f * (after[i] - before[i]);
            model.SetParameters(new Vector<float>(after));
        }
    }
}
