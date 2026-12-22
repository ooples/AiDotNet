using System;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.Diffusion;
using AiDotNet.Diffusion.Conditioning;
using AiDotNet.Diffusion.NoisePredictors;
using AiDotNet.Diffusion.TextToImage;
using AiDotNet.Diffusion.VAE;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.Engines.Optimization;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.UnitTests.Diffusion.Conditioning;
using AiDotNet.Training;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Diffusion.Published;

/// <summary>Caption training of the text-to-image models with several encoders, through the shared base class.</summary>
[Collection("FusedOptimizerGlobalState")]
public class CaptionTrainingTests
{
    private const int Length = 9;

    private static CLIPTextConditioner<double> Clip(int seed) => new(TextEncoderReference.Tokenizer(),
        options: new CLIPTextConditionerOptions
        {
            HiddenSize = 12, NumLayers = 2, NumHeads = 3, IntermediateSize = 16, ProjectionSize = 12, MaxSequenceLength = Length, Seed = seed,
        });

    private static StandardVAE<double> Vae(int latentChannels) => new(
        inputChannels: 3, latentChannels: latentChannels, baseChannels: 32, channelMultipliers: [1, 2],
        numResBlocksPerLevel: 1, latentScaleFactor: 0.2, seed: 3);

    private static (LatentDiffusionModelBase<double> Model, Func<string[], Tensor<double>> Tokenize) Sdxl()
    {
        CLIPTextConditioner<double> first = Clip(1), second = Clip(2);
        var model = new SDXLModel<double>(
            options: new SDXLOptions<double> { Seed = 5, LearningRate = 1e-3 },
            unet: new UNetNoisePredictor<double>(
                inputChannels: 4, outputChannels: 4, baseChannels: 32, channelMultipliers: [1, 2], numResBlocks: 1,
                attentionResolutions: [1], contextDim: 24, numHeads: 2, inputHeight: 8, seed: 3,
                addEmbeddingInputDim: 12 + (6 * SDXLModel<double>.AdditionTimeEmbedDim(128))),
            vae: Vae(4), conditioner1: first, conditioner2: second, crossAttentionDim: 24, seed: 3);
        return (model, captions =>
        {
            // The two encoders' ids side by side.
            Tensor<double> a = first.TokenizeBatch(captions), b = second.TokenizeBatch(captions);
            var ids = new Tensor<double>(new[] { captions.Length, 2 * Length });
            for (int row = 0; row < captions.Length; row++)
                for (int i = 0; i < Length; i++)
                {
                    ids[row, i] = a[row, i];
                    ids[row, Length + i] = b[row, i];
                }
            return ids;
        });
    }

    private static (LatentDiffusionModelBase<double> Model, Func<string[], Tensor<double>> Tokenize) StableDiffusion3()
    {
        // Without T5, whose columns are then zero, as the paper allows.
        var text = new TripleTextConditioner<double>(Clip(1), Clip(2), null, new TripleTextConditioner<double>.Widths(12, 12, 12, 12, 24), 4);
        var model = new StableDiffusion3Model<double>(
            options: new StableDiffusion3Options<double> { Seed = 5, LearningRate = 1e-3, UseT5 = false, T5SequenceLength = 4 },
            mmdit: new MMDiTNoisePredictor<double>(new MMDiTOptions
            {
                InputChannels = 16, NumLayers = 2, NumHeads = 2, HeadDimension = 4, ContextDimension = 24, PooledTextDimension = 24,
                SampleSize = 8, PositionTableSize = 8,
            }),
            vae: Vae(16), conditioner: text, seed: 3);
        return (model, text.TokenizeBatch);
    }

    private static double[] Train(string name, string[] captions, bool compile)
    {
        var original = TensorCodecOptions.Current;
        try
        {
            TensorCodecOptions.SetCurrent(new TensorCodecOptions { EnableCompilation = compile });
            CompiledTapeTrainingStep<double>.Invalidate();
            var (model, tokenize) = name == "SDXL" ? Sdxl() : StableDiffusion3();
            var images = StableDiffusionReference.Tensor("images", captions.Length, 3, 16, 16);
            // The later steps' captions differ from the first ones, so a compiled step that kept those would show.
            for (int step = 0; step < 3; step++)
                model.Train(tokenize(step == 0 ? captions : Enumerable.Reverse(captions).ToArray()), images);
            Assert.Equal(3, model.FusedTrainingStepCount + model.EagerTrainingStepCount);
            if (!compile) Assert.Equal(0, model.FusedTrainingStepCount);
            return ((NoisePredictorBase<double>)model.NoisePredictor).GetParameters().ToArray();
        }
        finally
        {
            TensorCodecOptions.SetCurrent(original);
            CompiledTapeTrainingStep<double>.Invalidate();
        }
    }

    private static double Distance(double[] a, double[] b)
    {
        Assert.Equal(a.Length, b.Length);
        return a.Zip(b, (x, y) => Math.Abs(x - y)).Max();
    }

    [Theory(Timeout = 600000)]
    [InlineData("SDXL")]
    [InlineData("SD3")]
    public async Task Train_ReadsTheCaptionsOfEveryEncoder_InBothPaths(string name)
    {
        await Task.Yield();
        var catAndDog = Train(name, new[] { "a cat", "the dog" }, compile: false);
        var seaAndSun = Train(name, new[] { "the sea", "a sun" }, compile: false);
        Assert.True(Distance(catAndDog, seaAndSun) > 1e-6, "the captions made no difference");

        double worst = Distance(catAndDog, Train(name, new[] { "a cat", "the dog" }, compile: true));
        // The compiled Adam takes its betas as float, which moves weights by a few 1e-8 a step.
        Assert.True(worst < 1e-5, $"compiled training is {worst:G3} away from the eager one");
    }

    [Fact]
    public void Sdxl_NeedsBothEncodersIds()
    {
        var (model, _) = Sdxl();
        var error = Assert.Throws<ArgumentException>(() => model.Train(
            Clip(1).TokenizeBatch(new[] { "a cat" }), StableDiffusionReference.Tensor("images", 1, 3, 16, 16)));
        Assert.Contains("followed by the second's", error.Message);
    }

    [Fact]
    public void ImagesWithoutCaptions_StillTrain()
    {
        var (model, _) = Sdxl();
        var images = StableDiffusionReference.Tensor("images", 2, 3, 16, 16);
        var before = model.NoisePredictor.GetParameters().ToArray();
        model.Train(images, images);
        Assert.True(Distance(before, model.NoisePredictor.GetParameters().ToArray()) > 1e-9);
    }
}
