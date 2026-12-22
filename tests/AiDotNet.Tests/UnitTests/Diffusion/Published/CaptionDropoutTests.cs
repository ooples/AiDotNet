using System;
using System.Linq;
using System.Runtime.Serialization;
using System.Threading.Tasks;
using AiDotNet.Diffusion;
using AiDotNet.Diffusion.Conditioning;
using AiDotNet.Diffusion.FastGeneration;
using AiDotNet.Diffusion.NoisePredictors;
using AiDotNet.Diffusion.TextToImage;
using AiDotNet.Diffusion.VAE;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.UnitTests.Diffusion.Conditioning;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Diffusion.Published;

/// <summary>The share of captions each text-to-image model drops while it trains, and the options that change it.</summary>
[Collection("FusedOptimizerGlobalState")]
public class CaptionDropoutTests
{
    [Theory]
    // Published rates.
    [InlineData(typeof(StableDiffusion15Model<double>), 0.1)]
    [InlineData(typeof(SDXLModel<double>), 0.1)]
    [InlineData(typeof(ImagenModel<double>), 0.1)]
    [InlineData(typeof(DallE2Model<double>), 0.5)]
    [InlineData(typeof(KandinskyModel<double>), 0.5)]
    [InlineData(typeof(EDiffIModel<double>), 0.25)]
    [InlineData(typeof(HunyuanDiTModel<double>), 0.2)]
    [InlineData(typeof(PixArtModel<double>), 0.1)]
    [InlineData(typeof(PixArtSigmaModel<double>), 0.1)]
    [InlineData(typeof(SANAModel<double>), 0.1)]
    [InlineData(typeof(LuminaT2XModel<double>), 0.1)]
    [InlineData(typeof(LuminaImage2Model<double>), 0.1)]
    [InlineData(typeof(OmniGenModel<double>), 0.1)]
    [InlineData(typeof(StableCascadeModel<double>), 0.05)]
    [InlineData(typeof(MeissonicModel<double>), 0.0)]
    [InlineData(typeof(MARModel<double>), 0.1)]
    [InlineData(typeof(OSDSModel<double>), 0.1)]
    // Sampled without guidance.
    [InlineData(typeof(PixArtDeltaModel<double>), 0.0)]
    [InlineData(typeof(SDTurboModel<double>), 0.0)]
    [InlineData(typeof(SDXLTurboModel<double>), 0.0)]
    [InlineData(typeof(SDXLLightningModel<double>), 0.0)]
    [InlineData(typeof(LatentConsistencyModel<double>), 0.0)]
    [InlineData(typeof(SANASprintModel<double>), 0.0)]
    [InlineData(typeof(ConsistencyModel<double>), 0.0)]
    [InlineData(typeof(ImprovedConsistencyModel<double>), 0.0)]
    [InlineData(typeof(EasyConsistencyModel<double>), 0.0)]
    [InlineData(typeof(MultiStepConsistencyModel<double>), 0.0)]
    [InlineData(typeof(FlowMapModel<double>), 0.0)]
    [InlineData(typeof(SwiftBrushModel<double>), 0.0)]
    [InlineData(typeof(SiDDiTModel<double>), 0.0)]
    [InlineData(typeof(SenseFlowModel<double>), 0.0)]
    // Distilled from another model and sampled with guidance.
    [InlineData(typeof(PCMModel<double>), 0.1)]
    // Our choice.
    [InlineData(typeof(StableDiffusion2Model<double>), 0.1)]
    [InlineData(typeof(KolorsModel<double>), 0.1)]
    public void Default_IsTheModelsOwnRate(Type type, double rate)
    {
        // The rate needs none of the model's layers, which are too large to build here.
#pragma warning disable SYSLIB0050
        var model = (LatentDiffusionModelBase<double>)FormatterServices.GetUninitializedObject(type);
#pragma warning restore SYSLIB0050
        GC.SuppressFinalize(model);
        Assert.Equal(rate, model.TrainingCaptionDropout);
    }

    private static CLIPTextConditioner<double> Clip() => new(TextEncoderReference.Tokenizer(),
        options: new CLIPTextConditionerOptions
        {
            HiddenSize = 12, NumLayers = 2, NumHeads = 3, IntermediateSize = 16, ProjectionSize = 12, MaxSequenceLength = 9, Seed = 1,
        });

    private static EDiffIModel<double> EDiffI(DiffusionModelOptions<double>? options, IConditioningModule<double>? conditioner = null) => new(
        options: options,
        unet: new UNetNoisePredictor<double>(
            inputChannels: 4, outputChannels: 4, baseChannels: 32, channelMultipliers: [1, 2], numResBlocks: 1,
            attentionResolutions: [1], contextDim: 12, numHeads: 2, inputHeight: 8, seed: 3),
        vae: new StandardVAE<double>(
            inputChannels: 3, latentChannels: 4, baseChannels: 32, channelMultipliers: [1, 2], numResBlocksPerLevel: 1,
            latentScaleFactor: 0.2, seed: 3),
        conditioner: conditioner, seed: 3);

    [Fact]
    public void Options_ReplaceTheRate()
    {
        Assert.Equal(0.7, EDiffI(new TextToImageOptions<double> { UnconditionalProbability = 0.7 }).TrainingCaptionDropout);
        Assert.Equal(0.0, EDiffI(new TextToImageOptions<double> { UnconditionalProbability = 0 }).TrainingCaptionDropout);
        Assert.Equal(0.25, EDiffI(new TextToImageOptions<double>()).TrainingCaptionDropout);
        Assert.Equal(0.25, EDiffI(new DiffusionModelOptions<double>()).TrainingCaptionDropout);
    }

    [Fact]
    public void EachEncoder_HasItsOwnRate()
    {
        var options = new EDiffIOptions<double> { ClipUnconditionalProbability = 0.3, T5UnconditionalProbability = 0.6 };
        Assert.Equal(0.3, EDiffI(options, Clip()).TrainingCaptionDropout);
        Assert.Equal(0.6, EDiffI(options).TrainingCaptionDropout);
        Assert.Equal(0.2, EDiffI(null, Clip()).TrainingCaptionDropout);

        options.UnconditionalProbability = 0.1;
        var error = Assert.Throws<InvalidOperationException>(() => EDiffI(options));
        Assert.Contains("one rate per text encoder", error.Message);
    }

    [Fact]
    public void Copies_KeepTheRates_AndRatesAreProbabilities()
    {
        var shared = new TextToImageOptions<double> { UnconditionalProbability = 0.4, LearningRate = 3e-4 };
        Assert.Equal((0.4, 3e-4), (new TextToImageOptions<double>(shared).UnconditionalProbability ?? -1, new TextToImageOptions<double>(shared).LearningRate));
        Assert.Equal(0.4, new SDXLOptions<double>(shared).UnconditionalProbability);
        var sd15 = new StableDiffusion15Options<double>(shared);
        Assert.Equal((0.4, new StableDiffusion15Options<double>().BetaStart), (sd15.UnconditionalProbability ?? -1, sd15.BetaStart));
        Assert.Null(new TextToImageOptions<double>(new DiffusionModelOptions<double>()).UnconditionalProbability);

        var hunyuan = new HunyuanDiTOptions<double>(new HunyuanDiTOptions<double>
        {
            ClipUnconditionalProbability = 0.3, T5UnconditionalProbability = 0.6,
        });
        Assert.Equal((0.3, 0.6), (hunyuan.ClipUnconditionalProbability, hunyuan.T5UnconditionalProbability));

        foreach (double wrong in new[] { -0.1, 1.1, double.NaN })
        {
            Assert.Throws<ArgumentOutOfRangeException>(() => shared.UnconditionalProbability = wrong);
            Assert.Throws<ArgumentOutOfRangeException>(() => hunyuan.ClipUnconditionalProbability = wrong);
            Assert.Throws<ArgumentOutOfRangeException>(() => hunyuan.T5UnconditionalProbability = wrong);
        }
    }

    [Fact(Timeout = 600000)]
    public async Task ARateOfOne_TrainsWithoutTheCaptions()
    {
        await Task.Yield();
        double[] Train(string caption, double rate)
        {
            var clip = Clip();
            var model = EDiffI(new TextToImageOptions<double> { UnconditionalProbability = rate, Seed = 5, LearningRate = 1e-3 }, clip);
            model.Train(clip.TokenizeBatch(new[] { caption }), StableDiffusionReference.Tensor("images", 1, 3, 16, 16));
            return ((NoisePredictorBase<double>)model.NoisePredictor).GetParameters().ToArray();
        }
        Assert.Equal(Train("a cat", 1), Train("the dog", 1));
        Assert.NotEqual(Train("a cat", 0), Train("the dog", 0));
        Assert.NotEqual(Train("a cat", 0), Train("a cat", 1));
    }
}
