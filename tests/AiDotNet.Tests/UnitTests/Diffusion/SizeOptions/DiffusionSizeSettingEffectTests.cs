using AiDotNet.Diffusion.Audio;
using AiDotNet.Diffusion.Control;
using AiDotNet.Diffusion.NoisePredictors;
using AiDotNet.Diffusion.SuperResolution;
using AiDotNet.Diffusion.TextToImage;
using AiDotNet.Diffusion.ThreeD;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Diffusion.SizeOptions;

/// <summary>
/// Every size setting a model reads must change the network it builds (or be reported as built), and must be fixed
/// when the model is constructed.
/// </summary>
public class DiffusionSizeSettingEffectTests
{
    private static DiffusionModelOptions<float> SmallDiT() => new()
    {
        NoisePredictor = new DiffusionNoisePredictorOptions { HiddenSize = 64, NumLayers = 1, NumHeads = 2 },
        Vae = new DiffusionVaeOptions { BaseChannels = 32, NumResBlocksPerLevel = 1 },
    };

    [Fact]
    public void SizeOptions_AreModelOptions_AndCopiesKeepTheSeed()
    {
        var predictor = new DiffusionNoisePredictorOptions { Seed = 7, BaseChannels = 32 };
        var vae = new DiffusionVaeOptions { Seed = 8, BaseChannels = 16 };
        var encoder = new DiffusionImageEncoderOptions { Seed = 9, HiddenSize = 64 };

        var predictorCopy = new DiffusionNoisePredictorOptions(predictor);
        var vaeCopy = new DiffusionVaeOptions(vae);
        var encoderCopy = new DiffusionImageEncoderOptions(encoder);

        Assert.IsAssignableFrom<ModelOptions>(predictorCopy);
        Assert.Equal(7, predictorCopy.Seed);
        Assert.Equal(32, predictorCopy.BaseChannels);
        Assert.Equal(8, vaeCopy.Seed);
        Assert.Equal(16, vaeCopy.BaseChannels);
        Assert.Equal(9, encoderCopy.Seed);
        Assert.Equal(64, encoderCopy.HiddenSize);
    }

    [Fact]
    public void StableAudio_MetadataReportsTheConfiguredPredictor()
    {
        using var model = new StableAudioModel<float>(options: SmallDiT());

        var properties = model.GetModelMetadata().Properties;

        Assert.Equal(64, properties["hidden_dim"]);
        Assert.Equal(1, properties["num_transformer_layers"]);
        Assert.Equal(2, properties["num_attention_heads"]);
    }

    [Fact]
    public void Udio_MetadataReportsTheConfiguredPredictor()
    {
        using var model = new UdioModel<float>(options: SmallDiT());

        var properties = model.GetModelMetadata().Properties;

        Assert.Equal(64, properties["hidden_dim"]);
        Assert.Equal(1, properties["num_layers"]);
        Assert.Equal(2, properties["num_heads"]);
    }

    [Fact]
    public void SizeSettings_ChangedAfterConstruction_DoNotChangeComponentsBuiltLater()
    {
        // UdioModel builds its predictor on first use; the sizes must be the ones it was constructed with.
        var options = SmallDiT();
        using var model = new UdioModel<float>(options: options);

        options.NoisePredictor.HiddenSize = 128;
        options.NoisePredictor.NumHeads = 4;

        var predictor = Assert.IsType<DiTNoisePredictor<float>>(model.NoisePredictor);
        Assert.Equal(64, predictor.HiddenSize);
        Assert.Equal(2, predictor.NumHeads);
    }

    [Fact]
    public void ImageEncoder_HeadCountChangesTheEncoding()
    {
        // Attention parameters do not depend on the head count, so two encoders with the same weights and different
        // head counts have the same parameter count and must still compute different features.
        var twoHeads = new ImageEncoder<float>(imageSize: 32, patchSize: 16, embedDim: 32, numLayers: 1, numHeads: 2, seed: 1);
        var eightHeads = new ImageEncoder<float>(imageSize: 32, patchSize: 16, embedDim: 32, numLayers: 1, numHeads: 8, seed: 1);
        Assert.Equal(twoHeads.ParameterCount, eightHeads.ParameterCount);
        Assert.Equal(2, twoHeads.NumHeads);
        Assert.Equal(8, eightHeads.NumHeads);

        var weights = twoHeads.GetParameters();
        var random = new Random(3);
        for (int i = 0; i < weights.Length; i++)
            weights[i] = (float)(random.NextDouble() - 0.5);
        twoHeads.SetParameters(weights);
        eightHeads.SetParameters(weights);

        var image = new Tensor<float>(new[] { 1, 3, 32, 32 });
        for (int i = 0; i < image.Length; i++)
            image[i] = (float)random.NextDouble();

        var a = twoHeads.Encode(image);
        var b = eightHeads.Encode(image);
        Assert.Equal(a.Shape.ToArray(), b.Shape.ToArray());
        float maxDifference = 0f;
        for (int i = 0; i < a.Length; i++)
            maxDifference = Math.Max(maxDifference, Math.Abs(a[i] - b[i]));
        Assert.True(maxDifference > 1e-4f, $"Two and eight heads gave the same features (max difference {maxDifference}).");
    }

    [Fact]
    public void ImageEncoder_RejectsAWidthTheHeadsDoNotDivide()
    {
        Assert.Throws<ArgumentException>(() =>
            new ImageEncoder<float>(imageSize: 32, patchSize: 16, embedDim: 30, numLayers: 1, numHeads: 4));
    }

    [Fact]
    public void MVDream_ForwardsTheConfiguredHeadCount()
    {
        var options = new DiffusionModelOptions<float>
        {
            NoisePredictor = new DiffusionNoisePredictorOptions { BaseChannels = 32, NumResBlocks = 1, NumHeads = 2 },
            Vae = new DiffusionVaeOptions { BaseChannels = 32, NumResBlocksPerLevel = 1 },
        };
        using var model = new MVDreamModel<float>(options: options);

        var unet = Assert.IsType<UNetNoisePredictor<float>>(model.NoisePredictor);
        Assert.Equal(2, unet.NumHeads);
    }

    [Fact]
    public void MultiViewUNet_DefaultsToEightHeads()
    {
        var unet = new MultiViewUNet<float>(inputChannels: 4, outputChannels: 4, baseChannels: 32, numViews: 2, contextDim: 32);

        Assert.Equal(8, unet.BaseUNet.NumHeads);
    }

    [Theory]
    [InlineData(1, 9)]
    [InlineData(2, 18)]
    public void UpscaleAVideo_TemporalDepthRepeatsEveryTemporalStage(int temporalLayers, int expectedModules)
    {
        var options = new DiffusionModelOptions<float>
        {
            NoisePredictor = new DiffusionNoisePredictorOptions
            {
                BaseChannels = 32,
                NumResBlocks = 1,
                NumHeads = 2,
                NumTemporalLayers = temporalLayers,
            },
            Vae = new DiffusionVaeOptions { BaseChannels = 32, NumResBlocksPerLevel = 1, NumTemporalLayers = 1 },
        };
        using var model = new UpscaleAVideoModel<float>(options: options);

        var predictor = Assert.IsType<VideoUNetPredictor<float>>(model.NoisePredictor);
        Assert.Equal(temporalLayers, predictor.NumTemporalLayers);
        Assert.Equal(expectedModules, predictor.TemporalModuleCount);
    }

    [Fact]
    public void PixArt_WithOptionsAndNoScheduler_UsesTheOptionsSchedule()
    {
        var options = SmallDiT();
        options.TrainTimesteps = 100;
        using var configured = new PixArtModel<float>(options: options);
        using var defaults = new PixArtModel<float>();

        Assert.Equal(100, configured.Scheduler.TrainTimesteps);
        Assert.Equal(1000, defaults.Scheduler.TrainTimesteps);
    }
}
