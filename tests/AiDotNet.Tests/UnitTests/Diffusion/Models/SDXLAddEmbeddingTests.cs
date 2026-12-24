using AiDotNet.Diffusion.NoisePredictors;
using AiDotNet.Diffusion.Schedulers;
using AiDotNet.Diffusion.TextToImage;
using AiDotNet.Diffusion.VAE;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Diffusion.Models;

/// <summary>
/// Reference tests for SDXL's micro-conditioning (Podell et al., 2023, section 2.2; diffusers
/// <c>_get_add_time_ids</c>, <c>Timesteps(256, flip_sin_to_cos=True, downscale_freq_shift=0)</c> and the
/// <c>add_embedding</c> TimestepEmbedding whose output is added to the time embedding).
/// </summary>
public class SDXLAddEmbeddingTests
{
    // The add-embedding reads the pooled text (12 wide here, or 512 for the x4-upscaler CLIP) plus six 24-wide
    // Fourier embeddings of the micro-conditions (one fifth of the 128-wide time embedding).
    private static UNetNoisePredictor<double> SmallUNet(int pooledWidth = 12) => new UNetNoisePredictor<double>(
        inputChannels: 4, outputChannels: 4,
        baseChannels: 32, channelMultipliers: [1, 2],
        numResBlocks: 1, attentionResolutions: [1],
        contextDim: 0, numHeads: 2, inputHeight: 8, seed: 3,
        addEmbeddingInputDim: pooledWidth + (6 * SDXLModel<double>.AdditionTimeEmbedDim(128)));

    private static SDXLModel<double> SmallModel(UNetNoisePredictor<double> unet) => new SDXLModel<double>(
        unet: unet,
        vae: new StandardVAE<double>(
            inputChannels: 3, latentChannels: 4,
            baseChannels: 32, channelMultipliers: [1, 2],
            numResBlocksPerLevel: 1, latentScaleFactor: 0.18215, seed: 3),
        crossAttentionDim: 12,
        seed: 3);

    [Fact]
    public void MicroCondition_UsesHeightWidthOrderOfAddTimeIds()
    {
        var model = SmallModel(SmallUNet());
        // original 640x480 (w x h), crop (top 8, left 4), target 512x256.
        var ids = model.CreateMicroCondition(640, 480, 8, 4, 512, 256);
        Assert.Equal(new double[] { 480, 640, 8, 4, 256, 512 }, ids.ToArray());
    }

    [Fact]
    public void FourierEmbedConditions_MatchesFlippedSinusoidalTimestepProjection()
    {
        var conditions = new Tensor<double>(new[] { 1, 2 }, new Vector<double>(new double[] { 1024, 3 }));
        int dim = 8;
        var features = SDXLModel<double>.FourierEmbedConditions(conditions, dim);

        Assert.Equal(new[] { 1, 16 }, features.Shape.ToArray());
        int half = dim / 2;
        for (int c = 0; c < 2; c++)
        {
            double v = conditions[0, c];
            for (int i = 0; i < half; i++)
            {
                double frequency = Math.Exp(-Math.Log(10000.0) * i / half);
                Assert.Equal(Math.Cos(v * frequency), features[0, (c * dim) + i], 10);
                Assert.Equal(Math.Sin(v * frequency), features[0, (c * dim) + half + i], 10);
            }
        }
    }

    [Fact]
    public void FourierEmbedConditions_Half_FormsThePhasesInFullPrecision()
    {
        // Size conditions of 1024 give phases near 1024, which Half resolves only to 0.5 rad: forming them in Half
        // turned the features into noise. diffusers computes the projection in float32 for any model dtype.
        var half = AiDotNet.Tensors.Helpers.MathHelper.GetNumericOperations<Half>();
        var values = new double[] { 1024, 768, 3 };
        var conditions = new Tensor<Half>(new[] { 1, 3 },
            new Vector<Half>(values.Select(v => half.FromDouble(v)).ToArray()));
        const int dim = 256;

        var features = SDXLModel<Half>.FourierEmbedConditions(conditions, dim).ToArray();

        Assert.Equal(3 * dim, features.Length);
        for (int c = 0; c < values.Length; c++)
        {
            for (int i = 0; i < dim / 2; i++)
            {
                double frequency = Math.Exp(-Math.Log(10000.0) * i / (dim / 2));
                Assert.Equal(Math.Cos(values[c] * frequency), half.ToDouble(features[(c * dim) + i]), tolerance: 1e-3);
                Assert.Equal(Math.Sin(values[c] * frequency), half.ToDouble(features[(c * dim) + (dim / 2) + i]), tolerance: 1e-3);
            }
        }
    }

    [Fact]
    public void AdditionTimeEmbedDim_IsOneFifthOfTimeEmbedding()
    {
        Assert.Equal(256, SDXLModel<double>.AdditionTimeEmbedDim(1280));
        Assert.Equal(12, SDXLModel<double>.AdditionTimeEmbedDim(64));
    }

    [Fact]
    public void AddedTimeEmbedding_DependsOnMicroConditionsAndLeavesTextEmbeddingUnchanged()
    {
        var unet = SmallUNet();
        var model = SmallModel(unet);
        var text = new Tensor<double>(new[] { 1, 3, 12 });
        for (int i = 0; i < text.Length; i++)
            text[i] = Math.Sin(i * 0.37);
        var before = text.ToArray();

        var square = unet.ProjectAddConditions(model.ComputeAddConditions(text, model.CreateMicroCondition(512, 512, 0, 0, 512, 512)));
        var cropped = unet.ProjectAddConditions(model.ComputeAddConditions(text, model.CreateMicroCondition(512, 512, 64, 0, 512, 512)));

        Assert.Equal(before, text.ToArray());
        Assert.Equal(unet.TimeEmbeddingDim, square.Length);
        double difference = 0;
        for (int i = 0; i < square.Length; i++)
            difference += Math.Abs(square[i] - cropped[i]);
        Assert.True(difference > 0, "A different crop must change the added time embedding.");
    }

    [Fact]
    public void PoolTextEmbedding_WithoutPooledEncoder_IsTokenMean()
    {
        var model = SmallModel(SmallUNet());
        var text = new Tensor<double>(new[] { 1, 2, 12 });
        for (int i = 0; i < text.Length; i++)
            text[i] = i;
        var pooled = model.PoolTextEmbedding(text);
        for (int d = 0; d < 12; d++)
            Assert.Equal((d + (d + 12)) / 2.0, pooled[0, d], 12);
    }

    [Fact]
    public void UNet_AddedTimeEmbedding_IsAddedToProjectedTimeEmbedding()
    {
        var unet = SmallUNet();
        var latents = new Tensor<double>(new[] { 1, 4, 8, 8 });
        for (int i = 0; i < latents.Length; i++)
            latents[i] = Math.Cos(i * 0.11);

        // A freshly built U-Net predicts exactly zero for every input (its output convolution starts at zero, the
        // usual diffusion initialization), so nothing could move the prediction. Give every weight a fixed non-zero
        // value so the prediction depends on the time embedding.
        _ = unet.PredictNoise(latents, 500, null);
        var weights = unet.GetParameters();
        for (int i = 0; i < weights.Length; i++)
            weights[i] = 0.05 * Math.Sin(0.37 * (i + 1));
        unet.SetParameters(weights);

        // Without added conditions the U-Net projects SDXL's default ones (the sample's size, no crop, zero pooled
        // text), so passing that projection explicitly must give the same prediction.
        var plain = unet.PredictNoise(latents, 500, null).ToArray();
        Assert.Contains(plain, value => value != 0.0);
        var defaults = unet.ProjectAddConditions(
            SdxlAddConditions<double>.Default(latents, null, unet.AddEmbeddingInputDim, unet.TimeEmbeddingDim));
        var explicitDefaults = unet.PredictNoiseWithAddedTimeEmbedding(latents, 500, null, defaults).ToArray();
        var shifted = new Tensor<double>(new[] { 1, unet.TimeEmbeddingDim });
        for (int i = 0; i < shifted.Length; i++)
            shifted[i] = 0.5;
        var moved = unet.PredictNoiseWithAddedTimeEmbedding(latents, 500, null, shifted).ToArray();

        for (int i = 0; i < plain.Length; i++)
            Assert.Equal(plain[i], explicitDefaults[i], 10);
        double difference = 0;
        for (int i = 0; i < plain.Length; i++)
            difference += Math.Abs(plain[i] - moved[i]);
        Assert.True(difference > 0, "A non-zero added embedding must change the prediction.");
    }

    [Theory]
    [InlineData(new[] { 2, 16 }, 1)]
    [InlineData(new[] { 3, 32 }, 2)]
    [InlineData(new[] { 64 }, 1)]
    public void UNet_AddedTimeEmbedding_RejectsShapesThatAreNotOnePerBatchItem(int[] shape, int batch)
    {
        // An equal element count is not enough: [2, 16] for a 32-wide embedding would fold two half rows into one
        // shared row, and [3, 32] does not belong to a batch of two.
        Assert.Throws<ArgumentException>(
            () => UNetNoisePredictor<double>.ValidateAddedTimeEmbedding(new Tensor<double>(shape), 32, batch));
    }

    [Theory]
    [InlineData(new[] { 32 }, 2)]
    [InlineData(new[] { 1, 32 }, 2)]
    [InlineData(new[] { 2, 32 }, 2)]
    public void UNet_AddedTimeEmbedding_AcceptsSharedAndPerItemRows(int[] shape, int batch)
    {
        UNetNoisePredictor<double>.ValidateAddedTimeEmbedding(new Tensor<double>(shape), 32, batch);
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void PoolTextEmbedding_ReadsTheEndOfTextToken(bool dual)
    {
        // Legacy CLIP pooling uses argmax. EOS must follow every possible content token in this vocabulary.
        var vocabulary = new AiDotNet.Tokenization.Vocabulary.Vocabulary("<unk>");
        foreach (var token in new[] { "<|startoftext|>", "a", "c", "t", "<|endoftext|>" })
            vocabulary.AddToken(token);
        var tokenizer = new AiDotNet.Tokenization.Algorithms.BpeTokenizer(
            vocabulary, new Dictionary<(string, string), int>(),
            AiDotNet.Tokenization.Models.SpecialTokens.Clip(), AiDotNet.Tokenization.ClipTokenizerFactory.ClipPattern);
        AiDotNet.Diffusion.Conditioning.CLIPTextConditioner<double> Clip() => new(
            tokenizer,
            options: new AiDotNet.Diffusion.Conditioning.CLIPTextConditionerOptions
            {
                HiddenSize = 12, NumLayers = 1, NumHeads = 3, IntermediateSize = 16, ProjectionSize = 12, MaxSequenceLength = 9,
            });
        var second = Clip();
        var model = new SDXLModel<double>(
            unet: SmallUNet(),
            vae: new StandardVAE<double>(
                inputChannels: 3, latentChannels: 4,
                baseChannels: 32, channelMultipliers: [1, 2],
                numResBlocksPerLevel: 1, latentScaleFactor: 0.18215, seed: 3),
            conditioner1: dual ? Clip() : second,
            conditioner2: dual ? second : null,
            useDualEncoder: dual,
            crossAttentionDim: dual ? 24 : 12,
            seed: 3);

        var states = model.EncodeTextDual("a cat");
        var pooled = model.PoolTextEmbedding(states).ToArray();
        // The U-Net reads each encoder's second-to-last hidden state, not the encoding that is pooled.
        var penultimate = second.EncodeWithPenultimate(second.Tokenize("a cat")).Penultimate;
        Assert.Equal(new[] { 1, 9, dual ? 24 : 12 }, states.Shape.ToArray());
        for (int s = 0; s < 9; s++)
            for (int i = 0; i < 12; i++) Assert.Equal(penultimate[0, s, i], states[0, s, (dual ? 12 : 0) + i]);

        var ids = second.Tokenize("a cat");
        double eos = vocabulary.GetTokenId("<|endoftext|>");
        Assert.Equal(eos, ids.ToArray().Max());
        Assert.InRange(Array.IndexOf(ids.ToArray(), eos), 2, 7);
        var own = second.EncodeText(ids);
        Assert.Equal(second.GetPooledEmbedding(own.Clone(), ids).ToArray(), pooled);
        // The last position holds padding, which is what a slice of the dual encoding used to be pooled at.
        Assert.NotEqual(second.GetPooledEmbedding(own.Clone()).ToArray(), pooled);
    }

    [Fact]
    public void NegativeStates_WithoutANegativePrompt_AreZeros()
    {
        // diffusers' encode_prompt with force_zeros_for_empty_prompt, which SDXL base publishes as true: a missing negative
        // prompt gives zero states and a zero pooled text, while an empty one is encoded.
        var clip = new AiDotNet.Diffusion.Conditioning.CLIPTextConditioner<double>(
            AiDotNet.Tokenization.ClipTokenizerFactory.CreateSimple(),
            options: new AiDotNet.Diffusion.Conditioning.CLIPTextConditionerOptions
            {
                HiddenSize = 12, NumLayers = 1, NumHeads = 3, IntermediateSize = 16, ProjectionSize = 12, MaxSequenceLength = 9,
            });
        SDXLModel<double> Create(SDXLOptions<double>? options) => new SDXLModel<double>(
            options: options,
            unet: SmallUNet(),
            vae: new StandardVAE<double>(
                inputChannels: 3, latentChannels: 4,
                baseChannels: 32, channelMultipliers: [1, 2],
                numResBlocksPerLevel: 1, latentScaleFactor: 0.18215, seed: 3),
            conditioner1: clip,
            useDualEncoder: false,
            crossAttentionDim: 12,
            seed: 3);
        var model = Create(null);
        var prompt = model.EncodeTextDual("a cat");

        var missing = model.EncodeNegative(null, prompt);
        Assert.Equal(prompt.Shape.ToArray(), missing.Shape.ToArray());
        Assert.All(missing.ToArray(), value => Assert.Equal(0.0, value));
        Assert.All(model.PoolTextEmbedding(missing).ToArray(), value => Assert.Equal(0.0, value));

        var encoded = model.EncodeTextDual(string.Empty).ToArray();
        Assert.Contains(encoded, value => value != 0.0);
        Assert.Equal(encoded, model.EncodeNegative(string.Empty, prompt).ToArray());

        var encoding = Create(new SDXLOptions<double> { ForceZerosForEmptyPrompt = false });
        var primary = clip.EncodeText(clip.Tokenize("a cat"));
        var guidance = model.EncodeGuidanceNegative(null, primary);
        Assert.Equal(primary.Shape.ToArray(), guidance.Shape.ToArray());
        Assert.All(guidance.ToArray(), value => Assert.Equal(0.0, value));
        Assert.All(model.PoolTextEmbedding(guidance).ToArray(), value => Assert.Equal(0.0, value));
        var unconditional = clip.GetUnconditionalEmbedding(1).ToArray();
        Assert.Equal(unconditional, model.EncodeGuidanceNegative(string.Empty, primary).ToArray());
        Assert.Equal(unconditional, encoding.EncodeGuidanceNegative(null, primary).ToArray());
        Assert.Equal(primary.ToArray(), model.EncodeGuidanceNegative("a cat", primary).ToArray());
        Assert.Equal(encoding.EncodeTextDual(string.Empty).ToArray(), encoding.EncodeNegative(null, prompt).ToArray());
        Assert.Contains(encoding.EncodeNegative(null, prompt).ToArray(), value => value != 0.0);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void RefinerNegativeStates_FollowTheOption(bool forceZeros)
    {
        var clip = new AiDotNet.Diffusion.Conditioning.CLIPTextConditioner<double>(
            AiDotNet.Tokenization.ClipTokenizerFactory.CreateSimple(),
            options: new AiDotNet.Diffusion.Conditioning.CLIPTextConditionerOptions
            {
                HiddenSize = 12, NumLayers = 1, NumHeads = 3, IntermediateSize = 16, ProjectionSize = 12, MaxSequenceLength = 9,
            });
        // The refiner has five size and crop conditions where the base has six.
        var unet = new UNetNoisePredictor<double>(
            inputChannels: 4, outputChannels: 4, baseChannels: 32, channelMultipliers: [1, 2], numResBlocks: 1,
            attentionResolutions: [1], contextDim: 0, numHeads: 2, inputHeight: 8, seed: 3,
            addEmbeddingInputDim: 12 + (5 * SDXLModel<double>.AdditionTimeEmbedDim(128)));
        var vae = new StandardVAE<double>(
            inputChannels: 3, latentChannels: 4, baseChannels: 32, channelMultipliers: [1, 2],
            numResBlocksPerLevel: 1, latentScaleFactor: 0.18215, seed: 3);
        var refiner = new SDXLRefiner<double>(
            unet, vae, new DDIMScheduler<double>(SchedulerConfig<double>.CreateStableDiffusion()), clip,
            options: forceZeros ? new SDXLRefinerOptions { ForceZerosForEmptyPrompt = true } : null);
        var prompt = clip.EncodeText(clip.Tokenize("a cat"));

        var (sequence, encoded) = refiner.EncodeNegative(clip, null, prompt);
        Assert.Equal(!forceZeros, sequence.ToArray().Any(value => value != 0.0));
        var added = refiner.RefinerAddConditions(encoded, 64, 64, 2.5);
        Assert.NotNull(added);
        Assert.Equal(!forceZeros, added?.ToArray().Take(12).Any(value => value != 0.0));
        Assert.Contains(refiner.EncodeNegative(clip, string.Empty, prompt).Sequence.ToArray(), value => value != 0.0);

        // Both constructor seed paths must generate the same initial noise. An explicit seed wins.
        double[] Refine(int? seed, int optionSeed)
        {
            var seeded = new SDXLRefiner<double>(
                unet, vae, new DDIMScheduler<double>(SchedulerConfig<double>.CreateStableDiffusion()), clip,
                seed: seed, options: new SDXLRefinerOptions { Seed = optionSeed, ForceZerosForEmptyPrompt = forceZeros });
            return seeded.Refine(new Tensor<double>(new[] { 1, 3, 16, 16 }), "a cat", numInferenceSteps: 2).ToArray();
        }
        var reference = Refine(42, 17);
        Assert.Equal(reference, Refine(null, 42));
        Assert.NotEqual(reference, Refine(null, 17));
    }

    [Fact]
    public void PoolTextEmbedding_ProjectedPooledWidthCanDifferFromSequenceWidth()
    {
        // The CLIP x4-upscaler encoder has 1024-wide sequence embeddings but a 512-wide text projection, so the
        // pooled embedding (and the add-embedding input) is 512 wide; reshaping it to the sequence width failed.
        var clip = new AiDotNet.Diffusion.Conditioning.CLIPTextConditioner<double>(
            AiDotNet.Tokenization.ClipTokenizerFactory.CreateSimple(),
            options: new AiDotNet.Diffusion.Conditioning.CLIPTextConditionerOptions
            {
                Variant = AiDotNet.Enums.CLIPVariant.StableDiffusionX4Upscaler
            });
        var unet = SmallUNet(pooledWidth: 512);
        var model = new SDXLModel<double>(
            unet: unet,
            vae: new StandardVAE<double>(
                inputChannels: 3, latentChannels: 4,
                baseChannels: 32, channelMultipliers: [1, 2],
                numResBlocksPerLevel: 1, latentScaleFactor: 0.18215, seed: 3),
            conditioner1: clip,
            useDualEncoder: false,
            crossAttentionDim: 1024,
            seed: 3);
        var text = new Tensor<double>(new[] { 1, 2, 1024 });
        for (int i = 0; i < text.Length; i++)
            text[i] = Math.Sin(i * 0.01);

        var pooled = model.PoolTextEmbedding(text);
        Assert.Equal(new[] { 1, 512 }, pooled.Shape.ToArray());

        var added = unet.ProjectAddConditions(model.ComputeAddConditions(text, model.CreateMicroCondition(512, 512, 0, 0, 512, 512)));
        Assert.Equal(unet.TimeEmbeddingDim, added.Length);
    }
}
