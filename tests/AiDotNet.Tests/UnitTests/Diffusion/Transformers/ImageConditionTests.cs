using AiDotNet.Diffusion;
using AiDotNet.Diffusion.ImageEditing;
using AiDotNet.Diffusion.NoisePredictors;
using AiDotNet.Diffusion.Schedulers;
using AiDotNet.Diffusion.VAE;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.UnitTests.Diffusion.Conditioning;
using Newtonsoft.Json.Linq;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Diffusion.Transformers;

/// <summary>What a denoiser with extra input channels reads there: the mask, the masked image or the source image.</summary>
public class ImageConditionTests
{
    private const double Scale = 0.5;
    private const double LogVariance = -2.0;

    [Fact]
    public void Editing_MatchesTheDiffusersInstructPix2PixPipeline()
    {
        var reference = TextEncoderReference.Required<JObject>(JObject.Parse(
            File.ReadAllText(TextEncoderReference.FixturePath("diffusion_inpainting_reference.json"))), "instruct_pix2pix");
        double Number(string name) => (double)TextEncoderReference.Required<JValue>(reference, name);
        int[] shape = TextEncoderReference.Values(reference, "shape").Select(v => (int)v).ToArray();
        Tensor<double> Read(string name) => new(shape, new Vector<double>(TextEncoderReference.Values(reference, name)));

        var model = new Model(8, imageGuidance: Number("image_guidance_scale")) { Noise = Read("noise") };
        var result = model.GenerateFromImages(new DiffusionImageConditions<double> { SourceImage = Read("image") }, "a cat",
            numInferenceSteps: (int)Number("steps"), guidanceScale: Number("guidance_scale"));

        // The pipeline returned latents; the stand-in decoder only undoes the scale.
        var expected = TextEncoderReference.Values(reference, "output");
        double error = result.ToArray().Zip(expected, (a, e) => Math.Abs(a * Scale - e)).Max();
        Assert.True(error < 1e-9, $"The largest difference is {error:R}.");
    }

    [Fact]
    public void ImageToImage_AlsoShowsTheSourceImageToTheNetwork()
    {
        var model = new Model(8);
        var image = Values(1, 4, 8, 8);
        model.ImageToImage(image, "a cat", strength: 0.5, numInferenceSteps: 4, guidanceScale: 1.0);
        Assert.Equal(2, model.Seen.Count);
        Assert.All(model.Seen, input => Close(image, Channels(input, 4, 4)));
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void Training_ShowsTheMaskAndTheMaskedImage(bool images)
    {
        var model = new Model(9, inpainting: new DiffusionInpaintingOptions { SampleMaskedImage = false });
        var image = Values(2, 4, 8, 8);
        var mask = Mask(2, 8, 8);
        if (images) model.Train(null, new DiffusionImageConditions<double> { Mask = mask }, image);
        else model.Train(mask, image);

        var input = model.Seen[^1];
        Close(mask, Channels(input, 4, 1));
        double[] keep = mask.ToArray();
        var kept = image.ToArray().Select((v, i) => keep[i / 256 * 64 + i % 64] == 1.0 ? 0.0 : v * Scale).ToArray();
        Close(new Tensor<double>(new[] { 2, 4, 8, 8 }, new Vector<double>(kept)), Channels(input, 5, 4));
    }

    /// <summary>As in the published training, the masked image's latent is a draw: mean + deviation * noise, then scaled.</summary>
    [Fact]
    public void Training_DrawsTheLatentOfTheMaskedImage()
    {
        var model = new Model(9);
        var image = new Tensor<double>(new[] { 4, 4, 8, 8 });
        model.Train(Mask(4, 8, 8), image);
        double deviation = Scale * Math.Exp(LogVariance / 2.0);
        double[] noise = Channels(model.Seen[^1], 5, 4).ToArray().Select(v => v / deviation).ToArray();
        Assert.InRange(noise.Average(), -0.15, 0.15);
        Assert.InRange(noise.Average(v => v * v), 0.8, 1.2);
        Assert.Equal(noise.Length, noise.Distinct().Count());
    }

    [Fact]
    public void Training_ShowsTheSourceImageUnscaled_AndLearnsTheEditedOne()
    {
        var model = new Model(8);
        Tensor<double> source = Values(2, 4, 8, 8), edited = Values(2, 4, 8, 8, seed: 9);
        model.Train(source, edited);
        Close(source, Channels(model.Seen[^1], 4, 4));
        Close(edited, model.TrainedOn ?? throw new InvalidOperationException("No sample was prepared."), Scale);
        Assert.Throws<ArgumentException>(() => model.Train(source, Values(1, 4, 8, 8)));
    }

    [Fact]
    public void LatentTraining_TakesTheChannelsAsTheyAre()
    {
        var model = new Model(9) { TrainingSampleSpace = DiffusionTrainingSampleSpace.Latent };
        var channels = Values(2, 5, 8, 8);
        model.Train(channels, Values(2, 4, 8, 8, seed: 3));
        Close(channels, Channels(model.Seen[^1], 4, 5));
        model.Seen.Clear();

        model.Train(null, new DiffusionImageConditions<double>
        {
            Mask = Channels(channels, 0, 1), SourceImage = Channels(channels, 1, 4)
        }, Values(2, 4, 8, 8, seed: 3));
        Close(channels, Channels(model.Seen[^1], 4, 5));
    }

    [Fact]
    public void TrainingWithoutAMask_DrawsMasks_AFourthOfThemOverEverything()
    {
        var model = new Model(9, inpainting: new DiffusionInpaintingOptions { SampleMaskedImage = false });
        var image = Values(4, 4, 8, 8);
        double[] original = image.ToArray();
        var masks = new List<double[]>();
        for (int step = 0; step < 100; step++)
        {
            // A compiled plan does not call the network again, but the masked image is encoded in every step.
            model.Encoded.Clear();
            model.Train(image, image);
            double[] masked = model.Encoded[^1].ToArray();
            for (int b = 0; b < 4; b++)
            {
                var mask = masked.Skip(b * 256).Take(64).Select(v => v == 0.0 ? 1.0 : 0.0).ToArray();
                for (int i = 0; i < 256; i++)
                    Assert.Equal(mask[i % 64] == 1.0 ? 0.0 : original[b * 256 + i], masked[b * 256 + i]);
                masks.Add(mask);
            }
        }

        int full = masks.Count(mask => mask.All(v => v == 1.0));
        Assert.InRange(full, 70, 140);
        Assert.True(masks.Select(mask => string.Concat(mask)).Distinct().Count() > 100);

        // The masked image belongs to the mask that was drawn.
        double[] keep = Channels(model.Seen[0], 4, 1).ToArray(), kept = Channels(model.Seen[0], 5, 4).ToArray();
        for (int i = 0; i < kept.Length; i++)
            Assert.Equal(keep[i / 256 * 64 + i % 64] == 1.0 ? 0.0 : original[i] * Scale, kept[i], 12);

        var plain = new Model(9, inpainting: new DiffusionInpaintingOptions { RandomTrainingMasks = false });
        plain.Train(image, image);
        Assert.All(Channels(plain.Seen[0], 4, 1).ToArray(), v => Assert.Equal(1.0, v));

        var never = new Model(9, inpainting: new DiffusionInpaintingOptions { FullTrainingMaskProbability = 0.0 });
        for (int step = 0; step < 20; step++) never.Train(image, image);
        Assert.Contains(0.0, Channels(never.Seen[0], 4, 1).ToArray());
    }

    [Fact]
    public void WithoutAnImage_AnInpaintingNetworkIsToldThatEverythingIsMasked()
    {
        var model = new Model(9);
        model.GenerateFromText("a cat", width: 8, height: 8, numInferenceSteps: 2, guidanceScale: 1.0);
        int afterText = model.Seen.Count;
        model.Generate(new[] { 1, 4, 8, 8 }, 2);
        int afterGenerate = model.Seen.Count;
        model.PredictNoise(Values(1, 4, 8, 8), 10);
        Assert.True(afterText > 0 && afterGenerate > afterText && model.Seen.Count == afterGenerate + 1);
        Assert.All(model.Seen, input =>
        {
            Assert.All(Channels(input, 4, 1).ToArray(), v => Assert.Equal(1.0, v));
            Assert.All(Channels(input, 5, 4).ToArray(), v => Assert.Equal(0.0, v));
        });
    }

    [Fact]
    public void ImagesTheModelDoesNotRead_AreRefused()
    {
        var image = Values(1, 4, 8, 8);
        string Refusal(int channels, DiffusionImageConditions<double> images) =>
            Assert.ThrowsAny<ArgumentException>(() => new Model(channels).GenerateFromImages(images, "a cat")).Message;
        Assert.Contains("ReferenceImage", Refusal(9, new() { SourceImage = image, Mask = Mask(1, 8, 8), ReferenceImage = image }));
        Assert.Contains("PoseImage", Refusal(9, new() { SourceImage = image, Mask = Mask(1, 8, 8), PoseImage = image }));
        Assert.Contains("does not read a source image", Refusal(4, new() { SourceImage = image }));
        Assert.Contains("GenerateFromText", Refusal(9, new()));

        Assert.Throws<ArgumentException>(() => new Model(8).Train(null, new() { SourceImage = image, Mask = Mask(1, 8, 8) }, image));
        Assert.Throws<ArgumentException>(() => new Model(9).Train(null, new() { SourceImage = image }, image));
        Assert.Throws<ArgumentException>(() => new Model(4).Train(null, new() { SourceImage = image }, image));
        Assert.Throws<ArgumentOutOfRangeException>(() =>
            new Model(8, imageGuidance: -1.0).GenerateFromImages(new() { SourceImage = image }, "a cat", guidanceScale: 2.0));
    }

    [Fact]
    public void Options_AreValidated_AndCopied()
    {
        Assert.Throws<ArgumentOutOfRangeException>(() => new DiffusionInpaintingOptions { FullTrainingMaskProbability = 1.5 }.Validate());
        Assert.Throws<ArgumentOutOfRangeException>(() => new DiffusionInpaintingOptions { FullTrainingMaskProbability = double.NaN }.Validate());
        var copy = new DiffusionModelOptions<double>(new DiffusionModelOptions<double>
        {
            ImageGuidanceScale = 2.0,
            Inpainting = new DiffusionInpaintingOptions { RandomTrainingMasks = false, FullTrainingMaskProbability = 0.1 }
        });
        Assert.Equal((2.0, false, 0.1), (copy.ImageGuidanceScale, copy.Inpainting.RandomTrainingMasks, copy.Inpainting.FullTrainingMaskProbability));
    }

    [Fact]
    public void TheUNet_RefusesAnotherNumberOfChannels()
    {
        var unet = SmallUNet(9);
        var error = Assert.Throws<ArgumentException>(() => unet.PredictNoise(new Tensor<double>(new[] { 1, 4, 8, 8 }), 1));
        Assert.Contains("[batch, 9, height, width]", error.Message);
        Assert.Equal(new[] { 1, 4, 8, 8 }, unet.PredictNoise(new Tensor<double>(new[] { 1, 9, 8, 8 }), 1).Shape.ToArray());
        Assert.Throws<ArgumentException>(() => unet.PredictNoiseWithEmbedding(
            new Tensor<double>(new[] { 1, 4, 8, 8 }), unet.GetTimestepEmbedding(new Tensor<double>(new[] { 1 }))));
    }

    /// <summary>A replayed training plan must read each step's own mask, so the second step's mask changes the weights.</summary>
    [Fact]
    public void ARealInpaintingModel_TrainsOnEachStepsOwnMask()
    {
        double[] Train(params Tensor<double>[] masks)
        {
            var model = new SDXLInpaintingModel<double>(
                options: new DiffusionModelOptions<double> { Seed = 5, LearningRate = 1e-3 },
                predictor: SmallUNet(9), vae: new StandardVAE<double>(inputChannels: 3, latentChannels: 4, baseChannels: 32,
                    channelMultipliers: [1, 2], numResBlocksPerLevel: 1, seed: 3), seed: 3);
            foreach (var mask in masks) model.Train(mask, Values(1, 3, 16, 16));
            return ((NoisePredictorBase<double>)model.NoisePredictor).GetParameters().ToArray();
        }

        Tensor<double> left = Mask(1, 16, 16), everything = Map(left, _ => 1.0);
        double[] same = Train(left, left, left, left), other = Train(left, left, left, everything);
        Assert.Equal(same, Train(left, left, left, left));
        Assert.True(same.Zip(other, (a, b) => Math.Abs(a - b)).Max() > 1e-7, "The last mask changed nothing.");
    }

    private static UNetNoisePredictor<double> SmallUNet(int channels) => new(
        inputChannels: channels, outputChannels: 4, baseChannels: 32, channelMultipliers: [1, 2], numResBlocks: 1,
        attentionResolutions: [1], contextDim: 24, numHeads: 2, inputHeight: 8, seed: 3);

    private static Tensor<double> Map(Tensor<double> tensor, Func<double, double> function) =>
        new(tensor.Shape.ToArray(), new Vector<double>(tensor.ToArray().Select(function).ToArray()));

    private static Tensor<double> Values(int batch, int channels, int height, int width, int seed = 1)
    {
        var random = new Random(seed);
        return Map(new Tensor<double>(new[] { batch, channels, height, width }), _ => random.NextDouble() - 0.5);
    }

    private static Tensor<double> Mask(int batch, int height, int width) => new(new[] { batch, 1, height, width },
        new Vector<double>(Enumerable.Range(0, batch * height * width).Select(i => i % width < width / 2 ? 1.0 : 0.0).ToArray()));

    private static Tensor<double> Channels(Tensor<double> tensor, int start, int count)
    {
        int batch = tensor.Shape[0], channels = tensor.Shape[1], plane = tensor.Shape[2] * tensor.Shape[3];
        var values = tensor.ToArray();
        return new Tensor<double>(new[] { batch, count, tensor.Shape[2], tensor.Shape[3] }, new Vector<double>(
            Enumerable.Range(0, batch).SelectMany(b => values.Skip((b * channels + start) * plane).Take(count * plane)).ToArray()));
    }

    private static void Close(Tensor<double> expected, Tensor<double> actual, double scale = 1.0)
    {
        Assert.Equal(expected.Shape.ToArray(), actual.Shape.ToArray());
        Assert.True(expected.ToArray().Zip(actual.ToArray(), (e, a) => Math.Abs(e * scale - a)).Max() < 1e-12);
    }

    private sealed class Model : LatentDiffusionModelBase<double>
    {
        private readonly Network _network;
        private readonly ScaleVae _vae = new();
        private readonly OneOrZero _conditioner = new();

        public Model(int channels, double? imageGuidance = null, DiffusionInpaintingOptions? inpainting = null)
            : base(new DiffusionModelOptions<double>
            {
                ImageGuidanceScale = imageGuidance, Inpainting = inpainting ?? new DiffusionInpaintingOptions(), Seed = 3
            }, new DDIMScheduler<double>(SchedulerConfig<double>.CreateStableDiffusion())) => _network = new Network(channels);

        public Tensor<double>? Noise { get; set; }
        public Tensor<double>? TrainedOn { get; private set; }
        public List<Tensor<double>> Seen => _network.Seen;
        public List<Tensor<double>> Encoded => _vae.Encoded;
        public override IVAEModel<double> VAE => _vae;
        public override INoisePredictor<double> NoisePredictor => _network;
        public override IConditioningModule<double>? Conditioner => _conditioner;
        public override int LatentChannels => 4;

        protected override Tensor<double> SampleNoiseTensor(int[] shape, Random rng) => Noise ?? base.SampleNoiseTensor(shape, rng);

        protected override Tensor<double> PrepareTrainingSample(Tensor<double> input, Tensor<double> expectedOutput) =>
            TrainedOn = base.PrepareTrainingSample(input, expectedOutput);
    }

    /// <summary>The formula of instruct_pix2pix in tools/reference-data/diffusion_inpainting_reference.py; records its input.</summary>
    private sealed class Network : NoisePredictorBase<double>
    {
        private readonly int _channels;

        // Something to train.
        private readonly DenseLayer<double> _offset = new(1);

        public Network(int channels) => _channels = channels;

        public List<Tensor<double>> Seen { get; } = new();
        public override int InputChannels => _channels;
        public override int OutputChannels => 4;
        public override int BaseChannels => 1;
        public override int TimeEmbeddingDim => 1;
        public override bool SupportsCFG => true;
        public override bool SupportsCrossAttention => true;
        public override int ContextDimension => 1;

        public override Tensor<double> PredictNoise(Tensor<double> noisySample, int timestep, Tensor<double>? conditioning = null)
        {
            Assert.Equal(_channels, noisySample.Shape[1]);
            Seen.Add(noisySample.Clone());
            double[] x = Channels(noisySample, 0, 4).ToArray();
            double[] source = _channels == 8 ? Channels(noisySample, 4, 4).ToArray() : new double[x.Length];
            double text = conditioning is null ? 0.0 : conditioning.ToArray()[0];
            return new Tensor<double>(new[] { noisySample.Shape[0], 4, noisySample.Shape[2], noisySample.Shape[3] }, new Vector<double>(
                x.Zip(source, (v, s) => 0.3 * v + 0.5 * Math.Cos(v) - 0.4 * s + 0.1 * text * Math.Cos(v + s)).ToArray()));
        }

        public override bool SupportsBatchedTimeEmbedding => true;

        public override Tensor<double> PredictNoiseWithEmbedding(
            Tensor<double> noisySample, Tensor<double> timeEmbedding, Tensor<double>? conditioning = null)
        {
            var noise = PredictNoise(noisySample, 0, conditioning);
            return Engine.Reshape(_offset.Forward(Engine.Reshape(noise, new[] { noise.Length, 1 })), noise.Shape.ToArray());
        }

        protected override Vector<double> GetParameterGradients() => new(0);
    }

    private sealed class ScaleVae : VAEModelBase<double>
    {
        public override int InputChannels => 4;
        public override int LatentChannels => 4;
        public override int DownsampleFactor => 1;
        public override double LatentScaleFactor => Scale;
        public List<Tensor<double>> Encoded { get; } = new();

        public override Tensor<double> Encode(Tensor<double> image, bool sampleMode = true)
        {
            Encoded.Add(image.Clone());
            return image;
        }

        public override (Tensor<double> Mean, Tensor<double> LogVariance) EncodeWithDistribution(Tensor<double> image) =>
            (image, Tensor<double>.CreateDefault(image.Shape.ToArray(), ImageConditionTests.LogVariance));
        public override Tensor<double> Decode(Tensor<double> latent) => latent;
        protected override Vector<double> GetParameterGradients() => new(0);
    }

    /// <summary>Encodes every prompt as 1 and no prompt as 0.</summary>
    private sealed class OneOrZero : IConditioningModule<double>
    {
        public int EmbeddingDimension => 1;
        public ConditioningType ConditioningType => ConditioningType.Text;
        public bool ProducesPooledOutput => false;
        public int MaxSequenceLength => 1;
        public Tensor<double> Encode(Tensor<double> input) => EncodeText(input);
        public Tensor<double> EncodeText(Tensor<double> tokenIds, Tensor<double>? attentionMask = null) =>
            new(new[] { 1, 1, 1 }, new Vector<double>(new[] { 1.0 }));
        public Tensor<double> GetPooledEmbedding(Tensor<double> sequenceEmbeddings) => new(new[] { 1, 1 });
        public Tensor<double> GetUnconditionalEmbedding(int batchSize) => new(new[] { batchSize, 1, 1 });
        public Tensor<double> Tokenize(string text) => new(new[] { 1, 1 });
        public Tensor<double> TokenizeBatch(string[] texts) => new(new[] { texts.Length, 1 });
    }
}
