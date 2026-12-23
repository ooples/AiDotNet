using AiDotNet.Diffusion;
using AiDotNet.Diffusion.NoisePredictors;
using AiDotNet.Diffusion.Schedulers;
using AiDotNet.Diffusion.VAE;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.LinearAlgebra;
using Newtonsoft.Json.Linq;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Diffusion.Transformers;

/// <summary>
/// Inpainting with a denoiser that does not read the mask, against diffusers' FluxInpaintPipeline and
/// StableDiffusionInpaintPipeline (tools/reference-data/diffusion_inpainting_reference.py). A formula stands in for the
/// network and the image is a latent already, so only the steps and the way the original is put back are compared.
/// </summary>
public class InpaintingReferenceTests
{
    // diffusers' flow-matching scheduler computes in single precision.
    private const double Tolerance = 2e-6;

    private static readonly Lazy<JObject> Cases = new(() =>
        JObject.Parse(File.ReadAllText(FixturePath("diffusion_inpainting_reference.json"))));

    [Theory]
    [InlineData("flux")]
    [InlineData("stable_diffusion")]
    [InlineData("stable_diffusion_inpainting")]
    public void Inpaint_MatchesTheDiffusersPipeline(string name)
    {
        var reference = Required<JObject>(Cases.Value, name);
        var model = Model(name, Read(reference, "noise"));

        var result = model.Inpaint(Read(reference, "image"), Read(reference, "mask", "mask_shape"), "a cat",
            numInferenceSteps: (int)Required<JValue>(reference, "steps"), guidanceScale: 1.0, seed: 1);

        var expected = Values(reference, "output");
        var actual = result.ToArray();
        Assert.Equal(expected.Length, actual.Length);
        double error = expected.Zip(actual, (e, a) => Math.Abs(e - a)).Max();
        Assert.True(error <= Tolerance, $"The largest difference is {error:R}.");
    }

    [Theory]
    [InlineData("flux")]
    [InlineData("stable_diffusion")]
    public void Inpaint_NoisesTheOriginalWithTheNoiseTheRunStartedFrom(string name)
    {
        var reference = Required<JObject>(Cases.Value, name);
        double[][] NoisePerStep(int seed)
        {
            var model = Model(name, noise: null);
            model.Inpaint(Read(reference, "image"), Read(reference, "mask", "mask_shape"), "a cat",
                numInferenceSteps: 3, guidanceScale: 1.0, seed: seed);
            Assert.Equal(model.Started, model.Blended[0]);
            Assert.Equal(new bool[] { false, false, true }, model.WasLastStep);
            return model.Blended.ToArray();
        }

        var first = NoisePerStep(1);
        Assert.Equal(3, first.Length);
        Assert.All(first, noise => Assert.Equal(first[0], noise));
        Assert.Equal(first, NoisePerStep(1));
        Assert.NotEqual(first[0], NoisePerStep(2)[0]);
    }

    [Theory]
    [InlineData("crop")]
    [InlineData("crop_sized")]
    public void Crop_MatchesTheDiffusersPipeline(string name)
    {
        var reference = Required<JObject>(Cases.Value, name);
        double[] Numbers(string field) => Values(reference, field);
        var image = Map(Read(reference, "image"), v => v / 127.5 - 1.0);
        var mask = Map(Read(reference, "mask", "mask_shape"), v => v / 255.0);
        int[] noiseShape = Numbers("noise_shape").Select(v => (int)v).ToArray();
        var settings = new DiffusionInpaintingOptions
        {
            MaskCropPadding = (int)Number(reference, "padding"),
            MaskBlurRadius = Number(reference, "blur"),
            MaskCropGenerationHeight = noiseShape[2],
            MaskCropGenerationWidth = noiseShape[3]
        };

        var soft = InpaintingImages<double>.Blur(mask, settings.MaskBlurRadius);
        AssertWithin(1.5, Numbers("blurred"), Map(soft, v => v * 255.0));
        var region = InpaintingImages<double>.CropRegion(soft, 0, settings.MaskCropPadding ?? 0, noiseShape[2], noiseShape[3]);
        Assert.Equal(Numbers("region").Select(v => (int)v), new[] { region.Top, region.Left, region.Height, region.Width });

        var model = Model(name, Read(reference, "noise", "noise_shape"), settings, patchSize: 2);
        var result = model.Inpaint(image, mask, "a cat", numInferenceSteps: (int)Number(reference, "steps"), guidanceScale: 1.0);

        // Pillow rounds to 8 bits after every resize along one axis, in both directions, and once more at the end.
        AssertWithin(2.0, Numbers("output"), Map(result, v => (v + 1.0) * 127.5));
    }

    [Fact]
    public void PreserveUnmaskedPixels_ReturnsTheOriginalOutsideTheMask()
    {
        var reference = Required<JObject>(Cases.Value, "crop");
        var image = Map(Read(reference, "image"), v => v / 127.5 - 1.0);
        var mask = Map(Read(reference, "mask", "mask_shape"), v => v / 255.0);
        double[] Run(DiffusionInpaintingOptions settings) =>
            Model("lossy", null, settings).Inpaint(image, mask, "a cat", numInferenceSteps: 2, guidanceScale: 1.0, seed: 3).ToArray();

        var original = image.ToArray();
        var weights = mask.ToArray();
        var plain = Run(new DiffusionInpaintingOptions());
        var preserved = Run(new DiffusionInpaintingOptions { PreserveUnmaskedPixels = true });
        int outside = 0;
        for (int i = 0; i < original.Length; i++)
        {
            bool masked = weights[i % weights.Length] == 1.0;
            Assert.Equal(masked ? plain[i] : original[i], preserved[i]);
            if (!masked && plain[i] != original[i]) outside++;
        }

        // Without the option the autoencoder changes the pixels that should stay.
        Assert.True(outside > 0);
        Assert.Equal(original.Where((_, i) => weights[i % weights.Length] == 0.0),
            Run(new DiffusionInpaintingOptions { MaskCropPadding = 2 }).Where((_, i) => weights[i % weights.Length] == 0.0));
    }

    [Fact]
    public void MaskThreshold_RoundsTheMaskUnlessItIsNull()
    {
        var image = new Tensor<double>(new[] { 1, 16, 4, 4 }, new Vector<double>(Enumerable.Range(0, 256).Select(i => Math.Sin(i)).ToArray()));
        Tensor<double> Mask(double value) => new(new[] { 1, 1, 4, 4 }, new Vector<double>(Enumerable.Repeat(value, 16).ToArray()));
        double[] Run(double value, double? threshold) => Model("flux", null, new DiffusionInpaintingOptions { MaskThreshold = threshold })
            .Inpaint(image, Mask(value), "a cat", numInferenceSteps: 2, guidanceScale: 1.0, seed: 3).ToArray();

        Assert.Equal(Run(1.0, 0.5), Run(0.5, 0.5));
        Assert.Equal(image.ToArray(), Run(0.4, 0.5));
        Assert.NotEqual(Run(1.0, null), Run(0.5, null));
        Assert.NotEqual(image.ToArray(), Run(0.4, null));
    }

    [Fact]
    public void Inpaint_RefusesMasksAndSizesThatDoNotFit()
    {
        var image = new Tensor<double>(new[] { 2, 16, 8, 8 });
        Tensor<double> Ones(params int[] shape) =>
            new(shape, new Vector<double>(Enumerable.Repeat(1.0, shape.Aggregate(1, (a, b) => a * b)).ToArray()));
        Tensor<double> Run(Tensor<double> mask, DiffusionInpaintingOptions? settings = null) =>
            Model("flux", null, settings, patchSize: 2).Inpaint(image, mask, "a cat", numInferenceSteps: 1, guidanceScale: 1.0);

        Assert.Contains("8 x 4", Assert.Throws<ArgumentException>(() => Run(Ones(1, 1, 8, 4))).Message);
        Assert.Throws<ArgumentException>(() => Run(Ones(3, 1, 8, 8)));
        Assert.Contains("empty", Assert.Throws<ArgumentException>(() =>
            Run(new Tensor<double>(new[] { 1, 1, 8, 8 }), new DiffusionInpaintingOptions { MaskCropPadding = 0 })).Message);
        Assert.Contains("multiples of 2", Assert.Throws<ArgumentException>(() => Run(Ones(1, 1, 8, 8),
            new DiffusionInpaintingOptions { MaskCropPadding = 0, MaskCropGenerationHeight = 7, MaskCropGenerationWidth = 8 })).Message);
        Assert.Throws<InvalidOperationException>(() => Run(Ones(1, 1, 8, 8),
            new DiffusionInpaintingOptions { MaskCropGenerationHeight = 8, MaskCropGenerationWidth = 8 }));
        Assert.Equal(new[] { 2, 16, 8, 8 }, Run(Ones(1, 1, 4, 4), new DiffusionInpaintingOptions { MaskCropPadding = 0 }).Shape.ToArray());
    }

    [Fact]
    public void Options_ValidateAndCopy()
    {
        Assert.Throws<ArgumentOutOfRangeException>(() => new DiffusionInpaintingOptions { MaskBlurRadius = double.NaN }.Validate());
        Assert.Throws<ArgumentOutOfRangeException>(() => new DiffusionInpaintingOptions { MaskBlurRadius = -1.0 }.Validate());
        Assert.Throws<ArgumentOutOfRangeException>(() => new DiffusionInpaintingOptions { MaskThreshold = 0.0 }.Validate());
        Assert.Throws<ArgumentOutOfRangeException>(() => new DiffusionInpaintingOptions { MaskCropPadding = -1 }.Validate());
        Assert.Throws<ArgumentOutOfRangeException>(() => new DiffusionInpaintingOptions { MaskCropGenerationHeight = 0 }.Validate());
        Assert.Throws<ArgumentOutOfRangeException>(() => new DiffusionInpaintingOptions { MaskCropGenerationWidth = 0 }.Validate());
        Assert.Throws<InvalidOperationException>(() =>
            new DiffusionInpaintingOptions { MaskCropPadding = 1, MaskCropGenerationWidth = 8 }.Validate());
        new DiffusionInpaintingOptions().Validate();

        var options = new DiffusionModelOptions<double>
        {
            Inpainting = new DiffusionInpaintingOptions
            {
                PreserveUnmaskedPixels = true, MaskBlurRadius = 2.5, MaskThreshold = null, MaskCropPadding = 3,
                MaskCropGenerationHeight = 16, MaskCropGenerationWidth = 32
            }
        };
        var copy = new DiffusionModelOptions<double>(options).Inpainting;
        Assert.NotSame(options.Inpainting, copy);
        Assert.Equal((true, 2.5, null, 3, 16, 32), (copy.PreserveUnmaskedPixels, copy.MaskBlurRadius, copy.MaskThreshold,
            copy.MaskCropPadding, copy.MaskCropGenerationHeight, copy.MaskCropGenerationWidth));
    }

    private static string FixturePath(string name)
    {
        string relative = Path.Combine("NeuralNetworks", "ReferenceData", name);
        string path = Path.Combine(AppContext.BaseDirectory, relative);
        if (File.Exists(path)) return path;
        var dir = new DirectoryInfo(AppContext.BaseDirectory);
        while (dir is not null && !File.Exists(Path.Combine(dir.FullName, "tests", "AiDotNet.Tests", relative))) dir = dir.Parent;
        return Path.Combine(dir?.FullName ?? throw new FileNotFoundException(name), "tests", "AiDotNet.Tests", relative);
    }

    private static TToken Required<TToken>(JObject parent, string name) where TToken : JToken =>
        parent[name] as TToken ?? throw new InvalidDataException($"The fixture has no '{name}'.");

    private static double[] Values(JObject parent, string name) => Required<JArray>(parent, name).Select(v => (double)v).ToArray();

    private static double Number(JObject reference, string name) => (double)Required<JValue>(reference, name);

    private static Tensor<double> Map(Tensor<double> tensor, Func<double, double> change) =>
        new(tensor.Shape.ToArray(), new Vector<double>(tensor.ToArray().Select(change).ToArray()));

    private static void AssertWithin(double tolerance, double[] expected, Tensor<double> actual)
    {
        var values = actual.ToArray();
        Assert.Equal(expected.Length, values.Length);
        double error = expected.Zip(values, (e, a) => Math.Abs(e - a)).Max();
        Assert.True(error <= tolerance, $"The largest difference is {error:R}.");
    }

    private static Tensor<double> Read(JObject reference, string name, string shape = "shape") => new(
        Values(reference, shape).Select(v => (int)v).ToArray(),
        new Vector<double>(Values(reference, name)));

    private static LatentModel Model(
        string name, Tensor<double>? noise, DiffusionInpaintingOptions? settings = null, int patchSize = 1)
    {
        INoiseScheduler<double> scheduler = name.StartsWith("stable_diffusion", StringComparison.Ordinal)
            ? new DDIMScheduler<double>(SchedulerConfig<double>.CreateStableDiffusion())
            : new FlowMatchingScheduler<double>(SchedulerConfig<double>.CreateRectifiedFlow(), shift: 3.0);
        var options = new DiffusionModelOptions<double> { Inpainting = settings ?? new DiffusionInpaintingOptions() };
        int channels = name switch { "flux" => 16, "stable_diffusion" or "stable_diffusion_inpainting" => 4, _ => 3 };
        double cosine = channels == 3 ? 0.2 : 0.5;
        return new LatentModel(options, scheduler, new FormulaPredictor(channels, cosine, patchSize, readsMask: name == "stable_diffusion_inpainting"),
            new IdentityVae(channels, loss: name == "lossy" ? 0.01 : 0.0), noise);
    }

    private sealed class LatentModel : LatentDiffusionModelBase<double>
    {
        private readonly FormulaPredictor _predictor;
        private readonly IdentityVae _vae;
        private readonly FixedConditioner _conditioner = new();
        private readonly Tensor<double>? _noise;

        public LatentModel(DiffusionModelOptions<double> options, INoiseScheduler<double> scheduler, FormulaPredictor predictor,
            IdentityVae vae, Tensor<double>? noise) : base(options, scheduler)
        {
            _predictor = predictor;
            _vae = vae;
            _noise = noise;
        }

        public double[] Started { get; private set; } = Array.Empty<double>();
        public List<double[]> Blended { get; } = new();
        public List<bool> WasLastStep { get; } = new();

        public override IVAEModel<double> VAE => _vae;
        public override INoisePredictor<double> NoisePredictor => _predictor;
        public override IConditioningModule<double>? Conditioner => _conditioner;
        public override int LatentChannels => _predictor.OutputChannels;

        protected override Tensor<double> SampleNoiseTensor(int[] shape, Random rng)
        {
            var noise = _noise ?? base.SampleNoiseTensor(shape, rng);
            Started = noise.ToArray();
            return noise;
        }

        protected override Tensor<double> BlendLatentsWithMask(
            Tensor<double> generated, Tensor<double> original, Tensor<double> noise, Tensor<double> mask, int? nextTimestep)
        {
            Blended.Add(noise.ToArray());
            WasLastStep.Add(nextTimestep is null);
            return base.BlendLatentsWithMask(generated, original, noise, mask, nextTimestep);
        }
    }

    private sealed class FormulaPredictor : NoisePredictorBase<double>
    {
        private readonly int _channels;
        private readonly double _cosine;
        private readonly int _patchSize;
        private readonly bool _readsMask;

        public FormulaPredictor(int channels, double cosine, int patchSize, bool readsMask) =>
            (_channels, _cosine, _patchSize, _readsMask) = (channels, cosine, patchSize, readsMask);

        internal override int SpatialPatchSize => _patchSize;

        public override int InputChannels => _readsMask ? 2 * _channels + 1 : _channels;
        public override int OutputChannels => _channels;
        public override int BaseChannels => 1;
        public override int TimeEmbeddingDim => 1;
        public override bool SupportsCFG => false;
        public override bool SupportsCrossAttention => false;
        public override int ContextDimension => 0;

        public override Tensor<double> PredictNoise(Tensor<double> noisySample, int timestep, Tensor<double>? conditioning = null)
        {
            Assert.Equal(InputChannels, noisySample.Shape[1]);
            int plane = noisySample.Shape[2] * noisySample.Shape[3], per = InputChannels * plane;
            var input = noisySample.ToArray();
            var output = new double[noisySample.Shape[0] * _channels * plane];
            for (int i = 0; i < output.Length; i++)
            {
                int image = i / (_channels * plane) * per, offset = i % (_channels * plane);
                double x = input[image + offset];
                output[i] = 0.3 * x + _cosine * Math.Cos(x);
                if (_readsMask)
                    output[i] += 0.2 * input[image + _channels * plane + offset % plane] - 0.4 * input[image + (_channels + 1) * plane + offset];
            }

            return new Tensor<double>(new[] { noisySample.Shape[0], _channels, noisySample.Shape[2], noisySample.Shape[3] }, new Vector<double>(output));
        }

        public override Tensor<double> PredictNoiseWithEmbedding(
            Tensor<double> noisySample, Tensor<double> timeEmbedding, Tensor<double>? conditioning = null) =>
            PredictNoise(noisySample, 0, conditioning);

        protected override Vector<double> GetParameterGradients() => new(0);
    }

    private sealed class IdentityVae : VAEModelBase<double>
    {
        private readonly int _channels;
        private readonly double _loss;

        public IdentityVae(int channels, double loss) => (_channels, _loss) = (channels, loss);

        public override int InputChannels => _channels;
        public override int LatentChannels => _channels;
        public override int DownsampleFactor => 1;
        public override double LatentScaleFactor => 1.0;
        public override Tensor<double> Encode(Tensor<double> image, bool sampleMode = true) => image;
        public override (Tensor<double> Mean, Tensor<double> LogVariance) EncodeWithDistribution(Tensor<double> image) =>
            (image, new Tensor<double>(image.Shape.ToArray()));
        public override Tensor<double> Decode(Tensor<double> latent) => Map(latent, v => v + _loss);
        protected override Vector<double> GetParameterGradients() => new(0);
    }

    private sealed class FixedConditioner : IConditioningModule<double>
    {
        public int EmbeddingDimension => 1;
        public ConditioningType ConditioningType => ConditioningType.Text;
        public bool ProducesPooledOutput => false;
        public int MaxSequenceLength => 1;
        public Tensor<double> Encode(Tensor<double> input) => new(new[] { 1, 1, 1 });
        public Tensor<double> EncodeText(Tensor<double> tokenIds, Tensor<double>? attentionMask = null) => new(new[] { 1, 1, 1 });
        public Tensor<double> GetPooledEmbedding(Tensor<double> sequenceEmbeddings) => new(new[] { 1, 1 });
        public Tensor<double> GetUnconditionalEmbedding(int batchSize) => new(new[] { batchSize, 1, 1 });
        public Tensor<double> Tokenize(string text) => new(new[] { 1, 1 });
        public Tensor<double> TokenizeBatch(string[] texts) => new(new[] { texts.Length, 1 });
    }
}
