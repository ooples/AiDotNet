using System.Text;
using AiDotNet.Diffusion;
using AiDotNet.Diffusion.Control;
using AiDotNet.Diffusion.FastGeneration;
using AiDotNet.Diffusion.ImageEditing;
using AiDotNet.Diffusion.NoisePredictors;
using AiDotNet.Diffusion.TextToImage;
using AiDotNet.Diffusion.VAE;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.LinearAlgebra;
using Newtonsoft.Json.Linq;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Diffusion.Transformers;

/// <summary>
/// How a VAE's latents are scaled for the diffusion network and back, against diffusers' pipelines
/// (tools/reference-data/latent_normalization_reference.py), and what a saved model keeps of it.
/// </summary>
public class LatentNormalizationTests
{
    private const double Tolerance = 1e-12;

    private static readonly LatentNormalizationOptions Statistics = new()
    {
        ScaleFactor = 0.5,
        ShiftFactor = 0.25,
        ChannelMeans = new[] { -1.5, 2.0, 0.5, 1.0 },
        ChannelStandardDeviations = new[] { 2.0, 4.0, 0.5, 3.0 }
    };

    [Theory]
    [InlineData("stable_diffusion_3")]
    [InlineData("flux_1")]
    [InlineData("playground_v2_5")]
    [InlineData("flux_2")]
    public void ScaleAndUnscale_MatchTheDiffusersPipeline(string name)
    {
        var reference = Assert.IsType<JObject>(JObject.Parse(File.ReadAllText(FixturePath()))[name]);
        var shape = Assert.IsType<JArray>(reference["shape"]).Select(v => (int)v).ToArray();
        var vae = SmallVae(shape[1], new LatentNormalizationOptions
        {
            ScaleFactor = (double?)reference["scale"],
            ShiftFactor = (double?)reference["shift"] ?? 0.0,
            PatchSize = (int?)reference["patch_size"] ?? 1,
            ChannelMeans = Optional(reference, "means"),
            ChannelStandardDeviations = Optional(reference, "deviations")
        });
        var latents = new Tensor<double>(shape, new Vector<double>(Values(reference, "latents")));

        AssertClose(Values(reference, "encoded"), vae.ScaleLatent(latents));
        AssertClose(Values(reference, "decoded"), vae.UnscaleLatent(latents));
        AssertClose(latents.ToArray(), vae.UnscaleLatent(vae.ScaleLatent(latents)));
    }

    [Fact]
    public void Statistics_ApplyToTheChannelAxisWithAndWithoutBatchAndFrames()
    {
        var vae = SmallVae(4, Statistics);
        var single = Latents(4, 2, 3);
        var expected = vae.ScaleLatent(single).ToArray();

        AssertClose(expected, vae.ScaleLatent(Latents(1, 4, 2, 3)));
        var video = vae.ScaleLatent(Latents(1, 4, 1, 2, 3));
        Assert.Equal(new[] { 1, 4, 1, 2, 3 }, video.Shape.ToArray());
        AssertClose(expected, video);
        Assert.Equal((single.ToArray()[0] - 0.25 + 1.5) / 2.0 * 0.5, expected[0], 12);
    }

    [Fact]
    public void Statistics_RefuseALatentWithOtherChannels() =>
        Assert.Throws<ArgumentException>(() => SmallVae(4, Statistics).ScaleLatent(Latents(1, 3, 2, 3)));

    [Fact]
    public void PatchStatistics_RefuseASizeThatIsNoMultipleOfThePatch()
    {
        var vae = SmallVae(1, new LatentNormalizationOptions { PatchSize = 2, ChannelMeans = new[] { 1.0, 2.0, 3.0, 4.0 } });
        Assert.Throws<ArgumentException>(() => vae.ScaleLatent(Latents(1, 1, 3, 4)));
    }

    [Fact]
    public void WithoutNormalization_OnlyTheScaleFactorApplies()
    {
        var latents = Latents(1, 4, 2, 3);
        AssertClose(latents.ToArray().Select(v => v * 0.18215).ToArray(), SmallVae(4, null).ScaleLatent(latents));
    }

    [Fact]
    public void Validate_RefusesValuesThatCannotScale()
    {
        void Refuses<TException>(Action<LatentNormalizationOptions> change) where TException : Exception
        {
            var options = new LatentNormalizationOptions(Statistics);
            change(options);
            Assert.Throws<TException>(options.Validate);
            Assert.Throws<TException>(() => SmallVae(4, options));
        }

        Refuses<ArgumentOutOfRangeException>(o => o.ScaleFactor = 0.0);
        Refuses<ArgumentOutOfRangeException>(o => o.ShiftFactor = double.NaN);
        Refuses<ArgumentOutOfRangeException>(o => o.PatchSize = 0);
        Refuses<ArgumentOutOfRangeException>(o => o.ChannelMeans = new[] { 1.0, 2.0, double.PositiveInfinity, 3.0 });
        Refuses<ArgumentOutOfRangeException>(o => o.ChannelStandardDeviations = new[] { 1.0, 0.0, 1.0, 1.0 });
        Refuses<ArgumentException>(o => o.ChannelMeans = new[] { 1.0 });
        Assert.Throws<ArgumentException>(() => SmallVae(16, Statistics));
    }

    [Fact]
    public void Options_AreCopiedWithTheirArrays()
    {
        var given = new LatentNormalizationOptions(Statistics);
        var vae = SmallVae(4, given);
        (given.ChannelMeans ?? Array.Empty<double>())[0] = 99.0;
        (vae.LatentNormalization.ChannelStandardDeviations ?? Array.Empty<double>())[0] = 99.0;

        AssertSame(Statistics, vae.LatentNormalization);
    }

    [Fact]
    public void EveryVaeWithTheArgument_KeepsItInACopyAndAFile()
    {
        var makers = new Func<LatentNormalizationOptions?, VAEModelBase<double>>[]
        {
            normalization => SmallVae(4, normalization),
            normalization => new TemporalVAE<double>(baseChannels: 8, channelMultipliers: new[] { 1, 2 }, seed: 1, latentNormalization: normalization),
            normalization => new AutoencoderKL<double>(baseChannels: 32, channelMults: new[] { 1, 2 }, numResBlocks: 1, seed: 1, latentNormalization: normalization)
        };
        foreach (var make in makers)
        {
            var vae = make(Statistics);
            AssertSame(Statistics, vae.LatentNormalization);
            AssertSame(Statistics, Assert.IsAssignableFrom<VAEModelBase<double>>(vae.Clone()).LatentNormalization);

            var loaded = make(null);
            loaded.Deserialize(vae.Serialize());
            AssertSame(Statistics, loaded.LatentNormalization);
        }
    }

    [Fact]
    public void Model_KeepsTheNormalizationItWasTrainedWith()
    {
        var trained = Model(Statistics);
        AssertSame(Statistics, Normalization(Assert.IsAssignableFrom<LatentDiffusionModelBase<double>>(trained.Clone())));

        var whole = Model(PublishedLatentNormalizations.CogView4);
        whole.Deserialize(trained.Serialize());
        AssertSame(Statistics, Normalization(whole));

        var state = Model(PublishedLatentNormalizations.CogView4);
        state.LoadState(new MemoryStream(State(trained)));
        AssertSame(Statistics, Normalization(state));
    }

    [Fact]
    public void Model_ReadsAStateFromBeforeTheNormalization_WithItsFormerScale()
    {
        var model = Model(Statistics);
        byte[] old = WithoutNormalization(State(model), model);
        Small(model).FormerLatentScale = 1.5305;

        model.LoadState(new MemoryStream(old));

        AssertSame(new LatentNormalizationOptions { ScaleFactor = 1.5305 }, Normalization(model));
    }

    [Fact]
    public void Model_RefusesAStateFromBeforeTheNormalization_WhenTheVaeOfTheCallerHasStatistics()
    {
        var model = Model(Statistics);
        byte[] old = WithoutNormalization(State(model), model);

        var error = Assert.Throws<InvalidOperationException>(() => model.LoadState(new MemoryStream(old)));

        Assert.Contains("latentScaleFactor", error.Message);
    }

    [Fact]
    public void Model_ReadsAStateFromBeforeTheNormalization_WhenTheVaeOnlyHasAScale()
    {
        var model = Model(null);
        model.LoadState(new MemoryStream(WithoutNormalization(State(model), model)));
        Assert.Equal(0.18215, Small(model).LatentScaleFactor);
    }

    public static TheoryData<string, double, double> PublishedValues => new()
    {
        { nameof(StableDiffusion3Model<double>), 1.5305, 0.0609 },
        { nameof(StableDiffusion35Model<double>), 1.5305, 0.0609 },
        { nameof(SD3TurboModel<double>), 1.5305, 0.0609 },
        { nameof(SD3FlashModel<double>), 1.5305, 0.0609 },
        { nameof(SD3InpaintingModel<double>), 1.5305, 0.0609 },
        { nameof(ControlNetSD3Model<double>), 1.5305, 0.0609 },
        { nameof(Flux1Model<double>), 0.3611, 0.1159 },
        { nameof(FluxSchnellModel<double>), 0.3611, 0.1159 },
        { nameof(SenseFlowModel<double>), 0.3611, 0.1159 },
        { nameof(FluxInpaintingModel<double>), 0.3611, 0.1159 },
        { nameof(FlowEditModel<double>), 0.3611, 0.1159 },
        { nameof(ControlNetFluxModel<double>), 0.3611, 0.1159 },
        { nameof(ControlNetPlusPlusFluxModel<double>), 0.3611, 0.1159 },
        { nameof(HiDreamModel<double>), 0.3611, 0.1159 },
        { nameof(LuminaImage2Model<double>), 0.3611, 0.1159 },
        { nameof(OmniGen2Model<double>), 0.3611, 0.1159 },
        { nameof(Step1XEditModel<double>), 0.3611, 0.1159 },
        { nameof(CogView4Model<double>), 1.0, 0.0 },
        { nameof(PlaygroundV25Model<double>), 0.5, 0.0 }
    };

    [Theory]
    [MemberData(nameof(PublishedValues))]
    public void Model_ScalesItsLatentsWithThePublishedValues(string name, double scale, double shift)
    {
        var type = typeof(StableDiffusion3Model<>).Assembly.GetTypes().Single(t => t.Name == name + "`1").MakeGenericType(typeof(double));
        var constructor = type.GetConstructors().OrderByDescending(c => c.GetParameters().Length).First();
        var model = Assert.IsAssignableFrom<LatentDiffusionModelBase<double>>(
            constructor.Invoke(constructor.GetParameters().Select(p => p.DefaultValue).ToArray()));

        var vae = Small(model);
        Assert.Equal(scale, vae.LatentNormalization.ScaleFactor);
        Assert.Equal(shift, vae.LatentNormalization.ShiftFactor);
        Assert.Equal(name == nameof(PlaygroundV25Model<double>), vae.LatentNormalization.ChannelMeans is not null);
        Assert.NotNull(vae.FormerLatentScale);
    }

    private static StandardVAE<double> SmallVae(int channels, LatentNormalizationOptions? normalization) => new(
        latentChannels: channels, baseChannels: 8, channelMultipliers: new[] { 1, 2 }, numResBlocksPerLevel: 1, seed: 1,
        latentNormalization: normalization);

    private static StableDiffusion3Model<double> Model(LatentNormalizationOptions? normalization) => new(
        mmdit: new MMDiTNoisePredictor<double>(inputChannels: 4, hiddenSize: 16, numJointLayers: 1, numHeads: 2, contextDim: 8, seed: 1),
        vae: SmallVae(4, normalization), seed: 1);

    private static VAEModelBase<double> Small(LatentDiffusionModelBase<double> model) =>
        Assert.IsAssignableFrom<VAEModelBase<double>>(model.VAE);

    private static LatentNormalizationOptions Normalization(LatentDiffusionModelBase<double> model) => Small(model).LatentNormalization;

    private static byte[] State(LatentDiffusionModelBase<double> model)
    {
        using var stream = new MemoryStream();
        model.SaveState(stream);
        return stream.ToArray();
    }

    // Version 1 of the state: the same bytes without the normalization, which follows the scheduler's settings.
    private static byte[] WithoutNormalization(byte[] state, LatentDiffusionModelBase<double> model)
    {
        using var block = new MemoryStream();
        using (var writer = new BinaryWriter(block, Encoding.UTF8, leaveOpen: true))
        {
            writer.Write(true);
            Normalization(model).Write(writer);
        }

        byte[] removed = block.ToArray();
        int start = Enumerable.Range(0, 200).First(i => state.Skip(i).Take(removed.Length).SequenceEqual(removed));
        Assert.Equal(2, BitConverter.ToInt32(state, 0));
        return BitConverter.GetBytes(1).Concat(state.Skip(4).Take(start - 4)).Concat(state.Skip(start + removed.Length)).ToArray();
    }

    private static Tensor<double> Latents(params int[] shape)
    {
        int count = shape.Aggregate(1, (a, b) => a * b);
        return new Tensor<double>(shape, new Vector<double>(Enumerable.Range(0, count).Select(i => Math.Sin(i + 1.0)).ToArray()));
    }

    private static void AssertSame(LatentNormalizationOptions expected, LatentNormalizationOptions actual)
    {
        Assert.Equal(expected.ScaleFactor, actual.ScaleFactor);
        Assert.Equal(expected.ShiftFactor, actual.ShiftFactor);
        Assert.Equal(expected.PatchSize, actual.PatchSize);
        Assert.Equal(expected.ChannelMeans, actual.ChannelMeans);
        Assert.Equal(expected.ChannelStandardDeviations, actual.ChannelStandardDeviations);
    }

    private static void AssertClose(double[] expected, Tensor<double> actual)
    {
        var values = actual.ToArray();
        Assert.Equal(expected.Length, values.Length);
        double error = expected.Zip(values, (e, a) => Math.Abs(e - a)).Max();
        Assert.True(error <= Tolerance, $"The largest difference is {error:R}.");
    }

    private static double[]? Optional(JObject reference, string name) => reference[name] is JArray ? Values(reference, name) : null;

    private static double[] Values(JObject reference, string name) =>
        Assert.IsType<JArray>(reference[name]).Select(v => (double)v).ToArray();

    private static string FixturePath()
    {
        string relative = Path.Combine("NeuralNetworks", "ReferenceData", "latent_normalization_reference.json");
        string path = Path.Combine(AppContext.BaseDirectory, relative);
        if (File.Exists(path)) return path;
        var dir = new DirectoryInfo(AppContext.BaseDirectory);
        while (dir is not null && !File.Exists(Path.Combine(dir.FullName, "tests", "AiDotNet.Tests", relative))) dir = dir.Parent;
        return Path.Combine(dir?.FullName ?? throw new FileNotFoundException(relative), "tests", "AiDotNet.Tests", relative);
    }
}
