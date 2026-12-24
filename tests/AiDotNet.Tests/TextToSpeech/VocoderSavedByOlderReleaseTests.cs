using AiDotNet.Enums;
using AiDotNet.Models;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.TextToSpeech;
using AiDotNet.TextToSpeech.Vocoders;
using Newtonsoft.Json;
using Newtonsoft.Json.Linq;
using Xunit;

namespace AiDotNet.Tests.TextToSpeech;

/// <summary>Vocoders saved by release 0.236.1, from before the options that now choose their official layers existed, load
/// with the layers they were trained with and make the waveform they made then.</summary>
public class VocoderSavedByOlderReleaseTests
{
    private static readonly Lazy<JObject> Saved = new(() => JObject.Parse(File.ReadAllText(
        Path.Combine(AppContext.BaseDirectory, "TextToSpeech", "ReferenceData", "vocoders_saved_by_0.236.1.json"))));

    private static NeuralNetworkArchitecture<double> Architecture()
        => new(InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: 4, outputSize: 16) { RandomSeed = 7 };

    private static VocoderBase<double> Create(string name) => name switch
    {
        "MelGAN" => new MelGAN<double>(Architecture(), new MelGANOptions
        {
            Ngf = 1, UpsampleRates = [4, 4], DiscriminatorWidthDivisor = 16, MelChannels = 4, FftSize = 64, WindowSize = 64, HopSize = 16,
            SampleRate = 4000, SegmentSize = 512,
        }),
        "MultiBandMelGAN" => new MultiBandMelGAN<double>(Architecture(), new MultiBandMelGANOptions
        {
            MelChannels = 4, FftSize = 64, WindowSize = 48, HopSize = 16, SampleRate = 4000, UpsampleRates = [2, 2], UpsampleInitialChannels = 4,
            ResidualLayers = 1, DiscriminatorWidthDivisor = 16, MelMinFrequency = 0, MelMaxFrequency = 2000, FullBandFftSizes = [64],
            FullBandWindowSizes = [40], FullBandHopSizes = [8], SubBandFftSizes = [32], SubBandWindowSizes = [16],
            SubBandHopSizes = [4], SegmentSize = 512,
        }),
        "BigVGAN" => new BigVGAN<double>(Architecture(), new BigVGANOptions
        {
            MelChannels = 4, FftSize = 64, WindowSize = 64, HopSize = 16, SampleRate = 4000, MelMaxFrequency = 2000, UpsampleRates = [4, 4],
            UpsampleKernelSizes = [8, 8], UpsampleInitialChannels = 4, ResblockKernelSizes = [3], ResblockDilationSizes = [[1]],
            DiscriminatorPeriods = [2], DiscriminatorWidthDivisor = 32, ResolutionDiscriminatorChannels = 1, ResolutionFftSizes = [64],
            ResolutionHopSizes = [8], ResolutionWindowSizes = [40], SegmentSize = 512,
        }),
        "Vocos" => new Vocos<double>(Architecture(), new VocosOptions
        {
            MelChannels = 4, FftSize = 64, HopSize = 16, SampleRate = 4000, ConvNeXtDim = 4, NumBackboneBlocks = 1, IntermediateDim = 8,
            DiscriminatorPeriods = [2], DiscriminatorWidthDivisor = 32, ResolutionDiscriminatorChannels = 1, ResolutionFftSizes = [64],
            ResolutionHopSizes = [16], ResolutionWindowSizes = [64], SegmentSize = 128,
        }),
        "FreGrad" => new FreGrad<double>(Architecture(), new FreGradOptions
        {
            MelChannels = 4, FftSize = 64, WindowSize = 64, HopSize = 16, SampleRate = 4000, MelMinFrequency = 0, MelMaxFrequency = 2000,
            ResChannels = 4, NumResLayers = 2, DilationCycle = 2, UpsampleStrides = [2, 4], CropFrames = 8, SamplingSeed = 3,
        }),
        _ => throw new ArgumentOutOfRangeException(nameof(name)),
    };

    private static void AssertOldSettings(object options)
    {
        switch (options)
        {
            case MelGANOptions o: Assert.Equal(3, o.ResidualOutputKernelSize); break;
            case MultiBandMelGANOptions o: Assert.Equal(3, o.ResidualOutputKernelSize); break;
            case BigVGANOptions o: Assert.False(o.SnakeBeta); break;
            case VocosOptions o:
                Assert.False(o.MultiBandResolutionDiscriminators);
                Assert.True(o.AverageFeatureLayers);
                break;
            case FreGradOptions o:
                Assert.False(o.FilterPrior);
                Assert.False(o.FilterSubBands);
                break;
            default: Assert.Fail($"No expectation for {options.GetType().Name}."); break;
        }
    }

    [Theory]
    [InlineData("MelGAN")]
    [InlineData("MultiBandMelGAN")]
    [InlineData("BigVGAN")]
    [InlineData("Vocos")]
    [InlineData("FreGrad")]
    public void AModelFileOfTheOldRelease_LoadsWithItsOwnNetwork(string name)
    {
        var entry = Assert.IsType<JObject>(Saved.Value[name]);
        var mel = new Tensor<double>(Assert.IsType<JArray>(Saved.Value["mel"]).ToObject<double[]>() ?? [], [1, 4, 3]);
        using var model = Create(name);
        string path = Path.Combine(Path.GetTempPath(), $"aidn-{Guid.NewGuid():N}.bin");
        try
        {
            File.WriteAllBytes(path, Convert.FromBase64String((string?)entry["saved"] ?? ""));
            model.LoadModel(path);
        }
        finally { File.Delete(path); }

        AssertOldSettings(model.GetOptions());
        var expected = Assert.IsType<JArray>(entry["wave"]).ToObject<double[]>() ?? [];
        var actual = model.MelToWaveform(mel).ToArray();
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++) Assert.Equal(expected[i], actual[i], 9);
    }

    [Theory]
    [InlineData("resolutionfftsizes", "[2048,1024,512]")]
    [InlineData("resolutionhopsizes", "[512,256,128]")]
    [InlineData("resolutionwindowsizes", "[2048,1024,512]")]
    public void ExplicitResolution_PreservesTheEntireSet(string setting, string sizes)
    {
        var json = new JObject { ["numdiffusionsteps"] = 50, [setting] = JArray.Parse(sizes) };
        var saved = JsonConvert.DeserializeObject<VocosOptions>(json.ToString());
        var defaults = new VocosOptions();
        Assert.NotNull(saved);
        Assert.Equal(defaults.ResolutionFftSizes, saved.ResolutionFftSizes);
        Assert.Equal(defaults.ResolutionHopSizes, saved.ResolutionHopSizes);
        Assert.Equal(defaults.ResolutionWindowSizes, saved.ResolutionWindowSizes);
        AssertOldSettings(saved);
    }

    [Fact]
    public void LegacyMarker_OnlyFillsMissingSettings()
    {
        const string json = """{"NumDiffusionSteps":50,"snakebeta":true,"ResidualOutputKernelSize":1,"FilterPrior":true,"multiBandResolutionDiscriminators":true,"averageFeatureLayers":false}""";
        Assert.True(JsonConvert.DeserializeObject<BigVGANOptions>(json)!.SnakeBeta);
        Assert.Equal(1, JsonConvert.DeserializeObject<MelGANOptions>(json)!.ResidualOutputKernelSize);
        Assert.Equal(1, JsonConvert.DeserializeObject<MultiBandMelGANOptions>(json)!.ResidualOutputKernelSize);
        var freGrad = JsonConvert.DeserializeObject<FreGradOptions>(json)!;
        Assert.True(freGrad.FilterPrior);
        Assert.False(freGrad.FilterSubBands);
        var vocos = JsonConvert.DeserializeObject<VocosOptions>(json)!;
        Assert.True(vocos.MultiBandResolutionDiscriminators);
        Assert.False(vocos.AverageFeatureLayers);
    }

    [Fact]
    public void Vocos_UpgradedResolutionsSurviveNamedBinaryRoundTrips()
    {
        var source = JsonConvert.DeserializeObject<VocosOptions>("""{"NumDiffusionSteps":50}""")!;
        for (int generation = 0; generation < 2; generation++)
        {
            var options = new VocosOptions { MultiBandResolutionDiscriminators = false };
            string before = options.AddedNetworkSettings;
            var saving = new ModelStateRegistry<double>();
            saving.DeclareOptions("vocoder", () => source);
            using var stream = new MemoryStream();
            using (var writer = new BinaryWriter(stream, System.Text.Encoding.UTF8, leaveOpen: true))
                saving.WriteAll(writer);
            stream.Position = 0;
            var loading = new ModelStateRegistry<double>();
            loading.DeclareOptions("vocoder", () => options);
            using var reader = new BinaryReader(stream);
            loading.ReadAll(reader);
            Assert.Equal(stream.Length, stream.Position);
            AssertOldSettings(options);
            Assert.Equal(new[] { 1024, 2048, 512 }, options.ResolutionFftSizes);
            Assert.Equal(new[] { 120, 240, 50 }, options.ResolutionHopSizes);
            Assert.Equal(new[] { 600, 1200, 240 }, options.ResolutionWindowSizes);
            Assert.NotEqual(before, options.AddedNetworkSettings);
            Assert.Equal(source.AddedNetworkSettings, options.AddedNetworkSettings);
            source = options;
        }
    }

    [Theory]
    [InlineData(typeof(MelGANOptions))]
    [InlineData(typeof(MultiBandMelGANOptions))]
    [InlineData(typeof(BigVGANOptions))]
    [InlineData(typeof(VocosOptions))]
    [InlineData(typeof(FreGradOptions))]
    public void OptionsWrittenAsJsonByTheOldRelease_KeepTheirNetwork(Type type)
    {
        var old = JsonConvert.DeserializeObject("{\"NumDiffusionSteps\":50}", type);
        Assert.NotNull(old);
        AssertOldSettings(old);

        // Written again, the settings are in the file and stay; a file of this release keeps this release's defaults.
        var again = JsonConvert.DeserializeObject(JsonConvert.SerializeObject(old), type);
        Assert.NotNull(again);
        AssertOldSettings(again);
        // (Json.NET adds to a list that already holds its defaults unless told to replace it.)
        var replace = new JsonSerializerSettings { ObjectCreationHandling = ObjectCreationHandling.Replace };
        var current = JsonConvert.SerializeObject(Activator.CreateInstance(type));
        Assert.Equal(current, JsonConvert.SerializeObject(JsonConvert.DeserializeObject(current, type, replace)));
    }
}
