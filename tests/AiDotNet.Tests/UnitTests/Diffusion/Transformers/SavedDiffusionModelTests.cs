using AiDotNet.Data.Loaders;
using AiDotNet.Diffusion;
using AiDotNet.Diffusion.NoisePredictors;
using AiDotNet.Diffusion.Schedulers;
using AiDotNet.Diffusion.TextToImage;
using AiDotNet.Diffusion.VAE;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Models.Parameters;
using AiDotNet.Models.Results;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;
using Newtonsoft.Json;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Diffusion.Transformers;

/// <summary>Saving and loading diffusion models, one small model per network family, and files of earlier releases.</summary>
public class SavedDiffusionModelTests
{
    public static TheoryData<string> Families =>
        new() { "unet", "dit", "sit", "flagdit", "emmdit" };

    [Theory]
    [MemberData(nameof(Families))]
    public async Task Builder_SavedResult_PredictsTheSameAfterLoading(string family)
    {
        var model = Create(family);
        model.TrainingSampleSpace = DiffusionTrainingSampleSpace.Latent;
        var x = Latents(family);
        var optimizer = new AdamOptimizer<float, Tensor<float>, Tensor<float>>(model,
            new AdamOptimizerOptions<float, Tensor<float>, Tensor<float>>
            {
                MaxIterations = 2, BatchSize = 2, UseEarlyStopping = false, InitialLearningRate = 1e-3
            });
        var result = await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(model)
            .ConfigureOptimizer(optimizer)
            .ConfigureDataLoader(DataLoaders.FromTensors(x, x))
            .BuildAsync();
        var expected = result.Predict(x).ToArray();

        string path = Path.GetTempFileName();
        try
        {
            result.SaveModel(path);
            var loaded = AiModelResult<float, Tensor<float>, Tensor<float>>.LoadModel(path, _ => Create(family));
            Assert.Equal(expected, loaded.Predict(x).ToArray());
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Theory]
    [MemberData(nameof(Families))]
    public void FilesOfTheReleasedVersion_LoadWithTheSchedulerTheyWereSavedWith(string family)
    {
        var source = WithNonzeroWeights(Create(family, scheduler: DefaultSchedulerOfTheReleasedVersion(family)));
        var x = Latents(family);
        var expected = source.Predict(x).ToArray();

        var target = Create(family, seed: 2);
        Assert.NotEqual(expected, target.Predict(x).ToArray());
        target.LoadState(new MemoryStream(InReleasedLayout(source)));
        Assert.Null(target.UsedSeed); // The version 1 header did not record a seed.
        Assert.Equal(source.GetParameterChunks().Select(c => c.ToArray()), target.GetParameterChunks().Select(c => c.ToArray()));
        Assert.Equal(expected, target.Predict(x).ToArray());
    }

    [Theory]
    [MemberData(nameof(Families))]
    public void WeightsInTheReleasedLayout_StillLoad(string family)
    {
        var source = WithNonzeroWeights(Create(family));
        var x = Latents(family);
        var expected = source.Predict(x).ToArray();

        var target = Create(family, seed: 2);
        Assert.NotEqual(expected, target.Predict(x).ToArray());
        target.LoadState(new MemoryStream(WithReleasedWeightEncoding(source)));
        Assert.Equal(source.UsedSeed, target.UsedSeed);
        Assert.Equal(source.GetParameterChunks().Select(c => c.ToArray()), target.GetParameterChunks().Select(c => c.ToArray()));
        Assert.Equal(expected, target.Predict(x).ToArray());
    }

    [Fact]
    public void FactoryFreeLoadOfInjectedComponents_RequiresTheFactoryOverload()
    {
        using var model = Create("flagdit");
        // Supply a small JSON skeleton to exercise the factory-free path without allocating the
        // full-size default network. Its dimensions differ from those of the injected predictor.
        var skeleton = new Dictionary<string, object>
        {
            ["$type"] = model.GetType().AssemblyQualifiedName ?? string.Empty,
            ["options"] = new DiffusionModelOptions<float>
            {
                NoisePredictor = new DiffusionNoisePredictorOptions
                {
                    HiddenSize = 64, NumLayers = 2, NumHeads = 2, NumKeyValueHeads = 1
                },
                Vae = new DiffusionVaeOptions { BaseChannels = 8, NumResBlocksPerLevel = 1 }
            }
        };
        var json = JsonConvert.SerializeObject(new
        {
            OptimizationResult = new { BestSolution = skeleton },
            SerializedModelData = model.Serialize()
        });

        var result = new AiModelResult<float, Tensor<float>, Tensor<float>>();
        var error = Assert.Throws<InvalidOperationException>(() => result.Deserialize(System.Text.Encoding.UTF8.GetBytes(json)));
        Assert.Contains("LoadModel(filePath, modelFactory)", error.Message);
        Assert.Contains("noise predictor", error.Message);
        Assert.Contains("do not fit this LuminaImage2Model", error.ToString());
    }

    [Fact]
    public void WeightsOfAnotherNetwork_AreRefusedWithWhatToDo()
    {
        var state = WithReleasedWeightEncoding(Create("flagdit"));
        var other = Create("flagdit", hiddenSize: 64);

        var error = Assert.Throws<InvalidOperationException>(() => other.LoadState(new MemoryStream(state)));
        Assert.Contains("do not fit this LuminaImage2Model", error.Message);
        Assert.Contains("trained again", error.Message);
    }

    [Fact]
    public void AnotherScheduler_IsRefusedWithWhatToDo()
    {
        // A non-default scheduler supplied by the caller is never safe to silently override.
        using var former = WithNonzeroWeights(
            Create("flagdit", scheduler: new DDIMScheduler<float>(SchedulerConfig<float>.CreateStableDiffusion())));
        using var today = new MemoryStream();
        former.SaveState(today);

        foreach (var (state, advice, seed) in new[]
                 {
                     (InReleasedLayout(former), "Pass that scheduler to the model's constructor", (int?)null),
                     (WithReleasedWeightEncoding(former), "Pass the checkpoint's scheduler ('ddim'", former.UsedSeed),
                     (today.ToArray(), "Pass the checkpoint's scheduler ('ddim'", former.UsedSeed),
                 })
        {
            using var different = Create("flagdit", scheduler: new DDIMScheduler<float>(SchedulerConfig<float>.CreateRectifiedFlow()));
            var error = Assert.Throws<InvalidOperationException>(() => different.LoadState(new MemoryStream(state)));
            Assert.Contains(advice, error.Message);
            Assert.Contains("model's constructor through its scheduler argument", error.Message);

            using var same = Create("flagdit", seed: 2, scheduler: new DDIMScheduler<float>(SchedulerConfig<float>.CreateStableDiffusion()));
            same.LoadState(new MemoryStream(state));
            Assert.Equal(seed, same.UsedSeed);
            Assert.Equal(former.Predict(Latents("flagdit")).ToArray(), same.Predict(Latents("flagdit")).ToArray());
        }
    }

    [Fact]
    public void ASchedulerSavedBeforeItHadAShift_LoadsWithoutOne()
    {
        // In 0.237.0 this scheduler had no shift setting, so its files name none and it sampled unshifted.
        var plain = new FlowMatchingScheduler<double>(SchedulerConfig<double>.CreateRectifiedFlow());
        string json = "{\"Config\":" + JsonConvert.SerializeObject(plain.Config) + "}";
        var loaded = JsonConvert.DeserializeObject<FlowMatchingScheduler<double>>(json);

        Assert.NotNull(loaded);
        plain.SetTimesteps(5);
        loaded.SetTimesteps(5);
        Assert.Equal(plain.Timesteps, loaded.Timesteps);
        var sample = new Vector<double>(new[] { 0.5, -1.0 });
        var output = new Vector<double>(new[] { 0.25, 2.0 });
        foreach (int step in plain.Timesteps)
            Assert.Equal(plain.Step(output, step, sample, 0.0).ToArray(), loaded.Step(output, step, sample, 0.0).ToArray());
    }

    /// <summary>The scheduler the family's model had in 0.237.0 when its constructor was given none.</summary>
    private static INoiseScheduler<float> DefaultSchedulerOfTheReleasedVersion(string family) => family switch
    {
        "dit" => new DDIMScheduler<float>(new SchedulerConfig<float>(
            trainTimesteps: 1000, betaStart: 0.0001f, betaEnd: 0.02f, betaSchedule: BetaSchedule.SquaredCosine,
            predictionType: DiffusionPredictionType.Epsilon)),
        "flagdit" => new DDIMScheduler<float>(SchedulerConfig<float>.CreateRectifiedFlow()),
        _ => new DDIMScheduler<float>(SchedulerConfig<float>.CreateStableDiffusion()),
    };

    /// <summary>
    /// The model's state as 0.237.0 wrote it: version 1, six settings of the scheduler without its kind, no scalar width, and
    /// every value a double.
    /// </summary>
    private static byte[] InReleasedLayout(LatentDiffusionModelBase<float> model)
    {
        using var released = new MemoryStream();
        using var writer = new BinaryWriter(released);
        var config = model.Scheduler.Config;
        writer.Write(1);
        writer.Write(config.TrainTimesteps);
        writer.Write((double)config.BetaStart);
        writer.Write((double)config.BetaEnd);
        writer.Write((int)config.BetaSchedule);
        writer.Write((int)config.PredictionType);
        writer.Write(config.ClipSample);
        WriteReleasedChunks(writer, model.GetParameterChunks().Select(chunk => chunk.ToArray()).ToList());
        return released.ToArray();
    }

    /// <summary>Keep the version 3 scheduler and seed and vary only the weight encoding.</summary>
    private static byte[] WithReleasedWeightEncoding(LatentDiffusionModelBase<float> model)
    {
        using var current = new MemoryStream();
        model.SaveState(current);
        current.Position = 0;
        using var reader = new BinaryReader(current);
        Assert.Equal(3, reader.ReadInt32());
        _ = DiffusionSchedulerCheckpoint<float>.ReadAndResolve(reader, model.Scheduler);
        int headerLength = checked((int)current.Position);
        Assert.Equal(ChunkedParameterPayload<float>.Marker, reader.ReadInt32());
        var chunks = ChunkedParameterPayload<float>.ReadAfterMarker(reader)
            .Select(chunk => chunk.ToArray()).ToList();

        using var released = new MemoryStream();
        using var writer = new BinaryWriter(released);
        writer.Write(current.GetBuffer(), 0, headerLength);
        WriteReleasedChunks(writer, chunks);
        writer.Flush();
        // Only the weight encoding changed. Preserve the version 3 seed flag and optional seed verbatim.
        current.CopyTo(released);
        return released.ToArray();
    }

    private static void WriteReleasedChunks(BinaryWriter writer, List<float[]> chunks)
    {
        writer.Write(ChunkedParameterPayload<float>.ReleasedMarker);
        writer.Write(chunks.Count);
        foreach (var chunk in chunks)
        {
            writer.Write(chunk.Length);
            foreach (float value in chunk) writer.Write((double)value);
        }
    }

    /// <summary>An untrained network's output layer is zero, so its predictions would not show whether the weights were loaded.</summary>
    internal static LatentDiffusionModelBase<float> WithNonzeroWeights(LatentDiffusionModelBase<float> model)
    {
        int offset = 0;
        model.SetParameterChunks(model.GetParameterChunks().Select(chunk =>
        {
            int start = offset;
            offset += chunk.Length;
            var values = chunk.ToArray().Select((value, i) => value + 0.05f * (float)Math.Sin(0.7 * (start + i))).ToArray();
            return new Tensor<float>(new[] { values.Length }, new Vector<float>(values));
        }).ToList());
        return model;
    }

    private static int Channels(string family) => family is "unet" or "dit" ? 4 : 16;

    internal static Tensor<float> Latents(string family)
    {
        int channels = Channels(family);
        return new Tensor<float>(new[] { 2, channels, 8, 8 }, new Vector<float>(
            Enumerable.Range(0, 2 * channels * 64).Select(i => (float)Math.Sin(0.37 * i)).ToArray()));
    }

    internal static LatentDiffusionModelBase<float> Create(
        string family, int seed = 1, int hiddenSize = 32, INoiseScheduler<float>? scheduler = null)
    {
        int channels = Channels(family);
        var options = new DiffusionModelOptions<float> { Seed = seed };
        var vae = new StandardVAE<float>(inputChannels: 3, latentChannels: channels, baseChannels: 8,
            channelMultipliers: new[] { 1, 2 }, numResBlocksPerLevel: 1, seed: seed);
        return family switch
        {
            "unet" => new StableDiffusion15Model<float>(options: options, scheduler: scheduler, vae: vae, seed: seed,
                unet: new UNetNoisePredictor<float>(baseChannels: 32, channelMultipliers: new[] { 1, 2 }, numResBlocks: 1,
                    attentionResolutions: new[] { 1 }, contextDim: 16, numHeads: 2, inputHeight: 8, seed: seed)),
            "dit" => new PixArtModel<float>(options: options, scheduler: scheduler, vae: vae, seed: seed,
                dit: new DiTNoisePredictor<float>(hiddenSize: hiddenSize, numLayers: 2, numHeads: 2, contextDim: 16,
                    latentSpatialSize: 8, seed: seed)),
            "sit" => new CogView4Model<float>(options: options, scheduler: scheduler, vae: vae, seed: seed,
                predictor: new SiTPredictor<float>(inputChannels: 16, hiddenSize: hiddenSize, numLayers: 2, numHeads: 2, seed: seed)),
            "flagdit" => new LuminaImage2Model<float>(options: options, scheduler: scheduler, vae: vae, seed: seed,
                predictor: new FlagDiTPredictor<float>(hiddenSize: hiddenSize, numLayers: 2, numHeads: 2, numKVHeads: 1,
                    contextDim: 16, latentSize: 8, seed: seed)),
            "emmdit" => new MeissonicModel<float>(options: options, scheduler: scheduler, vae: vae, seed: seed,
                predictor: new EMMDiTPredictor<float>(inputChannels: 16, contextDim: 16, seed: seed,
                    hiddenSizeOverride: hiddenSize, numLayersOverride: 2, numHeadsOverride: 2)),
            _ => throw new ArgumentOutOfRangeException(nameof(family), family, "Unknown network family.")
        };
    }
}
