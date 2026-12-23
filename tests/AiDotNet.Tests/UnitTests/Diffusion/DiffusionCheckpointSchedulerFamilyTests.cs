using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using AiDotNet.Diffusion;
using AiDotNet.Diffusion.FastGeneration;
using AiDotNet.Diffusion.NoisePredictors;
using AiDotNet.Diffusion.Schedulers;
using AiDotNet.Diffusion.TextToImage;
using AiDotNet.Diffusion.VAE;
using AiDotNet.Diffusion.Video.WorldModels;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Diffusion;

/// <summary>
/// The <see cref="DiffusionModelBase{T}"/> checkpoint records its scheduler family and settings (payload version 2),
/// and a version 1 payload, which recorded six config values and no family, loads under the scheduler its model used
/// by default before that default changed (#3120, #3165).
/// </summary>
public class DiffusionCheckpointSchedulerFamilyTests
{
    private static readonly int[] VideoLatent = { 1, 16, 16, 16 };
    private static readonly int[] OmniGenLatent = { 1, 4, 32, 32 };

    private static DIAMONDModel<float> Diamond(INoiseScheduler<float>? scheduler = null)
        => new(
            scheduler: scheduler,
            predictor: new DiTNoisePredictor<float>(
                inputChannels: 16, hiddenSize: 64, numLayers: 2, numHeads: 2, patchSize: 2,
                contextDim: 4096, latentSpatialSize: 16, seed: 42),
            temporalVAE: new TemporalVAE<float>(
                inputChannels: 3, latentChannels: 16, baseChannels: 16,
                channelMultipliers: new[] { 1, 2 }, numTemporalLayers: 1, temporalKernelSize: 3,
                causalMode: true, latentScaleFactor: 0.13025, seed: 42));

    private static CosmosModel<float> Cosmos(INoiseScheduler<float>? scheduler = null)
        => new(
            scheduler: scheduler,
            predictor: new DiTNoisePredictor<float>(
                inputChannels: 16, hiddenSize: 64, numLayers: 2, numHeads: 2, patchSize: 2,
                contextDim: 4096, latentSpatialSize: 16, seed: 42),
            temporalVAE: new TemporalVAE<float>(
                inputChannels: 3, latentChannels: 16, baseChannels: 16,
                channelMultipliers: new[] { 1, 2 }, numTemporalLayers: 1, temporalKernelSize: 3,
                causalMode: true, latentScaleFactor: 0.13025, seed: 42));

    private static OmniGenModel<float> OmniGen(INoiseScheduler<float>? scheduler = null)
        => new(
            scheduler: scheduler,
            dit: new DiTNoisePredictor<float>(
                inputChannels: 4, hiddenSize: 64, numLayers: 2, numHeads: 2,
                patchSize: 2, contextDim: 2048, seed: 42),
            vae: new StandardVAE<float>(
                inputChannels: 3, latentChannels: 4, baseChannels: 16,
                channelMultipliers: new[] { 1, 2 }, numResBlocksPerLevel: 1,
                latentScaleFactor: 0.18215, seed: 42),
            seed: 42);

    private static ConsistencyModel<float> Consistency()
        => new(
            noisePredictor: new UNetNoisePredictor<float>(inputChannels: 4, outputChannels: 4, baseChannels: 32,
                channelMultipliers: new[] { 1, 2 }, numResBlocks: 1, attentionResolutions: new[] { 1 }, contextDim: 768,
                numHeads: 4, inputHeight: 8, seed: 42),
            vae: new StandardVAE<float>(inputChannels: 3, latentChannels: 4, baseChannels: 16,
                channelMultipliers: new[] { 1, 2 }, numResBlocksPerLevel: 1, seed: 42),
            seed: 42);

    private static byte[] Save(DiffusionModelBase<float> model)
    {
        using var stream = new MemoryStream();
        model.SaveState(stream);
        return stream.ToArray();
    }

    private static void Load(DiffusionModelBase<float> model, byte[] payload)
    {
        using var stream = new MemoryStream(payload);
        model.LoadState(stream);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void EarlierVersionTwoRecords_UseHistoricalDefaultsForRebuildAndReuse(bool flow)
    {
        var config = NonDefaultConfig(DiffusionPredictionType.VPrediction);
        INoiseScheduler<float> original = flow
            ? new FlowMatchingScheduler<float>(config)
            : new EulerDiscreteScheduler<float>(config);
        var current = Record(original);
        using var reader = new BinaryReader(new MemoryStream(current));
        reader.ReadString(); // family
        reader.BaseStream.Position += 5 * sizeof(int) + 3 * sizeof(double) + 3 * sizeof(bool);
        int header = (int)reader.BaseStream.Position;
        int count = reader.ReadInt32();
        using var legacy = new MemoryStream();
        using var writer = new BinaryWriter(legacy, System.Text.Encoding.UTF8, leaveOpen: true);
        writer.Write(current, 0, header);
        writer.Write(flow ? count - 1 : 0);
        for (int i = 0; i < count; i++)
        {
            int start = (int)reader.BaseStream.Position;
            string key = reader.ReadString();
            byte tag = reader.ReadByte();
            reader.BaseStream.Position += tag switch
            {
                0 => 0, 1 => sizeof(int), 2 => sizeof(double), 3 => sizeof(bool),
                _ => throw new InvalidDataException()
            };
            if (flow && key != "invert_sigmas")
                writer.Write(current, start, (int)reader.BaseStream.Position - start);
        }
        writer.Flush();
        legacy.Position = 0;
        using var input = new BinaryReader(legacy);
        Assert.Equal(current, Record(DiffusionSchedulerCheckpoint<float>.ReadScheduler(input)!));
        legacy.Position = 0;
        NoiseSchedulerBase<float> changed = flow
            ? new FlowMatchingScheduler<float>(config) { InvertSigmas = true }
            : new EulerDiscreteScheduler<float>(config, true);
        changed.CreatedByDiffusionModel = true;
        Assert.Equal(current, Record(DiffusionSchedulerCheckpoint<float>.ReadAndResolve(input, changed)));
    }

    private static byte[] Record(INoiseScheduler<float> scheduler)
    {
        using var stream = new MemoryStream();
        using (var writer = new BinaryWriter(stream, System.Text.Encoding.UTF8, leaveOpen: true))
            DiffusionSchedulerCheckpoint<float>.Write(writer, scheduler);
        return stream.ToArray();
    }

    /// <summary>
    /// The payload the pre-#3120 SaveState wrote for <paramref name="model"/>: version 1, the six config values of its
    /// scheduler, then the same parameter block.
    /// </summary>
    private static byte[] Version1Payload(DiffusionModelBase<float> model)
    {
        byte[] current = Save(model);
        int parameterOffset = sizeof(int) + Record(model.Scheduler).Length;
        var config = model.Scheduler.Config;

        using var stream = new MemoryStream();
        using (var writer = new BinaryWriter(stream, System.Text.Encoding.UTF8, leaveOpen: true))
        {
            writer.Write(1);
            writer.Write(config.TrainTimesteps);
            writer.Write((double)config.BetaStart);
            writer.Write((double)config.BetaEnd);
            writer.Write((int)config.BetaSchedule);
            writer.Write((int)config.PredictionType);
            writer.Write(config.ClipSample);
            writer.Write(current, parameterOffset, current.Length - parameterOffset);
        }

        return stream.ToArray();
    }

    private static SchedulerConfig<float> NonDefaultConfig(DiffusionPredictionType prediction)
        => new(1000, 0.00085f, 0.012f, BetaSchedule.ScaledLinear, clipSample: true, predictionType: prediction)
        {
            TimestepSpacing = TimestepSpacing.Leading,
            StepsOffset = 1,
            SetAlphaToOne = true,
            SnrShiftScale = 2.0,
        };

    /// <summary>One scheduler of every family, each with settings away from its constructor defaults.</summary>
    public static IEnumerable<object[]> EveryFamilyWithNonDefaultSettings()
    {
        var eps = NonDefaultConfig(DiffusionPredictionType.Epsilon);
        var v = NonDefaultConfig(DiffusionPredictionType.VPrediction);
        var schedulers = new INoiseScheduler<float>[]
        {
            new DDIMScheduler<float>(eps),
            new DDPMScheduler<float>(eps),
            new PNDMScheduler<float>(eps),
            new EulerDiscreteScheduler<float>(v, useKarrasSigmas: true, sigmaMin: 0.002, sigmaMax: 700.0, continuousTimesteps: true),
            new EulerAncestralDiscreteScheduler<float>(eps),
            new HeunDiscreteScheduler<float>(eps),
            new LMSDiscreteScheduler<float>(eps, order: 3),
            new DEISMultistepScheduler<float>(eps, order: 2),
            new SASolverScheduler<float>(eps, order: 2),
            new DPMSolverMultistepScheduler<float>(eps, solverOrder: 3),
            new DPMSolverV3Scheduler<float>(eps, solverOrder: 2),
            new DPMSolverSinglestepScheduler<float>(eps),
            new DPMSolverSDEScheduler<float>(eps),
            new EDMDPMSolverMultistepScheduler<float>(eps, sigmaMin: 0.01, sigmaMax: 5.0, sigmaData: 0.6, rho: 5.0,
                solverOrder: 1),
            new UniPCScheduler<float>(eps, solverOrder: 3, useCorrectorStep: false),
            new UniPCMultistepScheduler<float>(v, solverOrder: 3, useFlowSigmas: true, flowShift: 3.0),
            new LCMScheduler<float>(eps, originalInferenceSteps: 25),
            new ConsistencyModelScheduler<float>(eps, sigmaMin: 0.01, sigmaMax: 40.0),
            new FlowMatchingScheduler<float>(v, shift: 2.0, useDynamicShifting: true, baseShift: 0.4, maxShift: 1.2,
                baseImageSequenceLength: 128, maxImageSequenceLength: 2048,
                dynamicShiftRule: FlowMatchingDynamicShiftRule.SquareRootLinearTimeShift, shiftTerminal: 0.2)
            {
                SigmaGrid = FlowMatchingSigmaGrid.SchedulerDefault,
                InvertSigmas = true,
            },
            new FlowDPMSolverScheduler<float>(v, solverOrder: 1),
            new RectifiedFlowScheduler<float>(v),
            new DiscretizedRFScheduler<float>(v),
            new VariationalRFScheduler<float>(v, noiseScale: 0.2),
            new PeRFlowScheduler<float>(v, numSegments: 2),
            new ExFMScheduler<float>(v),
            new StochasticInterpolantScheduler<float>(v, stochasticity: 0.25),
            new HybridODESDEScheduler<float>(v, transitionPoint: 0.5),
        };
        return schedulers.Select(s => new object[] { s.GetType().Name, s });
    }

    [Fact]
    public void EveryLibraryScheduler_HasAFamilyWithAUniqueId()
    {
        var registered = new HashSet<Type>(DiffusionSchedulerCheckpoint<float>.SchedulerTypes);
        var missing = typeof(NoiseSchedulerBase<>).Assembly.GetTypes()
            .Where(t => t.IsClass && !t.IsAbstract && t.IsGenericTypeDefinition && t.GetGenericArguments().Length == 1
                && DerivesFromSchedulerBase(t))
            .Select(t => t.MakeGenericType(typeof(float)))
            .Where(t => !registered.Contains(t))
            .Select(t => t.Name)
            .ToList();
        Assert.Empty(missing);

        var ids = DiffusionSchedulerCheckpoint<float>.FamilyIds.ToList();
        Assert.Equal(ids.Count, ids.Distinct(StringComparer.Ordinal).Count());
        Assert.DoesNotContain(DiffusionSchedulerCheckpoint<float>.ExternalFamilyId, ids);
        Assert.Equal(ids.Count, EveryFamilyWithNonDefaultSettings().Count());
    }

    private static bool DerivesFromSchedulerBase(Type type)
    {
        for (Type? current = type.BaseType; current is not null; current = current.BaseType)
        {
            if (current.IsGenericType && current.GetGenericTypeDefinition() == typeof(NoiseSchedulerBase<>)) return true;
        }

        return false;
    }

    [Theory]
    [MemberData(nameof(EveryFamilyWithNonDefaultSettings))]
    public void EveryFamily_RebuildsWithTheSameSettings(string name, INoiseScheduler<float> scheduler)
    {
        byte[] record = Record(scheduler);
        Assert.NotEqual(DiffusionSchedulerCheckpoint<float>.ExternalFamilyId,
            DiffusionSchedulerCheckpoint<float>.FamilyIdOf(scheduler));

        using var stream = new MemoryStream(record);
        using var reader = new BinaryReader(stream);
        var rebuilt = DiffusionSchedulerCheckpoint<float>.ReadScheduler(reader);

        Assert.NotNull(rebuilt);
        Assert.Equal(scheduler.GetType(), rebuilt?.GetType());
        Assert.Equal(stream.Length, stream.Position);
        // Every setting and config value the record holds survives the rebuild.
        Assert.True(record.SequenceEqual(Record(rebuilt ?? scheduler)), name);
    }

    [Fact]
    public void CallerSuppliedScheduler_IsNeverMarked()
    {
        var supplied = new EDMDPMSolverMultistepScheduler<float>(SchedulerConfig<float>.CreateDefault());
        using var model = Diamond(supplied);
        Assert.Same(supplied, model.Scheduler);
        Assert.False(supplied.CreatedByDiffusionModel);

        // Saving, and loading its own checkpoint back, leaves the caller's scheduler in place and unmarked.
        Load(model, Save(model));
        Assert.Same(supplied, model.Scheduler);
        Assert.False(supplied.CreatedByDiffusionModel);

        // A model's constructor default is the caller's code path too: only schedulers the base creates are marked.
        using var defaulted = Diamond();
        Assert.False(Assert.IsAssignableFrom<NoiseSchedulerBase<float>>(defaulted.Scheduler).CreatedByDiffusionModel);
    }

    public static IEnumerable<object[]> ModelFamilies() => new[]
    {
        new object[] { "DIAMOND (EDM DPM-Solver)", (Func<DiffusionModelBase<float>>)(() => Diamond()), VideoLatent },
        new object[] { "Cosmos (flow matching)", (Func<DiffusionModelBase<float>>)(() => Cosmos()), VideoLatent },
        new object[] { "OmniGen (flow matching)", (Func<DiffusionModelBase<float>>)(() => OmniGen()), OmniGenLatent },
        new object[] { "Consistency (consistency sampling)", (Func<DiffusionModelBase<float>>)(() => Consistency()), new[] { 1, 4, 8, 8 } },
    };

    [Fact]
    public void OmniGen_EmbedsADirectCallsTimestepAsItDoesAfterGenerating()
    {
        using var model = OmniGen();
        var sample = new Tensor<float>(OmniGenLatent);
        for (int i = 0; i < sample.Length; i++) sample.SetFlat(i, (float)Math.Sin(0.7 * i));
        const int Timestep = 123;
        var first = model.PredictNoise(sample, Timestep).ToArray();
        model.Generate(OmniGenLatent, 2, 11);
        var later = model.PredictNoise(sample, Timestep).ToArray();
        for (int i = 0; i < first.Length; i++) Assert.Equal(first[i], later[i], 4);
    }

    [Fact]
    public void Euler_KeepsItsScheduleWhenANewOneIsRejected()
    {
        var scheduler = new EulerDiscreteScheduler<double>(
            SchedulerConfig<double>.CreateDefault(), useKarrasSigmas: true, sigmaMin: 1.0, sigmaMax: 1.0);
        scheduler.SetTimesteps(1);
        int[] timesteps = scheduler.Timesteps.ToArray();
        var sample = new Vector<double>(new[] { 0.5, -0.25 });
        var noise = new Vector<double>(new[] { 0.1, 0.2 });
        var expected = scheduler.Step(noise, timesteps[0], sample, 0.0).ToArray();

        Assert.Throws<ArgumentException>(() => scheduler.SetTimesteps(2));

        Assert.Equal(timesteps, scheduler.Timesteps);
        Assert.Equal(expected, scheduler.Step(noise, timesteps[0], sample, 0.0).ToArray());
    }

    [Theory]
    [MemberData(nameof(ModelFamilies))]
    public void Version3_RoundTripsTheSeedSchedulerAndSamples(
        string name, Func<DiffusionModelBase<float>> create, int[] latentShape)
    {
        using var saved = create();
        var expected = saved.Generate(latentShape, 2, 11).ToArray();
        byte[] payload = Save(saved);
        Assert.Equal(3, BitConverter.ToInt32(payload, 0));

        using var restored = create();
        var defaultScheduler = restored.Scheduler;
        Load(restored, payload);

        Assert.Equal(saved.UsedSeed, restored.UsedSeed);
        Assert.Same(defaultScheduler, restored.Scheduler);
        Assert.Equal(Record(saved.Scheduler), Record(restored.Scheduler));
        Assert.Equal(saved.GetParameters().ToArray(), restored.GetParameters().ToArray());
        Assert.True(expected.SequenceEqual(restored.Generate(latentShape, 2, 11).ToArray()), name);
    }

    [Fact]
    public void Version2_ThrowsForAnUnmarkedDifferentScheduler_AndLoadsOnceThatSchedulerIsPassed()
    {
        var config = new SchedulerConfig<float>(1000, 0.00085f, 0.012f, BetaSchedule.ScaledLinear)
        {
            TimestepSpacing = TimestepSpacing.Leading,
            StepsOffset = 1,
        };
        using var saved = Diamond(new DDIMScheduler<float>(config));
        var expected = saved.Generate(VideoLatent, 2, 5).ToArray();
        byte[] payload = Save(saved);

        // The model's own EDM default is not marked, so the load refuses to swap it for the recorded DDIM.
        using var defaulted = Diamond();
        var defaultScheduler = defaulted.Scheduler;
        var ex = Assert.Throws<InvalidOperationException>(() => Load(defaulted, payload));
        Assert.Contains("'ddim'", ex.Message);
        Assert.Contains("Pass the checkpoint's scheduler", ex.Message);
        Assert.Same(defaultScheduler, defaulted.Scheduler);

        using var restored = Diamond(new DDIMScheduler<float>(config));
        Load(restored, payload);
        Assert.Equal(Record(saved.Scheduler), Record(restored.Scheduler));
        Assert.True(expected.SequenceEqual(restored.Generate(VideoLatent, 2, 5).ToArray()));
    }

    [Fact]
    public void Version2_ThrowsWhenTheCallerSuppliedADifferentScheduler()
    {
        using var saved = Diamond();
        byte[] payload = Save(saved);

        // Same six version 1 config values as DIAMOND's EDM default, different sampling process.
        var supplied = new FlowMatchingScheduler<float>(SchedulerConfig<float>.CreateDefault());
        using var loading = Diamond(supplied);
        var parameters = loading.GetParameters().ToArray();

        var ex = Assert.Throws<InvalidOperationException>(() => Load(loading, payload));
        Assert.Contains("edm-dpmsolver-multistep", ex.Message);
        Assert.Same(supplied, loading.Scheduler);
        Assert.Equal(parameters, loading.GetParameters().ToArray());
    }

    public static IEnumerable<object[]> ChangedDefaults() => new[]
    {
        // DIAMOND's flow matching default had the same six config values as its EDM default, so version 1 loaded it
        // under EDM without a word.
        new object[]
        {
            "DIAMOND", (Func<INoiseScheduler<float>?, DiffusionModelBase<float>>)(s => Diamond(s)),
            (Func<INoiseScheduler<float>>)(() => new FlowMatchingScheduler<float>(SchedulerConfig<float>.CreateDefault())),
            typeof(EDMDPMSolverMultistepScheduler<float>), VideoLatent,
        },
        new object[]
        {
            "Cosmos", (Func<INoiseScheduler<float>?, DiffusionModelBase<float>>)(s => Cosmos(s)),
            (Func<INoiseScheduler<float>>)(() => new FlowMatchingScheduler<float>(SchedulerConfig<float>.CreateDefault())),
            typeof(FlowMatchingScheduler<float>), VideoLatent,
        },
        new object[]
        {
            "OmniGen", (Func<INoiseScheduler<float>?, DiffusionModelBase<float>>)(s => OmniGen(s)),
            (Func<INoiseScheduler<float>>)(() => new DDPMScheduler<float>(SchedulerConfig<float>.CreateDefault())),
            typeof(FlowMatchingScheduler<float>), OmniGenLatent,
        },
    };

    [Theory]
    [MemberData(nameof(ChangedDefaults))]
    public void Version1_LoadsUnderTheLegacyDefault_AndSamplesAsTheOldDefaultDid(
        string name,
        Func<INoiseScheduler<float>?, DiffusionModelBase<float>> create,
        Func<INoiseScheduler<float>> oldDefault,
        Type currentDefaultType,
        int[] latentShape)
    {
        // The model as the old default built it, and what it sampled with a fixed seed.
        using var old = create(oldDefault());
        var expected = old.Generate(latentShape, 2, 7).ToArray();
        byte[] version1 = Version1Payload(old);

        using var loading = create(null);
        Assert.IsType(currentDefaultType, loading.Scheduler);
        Load(loading, version1);

        Assert.Equal(Record(old.Scheduler), Record(loading.Scheduler));
        Assert.Equal(old.GetParameters().ToArray(), loading.GetParameters().ToArray());
        Assert.True(expected.SequenceEqual(loading.Generate(latentShape, 2, 7).ToArray()), name);

        // The scheduler the load rebuilt is the base's, and saving again records the legacy process in version 2.
        Assert.True(Assert.IsAssignableFrom<NoiseSchedulerBase<float>>(loading.Scheduler).CreatedByDiffusionModel);
        using var resaved = create(oldDefault());
        Load(resaved, Save(loading));
        Assert.Equal(Record(old.Scheduler), Record(resaved.Scheduler));
    }

    [Fact]
    public void LegacyDefaults_CoverOnlyDiffusionModels_AndBuild()
    {
        var types = DiffusionSchedulerCheckpoint<float>.LegacyModelTypes.ToList();
        Assert.NotEmpty(types);
        foreach (var type in types)
        {
            var closed = type.MakeGenericType(typeof(float));
            Assert.True(typeof(DiffusionModelBase<float>).IsAssignableFrom(closed), type.Name);
            Assert.NotNull(DiffusionSchedulerCheckpoint<float>.TryCreateLegacyDefault(closed));
        }
    }

    [Fact]
    public void UnknownSchedulerFamily_Throws()
    {
        using var model = Diamond();
        var config = model.Scheduler.Config;
        using var stream = new MemoryStream();
        using (var writer = new BinaryWriter(stream, System.Text.Encoding.UTF8, leaveOpen: true))
        {
            writer.Write(2);
            writer.Write("no-such-family");
            writer.Write(config.TrainTimesteps);
            writer.Write((double)config.BetaStart);
            writer.Write((double)config.BetaEnd);
            writer.Write((int)config.BetaSchedule);
            writer.Write((int)config.PredictionType);
            writer.Write(config.ClipSample);
            writer.Write(config.RescaleBetasZeroSnr);
            writer.Write((int)config.TimestepSpacing);
            writer.Write(config.SetAlphaToOne);
            writer.Write(config.StepsOffset);
            writer.Write(config.SnrShiftScale);
            writer.Write(0);
        }

        var scheduler = model.Scheduler;
        var ex = Assert.Throws<InvalidOperationException>(() => Load(model, stream.ToArray()));
        Assert.Contains("no-such-family", ex.Message);
        Assert.Same(scheduler, model.Scheduler);
    }
}
