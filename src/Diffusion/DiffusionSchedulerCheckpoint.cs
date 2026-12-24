using System.Reflection;
using AiDotNet.Diffusion.FastGeneration;
using AiDotNet.Diffusion.Schedulers;
using AiDotNet.Diffusion.SuperResolution;
using AiDotNet.Diffusion.TextToImage;
using AiDotNet.Diffusion.Video;
using AiDotNet.Diffusion.Video.LongVideo;
using AiDotNet.Diffusion.Video.VideoEditing;
using AiDotNet.Diffusion.Video.WorldModels;
using AiDotNet.Enums;
using AiDotNet.Interfaces;

namespace AiDotNet.Diffusion;

/// <summary>
/// The scheduler record of a <see cref="DiffusionModelBase{T}"/> checkpoint: which sampling process (scheduler family)
/// and which settings the weights were saved with, and how a load resolves that against the loading model's scheduler.
/// </summary>
/// <remarks>
/// <para>
/// Payload version 1 recorded six scheduler config values and no family, so a checkpoint saved under one process loaded
/// silently under another whenever a model's default scheduler changed family but kept those six values (DIAMOND's flow
/// matching to EDM DPM-Solver, for one). Version 2 records a stable family id (never a CLR type name, which a rename
/// would break), the whole <see cref="SchedulerConfig{T}"/> and every constructor setting of the family.
/// </para>
/// <para>
/// A version 1 payload is read under the scheduler its model used by default when the payload format had no family
/// (release v0.237.0, unchanged up to #3120): <see cref="LegacyDefaults"/> lists every model whose default changed since.
/// </para>
/// </remarks>
internal static class DiffusionSchedulerCheckpoint<T>
{
    /// <summary>The family id recorded for a scheduler this library does not implement; it cannot be rebuilt on load.</summary>
    internal const string ExternalFamilyId = "external";

    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();

    private static readonly Family[] Families =
    {
        new("ddim", typeof(DDIMScheduler<T>), (c, _) => new DDIMScheduler<T>(c)),
        new("ddpm", typeof(DDPMScheduler<T>), (c, _) => new DDPMScheduler<T>(c)),
        new("pndm", typeof(PNDMScheduler<T>), (c, _) => new PNDMScheduler<T>(c)),
        new("euler-discrete", typeof(EulerDiscreteScheduler<T>),
            (c, s) => new EulerDiscreteScheduler<T>(c, s.Bool("use_karras_sigmas"), s.NullableDouble("sigma_min"),
                s.NullableDouble("sigma_max"), s.Bool("continuous_timesteps")),
            ("use_karras_sigmas", Field("_useKarrasSigmas")), ("sigma_min", Field("_sigmaMin")), ("sigma_max", Field("_sigmaMax")),
            ("continuous_timesteps", Field("_continuousTimesteps"))),
        new("euler-ancestral-discrete", typeof(EulerAncestralDiscreteScheduler<T>),
            (c, _) => new EulerAncestralDiscreteScheduler<T>(c)),
        new("heun-discrete", typeof(HeunDiscreteScheduler<T>), (c, _) => new HeunDiscreteScheduler<T>(c)),
        new("lms-discrete", typeof(LMSDiscreteScheduler<T>),
            (c, s) => new LMSDiscreteScheduler<T>(c, s.Int("order")), ("order", Field("_order"))),
        new("deis-multistep", typeof(DEISMultistepScheduler<T>),
            (c, s) => new DEISMultistepScheduler<T>(c, s.Int("order")), ("order", Field("_order"))),
        new("sa-solver", typeof(SASolverScheduler<T>),
            (c, s) => new SASolverScheduler<T>(c, s.Int("order")), ("order", Field("_order"))),
        new("dpmsolver-multistep", typeof(DPMSolverMultistepScheduler<T>),
            (c, s) => new DPMSolverMultistepScheduler<T>(c, s.Int("solver_order")), ("solver_order", Field("_solverOrder"))),
        new("dpmsolver-v3", typeof(DPMSolverV3Scheduler<T>),
            (c, s) => new DPMSolverV3Scheduler<T>(c, s.Int("solver_order")), ("solver_order", Field("_solverOrder"))),
        new("dpmsolver-singlestep", typeof(DPMSolverSinglestepScheduler<T>),
            (c, _) => new DPMSolverSinglestepScheduler<T>(c)),
        new("dpmsolver-sde", typeof(DPMSolverSDEScheduler<T>), (c, _) => new DPMSolverSDEScheduler<T>(c)),
        new("edm-dpmsolver-multistep", typeof(EDMDPMSolverMultistepScheduler<T>),
            (c, s) => new EDMDPMSolverMultistepScheduler<T>(c, s.Double("sigma_min"), s.Double("sigma_max"),
                s.Double("sigma_data"), s.Double("rho"), s.Int("solver_order")),
            ("sigma_min", Field("_sigmaMin")), ("sigma_max", Field("_sigmaMax")), ("sigma_data", Field("_sigmaData")), ("rho", Field("_rho")),
            ("solver_order", Field("_solverOrder"))),
        new("unipc", typeof(UniPCScheduler<T>),
            (c, s) => new UniPCScheduler<T>(c, s.Int("solver_order"), s.Bool("use_corrector_step")),
            ("solver_order", Field("_solverOrder")), ("use_corrector_step", Field("_useCorrectorStep"))),
        new("unipc-multistep", typeof(UniPCMultistepScheduler<T>),
            (c, s) => new UniPCMultistepScheduler<T>(c, s.Int("solver_order"), s.Bool("use_flow_sigmas"),
                s.Double("flow_shift")),
            ("solver_order", Field("_solverOrder")), ("use_flow_sigmas", Field("_useFlowSigmas")), ("flow_shift", Field("_flowShift"))),
        new("lcm", typeof(LCMScheduler<T>),
            (c, s) => new LCMScheduler<T>(c, s.Int("original_inference_steps")),
            ("original_inference_steps", Field("_originalInferenceSteps"))),
        new("consistency-model", typeof(ConsistencyModelScheduler<T>),
            (c, s) => new ConsistencyModelScheduler<T>(c, s.Double("sigma_min"), s.Double("sigma_max")),
            ("sigma_min", Field("_sigmaMin")), ("sigma_max", Field("_sigmaMax"))),
        new("flow-matching", typeof(FlowMatchingScheduler<T>),
            (c, s) => new FlowMatchingScheduler<T>(c, s.Double("shift"), s.Bool("use_dynamic_shifting"),
                s.Double("base_shift"), s.Double("max_shift"), s.Int("base_image_seq_len"), s.Int("max_image_seq_len"),
                (FlowMatchingDynamicShiftRule)s.Int("dynamic_shift_rule"), s.NullableDouble("shift_terminal"))
            {
                SigmaGrid = (FlowMatchingSigmaGrid)s.Int("sigma_grid"),
                InvertSigmas = s.Bool("invert_sigmas"),
            },
            ("shift", Field("_shift")), ("use_dynamic_shifting", Field("_useDynamicShifting")), ("base_shift", Field("_baseShift")),
            ("max_shift", Field("_maxShift")), ("base_image_seq_len", Field("_baseImageSequenceLength")),
            ("max_image_seq_len", Field("_maxImageSequenceLength")), ("dynamic_shift_rule", Field("_dynamicShiftRule")),
            ("shift_terminal", Field("_shiftTerminal")), ("sigma_grid", s => (int)((FlowMatchingScheduler<T>)s).SigmaGrid),
            ("invert_sigmas", s => ((FlowMatchingScheduler<T>)s).InvertSigmas)),
        new("flow-dpmsolver", typeof(FlowDPMSolverScheduler<T>),
            (c, s) => new FlowDPMSolverScheduler<T>(c, s.Int("solver_order")), ("solver_order", Field("_solverOrder"))),
        new("rectified-flow", typeof(RectifiedFlowScheduler<T>), (c, _) => new RectifiedFlowScheduler<T>(c)),
        new("discretized-rectified-flow", typeof(DiscretizedRFScheduler<T>),
            (c, _) => new DiscretizedRFScheduler<T>(c)),
        new("variational-rectified-flow", typeof(VariationalRFScheduler<T>),
            (c, s) => new VariationalRFScheduler<T>(c, s.Double("noise_scale")), ("noise_scale", Field("_noiseScale"))),
        new("piecewise-rectified-flow", typeof(PeRFlowScheduler<T>),
            (c, s) => new PeRFlowScheduler<T>(c, s.Int("num_segments")), ("num_segments", Field("_numSegments"))),
        new("explicit-flow-matching", typeof(ExFMScheduler<T>), (c, _) => new ExFMScheduler<T>(c)),
        new("stochastic-interpolant", typeof(StochasticInterpolantScheduler<T>),
            (c, s) => new StochasticInterpolantScheduler<T>(c, s.Double("stochasticity")),
            ("stochasticity", Field("_stochasticity"))),
        new("hybrid-ode-sde", typeof(HybridODESDEScheduler<T>),
            (c, s) => new HybridODESDEScheduler<T>(c, s.Double("transition_point")),
            ("transition_point", Field("_transitionPoint"))),
    };

    private static readonly Dictionary<string, Family> FamiliesById = Families.ToDictionary(f => f.Id, StringComparer.Ordinal);

    private static readonly Dictionary<Type, Family> FamiliesByType = Families.ToDictionary(f => f.SchedulerType);

    /// <summary>
    /// The default scheduler of every model whose default changed after the version 1 payload (release v0.237.0, which
    /// #3120 was the first to change), keyed by the model's generic type definition. A version 1 checkpoint of one of
    /// these models was saved under this scheduler unless the caller supplied another.
    /// </summary>
    private static readonly Dictionary<Type, Func<NoiseSchedulerBase<T>>> LegacyDefaults = new()
    {
        [typeof(AuraFlowModel<>)] = () => new FlowMatchingScheduler<T>(SchedulerConfig<T>.CreateDefault()),
        [typeof(PixArtDeltaLCMModel<>)] = () => new LCMScheduler<T>(SchedulerConfig<T>.CreateLCM()),
        [typeof(UpscaleAVideoModel<>)] = () => new DDIMScheduler<T>(SchedulerConfig<T>.CreateStableDiffusion()),
        [typeof(CogView4Model<>)] = () => new DDIMScheduler<T>(SchedulerConfig<T>.CreateStableDiffusion()),
        [typeof(Flux1Model<>)] = () => new DDIMScheduler<T>(SchedulerConfig<T>.CreateStableDiffusion()),
        [typeof(Flux2Model<>)] = () => new DDIMScheduler<T>(SchedulerConfig<T>.CreateRectifiedFlow()),
        [typeof(HiDreamModel<>)] = () => new DDIMScheduler<T>(SchedulerConfig<T>.CreateRectifiedFlow()),
        [typeof(HunyuanDiTModel<>)] = () => new DPMSolverMultistepScheduler<T>(SchedulerConfig<T>.CreateStableDiffusion()),
        [typeof(KandinskyModel<>)] = () => new DDIMScheduler<T>(SchedulerConfig<T>.CreateStableDiffusion()),
        [typeof(KolorsModel<>)] = () => new EulerDiscreteScheduler<T>(SchedulerConfig<T>.CreateStableDiffusion()),
        [typeof(LuminaImage2Model<>)] = () => new DDIMScheduler<T>(SchedulerConfig<T>.CreateRectifiedFlow()),
        [typeof(TextToImage.LuminaT2XModel<>)] = () => new DDIMScheduler<T>(SchedulerConfig<T>.CreateRectifiedFlow()),
        [typeof(OmniGenModel<>)] = () => new DDPMScheduler<T>(SchedulerConfig<T>.CreateDefault()),
        [typeof(PixArtModel<>)] = () => new DDIMScheduler<T>(new SchedulerConfig<T>(
            trainTimesteps: 1000,
            betaStart: NumOps.FromDouble(0.0001),
            betaEnd: NumOps.FromDouble(0.02),
            betaSchedule: BetaSchedule.SquaredCosine,
            predictionType: DiffusionPredictionType.Epsilon)),
        [typeof(PixArtSigmaModel<>)] = () => new DPMSolverMultistepScheduler<T>(SchedulerConfig<T>.CreateStableDiffusion()),
        [typeof(PlaygroundV25Model<>)] = () => new DDIMScheduler<T>(SchedulerConfig<T>.CreateStableDiffusion()),
        [typeof(PlaygroundV3Model<>)] = () => new DDIMScheduler<T>(SchedulerConfig<T>.CreateRectifiedFlow()),
        [typeof(SANAModel<>)] = () => new DDIMScheduler<T>(SchedulerConfig<T>.CreateRectifiedFlow()),
        [typeof(StableDiffusion35Model<>)] = () => new DDIMScheduler<T>(SchedulerConfig<T>.CreateRectifiedFlow()),
        [typeof(StableDiffusion3Model<>)] = () => new DDIMScheduler<T>(SchedulerConfig<T>.CreateStableDiffusion()),
        [typeof(AllegroModel<>)] = () => new FlowMatchingScheduler<T>(SchedulerConfig<T>.CreateDefault()),
        [typeof(AnimateDiffModel<>)] = () => new DDIMScheduler<T>(SchedulerConfig<T>.CreateStableDiffusion()),
        [typeof(CogVideoModel<>)] = () => new DDIMScheduler<T>(SchedulerConfig<T>.CreateStableDiffusion()),
        [typeof(CogVideoX15Model<>)] = () => new FlowMatchingScheduler<T>(SchedulerConfig<T>.CreateDefault()),
        [typeof(HunyuanVideo15Model<>)] = () => new FlowMatchingScheduler<T>(SchedulerConfig<T>.CreateDefault()),
        [typeof(HunyuanVideoModel<>)] = () => new FlowMatchingScheduler<T>(SchedulerConfig<T>.CreateDefault()),
        [typeof(LTXVideoModel<>)] = () => new FlowMatchingScheduler<T>(SchedulerConfig<T>.CreateDefault()),
        [typeof(LatteModel<>)] = () => new DDIMScheduler<T>(SchedulerConfig<T>.CreateStableDiffusion()),
        [typeof(FreeNoiseVideoModel<>)] = () => new DDIMScheduler<T>(SchedulerConfig<T>.CreateDefault()),
        [typeof(Show1Model<>)] = () => new DDIMScheduler<T>(SchedulerConfig<T>.CreateDefault()),
        [typeof(StreamingT2VModel<>)] = () => new DDIMScheduler<T>(SchedulerConfig<T>.CreateDefault()),
        [typeof(Video.LuminaT2XModel<>)] = () => new FlowMatchingScheduler<T>(SchedulerConfig<T>.CreateDefault()),
        [typeof(MAGI1Model<>)] = () => new FlowMatchingScheduler<T>(SchedulerConfig<T>.CreateDefault()),
        [typeof(Mochi1Model<>)] = () => new FlowMatchingScheduler<T>(SchedulerConfig<T>.CreateDefault()),
        [typeof(Mochi1PreviewModel<>)] = () => new FlowMatchingScheduler<T>(SchedulerConfig<T>.CreateDefault()),
        [typeof(MovieGenModel<>)] = () => new FlowMatchingScheduler<T>(SchedulerConfig<T>.CreateDefault()),
        [typeof(OpenSora13Model<>)] = () => new FlowMatchingScheduler<T>(SchedulerConfig<T>.CreateDefault()),
        [typeof(OpenSora2Model<>)] = () => new FlowMatchingScheduler<T>(SchedulerConfig<T>.CreateDefault()),
        [typeof(OpenSoraModel<>)] = () => new FlowMatchingScheduler<T>(SchedulerConfig<T>.CreateDefault()),
        [typeof(PyramidFlowModel<>)] = () => new FlowMatchingScheduler<T>(SchedulerConfig<T>.CreateDefault()),
        [typeof(SkyReelsV1Model<>)] = () => new FlowMatchingScheduler<T>(SchedulerConfig<T>.CreateDefault()),
        [typeof(StableVideoDiffusion<>)] = () => new DDIMScheduler<T>(SchedulerConfig<T>.CreateStableDiffusion()),
        [typeof(StepVideoModel<>)] = () => new FlowMatchingScheduler<T>(SchedulerConfig<T>.CreateDefault()),
        [typeof(VideoCrafter2Model<>)] = () => new DDIMScheduler<T>(SchedulerConfig<T>.CreateDefault()),
        [typeof(FateZeroModel<>)] = () => new DDIMScheduler<T>(SchedulerConfig<T>.CreateDefault()),
        [typeof(FlowVidModel<>)] = () => new DDIMScheduler<T>(SchedulerConfig<T>.CreateDefault()),
        [typeof(InstructVid2VidModel<>)] = () => new DDIMScheduler<T>(SchedulerConfig<T>.CreateDefault()),
        [typeof(TokenFlowModel<>)] = () => new DDIMScheduler<T>(SchedulerConfig<T>.CreateDefault()),
        [typeof(VideoP2PModel<>)] = () => new DDIMScheduler<T>(SchedulerConfig<T>.CreateDefault()),
        [typeof(Wan21Model<>)] = () => new FlowMatchingScheduler<T>(SchedulerConfig<T>.CreateDefault()),
        [typeof(Wan22Model<>)] = () => new FlowMatchingScheduler<T>(SchedulerConfig<T>.CreateDefault()),
        [typeof(WanVideoModel<>)] = () => new FlowMatchingScheduler<T>(SchedulerConfig<T>.CreateDefault()),
        [typeof(CosmosModel<>)] = () => new FlowMatchingScheduler<T>(SchedulerConfig<T>.CreateDefault()),
        [typeof(DIAMONDModel<>)] = () => new FlowMatchingScheduler<T>(SchedulerConfig<T>.CreateDefault()),
    };

    /// <summary>The family id of every scheduler this library implements (tests check none is missing).</summary>
    internal static IEnumerable<string> FamilyIds => Families.Select(f => f.Id);

    /// <summary>The scheduler types that have a family.</summary>
    internal static IEnumerable<Type> SchedulerTypes => Families.Select(f => f.SchedulerType);

    /// <summary>The model types (generic definitions) that read a version 1 payload under a legacy default.</summary>
    internal static IEnumerable<Type> LegacyModelTypes => LegacyDefaults.Keys;

    /// <summary>The family id this checkpoint format records for <paramref name="scheduler"/>.</summary>
    internal static string FamilyIdOf(INoiseScheduler<T> scheduler)
        => FamiliesByType.TryGetValue(scheduler.GetType(), out var family) ? family.Id : ExternalFamilyId;

    /// <summary>Writes the version 2 scheduler record of <paramref name="scheduler"/>.</summary>
    internal static void Write(BinaryWriter writer, INoiseScheduler<T> scheduler) => Describe(scheduler).Write(writer);

    /// <summary>Reads a version 2 scheduler record and builds its scheduler; null for an external scheduler.</summary>
    internal static NoiseSchedulerBase<T>? ReadScheduler(BinaryReader reader)
    {
        var record = SchedulerRecord.Read(reader);
        return record.FamilyId == ExternalFamilyId ? null : record.CreateScheduler();
    }

    /// <summary>
    /// Reads a version 2 scheduler record and returns the scheduler the loading model should sample with: its current
    /// one when that matches the record, otherwise a new scheduler of the recorded family and settings.
    /// </summary>
    /// <exception cref="InvalidOperationException">
    /// The record names a family this library does not know, or it differs from a scheduler the caller supplied, or it
    /// is an external scheduler whose config differs from the loading model's.
    /// </exception>
    internal static INoiseScheduler<T> ReadAndResolve(BinaryReader reader, INoiseScheduler<T> current)
    {
        var recorded = SchedulerRecord.Read(reader);
        var actual = Describe(current);

        if (recorded.FamilyId == ExternalFamilyId)
        {
            // The checkpoint's scheduler was the caller's own type, which this library cannot rebuild: the loading
            // model must have been given an equivalent one, as version 1 required of every scheduler.
            if (recorded.FindConfigDifference(actual) is string configDifference)
            {
                throw new InvalidOperationException(
                    "Scheduler config mismatch: the checkpoint was saved with a custom scheduler (not one this library "
                    + $"can rebuild) whose {configDifference}. Pass an equivalent scheduler to the model's constructor "
                    + "through its scheduler argument, then load again.");
            }

            return current;
        }

        string? difference = recorded.FindDifference(actual);
        if (difference is null) return current;

        if (!IsCreatedByDiffusionModel(current))
        {
            throw new InvalidOperationException(
                $"Scheduler mismatch: the checkpoint was saved with the '{recorded.FamilyId}' scheduler, but this model's "
                + $"scheduler differs ({difference}). Loading would sample the weights under a process they were not "
                + $"saved with. Pass the checkpoint's scheduler ('{recorded.FamilyId}' with the settings above) to the "
                + "model's constructor through its scheduler argument, then load again.");
        }

        return recorded.CreateScheduler();
    }

    /// <summary>
    /// Resolves a version 1 header (six config values, no family) against the loading model: the model's legacy
    /// default when <paramref name="modelType"/> is listed in <see cref="LegacyDefaults"/> and the header matches that
    /// legacy default; otherwise the current scheduler, after validating the header against it exactly as version 1 did.
    /// </summary>
    /// <remarks>
    /// The header cannot tell the legacy default from another scheduler with the same six values, and the loading
    /// model cannot tell its own default from a caller's, so a matching header always reads as the legacy default:
    /// that is what an unconfigured model saved.
    /// </remarks>
    internal static INoiseScheduler<T> ResolveVersion1(
        Type modelType, INoiseScheduler<T> current, int trainTimesteps, double betaStart, double betaEnd,
        BetaSchedule betaSchedule, DiffusionPredictionType predictionType, bool clipSample)
    {
        if (TryCreateLegacyDefault(modelType) is { } legacy
            && Version1Difference(legacy.Config, trainTimesteps, betaStart, betaEnd, betaSchedule, predictionType,
                clipSample) is null)
        {
            return Describe(legacy).FindDifference(Describe(current)) is null ? current : legacy;
        }

        if (Version1Difference(current.Config, trainTimesteps, betaStart, betaEnd, betaSchedule, predictionType,
                clipSample) is string mismatch)
        {
            throw new InvalidOperationException(
                $"Scheduler config mismatch: {mismatch}. This legacy file records another scheduler's settings "
                + "without its type. Pass that scheduler to the model's constructor through its scheduler argument, then "
                + "load again.");
        }

        return current;
    }

    /// <summary>The scheduler <paramref name="modelType"/> used by default before its default changed, or null.</summary>
    internal static NoiseSchedulerBase<T>? TryCreateLegacyDefault(Type modelType)
    {
        for (Type? type = modelType; type is not null; type = type.BaseType)
        {
            var key = type.IsGenericType ? type.GetGenericTypeDefinition() : type;
            if (LegacyDefaults.TryGetValue(key, out var create))
            {
                var legacy = create();
                legacy.CreatedByDiffusionModel = true;
                return legacy;
            }
        }

        return null;
    }

    /// <summary>
    /// Whether <see cref="DiffusionModelBase{T}"/> created <paramref name="scheduler"/> (its fallback, or a scheduler
    /// an earlier load rebuilt), so a load may replace it.
    /// </summary>
    private static bool IsCreatedByDiffusionModel(INoiseScheduler<T> scheduler)
        => scheduler is NoiseSchedulerBase<T> owned && owned.CreatedByDiffusionModel;

    private static string? Version1Difference(
        SchedulerConfig<T> config, int trainTimesteps, double betaStart, double betaEnd, BetaSchedule betaSchedule,
        DiffusionPredictionType predictionType, bool clipSample)
    {
        if (trainTimesteps != config.TrainTimesteps)
            return $"saved TrainTimesteps={trainTimesteps}, current={config.TrainTimesteps}";
        if (Math.Abs(betaStart - NumOps.ToDouble(config.BetaStart)) > 1e-9)
            return $"saved BetaStart={betaStart}, current={NumOps.ToDouble(config.BetaStart)}";
        if (Math.Abs(betaEnd - NumOps.ToDouble(config.BetaEnd)) > 1e-9)
            return $"saved BetaEnd={betaEnd}, current={NumOps.ToDouble(config.BetaEnd)}";
        if (betaSchedule != config.BetaSchedule)
            return $"saved BetaSchedule={betaSchedule}, current={config.BetaSchedule}";
        if (predictionType != config.PredictionType)
            return $"saved PredictionType={predictionType}, current={config.PredictionType}";
        if (clipSample != config.ClipSample)
            return $"saved ClipSample={clipSample}, current={config.ClipSample}";
        return null;
    }

    private static SchedulerRecord Describe(INoiseScheduler<T> scheduler)
    {
        var config = scheduler.Config;
        var settings = new SortedDictionary<string, object?>(StringComparer.Ordinal);
        string familyId = ExternalFamilyId;
        if (FamiliesByType.TryGetValue(scheduler.GetType(), out var family))
        {
            familyId = family.Id;
            foreach (var (key, read) in family.Settings)
                settings[key] = read(scheduler);
        }

        return new SchedulerRecord(
            familyId,
            config.TrainTimesteps,
            NumOps.ToDouble(config.BetaStart),
            NumOps.ToDouble(config.BetaEnd),
            config.BetaSchedule,
            config.PredictionType,
            config.ClipSample,
            config.RescaleBetasZeroSnr,
            config.TimestepSpacing,
            config.SetAlphaToOne,
            config.StepsOffset,
            config.SnrShiftScale,
            settings);
    }

    /// <summary>
    /// Reads a constructor setting from the field the scheduler stored it in. The schedulers keep these settings
    /// private; a test round-trips every family with non-default settings, so a renamed field fails there.
    /// </summary>
    private static Func<INoiseScheduler<T>, object?> Field(string fieldName) => scheduler =>
    {
        var field = scheduler.GetType().GetField(fieldName, BindingFlags.Instance | BindingFlags.NonPublic)
            ?? throw new InvalidOperationException(
                $"{scheduler.GetType().Name} has no field '{fieldName}', so its checkpoint settings cannot be recorded.");
        object? value = field.GetValue(scheduler);
        return value switch
        {
            null => null,
            Enum enumValue => Convert.ToInt32(enumValue, System.Globalization.CultureInfo.InvariantCulture),
            int or double or bool => value,
            _ => throw new InvalidOperationException(
                $"{scheduler.GetType().Name}.{fieldName} is a {value.GetType().Name}, which the checkpoint cannot record."),
        };
    };

    private sealed class Family
    {
        public Family(
            string id,
            Type schedulerType,
            Func<SchedulerConfig<T>, SettingReader, NoiseSchedulerBase<T>> create,
            params (string Key, Func<INoiseScheduler<T>, object?> Read)[] settings)
        {
            Id = id;
            SchedulerType = schedulerType;
            Create = create;
            Settings = settings;
        }

        public string Id { get; }

        public Type SchedulerType { get; }

        public Func<SchedulerConfig<T>, SettingReader, NoiseSchedulerBase<T>> Create { get; }

        public (string Key, Func<INoiseScheduler<T>, object?> Read)[] Settings { get; }
    }

    /// <summary>Typed access to a record's settings for a family's constructor call.</summary>
    private sealed class SettingReader
    {
        private readonly IReadOnlyDictionary<string, object?> _values;
        private readonly string _familyId;

        public SettingReader(string familyId, IReadOnlyDictionary<string, object?> values)
        {
            _familyId = familyId;
            _values = values;
        }

        public int Int(string key) => Get(key) is int value ? value : throw Malformed(key, "an integer");

        public double Double(string key) => Get(key) is double value ? value : throw Malformed(key, "a number");

        public bool Bool(string key) => Get(key) is bool value ? value : throw Malformed(key, "a boolean");

        public double? NullableDouble(string key) => Get(key) switch
        {
            null => null,
            double value => value,
            _ => throw Malformed(key, "a number or null"),
        };

        private object? Get(string key)
            => _values.TryGetValue(key, out var value)
                ? value
                : throw new InvalidOperationException(
                    $"The checkpoint's '{_familyId}' scheduler record has no '{key}' setting.");

        private InvalidOperationException Malformed(string key, string expected)
            => new($"The checkpoint's '{_familyId}' scheduler setting '{key}' is not {expected}.");
    }

    /// <summary>The version 2 scheduler record: family, full config and the family's settings.</summary>
    private sealed class SchedulerRecord
    {
        private const byte NullTag = 0;
        private const byte IntTag = 1;
        private const byte DoubleTag = 2;
        private const byte BoolTag = 3;

        public SchedulerRecord(
            string familyId, int trainTimesteps, double betaStart, double betaEnd, BetaSchedule betaSchedule,
            DiffusionPredictionType predictionType, bool clipSample, bool rescaleBetasZeroSnr,
            TimestepSpacing timestepSpacing, bool setAlphaToOne, int stepsOffset, double snrShiftScale,
            SortedDictionary<string, object?> settings)
        {
            FamilyId = familyId;
            TrainTimesteps = trainTimesteps;
            BetaStart = betaStart;
            BetaEnd = betaEnd;
            BetaSchedule = betaSchedule;
            PredictionType = predictionType;
            ClipSample = clipSample;
            RescaleBetasZeroSnr = rescaleBetasZeroSnr;
            TimestepSpacing = timestepSpacing;
            SetAlphaToOne = setAlphaToOne;
            StepsOffset = stepsOffset;
            SnrShiftScale = snrShiftScale;
            Settings = settings;
        }

        public string FamilyId { get; }
        public int TrainTimesteps { get; }
        public double BetaStart { get; }
        public double BetaEnd { get; }
        public BetaSchedule BetaSchedule { get; }
        public DiffusionPredictionType PredictionType { get; }
        public bool ClipSample { get; }
        public bool RescaleBetasZeroSnr { get; }
        public TimestepSpacing TimestepSpacing { get; }
        public bool SetAlphaToOne { get; }
        public int StepsOffset { get; }
        public double SnrShiftScale { get; }
        public SortedDictionary<string, object?> Settings { get; }

        public void Write(BinaryWriter writer)
        {
            writer.Write(FamilyId);
            writer.Write(TrainTimesteps);
            writer.Write(BetaStart);
            writer.Write(BetaEnd);
            writer.Write((int)BetaSchedule);
            writer.Write((int)PredictionType);
            writer.Write(ClipSample);
            writer.Write(RescaleBetasZeroSnr);
            writer.Write((int)TimestepSpacing);
            writer.Write(SetAlphaToOne);
            writer.Write(StepsOffset);
            writer.Write(SnrShiftScale);
            writer.Write(Settings.Count);
            foreach (var pair in Settings)
            {
                writer.Write(pair.Key);
                switch (pair.Value)
                {
                    case null: writer.Write(NullTag); break;
                    case int value: writer.Write(IntTag); writer.Write(value); break;
                    case double value: writer.Write(DoubleTag); writer.Write(value); break;
                    case bool value: writer.Write(BoolTag); writer.Write(value); break;
                    default:
                        throw new InvalidOperationException(
                            $"Scheduler setting '{pair.Key}' has a type the checkpoint cannot record.");
                }
            }
        }

        public static SchedulerRecord Read(BinaryReader reader)
        {
            string familyId = reader.ReadString();
            if (familyId != ExternalFamilyId && !FamiliesById.ContainsKey(familyId))
            {
                throw new InvalidOperationException(
                    $"The checkpoint was saved with the scheduler family '{familyId}', which this version of the library "
                    + $"does not know (known: {string.Join(", ", FamiliesById.Keys)}). It cannot be loaded without "
                    + "guessing its sampling process.");
            }

            int trainTimesteps = reader.ReadInt32();
            double betaStart = reader.ReadDouble();
            double betaEnd = reader.ReadDouble();
            var betaSchedule = (BetaSchedule)reader.ReadInt32();
            var predictionType = (DiffusionPredictionType)reader.ReadInt32();
            bool clipSample = reader.ReadBoolean();
            bool rescale = reader.ReadBoolean();
            var spacing = (TimestepSpacing)reader.ReadInt32();
            bool setAlphaToOne = reader.ReadBoolean();
            int stepsOffset = reader.ReadInt32();
            double snrShiftScale = reader.ReadDouble();

            int count = reader.ReadInt32();
            if (count < 0) throw new InvalidOperationException($"Corrupt scheduler record: {count} settings.");
            var settings = new SortedDictionary<string, object?>(StringComparer.Ordinal);
            for (int i = 0; i < count; i++)
            {
                string key = reader.ReadString();
                byte tag = reader.ReadByte();
                settings[key] = tag switch
                {
                    NullTag => null,
                    IntTag => reader.ReadInt32(),
                    DoubleTag => reader.ReadDouble(),
                    BoolTag => reader.ReadBoolean(),
                    _ => throw new InvalidOperationException($"Corrupt scheduler record: setting '{key}' has tag {tag}."),
                };
            }

            if (FamiliesById.TryGetValue(familyId, out var family))
            {
                var known = new HashSet<string>(family.Settings.Select(s => s.Key), StringComparer.Ordinal);
                if (settings.Keys.FirstOrDefault(k => !known.Contains(k)) is string unknown)
                {
                    throw new InvalidOperationException(
                        $"The checkpoint's '{familyId}' scheduler record has the setting '{unknown}', which this "
                        + "version of the library does not know.");
                }
            }

            // Earlier version-2 records predate these options. Normalize before checking whether
            // the current scheduler can be reused and before reconstructing a different scheduler.
            if (familyId == "euler-discrete")
            {
                if (!settings.ContainsKey("use_karras_sigmas")) settings.Add("use_karras_sigmas", false);
                if (!settings.ContainsKey("sigma_min")) settings.Add("sigma_min", null);
                if (!settings.ContainsKey("sigma_max")) settings.Add("sigma_max", null);
                if (!settings.ContainsKey("continuous_timesteps")) settings.Add("continuous_timesteps", false);
            }
            else if (familyId == "flow-matching" && !settings.ContainsKey("invert_sigmas"))
            {
                settings.Add("invert_sigmas", false);
            }

            return new SchedulerRecord(familyId, trainTimesteps, betaStart, betaEnd, betaSchedule, predictionType,
                clipSample, rescale, spacing, setAlphaToOne, stepsOffset, snrShiftScale, settings);
        }

        public NoiseSchedulerBase<T> CreateScheduler()
        {
            var family = FamiliesById[FamilyId];
            var config = new SchedulerConfig<T>(
                TrainTimesteps,
                NumOps.FromDouble(BetaStart),
                NumOps.FromDouble(BetaEnd),
                BetaSchedule,
                ClipSample,
                PredictionType)
            {
                RescaleBetasZeroSnr = RescaleBetasZeroSnr,
                TimestepSpacing = TimestepSpacing,
                SetAlphaToOne = SetAlphaToOne,
                StepsOffset = StepsOffset,
                SnrShiftScale = SnrShiftScale,
            };
            var scheduler = family.Create(config, new SettingReader(FamilyId, Settings));
            scheduler.CreatedByDiffusionModel = true;
            return scheduler;
        }

        /// <summary>The first way <paramref name="other"/> differs from this record, or null when it does not.</summary>
        public string? FindDifference(SchedulerRecord other)
        {
            if (FamilyId != other.FamilyId) return $"family '{FamilyId}' saved, '{other.FamilyId}' configured";
            if (FindConfigDifference(other) is string config) return config;
            foreach (var pair in Settings)
            {
                other.Settings.TryGetValue(pair.Key, out var value);
                if (!Equals(pair.Value, value))
                    return $"{pair.Key} {Format(pair.Value)} saved, {Format(value)} configured";
            }

            return null;
        }

        public string? FindConfigDifference(SchedulerRecord other)
        {
            if (TrainTimesteps != other.TrainTimesteps)
                return $"TrainTimesteps {TrainTimesteps} saved, {other.TrainTimesteps} configured";
            if (Math.Abs(BetaStart - other.BetaStart) > 1e-9)
                return $"BetaStart {BetaStart} saved, {other.BetaStart} configured";
            if (Math.Abs(BetaEnd - other.BetaEnd) > 1e-9)
                return $"BetaEnd {BetaEnd} saved, {other.BetaEnd} configured";
            if (BetaSchedule != other.BetaSchedule)
                return $"BetaSchedule {BetaSchedule} saved, {other.BetaSchedule} configured";
            if (PredictionType != other.PredictionType)
                return $"PredictionType {PredictionType} saved, {other.PredictionType} configured";
            if (ClipSample != other.ClipSample)
                return $"ClipSample {ClipSample} saved, {other.ClipSample} configured";
            if (RescaleBetasZeroSnr != other.RescaleBetasZeroSnr)
                return $"RescaleBetasZeroSnr {RescaleBetasZeroSnr} saved, {other.RescaleBetasZeroSnr} configured";
            if (TimestepSpacing != other.TimestepSpacing)
                return $"TimestepSpacing {TimestepSpacing} saved, {other.TimestepSpacing} configured";
            if (SetAlphaToOne != other.SetAlphaToOne)
                return $"SetAlphaToOne {SetAlphaToOne} saved, {other.SetAlphaToOne} configured";
            if (StepsOffset != other.StepsOffset)
                return $"StepsOffset {StepsOffset} saved, {other.StepsOffset} configured";
            if (SnrShiftScale != other.SnrShiftScale)
                return $"SnrShiftScale {SnrShiftScale} saved, {other.SnrShiftScale} configured";
            return null;
        }

        private static string Format(object? value)
            => value is null ? "null" : Convert.ToString(value, System.Globalization.CultureInfo.InvariantCulture) ?? "null";
    }
}
