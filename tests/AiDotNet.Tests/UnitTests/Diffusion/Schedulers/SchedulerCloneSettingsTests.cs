using System;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;
using AiDotNet.Diffusion.NoisePredictors;
using AiDotNet.Diffusion.Schedulers;
using AiDotNet.Diffusion.TextToImage;
using AiDotNet.Diffusion.VAE;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Diffusion.Schedulers;

/// <summary>
/// A cloned diffusion model's scheduler keeps every constructor-level setting of the source's. The clone used to
/// rebuild the scheduler from its config alone, so a FLUX-style flow-matching scheduler (dynamic shifting, shift
/// bounds and rule, sigma grid) came back as a plain linear one and every flow-matching model's clone sampled a
/// different schedule from its source.
/// </summary>
public class SchedulerCloneSettingsTests
{
    public static IEnumerable<object[]> ConfiguredSchedulers()
    {
        yield return new object[]
        {
            "flow matching, CogView4's dynamic shifting",
            new FlowMatchingScheduler<float>(SchedulerConfig<float>.CreateRectifiedFlow(),
                useDynamicShifting: true, baseShift: 0.25, maxShift: 0.75, baseImageSequenceLength: 256,
                maxImageSequenceLength: 4096, dynamicShiftRule: FlowMatchingDynamicShiftRule.SquareRootLinearTimeShift)
            {
                SigmaGrid = FlowMatchingSigmaGrid.OneToOneOverTrainSteps,
            },
        };
        yield return new object[]
        {
            "flow matching, fixed shift 3",
            new FlowMatchingScheduler<float>(SchedulerConfig<float>.CreateRectifiedFlow(), shift: 3.0),
        };
        yield return new object[]
        {
            "DPM-Solver++ order 3",
            new DPMSolverMultistepScheduler<float>(SchedulerConfig<float>.CreateStableDiffusion(), solverOrder: 3),
        };
        yield return new object[]
        {
            "UniPC with flow sigmas",
            new UniPCMultistepScheduler<float>(SchedulerConfig<float>.CreateRectifiedFlow(), solverOrder: 1,
                useFlowSigmas: true, flowShift: 5.0),
        };
        yield return new object[]
        {
            "EDM DPM-Solver",
            new EDMDPMSolverMultistepScheduler<float>(SchedulerConfig<float>.CreateStableDiffusion(),
                sigmaMin: 0.01, sigmaMax: 40.0, sigmaData: 1.0, rho: 5.0, solverOrder: 1),
        };
        yield return new object[]
        {
            "LCM over 25 original steps",
            new LCMScheduler<float>(SchedulerConfig<float>.CreateLCM(), originalInferenceSteps: 25),
        };
    }

    [Theory]
    [MemberData(nameof(ConfiguredSchedulers))]
    public void Clone_KeepsTheSchedulersConstructorSettings(string description, INoiseScheduler<float> scheduler)
    {
        using var source = new CogView4Model<float>(
            scheduler: scheduler,
            predictor: new SiTPredictor<float>(inputChannels: 16, numHeads: 2, hiddenSize: 64, numLayers: 2, seed: 42),
            vae: new StandardVAE<float>(inputChannels: 3, latentChannels: 16, baseChannels: 16,
                channelMultipliers: new[] { 1, 2 }, numResBlocksPerLevel: 1, seed: 42),
            seed: 42);
        using var clone = (CogView4Model<float>)source.Clone();

        Assert.NotSame(source.Scheduler, clone.Scheduler);
        Assert.Equal(source.Scheduler.GetType(), clone.Scheduler.GetType());
        foreach (var (name, sourceValue, cloneValue) in ScalarSettings(source.Scheduler, clone.Scheduler))
            Assert.True(Equals(sourceValue, cloneValue), $"{description}: {name} is {cloneValue} on the clone, {sourceValue} on the source.");
    }

    /// <summary>Every primitive, enum and string field and property of the two schedulers, paired by member.</summary>
    private static IEnumerable<(string Name, object? Source, object? Clone)> ScalarSettings(object source, object clone)
    {
        const BindingFlags flags = BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Instance | BindingFlags.DeclaredOnly;
        for (var type = source.GetType(); type is not null && type != typeof(object); type = type.BaseType)
        {
            foreach (var field in type.GetFields(flags).Where(f => IsScalar(f.FieldType)))
                yield return ($"{type.Name}.{field.Name}", field.GetValue(source), field.GetValue(clone));
            foreach (var property in type.GetProperties(flags)
                         .Where(p => p.GetMethod is not null && p.GetIndexParameters().Length == 0 && IsScalar(p.PropertyType)))
                yield return ($"{type.Name}.{property.Name}", property.GetValue(source), property.GetValue(clone));
        }
    }

    private static bool IsScalar(Type type)
    {
        var underlying = Nullable.GetUnderlyingType(type) ?? type;
        return underlying.IsPrimitive || underlying.IsEnum || underlying == typeof(string) || underlying == typeof(decimal);
    }
}
