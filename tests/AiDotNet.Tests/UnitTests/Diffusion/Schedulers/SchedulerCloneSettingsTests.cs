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
using AiDotNet.Tensors.LinearAlgebra;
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

    /// <summary>Every concrete scheduler with a (config, optional...) constructor, seeded where it takes a seed.</summary>
    public static IEnumerable<object[]> AllSchedulers()
    {
        foreach (var type in typeof(NoiseSchedulerBase<float>).Assembly.GetTypes()
                     .Where(t => t.IsClass && !t.IsAbstract && t.IsGenericTypeDefinition
                                 && t.GetGenericArguments().Length == 1)
                     .OrderBy(t => t.FullName, StringComparer.Ordinal))
        {
            Type closed;
            try { closed = type.MakeGenericType(typeof(float)); }
            catch (ArgumentException) { continue; }
            if (!typeof(INoiseScheduler<float>).IsAssignableFrom(closed)) continue;
            if (closed.GetConstructors().Any(c => IsConfigConstructor(c)))
                yield return new object[] { closed.Name.Split('`')[0] };
        }
    }

    private static bool IsConfigConstructor(ConstructorInfo constructor)
    {
        var parameters = constructor.GetParameters();
        return parameters.Length > 0 && parameters[0].ParameterType == typeof(SchedulerConfig<float>)
            && parameters.Skip(1).All(p => p.HasDefaultValue);
    }

    private static INoiseScheduler<float> CreateScheduler(string name)
    {
        var type = typeof(NoiseSchedulerBase<float>).Assembly.GetTypes()
            .Single(t => t.IsGenericTypeDefinition && t.Name == name + "`1")
            .MakeGenericType(typeof(float));
        var constructor = type.GetConstructors().Where(IsConfigConstructor).OrderBy(c => c.GetParameters().Length).First();
        var parameters = constructor.GetParameters();
        var arguments = new object?[parameters.Length];
        for (int i = 1; i < parameters.Length; i++)
            arguments[i] = parameters[i].Name == "seed" ? 7 : parameters[i].DefaultValue;
        foreach (var config in new[] { SchedulerConfig<float>.CreateStableDiffusion(), SchedulerConfig<float>.CreateRectifiedFlow() })
        {
            arguments[0] = config;
            try { return (INoiseScheduler<float>)constructor.Invoke(arguments); }
            catch (TargetInvocationException) { }
        }
        throw new InvalidOperationException($"{name} accepts neither the Stable Diffusion nor the rectified-flow config.");
    }

    private static CogView4Model<float> HostModel(INoiseScheduler<float> scheduler) => new(
        scheduler: scheduler,
        predictor: new SiTPredictor<float>(inputChannels: 16, numHeads: 2, hiddenSize: 64, numLayers: 2, seed: 42),
        vae: new StandardVAE<float>(inputChannels: 3, latentChannels: 16, baseChannels: 16,
            channelMultipliers: new[] { 1, 2 }, numResBlocksPerLevel: 1, seed: 42),
        seed: 42);

    private static Vector<float> Ramp(int length, double frequency)
    {
        var v = new Vector<float>(length);
        for (int i = 0; i < length; i++) v[i] = (float)Math.Sin(frequency * (i + 1));
        return v;
    }

    /// <summary>
    /// A model cloned after its scheduler's timesteps were set gets a scheduler that steps exactly like the source's
    /// without setting them again: everything the timesteps derive (log-SNR, alpha and sigma tables, sigma grids) is
    /// restored with them, not only the timestep array.
    /// </summary>
    [Theory]
    [MemberData(nameof(AllSchedulers))]
    public void Clone_AfterSetTimesteps_StepsLikeTheSource(string name)
    {
        using var source = HostModel(CreateScheduler(name));
        source.Scheduler.SetTimesteps(10);
        using var clone = (CogView4Model<float>)source.Clone();

        var sample = Ramp(48, 0.37);
        var cloneSample = sample.Clone();
        var timesteps = source.Scheduler.Timesteps.ToArray();
        Assert.Equal(timesteps, clone.Scheduler.Timesteps.ToArray());
        for (int step = 0; step < Math.Min(3, timesteps.Length); step++)
        {
            var modelOutput = Ramp(48, 0.11 * (step + 1));
            sample = source.Scheduler.Step(modelOutput, timesteps[step], sample, 0f);
            cloneSample = clone.Scheduler.Step(modelOutput, timesteps[step], cloneSample, 0f);
            Assert.Equal(sample.ToArray(), cloneSample.ToArray());
        }
    }

    /// <summary>
    /// A seeded stochastic sampler's clone draws the same noise as its source when neither is given noise, whether
    /// it is cloned before or after the source's first draw, and the two streams stay independent.
    /// </summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void Clone_OfASeededStochasticSampler_DrawsTheSourcesNoise(bool drawBeforeCloning)
    {
        using var source = HostModel(new ConsistencyModelScheduler<float>(SchedulerConfig<float>.CreateStableDiffusion(), seed: 7));
        source.Scheduler.SetTimesteps(4);
        var timesteps = source.Scheduler.Timesteps.ToArray();
        int first = 0;
        if (drawBeforeCloning)
            _ = source.Scheduler.Step(Ramp(48, 0.2), timesteps[first++], Ramp(48, 0.3), 0f);
        using var clone = (CogView4Model<float>)source.Clone();

        for (int step = first; step < timesteps.Length - 1; step++)
        {
            var modelOutput = Ramp(48, 0.05 * (step + 1));
            var sample = Ramp(48, 0.4);
            var fromSource = source.Scheduler.Step(modelOutput, timesteps[step], sample, 0f);
            var fromClone = clone.Scheduler.Step(modelOutput, timesteps[step], sample.Clone(), 0f);
            Assert.Equal(fromSource.ToArray(), fromClone.ToArray());
        }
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
