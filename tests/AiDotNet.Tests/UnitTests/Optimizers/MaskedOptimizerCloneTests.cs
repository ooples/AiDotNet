using System;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;
using AiDotNet.LearningRateSchedulers;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Optimizers;
using AiDotNet.Tests.ModelFamilyTests.Base;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Optimizers;

/// <summary>
/// Models with per-parameter rates or decays name the parameters their AdamW masks describe. A clone trains tensors of
/// its own, so its optimizer must name those: one that still named the original's refused the clone's first step.
/// </summary>
public class MaskedOptimizerCloneTests
{
    private const BindingFlags Members = BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic;

    /// <summary>
    /// One model per way of holding such an optimizer: given to the constructor, built on first use, built by a shared
    /// solver, kept per training stage, and kept by a helper object.
    /// </summary>
    [Theory(Timeout = 300000)]
    [InlineData("SegNeXt")]
    [InlineData("Mask2Former")]
    [InlineData("Chronos")]
    [InlineData("BasicVSR")]
    [InlineData("M2M")]
    [InlineData("SAM21")]
    [InlineData("FishSpeech")]
    [InlineData("MaskGCT")]
    public async System.Threading.Tasks.Task AClone_TrainsWithMasksOfItsOwnTensors(string model)
    {
        await System.Threading.Tasks.Task.Yield();
        var fixture = Type.GetType($"AiDotNet.Tests.ModelFamilyTests.Generated.{model}Tests", throwOnError: true)!;
        var family = fixture;
        while (!family.IsGenericType || family.GetGenericTypeDefinition() != typeof(NeuralNetworkModelTestBase<>))
            family = family.BaseType ?? throw new InvalidOperationException($"{model} is not a neural network fixture.");
        var check = typeof(MaskedOptimizerCloneTests).GetMethod(nameof(Check), BindingFlags.Static | BindingFlags.NonPublic)!;
        check.MakeGenericMethod(family.GetGenericArguments()[0]).Invoke(null, new[] { Activator.CreateInstance(fixture), family });
    }

    private static void Check<T>(object fixture, Type family)
    {
        object Call(string name, params object[] arguments) => family.GetMethods(Members)
            .First(m => m.Name == name && m.GetParameters().Length == arguments.Length).Invoke(fixture, arguments)!;
        var random = new Random(42);
        using var network = (NeuralNetworkBase<T>)Call("CreateNetwork");
        var input = (Tensor<T>)Call("CreateRandomTensor", family.GetProperty("EffectiveInputShape", Members)!.GetValue(fixture)!, random);
        var target = (Tensor<T>)Call("CreateLossCompatibleTarget", network,
            family.GetProperty("ShapeCheckedOutputShape", Members)!.GetValue(fixture)!, random);
        network.Predict(input);
        network.Train(input, target);

        using var clone = (NeuralNetworkBase<T>)network.Clone();
        Assert.NotEmpty(Masked(network));
        var schedules = Schedules(network);
        var positions = schedules.Select(schedule => schedule.CurrentStep).ToArray();
        clone.SetTrainingMode(true);
        clone.Train(input, target);

        var own = new HashSet<Tensor<T>>(clone.CollectModelTrainableTensors(), AiDotNet.Helpers.TensorReferenceComparer<Tensor<T>>.Instance);
        var masked = Masked(clone);
        Assert.NotEmpty(masked); // Otherwise the checks below would hold for a clone whose optimizer wasn't found.
        Assert.All(masked, options => Assert.All(options.MaskParameters!.Where(p => p.Length > 0), p => Assert.Contains(p, own)));
        // Training the clone must not advance the original's schedule.
        Assert.Empty(Schedules(clone).Intersect(schedules));
        Assert.Equal(positions, schedules.Select(schedule => schedule.CurrentStep));
        // The original still trains.
        network.Train(input, target);
    }

    private static List<ILearningRateScheduler> Schedules<T>(NeuralNetworkBase<T> network) =>
        Masked(network).Select(options => options.LearningRateScheduler).OfType<ILearningRateScheduler>().ToList();

    /// <summary>
    /// The options of every optimizer with named masks that the network holds: in a field, in a list or dictionary, or
    /// in a helper object.
    /// </summary>
    private static List<AdamWOptimizerOptions<T, Tensor<T>, Tensor<T>>> Masked<T>(NeuralNetworkBase<T> network)
    {
        var found = new List<AdamWOptimizerOptions<T, Tensor<T>, Tensor<T>>>();
        var visited = new HashSet<object>(AiDotNet.Helpers.TensorReferenceComparer<object>.Instance);
        var open = new Stack<object>();
        open.Push(network);
        while (open.Count > 0)
        {
            var current = open.Pop();
            if (!visited.Add(current)) continue;
            if (current is AdamWOptimizer<T, Tensor<T>, Tensor<T>> optimizer)
            {
                if (optimizer.GetOptions() is AdamWOptimizerOptions<T, Tensor<T>, Tensor<T>> { MaskParameters: not null } options)
                    found.Add(options);
                continue;
            }

            if (current is System.Collections.IEnumerable items)
            {
                foreach (var item in current is System.Collections.IDictionary map ? map.Values : items) Follow(item);
                continue;
            }

            for (var type = current.GetType(); type is not null; type = type.BaseType)
                foreach (var field in type.GetFields(Members | BindingFlags.DeclaredOnly))
                    if (!field.FieldType.IsValueType) Follow(field.GetValue(current));
        }

        return found;

        void Follow(object? value)
        {
            if (value is null or string or Delegate or Array { Rank: > 1 }) return;
            var type = value.GetType();
            var element = type.IsArray ? type.GetElementType() : type.IsGenericType ? type.GetGenericArguments()[^1] : null;
            // A layer's tensors and a buffer's numbers are not where a model keeps its optimizers.
            if (value is AiDotNet.Interfaces.ILayer<T> or Tensor<T> or Vector<T> or Matrix<T>) return;
            if (value is System.Collections.IEnumerable ? element is { IsValueType: false }
                : type.Assembly == typeof(NeuralNetworkBase<T>).Assembly) open.Push(value);
        }
    }

    [Fact]
    public void ARebuiltOptimizer_HasAScheduleOfItsOwn_AtTheSamePosition()
    {
        using var network = new FeedForwardNeuralNetwork<double>(new NeuralNetworkArchitecture<double>(
            AiDotNet.Enums.InputType.OneDimensional, AiDotNet.Enums.NeuralNetworkTaskType.Regression, inputSize: 3, outputSize: 2));
        var warmup = new LinearWarmupScheduler(0.1, 4, 10);
        var decay = new LambdaLRScheduler(0.1, step => 1.0 / (step + 1));
        var schedule = new SequentialLRScheduler(new List<ILearningRateScheduler> { warmup, decay }, new[] { 3 });
        for (int step = 0; step < 4; step++) schedule.Step();
        var source = new AdamWOptimizer<double, Tensor<double>, Tensor<double>>(network,
            new AdamWOptimizerOptions<double, Tensor<double>, Tensor<double>> { LearningRateScheduler = schedule });

        var rebuilt = (AdamWOptimizer<double, Tensor<double>, Tensor<double>>)AiDotNet.Models.CloneEngine.RebuildOptimizer(source, network);
        var copy = Assert.IsType<SequentialLRScheduler>(rebuilt.LearningRateScheduler);

        Assert.NotSame(schedule, copy);
        Assert.Equal((4, 1, schedule.CurrentLearningRate), (copy.CurrentStep, copy.CurrentSchedulerIndex, copy.CurrentLearningRate));
        double next = copy.Step();
        Assert.Equal((4, 1), (schedule.CurrentStep, decay.CurrentStep));
        Assert.Equal(next, schedule.Step());
    }
}
