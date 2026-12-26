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
        Run(model, nameof(Check));
    }

    /// <summary>
    /// A trained model comes back from its file alone, with the same answers, and trains on. The file has only the digest of
    /// the masks, so the loaded network's own optimizer supplies them, and the file its learning-rate schedule. One model per
    /// place that makes such an optimizer: the constructor, the segmentation base and the model's first step.
    /// </summary>
    [Theory(Timeout = 300000)]
    [InlineData("SegNeXt")]
    [InlineData("Mask2Former")]
    [InlineData("Chronos")]
    [InlineData("BasicVSR")]
    [InlineData("M2M")]
    public async System.Threading.Tasks.Task ATrainedModel_IsRebuiltFromItsBytesAlone_AndTrainsOn(string model)
    {
        await System.Threading.Tasks.Task.Yield();
        Run(model, nameof(CheckSaved));
    }

    /// <summary>
    /// Models whose constructor takes no optimizer, or that keep the one they made in a helper: their file does not mention
    /// it. They come back with the same answers and make a new one, and a trained model also takes a file and trains on.
    /// </summary>
    [Theory(Timeout = 300000)]
    [InlineData("SAM21")]
    [InlineData("FishSpeech")]
    [InlineData("MaskGCT")]
    public async System.Threading.Tasks.Task AModelWithAnOptimizerOfItsOwn_TrainsOnAfterLoading(string model)
    {
        await System.Threading.Tasks.Task.Yield();
        Run(model, nameof(CheckLoaded));
    }

    /// <summary>
    /// A schedule with the settings the model itself gives it goes on where it was, not from its start, and the next step
    /// after loading moves it and its rate as the next step of the saved model does.
    /// </summary>
    [Theory(Timeout = 300000)]
    [InlineData("SegNeXt")]
    [InlineData("Chronos")]
    [InlineData("M2M")]
    public async System.Threading.Tasks.Task TheModelsOwnSchedule_GoesOnAfterLoading(string model)
    {
        await System.Threading.Tasks.Task.Yield();
        Run(model, nameof(CheckOwnSchedule));
    }

    /// <summary>Masks that are not the network's own cannot come from a file, and loading says so.</summary>
    [Fact(Timeout = 300000)]
    public async System.Threading.Tasks.Task ATrainedModelWithOtherMasks_IsRefused()
    {
        await System.Threading.Tasks.Task.Yield();
        Run("Mask2Former", nameof(CheckRefused));
    }

    private static void Run(string model, string name)
    {
        var fixture = Type.GetType($"AiDotNet.Tests.ModelFamilyTests.Generated.{model}Tests", throwOnError: true)!;
        var family = fixture;
        while (!family.IsGenericType || family.GetGenericTypeDefinition() != typeof(NeuralNetworkModelTestBase<>))
            family = family.BaseType ?? throw new InvalidOperationException($"{model} is not a neural network fixture.");
        var check = typeof(MaskedOptimizerCloneTests).GetMethod(name, BindingFlags.Static | BindingFlags.NonPublic)
            ?? throw new InvalidOperationException($"{name} is missing.");
        check.MakeGenericMethod(family.GetGenericArguments()[0]).Invoke(null, new[] { Activator.CreateInstance(fixture), family });
    }

    private static void Check<T>(object fixture, Type family)
    {
        using var network = Trained<T>(fixture, family, out var input, out var target);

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

    private static void CheckSaved<T>(object fixture, Type family)
    {
        using var network = Trained<T>(fixture, family, out var input, out var target);
        // Another schedule than the one the model gives its optimizer, some steps in.
        var schedule = new LinearWarmupScheduler(1e-4, warmupSteps: 10, warmupInitLr: 1e-7);
        for (int step = 0; step < 3; step++) schedule.Step();
        foreach (var optimizer in Optimizers(network)) optimizer.SetLearningRateScheduler(schedule);
        network.SetTrainingMode(false);
        var expected = network.Predict(input);

        using var loaded = Load(network);
        AssertAnswers(loaded, input, expected);

        Assert.Equal(Masked(network).Count, Masked(loaded).Count);
        Assert.NotEmpty(Masked(loaded));
        Assert.All(Optimizers(loaded), optimizer =>
        {
            var restored = Assert.IsType<LinearWarmupScheduler>(optimizer.LearningRateScheduler);
            Assert.NotSame(schedule, restored);
            Assert.Equal((3, 10, schedule.CurrentLearningRate), (restored.CurrentStep, restored.WarmupSteps, restored.CurrentLearningRate));
        });

        AssertTrainsOn(loaded, input, target, steps: 1);
    }

    private static void CheckOwnSchedule<T>(object fixture, Type family)
    {
        using var network = Trained<T>(fixture, family, out var input, out var target);
        foreach (var schedule in Schedules(network))
            for (int step = 0; step < 4; step++) schedule.Step();

        using var loaded = Load(network);
        AssertSamePositions();
        Assert.Empty(Schedules(network).Intersect(Schedules(loaded)));
        // A recipe's schedule is still fitted to the length of a later run.
        Assert.Equal(Optimizers(network).Select(optimizer => optimizer.ScheduleIsRecipes),
            Optimizers(loaded).Select(optimizer => optimizer.ScheduleIsRecipes));
        foreach (var each in new[] { network, loaded })
        {
            each.SetTrainingMode(true);
            each.Train(input, target);
        }

        AssertSamePositions();

        void AssertSamePositions()
        {
            var expected = Positions(network);
            Assert.NotEmpty(expected);
            Assert.All(expected, position => Assert.True(position.Step >= 4));
            Assert.Equal(expected, Positions(loaded));
        }

        static List<(Type Type, int Step, double Rate)> Positions(NeuralNetworkBase<T> model) =>
            Schedules(model).Select(schedule => (schedule.GetType(), schedule.CurrentStep, schedule.CurrentLearningRate)).ToList();
    }

    private static void CheckLoaded<T>(object fixture, Type family)
    {
        using var network = Trained<T>(fixture, family, out var input, out var target);
        network.SetTrainingMode(false);
        var expected = network.Predict(input);
        byte[] saved = network.Serialize();

        // A new schedule can start its warmup at a rate of zero, so the first step need not move anything.
        using var loaded = Load(network);
        AssertAnswers(loaded, input, expected);
        AssertTrainsOn(loaded, input, target, steps: 3);

        network.SetTrainingMode(true);
        for (int step = 0; step < 2; step++) network.Train(input, target);
        network.Deserialize(saved);
        AssertAnswers(network, input, expected);
        AssertTrainsOn(network, input, target, steps: 3);
    }

    private static void AssertAnswers<T>(NeuralNetworkBase<T> network, Tensor<T> input, Tensor<T> expected)
    {
        network.SetTrainingMode(false);
        var actual = network.Predict(input);
        Assert.Equal(expected.Shape.ToArray(), actual.Shape.ToArray());
        double tolerance = typeof(T) == typeof(float) ? 1e-4 : 1e-10;
        for (int i = 0; i < expected.Length; i++)
        {
            double a = Convert.ToDouble(expected.GetFlat(i)), b = Convert.ToDouble(actual.GetFlat(i));
            Assert.True(Math.Abs(a - b) <= tolerance * Math.Max(1.0, Math.Abs(a)), $"Output[{i}] changed after loading: {a} -> {b}");
        }
    }

    private static void AssertTrainsOn<T>(NeuralNetworkBase<T> network, Tensor<T> input, Tensor<T> target, int steps)
    {
        var before = network.GetParameters().ToArray();
        network.SetTrainingMode(true);
        for (int step = 0; step < steps; step++) network.Train(input, target);
        Assert.NotEqual(before, network.GetParameters().ToArray());
        var masked = Masked(network);
        Assert.NotEmpty(masked);
        var own = new HashSet<Tensor<T>>(network.CollectModelTrainableTensors(), AiDotNet.Helpers.TensorReferenceComparer<Tensor<T>>.Instance);
        Assert.All(masked, options => Assert.All(
            Assert.IsAssignableFrom<IReadOnlyList<Tensor<T>>>(options.MaskParameters).Where(p => p.Length > 0), p => Assert.Contains(p, own)));
    }

    private static void CheckRefused<T>(object fixture, Type family)
    {
        using var network = Trained<T>(fixture, family, out var input, out var target);
        var masked = Assert.Single(Masked(network));
        masked.LearningRateMask = new Vector<T>(Assert.IsType<Vector<T>>(masked.LearningRateMask).Length);
        byte[] saved = network.Serialize();
        using var file = new System.IO.MemoryStream(saved, writable: false);
        using var loaded = Assert.IsAssignableFrom<NeuralNetworkBase<T>>(AiDotNet.Helpers.ModelTypeRegistry.CreateInstance<T>(network.GetType(), file));
        loaded.Predict(input);
        var before = loaded.GetParameters().ToArray();
        Assert.NotEqual(network.GetParameters().ToArray(), before);
        Assert.Empty(Masked(loaded));
        // A refused file changes nothing, and trying it again does not get it accepted.
        for (int attempt = 0; attempt < 2; attempt++)
        {
            var error = Assert.Throws<InvalidOperationException>(() => loaded.Deserialize(saved));
            Assert.Contains("Mask", error.Message, StringComparison.Ordinal);
            Assert.Contains("which a file cannot hold", error.Message, StringComparison.Ordinal);
            Assert.Equal(before, loaded.GetParameters().ToArray());
            // Nor does the optimizer stay that loading made to compare the masks.
            Assert.Empty(Masked(loaded));
        }

        AssertTrainsOn(loaded, input, target, steps: 1);
    }

    private static NeuralNetworkBase<T> Trained<T>(object fixture, Type family, out Tensor<T> input, out Tensor<T> target)
    {
        object? Call(string name, params object[] arguments) => family.GetMethods(Members)
            .First(m => m.Name == name && m.GetParameters().Length == arguments.Length).Invoke(fixture, arguments);
        int[] Shape(string name) => Assert.IsType<int[]>(family.GetProperty(name, Members)?.GetValue(fixture));
        var random = new Random(42);
        var network = Assert.IsAssignableFrom<NeuralNetworkBase<T>>(Call("CreateNetwork"));
        input = Assert.IsAssignableFrom<Tensor<T>>(Call("CreateRandomTensor", Shape("EffectiveInputShape"), random));
        target = Assert.IsAssignableFrom<Tensor<T>>(Call("CreateLossCompatibleTarget", network, Shape("ShapeCheckedOutputShape"), random));
        network.Predict(input);
        network.Train(input, target);
        return network;
    }

    private static NeuralNetworkBase<T> Load<T>(NeuralNetworkBase<T> network)
    {
        byte[] saved = network.Serialize();
        using var file = new System.IO.MemoryStream(saved, writable: false);
        var loaded = Assert.IsAssignableFrom<NeuralNetworkBase<T>>(AiDotNet.Helpers.ModelTypeRegistry.CreateInstance<T>(network.GetType(), file));
        using (SerializedArchitectureAdoption.Begin()) loaded.Deserialize(saved);
        return loaded;
    }

    private static List<ILearningRateScheduler> Schedules<T>(NeuralNetworkBase<T> network) =>
        Masked(network).Select(options => options.LearningRateScheduler).OfType<ILearningRateScheduler>().ToList();

    /// <summary>The options of every optimizer with named masks that the network holds.</summary>
    private static List<AdamWOptimizerOptions<T, Tensor<T>, Tensor<T>>> Masked<T>(NeuralNetworkBase<T> network) =>
        Optimizers(network).Select(optimizer => (AdamWOptimizerOptions<T, Tensor<T>, Tensor<T>>)optimizer.GetOptions()).ToList();

    /// <summary>
    /// Every optimizer with named masks that the network holds: in a field, in a list or dictionary, or in a helper object.
    /// </summary>
    private static List<AdamWOptimizer<T, Tensor<T>, Tensor<T>>> Optimizers<T>(NeuralNetworkBase<T> network)
    {
        var found = new List<AdamWOptimizer<T, Tensor<T>, Tensor<T>>>();
        var visited = new HashSet<object>(AiDotNet.Helpers.TensorReferenceComparer<object>.Instance);
        var open = new Stack<object>();
        open.Push(network);
        while (open.Count > 0)
        {
            var current = open.Pop();
            if (!visited.Add(current)) continue;
            if (current is AdamWOptimizer<T, Tensor<T>, Tensor<T>> optimizer)
            {
                if (optimizer.GetOptions() is AdamWOptimizerOptions<T, Tensor<T>, Tensor<T>> { MaskParameters: not null })
                    found.Add(optimizer);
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
