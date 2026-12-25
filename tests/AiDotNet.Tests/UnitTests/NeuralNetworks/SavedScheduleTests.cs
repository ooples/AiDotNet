using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Threading.Tasks;
using AiDotNet.ActivationFunctions;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LearningRateSchedulers;
using AiDotNet.LossFunctions;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;
using Xunit;

namespace AiDotNet.Tests.UnitTests.NeuralNetworks;

/// <summary>
/// A network that is saved halfway, loaded and trained on has the learning rates of one that trained without a break. A
/// schedule its file cannot hold never disappears without a sign.
/// </summary>
public class SavedScheduleTests
{
    private const BindingFlags Members = BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic;
    private const int Before = 2, After = 3;

    /// <summary>An optimizer given to the constructor, the network's own, the shared default, and one for each of two networks.</summary>
    [Theory(Timeout = 120000)]
    [InlineData("given")]
    [InlineData("own")]
    [InlineData("shared default")]
    [InlineData("two")]
    public async Task TrainingOnAfterLoading_HasTheRatesOfAnUninterruptedRun(string holding)
    {
        await Task.Yield();
        using var network = Create(holding);
        var input = Values(3, holding == "two" ? 8 : 3);
        var target = Values(4, holding == "two" ? 4 : 1);
        network.Predict(input);
        if (holding is "own" or "shared default")
        {
            network.ResolveTrainingOptimizer();
            foreach (var optimizer in network.NamedOptimizers().Select(named => named.Optimizer).Distinct())
                optimizer.SetLearningRateScheduler(new CosineAnnealingLRScheduler(1e-3, 20));
        }

        Compare(network, () => holding is "given" or "own" ? FromFile(network) : Create(holding), input, target);
        if (holding == "two")
            Assert.Equal(2, network.NamedOptimizers().Select(named => named.Optimizer).Distinct().Count(optimizer => optimizer.LearningRateScheduler is not null));
    }

    /// <summary>
    /// An optimizer that a helper object keeps, one in a field of the class, one per training stage, and those with an entry
    /// per weight, which can be created only after the weights are loaded.
    /// </summary>
    [Theory(Timeout = 300000)]
    [InlineData("SAM21")]
    [InlineData("FishSpeech")]
    [InlineData("MaskGCT")]
    [InlineData("SegNeXt")]
    [InlineData("Mask2Former")]
    [InlineData("Chronos")]
    [InlineData("BasicVSR")]
    [InlineData("M2M")]
    public async Task AModelWithItsOwnKindOfOptimizer_ContinuesItsSchedule(string model)
    {
        await Task.Yield();
        var fixture = Type.GetType($"AiDotNet.Tests.ModelFamilyTests.Generated.{model}Tests", throwOnError: true)
            ?? throw new InvalidOperationException($"There is no fixture for {model}.");
        var family = fixture;
        while (!family.IsGenericType || family.GetGenericTypeDefinition() != typeof(NeuralNetworkModelTestBase<>))
            family = family.BaseType ?? throw new InvalidOperationException($"{model} is not a neural network fixture.");
        var check = typeof(SavedScheduleTests).GetMethod(nameof(CompareModel), BindingFlags.Static | BindingFlags.NonPublic)
            ?? throw new InvalidOperationException("The check is missing.");
        check.MakeGenericMethod(family.GetGenericArguments()[0]).Invoke(null, new[] { Activator.CreateInstance(fixture), family });
    }

    private static void CompareModel<T>(object fixture, Type family)
    {
        object? Call(string name, params object[] arguments) => family.GetMethods(Members)
            .First(m => m.Name == name && m.GetParameters().Length == arguments.Length).Invoke(fixture, arguments);
        int[] Shape(string name) => Assert.IsType<int[]>(family.GetProperty(name, Members)?.GetValue(fixture));
        var random = new Random(42);
        using var network = Assert.IsAssignableFrom<NeuralNetworkBase<T>>(Call("CreateNetwork"));
        var input = Assert.IsAssignableFrom<Tensor<T>>(Call("CreateRandomTensor", Shape("EffectiveInputShape"), random));
        var target = Assert.IsAssignableFrom<Tensor<T>>(Call("CreateLossCompatibleTarget", network, Shape("ShapeCheckedOutputShape"), random));
        network.Predict(input);
        network.Train(input, target);
        foreach (var optimizer in network.NamedOptimizers().Select(named => named.Optimizer).Distinct())
        {
            if (optimizer.CurrentStep > 0 && optimizer.LearningRateScheduler is null)
                optimizer.SetLearningRateScheduler(new CosineAnnealingLRScheduler(1e-4, 20));
        }

        Compare(network, () => FromFile(network), input, target);
    }

    private static void Compare<T>(NeuralNetworkBase<T> network, Func<NeuralNetworkBase<T>> create, Tensor<T> input, Tensor<T> target)
    {
        var zero = MathHelper.GetNumericOperations<T>().Zero;
        void Train(NeuralNetworkBase<T> trained)
        {
            trained.Train(input, target);
            trained.EndTrainingEpoch(zero); // Some of the schedules step once per epoch.
        }

        for (int step = 0; step < Before; step++) Train(network);
        byte[] saved = network.Serialize();
        using var loaded = create();
        using (SerializedArchitectureAdoption.Begin()) loaded.Deserialize(saved);

        for (int step = 1; step <= After; step++)
        {
            Train(network);
            Train(loaded);
            var expected = Rates(network);
            // At least this many: a model can take several steps on a batch, and hold an optimizer it never steps.
            Assert.Contains(expected.Values, schedule => schedule.Step >= Before + step);
            Assert.Equal(expected, Rates(loaded));
        }
    }

    /// <summary>Where each optimizer's schedule stands. An optimizer in several fields counts under the first.</summary>
    private static SortedDictionary<string, (int Step, double Rate)> Rates<T>(NeuralNetworkBase<T> network)
    {
        var rates = new SortedDictionary<string, (int, double)>(StringComparer.Ordinal);
        foreach (var named in network.NamedOptimizers().GroupBy(named => named.Optimizer).Select(fields => fields.First()))
            if (named.Optimizer.LearningRateScheduler is { } schedule)
                rates[named.Name] = (schedule.CurrentStep, named.Optimizer.GetCurrentLearningRate());
        return rates;
    }

    /// <summary>A recipe's schedule may be fitted to the next run, a caller's may not, so the file says whose it was.</summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void AFile_SaysWhoseTheScheduleWas(bool callers)
    {
        using var network = Regression(null);
        var schedule = new LinearWarmupScheduler(1e-3, 4, 10);
        if (callers) CallersSchedule.Mark(schedule);
        Optimizer(network).SetLearningRateScheduler(schedule);

        using var loaded = Regression(null);
        loaded.Deserialize(network.Serialize());
        Assert.IsType<LinearWarmupScheduler>(Optimizer(loaded).LearningRateScheduler);
        Assert.Equal(callers, CallersSchedule.Is(Optimizer(loaded).LearningRateScheduler));
    }

    private static GradientBasedOptimizerBase<double, Tensor<double>, Tensor<double>> Optimizer(NeuralNetworkBase<double> network)
        => Assert.IsAssignableFrom<GradientBasedOptimizerBase<double, Tensor<double>, Tensor<double>>>(network.ResolveTrainingOptimizer());

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void AScheduleAFileCannotHold_HasToBeSetAgain(bool savedOnceMore)
    {
        var input = Values(3, 3);
        var target = Values(4, 1);
        using var network = Regression(AdamW(new LambdaLRScheduler(1e-2, step => 1.0 / (step + 1))));
        network.Train(input, target);
        network.SetTrainingMode(false);
        var expected = network.Predict(input);

        using var first = Load(network);
        using var loaded = savedOnceMore ? Load(first) : first;
        AssertSame(expected, loaded.Predict(input));
        var weights = loaded.GetParameters().ToArray();
        var error = Assert.Throws<InvalidOperationException>(() => loaded.Train(input, target));
        Assert.Contains(nameof(LambdaLRScheduler), error.Message, StringComparison.Ordinal);
        Assert.Contains("set the schedule again", error.Message, StringComparison.Ordinal);
        Assert.Equal(weights, loaded.GetParameters().ToArray());

        Optimizer(loaded).SetLearningRateScheduler(new LambdaLRScheduler(1e-2, _ => 1.0));
        loaded.Train(input, target);
        Assert.NotEqual(weights, loaded.GetParameters().ToArray());
    }

    /// <summary>A function is no part of a file, but a network built with the same one is recognized by its rates.</summary>
    [Theory]
    [InlineData(1.0, 2)]
    [InlineData(2.0, 0)]
    public void ANetworkBuiltInCodeWithAFunction_KeepsItsOwn(double slope, int position)
    {
        ILearningRateScheduler Decay(double by) => new LambdaLRScheduler(1e-2, step => 1.0 / (by * step + 1));
        var input = Values(3, 3);
        var target = Values(4, 1);
        using var network = Regression(AdamW(Decay(1.0)));
        for (int step = 0; step < 2; step++) network.Train(input, target);

        var own = Decay(slope);
        using var loaded = Regression(AdamW(own));
        loaded.Deserialize(network.Serialize());
        Assert.Equal(position, own.CurrentStep);
        loaded.Train(input, target);
        Assert.Equal(position + 1, own.CurrentStep);
    }

    [Fact]
    public void AFileOfTheOlderFormat_StartsTheScheduleOver()
    {
        var input = Values(3, 3);
        var target = Values(4, 1);
        using var network = Regression(AdamW(new LinearWarmupScheduler(1e-2, 4, 10)));
        for (int step = 0; step < 2; step++) network.Train(input, target);
        byte[] saved = network.Serialize();
        byte[] older = NestedLayerFileTests.InTheOlderForm(network, saved, out _);

        Assert.Equal(2, Position(saved));
        Assert.Equal(0, Position(older));

        static int Position(byte[] file)
        {
            using var loaded = Regression(AdamW(new LinearWarmupScheduler(1e-2, 4, 10)));
            loaded.Deserialize(file);
            return Optimizer(loaded).LearningRateScheduler?.CurrentStep ?? -1;
        }
    }

    [Fact]
    public void ACopyOfALoadedNetwork_ContinuesTheSchedule()
    {
        var input = Values(3, 3);
        var target = Values(4, 1);
        using var network = new SharedDefaultNetwork();
        network.Predict(input);
        Optimizer(network).SetLearningRateScheduler(new CosineAnnealingLRScheduler(1e-3, 20));
        for (int step = 0; step < 2; step++)
        {
            network.Train(input, target);
            network.EndTrainingEpoch(0.0);
        }

        using var loaded = new SharedDefaultNetwork();
        loaded.Deserialize(network.Serialize());
        using var copy = Assert.IsType<SharedDefaultNetwork>(loaded.DeepCopy());
        Assert.Equal(Rates(network), Rates(copy.WithOptimizer()));
        Assert.Equal(Rates(network), Rates(loaded.WithOptimizer()));
    }

    private static NeuralNetworkBase<double> Create(string holding) => holding switch
    {
        "given" => Regression(AdamW(new LinearWarmupScheduler(1e-2, 4, 10, decayMode: LinearWarmupScheduler.DecayMode.Cosine))),
        "own" => Regression(null),
        "shared default" => new SharedDefaultNetwork(),
        _ => new GenerativeAdversarialNetwork<double>(
            Layout(8, 4, NeuralNetworkTaskType.Generative), Layout(4, 1, NeuralNetworkTaskType.BinaryClassification), InputType.OneDimensional,
            generatorOptimizer: AdamW(new LinearWarmupScheduler(1e-3, 4, 10)),
            discriminatorOptimizer: AdamW(new ExponentialLRScheduler(4e-3, 0.9))),
    };

    private static FeedForwardNeuralNetwork<double> Regression(IGradientBasedOptimizer<double, Tensor<double>, Tensor<double>>? optimizer)
        => new(Layout(3, 1, NeuralNetworkTaskType.Regression), optimizer);

    private static NeuralNetworkArchitecture<double> Layout(int inputs, int outputs, NeuralNetworkTaskType task) => new(
        inputType: InputType.OneDimensional, taskType: task, inputSize: inputs, outputSize: outputs,
        layers: new List<ILayer<double>>
        {
            new DenseLayer<double>(8, (IActivationFunction<double>)new TanhActivation<double>()),
            new DenseLayer<double>(outputs, (IActivationFunction<double>)new IdentityActivation<double>()),
        });

    private static AdamWOptimizer<double, Tensor<double>, Tensor<double>> AdamW(ILearningRateScheduler schedule) => new(null,
        new AdamWOptimizerOptions<double, Tensor<double>, Tensor<double>>
        {
            LearningRateScheduler = schedule, SchedulerStepMode = SchedulerStepMode.StepPerBatch,
        });

    /// <summary>A network without an optimizer of its own trains with the one its base class creates.</summary>
    private sealed class SharedDefaultNetwork : NeuralNetworkBase<double>
    {
        public SharedDefaultNetwork()
            : base(new NeuralNetworkArchitecture<double>(
                inputType: InputType.OneDimensional, taskType: NeuralNetworkTaskType.Regression, inputSize: 3, outputSize: 1),
                new MeanSquaredErrorLoss<double>())
            => InitializeLayers();

        public SharedDefaultNetwork WithOptimizer()
        {
            ResolveTrainingOptimizer();
            return this;
        }

        protected override void InitializeLayers()
        {
            Layers.Add(new FullyConnectedLayer<double>(3, 8, new TanhActivation<double>()));
            Layers.Add(new FullyConnectedLayer<double>(8, 1, new IdentityActivation<double>()));
        }

        public override ModelMetadata<double> GetModelMetadata() => new() { Name = nameof(SharedDefaultNetwork) };
    }

    private static Tensor<double> Values(int seed, int columns)
    {
        var random = new Random(seed);
        var values = new double[4 * columns];
        for (int i = 0; i < values.Length; i++) values[i] = random.NextDouble() * 2 - 1;
        return new Tensor<double>(new[] { 4, columns }, new Vector<double>(values));
    }

    private static NeuralNetworkBase<double> Load(NeuralNetworkBase<double> network)
    {
        var loaded = FromFile(network);
        using (SerializedArchitectureAdoption.Begin()) loaded.Deserialize(network.Serialize());
        return loaded;
    }

    /// <summary>A network built from what the file says about its construction, as a loader without one builds it.</summary>
    private static NeuralNetworkBase<T> FromFile<T>(NeuralNetworkBase<T> network)
    {
        using var file = new MemoryStream(network.Serialize(), writable: false);
        return Assert.IsAssignableFrom<NeuralNetworkBase<T>>(ModelTypeRegistry.CreateInstance<T>(network.GetType(), file));
    }

    private static void AssertSame(Tensor<double> expected, Tensor<double> actual)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++) Assert.Equal(expected.GetFlat(i), actual.GetFlat(i), 12);
    }
}
