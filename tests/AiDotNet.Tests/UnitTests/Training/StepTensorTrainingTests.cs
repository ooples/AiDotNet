using System;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;
using System.Threading.Tasks;
using AiDotNet.ActivationFunctions;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LoRA.Adapters;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.Engines.Optimization;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;
using AiDotNet.Training;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Training;

/// <summary>
/// A compiled training step uses the tensors, draws and gradient checks of its own step, not those it was traced with.
/// </summary>
public class StepTensorTrainingTests
{
    private static Tensor<T> Wave<T>(double phase, params int[] shape)
    {
        var tensor = new Tensor<T>(shape);
        var ops = AiDotNet.Tensors.Helpers.MathHelper.GetNumericOperations<T>();
        for (int i = 0; i < tensor.Length; i++) tensor[i] = ops.FromDouble(Math.Sin(phase + 0.7548776662466927 * i));
        return tensor;
    }

    private static Tensor<double> Ring(int nodes, int reach)
    {
        var links = new Tensor<double>(new[] { nodes, nodes });
        for (int i = 0; i < nodes; i++) links[i, (i + reach) % nodes] = links[(i + reach) % nodes, i] = 1.0;
        return links;
    }

    private static T Compiled<T>(bool enabled, Func<T> run)
    {
        var before = TensorCodecOptions.Current;
        TensorCodecOptions.SetCurrent(new TensorCodecOptions { EnableCompilation = enabled });
        try
        {
            return run();
        }
        finally
        {
            TensorCodecOptions.SetCurrent(before);
        }
    }

    [Fact(Timeout = 120000)]
    public async Task GraphNetwork_TrainsOnTheGraphOfEachStep()
    {
        await Task.Yield();
        var architecture = new NeuralNetworkArchitecture<double>(InputType.OneDimensional,
            NeuralNetworkTaskType.MultiClassClassification, inputSize: 5, outputSize: 3);
        var start = new GraphSAGENetwork<double>(architecture).GetParameters();
        var graphs = new[] { Ring(6, 1), Ring(6, 2), Ring(6, 1), Ring(6, 3) };
        var contents = graphs.Select(g => g.ToArray()).ToArray();

        double[] Losses()
        {
            var network = new GraphSAGENetwork<double>(architecture);
            network.SetParameters(start);
            return graphs.Select((graph, step) =>
            {
                network.SetAdjacencyMatrix(graph);
                network.Train(Wave<double>(0.3 + step, 6, 5), Wave<double>(1.1 * step, 6, 3));
                return network.GetLastLoss();
            }).ToArray();
        }

        var expected = Compiled(false, Losses);
        var actual = Compiled(true, Losses);
        for (int step = 0; step < expected.Length; step++) Assert.Equal(expected[step], actual[step], 8);
        for (int g = 0; g < graphs.Length; g++) Assert.Equal(contents[g], graphs[g].ToArray());
    }

    [Fact(Timeout = 120000)]
    public async Task ReshapedInput_IsReadAgainOnEveryStep()
    {
        await Task.Yield();
        // The layer keeps the first features of wider rows by copying them on the host.
        List<double> Outputs()
        {
            var layer = new GRULayer<double>(4, returnSequences: false);
            var network = Network(5, 1, layer, new DenseLayer<double>(1, (IActivationFunction<double>)new IdentityActivation<double>()));
            var losses = new List<double>();
            for (int step = 0; step < 3; step++)
            {
                network.Train(Wave<double>(0.4 + step, 2, 5), Wave<double>(0.9 * step, 2, 1));
                losses.Add(network.GetLastLoss());
            }
            return losses;
        }

        var expected = Compiled(false, Outputs);
        var actual = Compiled(true, Outputs);
        for (int step = 0; step < expected.Count; step++) Assert.Equal(expected[step], actual[step], 8);
    }

    [Fact(Timeout = 120000)]
    public async Task RandomSlopeAndRandomRank_AreDrawnOnEveryCompiledStep()
    {
        await Task.Yield();
        var x = Wave<double>(0.2, 4, 6);
        var y = Wave<double>(1.4, 4, 2);
        ILayer<double>[][] cases =
        {
            new ILayer<double>[]
            {
                new DenseLayer<double>(8, (IActivationFunction<double>)new RReLUActivation<double>()),
                new DenseLayer<double>(2, (IActivationFunction<double>)new IdentityActivation<double>()),
            },
            new ILayer<double>[]
            {
                new DyLoRAAdapter<double>(
                    new DenseLayer<double>(8, (IActivationFunction<double>)new IdentityActivation<double>()),
                    4, new[] { 1, 2, 3, 4 }, alpha: 8.0, freezeBaseLayer: false),
                new DenseLayer<double>(2, (IActivationFunction<double>)new IdentityActivation<double>()),
            },
        };
        foreach (var layers in cases)
        {
            var network = Network(6, 2, layers);
            // The low-rank output factor starts at zero, so the rank matters only once it has been trained.
            for (int step = 0; step < 5; step++) network.Train(x, y);
            var weights = network.GetParameters();
            long before = CompiledTapeTrainingStep<double>.GetFusedStepCount();
            var losses = new HashSet<double>();
            for (int step = 0; step < 12; step++)
            {
                network.SetParameters(weights);
                network.Train(x, y);
                losses.Add(Math.Round(network.GetLastLoss(), 12));
            }
            Assert.True(CompiledTapeTrainingStep<double>.GetFusedStepCount() > before, "no compiled step ran");
            Assert.True(losses.Count > 1, "every compiled step used the same draw");
        }
    }

    // Trains a small network on batches that all differ: each step's loss.
    private static double[] LossesOnChangingBatches(Func<ILayer<double>> create, bool compiled, int steps, bool sameBatchAndWeights = false)
        => Compiled(compiled, () =>
        {
            var network = Network(6, 2, create(), new DenseLayer<double>(2, (IActivationFunction<double>)new IdentityActivation<double>()));
            var losses = new double[steps];
            // A low-rank output factor starts at zero: what depends on the adapter shows only once it has been trained.
            for (int step = 0; step < 3; step++) network.Train(Wave<double>(step, 4, 6), Wave<double>(2.0 * step, 4, 2));
            var weights = network.GetParameters();
            for (int step = 0; step < steps; step++)
            {
                int batch = sameBatchAndWeights ? 0 : step;
                if (sameBatchAndWeights) network.SetParameters(weights);
                network.Train(Wave<double>(0.2 + batch, 4, 6), Wave<double>(1.4 * batch, 4, 2));
                losses[step] = network.GetLastLoss();
            }
            return losses;
        });

    private static string? Disagreement(string name, Func<ILayer<double>> create)
    {
        try
        {
            var expected = LossesOnChangingBatches(create, compiled: false, steps: 4);
            var repeated = LossesOnChangingBatches(create, compiled: false, steps: 4);
            bool random = expected.Zip(repeated, (a, b) => Math.Abs(a - b) > 1e-9 * Math.Max(1.0, Math.Abs(a))).Any(differs => differs);
            if (random)
            {
                // Unseeded draws: the losses cannot be compared, but one batch on the same weights must not repeat one loss.
                var redrawn = LossesOnChangingBatches(create, compiled: true, steps: 10, sameBatchAndWeights: true);
                return redrawn.Select(loss => Math.Round(loss, 12)).Distinct().Count() > 1
                    ? null
                    : name + ": every compiled step used the same draw";
            }

            var actual = LossesOnChangingBatches(create, compiled: true, steps: 4);
            for (int step = 0; step < expected.Length; step++)
                if (!(Math.Abs(actual[step] - expected[step]) <= 1e-7 * Math.Max(1.0, Math.Abs(expected[step]))))
                    return $"{name}: step {step + 1} has loss {actual[step]:G9} with compilation, {expected[step]:G9} without";
            return null;
        }
        catch (Exception error) when (error is not OutOfMemoryException)
        {
            return $"{name}: {error.GetType().Name}: {error.Message}";
        }
    }

    // Calls each Set/Update/Configure/Enable method with simple arguments between steps. Methods that cannot be called so
    // go to untried.
    private static IEnumerable<string> MethodDisagreements(string name, Func<object> createOwner, Func<object, ILayer<double>> layerOf,
        ICollection<string> untried)
    {
        foreach (var method in StepSettingMethods.Of(createOwner().GetType()))
        {
            string label = name + "." + method.Name;
            if (StepSettingMethods.Arguments(method) is not { } arguments)
            {
                untried.Add(label + " (arguments)");
                continue;
            }

            double[] Losses()
            {
                object owner = createOwner();
                var network = Network(6, 2, layerOf(owner), new DenseLayer<double>(2, (IActivationFunction<double>)new IdentityActivation<double>()));
                return Enumerable.Range(0, 5).Select(step =>
                {
                    if (step == 3) method.Invoke(owner, arguments);
                    network.Train(Wave<double>(0.3 + step, 4, 6), Wave<double>(0.7 * step, 4, 2));
                    return network.GetLastLoss();
                }).ToArray();
            }

            double[] expected, repeated;
            try
            {
                expected = Compiled(false, Losses);
                repeated = Compiled(false, Losses);
            }
            catch (Exception refused) when (refused is not OutOfMemoryException)
            {
                untried.Add($"{label} ({(refused.InnerException ?? refused).GetType().Name} without compilation)");
                continue;
            }

            var actual = Compiled(true, Losses);
            for (int step = 0; step < expected.Length; step++)
            {
                double allowed = (1e-7 * Math.Max(1.0, Math.Abs(expected[step]))) + (10.0 * Math.Abs(expected[step] - repeated[step]));
                if (Math.Abs(actual[step] - expected[step]) <= allowed) continue;
                yield return $"{label}: step {step + 1} has loss {actual[step]:G9} with compilation, {expected[step]:G9} without";
                break;
            }
        }
    }

    // Kept as a trace line: the list of methods no test changes a value through.
    private static void ReportUntried(List<string> untried)
    {
        if (untried.Count > 0) System.Diagnostics.Trace.WriteLine("Methods not tried: " + string.Join(", ", untried));
    }

    private static object? Argument(ParameterInfo parameter) => parameter.Name switch
    {
        "rank" or "maxRank" or "weightRank" or "ttRank" or "defaultRank" or "expertRank" => 2,
        "activeRanks" => new[] { 1, 2 },
        "dropoutRate" => 0.5,
        "defaultTaskName" => "task",
        "numBasis" or "bankSizeA" or "bankSizeB" or "groupSize" => 4,
        "numberOfExperts" => 2,
        "quantizationBits" => 4,
        "originalContextLength" => 4,
        "extendedContextLength" => 8,
        "freezeBaseLayer" => false,
        _ when parameter.HasDefaultValue => parameter.DefaultValue,
        _ => throw new NotSupportedException($"Give a value for {parameter.Member.DeclaringType?.Name}({parameter.Name})."),
    };

    private static IEnumerable<Type> Concrete(Type definition)
        => definition.Assembly.GetTypes()
            .Where(type => type.IsPublic && !type.IsAbstract && type.IsGenericTypeDefinition && type.GetGenericArguments().Length == 1)
            .Where(type => type.Namespace == definition.Namespace)
            .OrderBy(type => type.Name, StringComparer.Ordinal)
            .Select(type => type.MakeGenericType(typeof(double)));

    [Fact(Timeout = 600000)]
    public async Task EveryAdapter_TrainsTheSameWithAndWithoutCompilation()
    {
        await Task.Yield();
        var failures = new List<string>();
        var untried = new List<string>();
        int covered = 0;
        foreach (var type in Concrete(typeof(StandardLoRAAdapter<>)).Where(type => typeof(ILayer<double>).IsAssignableFrom(type)))
        {
            var constructor = type.GetConstructors().First(c => c.GetParameters()[0].ParameterType == typeof(ILayer<double>));
            ILayer<double> Create()
            {
                ILayer<double> inner = new DenseLayer<double>(8, (IActivationFunction<double>)new IdentityActivation<double>());
                var arguments = constructor.GetParameters().Select((p, i) => i == 0 ? inner : Argument(p)).ToArray();
                return (ILayer<double>)constructor.Invoke(arguments);
            }
            covered++;
            if (Disagreement(type.Name, Create) is { } failure) failures.Add(failure);
            else failures.AddRange(MethodDisagreements(type.Name, Create, owner => (ILayer<double>)owner, untried));
        }

        ReportUntried(untried);
        Assert.True(covered >= 30, $"only {covered} adapters were found");
        Assert.True(failures.Count == 0, string.Join(Environment.NewLine, failures));
    }

    [Fact(Timeout = 600000)]
    public async Task EveryActivation_TrainsTheSameWithAndWithoutCompilation()
    {
        await Task.Yield();
        var failures = new List<string>();
        var untried = new List<string>();
        int covered = 0;
        foreach (var type in Concrete(typeof(ReLUActivation<>)).Where(type => typeof(IActivationFunction<double>).IsAssignableFrom(type)))
        {
            var constructor = type.GetConstructors().OrderBy(c => c.GetParameters().Length).First();
            var arguments = constructor.GetParameters().Select(p => p.Name switch
            {
                "numClasses" => 8,
                "numPieces" => 2,
                _ => p.HasDefaultValue ? p.DefaultValue : throw new NotSupportedException($"Give a value for {type.Name}({p.Name})."),
            }).ToArray();
            ILayer<double> Create() => new DenseLayer<double>(8, (IActivationFunction<double>)constructor.Invoke(arguments));
            covered++;
            if (Disagreement(type.Name, Create) is { } failure) failures.Add(failure);
            else failures.AddRange(MethodDisagreements(type.Name, () => constructor.Invoke(arguments),
                owner => new DenseLayer<double>(8, (IActivationFunction<double>)owner), untried));
        }

        ReportUntried(untried);
        Assert.True(covered >= 30, $"only {covered} activations were found");
        Assert.True(failures.Count == 0, string.Join(Environment.NewLine, failures));
    }

    [Fact(Timeout = 120000)]
    public async Task ChangedSetting_IsUsedFromTheNextStepOn()
    {
        await Task.Yield();
        double[] Losses()
        {
            var attention = new MultiHeadAttentionLayer<double>(2, 4);
            var network = Network(8, 1, attention, new DenseLayer<double>(1, (IActivationFunction<double>)new IdentityActivation<double>()));
            return Enumerable.Range(0, 6).Select(step =>
            {
                attention.UseCausalMask = step is 2 or 3;
                network.Train(Wave<double>(0.3 + step, 2, 4, 8), Wave<double>(0.7 * step, 2, 4, 1));
                return network.GetLastLoss();
            }).ToArray();
        }

        var expected = Compiled(false, Losses);
        var actual = Compiled(true, Losses);
        for (int step = 0; step < expected.Length; step++) Assert.Equal(expected[step], actual[step], 8);
    }

    [Fact(Timeout = 120000)]
    public async Task ValueChangedByAMethod_IsUsedFromTheNextStepOn()
    {
        await Task.Yield();
        double[] Losses()
        {
            var activation = new PReLUActivation<double>(0.01);
            var network = Network(6, 2, new DenseLayer<double>(8, (IActivationFunction<double>)activation),
                new DenseLayer<double>(2, (IActivationFunction<double>)new IdentityActivation<double>()));
            return Enumerable.Range(0, 5).Select(step =>
            {
                if (step == 3) activation.UpdateAlpha(0.5);
                network.Train(Wave<double>(0.3 + step, 4, 6), Wave<double>(0.7 * step, 4, 2));
                return network.GetLastLoss();
            }).ToArray();
        }

        var expected = Compiled(false, Losses);
        var actual = Compiled(true, Losses);
        for (int step = 0; step < expected.Length; step++) Assert.Equal(expected[step], actual[step], 8);
    }

    // The methods every network and every layer inherits that change what the next training step computes.
    private static readonly Dictionary<string, Action<FeedForwardNeuralNetwork<double>, DropoutLayer<double>>> InheritedChanges = new()
    {
        ["Network.SetParameters(Vector)"] = (network, _) => network.SetParameters(Scaled(network.GetParameters(), 0.5)),
        ["Network.UpdateParameters(Vector)"] = (network, _) => network.UpdateParameters(Scaled(network.GetParameters(), 0.5)),
        ["Network.SetParameterChunks(IEnumerable)"] = (network, _) => network.SetParameterChunks(
            network.GetParameterChunks().Select(chunk => AiDotNet.Tensors.Engines.AiDotNetEngine.Current.TensorMultiplyScalar(chunk, 0.5)).ToList()),
        ["Network.ApplyGradients(Vector, T)"] = (network, _) => network.ApplyGradients(network.GetParameters(), 0.5),
        ["Network.EnableGradientCheckpointing(Int32)"] = (network, _) => network.EnableGradientCheckpointing(1),
        ["Network.DisableGradientCheckpointing()"] = (network, _) => network.DisableGradientCheckpointing(),
        ["Network.EnableMemoryManagement(TrainingMemoryConfig)"] = (network, _) => network.EnableMemoryManagement(),
        ["Network.DisableMemoryManagement()"] = (network, _) => network.DisableMemoryManagement(),
        ["Network.EnableInferenceAcceleration(Boolean)"] = (network, _) => network.EnableInferenceAcceleration(),
        ["Network.SetActiveFeatureIndices(IEnumerable)"] = (network, _) => network.SetActiveFeatureIndices(new[] { 0, 2 }),
        ["Network.SetCreditRule(ICreditRule, Nullable)"] = (network, _) => network.SetCreditRule(null, 5),
        ["Network.SetTrainingMode(Boolean)"] = (network, _) => network.SetTrainingMode(false),
        ["Network.ResetState()"] = (network, _) => network.ResetState(),
        ["Layer.SetTrainingMode(Boolean)"] = (_, dropout) => dropout.SetTrainingMode(false),
        ["Layer.SetDeterministicForward(Boolean)"] = (_, dropout) => dropout.SetDeterministicForward(true),
        ["Layer.SetParameters(Vector)"] = (network, _) => network.Layers[0].SetParameters(Scaled(network.Layers[0].GetParameters(), 0.5)),
        ["Layer.UpdateParameters(Vector)"] = (network, _) => First(network).UpdateParameters(Scaled(First(network).GetParameters(), 0.5)),
        ["Layer.SetTrainableParameters(IReadOnlyList)"] = (network, _) => First(network).SetTrainableParameters(
            First(network).GetTrainableParameters().Select(p => AiDotNet.Tensors.Engines.AiDotNetEngine.Current.TensorMultiplyScalar(p, 0.5)).ToList()),
        ["Layer.SetParameter(String, Tensor)"] = (network, _) => Assert.True(First(network).SetParameter("weight",
            AiDotNet.Tensors.Engines.AiDotNetEngine.Current.TensorMultiplyScalar(First(network).GetTrainableParameters()[0], 0.5))),
        ["Layer.ClearGradients()"] = (network, _) => First(network).ClearGradients(),
        ["Layer.ResetState()"] = (_, dropout) => dropout.ResetState(),
    };

    // The remaining ones, by name, each with the reason it is not called above.
    private static readonly Dictionary<string, string> InheritedNotCalled = new()
    {
        ["Network.SetLossFunction(ILossFunction)"] = "refused once training has begun",
        ["Network.EnableDeterministicMode()"] = "static: changes the whole process",
        ["Network.UpdateParametersGpu(T, T, T)"] = "needs a GPU",
        ["Network.UpdateParametersGpu(IGpuOptimizerConfig)"] = "needs a GPU",
        ["Network.UpdateParametersGpuDeferred"] = "needs a GPU",
        ["Network.ConfigureWeightStreaming(WeightStreamingConfig)"] = "set up before the first step",
        ["Network.EnableMethod(InterpretationMethod[])"] = "explanations only",
        ["Network.ConfigureFairness(Vector, FairnessMetric[])"] = "evaluation only",
        ["Layer.UpdateParametersGpu(IGpuOptimizerConfig)"] = "needs a GPU",
        ["Layer.UpdateParameters(T)"] = "does nothing in the base class; layers that override it take an optimizer step of their own",
    };

    private static LayerBase<double> First(FeedForwardNeuralNetwork<double> network) => (LayerBase<double>)network.Layers[0];

    private static Vector<double> Scaled(Vector<double> values, double factor) => new(values.Select(value => value * factor).ToArray());

    private static string Signature(string owner, MethodInfo method)
        => $"{owner}.{method.Name}({string.Join(", ", method.GetParameters().Select(p => TypeName(p.ParameterType)))})";

    private static string TypeName(Type type)
        => type.IsGenericParameter ? type.Name : type.Name.Split('`')[0] + (type.IsArray && !type.Name.EndsWith("[]", StringComparison.Ordinal) ? "[]" : "");

    [Fact]
    public void EveryInheritedMethodThatChangesAValue_IsCalledOrListed()
    {
        var prefixes = new[] { "Set", "Update", "Configure", "Enable", "Disable", "Reset", "Clear", "Apply" };
        var bases = new (string Owner, Type Type)[]
        {
            ("Network", typeof(NeuralNetworkBase<>)), ("Layer", typeof(LayerBase<>)), ("Activation", typeof(ActivationFunctionBase<>)),
        };
        var unseen = bases.SelectMany(b => b.Type
                .GetMethods(BindingFlags.Instance | BindingFlags.Static | BindingFlags.Public | BindingFlags.DeclaredOnly)
                .Where(method => !method.IsSpecialName && prefixes.Any(prefix => method.Name.StartsWith(prefix, StringComparison.Ordinal)))
                .Select(method => (Full: Signature(b.Owner, method), Short: b.Owner + "." + method.Name)))
            .Where(method => !InheritedChanges.ContainsKey(method.Full)
                && !InheritedNotCalled.ContainsKey(method.Full) && !InheritedNotCalled.ContainsKey(method.Short))
            .Select(method => method.Full)
            .ToList();
        Assert.True(unseen.Count == 0, "Neither called nor listed with a reason: " + string.Join("; ", unseen));
    }

    [Fact(Timeout = 600000)]
    public async Task InheritedMethods_ReachTheNextCompiledStep()
    {
        await Task.Yield();
        var failures = new List<string>();
        foreach (var change in InheritedChanges)
        {
            double[] Losses()
            {
                var dropout = new DropoutLayer<double>(0.5) { RandomSeed = 7 };
                var network = Network(6, 2, new DenseLayer<double>(8, (IActivationFunction<double>)new TanhActivation<double>()), dropout,
                    new DenseLayer<double>(2, (IActivationFunction<double>)new IdentityActivation<double>()));
                return Enumerable.Range(0, 5).Select(step =>
                {
                    if (step == 3) change.Value(network, dropout);
                    network.Train(Wave<double>(0.3 + step, 4, 6), Wave<double>(0.7 * step, 4, 2));
                    return network.GetLastLoss();
                }).ToArray();
            }

            try
            {
                var expected = Compiled(false, Losses);
                var actual = Compiled(true, Losses);
                for (int step = 0; step < expected.Length; step++)
                {
                    if (Math.Abs(actual[step] - expected[step]) <= 1e-7 * Math.Max(1.0, Math.Abs(expected[step]))) continue;
                    failures.Add($"{change.Key}: step {step + 1} has loss {actual[step]:G9} with compilation, {expected[step]:G9} without");
                    break;
                }
            }
            catch (Exception error) when (error is not OutOfMemoryException)
            {
                failures.Add($"{change.Key}: {error.GetType().Name}: {error.Message}");
            }
        }

        Assert.True(failures.Count == 0, string.Join(Environment.NewLine, failures));
    }

    [Fact(Timeout = 120000)]
    public async Task LearningRateThatChangesEveryStep_CompilesOnce()
    {
        await Task.Yield();
        var network = Network(4, 1, new DenseLayer<double>(1, (IActivationFunction<double>)new IdentityActivation<double>()));
        var optimizer = new AiDotNet.Optimizers.AdamOptimizer<double, Tensor<double>, Tensor<double>>(network,
            new AiDotNet.Models.Options.AdamOptimizerOptions<double, Tensor<double>, Tensor<double>>
            {
                InitialLearningRate = 0.01,
                LearningRateScheduler = new AiDotNet.LearningRateSchedulers.LambdaLRScheduler(0.01, step => 1.0 / (1.0 + step)),
                SchedulerStepMode = AiDotNet.LearningRateSchedulers.SchedulerStepMode.StepPerBatch,
            });
        network.SetBaseTrainOptimizer(optimizer);
        var rates = new HashSet<double>();
        int before = CompiledTapeTrainingStep<double>.TraceCount;
        for (int step = 0; step < 12; step++)
        {
            network.Train(Wave<double>(step, 3, 4), Wave<double>(2.0 * step, 3, 1));
            rates.Add(optimizer.GetCurrentLearningRate());
        }

        Assert.True(rates.Count >= 11, $"the learning rate took only {rates.Count} values");
        Assert.True(CompiledTapeTrainingStep<double>.GetFusedStepCount() > 0, "no compiled step ran");
        Assert.InRange(CompiledTapeTrainingStep<double>.TraceCount - before, 1, 2);
    }

    [Fact(Timeout = 120000)]
    public async Task PlansOfEarlierSettings_AreFreed()
    {
        await Task.Yield();
        var activation = new PReLUActivation<double>(0.01);
        var network = Network(6, 2, new DenseLayer<double>(8, (IActivationFunction<double>)activation),
            new DenseLayer<double>(2, (IActivationFunction<double>)new IdentityActivation<double>()));
        var plans = PlansOfChangingSettings(network, activation, changes: 12);

        for (int i = 0; i < 3; i++)
        {
            GC.Collect();
            GC.WaitForPendingFinalizers();
        }

        Assert.True(plans.Count >= 12, $"only {plans.Count} plans were made");
        Assert.InRange(plans.Count(plan => plan.IsAlive), 0, 2);
        GC.KeepAlive(network);
    }

    [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.NoInlining)]
    private static List<WeakReference> PlansOfChangingSettings(
        FeedForwardNeuralNetwork<double> network, PReLUActivation<double> activation, int changes)
    {
        var plans = new List<WeakReference>();
        for (int change = 0; change < changes; change++)
        {
            activation.UpdateAlpha(0.02 * (change + 1));
            network.Train(Wave<double>(change, 4, 6), Wave<double>(2.0 * change, 4, 2));
            foreach (object plan in CompiledTapeTrainingStep<double>.ConfiguredPlansOf(network))
                if (!plans.Any(known => ReferenceEquals(known.Target, plan))) plans.Add(new WeakReference(plan));
        }
        return plans;
    }

    [Fact(Timeout = 120000)]
    public async Task NonFiniteGradients_AreWarnedAboutOnce()
    {
        await Task.Yield();
        var listener = new WarningListener();
        System.Diagnostics.Trace.Listeners.Add(listener);
        try
        {
            foreach (bool compiled in new[] { true, false })
            {
                listener.Messages.Clear();
                Compiled(compiled, () =>
                {
                    var network = Network(4, 1, new DenseLayer<double>(1, (IActivationFunction<double>)new IdentityActivation<double>()));
                    var x = Wave<double>(0.3, 3, 4);
                    var bad = Wave<double>(1.7, 3, 1);
                    bad[1] = double.NaN;
                    network.Train(x, Wave<double>(1.7, 3, 1));
                    for (int step = 0; step < 3; step++) network.Train(x, bad);
                    return 0;
                });
                var warning = Assert.Single(listener.Messages, message => message.Contains("NaN or infinite values"));
                Assert.Contains("training step 2.", warning);
            }
        }
        finally
        {
            System.Diagnostics.Trace.Listeners.Remove(listener);
        }
    }

    private sealed class WarningListener : System.Diagnostics.TraceListener
    {
        private readonly int _thread = Environment.CurrentManagedThreadId;

        public List<string> Messages { get; } = new();

        public override void Write(string? message)
        {
        }

        public override void WriteLine(string? message)
        {
            // Tests run in parallel and share the listeners: only this test's own thread counts.
            if (message is not null && Environment.CurrentManagedThreadId == _thread) Messages.Add(message);
        }
    }

    [Fact(Timeout = 120000)]
    public async Task NonFiniteGradients_AreReportedForACompiledStep_Double()
    {
        await Task.Yield();
        ReportsNonFiniteGradients<double>();
    }

    [Fact(Timeout = 120000)]
    public async Task NonFiniteGradients_AreReportedForACompiledStep_Float()
    {
        await Task.Yield();
        ReportsNonFiniteGradients<float>();
    }

    private static void ReportsNonFiniteGradients<T>()
    {
        var ops = AiDotNet.Tensors.Helpers.MathHelper.GetNumericOperations<T>();
        var network = new FeedForwardNeuralNetwork<T>(new NeuralNetworkArchitecture<T>(InputType.OneDimensional,
            NeuralNetworkTaskType.Regression, inputSize: 4, outputSize: 2));
        var x = Wave<T>(0.3, 3, 4);
        var y = Wave<T>(1.7, 3, 2);
        network.Train(x, y);
        network.Train(x, y);
        Assert.True(CompiledTapeTrainingStep<T>.GetFusedStepCount() > 0, "no compiled step ran");
        Assert.False(network.LastStepHadNonFiniteGradients);

        var weights = network.GetParameters().ToArray();
        var bad = Wave<T>(1.7, 3, 2);
        bad[1] = ops.FromDouble(double.NaN);
        network.Train(x, bad);
        Assert.True(network.LastStepHadNonFiniteGradients);
        Assert.Equal(weights, network.GetParameters().ToArray());

        network.Train(x, y);
        Assert.False(network.LastStepHadNonFiniteGradients);
    }

    [Fact(Timeout = 120000)]
    public async Task CompiledStep_ReportsTheGradientNormBeforeClipping()
    {
        await Task.Yield();
        var network = new FeedForwardNeuralNetwork<double>(new NeuralNetworkArchitecture<double>(InputType.OneDimensional,
            NeuralNetworkTaskType.Regression, inputSize: 4, outputSize: 2));
        var x = Wave<double>(0.3, 3, 4);
        var y = Wave<double>(1.7, 3, 2);
        for (int i = 0; i < y.Length; i++) y[i] *= 1000.0; // far above any clip threshold
        network.Train(x, y);

        network.SetTrainingMode(true);
        double expected = Math.Sqrt(network.ComputeGradients(x, y).ToArray().Sum(g => g * g));
        long seen = 0;
        CompiledTapeTrainingStep<double>.TryReadPlanGradientNorm(network, ref seen, allowDeviceRead: true);
        network.Train(x, y);
        double? actual = CompiledTapeTrainingStep<double>.TryReadPlanGradientNorm(network, ref seen, allowDeviceRead: true);

        Assert.NotNull(actual);
        Assert.InRange(actual.GetValueOrDefault() / expected, 1.0 - 1e-6, 1.0 + 1e-6);
    }

    private static FeedForwardNeuralNetwork<double> Network(int inputs, int outputs, params ILayer<double>[] layers)
        => new(new NeuralNetworkArchitecture<double>(InputType.OneDimensional, NeuralNetworkTaskType.Regression,
            inputSize: inputs, outputSize: outputs, layers: layers.ToList()) { RandomSeed = 7 });
}
