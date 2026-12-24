using System;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;
using System.Runtime.ExceptionServices;
using System.Threading;
using AiDotNet.ActivationFunctions;
using AiDotNet.Enums;
using AiDotNet.FitnessCalculators;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.Models.Options;
using AiDotNet.Models.Results;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Engines.Optimization;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.Facade;

/// <summary>
/// A build's compilation settings belong to the build and to the model it built, not to whichever thread ran it:
/// BuildAsync leaves the calling thread's settings as it found them, and the built model runs with its own settings on
/// any thread. (Before, an Eager build left compilation off on its thread for good, so a later, unrelated model that ran
/// on that thread - a pooled thread in another test, say - silently ran eager; and the Eager model compiled when it ran
/// on a thread the build never touched.)
/// </summary>
public class BuilderCompilationScopeTests
{
    private static AdamOptimizer<float, Tensor<float>, Tensor<float>> Optimizer() =>
        new(null, new AdamOptimizerOptions<float, Tensor<float>, Tensor<float>>
        {
            InitialLearningRate = 0.01,
            MaxIterations = 2,
            UseAdaptiveLearningRate = false,
            UseEarlyStopping = false,
            Tolerance = 0.0,
            EnableGradientClipping = false,
            FitnessCalculator = new MeanSquaredErrorFitnessCalculator<float, Tensor<float>, Tensor<float>>(),
        });

    // compileProbe records, on every forward, whether the running thread had compilation on.
    private static FeedForwardNeuralNetwork<float> Model(List<bool>? compileProbe = null)
    {
        var layers = new List<ILayer<float>>
        {
            new InputLayer<float>(4),
            new DenseLayer<float>(8, activationFunction: new ReLUActivation<float>()),
            new DenseLayer<float>(1, activationFunction: new IdentityActivation<float>()),
        };
        if (compileProbe is not null)
        {
            layers.Add(new LambdaLayer<float>(new[] { 1 }, new[] { 1 }, x =>
            {
                lock (compileProbe) compileProbe.Add(TensorCodecOptions.Current.EnableCompilation);
                return x;
            }, backwardFunction: null, activationFunction: (IActivationFunction<float>)new IdentityActivation<float>()));
        }
        var arch = new NeuralNetworkArchitecture<float>(
            inputType: InputType.OneDimensional, taskType: NeuralNetworkTaskType.Regression,
            inputSize: 4, outputSize: 1, layers: layers);
        return new FeedForwardNeuralNetwork<float>(arch, optimizer: Optimizer(), lossFunction: new MeanSquaredErrorLoss<float>(),
            options: new FeedForwardNeuralNetworkOptions { Seed = 17 });
    }

    private static (Tensor<float> X, Tensor<float> Y) Data(int rows, int seed)
    {
        var rng = new Random(seed);
        var x = new Tensor<float>(new[] { rows, 4 });
        var y = new Tensor<float>(new[] { rows, 1 });
        for (int i = 0; i < rows; i++)
        {
            double sum = 0;
            for (int j = 0; j < 4; j++)
            {
                double v = rng.NextDouble() * 2 - 1;
                x[i, j] = (float)v;
                sum += (j + 1) * v;
            }
            y[i, 0] = (float)Math.Sin(sum);
        }
        return (x, y);
    }

    // A fresh thread: no settings left on it by another test, and no synchronization context.
    private static void OnFreshThread(Action body)
    {
        Exception? failure = null;
        var thread = new Thread(() =>
        {
            try { body(); }
            catch (Exception e) { failure = e; }
        });
        thread.Start();
        thread.Join();
        if (failure is not null) ExceptionDispatchInfo.Capture(failure).Throw();
    }

    private static AiModelResult<float, Tensor<float>, Tensor<float>> BuildEager(FeedForwardNeuralNetwork<float> model)
    {
        var (x, y) = Data(16, seed: 5);
        return new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(model)
            .ConfigureOptimizer(Optimizer())
            .ConfigureCompilation(CompilationOptions.Eager)
            .BuildAsync(x, y)
            .GetAwaiter().GetResult();
    }

    [Fact]
    public void CompilingBuild_ReportsNoEagerStep()
    {
        OnFreshThread(() =>
        {
            var (x, y) = Data(16, seed: 5);
            var result = new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
                .ConfigureModel(Model())
                .ConfigureOptimizer(Optimizer())
                .BuildAsync(x, y)
                .GetAwaiter().GetResult();

            Assert.Null(result.EagerTrainingReason);
            Assert.Equal(0, result.EagerTrainingStepCount);
        });
    }

    [Fact]
    public void EagerBuild_ReportsItsEagerStepsAsTheCallersChoice()
    {
        OnFreshThread(() =>
        {
            var result = BuildEager(Model());

            Assert.True(result.EagerTrainingStepCount > 0, "the Eager build reported no eager step");
            Assert.Equal("eager training was chosen: compilation is turned off", result.EagerTrainingReason);
        });
    }

    [Fact]
    public void EagerBuild_LeavesTheThreadCompiling_ForALaterModel()
    {
        OnFreshThread(() =>
        {
            Assert.True(TensorCodecOptions.Current.EnableCompilation, "a fresh thread starts with compilation on");
            BuildEager(Model());

            Assert.True(TensorCodecOptions.Current.EnableCompilation,
                "an Eager BuildAsync left compilation off on the thread that called it");

            // A model the builder never saw, trained on the same thread, compiles its accumulated micro-batches.
            var later = Model();
            later.TrainWithTapeAccumulated(new List<(Tensor<float> Input, Tensor<float> Target)> { Data(3, seed: 7), Data(2, seed: 8) });
            Assert.True(later.CompiledAccumulationMicroBatches > 0,
                $"a later compile-enabled model on the build's thread ran eager ({later.LastCompiledAccumulationMiss})");
        });
    }

    [Fact]
    public void EagerBuiltModel_RunsEager_OnAnotherThread()
    {
        var probe = new List<bool>();
        var model = Model(probe);
        AiModelResult<float, Tensor<float>, Tensor<float>>? result = null;
        OnFreshThread(() => result = BuildEager(model));
        var built = result ?? throw new InvalidOperationException("the build returned no result");
        var (x, _) = Data(4, seed: 9);

        OnFreshThread(() =>
        {
            lock (probe) probe.Clear();
            _ = model.Predict(x);
            _ = model.Predict(x);
            Assert.True(probe.Count > 0, "the probe layer did not run");
            Assert.True(probe.All(on => !on), $"the Eager-built model ran with compilation on ({probe.Count(on => on)} of {probe.Count} forwards)");
            Assert.True(TensorCodecOptions.Current.EnableCompilation, "model.Predict left its settings on the calling thread");
        });

        OnFreshThread(() =>
        {
            lock (probe) probe.Clear();
            _ = built.Predict(x);
            Assert.True(probe.Count > 0, "the probe layer did not run");
            Assert.True(probe.All(on => !on), "the Eager-built result predicted with compilation on");
            Assert.True(TensorCodecOptions.Current.EnableCompilation, "result.Predict left its settings on the calling thread");
        });
    }

    /// <summary>
    /// A network applies its own settings in the shared predict funnel (<c>NeuralNetworkBase.Predict</c>), so a model
    /// family that overrides <c>Predict(Tensor)</c> must still reach it. These are the library's overrides:
    /// FinancialModelBase, SegmentationModelBase and VocoderBase call <c>base.Predict</c>; ClipNeuralNetwork (an ONNX
    /// encoder that bypasses the funnel) pushes the model's settings itself. A new override must do one or the other
    /// before it joins the list.
    /// </summary>
    [Fact]
    public void NetworkPredictOverrides_AreTheKnownOnesThatCallTheBase()
    {
        var expected = new[] { "ClipNeuralNetwork`1", "FinancialModelBase`1", "SegmentationModelBase`1", "VocoderBase`1" };
        var networkBase = typeof(NeuralNetworkBase<>);
        static bool DerivesFrom(Type t, Type genericBase)
        {
            for (var b = t.BaseType; b is not null; b = b.BaseType)
                if (b.IsGenericType && b.GetGenericTypeDefinition() == genericBase) return true;
            return false;
        }

        Type[] types;
        try { types = networkBase.Assembly.GetTypes(); }
        catch (ReflectionTypeLoadException e) { types = e.Types.Where(t => t is not null).Select(t => t ?? typeof(object)).ToArray(); }
        var overriders = types
            .Where(t => t.IsClass && DerivesFrom(t, networkBase))
            .Where(t => t.GetMethods(BindingFlags.Instance | BindingFlags.Public | BindingFlags.DeclaredOnly)
                .Any(m => m.Name == "Predict" && m.GetParameters().Length == 1
                    && m.GetBaseDefinition().DeclaringType is { IsGenericType: true } d && d.GetGenericTypeDefinition() == networkBase))
            .Select(t => t.Name)
            .OrderBy(n => n, StringComparer.Ordinal)
            .ToArray();
        Assert.Equal(expected, overriders);
    }
}
