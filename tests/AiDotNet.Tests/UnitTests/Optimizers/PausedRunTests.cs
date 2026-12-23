using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.ActivationFunctions;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LearningRateSchedulers;
using AiDotNet.Models;
using AiDotNet.Models.Inputs;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Engines.Optimization;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Optimizers;

/// <summary>
/// Training nine epochs in stages of three gives the same weights as training nine in one go, for every gradient-based
/// optimizer in the library.
/// </summary>
[Collection("FusedOptimizerGlobalState")]
public class PausedRunTests
{
    private const int Epochs = 9;
    private const int Rows = 24;

    public static IEnumerable<object[]> Optimizers() =>
        typeof(AdamOptimizer<,,>).Assembly.GetTypes()
            .Where(type => type is { IsAbstract: false, IsPublic: true, IsGenericTypeDefinition: true, Namespace: "AiDotNet.Optimizers" }
                && type.BaseType is { IsGenericType: true } parent
                && parent.GetGenericTypeDefinition() == typeof(GradientBasedOptimizerBase<,,>))
            .OrderBy(type => type.Name, StringComparer.Ordinal)
            .Select(type => new object[] { type.Name });

    [Fact]
    public void TheListHoldsTheLibrarysOptimizers() => Assert.True(Optimizers().Count() >= 30);

    [Theory(Timeout = 300000)]
    [MemberData(nameof(Optimizers))]
    public async Task Stages_EqualOneRun_InDouble(string optimizer)
    {
        await Task.Yield();
        StagesEqualOneRun<double>(optimizer, tolerance: 1e-12);
    }

    /// <summary>In compiled training the moments live in the compiled plan.</summary>
    [Theory(Timeout = 300000)]
    [MemberData(nameof(Optimizers))]
    public async Task Stages_EqualOneRun_InFloat_CompiledAndEager(string optimizer)
    {
        await Task.Yield();
        var previous = TensorCodecOptions.Current;
        try
        {
            foreach (bool compiled in new[] { true, false })
            {
                TensorCodecOptions.SetCurrent(new TensorCodecOptions { EnableCompilation = compiled });
                StagesEqualOneRun<float>(optimizer, tolerance: 1e-6);
            }
        }
        finally
        {
            TensorCodecOptions.SetCurrent(previous);
        }
    }

    [Theory(Timeout = 300000)]
    [InlineData("MomentumOptimizer`3")]
    [InlineData("AdamOptimizer`3")]
    [InlineData("AdamWOptimizer`3")]
    [InlineData("StochasticGradientDescentOptimizer`3")]
    public async Task Stages_EqualOneRun_WithALearningRateSchedule(string optimizer)
    {
        await Task.Yield();
        StagesEqualOneRun<double>(optimizer, tolerance: 1e-12, options =>
        {
            Set(options, "LearningRateScheduler", new StepLRScheduler(0.02, stepSize: 2, gamma: 0.5));
            Set(options, "SchedulerStepMode", SchedulerStepMode.StepPerEpoch);
        });
    }

    /// <summary>A paused run that is written to a file and read into new objects goes on exactly like the one in memory.</summary>
    [Theory(Timeout = 300000)]
    [MemberData(nameof(Optimizers))]
    public async Task ASavedRun_GoesOnBitForBit_InDouble(string optimizer)
    {
        await Task.Yield();
        ASavedRunEqualsOneRun<double>(optimizer, Network<double>());
    }

    [Theory(Timeout = 300000)]
    [MemberData(nameof(Optimizers))]
    public async Task ASavedRun_GoesOnBitForBit_InFloat_CompiledAndEager(string optimizer)
    {
        await Task.Yield();
        var previous = TensorCodecOptions.Current;
        try
        {
            foreach (bool compiled in new[] { true, false })
            {
                TensorCodecOptions.SetCurrent(new TensorCodecOptions { EnableCompilation = compiled });
                ASavedRunEqualsOneRun<float>(optimizer, Network<float>());
            }
        }
        finally
        {
            TensorCodecOptions.SetCurrent(previous);
        }
    }

    /// <summary>Dropout draws random masks and batch normalization keeps running statistics.</summary>
    [Theory(Timeout = 300000)]
    [InlineData("AdamOptimizer`3")]
    [InlineData("MomentumOptimizer`3")]
    public async Task ASavedRun_KeepsDropoutBatchStatisticsAndSchedule(string optimizer)
    {
        await Task.Yield();
        var network = new FeedForwardNeuralNetwork<double>(new NeuralNetworkArchitecture<double>(
            InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: 2, outputSize: 1,
            layers: new List<ILayer<double>>
            {
                new InputLayer<double>(2),
                new DenseLayer<double>(8, activationFunction: new TanhActivation<double>()),
                new BatchNormalizationLayer<double>(),
                new DropoutLayer<double>(0.3),
                new DenseLayer<double>(1, activationFunction: new IdentityActivation<double>()),
            }) { RandomSeed = 11 });
        network.Predict(Data<double>().XTrain);
        ASavedRunEqualsOneRun(optimizer, network, options =>
        {
            Set(options, "LearningRateScheduler", new StepLRScheduler(0.02, stepSize: 2, gamma: 0.5));
            Set(options, "SchedulerStepMode", SchedulerStepMode.StepPerEpoch);
        });
    }

    /// <summary>A schedule that changes the rate at every batch, in compiled and in eager training.</summary>
    [Theory(Timeout = 300000)]
    [InlineData(true)]
    [InlineData(false)]
    public async Task ASavedRun_KeepsAScheduleThatStepsPerBatch(bool compiled)
    {
        await Task.Yield();
        var previous = TensorCodecOptions.Current;
        try
        {
            TensorCodecOptions.SetCurrent(new TensorCodecOptions { EnableCompilation = compiled });
            ASavedRunEqualsOneRun("AdamOptimizer`3", Network<float>(), options =>
            {
                Set(options, "LearningRateScheduler", new StepLRScheduler(0.02, stepSize: 4, gamma: 0.8));
                Set(options, "SchedulerStepMode", SchedulerStepMode.StepPerBatch);
            });
        }
        finally
        {
            TensorCodecOptions.SetCurrent(previous);
        }
    }

    /// <summary>Layers that keep a random generator in a field of their own.</summary>
    [Fact]
    public void TheRandomStreamsOfALayer_AreRestored()
    {
        var layer = new GraphAttentionLayer<double>(4, 4) { RandomSeed = 3 };
        var other = new GraphAttentionLayer<double>(4, 4) { RandomSeed = 8 };
        var field = typeof(GraphAttentionLayer<double>).GetField(
            "_random", System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic)
            ?? throw new InvalidOperationException("The layer keeps its generator in another field.");
        Random Of(GraphAttentionLayer<double> owner) => Assert.IsAssignableFrom<Random>(field.GetValue(owner));
        for (int i = 0; i < 5; i++) Of(layer).Next();

        using var stream = new MemoryStream();
        using var writer = new BinaryWriter(stream);
        layer.SaveRandomStreams(writer);
        writer.Flush();
        stream.Position = 0;
        other.LoadRandomStreams(new BinaryReader(stream));

        Assert.Equal(3, other.RandomSeed);
        Assert.Equal(
            Enumerable.Range(0, 8).Select(_ => Of(layer).Next()).ToArray(),
            Enumerable.Range(0, 8).Select(_ => Of(other).Next()).ToArray());
    }

    private static void ASavedRunEqualsOneRun<T>(
        string name, FeedForwardNeuralNetwork<T> start, Action<object>? configure = null)
    {
        var data = Data<T>();
        var whole = start.DeepCopy();
        Create<T>(name, whole, configure).Optimize(data);

        var model = start.DeepCopy();
        var optimizer = Create<T>(name, model, configure);
        for (int epochs = 3; epochs < Epochs; epochs += 3)
        {
            optimizer.PauseAfterEpochs = epochs;
            optimizer.Optimize(data);
            Assert.True(optimizer.IsPaused, $"{name} ended before epoch {epochs}.");

            using var file = new MemoryStream();
            using var writer = new BinaryWriter(file);
            void Save(BinaryWriter to, IFullModel<T, Tensor<T>, Tensor<T>> saved)
            {
                byte[] content = saved.Serialize();
                to.Write(content.Length);
                to.Write(content);
                TrainingState<T>.Save(to, saved, optimizer);
            }

            Save(writer, model);
            optimizer.SaveRun(writer, Save);
            writer.Flush();
            file.Position = 0;

            using var reader = new BinaryReader(file);
            void Load(BinaryReader from, IFullModel<T, Tensor<T>, Tensor<T>> loaded)
            {
                loaded.Deserialize(from.ReadBytes(from.ReadInt32()));
                TrainingState<T>.Load(from, loaded);
            }

            var restored = start.DeepCopy();
            Load(reader, restored);
            var next = Create<T>(name, restored, configure);
            next.LoadRun(reader, Load, data);
            Assert.Equal(file.Length, file.Position);
            (model, optimizer) = (restored, next);
        }

        optimizer.PauseAfterEpochs = null;
        optimizer.Optimize(data);
        Assert.False(optimizer.IsPaused);
        Assert.Equal(Weights<T>(whole), Weights<T>(model));
        Assert.Equal(whole.Predict(data.XTest).ToArray(), model.Predict(data.XTest).ToArray());
    }

    [Fact(Timeout = 120000)]
    public async Task AnotherModel_OrAReset_StartsANewRun()
    {
        await Task.Yield();
        var data = Data<double>();
        var start = Network<double>();
        var fresh = Create<double>("AdamOptimizer`3", start.DeepCopy(), null);
        double expected = Convert.ToDouble(fresh.Optimize(data).BestFitnessScore);

        var optimizer = Create<double>("AdamOptimizer`3", start.DeepCopy(), null);
        optimizer.PauseAfterEpochs = 3;
        optimizer.Optimize(data);
        Assert.True(optimizer.IsPaused);
        optimizer.PauseAfterEpochs = null;
        optimizer.Reset();
        Assert.False(optimizer.IsPaused);
        optimizer.SetModel(start.DeepCopy());
        Assert.Equal(expected, Convert.ToDouble(optimizer.Optimize(data).BestFitnessScore), 12);
    }

    private static void StagesEqualOneRun<T>(string name, double tolerance, Action<object>? configure = null)
    {
        var data = Data<T>();
        var start = Network<T>();
        var whole = start.DeepCopy();
        var staged = start.DeepCopy();

        Create<T>(name, whole, configure).Optimize(data);

        var optimizer = Create<T>(name, staged, configure);
        Assert.True(optimizer.CanContinueRuns);
        for (int epochs = 3; epochs < Epochs; epochs += 3)
        {
            optimizer.PauseAfterEpochs = epochs;
            optimizer.Optimize(data);
            Assert.True(optimizer.IsPaused, $"{name} ended before epoch {epochs}.");
        }

        optimizer.PauseAfterEpochs = null;
        optimizer.Optimize(data);
        Assert.False(optimizer.IsPaused);

        var expected = Weights<T>(whole);
        Assert.True(LargestDifference(Weights<T>(start), expected) > 1e-6, $"{name} did not train.");
        Assert.True(LargestDifference(expected, Weights<T>(staged)) <= tolerance,
            $"{name}: stages differ from one run by {LargestDifference(expected, Weights<T>(staged))}.");
    }

    private static double LargestDifference(double[] first, double[] second)
    {
        Assert.Equal(first.Length, second.Length);
        return first.Zip(second, (a, b) => Math.Abs(a - b)).Max();
    }

    private static double[] Weights<T>(IFullModel<T, Tensor<T>, Tensor<T>> model)
        => ((IParameterizable<T, Tensor<T>, Tensor<T>>)model).GetParameters().Select(value => Convert.ToDouble(value)).ToArray();

    private static FeedForwardNeuralNetwork<T> Network<T>()
    {
        var network = new FeedForwardNeuralNetwork<T>(new NeuralNetworkArchitecture<T>(
            InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: 2, outputSize: 1,
            layers: new List<ILayer<T>>
            {
                new InputLayer<T>(2),
                new DenseLayer<T>(4, activationFunction: new TanhActivation<T>()),
                new DenseLayer<T>(1, activationFunction: new IdentityActivation<T>()),
            }));
        network.Predict(Data<T>().XTrain);
        var ops = MathHelper.GetNumericOperations<T>();
        var weights = new Vector<T>(network.GetParameters().Length);
        for (int i = 0; i < weights.Length; i++) weights[i] = ops.FromDouble(0.4 * Math.Sin(i + 1));
        network.SetParameters(weights);
        return network;
    }

    private static OptimizationInputData<T, Tensor<T>, Tensor<T>> Data<T>()
    {
        var ops = MathHelper.GetNumericOperations<T>();
        (Tensor<T> X, Tensor<T> Y) Part(int offset, int rows)
        {
            var x = new Tensor<T>(new[] { rows, 2 });
            var y = new Tensor<T>(new[] { rows, 1 });
            for (int i = 0; i < rows; i++)
            {
                double a = Math.Sin(i + offset), b = Math.Cos(2.3 * (i + offset));
                x[i, 0] = ops.FromDouble(a);
                x[i, 1] = ops.FromDouble(b);
                y[i, 0] = ops.FromDouble((2.0 * a) - b + 0.5);
            }

            return (x, y);
        }

        var (train, validation, test) = (Part(0, Rows), Part(100, 8), Part(200, 8));
        return new OptimizationInputData<T, Tensor<T>, Tensor<T>>
        {
            XTrain = train.X, YTrain = train.Y,
            XValidation = validation.X, YValidation = validation.Y,
            XTest = test.X, YTest = test.Y,
        };
    }

    private static OptimizerBase<T, Tensor<T>, Tensor<T>> Create<T>(
        string name, IFullModel<T, Tensor<T>, Tensor<T>> model, Action<object>? configure)
    {
        var type = typeof(AdamOptimizer<,,>).Assembly.GetTypes()
            .Single(candidate => candidate.Name == name && candidate.Namespace == "AiDotNet.Optimizers")
            .MakeGenericType(typeof(T), typeof(Tensor<T>), typeof(Tensor<T>));
        var constructor = type.GetConstructors().First(candidate => candidate.GetParameters() is { Length: >= 2 } parameters
            && parameters[0].ParameterType == typeof(IFullModel<T, Tensor<T>, Tensor<T>>)
            && typeof(ModelOptions).IsAssignableFrom(parameters[1].ParameterType));
        var parameters = constructor.GetParameters();
        var options = Activator.CreateInstance(parameters[1].ParameterType)
            ?? throw new InvalidOperationException($"{name} has no options.");
        Set(options, "MaxIterations", Epochs);
        Set(options, "BatchSize", 8);
        Set(options, "Seed", 5);
        Set(options, "UseEarlyStopping", false);
        Set(options, "Tolerance", 0.0);
        configure?.Invoke(options);
        var arguments = parameters.Select(parameter => parameter.HasDefaultValue ? parameter.DefaultValue : null).ToArray();
        (arguments[0], arguments[1]) = (model, options);
        return (OptimizerBase<T, Tensor<T>, Tensor<T>>)constructor.Invoke(arguments);
    }

    /// <summary>Sets an option that not every optimizer has.</summary>
    private static void Set(object options, string name, object value)
    {
        var property = options.GetType().GetProperties().FirstOrDefault(candidate => candidate.Name == name && candidate.CanWrite);
        property?.SetValue(options, value);
    }
}
