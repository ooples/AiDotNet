using System;
using System.Linq;
using System.Reflection;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Optimizers;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Optimizers;

/// <summary>
/// A family may have a default optimizer of its own, as optical flow has. A model that was given an optimizer must report,
/// step with and pass on that one everywhere.
/// </summary>
public class GivenOptimizerTests
{
    [Theory]
    [InlineData("RAFT")]
    [InlineData("UFM")]
    [InlineData("FlowFormer")]
    public void OpticalFlowModel_UsesTheOptimizerItWasGiven(string model)
    {
        var fixture = Fixture(model);
        for (var type = fixture.GetType().BaseType; type is not null; type = type.BaseType)
        {
            if (!type.IsGenericType || !type.Name.StartsWith("NeuralNetworkModelTestBase", StringComparison.Ordinal)) continue;
            var check = typeof(GivenOptimizerTests).GetMethod(nameof(Check), BindingFlags.NonPublic | BindingFlags.Static)
                ?? throw new MissingMethodException(nameof(Check));
            try
            {
                check.MakeGenericMethod(type.GetGenericArguments()[0]).Invoke(null, new[] { fixture });
            }
            catch (TargetInvocationException ex) when (ex.InnerException is not null)
            {
                System.Runtime.ExceptionServices.ExceptionDispatchInfo.Capture(ex.InnerException).Throw();
            }

            return;
        }

        Assert.Fail($"{model} has no generated network test.");
    }

    private static void Check<T>(object fixture)
    {
        using var small = (NeuralNetworkBase<T>)Call(fixture, "CreateNetwork");
        var given = new GradientDescentOptimizer<T, Tensor<T>, Tensor<T>>(
            null, new GradientDescentOptimizerOptions<T, Tensor<T>, Tensor<T>> { InitialLearningRate = 1e-5 });
        var constructor = small.GetType().GetConstructors().Single(c => c.GetParameters().Any(p => p.Name == "optimizer"));
        using var network = (NeuralNetworkBase<T>)constructor.Invoke(constructor.GetParameters().Select(p => p.Name switch
        {
            "architecture" => small.Architecture,
            "options" => small.GetOptions(),
            "optimizer" => given,
            _ => p.DefaultValue,
        }).ToArray());

        Assert.Same(given, network.ResolveTrainingOptimizer());

        using var copy = (NeuralNetworkBase<T>)network.DeepCopy();
        var copied = copy.ResolveTrainingOptimizer();
        Assert.IsType<GradientDescentOptimizer<T, Tensor<T>, Tensor<T>>>(copied);
        Assert.NotSame(given, copied);
        Assert.Equal(1e-5, copied.GetOptions().InitialLearningRate);
        Assert.NotSame(given.GetOptions(), copied.GetOptions());

        // A file brings it back.
        using var loaded = SavedAndLoaded(network);
        var restored = loaded.ResolveTrainingOptimizer();
        Assert.IsType<GradientDescentOptimizer<T, Tensor<T>, Tensor<T>>>(restored);
        Assert.Equal(1e-5, restored.GetOptions().InitialLearningRate);

        // Without one, the model's own default stays: the one its Train steps with.
        Assert.IsNotType<GradientDescentOptimizer<T, Tensor<T>, Tensor<T>>>(small.ResolveTrainingOptimizer());
    }

    /// <summary>
    /// An optimizer made before the model names no model. A copy must still get its own: sharing it, both would step with
    /// the same moments.
    /// </summary>
    [Fact]
    public void Copy_DoesNotShareAnOptimizerMadeBeforeTheModel()
    {
        var given = new AdamOptimizer<float, Tensor<float>, Tensor<float>>(
            null, new AdamOptimizerOptions<float, Tensor<float>, Tensor<float>> { InitialLearningRate = 0.02 });
        using var network = new FeedForwardNeuralNetwork<float>(
            new NeuralNetworkArchitecture<float>(AiDotNet.Enums.InputType.OneDimensional, AiDotNet.Enums.NeuralNetworkTaskType.Regression,
                AiDotNet.Enums.NetworkComplexity.Simple, inputSize: 4, outputSize: 1), given);
        var input = new Tensor<float>(new[] { 1, 4 }, new Vector<float>(new[] { 0.1f, 0.7f, 0.3f, 0.9f }));
        var target = new Tensor<float>(new[] { 1, 1 }, new Vector<float>(new[] { 0.5f }));
        network.Predict(input);
        Assert.Same(given, network.ResolveTrainingOptimizer());

        using var first = (NeuralNetworkBase<float>)network.DeepCopy();
        using var second = (NeuralNetworkBase<float>)network.DeepCopy();
        var own = first.ResolveTrainingOptimizer();
        Assert.IsType<AdamOptimizer<float, Tensor<float>, Tensor<float>>>(own);
        Assert.NotSame(given, own);
        Assert.Equal(0.02, own.GetOptions().InitialLearningRate);

        // Training one copy must leave the other's training as it was.
        for (int i = 0; i < 3; i++) network.Train(input, target);
        first.Train(input, target);
        second.Train(input, target);
        Assert.Equal(first.GetParameters().ToArray(), second.GetParameters().ToArray());
    }

    /// <summary>
    /// An optimizer empties the cache it made itself after a run, but not one a caller supplied. A copy that holds the
    /// original's cache as if a caller had supplied it never empties it.
    /// </summary>
    [Fact]
    public void Copy_HasACacheOfItsOwn_UnlessTheCallerSuppliedOne()
    {
        var options = new AdamOptimizerOptions<float, Tensor<float>, Tensor<float>>();
        var copy = (AdamOptimizerOptions<float, Tensor<float>, Tensor<float>>)AiDotNet.Models.CloneEngine.CopyConfiguration(options);
        Assert.NotSame(options.ModelCache, copy.ModelCache);
        Assert.False(copy.ModelCacheSuppliedByCaller);

        var supplied = new AiDotNet.Caching.DefaultModelCache<float, Tensor<float>, Tensor<float>>();
        options.ModelCache = supplied;
        copy = (AdamOptimizerOptions<float, Tensor<float>, Tensor<float>>)AiDotNet.Models.CloneEngine.CopyConfiguration(options);
        Assert.Same(supplied, copy.ModelCache);
        Assert.True(copy.ModelCacheSuppliedByCaller);
    }

    /// <summary>Options are no model: a copy of options that carry an optimizer must not try to bind it to them.</summary>
    [Fact]
    public void CopyOfOptions_KeepsTheOptimizerTheyCarry()
    {
        var given = new AdamOptimizer<float, Matrix<float>, Vector<float>>(
            null, new AdamOptimizerOptions<float, Matrix<float>, Vector<float>> { InitialLearningRate = 0.02 });
        var options = new MultilayerPerceptronOptions<float, Matrix<float>, Vector<float>> { Optimizer = given };
        var copy = (MultilayerPerceptronOptions<float, Matrix<float>, Vector<float>>)AiDotNet.Models.CloneEngine.CopyConfiguration(options);
        Assert.NotSame(options, copy);
        Assert.IsType<AdamOptimizer<float, Matrix<float>, Vector<float>>>(copy.Optimizer);
    }

    /// <summary>A network whose field holds the optimizer gets it back from a file as well.</summary>
    [Fact]
    public void File_BringsBackAnOptimizerMadeBeforeTheModel()
    {
        using var network = new FeedForwardNeuralNetwork<float>(
            new NeuralNetworkArchitecture<float>(AiDotNet.Enums.InputType.OneDimensional, AiDotNet.Enums.NeuralNetworkTaskType.Regression,
                AiDotNet.Enums.NetworkComplexity.Simple, inputSize: 4, outputSize: 1),
            new GradientDescentOptimizer<float, Tensor<float>, Tensor<float>>(
                null, new GradientDescentOptimizerOptions<float, Tensor<float>, Tensor<float>> { InitialLearningRate = 0.02 }));
        network.Predict(new Tensor<float>(new[] { 1, 4 }));

        using var loaded = SavedAndLoaded(network);
        var restored = loaded.ResolveTrainingOptimizer();
        Assert.IsType<GradientDescentOptimizer<float, Tensor<float>, Tensor<float>>>(restored);
        Assert.Equal(0.02, restored.GetOptions().InitialLearningRate);
    }

    /// <summary>Options that were left at their defaults must not come out of a copy as choices of the caller.</summary>
    [Fact]
    public void Copy_KeepsWhetherTheLossWasChosen()
    {
        var options = new AdamOptimizerOptions<float, Tensor<float>, Tensor<float>>();
        Assert.False(((AdamOptimizerOptions<float, Tensor<float>, Tensor<float>>)AiDotNet.Models.CloneEngine.CopyConfiguration(options)).LossFunctionExplicitlySet);
        options.LossFunction = new AiDotNet.LossFunctions.MeanAbsoluteErrorLoss<float>();
        Assert.True(((AdamOptimizerOptions<float, Tensor<float>, Tensor<float>>)AiDotNet.Models.CloneEngine.CopyConfiguration(options)).LossFunctionExplicitlySet);
    }

    private static NeuralNetworkBase<T> SavedAndLoaded<T>(NeuralNetworkBase<T> network)
    {
        string path = System.IO.Path.Combine(System.IO.Path.GetTempPath(), $"given-optimizer-{Guid.NewGuid():N}.aimodel");
        using var own = AiDotNet.Helpers.ModelPersistenceGuard.InternalOperation();
        try
        {
            network.SaveModel(path);
            return Assert.IsAssignableFrom<NeuralNetworkBase<T>>(AiDotNet.Helpers.ModelLoader.Load<T>(path));
        }
        finally
        {
            System.IO.File.Delete(path);
        }
    }

    private static object Fixture(string model)
    {
        var type = typeof(GivenOptimizerTests).Assembly.GetTypes()
            .Single(t => t.Name == model + "Tests" && t.Namespace?.Contains("ModelFamilyTests") == true && !t.IsAbstract);
        return Activator.CreateInstance(type) ?? throw new InvalidOperationException(model);
    }

    private static object Call(object target, string method)
        => target.GetType().GetMethod(method, BindingFlags.Instance | BindingFlags.NonPublic | BindingFlags.Public)?.Invoke(target, null)
            ?? throw new MissingMethodException(target.GetType().Name, method);
}
