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

        // Without one, the model's own default stays: the one its Train steps with.
        Assert.IsNotType<GradientDescentOptimizer<T, Tensor<T>, Tensor<T>>>(small.ResolveTrainingOptimizer());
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
