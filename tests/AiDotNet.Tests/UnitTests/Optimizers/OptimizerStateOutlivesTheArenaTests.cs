using System;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Optimizers;

/// <summary>
/// The training step runs inside a <see cref="TensorArena"/> that hands its tensors out again after each step. State an
/// optimizer keeps in such a tensor is overwritten by the next step. Every gradient-based optimizer in the library, new
/// ones included, must train to the same parameters with and without the arena.
/// </summary>
public class OptimizerStateOutlivesTheArenaTests
{
    private const int Steps = 5;

    // The same number of elements in three shapes, so a reissued buffer can come back with another shape.
    private static readonly int[][] Shapes = { new[] { 16, 24 }, new[] { 24, 16 }, new[] { 384 } };

    /// <summary>Optimizers without a tape step, which therefore keep no state between training steps.</summary>
    private static readonly Type[] WithoutTapeStep = { typeof(LevenbergMarquardtOptimizer<,,>) };

    private static IEnumerable<Type> OptimizerTypes()
        => typeof(AdamOptimizer<,,>).Assembly.GetTypes()
            .Where(t => t.IsPublic && !t.IsAbstract && t.IsGenericTypeDefinition && t.GetGenericArguments().Length == 3
                && Bases(t).Any(b => b.IsGenericType && b.GetGenericTypeDefinition() == typeof(GradientBasedOptimizerBase<,,>)));

    private static IEnumerable<Type> Bases(Type type)
    {
        for (var b = type.BaseType; b is not null; b = b.BaseType) yield return b;
    }

    public static IEnumerable<object[]> Optimizers()
        => OptimizerTypes().Except(WithoutTapeStep).Select(t => t.Name).OrderBy(n => n, StringComparer.Ordinal)
            .Select(n => new object[] { n });

    [Theory]
    [MemberData(nameof(Optimizers))]
    public void TrainsTheSameWithAndWithoutTheArena(string name)
    {
        var expected = Train(Create(name), useArena: false);
        var actual = Train(Create(name), useArena: true);

        Assert.True(expected.Zip(Start(), (e, s) => Differs(e, s)).Any(d => d), $"{name} changed no parameter");
        for (int p = 0; p < expected.Length; p++)
            for (int i = 0; i < expected[p].Length; i++)
                Assert.True(expected[p][i].Equals(actual[p][i]),
                    $"{name}, parameter {p}, element {i}: {actual[p][i]:R} with the arena, {expected[p][i]:R} without");
    }

    [Fact]
    public void TheArenaOverwritesAResultKeptPastItsStep()
    {
        var engine = AiDotNetEngine.Current;
        var source = Start()[0];
        using var arena = TensorArena.Create();
        var kept = engine.TensorAdd(source, source);
        var before = kept.ToArray();

        arena.Reset();
        Overwrite();

        Assert.NotEqual(before, kept.ToArray());
    }

    [Fact]
    public void AnOptimizerListedWithoutATapeStep_HasNone()
    {
        foreach (var type in WithoutTapeStep)
            Assert.Throws<NotSupportedException>(() => Train(Create(type.Name), useArena: false));
    }

    private static bool Differs(Tensor<double> a, Tensor<double> b) => !a.ToArray().SequenceEqual(b.ToArray());

    private static GradientBasedOptimizerBase<double, Tensor<double>, Tensor<double>> Create(string name)
    {
        var type = OptimizerTypes().Single(t => t.Name == name)
            .MakeGenericType(typeof(double), typeof(Tensor<double>), typeof(Tensor<double>));
        var constructor = type.GetConstructors().First(c => c.GetParameters() is { Length: >= 2 } p
            && p[0].ParameterType == typeof(IFullModel<double, Tensor<double>, Tensor<double>>)
            && typeof(OptimizationAlgorithmOptions<double, Tensor<double>, Tensor<double>>).IsAssignableFrom(p[1].ParameterType)
            && p.Skip(2).All(q => q.HasDefaultValue));
        var parameters = constructor.GetParameters();
        var arguments = parameters.Select(p => p.HasDefaultValue ? p.DefaultValue : null).ToArray();
        var options = Assert.IsAssignableFrom<OptimizationAlgorithmOptions<double, Tensor<double>, Tensor<double>>>(
            Activator.CreateInstance(parameters[1].ParameterType));
        options.Seed = 7;
        arguments[0] = null;
        arguments[1] = options;
        return Assert.IsAssignableFrom<GradientBasedOptimizerBase<double, Tensor<double>, Tensor<double>>>(
            constructor.Invoke(arguments));
    }

    private static Tensor<double>[] Start() => Filled(1.0);

    private static Tensor<double>[] Filled(double scale)
        => Shapes.Select((shape, p) => new Tensor<double>(
            Enumerable.Range(0, 384).Select(i => scale * Math.Sin(0.37 * i + p)).ToArray(), shape)).ToArray();

    /// <summary>Minimizes the squared distance to a fixed target, resetting the arena after each step.</summary>
    private static Tensor<double>[] Train(
        GradientBasedOptimizerBase<double, Tensor<double>, Tensor<double>> optimizer, bool useArena)
    {
        var engine = AiDotNetEngine.Current;
        var parameters = Start();
        var targets = Filled(-0.5);
        var none = new Tensor<double>(new[] { 1 });

        Tensor<double> Loss()
        {
            Tensor<double>? total = null;
            for (int p = 0; p < parameters.Length; p++)
            {
                var off = engine.TensorSubtract(parameters[p], targets[p]);
                var part = engine.ReduceSum(
                    engine.TensorMultiply(off, off), Enumerable.Range(0, Shapes[p].Length).ToArray(), keepDims: false);
                total = total is null ? part : engine.TensorAdd(total, part);
            }

            return total ?? throw new InvalidOperationException("There are no parameters.");
        }

        using var arena = useArena ? TensorArena.Create() : null;
        for (int step = 0; step < Steps; step++)
        {
            var gradients = new Dictionary<Tensor<double>, Tensor<double>>();
            for (int p = 0; p < parameters.Length; p++)
                gradients[parameters[p]] = engine.TensorMultiplyScalar(engine.TensorSubtract(parameters[p], targets[p]), 2.0);
            double loss = Loss().ToArray()[0];

            optimizer.Step(new TapeStepContext<double>(
                parameters, gradients, loss, none, none, (_, _) => Loss(), (value, _) => value, parameterBuffer: null));

            if (arena is null) continue;
            arena.Reset();
            Overwrite();
        }

        return parameters;
    }

    /// <summary>Allocates more results than one step uses and fills them with a value no optimizer state has.</summary>
    private static void Overwrite()
    {
        var engine = AiDotNetEngine.Current;
        foreach (var filler in Filled(1e6))
            for (int i = 0; i < 64; i++) engine.TensorAdd(filler, filler);
    }
}
