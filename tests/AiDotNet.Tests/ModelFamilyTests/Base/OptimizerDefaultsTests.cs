using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.ModelFamilyTests.Base;

/// <summary>
/// Compares the defaults of every gradient-based optimizer with their recorded source. Most models train with them, so they
/// are checked once here and not once per model (<see cref="TrainingDefaultsGate"/>).
/// </summary>
[Trait("Category", "PaperFidelity")]
public class OptimizerDefaultsTests
{
    public static IEnumerable<object[]> Optimizers() => typeof(IGradientBasedOptimizer<,,>).Assembly.GetTypes()
        .Where(type => type.IsPublic && type.IsClass && !type.IsAbstract && type.IsGenericTypeDefinition && type.GetGenericArguments().Length == 3
            && type.GetInterfaces().Any(i => i.IsGenericType && i.GetGenericTypeDefinition() == typeof(IGradientBasedOptimizer<,,>)))
        .Select(type => type.MakeGenericType(typeof(double), typeof(Tensor<double>), typeof(Tensor<double>)))
        .Where(type => OptionsOf(type) is not null)
        .OrderBy(type => type.Name, StringComparer.Ordinal).Select(type => new object[] { type });

    [Theory]
    [MemberData(nameof(Optimizers))]
    public void OptimizerDefaults_HaveASource(Type optimizer)
    {
        var options = OptionsOf(optimizer) ?? throw new InvalidOperationException($"{optimizer.Name} takes no options.");
        TrainingDefaultsGate.CheckOptimizer(GetType(), nameof(OptimizerDefaults_HaveASource), optimizer,
            Activator.CreateInstance(options) ?? throw new InvalidOperationException($"{options.Name} cannot be built."));
    }

    // The options its constructor takes, when they can be built without a setting.
    private static Type? OptionsOf(Type optimizer) => optimizer.GetConstructors()
        .SelectMany(constructor => constructor.GetParameters()).Select(parameter => parameter.ParameterType)
        .FirstOrDefault(type => typeof(ModelOptions).IsAssignableFrom(type) && !type.IsAbstract && type.GetConstructor(Type.EmptyTypes) is not null);
}
