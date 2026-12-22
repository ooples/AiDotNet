using System;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;
using System.Threading.Tasks;
using AiDotNet.Diffusion;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNet.Tests.IntegrationTests.Configuration;

/// <summary>
/// Every model must report the options it uses.
/// </summary>
/// <remarks>
/// <para>
/// Networks, diffusion models, meta-learners and agents need arguments to be built, so their family test bases run
/// the same check (<c>GetOptions_ReturnsTheOptionsTheModelUses</c>). This class covers the models that can be built
/// from defaults and, for every model, that its options are of a type <c>GetOptions()</c> can return.
/// </para>
/// </remarks>
public class ReportedOptionsTests
{
    private readonly ITestOutputHelper _output;

    public ReportedOptionsTests(ITestOutputHelper output) => _output = output;

    [Fact(Timeout = 120000)]
    public async Task EveryModelsOptionsCanBeReturnedByGetOptions()
    {
        await Task.Yield();
        var unreportable = new List<string>();
        foreach (var type in Models(includeAbstract: true))
        {
            foreach (var field in ReportedOptions.OptionFields(type))
            {
                if (field.Name == "_options" && !field.FieldType.IsInterface
                    && !typeof(ModelOptions).IsAssignableFrom(field.FieldType))
                {
                    unreportable.Add($"{type.Name} keeps a {field.FieldType.Name}");
                }
            }
        }

        Assert.True(unreportable.Count == 0,
            "Model options that do not derive from ModelOptions:\n  " + string.Join("\n  ", unreportable));
    }

    [Fact(Timeout = 120000)]
    public async Task NoModelTakesASecondOptionsObjectThatItCannotReport()
    {
        await Task.Yield();
        var hidden = new List<string>();
        foreach (var type in Models(includeAbstract: false))
        {
            foreach (var constructor in type.GetConstructors())
            {
                var settings = constructor.GetParameters()
                    .Where(parameter => typeof(ModelOptions).IsAssignableFrom(parameter.ParameterType)
                        && !ReportedOptions.IsOptimizerOptions(parameter.ParameterType)
                        && DeclaresSettings(parameter.ParameterType))
                    .Select(parameter => parameter.ParameterType.Name)
                    .ToList();
                if (settings.Count > 1)
                {
                    hidden.Add($"{type.Name}({string.Join(", ", settings)})");
                }
            }
        }

        Assert.True(hidden.Count == 0,
            "GetOptions() can report only one of the options objects of:\n  " + string.Join("\n  ", hidden.Distinct()));
    }

    private static bool DeclaresSettings(Type options) =>
        options.GetProperties(BindingFlags.Instance | BindingFlags.Public | BindingFlags.DeclaredOnly).Any(property => property.CanWrite);

    [Fact(Timeout = 300000)]
    public async Task EveryModelBuiltFromDefaultsReportsTheOptionsItUses()
    {
        await Task.Yield();
        var problems = new List<string>();
        int checkedModels = 0;
        foreach (var definition in Models(includeAbstract: false))
        {
            if (Derives(definition, typeof(NeuralNetworkBase<>)) || Derives(definition, typeof(DiffusionModelBase<>)))
            {
                continue;
            }

            var type = Close(definition);
            var constructor = type?.GetConstructors()
                .Where(candidate => candidate.GetParameters().All(parameter => parameter.IsOptional))
                .OrderByDescending(candidate => candidate.GetParameters().Length)
                .FirstOrDefault();
            if (constructor is null)
            {
                continue;
            }

            object model;
            try
            {
                model = constructor.Invoke(constructor.GetParameters().Select(DefaultOf).ToArray());
            }
            catch (TargetInvocationException ex) when (ex.InnerException is ArgumentException)
            {
                // The defaults are incomplete by design: the model asks for an argument it cannot choose.
                _output.WriteLine($"{definition.Name} needs arguments: {ex.InnerException.Message}");
                continue;
            }

            try
            {
                checkedModels++;
                if (ReportedOptions.FindProblem(model) is { } problem)
                {
                    problems.Add(problem);
                }
            }
            finally
            {
                (model as IDisposable)?.Dispose();
            }
        }

        _output.WriteLine($"Models checked: {checkedModels}");
        Assert.True(problems.Count == 0, string.Join("\n", problems));
        Assert.True(checkedModels >= 80, $"Only {checkedModels} models were checked.");
    }

    private static IEnumerable<Type> Models(bool includeAbstract) =>
        SafeTypes(typeof(ModelOptions).Assembly).Where(type => type.IsClass
            && (includeAbstract || !type.IsAbstract) && ReportedOptions.ConfigurableInterface(type) is not null);

    private static bool Derives(Type type, Type definition)
    {
        for (var current = type; current is not null; current = current.BaseType)
        {
            if (current.IsGenericType && current.GetGenericTypeDefinition() == definition)
            {
                return true;
            }
        }

        return false;
    }

    private static Type? Close(Type definition)
    {
        if (!definition.IsGenericTypeDefinition)
        {
            return definition;
        }

        return definition.GetGenericArguments().Length switch
        {
            1 => definition.MakeGenericType(typeof(double)),
            3 => definition.MakeGenericType(typeof(double), typeof(Matrix<double>), typeof(Vector<double>)),
            _ => null,
        };
    }

    private static object? DefaultOf(ParameterInfo parameter)
    {
        var value = parameter.DefaultValue;
        return value is null && parameter.ParameterType.IsValueType ? Activator.CreateInstance(parameter.ParameterType) : value;
    }

    private static IEnumerable<Type> SafeTypes(Assembly assembly)
    {
        try
        {
            return assembly.GetTypes();
        }
        catch (ReflectionTypeLoadException ex)
        {
            return ex.Types.Where(type => type is not null).Cast<Type>();
        }
    }
}
