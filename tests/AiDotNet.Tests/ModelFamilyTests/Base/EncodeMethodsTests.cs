using System.Collections;
using System.Reflection;
using System.Runtime.CompilerServices;
using System.Text.RegularExpressions;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.Helpers;
using Xunit;

namespace AiDotNet.Tests.ModelFamilyTests.Base;

/// <summary>
/// Encoding answers a question, so it must give the same answer every time, also for a model that is in training mode (as
/// every new one is), and must leave the model in the mode it was in.
/// </summary>
public class EncodeMethodsTests
{
    private const BindingFlags Fields = BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.DeclaredOnly;

    private static readonly Regex Names = new("^(Encode|Embed|Extract)|^Get.*(Embedding|Features|Probabilities|Probability)",
        RegexOptions.CultureInvariant, TimeSpan.FromSeconds(1));

    public static IEnumerable<object[]> Methods()
        => typeof(NeuralNetworkBase<>).Assembly.GetTypes()
            .Where(type => type is { IsAbstract: false, IsPublic: true, IsGenericTypeDefinition: true } && type.GetGenericArguments().Length == 1
                && IsNetwork(type) && FixtureOf(type) is not null)
            .SelectMany(type => EncodeMethods(type).Select(method => new object[] { type.FullName!, method }))
            .OrderBy(row => row[0] + "." + row[1], StringComparer.Ordinal);

    [ScaledSkippableTheory(BaseTimeoutMilliseconds = 300000)]
    [MemberData(nameof(Methods))]
    public async Task Encoding_AnswersTheSame_AndKeepsTheMode(string model, string method)
    {
        await Task.Yield();
        var type = typeof(NeuralNetworkBase<>).Assembly.GetType(model, throwOnError: true)!;
        var fixture = (INestedNetworkFixture)Activator.CreateInstance(FixtureOf(type)!)!;
        await fixture.InitializeAsync();
        try
        {
            NestedNetworkTests.Unwrap(() => typeof(EncodeMethodsTests).GetMethod(nameof(Check), BindingFlags.Static | BindingFlags.NonPublic)!
                .MakeGenericMethod(fixture.NumericType).Invoke(null, new object[] { fixture, method })!);
        }
        finally
        {
            await fixture.DisposeAsync();
        }
    }

    private static void Check<T>(INestedNetworkFixture fixture, string name)
    {
        using var network = (NeuralNetworkBase<T>)fixture.CreateFixtureModel();
        network.SetTrainingMode(false);
        var (method, arguments, expected) = Ask<T>(network, name, (Tensor<T>)fixture.CreateFixtureInput());
        // Fixtures often have no dropout; a model as it is used has.
        if (DropSomething(network)) expected = Answer<T>(method, network, arguments);
        Assert.True(Same(expected, Answer<T>(method, network, arguments)), "Random in inference mode.");

        network.SetTrainingMode(true);
        bool training = network.IsTrainingMode;
        double[] first = Answer<T>(method, network, arguments);
        bool kept = network.IsTrainingMode == training;
        network.SetTrainingMode(true);
        double[] second = Answer<T>(method, network, arguments);
        Assert.True(Same(first, second), "Random in training mode.");
        Assert.True(Same(expected, first), "Another answer in training mode.");
        Assert.True(kept, "The mode was not restored.");
    }

    private static (MethodInfo Method, object?[] Arguments, double[] Answer) Ask<T>(object network, string name, Tensor<T> input)
    {
        var errors = new List<string>();
        foreach (var method in Overloads(network.GetType(), name))
        {
            var parameters = method.GetParameters();
            foreach (object candidate in Inputs(input).Where(value => parameters[0].ParameterType.IsInstanceOfType(value)))
            {
                object?[] arguments = parameters.Select((p, i) => i == 0 ? candidate : p.DefaultValue is DBNull ? null : p.DefaultValue).ToArray();
                try
                {
                    return (method, arguments, Answer<T>(method, network, arguments));
                }
                // A shape or kind of input this method does not take; the next one is tried.
                catch (Exception error) { errors.Add($"{error.GetType().Name}: {error.Message}"); }
            }
        }

        throw new InvalidOperationException($"Could not ask {name}: " + string.Join(" | ", errors.Distinct()));
    }

    private static IEnumerable<object> Inputs<T>(Tensor<T> input)
    {
        yield return input;
        if (input.Rank > 1 && input.Shape[0] == 1) yield return input.Reshape(input.Shape.ToArray().Skip(1).ToArray());
        yield return input.Reshape(new[] { 1 }.Concat(input.Shape.ToArray()).ToArray());
        yield return "a small red car";
        yield return new[] { "a small red car" };
        var numbers = MathHelper.GetNumericOperations<T>();
        yield return new Tensor<T>(new[] { 1, 4 }, new Vector<T>(new[] { 1.0, 2, 3, 4 }.Select(numbers.FromDouble).ToArray()));
    }

    private static double[] Answer<T>(MethodInfo method, object network, object?[] arguments)
    {
        var numbers = MathHelper.GetNumericOperations<T>();
        return Values(NestedNetworkTests.Unwrap(() => method.Invoke(network, arguments)!)).ToArray();

        IEnumerable<double> Values(object? value) => value switch
        {
            Tensor<T> tensor => tensor.ToArray().Select(v => numbers.ToDouble(v)),
            Vector<T> vector => vector.ToArray().Select(v => numbers.ToDouble(v)),
            IDictionary map => map.Values.Cast<object?>().SelectMany(Values),
            ITuple tuple => Enumerable.Range(0, tuple.Length).SelectMany(i => Values(tuple[i])),
            T number => new[] { numbers.ToDouble(number) },
            string => Enumerable.Empty<double>(),
            IEnumerable list => list.Cast<object?>().SelectMany(Values),
            _ => Enumerable.Empty<double>(),
        };
    }

    private static bool Same(double[] left, double[] right)
    {
        if (left.Length == 0) throw new InvalidOperationException("The method gave no numbers to compare.");
        double largest = left.Max(Math.Abs);
        return left.Length == right.Length && left.Zip(right, (a, b) => a.Equals(b) || Math.Abs(a - b) <= 1e-5 * largest).All(same => same);
    }

    // Gives every dropout layer without a rate one, wherever the network keeps it.
    private static bool DropSomething(object network)
    {
        bool any = false;
        var seen = new HashSet<object>(ReferenceIdentityComparer<object>.Instance);
        var open = new Stack<object>();
        open.Push(network);
        while (open.Count > 0)
        {
            object current = open.Pop();
            if (!seen.Add(current)) continue;
            if (current is IEnumerable list and not string && current.GetType().Namespace is { } space && space.StartsWith("System", StringComparison.Ordinal))
            {
                foreach (object? item in list)
                    if (item is not null && !item.GetType().IsValueType && item is not string) open.Push(item);
                continue;
            }

            for (var type = current.GetType(); type?.Namespace?.StartsWith("AiDotNet", StringComparison.Ordinal) == true
                && !type.Namespace.StartsWith("AiDotNet.Tensors", StringComparison.Ordinal); type = type.BaseType)
            {
                if (type.IsGenericType && type.GetGenericTypeDefinition() == typeof(DropoutLayer<>))
                {
                    any = true;
                    foreach (var (field, value) in new[] { ("_dropoutRate", 0.5), ("_scale", 2.0) })
                    {
                        var info = type.GetField(field, Fields) ?? throw new MissingFieldException(type.Name, field);
                        info.SetValue(current, Convert.ChangeType(value, info.FieldType, System.Globalization.CultureInfo.InvariantCulture));
                    }
                }

                foreach (var field in type.GetFields(Fields))
                    if (!field.FieldType.IsValueType && field.FieldType != typeof(string) && !typeof(Delegate).IsAssignableFrom(field.FieldType)
                        && field.GetValue(current) is { } held)
                        open.Push(held);
            }
        }

        return any;
    }

    private static IEnumerable<string> EncodeMethods(Type type) => type.GetMethods(BindingFlags.Instance | BindingFlags.Public)
        .Where(IsEncoding).Select(method => method.Name).Distinct();

    private static IEnumerable<MethodInfo> Overloads(Type type, string name) => type.GetMethods(BindingFlags.Instance | BindingFlags.Public)
        .Where(method => method.Name == name && IsEncoding(method));

    private static bool IsEncoding(MethodInfo method)
    {
        if (method.IsSpecialName || method.IsGenericMethodDefinition || method.ReturnType == typeof(void) || !Names.IsMatch(method.Name)
            || method.ReturnType == typeof(string) || typeof(Task).IsAssignableFrom(method.ReturnType)) return false;
        var parameters = method.GetParameters();
        return parameters.Length > 0 && parameters.Skip(1).All(p => p.IsOptional)
            && (parameters[0].ParameterType == typeof(string) || parameters[0].ParameterType == typeof(string[])
                || parameters[0].ParameterType.IsGenericType && parameters[0].ParameterType.GetGenericTypeDefinition() == typeof(Tensor<>));
    }

    private static bool IsNetwork(Type type)
    {
        for (var current = type.BaseType; current is not null; current = current.BaseType)
            if (current.IsGenericType && current.GetGenericTypeDefinition() == typeof(NeuralNetworkBase<>)) return true;
        return false;
    }

    private static readonly Dictionary<string, Type> Fixtures = typeof(EncodeMethodsTests).Assembly.GetTypes()
        .Where(type => !type.IsAbstract && typeof(INestedNetworkFixture).IsAssignableFrom(type))
        .GroupBy(type => type.Name, StringComparer.Ordinal)
        .ToDictionary(group => group.Key, group => group.OrderBy(type => type.FullName, StringComparer.Ordinal).First(), StringComparer.Ordinal);

    private static Type? FixtureOf(Type type) => Fixtures.TryGetValue(type.Name.Split('`')[0] + "Tests", out var fixture) ? fixture : null;
}
