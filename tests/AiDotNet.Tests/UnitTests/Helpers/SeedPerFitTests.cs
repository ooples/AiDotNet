using System;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;
using System.Reflection.Emit;
using System.Threading.Tasks;
using AiDotNet.CausalInference;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNet.Tests.UnitTests.Helpers;

/// <summary>
/// Without a configured seed every fit draws its own and reports it in <see cref="IRecordsUsedSeed.UsedSeed"/>; the
/// caller's options stay as they were, and that seed repeats the fit.
/// </summary>
[Collection(nameof(UsedSeedTests))]
public class SeedPerFitTests : IDisposable
{
    private const int Rows = 60;
    private const int Columns = 4;

    // Training these again goes on from the state they have, so the run keeps its seed.
    private static readonly HashSet<string> GoOnTraining = new() { "NeuralNetworkRegression", "AdaptiveRandomForestClassifier" };

    // The model-family fixtures set a process-wide seed for unseeded networks; these tests need it off.
    private readonly int? _savedDefault = NeuralNetworkArchitecture<double>.DefaultRandomSeedOverride;
    private readonly int? _savedAmbient = LayerInitializationSeedScope.AmbientFallbackSeed;
    private readonly ITestOutputHelper _output;

    public SeedPerFitTests(ITestOutputHelper output)
    {
        _output = output;
        NeuralNetworkArchitecture<double>.DefaultRandomSeedOverride = null;
        LayerInitializationSeedScope.AmbientFallbackSeed = null;
    }

    public void Dispose()
    {
        NeuralNetworkArchitecture<double>.DefaultRandomSeedOverride = _savedDefault;
        LayerInitializationSeedScope.AmbientFallbackSeed = _savedAmbient;
    }

    public static IEnumerable<object[]> SeededModels()
        => Candidates().Where(type => Recipe(type) is not null).Select(type => new object[] { type.Name.Split('`')[0], type });

    [Theory(Timeout = 300000)]
    [MemberData(nameof(SeededModels))]
    public async Task AFit_ReportsASeedThatRepeatsIt(string name, Type type)
    {
        await Task.Yield();
        var build = Recipe(type) ?? throw new InvalidOperationException($"{name} cannot be built.");
        var x = Features();
        var y = Targets(type);

        double[] Fit(IFullModel<double, Matrix<double>, Vector<double>> model)
        {
            model.Train(x, y);
            return model.Predict(x).ToArray();
        }

        var (model, options) = build(null);
        var before = Settings(options);
        double[] predictions = Fit(model);
        int? seed = ((IRecordsUsedSeed)model).UsedSeed;
        Assert.Equal(before, Settings(options));

        if (seed is null)
        {
            // No seed reported means nothing was drawn, so no seed may make a difference.
            foreach (int? other in new int?[] { null, 1, 2 }) Assert.Equal(predictions, Fit(build(other).Model));
            return;
        }

        var (second, _) = build(null);
        Fit(second);
        Assert.NotEqual(seed, ((IRecordsUsedSeed)second).UsedSeed);

        var (repeated, repeatedOptions) = build(seed);
        before = Settings(repeatedOptions);
        Assert.Equal(predictions, Fit(repeated));
        Assert.Equal(seed, ((IRecordsUsedSeed)repeated).UsedSeed);
        Assert.Equal(before, Settings(repeatedOptions));

        var (loaded, _) = build(null);
        loaded.Deserialize(model.Serialize());
        Assert.Equal(seed, ((IRecordsUsedSeed)loaded).UsedSeed);
        Assert.Equal(predictions, loaded.Predict(x).ToArray());

        if (GoOnTraining.Contains(name)) return;
        Fit(model);
        Assert.NotEqual(seed, ((IRecordsUsedSeed)model).UsedSeed);
        Assert.Equal(predictions, Fit(repeated));
    }

    [Fact]
    public void SeededModelsThatCannotBeBuiltHere_AreListed()
    {
        var missing = Candidates().Where(type => HasSeedSetting(type) && Recipe(type) is null).Select(type => type.Name).ToList();
        _output.WriteLine("SEED NOT TRIED: " + string.Join(", ", missing));
        Assert.NotEmpty(SeededModels());
    }

    public static IEnumerable<object[]> CausalModels()
    {
        yield return new object[] { "matching", (Func<int?, CausalModelBase<double>>)(seed => new PropensityScoreMatching<double>(caliper: 5.0, seed: seed)) };
        yield return new object[] { "cross-fitting", (Func<int?, CausalModelBase<double>>)(seed => new DoublyRobustEstimator<double>(useCrossFitting: true, randomSeed: seed)) };
        yield return new object[] { "forest", (Func<int?, CausalModelBase<double>>)(seed => new CausalForest<double>(numTrees: 5, seed: seed)) };
    }

    [Theory(Timeout = 300000)]
    [MemberData(nameof(CausalModels))]
    public async Task ACausalFit_ReportsASeedThatRepeatsIt(string name, Func<int?, CausalModelBase<double>> build)
    {
        await Task.Yield();
        var x = Features();
        var treatment = new Vector<double>(Enumerable.Range(0, Rows).Select(i => i * 7 % 3 == 0 ? 1.0 : 0.0).ToArray());
        var groups = new Vector<int>(treatment.Select(value => (int)value).ToArray());
        var outcome = new Vector<double>(Enumerable.Range(0, Rows).Select(i => x[i, 0] + 0.5 * treatment[i] + 0.1 * Math.Sin(3.7 * i)).ToArray());

        (double, double) Estimate(CausalModelBase<double> model) => model.EstimateATE(x, groups, outcome);

        var model = build(null);
        model.Fit(x, treatment, outcome);
        int? seed = model.UsedSeed;
        Assert.True(seed is not null, name + " reports no seed.");
        var estimate = Estimate(model);
        Assert.Equal(seed, model.UsedSeed);

        var repeated = build(seed);
        repeated.Fit(x, treatment, outcome);
        Assert.Equal(estimate, Estimate(repeated));

        var loaded = build(null);
        loaded.Deserialize(model.Serialize());
        Assert.Equal(seed, loaded.UsedSeed);

        model.Fit(x, treatment, outcome);
        Assert.NotEqual(seed, model.UsedSeed);
    }

    [Fact]
    public void EveryClassThatDrawsRandomNumbers_SetsUsedSeed()
    {
        var silent = typeof(IRecordsUsedSeed).Assembly.GetTypes()
            .Where(type => type.IsClass && !type.IsAbstract && typeof(IRecordsUsedSeed).IsAssignableFrom(type))
            .Where(type =>
            {
                var calls = Hierarchy(type).SelectMany(Calls).ToList();
                return calls.Any(StartsAStream) && !calls.Any(call => call.Name == "set_" + nameof(IRecordsUsedSeed.UsedSeed));
            })
            .Select(type => (type.FullName ?? type.Name).Split('`')[0])
            .OrderBy(name => name, StringComparer.Ordinal)
            .ToList();

        Assert.True(silent.Count == 0, "Draw random numbers without setting UsedSeed: " + string.Join(", ", silent));
    }

    private static Matrix<double> Features()
    {
        var x = new Matrix<double>(Rows, Columns);
        for (int i = 0; i < Rows; i++)
            for (int j = 0; j < Columns; j++) x[i, j] = Math.Sin(1.3 * i + 2.1 * j) + 0.3 * Math.Cos(0.7 * i * (j + 1));
        return x;
    }

    // Noisy enough that a different sample of the rows gives a different model.
    private static Vector<double> Targets(Type type)
    {
        var x = Features();
        var values = Enumerable.Range(0, Rows).Select(i => x[i, 0] - 0.5 * x[i, 2] + 0.8 * Math.Sin(5.3 * i));
        return new Vector<double>((typeof(IClassifier<double>).IsAssignableFrom(type)
            ? values.Select(value => value > 0.4 ? 1.0 : 0.0) : values).ToArray());
    }

    private static IEnumerable<Type> Candidates()
        => typeof(IRecordsUsedSeed).Assembly.GetExportedTypes()
            .Where(type => type.IsClass && !type.IsAbstract && type.IsGenericTypeDefinition && type.GetGenericArguments().Length == 1)
            .Select(Close)
            .OfType<Type>()
            .Where(type => typeof(IRecordsUsedSeed).IsAssignableFrom(type)
                && typeof(IFullModel<double, Matrix<double>, Vector<double>>).IsAssignableFrom(type)
                && !typeof(CausalModelBase<double>).IsAssignableFrom(type))
            .OrderBy(type => type.Name, StringComparer.Ordinal);

    private static Type? Close(Type type)
    {
        try
        {
            return type.MakeGenericType(typeof(double));
        }
        catch (ArgumentException)
        {
            return null;   // the type parameter has a constraint double does not meet
        }
    }

    private static bool IsSeed(string? name)
        => string.Equals(name, "seed", StringComparison.OrdinalIgnoreCase) || string.Equals(name, "randomSeed", StringComparison.OrdinalIgnoreCase);

    private static PropertyInfo? SeedOf(Type options)
        => options.IsClass && options != typeof(string)
            ? options.GetProperties().FirstOrDefault(p => IsSeed(p.Name) && p.PropertyType == typeof(int?) && p.CanWrite)
            : null;

    private static bool HasSeedSetting(Type type)
        => type.GetConstructors().SelectMany(c => c.GetParameters())
            .Any(p => (IsSeed(p.Name) && p.ParameterType == typeof(int?)) || SeedOf(p.ParameterType) is not null);

    /// <summary>Builds the model with a seed, or with null, through its constructor; null when that needs more than a seed.</summary>
    private static Func<int?, (IFullModel<double, Matrix<double>, Vector<double>> Model, object? Options)>? Recipe(Type type)
    {
        foreach (var constructor in type.GetConstructors())
        {
            var parameters = constructor.GetParameters();
            var seeded = parameters.FirstOrDefault(p => IsSeed(p.Name) && p.ParameterType == typeof(int?))
                ?? parameters.FirstOrDefault(p => SeedOf(p.ParameterType) is not null && p.ParameterType.GetConstructor(Type.EmptyTypes) is not null);
            if (seeded is null || parameters.Any(p => p != seeded && !p.IsOptional)) continue;

            return seed =>
            {
                object? options = null;
                var arguments = parameters.Select(p =>
                {
                    if (p != seeded) return p.HasDefaultValue ? p.DefaultValue : null;
                    if (IsSeed(p.Name)) return seed;
                    options = Activator.CreateInstance(p.ParameterType);
                    SeedOf(p.ParameterType)?.SetValue(options, seed);
                    return options;
                }).ToArray();
                return ((IFullModel<double, Matrix<double>, Vector<double>>)constructor.Invoke(arguments), options);
            };
        }

        return null;
    }

    private static Dictionary<string, string> Settings(object? options)
        => options is null
            ? new Dictionary<string, string>()
            : options.GetType().GetProperties()
                .Where(p => p.CanRead && p.GetIndexParameters().Length == 0 && (p.PropertyType.IsValueType || p.PropertyType == typeof(string)))
                .GroupBy(p => p.Name)
                .ToDictionary(g => g.Key, g => Convert.ToString(g.First().GetValue(options), System.Globalization.CultureInfo.InvariantCulture) ?? "null");

    private static IEnumerable<Type> Hierarchy(Type type)
    {
        for (var current = type; current is not null && current.Assembly == type.Assembly; current = current.BaseType)
        {
            var own = current.IsGenericType ? current.GetGenericTypeDefinition() : current;
            yield return own;
            // Lambdas and iterators of the class live in classes the compiler nests in it.
            foreach (var nested in own.GetNestedTypes(BindingFlags.NonPublic).Where(n => n.Name.StartsWith("<", StringComparison.Ordinal)))
                yield return nested;
        }
    }

    private static bool StartsAStream(MethodBase call)
        => (call.IsConstructor && call.DeclaringType == typeof(Random))
            || (call.DeclaringType?.Name == "RandomHelper"
                && call is MethodInfo { ReturnType: { } made } && typeof(Random).IsAssignableFrom(made))
            || (call.DeclaringType?.Name == "FitSeed" && call.Name == "Start");

    private static readonly Dictionary<int, OpCode> OpCodesByValue = typeof(OpCodes)
        .GetFields(BindingFlags.Public | BindingFlags.Static)
        .Select(field => field.GetValue(null))
        .OfType<OpCode>()
        .GroupBy(code => (int)(ushort)code.Value)
        .ToDictionary(codes => codes.Key, codes => codes.First());

    /// <summary>The methods a class calls, read from its compiled code; restoring a saved seed does not count.</summary>
    private static IEnumerable<MethodBase> Calls(Type type)
    {
        const BindingFlags Own = BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Instance | BindingFlags.Static | BindingFlags.DeclaredOnly;
        foreach (var method in type.GetMethods(Own).Cast<MethodBase>().Concat(type.GetConstructors(Own)))
        {
            if (method.Name.Contains("RegisterState") || method.Name.Contains("Deserialize")) continue;
            var code = method.GetMethodBody()?.GetILAsByteArray();
            if (code is null) continue;

            for (int at = 0; at < code.Length;)
            {
                int value = code[at++];
                if (value == 0xFE) value = 0xFE00 | code[at++];
                var operation = OpCodesByValue[value];
                if (operation.OperandType == OperandType.InlineMethod
                    && Resolve(method, BitConverter.ToInt32(code, at)) is { } called)
                {
                    yield return called;
                }

                at += operation.OperandType switch
                {
                    OperandType.InlineNone => 0,
                    OperandType.ShortInlineBrTarget or OperandType.ShortInlineI or OperandType.ShortInlineVar => 1,
                    OperandType.InlineVar => 2,
                    OperandType.InlineI8 or OperandType.InlineR => 8,
                    OperandType.InlineSwitch => 4 + 4 * BitConverter.ToInt32(code, at),
                    _ => 4,
                };
            }
        }
    }

    private static MethodBase? Resolve(MethodBase caller, int token)
        => caller.Module.ResolveMethod(token,
            caller.DeclaringType?.IsGenericType == true ? caller.DeclaringType.GetGenericArguments() : null,
            caller.IsGenericMethod ? caller.GetGenericArguments() : null);
}
