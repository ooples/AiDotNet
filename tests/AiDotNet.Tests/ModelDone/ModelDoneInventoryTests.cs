using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Reflection;
using AiDotNet.Attributes;
using AiDotNet.Interfaces;
using AiDotNet.Tests.ModelFamilyTests.Base;
using Newtonsoft.Json;
using Newtonsoft.Json.Linq;
using Xunit;

namespace AiDotNet.Tests.ModelDone;

/// <summary>Lists the checks required for every model class. The scaffold generator supplies the classes.</summary>
[Trait("Category", "ModelDone")]
public class ModelDoneInventoryTests
{
    /// <summary>Models with a committed record. The job must rebuild that record from the current run.</summary>
    internal const string RecordedCheck = "ModelDoneInventory";

    /// <summary>All other models. They appear on the scoreboard and need no record.</summary>
    internal const string EnrolledCheck = "ModelInventory";

    private static readonly Assembly s_library = typeof(IFullModel<,,>).Assembly;

    [Fact]
    public void Inventory_HoldsEveryModelClass()
    {
        var classes = s_library.GetTypes().Where(IsModelClass).Select(OptionSensitivityHarness.ModelKey)
            .OrderBy(name => name, StringComparer.Ordinal);
        Assert.Equal(classes, GeneratedModelInventory.Models);
    }

    [Theory]
    [InlineData(typeof(AiDotNet.NeuralNetworks.NeuralNetwork<>), true)]
    [InlineData(typeof(AiDotNet.NeuralNetworks.NeuralNetwork<double>), true)]
    [InlineData(typeof(AiDotNet.Regression.SimpleRegression<>), false)]
    [InlineData(typeof(AiDotNet.ComputerVision.Detection.Backbones.VGG16Backbone<>), false)]
    [InlineData(typeof(AiDotNet.NeuralNetworks.SyntheticData.TVAEGenerator<>), false)]
    public void Inventory_RecordsChangedSettingsApplicability(Type model, bool required)
    {
        var inventory = new ModelDoneInventory(model, Array.Empty<Type>());
        foreach (var check in new[] { RecordedCheck, EnrolledCheck })
        {
            var row = inventory.ToJson(nameof(Inventory_RecordsChangedSettingsApplicability), check);
            var flag = Assert.IsType<JValue>(row["requiresChangedSettings"]);
            Assert.Equal(required, Assert.IsType<bool>(flag.Value));
        }
    }

    [Fact]
    public void Inventory_IsRecorded()
    {
        var tests = ModelDoneInventory.FindTests(typeof(ModelDoneInventoryTests).Assembly.GetTypes());
        string test = $"{GetType().FullName}.{nameof(Inventory_IsRecorded)}";
        foreach (string name in GeneratedModelInventory.Models)
        {
            var model = s_library.GetType(name) ?? throw new InvalidOperationException($"{name} is not a type of {s_library.GetName().Name}.");
            string check = HasRecord(name) ? RecordedCheck : EnrolledCheck;
            PaperFidelityResultLog.Write(new ModelDoneInventory(model, tests).ToJson(test, check).ToString(Formatting.None));
        }
    }

    private static bool IsModelClass(Type type) => type.IsClass && !type.IsAbstract
        && type.GetInterfaces().Any(i => i.IsGenericType && i.GetGenericTypeDefinition() == typeof(IFullModel<,,>));

    private static bool HasRecord(string model)
    {
        string record = Path.Combine("verification", model.Replace('`', '-') + ".json");
        for (var folder = new DirectoryInfo(AppContext.BaseDirectory); folder is not null; folder = folder.Parent)
            if (File.Exists(Path.Combine(folder.FullName, record))) return true;
        return false;
    }
}

/// <summary>What has to be proven for a model: its options, and its public members with the tests that cover them.</summary>
/// <remarks>Read from the compiled types, so an option or member nobody tested shows up as missing.</remarks>
internal sealed class ModelDoneInventory
{
    private const string Category = "ModelDone";

    private readonly Type _model;
    private readonly IReadOnlyList<MethodInfo> _tests;

    /// <param name="model">The model's open type.</param>
    /// <param name="testTypes">The types to search for <see cref="CoversAttribute"/>.</param>
    public ModelDoneInventory(Type model, IEnumerable<Type> testTypes) : this(model, FindTests(testTypes))
    {
    }

    /// <param name="model">The model's open type.</param>
    /// <param name="tests">The result of <see cref="FindTests"/>.</param>
    public ModelDoneInventory(Type model, IReadOnlyList<MethodInfo> tests)
    {
        _model = model ?? throw new ArgumentNullException(nameof(model));
        _tests = tests ?? throw new ArgumentNullException(nameof(tests));
    }

    /// <summary>The tests that carry <see cref="CoversAttribute"/>, found once for all models.</summary>
    internal static IReadOnlyList<MethodInfo> FindTests(IEnumerable<Type> testTypes)
    {
        if (testTypes is null) throw new ArgumentNullException(nameof(testTypes));
        return testTypes.Where(t => t.IsClass && !t.IsAbstract)
            .SelectMany(t => t.GetMethods(BindingFlags.Public | BindingFlags.Instance))
            .Where(m => m.IsDefined(typeof(CoversAttribute), false)).ToList();
    }

    /// <summary>The evidence line for the record tool.</summary>
    public JObject ToJson(string test, string check = ModelDoneInventoryTests.RecordedCheck)
    {
        var options = OptionSensitivityHarness.FindDeclaredOptionsType(_model);
        var members = Members().ToList();
        var unknown = _tests.SelectMany(t => t.GetCustomAttributes<CoversAttribute>()).Where(c => Definition(c.Model) == Definition(_model))
            .SelectMany(c => c.Members).Where(m => !members.Contains(m)).Distinct(StringComparer.Ordinal).ToList();
        Assert.True(unknown.Count == 0, $"[Covers] names members that {_model.Name} does not publicly introduce: {string.Join(", ", unknown)}.");
        return new JObject
        {
            ["check"] = check,
            ["model"] = OptionSensitivityHarness.ModelKey(_model),
            ["requiresChangedSettings"] = RequiresChangedSettings(),
            ["test"] = test,
            ["optionsType"] = options is null ? null : OptionSensitivityHarness.ModelKey(options),
            ["optionBases"] = new JArray(BaseOptions(options).Select(OptionSensitivityHarness.ModelKey)),
            ["options"] = new JArray(Options(options).Select(o => new JObject { ["name"] = o.Name, ["exempt"] = o.Exempt })),
            ["members"] = new JArray(members.Select(m => new JObject { ["name"] = m, ["tests"] = new JArray(TestsOf(m)) })),
        };
    }

    /// <summary>The options classes the model's own derives from; the options they declare are the model's too.</summary>
    private static IEnumerable<Type> BaseOptions(Type? options)
    {
        for (Type? walk = options?.BaseType; walk is not null && walk != typeof(object); walk = walk.BaseType) yield return walk;
    }

    /// <summary>Every option a user can set, inherited ones included.</summary>
    private IEnumerable<(string Name, bool Exempt)> Options(Type? options)
    {
        if (options is null) return Enumerable.Empty<(string, bool)>();
        return options.GetProperties(BindingFlags.Public | BindingFlags.Instance)
            .Where(p => p.GetIndexParameters().Length == 0 && p.GetSetMethod() is not null)
            .GroupBy(p => p.Name, StringComparer.Ordinal)
            .OrderBy(g => g.Key, StringComparer.Ordinal)
            .Select(g => (g.Key, g.Any(IsExempt)));
    }

    private bool IsExempt(PropertyInfo property) =>
        Attribute.GetCustomAttributes(property, typeof(OptionBehaviourExemptAttribute), true)
            .OfType<OptionBehaviourExemptAttribute>()
            .Any(a => !string.IsNullOrWhiteSpace(a.Reason) && (a.ModelType is null || IsOrDerivesFrom(a.ModelType)));

    // Match the type checks in NeuralNetworkModelTestBase.TrainingInvariantsNotApplicable.
    // SupportsTraining is instance-specific and comes from the runtime evidence.
    private bool RequiresChangedSettings() =>
        IsOrDerivesFrom(typeof(AiDotNet.NeuralNetworks.NeuralNetworkBase<>))
        && !_model.GetInterfaces().Select(Definition).Any(i =>
            i == typeof(IDetectionBackbone<>) || i == typeof(ISyntheticTabularGenerator<>));

    private bool IsOrDerivesFrom(Type scope)
    {
        var wanted = Definition(scope);
        for (Type? walk = _model; walk is not null; walk = walk.BaseType)
            if (Definition(walk) == wanted) return true;
        return false;
    }

    /// <summary>The public members the model itself introduces; overrides belong to the base class's contract.</summary>
    private IEnumerable<string> Members()
    {
        const BindingFlags declared = BindingFlags.Public | BindingFlags.Instance | BindingFlags.Static | BindingFlags.DeclaredOnly;
        var model = Definition(_model);
        var methods = model.GetMethods(declared).Where(m => !m.IsSpecialName && !IsOverride(m)).Select(m => m.Name);
        var properties = model.GetProperties(declared)
            .Where(p => p.GetAccessors().Any(a => !IsOverride(a))).Select(p => p.Name);
        var events = model.GetEvents(declared).Select(e => e.Name);
        return methods.Concat(properties).Concat(events).Distinct(StringComparer.Ordinal).OrderBy(n => n, StringComparer.Ordinal);
    }

    private static bool IsOverride(MethodInfo method) => method.IsVirtual && (method.Attributes & MethodAttributes.NewSlot) == 0;

    private IEnumerable<string> TestsOf(string member)
    {
        var model = Definition(_model);
        foreach (var test in _tests)
        {
            if (!test.GetCustomAttributes<CoversAttribute>().Any(c => Definition(c.Model) == model && c.Members.Contains(member))) continue;
            string name = $"{test.ReflectedType?.FullName}.{test.Name}";
            Assert.True(HasCategory(test) || HasCategory(test.ReflectedType),
                $"{name} covers {_model.Name}.{member} but lacks [Trait(\"Category\", \"{Category}\")], so the model-done job would not run it.");
            yield return name;
        }
    }

    private static bool HasCategory(MemberInfo? member) => member is not null
        && member.GetCustomAttributesData().Any(a => a.AttributeType == typeof(TraitAttribute)
            && a.ConstructorArguments.Count == 2
            && a.ConstructorArguments[0].Value as string == "Category" && a.ConstructorArguments[1].Value as string == Category);

    private static Type Definition(Type type) => type.IsGenericType ? type.GetGenericTypeDefinition() : type;
}
