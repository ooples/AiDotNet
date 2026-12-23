using System;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;
using AiDotNet.Attributes;
using AiDotNet.ComputerVision.Segmentation.Medical;
using AiDotNet.Tests.ModelFamilyTests.Base;
using AiDotNet.TextToSpeech.CodecBased;
using AiDotNet.TextToSpeech.FlowDiffusion;
using AiDotNet.TextToSpeech.StyleEmotion;
using AiDotNet.TransferLearning.DomainAdaptation;
using Newtonsoft.Json;
using Newtonsoft.Json.Linq;
using Xunit;

namespace AiDotNet.Tests.ModelDone;

/// <summary>Lists the checks required for each model, including models whose first record is being created.</summary>
[Trait("Category", "ModelDone")]
public class ModelDoneInventoryTests
{
    /// <summary>Models whose records the job must rebuild from the current run.</summary>
    public static TheoryData<Type> Models => new()
    {
        typeof(EmotiVoice<>),
        typeof(Pheme<>),
        typeof(Vevo<>),
        typeof(MaskGCT<>),
        typeof(MedicalSAM2<>),
        typeof(DeepCoralClassifier<>),
    };

    [Theory]
    [MemberData(nameof(Models))]
    public void Inventory_IsRecorded(Type model)
    {
        var inventory = new ModelDoneInventory(model, typeof(ModelDoneInventoryTests).Assembly.GetTypes());
        PaperFidelityResultLog.Write(inventory.ToJson($"{GetType().FullName}.{nameof(Inventory_IsRecorded)}").ToString(Formatting.None));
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
    public ModelDoneInventory(Type model, IEnumerable<Type> testTypes)
    {
        _model = model ?? throw new ArgumentNullException(nameof(model));
        if (testTypes is null) throw new ArgumentNullException(nameof(testTypes));
        _tests = testTypes.Where(t => t.IsClass && !t.IsAbstract)
            .SelectMany(t => t.GetMethods(BindingFlags.Public | BindingFlags.Instance))
            .Where(m => m.IsDefined(typeof(CoversAttribute), false)).ToList();
    }

    /// <summary>The evidence line for the record tool.</summary>
    public JObject ToJson(string test)
    {
        var options = OptionSensitivityHarness.FindDeclaredOptionsType(_model);
        var members = Members().ToList();
        var unknown = _tests.SelectMany(t => t.GetCustomAttributes<CoversAttribute>()).Where(c => Definition(c.Model) == Definition(_model))
            .SelectMany(c => c.Members).Where(m => !members.Contains(m)).Distinct(StringComparer.Ordinal).ToList();
        Assert.True(unknown.Count == 0, $"[Covers] names members that {_model.Name} does not publicly introduce: {string.Join(", ", unknown)}.");
        return new JObject
        {
            ["check"] = "ModelDoneInventory",
            ["model"] = OptionSensitivityHarness.ModelKey(_model),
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
