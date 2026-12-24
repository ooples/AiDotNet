using System.Reflection;
using System.Text.RegularExpressions;
using AiDotNet.Tensors.Helpers;

namespace AiDotNet.Tests.ModelFamilyTests.Base;

/// <summary>
/// The public methods that change a value of a model, layer or activation between training steps (Set..., Update...,
/// Configure..., Enable...), with simple arguments for the ones that take only numbers, flags and enums.
/// </summary>
internal static class StepSettingMethods
{
    private static readonly Regex Name = new("^(Set|Update|Configure|Enable)[A-Z]", RegexOptions.Compiled);

    // Switching the mode is part of training itself, not a change of settings.
    private static readonly HashSet<string> Excluded = new(StringComparer.Ordinal) { "SetTrainingMode" };

    /// <summary>The methods of <paramref name="type"/>, without those a framework base class gives every model or layer.</summary>
    internal static IReadOnlyList<MethodInfo> Of(Type type)
        => type.GetMethods(BindingFlags.Instance | BindingFlags.Public)
            .Where(method => !method.IsSpecialName && !method.ContainsGenericParameters && Name.IsMatch(method.Name)
                && !Excluded.Contains(method.Name) && !IsFrameworkBase(method.GetBaseDefinition().DeclaringType))
            .OrderBy(method => method.ToString(), StringComparer.Ordinal)
            .ToArray();

    /// <summary>Simple arguments for <paramref name="method"/>, or null when it needs more than numbers, flags and enums.</summary>
    internal static object?[]? Arguments(MethodInfo method)
    {
        var parameters = method.GetParameters();
        var arguments = new object?[parameters.Length];
        for (int i = 0; i < parameters.Length; i++)
        {
            var type = Nullable.GetUnderlyingType(parameters[i].ParameterType) ?? parameters[i].ParameterType;
            if (type == typeof(bool)) arguments[i] = true;
            else if (type == typeof(int)) arguments[i] = 2;
            else if (type == typeof(long)) arguments[i] = 2L;
            else if (type == typeof(double)) arguments[i] = 0.25 * (i + 1);
            else if (type == typeof(float)) arguments[i] = 0.25f * (i + 1);
            else if (type.IsEnum) arguments[i] = Enum.GetValues(type).Cast<object>().Last();
            else if (parameters[i].HasDefaultValue) arguments[i] = parameters[i].DefaultValue;
            else return null;
        }
        return arguments;
    }

    private static bool IsFrameworkBase(Type? type)
    {
        if (type is null || type == typeof(object)) return true;
        var definition = type.IsGenericType ? type.GetGenericTypeDefinition() : type;
        return definition == typeof(AiDotNet.NeuralNetworks.NeuralNetworkBase<>)
            || definition == typeof(AiDotNet.NeuralNetworks.Layers.LayerBase<>)
            || definition == typeof(AiDotNet.ActivationFunctions.ActivationFunctionBase<>);
    }
}
