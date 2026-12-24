using System;
using System.Linq;
using System.Reflection;
using System.Runtime.ExceptionServices;
using AiDotNet.Interfaces;
using AiDotNet.Models;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using Newtonsoft.Json;
using Newtonsoft.Json.Linq;

namespace AiDotNet.Serialization;

/// <summary>
/// Saves what a network's constructor needs, above all its architecture and options, and creates the network from it.
/// </summary>
/// <remarks>
/// JSON alone can't do this for most networks: they have one constructor for training and one for an ONNX file, and keep
/// their options in a private field. The clone plans know which member holds which argument.
/// </remarks>
internal static class ModelConstructorArguments
{
    /// <summary>The member of a saved model that holds the arguments.</summary>
    internal const string Member = "ConstructorArguments";

    /// <summary>Whether this is one of AiDotNet's networks that can't be created without arguments.</summary>
    internal static bool AppliesTo(Type type) => type.Assembly == typeof(ModelConstructorArguments).Assembly
        && !type.IsAbstract
        && AiModelResultContractResolver.IsOrDerivesFromRawGeneric(type, typeof(NeuralNetworkBase<>))
        && type.GetConstructor(Type.EmptyTypes) is null;

    /// <summary>
    /// The arguments by parameter name, or <c>null</c> if one that matters for predictions can't be restored from JSON.
    /// Loading then says so; a network with other settings than the saved one would give wrong answers.
    /// </summary>
    internal static JObject? Save(object model)
    {
        try
        {
            if (CloneEngine.ReadConstructorArguments(model) is not { } read) return null;
            var parameters = read.Constructor.GetParameters();
            var saved = new JObject();
            for (int i = 0; i < parameters.Length; i++)
            {
                var parameter = parameters[i];
                object? value = read.Arguments[i];
                if (ReferenceEquals(value, Type.Missing) || parameter.HasDefaultValue && Equals(value, parameter.DefaultValue))
                    continue;

                var json = CanHold(parameter.ParameterType) ? ToJson(value, parameter.ParameterType) : null;
                if (json is not null && parameter.Name is { } name) saved[name] = json;
                else if (!parameter.HasDefaultValue || !IsForTrainingOnly(parameter.ParameterType)) return null;
            }

            return saved.Count > 0 ? saved : null;
        }
        catch (Exception ex) when (ex is JsonException or InvalidOperationException or ArgumentException
            or NotSupportedException or TargetInvocationException)
        {
            // Saving must not fail for this: the file is complete for a caller who creates the network.
            return null;
        }
    }

    /// <summary>Creates the network that <see cref="Save"/> described. Its weights are not part of this.</summary>
    internal static IModelSerializer Create(JObject saved, Type type)
    {
        var constructor = type.GetConstructors(BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Instance)
            .Where(candidate => Fits(candidate.GetParameters(), saved))
            .OrderBy(candidate => candidate.GetParameters().Length)
            .FirstOrDefault()
            ?? throw new JsonSerializationException($"No constructor of {type.Name} takes the saved arguments.");
        if (HoldsLocalSetting(saved)) throw new JsonSerializationException("The saved arguments can't be used on another computer.");

        var serializer = Serializer();
        var arguments = constructor.GetParameters().Select(parameter =>
            saved.TryGetValue(parameter.Name ?? string.Empty, StringComparison.Ordinal, out var json)
                ? json.ToObject(parameter.ParameterType, serializer)
                : Type.Missing).ToArray();
        try
        {
            return constructor.Invoke(BindingFlags.OptionalParamBinding, binder: null, arguments, culture: null) as IModelSerializer
                ?? throw new JsonSerializationException($"{type.Name} is not a model.");
        }
        catch (TargetInvocationException failure) when (failure.InnerException is not null)
        {
            ExceptionDispatchInfo.Capture(failure.InnerException).Throw();
            throw;
        }
    }

    private static bool Fits(ParameterInfo[] parameters, JObject saved)
        => saved.Properties().All(property => parameters.Any(parameter => parameter.Name == property.Name
                && CanHold(parameter.ParameterType)))
            && parameters.All(parameter => parameter.HasDefaultValue
                || saved.Property(parameter.Name ?? string.Empty, StringComparison.Ordinal) is not null);

    /// <summary>The kinds of argument that are saved.</summary>
    private static bool CanHold(Type declared)
    {
        var type = Nullable.GetUnderlyingType(declared) ?? declared;
        if (type.IsArray) type = type.GetElementType() ?? type;
        return type.IsPrimitive || type.IsEnum || type == typeof(decimal)
            || typeof(ModelOptions).IsAssignableFrom(type)
            || AiModelResultContractResolver.IsOrDerivesFromRawGeneric(type, typeof(NeuralNetworkArchitecture<>))
            || Is(type, typeof(IActivationFunction<>)) || Is(type, typeof(IVectorActivationFunction<>))
            || Is(type, typeof(ILossFunction<>));
    }

    private static bool IsForTrainingOnly(Type type) => Is(type, typeof(ILossFunction<>)) || Is(type, typeof(IOptimizer<,,>));

    private static bool Is(Type type, Type contract) => type.GetInterfaces().Concat(new[] { type })
        .Any(candidate => candidate.IsGenericType && candidate.GetGenericTypeDefinition() == contract);

    /// <summary>The value as JSON, or <c>null</c> when reading it back gives something else.</summary>
    private static JToken? ToJson(object? value, Type declared)
    {
        if (value is null) return JValue.CreateNull();

        // The layers aren't in the JSON. A constructor that gets none builds its own, which may differ from the caller's.
        bool isArchitecture = AiModelResultContractResolver.IsOrDerivesFromRawGeneric(value.GetType(), typeof(NeuralNetworkArchitecture<>));
        if (isArchitecture && value.GetType().GetProperty(nameof(NeuralNetworkArchitecture<double>.Layers))?.GetValue(value)
            is System.Collections.ICollection { Count: > 0 })
        {
            return null;
        }

        var json = Write(value, declared);
        if (HoldsLocalSetting(json)) return null;
        object? restored = json.ToObject(declared, Serializer());
        if (restored?.GetType() != value.GetType()) return null;

        // An architecture also holds whether it has been initialized. Its saved state follows with the model's bytes.
        return isArchitecture || JToken.DeepEquals(json, Write(restored, declared)) ? json : null;
    }

    private static JToken Write(object value, Type declared)
    {
        using var writer = new JTokenWriter();
        // The declared type makes the serializer write the name of a type that differs from it.
        Serializer().Serialize(writer, value, declared);
        return writer.Token ?? throw new JsonSerializationException($"{value.GetType().Name} gave no JSON.");
    }

    /// <summary>Whether an option belongs to the computer that saved the model.</summary>
    private static bool HoldsLocalSetting(JToken json) => json is JContainer container && container.DescendantsAndSelf()
        .OfType<JProperty>()
        .Any(property => new[] { "Path", "Paths", "Directory", "Folder", "File", "Url", "Uri", "Endpoint" }
                .Any(ending => property.Name.EndsWith(ending, StringComparison.OrdinalIgnoreCase))
            && (property.Value.Type == JTokenType.String && property.Value.Value<string>() is { Length: > 0 }
                || property.Value is JContainer { HasValues: true }));

    private static JsonSerializer Serializer() => JsonSerializer.Create(new JsonSerializerSettings
    {
        TypeNameHandling = TypeNameHandling.Auto,
        SerializationBinder = new SafeSerializationBinder(),
        Converters = JsonConverterRegistry.GetAllConverters(),
        ContractResolver = AiModelResultContractResolver.Instance,
        // Otherwise a saved list is added to the entries that the options start with.
        ObjectCreationHandling = ObjectCreationHandling.Replace
    });
}
