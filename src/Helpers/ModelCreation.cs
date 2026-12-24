using System.Reflection;
using System.Runtime.CompilerServices;
#if AIDN_LEGACY_TFM
using System.Runtime.Serialization;
#endif
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks;
using AiDotNet.Serialization;
using Newtonsoft.Json;
using Newtonsoft.Json.Linq;
using Newtonsoft.Json.Serialization;

namespace AiDotNet.Helpers;

/// <summary>
/// The one place that turns what a saved file says about its model into an empty model, ready to take the saved state.
/// </summary>
internal static class ModelCreation
{
    /// <summary>The member of a skeleton that names its type.</summary>
    internal const string TypeMember = "$type";

    /// <summary>
    /// Creates the empty model for a saved file. In this order: the caller's factory, a registered factory, the
    /// constructor arguments in the file (AiDotNet types only), a constructor that needs no arguments.
    /// </summary>
    /// <param name="numericType">The numeric type that closes a generic model type named in a header.</param>
    /// <param name="header">The file's header, or <c>null</c> for a result saved as JSON only.</param>
    /// <param name="skeleton">The model's type and constructor arguments from the result's JSON, if it has them.</param>
    /// <param name="callerFactory">Creates the model instead, when the caller supplied a way to.</param>
    /// <exception cref="InvalidOperationException">The model can't be created; the message says what to do.</exception>
    internal static CreatedModel CreateModelForLoading(
        Type numericType, ModelFileInfo? header, JObject? skeleton, Func<IModelSerializer>? callerFactory)
    {
        if (callerFactory is not null)
        {
            var supplied = callerFactory()
                ?? throw new InvalidOperationException("The model factory passed to the load method returned null.");
            return new CreatedModel(supplied, constructorRan: true);
        }

        var type = FindType(header, skeleton);
        // Files written before results were saved as a whole hold no constructor arguments. Some of their models can
        // only be restored into an instance whose constructor never ran.
        bool fromOldFile = header is not null && header.EnvelopeVersion < ModelFileHeader.ResultEnvelopeVersion;
        return CreateInstance(numericType, type, skeleton, fromOldFile);
    }

    /// <summary>Finds the model's type.</summary>
    private static Type FindType(ModelFileInfo? header, JObject? skeleton)
    {
        if (header is not null)
        {
            return ModelTypeRegistry.Resolve(header.TypeName, header.AssemblyQualifiedName)
                ?? throw new InvalidOperationException(
                    $"Cannot resolve model type '{header.TypeName}'. " +
                    $"Assembly-qualified name: '{header.AssemblyQualifiedName}'. " +
                    (RemovedModels.Advice(header.TypeName) ?? "The model type is not available in this program. " + FactoryAdvice));
        }

        if (skeleton?.Value<string>(TypeMember) is not { Length: > 0 } name)
        {
            throw new InvalidOperationException("The file doesn't say which type of model it holds. " + FactoryAdvice);
        }

        var (typeName, assemblyName) = SplitTypeName(name);
        try
        {
            return new SafeSerializationBinder().BindToType(assemblyName, typeName);
        }
        catch (Exception ex) when (ex is InvalidOperationException or JsonException)
        {
            throw new InvalidOperationException(
                $"Cannot use the model type '{typeName}' named in the file: {ex.Message} " +
                (RemovedModels.Advice(ShortName(typeName)) ?? FactoryAdvice), ex);
        }
    }

    /// <summary>Creates a model of a type that is already known; see <see cref="CreateModelForLoading"/> for the order.</summary>
    internal static CreatedModel CreateInstance(
        Type numericType, Type modelType, JObject? skeleton = null, bool fromOldFile = false)
    {
        if (modelType is null) throw new ArgumentNullException(nameof(modelType));

        var type = Close(modelType, numericType);
        // The type name comes from a file, and a constructor of an arbitrary type must not run for it.
        if (!typeof(IModelSerializer).IsAssignableFrom(type))
        {
            throw new InvalidOperationException(
                $"Type '{type.FullName}' does not implement IModelSerializer. Ensure the type is a valid AiDotNet model.");
        }

        var definition = type.IsGenericType ? type.GetGenericTypeDefinition() : type;
        if (ModelTypeRegistry.CreateFromFactory(definition, type) is { } registered)
            return new CreatedModel(registered, constructorRan: true);

        Exception? reason = null;
        if (skeleton is not null && Describes(skeleton, type) && SafeSerializationBinder.Allows(type))
        {
            if (skeleton[ModelConstructorArguments.Member] is JObject saved && ModelConstructorArguments.AppliesTo(type))
            {
                try
                {
                    return new CreatedModel(ModelConstructorArguments.Create(saved, type), constructorRan: true);
                }
                catch (Exception ex) when (ex is not OutOfMemoryException)
                {
                    // No other way: it would leave out the saved settings, and the network could answer wrongly.
                    throw CannotCreate(type, ex);
                }
            }

            try
            {
                return new CreatedModel(FromSkeleton(skeleton, type), constructorRan: true);
            }
            catch (Exception ex) when (ex is not OutOfMemoryException)
            {
                // Not every constructor can be called from the file. The next way may still work; if it doesn't, this
                // is the more useful explanation.
                reason = ex;
            }
        }

        try
        {
            if (WithoutArguments(type) is { } created) return new CreatedModel(created, constructorRan: true);
        }
        catch (TargetInvocationException ex)
        {
            throw CannotCreate(type, ex.InnerException ?? ex);
        }

        // The constructor never runs, so this is limited to our own types: what a custom model expects is unknown.
        if (fromOldFile && type.Assembly == typeof(ModelCreation).Assembly)
        {
#if AIDN_LEGACY_TFM
            var blank = FormatterServices.GetUninitializedObject(type);
#else
            var blank = RuntimeHelpers.GetUninitializedObject(type);
#endif
            return new CreatedModel((IModelSerializer)blank, constructorRan: false);
        }

        throw CannotCreate(type, reason);
    }

    private static Type Close(Type modelType, Type numericType)
    {
        if (!modelType.IsGenericTypeDefinition) return modelType;
        try
        {
            return modelType.MakeGenericType(numericType);
        }
        catch (ArgumentException ex)
        {
            throw new InvalidOperationException(
                $"Cannot close generic type '{modelType.Name}' with type argument '{numericType.Name}'. " +
                "The type parameter may have constraints that are not satisfied.", ex);
        }
    }

    private static IModelSerializer FromSkeleton(JObject skeleton, Type type)
    {
        // The type is settled; what is left are the constructor arguments, whose own type names the binder checks.
        var arguments = (JObject)skeleton.DeepClone();
        arguments.Remove(TypeMember);
        arguments.Remove(ModelConstructorArguments.Member);
        var serializer = JsonSerializer.Create(new JsonSerializerSettings
        {
            TypeNameHandling = TypeNameHandling.Auto,
            SerializationBinder = new SafeSerializationBinder(),
            Converters = JsonConverterRegistry.GetAllConverters(),
            ContractResolver = new AiModelResultContractResolver()
        });
        return arguments.ToObject(type, serializer) as IModelSerializer
            ?? throw new JsonSerializationException($"The file holds no {type.Name}.");
    }

    // RidgeRegression(options = null, regularization = null) counts as needing no arguments: the constructor with the
    // fewest parameters wins, and an omitted one takes its declared default.
    private static IModelSerializer? WithoutArguments(Type type)
    {
        if (type.IsAbstract) return null;
        var constructor = type.GetConstructors(BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Instance)
            .Where(candidate => candidate.GetParameters().All(parameter => parameter.IsOptional))
            .OrderBy(candidate => candidate.GetParameters().Length)
            .FirstOrDefault();
        return constructor?.Invoke(constructor.GetParameters().Select(OptionalArgument).ToArray()) as IModelSerializer;
    }

    // The value an omitted optional argument takes: its declared default, or default(T) when the default is
    // not representable in metadata (DBNull/Missing), which C# only allows for null / default(struct).
    private static object? OptionalArgument(ParameterInfo parameter)
    {
        object? value = parameter.DefaultValue;
        if (value is DBNull || value == Type.Missing)
        {
            return parameter.ParameterType.IsValueType ? Activator.CreateInstance(parameter.ParameterType) : null;
        }

        return value;
    }

    // On the meta-learning path the best solution is another object than the model the header names.
    private static bool Describes(JObject skeleton, Type type)
    {
        if (skeleton.Value<string>(TypeMember) is not { Length: > 0 } name) return false;
        var definition = type.IsGenericType ? type.GetGenericTypeDefinition() : type;
        // Without the type arguments: their assembly names differ between versions of .NET.
        return string.Equals(SplitTypeName(name).TypeName.Split('[')[0], definition.FullName, StringComparison.Ordinal);
    }

    /// <summary>Splits "Name`1[[Argument, Assembly]], Assembly" at the comma outside the brackets.</summary>
    private static (string TypeName, string? AssemblyName) SplitTypeName(string name)
    {
        int depth = 0;
        for (int i = 0; i < name.Length; i++)
        {
            if (name[i] == '[') depth++;
            else if (name[i] == ']') depth--;
            else if (name[i] == ',' && depth == 0) return (name.Substring(0, i).Trim(), name.Substring(i + 1).Trim());
        }

        return (name.Trim(), null);
    }

    private static string ShortName(string typeName)
    {
        string definition = typeName.Split('[')[0];
        return definition.Substring(definition.LastIndexOf('.') + 1);
    }

    internal static InvalidOperationException CannotCreate(Type type, Exception? reason) => new(
        $"Cannot create the saved model '{type.Name}' without more information" +
        (reason is null ? ". " : $": {reason.Message} ") + FactoryAdvice, reason);

    private const string FactoryAdvice =
        "Load the file with LoadModel(path, modelFactory) of AiModelBuilder or AiModelResult, where modelFactory creates " +
        "the model as it was created for training.";

    /// <summary>An empty model for a saved file, and whether its constructor ran.</summary>
    internal sealed class CreatedModel
    {
        private readonly bool _constructorRan;

        internal CreatedModel(IModelSerializer model, bool constructorRan)
        {
            Model = model;
            _constructorRan = constructorRan;
        }

        internal IModelSerializer Model { get; }

        /// <summary>Lets <paramref name="restore"/> read the saved state into the model.</summary>
        internal void Restore(Action<IModelSerializer> restore)
        {
            try
            {
                // The licence was checked before the file was read. A network also takes over its saved architecture.
                using (ModelPersistenceGuard.InternalOperation())
                using (SerializedArchitectureAdoption.Begin())
                {
                    restore(Model);
                }
            }
            catch (Exception ex) when (!_constructorRan && ex is not OutOfMemoryException)
            {
                throw CannotCreate(Model.GetType(), ex);
            }
        }
    }
}
