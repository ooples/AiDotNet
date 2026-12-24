using System.Collections.Concurrent;
using System.IO;
using System.Reflection;
using System.Runtime.CompilerServices;
#if AIDN_LEGACY_TFM
using System.Runtime.Serialization;
#endif
using AiDotNet.Interfaces;

namespace AiDotNet.Helpers;

/// <summary>
/// A registry that maps model type names to their .NET types, enabling automatic model discovery and instantiation.
/// </summary>
/// <remarks>
/// <b>For Beginners:</b> When you save a model to a file, the file header includes the model's type name
/// (e.g., "ConvolutionalNeuralNetwork`1"). When you later want to load that file, the registry
/// looks up this name to find the correct .NET type so it can create an instance and deserialize into it.
///
/// The registry automatically discovers all model types in the AiDotNet assembly at startup.
/// External plugins can register additional types using the <see cref="Register"/> method.
///
/// This follows the same pattern as <see cref="DeserializationHelper"/> which auto-discovers layer types.
/// </remarks>
internal static class ModelTypeRegistry
{
    private static readonly ConcurrentDictionary<string, Type> TypesByName = new(StringComparer.OrdinalIgnoreCase);
    private static readonly ConcurrentDictionary<string, Type> TypesByQualifiedName = new(StringComparer.OrdinalIgnoreCase);
    private static readonly ConcurrentDictionary<string, Func<Type, IModelSerializer>> Factories = new(StringComparer.OrdinalIgnoreCase);

    // Models that no longer exist, and what to use instead.
    private static readonly Dictionary<string, string> Removed = new(StringComparer.Ordinal)
    {
        ["AiDotNet.Regression.MultinomialLogisticRegression`1"] = "LogisticRegression, which now handles any number of classes",
    };

    /// <summary>
    /// Explains that the model a file names was removed, or returns null when it was not.
    /// </summary>
    /// <param name="typeName">The type's name, with or without its namespace, type arguments and assembly.</param>
    /// <param name="assemblyName">The outer assembly from the serialization binder, if supplied.</param>
    /// <param name="allowShortName">Only a registry lookup may omit the namespace.</param>
    internal static string? ExplainRemoved(string? typeName, string? assemblyName = null, bool allowShortName = true)
    {
        string text = (typeName ?? string.Empty).Trim();
        // Commas inside a constructed generic belong to its arguments.
        int separator = text.IndexOf(',', text.LastIndexOf(']') + 1);
        if (separator >= 0)
        {
            assemblyName ??= text.Substring(separator + 1);
            text = text.Substring(0, separator);
        }
        if (assemblyName is not null && !string.Equals(assemblyName.Split(',')[0].Trim(),
            typeof(ModelTypeRegistry).Assembly.GetName().Name, StringComparison.OrdinalIgnoreCase)) return null;

        string name = text.Split('[')[0].Trim();
        if (allowShortName && name.IndexOf('.') < 0) name = "AiDotNet.Regression." + name;
        if (!Removed.TryGetValue(name, out string? replacement)) return null;
        string shortName = name.Substring(name.LastIndexOf('.') + 1).Split('`')[0];
        return $"The file holds a {shortName}, which was removed, and it cannot be converted. Train a new model with {replacement}.";
    }

    static ModelTypeRegistry()
    {
        DiscoverModelTypes(Assembly.GetExecutingAssembly());
    }

    /// <summary>
    /// Discovers and registers all non-abstract types implementing IModelSerializer from the given assembly.
    /// </summary>
    private static void DiscoverModelTypes(Assembly assembly)
    {
        try
        {
            var modelTypes = assembly.GetTypes()
                .Where(t => !t.IsAbstract && !t.IsInterface &&
                            t.GetInterfaces().Any(i =>
                                i == typeof(IModelSerializer) ||
                                (i.IsGenericType && i.GetGenericTypeDefinition() == typeof(IModelSerializer))));

            foreach (var type in modelTypes)
            {
                string name = type.Name;
                TypesByName.TryAdd(name, type);

                string qualifiedName = type.AssemblyQualifiedName ?? type.FullName ?? name;
                TypesByQualifiedName.TryAdd(qualifiedName, type);

                // Also register the FullName for more robust matching
                if (type.FullName is not null && type.FullName != qualifiedName)
                {
                    TypesByQualifiedName.TryAdd(type.FullName, type);
                }
            }
        }
        catch (ReflectionTypeLoadException ex)
        {
            // Process the types that DID load successfully
            var loadedTypes = ex.Types
                .Where(t => t is not null &&
                            !t.IsAbstract && !t.IsInterface &&
                            t.GetInterfaces().Any(i =>
                                i == typeof(IModelSerializer) ||
                                (i.IsGenericType && i.GetGenericTypeDefinition() == typeof(IModelSerializer))));

            foreach (var type in loadedTypes)
            {
                if (type is null) continue;
                string name = type.Name;
                TypesByName.TryAdd(name, type);

                string qualifiedName = type.AssemblyQualifiedName ?? type.FullName ?? name;
                TypesByQualifiedName.TryAdd(qualifiedName, type);

                if (type.FullName is not null && type.FullName != qualifiedName)
                {
                    TypesByQualifiedName.TryAdd(type.FullName, type);
                }
            }
        }
    }

    /// <summary>
    /// Registers an external model type by name.
    /// </summary>
    /// <param name="name">The short type name to register (e.g., "MyCustomModel`1").</param>
    /// <param name="type">The .NET type of the model. Must implement IModelSerializer.</param>
    public static void Register(string name, Type type)
    {
        if (string.IsNullOrWhiteSpace(name))
        {
            throw new ArgumentException("Name cannot be null or empty.", nameof(name));
        }

        if (type is null)
        {
            throw new ArgumentNullException(nameof(type));
        }

        bool implementsSerializer = type.GetInterfaces().Any(i =>
            i == typeof(IModelSerializer) ||
            (i.IsGenericType && i.GetGenericTypeDefinition() == typeof(IModelSerializer)));

        if (!implementsSerializer && !type.IsGenericTypeDefinition)
        {
            throw new ArgumentException(
                $"Type '{type.FullName}' does not implement IModelSerializer.", nameof(type));
        }

        TypesByName[name] = type;

        string qualifiedName = type.AssemblyQualifiedName ?? type.FullName ?? name;
        TypesByQualifiedName[qualifiedName] = type;

        // Also register by FullName for consistency with DiscoverModelTypes
        if (type.FullName is not null && type.FullName != qualifiedName)
        {
            TypesByQualifiedName[type.FullName] = type;
        }
    }

    /// <summary>
    /// Registers a factory delegate for creating model instances that require complex construction.
    /// </summary>
    /// <param name="name">The short type name to associate with this factory.</param>
    /// <param name="factory">
    /// A factory that takes the closed generic type (e.g., ConvolutionalNeuralNetwork&lt;double&gt;)
    /// and returns an IModelSerializer instance.
    /// </param>
    public static void RegisterFactory(string name, Func<Type, IModelSerializer>? factory)
    {
        if (string.IsNullOrWhiteSpace(name))
        {
            throw new ArgumentException("Name cannot be null or empty.", nameof(name));
        }

        if (factory is null)
        {
            // Passing null removes the factory registration (useful for test cleanup)
            Factories.TryRemove(name, out _);
            return;
        }

        Factories[name] = factory;
    }

    /// <summary>
    /// Discovers model types from an external assembly, useful for plugin scenarios.
    /// </summary>
    /// <param name="assembly">The assembly to scan for model types.</param>
    public static void RegisterAssembly(Assembly assembly)
    {
        if (assembly is null)
        {
            throw new ArgumentNullException(nameof(assembly));
        }

        DiscoverModelTypes(assembly);
    }

    /// <summary>
    /// Resolves a model type by its short name or assembly-qualified name.
    /// </summary>
    /// <param name="typeName">The short type name (e.g., "ConvolutionalNeuralNetwork`1").</param>
    /// <param name="assemblyQualifiedName">Optional assembly-qualified name for fallback resolution.</param>
    /// <returns>The resolved Type, or null if no matching type was found.</returns>
    public static Type? Resolve(string typeName, string? assemblyQualifiedName = null)
    {
        if (string.IsNullOrWhiteSpace(typeName))
        {
            return null;
        }

        // Try short name first (most common case)
        if (TypesByName.TryGetValue(typeName, out var type))
        {
            return type;
        }

        // Try assembly-qualified name as fallback
        if (assemblyQualifiedName is not null && !string.IsNullOrWhiteSpace(assemblyQualifiedName))
        {
            string qualifiedKey = assemblyQualifiedName;
            if (TypesByQualifiedName.TryGetValue(qualifiedKey, out type))
            {
                return type;
            }

            // Last resort: try Type.GetType with the assembly-qualified name
            type = Type.GetType(qualifiedKey, throwOnError: false);
            if (type is not null)
            {
                // Only cache by qualified name to prevent a malformed header from
                // permanently aliasing an unrelated short name in the process-wide registry.
                TypesByQualifiedName.TryAdd(qualifiedKey, type);

                // Only cache by short name if the resolved type's Name actually matches
                if (string.Equals(type.Name, typeName, StringComparison.OrdinalIgnoreCase))
                {
                    TypesByName.TryAdd(typeName, type);
                }

                return type;
            }
        }

        return ReplacedModelTypes.Find(assemblyQualifiedName);
    }

    // An explicit factory (including a registered alias) takes precedence over saved constructor metadata.
    private static Func<Type, IModelSerializer>? FindFactory(Type modelType)
    {
        if (Factories.TryGetValue(modelType.Name, out var factory)) return factory;
        var definition = modelType.IsGenericType ? modelType.GetGenericTypeDefinition() : modelType;
        foreach (var entry in TypesByName)
        {
            if ((entry.Value == modelType || entry.Value == definition)
                && Factories.TryGetValue(entry.Key, out factory)) return factory;
        }
        return null;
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

    /// <summary>
    /// Creates the instance a saved payload is restored into: a network the way its file says it was constructed,
    /// anything else as <see cref="CreateInstance{T}(Type)"/> does.
    /// </summary>
    /// <exception cref="InvalidOperationException">The network was built with something a file cannot hold.</exception>
    public static IModelSerializer CreateInstance<T>(Type openGenericType, Stream payload)
    {
        if (openGenericType is null) throw new ArgumentNullException(nameof(openGenericType));
        if (payload is null) throw new ArgumentNullException(nameof(payload));

        var type = openGenericType.IsGenericTypeDefinition && openGenericType.GetGenericArguments().Length == 1
            ? openGenericType.MakeGenericType(typeof(T))
            : openGenericType;
        if (!typeof(AiDotNet.NeuralNetworks.NeuralNetworkBase<T>).IsAssignableFrom(type)
            || FindFactory(openGenericType) is not null
            || AiDotNet.Models.ModelStateEnvelope.FindEntry(payload, AiDotNet.Models.ModelStateEnvelope.ConstructionEntry) is not { } record)
        {
            return CreateInstance<T>(openGenericType);
        }

        using var buffer = new MemoryStream(record);
        using var reader = new BinaryReader(buffer);
        return (IModelSerializer?)AiDotNet.Models.CloneEngine.ReadConstruction(reader, type) ?? CreateInstance<T>(openGenericType);
    }

    /// <summary>
    /// Creates an instance of the given model type, closing the generic with the specified numeric type T.
    /// </summary>
    /// <typeparam name="T">The numeric type to use (e.g., double, float).</typeparam>
    /// <param name="openGenericType">
    /// The open generic type from the registry (e.g., typeof(ConvolutionalNeuralNetwork&lt;&gt;)).
    /// If the type is already closed, it is used directly.
    /// </param>
    /// <returns>An IModelSerializer instance ready for deserialization.</returns>
    /// <exception cref="InvalidOperationException">Thrown when the instance cannot be created.</exception>
    public static IModelSerializer CreateInstance<T>(Type openGenericType)
        => CreateModel(openGenericType, CloseModelType<T>(openGenericType));

    /// <summary>Restores an embedded model by its exact registered full name. A checkpoint cannot
    /// request assembly loading, select an alias or run a constructor outside the expected family.</summary>
    internal static TModel CreateRegistered<T, TModel>(string fullName) where TModel : class, IModelSerializer
    {
        if (string.IsNullOrWhiteSpace(fullName) ||
            !TypesByQualifiedName.TryGetValue(fullName, out var registered) ||
            !string.Equals(registered.FullName, fullName, StringComparison.Ordinal))
            throw new InvalidDataException($"The saved model holds a {fullName}, which is not a known model type.");

        Type closed = CloseModelType<T>(registered);
        if (!typeof(TModel).IsAssignableFrom(closed))
            throw new InvalidDataException($"The saved model holds a {fullName}, which is not a {typeof(TModel).Name}.");

        if (CreateModel(registered, closed) is not TModel model || model.GetType() != closed)
            throw new InvalidDataException($"The model factory did not return the saved type {fullName}.");
        return model;
    }

    private static Type CloseModelType<T>(Type openGenericType)
    {
        if (openGenericType is null)
        {
            throw new ArgumentNullException(nameof(openGenericType));
        }

        // Close the generic type if needed
        Type closedType;
        if (openGenericType.IsGenericTypeDefinition)
        {
            try
            {
                closedType = openGenericType.MakeGenericType(typeof(T));
            }
            catch (ArgumentException ex)
            {
                throw new InvalidOperationException(
                    $"Cannot close generic type '{openGenericType.Name}' with type argument '{typeof(T).Name}'. " +
                    "The type parameter may have constraints that are not satisfied.", ex);
            }
        }
        else
        {
            closedType = openGenericType;
        }

        // Only model types are ever constructed: the type name comes from a model file header, and a
        // constructor of an arbitrary type must not run for it.
        if (!typeof(IModelSerializer).IsAssignableFrom(closedType))
        {
            throw new InvalidOperationException(
                $"Type '{closedType.FullName}' does not implement IModelSerializer. " +
                "Ensure the type is a valid AiDotNet model.");
        }

        return closedType;
    }

    private static IModelSerializer CreateModel(Type openGenericType, Type closedType)
    {
        // Strategy 1: the registered factory.
        if (FindFactory(openGenericType) is { } factory)
        {
            var factoryResult = factory(closedType);
            if (factoryResult is not null)
            {
                return factoryResult;
            }
        }

        // Strategy 2: Try parameterless constructor
        var ctor = closedType.GetConstructor(
            BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Instance,
            null, Type.EmptyTypes, null);

        if (ctor is not null)
        {
            var instance = ctor.Invoke(null);
            if (instance is IModelSerializer serializer)
            {
                return serializer;
            }
        }

        // Strategy 2b: a constructor whose parameters are ALL optional (e.g. RidgeRegression(options = null,
        // regularization = null)). GetConstructor(Type.EmptyTypes) does not match it, and skipping it falls
        // through to an uninitialized object whose field initializers never ran (a null state registry, so
        // Deserialize throws). Prefer the constructor with the fewest parameters.
        ConstructorInfo? optionalCtor = null;
        foreach (var candidate in closedType.GetConstructors(BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Instance))
        {
            var parameters = candidate.GetParameters();
            if (parameters.Length == 0 || !Array.TrueForAll(parameters, p => p.IsOptional)) continue;
            if (optionalCtor is null || parameters.Length < optionalCtor.GetParameters().Length) optionalCtor = candidate;
        }

        if (optionalCtor is not null)
        {
            var parameters = optionalCtor.GetParameters();
            var args = new object?[parameters.Length];
            for (int i = 0; i < parameters.Length; i++)
            {
                args[i] = OptionalArgument(parameters[i]);
            }

            if (optionalCtor.Invoke(args) is IModelSerializer optionalSerializer)
            {
                return optionalSerializer;
            }
        }

        // Strategy 3: Create uninitialized object (no constructor called)
        // Deserialize() will populate all state. This works because Deserialize()
        // is designed to fully reconstruct the model from serialized bytes.
        try
        {
#if AIDN_LEGACY_TFM
            var uninitializedObj = FormatterServices.GetUninitializedObject(closedType);
#else
            var uninitializedObj = RuntimeHelpers.GetUninitializedObject(closedType);
#endif
            if (uninitializedObj is IModelSerializer uninitializedSerializer)
            {
                return uninitializedSerializer;
            }
        }
        catch (Exception ex)
        {
            throw new InvalidOperationException(
                $"Failed to create an instance of '{closedType.FullName}'. " +
                "The type must have either a parameterless constructor, a registered factory, " +
                "or support uninitialized object creation.", ex);
        }

        throw new InvalidOperationException(
            $"Type '{closedType.FullName}' does not implement IModelSerializer. " +
            "Ensure the type is a valid AiDotNet model.");
    }

    /// <summary>
    /// Gets the number of registered model types.
    /// </summary>
    public static int RegisteredTypeCount => TypesByName.Count;

    /// <summary>
    /// Gets all registered type names for diagnostic purposes.
    /// </summary>
    public static IReadOnlyCollection<string> RegisteredTypeNames => TypesByName.Keys.ToList().AsReadOnly();
}
