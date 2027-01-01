global using System.Reflection;
using System.Collections.Concurrent;
using AiDotNet.NeuralNetworks.Layers.SSM;

namespace AiDotNet.Helpers;

public static class DeserializationHelper
{

    /// <summary>
    /// Structured marker exception thrown by an explicit-branch constructor
    /// lookup when the expected constructor signature is not present on the
    /// concrete layer type (typically because the layer was refactored away
    /// from that signature). The outer try/catch in
    /// <see cref="CreateLayerFromType{T}"/> uses this as the trigger to fall
    /// through to <see cref="TryConstructByMatchingMetadata{T}"/>. Replaces
    /// the brittle <c>ex.Message.StartsWith("Cannot find ")</c> convention.
    /// </summary>
    private sealed class MissingLayerCtorException : InvalidOperationException
    {
        public MissingLayerCtorException(string message) : base(message) { }
    }

    /// <summary>
    /// Defensive fallback: returns true when an InvalidOperationException's
    /// message matches the legacy "Cannot find &lt;layer name&gt; constructor"
    /// convention. As of #1239 every in-tree "Cannot find ... constructor"
    /// throw site in this file has migrated to
    /// <see cref="MissingLayerCtorException"/> (which inherits from
    /// InvalidOperationException, so existing catch blocks keep working),
    /// but this helper stays in place to handle third-party serialization
    /// paths or test-only layer types that might still surface the legacy
    /// form. Kept narrowly scoped to avoid swallowing unrelated
    /// InvalidOperationExceptions.
    /// </summary>
    private static bool IsMissingCtorMessage(string message)
    {
        return message.StartsWith("Cannot find ", StringComparison.Ordinal)
            && message.Contains("constructor", StringComparison.Ordinal);
    }

    // Fast O(1) cache populated by direct Assembly.GetType lookups without scanning every type in AiDotNet.dll.
    private static readonly ConcurrentDictionary<string, Type> FastLayerTypes = new(StringComparer.Ordinal);

    // Reading the lightweight construction flags during normal inference must not discover every layer type.
    // Full assembly discovery is reserved as a fallback for legacy short names (no namespace).
    private static readonly Lazy<ConcurrentDictionary<string, Type>> LayerTypeRegistry = new(DiscoverLayerTypes);
    private static ConcurrentDictionary<string, Type> LayerTypes => LayerTypeRegistry.Value;

    private static ConcurrentDictionary<string, Type> DiscoverLayerTypes()
    {
        // Automatically discover and register all ILayer<T> implementations.
        //
        // GetTypes() THROWS ReflectionTypeLoadException when individual types cannot be loaded, and
        // its partial results silently omit exactly those. A layer dropped that way is indis-
        // tinguishable, later, from one that was never written: CreateLayerFromType reports it as
        // "not supported for deserialization", which sends the reader looking for a missing
        // registration instead of a missing dependency. Catch it, keep what did load, and say what
        // did not -- the same reason every other silent skip in this work was made loud.
        Type[] discovered;
        try
        {
            discovered = Assembly.GetExecutingAssembly().GetTypes();
        }
        catch (ReflectionTypeLoadException ex)
        {
            discovered = ex.Types.OfType<Type>().ToArray();

            var unloadable = (ex.LoaderExceptions ?? Array.Empty<Exception?>())
                .Where(e => e is not null)
                .Select(e => (e ?? throw new InvalidOperationException("e is null where it is required.")).Message)
                .Distinct(StringComparer.Ordinal)
                .Take(5)
                .ToArray();

            System.Diagnostics.Trace.TraceError(
                "Layer discovery could not load every type in the assembly, so any layer among them "
                + "will later be reported as 'not supported for deserialization' when the real cause "
                + "is a load failure. First load errors: "
                + (unloadable.Length == 0 ? "(none reported)" : string.Join(" | ", unloadable)));
        }

        var layerTypes = discovered
            .Where(t => !t.IsAbstract && t.GetInterfaces()
                .Any(i => i.IsGenericType && i.GetGenericTypeDefinition() == typeof(ILayer<>)));

        var registry = new ConcurrentDictionary<string, Type>();
        foreach (var type in layerTypes)
        {
            // Key by the full, namespace-qualified name so layers that share a
            // short name across namespaces each get a distinct, resolvable
            // identity — e.g. AiDotNet.PointCloud.Layers.MaxPoolingLayer`1 vs
            // AiDotNet.NeuralNetworks.Layers.MaxPoolingLayer`1. Keyed only by
            // type.Name, the second registration silently overwrote the first, so
            // one of the two was unreachable and any model using it failed to
            // clone/deserialize ("MaxPooling requires 3D [C,H,W]" when the point
            // cloud layer was rebuilt as the image one).
            if (type.FullName is { } fullName)
            {
                registry[fullName] = type;
            }

            // The short name is still registered for backward compatibility with
            // models serialized before full names were written. For a colliding
            // short name this entry stays ambiguous (last registration wins, as
            // before) — full names are what resolve it going forward.
            registry[type.Name] = type;
        }
        return registry;
    }

    /// <summary>
    /// Creates a layer of the specified type during deserialization.
    /// </summary>
    /// <typeparam name="T">The numeric type used in the neural network.</typeparam>
    /// <param name="layerType">The type name of the layer to create.</param>
    /// <param name="inputShape">The input shape of the layer.</param>
    /// <param name="outputShape">The output shape of the layer.</param>
    /// <param name="additionalParams">Additional parameters needed for layer creation.</param>
    /// <returns>A new layer instance of the specified type.</returns>
    /// <remarks>
    /// <para>
    /// This method creates a new layer instance based on its type name and the specified input and output shapes.
    /// It uses reflection to dynamically create instances of layer types, allowing for easy addition of new layer types.
    /// Additional parameters can be provided for layers that require more information during instantiation.
    /// </para>
    /// <para><b>For Beginners:</b> This method is like a factory that can create any type of layer in our network.
    /// 
    /// When loading a saved network:
    /// - We need to recreate each layer with the correct settings
    /// - This method looks up how to create each type of layer
    /// - It sets up the layer with the right input and output sizes
    /// - For some layers, it uses extra information to set them up correctly
    /// 
    /// This design makes it easy to add new types of layers in the future without changing this method.
    /// </para>
    /// </remarks>
    /// <summary>
    /// Resolves a layer type that is not one of AiDotNet's own by its full name across the loaded assemblies, and
    /// caches it. Discovery scans only this assembly, so a model containing a layer defined anywhere else - a user's
    /// custom layer - could not be deep-copied or deserialized ("not supported for deserialization"), which also broke
    /// every optimizer that snapshots the model each epoch. Only full names resolve: a short name is ambiguous across
    /// assemblies.
    /// </summary>
    private static bool TryResolveLayerTypeFromLoadedAssemblies(string layerType, out Type? type)
    {
        type = null;
        if (string.IsNullOrEmpty(layerType) || layerType.IndexOf('.') < 0) return false;

        // "Full.Name, AssemblyName" - what Serialize writes for a layer defined outside AiDotNet. Resolve it in that
        // assembly only, so a same-named layer in another assembly (or in AiDotNet) can never be substituted.
        int comma = layerType.IndexOf(',');
        if (comma > 0)
        {
            string fullName = layerType.Substring(0, comma).Trim();
            string assemblyName = layerType.Substring(comma + 1).Trim();
            foreach (var assembly in AppDomain.CurrentDomain.GetAssemblies())
            {
                if (assembly.IsDynamic
                    || !string.Equals(assembly.GetName().Name, assemblyName, StringComparison.Ordinal)) continue;
                var candidate = TryGetLayerType(assembly, fullName);
                if (candidate is null) continue;
                type = FastLayerTypes.GetOrAdd(layerType, candidate);
                return true;
            }

            // Not loaded yet: load it by name, since a record naming one assembly may resolve ONLY there. Any
            // other assembly defining the same full name is exactly the substitution this identity exists to stop.
            System.Reflection.Assembly? named = null;
            try { named = System.Reflection.Assembly.Load(new System.Reflection.AssemblyName(assemblyName)); }
            // Not found or not loadable: reported below as "cannot be found".
            catch (System.IO.IOException) { named = null; }
            catch (BadImageFormatException) { named = null; }
            var fromNamed = named is null ? null : TryGetLayerType(named, fullName);
            if (fromNamed is null)
            {
                throw new NotSupportedException(
                    $"Layer type {fullName} was saved from assembly '{assemblyName}', which "
                    + (named is null ? "cannot be found" : "does not define it")
                    + ". Load that assembly before deserializing; a same-named type from another assembly is not substituted.");
            }
            type = FastLayerTypes.GetOrAdd(layerType, fromNamed);
            return true;
        }

        // A bare full name (records written before assembly identity was saved). Collect every match rather than
        // taking the first: two loaded assemblies defining the same full name would otherwise rebuild the layer as
        // whichever happened to load first.
        Type? found = null;
        foreach (var assembly in AppDomain.CurrentDomain.GetAssemblies())
        {
            if (assembly.IsDynamic) continue;
            var candidate = TryGetLayerType(assembly, layerType);
            if (candidate is null) continue;
            if (found is not null && found != candidate)
            {
                throw new NotSupportedException(
                    $"Layer type {layerType} is defined in more than one loaded assembly ({found.Assembly.GetName().Name} "
                    + $"and {candidate.Assembly.GetName().Name}); the saved model does not record which one it used. "
                    + "Re-save the model with this version to record the assembly.");
            }
            found = candidate;
        }

        if (found is null) return false;
        type = FastLayerTypes.GetOrAdd(layerType, found);
        return true;
    }

    /// <summary>The concrete <see cref="ILayer{T}"/> type <paramref name="fullName"/> names in <paramref name="assembly"/>, or null.</summary>
    private static bool TryResolveLayerTypeFast(string layerType, out Type? type)
    {
        if (FastLayerTypes.TryGetValue(layerType, out type))
            return true;

        if (!string.IsNullOrEmpty(layerType) && layerType.IndexOf('.') >= 0)
        {
            if (layerType.IndexOf(',') < 0)
            {
                var candidate = TryGetLayerType(typeof(DeserializationHelper).Assembly, layerType);
                if (candidate is not null)
                {
                    type = FastLayerTypes.GetOrAdd(layerType, candidate);
                    return true;
                }
            }

            if (TryResolveLayerTypeFromLoadedAssemblies(layerType, out type))
                return true;
        }

        type = null;
        return false;
    }

    private static Type? TryGetLayerType(System.Reflection.Assembly assembly, string fullName)
    {
        Type? candidate;
        try { candidate = assembly.GetType(fullName, throwOnError: false); }
        catch (Exception) { return null; }
        if (candidate is null || candidate.IsAbstract) return null;
        bool isLayer = candidate.GetInterfaces()
            .Any(i => i.IsGenericType && i.GetGenericTypeDefinition() == typeof(ILayer<>));
        return isLayer ? candidate : null;
    }

    /// <summary>
    /// The layer-type identity <c>Serialize</c> writes: the generic definition's full name, plus the assembly's simple
    /// name for a layer defined outside AiDotNet. The simple name (no version) keeps a user's model loadable after
    /// they bump their assembly version, while still telling apart same-named layers in different assemblies.
    /// </summary>
    internal static string GetLayerTypeIdentity(Type layerDefinitionType)
    {
        // FullName is null only for a generic parameter or an open constructed type; fall back to the simple name.
        string? qualified = layerDefinitionType.FullName;
        string fullName = qualified is null ? layerDefinitionType.Name : qualified;
        if (layerDefinitionType.Assembly == typeof(DeserializationHelper).Assembly) return fullName;
        string? assemblyName = layerDefinitionType.Assembly.GetName().Name;
        return string.IsNullOrEmpty(assemblyName) ? fullName : fullName + ", " + assemblyName;
    }

    public static ILayer<T> CreateLayerFromType<T>(string layerType, int[] inputShape, int[] outputShape, Dictionary<string, object>? additionalParams = null)
    {
        // The depth tells PreResolveLazyShape which layer is the one being restored: a composite's constructor can build
        // its sub-layers through this method too, and only the outermost layer receives the saved parameter vector.
        t_layerBuildDepth++;
        try
        {
            return CreateLayerFromTypeCore<T>(layerType, inputShape, outputShape, additionalParams);
        }
        finally
        {
            t_layerBuildDepth--;
        }
    }

    [ThreadStatic]
    private static int t_layerBuildDepth;

    private static ILayer<T> CreateLayerFromTypeCore<T>(string layerType, int[] inputShape, int[] outputShape, Dictionary<string, object>? additionalParams)
    {
        // Allow layerType to contain serialized constructor metadata, e.g. "MultiHeadAttentionLayer;HeadCount=8".
        if (TryParseLayerTypeIdentifier(layerType, out var parsedTypeName, out var parsedParams))
        {
            layerType = parsedTypeName;
            additionalParams = MergeParams(additionalParams, parsedParams);
        }

        if (!TryResolveLayerTypeFast(layerType, out Type? openGenericType)
            && !LayerTypes.TryGetValue(layerType, out openGenericType)
            && !TryResolveLayerTypeFromLoadedAssemblies(layerType, out openGenericType))
        {
            throw new NotSupportedException($"Layer type {layerType} is not supported for deserialization.");
        }

        if (openGenericType == null)
        {
            throw new InvalidOperationException($"Type for layer {layerType} was registered as null.");
        }

        // Determine if this is a shape-agnostic layer (layers that don't require specific input shapes)
        // These layers adapt to whatever input shape they receive at runtime
        Type genericDefForValidation = openGenericType.IsGenericTypeDefinition
            ? openGenericType
            : (openGenericType.IsGenericType ? openGenericType.GetGenericTypeDefinition() : openGenericType);

        bool isShapeAgnosticLayer = genericDefForValidation == typeof(AiDotNet.NeuralNetworks.Layers.DropoutLayer<>);

        // A GRU saved before ResetAfter existed applied the reset gate before the recurrent product. The generated
        // factory below fills an absent constructor argument with the constructor's default (reset-after), and it
        // accepts any metadata that names the hidden size, so the legacy placement has to be stated here: left to
        // CreateGRULayer's fallback it was never reached, and such a checkpoint loaded as a different recurrence.
        if (genericDefForValidation == typeof(GRULayer<>)
            && (additionalParams is null
                || !additionalParams.Keys.Any(key => string.Equals(key, "ResetAfter", StringComparison.OrdinalIgnoreCase))))
        {
            additionalParams = additionalParams is null
                ? new Dictionary<string, object>()
                : new Dictionary<string, object>(additionalParams, additionalParams.Comparer);
            additionalParams["ResetAfter"] = bool.FalseString;
        }

        // Rebuild from saved constructor state when the layer declares it via [LayerState]. This
        // calls the layer's real constructor with the values it was originally given, so nothing is
        // inferred from inputShape -- which is what let a dynamic (-1) axis reach a constructor and
        // fail with "Shape dimension 0 must be non-negative".
        if (AiDotNet.Serialization.GeneratedLayerFactories<T>.TryCreate(
                genericDefForValidation,
                new AiDotNet.Serialization.LayerStateBag(additionalParams, layerType),
                TryRestoreActivation<T>(additionalParams),
                TryRestoreVectorActivation<T>(additionalParams),
                out var generatedLayer))
        {
            // [LayerState] reconstructs constructor arguments, but some layers also have
            // behavior-affecting post-construction configuration. Restore it before returning;
            // otherwise the generated factory bypasses the explicit legacy branches below.
            // THE SAME LAZY PRE-RESOLVE THE OTHER PATHS GET. Returning straight from here bypassed
            // the block at the end of this method, so a lazy layer rebuilt through
            // GeneratedLayerFactories stayed unresolved: SetParameters then received a layer whose
            // ParameterCount is 0 and rejected the saved vector. The generated path is now the
            // majority path, which makes this the common case rather than an edge one.
            // Pattern-matched rather than cast: TryCreate's out parameter is now `object?`, so the
            // cast would be the compiler pointing at a real hole. A factory that returned true
            // while handing back null, or something that is not an ILayer<T>, is a generator bug
            // and saying so beats a NullReferenceException three frames away.
            if (generatedLayer is not ILayer<T> generatedAsLayer)
            {
                throw new InvalidOperationException(
                    $"The generated factory for '{layerType}' reported success but produced "
                        + (generatedLayer is null
                            ? "null."
                            : $"a {generatedLayer.GetType().Name}, which is not an ILayer<{typeof(T).Name}>."));
            }

            RestorePostConstructionConfiguration(generatedAsLayer, additionalParams);
            PreResolveLazyShape(generatedAsLayer, inputShape);

            return generatedAsLayer;
        }

        // Reached only when the generated factory declined, which it does when a [LayerState] key is
        // absent. A checkpoint written before the choice functions existed carries no
        // "choiceFunction" key and was trained with softmax feature choice and sigmoid splits, so it
        // is rebuilt with those and master's optional-argument defaults. With the key present, the
        // generated factory could only have declined over a missing architectural key: a damaged file.
        //
        // This has to run BEFORE the registry tier below. The registry's reflection fallback matches
        // constructor parameters to saved keys by name and fills the rest from declared defaults, so
        // it rebuilds a legacy checkpoint through the (depth, outputDim, initScale) convenience
        // constructor, whose choice function is Entmax15: the saved weights load without error and
        // the layer computes something else.
        if (genericDefForValidation == typeof(ObliviousDecisionTreeLayer<>))
        {
            var state = new AiDotNet.Serialization.LayerStateBag(additionalParams, layerType);
            if (state.Has("choiceFunction"))
            {
                throw new InvalidOperationException(
                    "ObliviousDecisionTreeLayer metadata names a choiceFunction but lacks depth, outputDim or initScale.");
            }

            var legacyTree = new ObliviousDecisionTreeLayer<T>(
                state.Int32("depth", 6),
                state.Int32("outputDim", 1),
                state.Double("initScale", 0.01),
                ObliviousTreeChoiceFunction.SoftmaxSigmoid);
            RestorePostConstructionConfiguration(legacyTree, additionalParams);
            PreResolveLazyShape(legacyTree, inputShape);
            return legacyTree;
        }

        // The registry, for the same reason the clone path consults it (LayerCloning.cs:309): the
        // generated table above is compiled from AiDotNet's own source, so it can only ever name
        // layers AiDotNet ships. A layer in a consumer's assembly has no entry and never can.
        //
        // Cloning got this tier and deserialization did not, which left the two halves of one
        // mechanism disagreeing: a consumer's layer could be cloned but not loaded from a payload,
        // even though both rebuild from the same recorded construction state. WriteConstructionState
        // is called by GetMetadata (LayerBase.cs:6634), so `additionalParams` here holds exactly the
        // values the clone path passes in its bag.
        {
            Type closedLayerType = openGenericType.IsGenericTypeDefinition
                ? openGenericType.MakeGenericType(typeof(T))
                : openGenericType;

            // N-HiTS stack metadata is validated before ANY construction path can substitute a default for an
            // unreadable value: the registry fills an optional argument it cannot parse with the declared default,
            // which for DropoutRate would silently rebuild the stack with dropout disabled.
            if (genericDefForValidation.Name == "NHiTSStackTensor`1")
                ReadNHiTSDropoutRate(additionalParams);

            // The same for grouped-query attention's optional integers: a malformed sliding-window size must not
            // become the default 0 (full attention), nor a malformed head dimension the derived one.
            if (genericDefForValidation.Name == "GroupedQueryAttentionLayer`1")
            {
                _ = OptionalInt(additionalParams, "SlidingWindowSize", genericDefForValidation.Name);
                _ = OptionalInt(additionalParams, "HeadDimension", genericDefForValidation.Name);
            }

            if (AiDotNet.Serialization.LayerFactoryRegistry<T>.TryCreate(
                    closedLayerType,
                    genericDefForValidation,
                    new AiDotNet.Serialization.LayerStateBag(additionalParams, layerType),
                    TryRestoreActivation<T>(additionalParams),
                    TryRestoreVectorActivation<T>(additionalParams),
                    out var registeredLayer)
                && registeredLayer is ILayer<T> registeredAsLayer)
            {
                RestorePostConstructionConfiguration(registeredAsLayer, additionalParams);
                PreResolveLazyShape(registeredAsLayer, inputShape);
                return registeredAsLayer;
            }
        }

        // Validate input/output shapes (skip for shape-agnostic layers)
        if (!isShapeAgnosticLayer)
        {
            if (inputShape is null || inputShape.Length == 0)
            {
                throw new ArgumentException("Input shape must have at least one dimension.", nameof(inputShape));
            }
            if (outputShape is null || outputShape.Length == 0)
            {
                throw new ArgumentException("Output shape must have at least one dimension.", nameof(outputShape));
            }
        }

        // Close the generic type with the actual type parameter T
        Type type = openGenericType.IsGenericTypeDefinition
            ? openGenericType.MakeGenericType(typeof(T))
            : openGenericType;

        // A concrete (non-generic) layer - a user's LayerBase<float> subclass - is rebuilt as itself, provided it is a
        // layer for this T; it matches none of the per-type branches below and reaches the constructor matcher.
        if (!openGenericType.IsGenericType && !typeof(ILayer<T>).IsAssignableFrom(openGenericType))
        {
            throw new InvalidOperationException(
                $"Layer type {layerType} is not generic and does not implement ILayer<{typeof(T).Name}>.");
        }
        Type genericDef = openGenericType.IsGenericTypeDefinition
            ? openGenericType
            : openGenericType.IsGenericType ? openGenericType.GetGenericTypeDefinition() : openGenericType;

        // Prepare constructor and parameters based on layer type. The if-chain
        // below is wrapped so that any explicit branch's "Cannot find ...
        // constructor" InvalidOperationException — which signals the layer's
        // ctor was refactored away — falls through to the reflection-driven
        // matcher rather than crashing the deserialization. The matcher then
        // attempts to find any working public constructor.
        object? instance;
        InvalidOperationException? branchFailure = null;
        try
        {
            if (genericDef == typeof(NeuralNetworks.Layers.SVTRThinPlateSplineLayer<>))
            {
                instance = Activator.CreateInstance(type,
                    TryGetInt(additionalParams, "InputChannels") ?? 3,
                    TryGetInt(additionalParams, "LocalizationHeight") ?? 32,
                    TryGetInt(additionalParams, "LocalizationWidth") ?? 64,
                    TryGetInt(additionalParams, "OutputHeight") ?? 32,
                    TryGetInt(additionalParams, "OutputWidth") ?? 100,
                    TryGetInt(additionalParams, "ControlPointCount") ?? 20,
                    TryGetDouble(additionalParams, "MarginX") ?? 0.05,
                    TryGetDouble(additionalParams, "MarginY") ?? 0.05,
                    TryGetDouble(additionalParams, "LocalizationMargin") ?? 0.01)
                    ?? throw new MissingLayerCtorException("Cannot construct SVTRThinPlateSplineLayer.");
            }
            else if (genericDef == typeof(PatchGANDiscriminator<>))
            {
                instance = new PatchGANDiscriminator<T>(
                    numLayers: TryGetInt(additionalParams, "NumLayers") ?? 4,
                    numFilters: TryGetInt(additionalParams, "NumFilters") ?? 64,
                    kernelSize: TryGetInt(additionalParams, "KernelSize") ?? 4,
                    leakySlope: TryGetDouble(additionalParams, "LeakySlope") ?? 0.2,
                    applySigmoid: TryGetBool(additionalParams, "ApplySigmoid") ?? true,
                    biasMode: TryGetEnum<BiasMode>(additionalParams, "BiasMode") ?? BiasMode.Unspecified);
            }
            else if (genericDef == typeof(NeuralNetworks.Layers.SVTRMixingBlockLayer<>))
            {
                instance = Activator.CreateInstance(type,
                    TryGetInt(additionalParams, "HiddenSize") ?? outputShape[^1],
                    TryGetInt(additionalParams, "NumHeads") ?? 1,
                    TryGetInt(additionalParams, "Height") ?? 1,
                    TryGetInt(additionalParams, "Width") ?? inputShape[0],
                    TryGetInt(additionalParams, "WindowHeight") ?? 7,
                    TryGetInt(additionalParams, "WindowWidth") ?? 11,
                    TryGetBool(additionalParams, "Local") ?? true,
                    TryGetDouble(additionalParams, "DropPathRate") ?? 0.0)
                    ?? throw new MissingLayerCtorException("Cannot construct SVTRMixingBlockLayer.");
            }
            else if (genericDef == typeof(NeuralNetworks.Layers.BiasFreeLinearLayer<>))
            {
                int inputSize = TryGetInt(additionalParams, "InputSize") ?? inputShape[^1];
                int outputSize = TryGetInt(additionalParams, "OutputSize") ?? outputShape[^1];
                instance = Activator.CreateInstance(type, inputSize, outputSize)
                    ?? throw new MissingLayerCtorException("Cannot construct BiasFreeLinearLayer.");
            }
            else if (genericDef == typeof(DenseLayer<>))
            {
                instance = CreateDenseLayer<T>(type, inputShape, outputShape, additionalParams);
            }
            else if (genericDef == typeof(NeuralNetworks.Layers.ReconstructionLayer<>))
            {
                // ReconstructionLayer(int inputDim, int hidden1Dim, int hidden2Dim, int outputDim, ...)
                // Two constructor overloads: scalar (IActivationFunction) vs vector (IVectorActivationFunction)
                int inputDim = inputShape[^1];
                int outputDim = outputShape[^1];
                int hidden1 = TryGetInt(additionalParams, "Hidden1Dim") ?? 512;
                int hidden2 = TryGetInt(additionalParams, "Hidden2Dim") ?? 1024;
                bool useVector = additionalParams != null
                    && additionalParams.TryGetValue("UseVectorActivation", out var uvVal)
                    && bool.TryParse(uvVal as string, out var uv) && uv;

                var vectorActivationType = typeof(IVectorActivationFunction<>).MakeGenericType(typeof(T));
                var scalarActivationType = typeof(IActivationFunction<>).MakeGenericType(typeof(T));
                var targetActivationType = useVector ? vectorActivationType : scalarActivationType;

                var ctor = type.GetConstructors()
                    .FirstOrDefault(c => c.GetParameters().Length >= 4 &&
                        c.GetParameters().Take(4).All(p => p.ParameterType == typeof(int)) &&
                        (c.GetParameters().Length < 5 || c.GetParameters()[4].ParameterType == targetActivationType));
                if (ctor is null)
                    throw new MissingLayerCtorException("Cannot find ReconstructionLayer constructor.");
                var args = new object?[ctor.GetParameters().Length];
                args[0] = inputDim;
                args[1] = hidden1;
                args[2] = hidden2;
                args[3] = outputDim;
                for (int pi = 4; pi < args.Length; pi++)
                    args[pi] = ctor.GetParameters()[pi].HasDefaultValue ? ctor.GetParameters()[pi].DefaultValue : null;
                instance = ctor.Invoke(args);
            }
            else if (genericDef == typeof(NeuralNetworks.Layers.GlobalPoolingLayer<>))
            {
                // GlobalPoolingLayer(PoolingType poolingType, IActivationFunction<T>?) — lazy ctor.
                var poolingTypeStr = additionalParams != null && additionalParams.TryGetValue("PoolingType", out var ptVal)
                    ? ptVal as string : null;
                var poolingType = !string.IsNullOrEmpty(poolingTypeStr) && Enum.TryParse<Enums.PoolingType>(poolingTypeStr, out var pt)
                    ? pt : Enums.PoolingType.Average;

                // Restore activation from metadata
                object? activation = TryRestoreActivation<T>(additionalParams);

                var ctor = type.GetConstructors()
                    .FirstOrDefault(c => c.GetParameters().Length >= 1 &&
                        c.GetParameters()[0].ParameterType == typeof(Enums.PoolingType));
                if (ctor is null)
                    throw new MissingLayerCtorException("Cannot find GlobalPoolingLayer constructor.");
                var args = new object?[ctor.GetParameters().Length];
                args[0] = poolingType;
                if (args.Length > 1) args[1] = activation;
                instance = ctor.Invoke(args);
            }
            else if (genericDef == typeof(InputLayer<>))
            {
                // InputLayer declares the network's ENTRY SHAPE, and that shape may be
                // multi-dimensional -- InputLayer([seqLen, embedDim]), the (int[]) constructor added by
                // #1325. Rebuilding it through the (int) constructor with inputShape[0] silently DROPPED
                // every axis after the first: an InputLayer([8, 16]) came back as [8]. The architecture
                // that accepted 8 x 16 = 128 at construction then rejected its own clone with "The first
                // layer's input size (8) must match the input size (128)", because the rebuilt entry
                // layer no longer declared the contract the original did. Rebuild through the (int[])
                // constructor whenever the recorded shape carries more than one axis, so a clone
                // declares the same entry contract as the layer it was cloned from.
                //
                // Rank 1, and any shape still carrying a lazy/placeholder axis (0 or -1, which the
                // (int[]) constructor rejects as non-positive), keep the original (int) path.
                if (inputShape is { Length: > 1 }
                    && Array.TrueForAll(inputShape, d => d > 0)
                    && type.GetConstructor(new Type[] { typeof(int[]) }) is { } shapeCtor)
                {
                    instance = shapeCtor.Invoke(new object[] { (int[])inputShape.Clone() });
                }
                else
                {
                    // InputLayer(int inputSize)
                    var ctor = type.GetConstructor(new Type[] { typeof(int) });
                    if (ctor is null)
                    {
                        throw new MissingLayerCtorException("Cannot find InputLayer constructor with (int).");
                    }

                    instance = ctor.Invoke(new object[] { inputShape[0] });
                }
            }
            else if (genericDef == typeof(ReshapeLayer<>))
            {
                // ReshapeLayer(int[] outputShape) — input shape resolved on first forward
                var ctor = type.GetConstructor(new Type[] { typeof(int[]) });
                if (ctor is null)
                {
                    throw new MissingLayerCtorException("Cannot find ReshapeLayer constructor with (int[]).");
                }

                instance = ctor.Invoke(new object[] { outputShape });
            }
            else if (genericDef == typeof(FlattenLayer<>))
            {
                // FlattenLayer() — lazy: input shape resolved on first forward
                var ctor = type.GetConstructor(Type.EmptyTypes);
                if (ctor is null)
                {
                    throw new MissingLayerCtorException("Cannot find FlattenLayer parameterless constructor.");
                }

                instance = ctor.Invoke(new object[0]);
            }
            else if (genericDef == typeof(BranchformerBlock<>))
            {
                // Branchformer encoder block (Peng et al., ICML 2022) — parallel attention + cgMLP.
                int modelDim = TryGetInt(additionalParams, "ModelDim")
                    ?? (inputShape.Length > 0 ? inputShape[^1] : 0);
                if (modelDim <= 0)
                {
                    throw new InvalidOperationException(
                        "BranchformerBlock requires a positive ModelDim in metadata or input shape.");
                }

                int numHeads = TryGetInt(additionalParams, "NumHeads") ?? 8;
                // The paper pairs a 256-512 model width with a 2048-3072 cgMLP hidden width, i.e.
                // roughly 6x; fall back to that ratio rather than a fixed literal.
                int cgmlpHidden = TryGetInt(additionalParams, "CgmlpHiddenDim") ?? modelDim * 6;
                int kernelSize = TryGetInt(additionalParams, "KernelSize") ?? 31;

                instance = new BranchformerBlock<T>(modelDim, numHeads, cgmlpHidden, kernelSize);
            }
            else if (genericDef == typeof(BiaffineSpanScorerLayer<>))
            {
                // Biaffine-NER span scorer (Yu et al., ACL 2020). Falls back to the last input
                // dimension for the encoder width, and to the paper's FFNN size of 150.
                int inputDim = TryGetInt(additionalParams, "InputDim")
                    ?? (inputShape.Length > 0 ? inputShape[^1] : 0);
                if (inputDim <= 0)
                {
                    throw new InvalidOperationException(
                        "BiaffineSpanScorerLayer requires a positive InputDim in metadata or input shape.");
                }

                int spanDim = TryGetInt(additionalParams, "SpanDim") ?? 150;
                int numCategories = TryGetInt(additionalParams, "NumCategories")
                    ?? (outputShape.Length > 0 ? outputShape[^1] : 9);

                instance = new BiaffineSpanScorerLayer<T>(inputDim, spanDim, numCategories);
            }
            else if (genericDef == typeof(TriaffineSpanLayer<>))
            {
                int inputDim = TryGetInt(additionalParams, "InputDim") ?? (inputShape.Length > 0 ? inputShape[^1] : 0);
                if (inputDim <= 0) throw new InvalidOperationException("TriaffineSpanLayer requires a positive InputDim in metadata or input shape.");
                instance = new TriaffineSpanLayer<T>(inputDim, TryGetInt(additionalParams, "Dim") ?? 256,
                    TryGetInt(additionalParams, "NumLabels") ?? (outputShape.Length > 0 ? outputShape[^1] : 9), TryGetInt(additionalParams, "TopM") ?? 30);
            }
            else if (genericDef == typeof(PyramidSpanLayer<>))
            {
                int dim = TryGetInt(additionalParams, "Dim") ?? (inputShape.Length > 0 ? inputShape[^1] : 0);
                if (dim <= 0) throw new InvalidOperationException("PyramidSpanLayer requires a positive Dim in metadata or input shape.");
                instance = new PyramidSpanLayer<T>(dim, TryGetInt(additionalParams, "NumLayers") ?? 16, TryGetInt(additionalParams, "NumClasses") ?? (outputShape.Length > 0 ? outputShape[^1] : 9));
            }
            else if (genericDef == typeof(WordPairGridLayer<>))
            {
                int inputDim = TryGetInt(additionalParams, "InputDim") ?? (inputShape.Length > 0 ? inputShape[^1] : 0);
                if (inputDim <= 0) throw new InvalidOperationException("WordPairGridLayer requires a positive InputDim in metadata or input shape.");
                instance = new WordPairGridLayer<T>(inputDim, TryGetInt(additionalParams, "Channels") ?? 96, TryGetInt(additionalParams, "HiddenDim") ?? 128,
                    TryGetInt(additionalParams, "BiaffineDim") ?? 768, TryGetInt(additionalParams, "NumRelations") ?? (outputShape.Length > 0 ? outputShape[^1] : 3));
            }
            else if (genericDef == typeof(SpanRepresentationScorerLayer<>))
            {
                // PURE / SpERT span scorer: every dimension is persisted in the metadata.
                var kind = Enum.TryParse<SpanRepresentationKind>(additionalParams?.TryGetValue("Kind", out var k) == true ? k?.ToString() : null, out var parsed)
                    ? parsed : SpanRepresentationKind.Endpoints;
                int inputDim = TryGetInt(additionalParams, "InputDim") ?? (inputShape.Length > 0 ? inputShape[^1] : 0);
                if (inputDim <= 0)
                    throw new InvalidOperationException("SpanRepresentationScorerLayer requires a positive InputDim in metadata or input shape.");
                instance = new SpanRepresentationScorerLayer<T>(kind, inputDim,
                    TryGetInt(additionalParams, "WidthDim") ?? 150, TryGetInt(additionalParams, "MaxWidth") ?? 8,
                    TryGetInt(additionalParams, "HiddenDim") ?? 150, TryGetInt(additionalParams, "NumCategories") ?? (outputShape.Length > 0 ? outputShape[^1] : 9));
            }
            else if (genericDef == typeof(ConvNeXtV2Block<>))
            {
                // ConvNeXt v2 block (Woo et al., 2023) as used by APNet2's ASP/PSP branches.
                int channels = TryGetInt(additionalParams, "Channels")
                    ?? (inputShape.Length > 0 ? inputShape[^1] : 0);
                if (channels <= 0)
                {
                    throw new InvalidOperationException(
                        "ConvNeXtV2Block requires a positive Channels value in metadata or input shape.");
                }

                // The paper's expansion is 3x the block width; kernel size 7.
                int intermediate = TryGetInt(additionalParams, "IntermediateChannels") ?? channels * 3;
                int kernelSize = TryGetInt(additionalParams, "KernelSize") ?? 7;

                instance = new ConvNeXtV2Block<T>(channels, intermediate, kernelSize);
            }
            else if (genericDef == typeof(BidirectionalClozeNetworkLayer<>))
            {
                // ABINet's full Bidirectional Cloze Network (BCNLanguage). Every dimension is required: a
                // default depth or width would silently rebuild a different network than the one saved.
                int modelDim = TryGetInt(additionalParams, "ModelDim") ?? 0;
                int heads = TryGetInt(additionalParams, "NumHeads") ?? 0;
                int feedForward = TryGetInt(additionalParams, "FeedForwardDim") ?? 0;
                int layers = TryGetInt(additionalParams, "NumLayers") ?? 0;
                if (modelDim <= 0 || heads <= 0 || feedForward <= 0 || layers <= 0)
                {
                    throw new InvalidOperationException(
                        "BidirectionalClozeNetworkLayer requires ModelDim, NumHeads, FeedForwardDim and NumLayers in metadata.");
                }

                instance = new BidirectionalClozeNetworkLayer<T>(modelDim, heads, feedForward, layers);
            }
            else if (genericDef == typeof(ClozeAttentionLayer<>))
            {
                // ABINet's Bidirectional Cloze Network attention (Fang et al., CVPR 2021).
                int modelDim = TryGetInt(additionalParams, "ModelDim")
                    ?? (inputShape.Length > 0 ? inputShape[^1] : 0);
                if (modelDim <= 0)
                {
                    throw new InvalidOperationException(
                        "ClozeAttentionLayer requires a positive ModelDim in metadata or input shape.");
                }

                instance = new ClozeAttentionLayer<T>(modelDim);
            }
            else if (genericDef == typeof(TemporalShiftLayer<>))
            {
                // BSVD temporal fusion (Qi et al., 2022); r defaults to the paper's 8.
                int ratio = TryGetInt(additionalParams, "ShiftedChannelRatio") ?? 8;
                instance = new TemporalShiftLayer<T>(ratio);
            }
            else if (genericDef == typeof(GatedFusionLayer<>))
            {
                // ABINet's gated fusion of the vision and language streams (Fang et al., CVPR 2021).
                int width = TryGetInt(additionalParams, "Width") ?? 1;
                instance = new GatedFusionLayer<T>(width);
            }
            else if (genericDef == typeof(StopGradientLayer<>))
            {
                // Parameter-free gradient barrier (ABINet's Autonomous principle).
                instance = new StopGradientLayer<T>();
            }
            else if (genericDef == typeof(CifAlignmentLayer<>))
            {
                int encoderDim = TryGetInt(additionalParams, "EncoderDim")
                    ?? (inputShape.Length > 0 ? inputShape[^1] : 0);
                if (encoderDim <= 0)
                {
                    throw new InvalidOperationException(
                        "CifAlignmentLayer requires a positive EncoderDim in metadata or input shape.");
                }

                double threshold = TryGetDouble(additionalParams, "Threshold") ?? 1.0;
                double tailThreshold = TryGetDouble(additionalParams, "TailThreshold") ?? 0.5;
                // Restore the CIF training controls too, or a round-trip silently drops the paper's
                // alpha scaling and quantity-loss settings back to their defaults. Both fall back to
                // the paper values (Dong & Xu 2020: scaling on, lambda2 = 1.0) when absent, which is
                // also what older payloads without these keys should deserialize to.
                bool alphaScaling = TryGetBool(additionalParams, "AlphaScalingEnabled") ?? true;
                double quantityLossWeight = TryGetDouble(additionalParams, "QuantityLossWeight") ?? 1.0;
                instance = new CifAlignmentLayer<T>(
                    encoderDim, threshold, tailThreshold, alphaScaling, quantityLossWeight);
            }
            else if (genericDef == typeof(TabNetEncoderLayer<>))
            {
                // TabNetEncoderLayer(numFeatures, decisionDim, attentionDim, numSteps,
                // numSharedLayers, numStepSpecificLayers, relaxationFactor, virtualBatchSize,
                // momentum, epsilon). numFeatures comes from the input shape; the rest are
                // persisted by the layer's GetMetadata.
                int tnNumFeatures = inputShape.Length > 0 ? inputShape[inputShape.Length - 1]
                    : (TryGetInt(additionalParams, "NumFeatures") ?? 16);
                int tnDecisionDim = TryGetInt(additionalParams, "DecisionDim")
                    ?? (outputShape.Length > 0 ? outputShape[outputShape.Length - 1] : 64);
                int tnAttentionDim = TryGetInt(additionalParams, "AttentionDim") ?? tnDecisionDim;
                int tnNumSteps = TryGetInt(additionalParams, "NumSteps") ?? 3;
                int tnNumShared = TryGetInt(additionalParams, "NumSharedLayers") ?? 2;
                int tnNumStep = TryGetInt(additionalParams, "NumStepSpecificLayers") ?? 2;
                double tnRelax = TryGetDouble(additionalParams, "RelaxationFactor") ?? 1.5;
                int tnVbs = TryGetInt(additionalParams, "VirtualBatchSize") ?? 128;
                double tnMomentum = TryGetDouble(additionalParams, "Momentum") ?? 0.02;
                double tnEpsilon = TryGetDouble(additionalParams, "Epsilon") ?? 1e-5;

                var tnCtor = type.GetConstructor(new[]
                {
                typeof(int), typeof(int), typeof(int), typeof(int), typeof(int),
                typeof(int), typeof(double), typeof(int), typeof(double), typeof(double)
            });
                if (tnCtor is null)
                {
                    throw new MissingLayerCtorException("Cannot find TabNetEncoderLayer 10-arg constructor.");
                }

                instance = tnCtor.Invoke(new object[]
                {
                tnNumFeatures, tnDecisionDim, tnAttentionDim, tnNumSteps, tnNumShared,
                tnNumStep, tnRelax, tnVbs, tnMomentum, tnEpsilon
                });
                ShareTabNetStepNormalization(instance as ILayer<T>, additionalParams);
            }
            else if (genericDef == typeof(NeuralNetworks.Layers.DuelingCombinationLayer<>))
            {
                // DuelingCombinationLayer(featureDim, actionSize, numAtoms, int[] valueHidden, int[] advantageHidden, int? seed,
                // double? noisySigma, double sharedGradientScale).
                // A model saved before NumAtoms existed has a scalar-value head with no hidden streams.
                int featureDim = TryGetInt(additionalParams, "FeatureDim")
                    ?? throw new InvalidOperationException("DuelingCombinationLayer metadata has no FeatureDim.");
                int numAtoms = TryGetInt(additionalParams, "NumAtoms") ?? 1;
                int actionSize = TryGetInt(additionalParams, "ActionSize")
                    ?? (outputShape is { Length: > 0 } ? outputShape[outputShape.Length - 1] / numAtoms : 1);
                int[] valueHidden = TryGetIntArray(additionalParams, "ValueHiddenWidths") ?? Array.Empty<int>();
                int[] advantageHidden = TryGetIntArray(additionalParams, "AdvantageHiddenWidths") ?? Array.Empty<int>();

                var duelingCtor = type.GetConstructor(new[] { typeof(int), typeof(int), typeof(int), typeof(int[]), typeof(int[]), typeof(int?), typeof(double?), typeof(double) });
                if (duelingCtor is null)
                {
                    throw new MissingLayerCtorException("Cannot find DuelingCombinationLayer(int, int, int, int[], int[], int?, double?, double) constructor.");
                }

                instance = duelingCtor.Invoke(new object?[] { featureDim, actionSize, numAtoms, valueHidden, advantageHidden, null,
                TryGetDouble(additionalParams, "NoisySigma"), TryGetDouble(additionalParams, "SharedGradientScale") ?? 1.0 });
            }
            else if (genericDef == typeof(TabMEnsembleLayer<>))
            {
                // TabMEnsembleLayer(numFeatures, int[] hiddenDimensions, outputDim, numMembers).
                // numFeatures from input shape; the rest from the layer's GetMetadata.
                int tmNumFeatures = inputShape.Length > 0 ? inputShape[inputShape.Length - 1]
                    : (TryGetInt(additionalParams, "NumFeatures") ?? 16);
                int tmOutputDim = TryGetInt(additionalParams, "OutputDim")
                    ?? (outputShape.Length > 0 ? outputShape[outputShape.Length - 1] : 1);
                int tmNumMembers = TryGetInt(additionalParams, "NumMembers") ?? 8;
                int[] tmHidden = TryGetIntArray(additionalParams, "HiddenDimensions") ?? new[] { 256, 256 };

                // Files without the key were saved when all members shared one output layer.
                bool separate = additionalParams is not null
                    && additionalParams.TryGetValue("MemberOutputs", out var outputs) && outputs?.ToString() == "Separate";
                instance = new TabMEnsembleLayer<T>(
                    tmNumFeatures, tmHidden, tmOutputDim, tmNumMembers, TryGetDouble(additionalParams, "DropoutRate") ?? 0.0,
                    TryGetBool(additionalParams, "UseBias") ?? true, TryGetDouble(additionalParams, "RankInitScale") ?? 0.0,
                    TryGetInt(additionalParams, "FeatureEmbeddingDimension") ?? 0, earlierLayout: !separate);
            }
            else if (genericDef == typeof(FeatureTokenizerLayer<>))
            {
                // FeatureTokenizerLayer(int numFeatures, int embeddingDim) — both constructor dims are
                // the TRAILING two axes of the output shape: [..., numFeatures, embeddingDim]. Reading
                // the trailing axes (not [0],[1]) handles a saved batched shape [batch, F, E] correctly
                // — using the leading axes there would mistake `batch` for `numFeatures`.
                if (outputShape.Length < 2)
                {
                    throw new MissingLayerCtorException(
                        "FeatureTokenizerLayer requires an output shape of rank >= 2 ending in "
                        + "[numFeatures, embeddingDim]; got [" + string.Join(",", outputShape) + "].");
                }

                var ctor = type.GetConstructor(new[] { typeof(int), typeof(int) });
                if (ctor is null)
                {
                    throw new MissingLayerCtorException("Cannot find FeatureTokenizerLayer(int, int) constructor.");
                }

                instance = ctor.Invoke(new object[] { outputShape[^2], outputShape[^1] });
            }
            else if (genericDef == typeof(NodeEnsembleLayer<>))
            {
                // NodeEnsembleLayer(int numFeatures, int numTrees, int treeDepth, int treeOutputDim).
                // numFeatures is the input width; the rest come from metadata. Output is
                // [numTrees * treeOutputDim], so derive numFeatures from the SAVED input shape.
                int neFeatures = inputShape.Length > 0 ? inputShape[^1]
                    : TryGetInt(additionalParams, "NumFeatures") ?? 1;
                int neTrees = TryGetInt(additionalParams, "NumTrees") ?? 20;
                int neDepth = TryGetInt(additionalParams, "TreeDepth") ?? 6;
                int neOutDim = TryGetInt(additionalParams, "TreeOutputDim") ?? 3;
                if (neFeatures <= 0) neFeatures = TryGetInt(additionalParams, "NumFeatures") ?? 1;
                var neCtor = type.GetConstructor(new[] { typeof(int), typeof(int), typeof(int), typeof(int), typeof(double) });
                if (neCtor is null)
                {
                    throw new MissingLayerCtorException("Cannot find NodeEnsembleLayer(int, int, int, int, double) constructor.");
                }
                instance = neCtor.Invoke(new object[] { neFeatures, neTrees, neDepth, neOutDim, 0.01 });
            }
            else if (genericDef == typeof(TransposeLayer<>))
            {
                // TransposeLayer(int[] inputShape, int[] permutation)
                //
                // Prefer the permutation persisted in additionalParams (emitted by
                // TransposeLayer.GetMetadata). Fall back to shape inference only
                // when absent — inference is ambiguous whenever multiple input
                // axes share the same extent, and degenerate whenever the
                // permutation leaves the output shape equal to the input shape
                // (e.g. swapping two equal-size axes).
                int n = inputShape.Length;
                int[]? permutation = TryGetIntArray(additionalParams, "Permutation");

                if (permutation is not null)
                {
                    if (permutation.Length != n)
                        throw new InvalidOperationException(
                            $"TransposeLayer deserialization: persisted Permutation length {permutation.Length} does not match inputShape rank {n}.");
                }
                else
                {
                    if (inputShape.Length != outputShape.Length)
                        throw new InvalidOperationException(
                            $"TransposeLayer requires inputShape and outputShape to have the same rank. Got input rank {inputShape.Length}, output rank {outputShape.Length}.");

                    permutation = new int[n];
                    var used = new bool[n];
                    for (int i = 0; i < n; i++)
                    {
                        int found = -1;
                        for (int j = 0; j < n; j++)
                        {
                            if (!used[j] && inputShape[j] == outputShape[i])
                            {
                                found = j;
                                break;
                            }
                        }
                        if (found < 0)
                            throw new InvalidOperationException(
                                $"TransposeLayer deserialization: cannot recover permutation from shapes ({string.Join(",", inputShape)}) -> ({string.Join(",", outputShape)}). Re-serialize the network so the Permutation metadata is persisted.");
                        permutation[i] = found;
                        used[found] = true;
                    }
                }

                var ctor = type.GetConstructor(new Type[] { typeof(int[]) });
                if (ctor is null)
                {
                    throw new MissingLayerCtorException("Cannot find TransposeLayer constructor with (int[]).");
                }

                instance = ctor.Invoke(new object[] { permutation });
            }
            else if (genericDef == typeof(EmbeddingLayer<>))
            {
                // EmbeddingLayer(int vocabularySize, int embeddingDimension)
                int embeddingDim = outputShape[0];
                // EmbeddingLayer.GetMetadata persists VocabularySize on every
                // serialize call, so any properly-saved network has it. Refuse
                // to deserialize when missing rather than fabricating 256 (the
                // old "byte-level LM default") — a wrong vocab size produces
                // a structurally-incorrect embedding matrix that breaks weight
                // reattachment or silently changes semantics on legacy
                // metadata-less payloads. Surface the bad payload as an error
                // instead.
                int vocabSize = TryGetInt(additionalParams, "VocabularySize")
                    ?? TryGetInt(additionalParams, "VocabSize")
                    ?? throw new InvalidOperationException(
                        "EmbeddingLayer requires 'VocabularySize' (or legacy 'VocabSize') metadata. " +
                        "Re-serialize the network with the current GetMetadata implementation, " +
                        "or pass the vocab size via additionalParams when calling " +
                        "DeserializationHelper.CreateLayerFromType from a probe path.");

                var ctor = type.GetConstructor(new Type[] { typeof(int), typeof(int) });
                if (ctor is null)
                {
                    throw new MissingLayerCtorException("Cannot find EmbeddingLayer constructor with (int, int).");
                }
                instance = ctor.Invoke(new object[] { vocabSize, embeddingDim });
                if (instance is EmbeddingLayer<T> embInstance)
                    RestoreEmbeddingConfiguration(embInstance, additionalParams);
            }
            else if (genericDef == typeof(PatchEmbeddingLayer<>))
            {
                // PatchEmbeddingLayer(int patchSize, int embeddingDim) — lazy ctor;
                // image H/W and channels resolve from first Forward input.
                if (outputShape.Length < 2)
                    throw new InvalidOperationException(
                        $"PatchEmbeddingLayer requires output shape [numPatches, embeddingDim] but got {outputShape.Length} dimensions.");

                int patchEmbedDim = outputShape[1];
                int numPatches = outputShape[0];
                // Use the trailing two axes as H/W so both CHW (rank 3) and NCHW
                // (rank 4) deserialize correctly. Hard-coding inputShape[1]/[2]
                // mapped to (C,H) for NCHW input and back-derived patchSize from
                // the wrong axes — broken weight reattachment for any saved
                // model whose recorded inputShape was rank-4.
                int imageHeight = inputShape.Length >= 2 ? inputShape[inputShape.Length - 2] : 0;
                int imageWidth = inputShape.Length >= 1 ? inputShape[inputShape.Length - 1] : 0;

                int patchSize;
                int? metadataPatchSize = TryGetInt(additionalParams, "PatchSize");
                if (metadataPatchSize.HasValue)
                {
                    patchSize = metadataPatchSize.Value;
                }
                else if (numPatches > 0 && imageHeight > 0 && imageWidth > 0)
                {
                    double sqrtVal = Math.Sqrt((double)numPatches * imageHeight / imageWidth);
                    patchSize = sqrtVal > 0 ? (imageHeight / (int)Math.Round(sqrtVal)) : 16;
                }
                else
                {
                    // Refuse to silently default — without metadata or shape data
                    // we'd reconstruct a PatchEmbeddingLayer at the wrong grid
                    // and SetParameters would fail the parameter-count check (or
                    // worse, succeed and load weights into a wrong-shape kernel).
                    // Surface the missing-info case loudly so the caller knows
                    // the saved model needs the PatchSize entry in additionalParams
                    // or an inputShape with concrete H/W.
                    throw new InvalidOperationException(
                        "Cannot deserialize PatchEmbeddingLayer: PatchSize is missing " +
                        "from layer metadata AND inputShape does not carry concrete " +
                        "image dimensions to back-derive it from numPatches. Re-save " +
                        "the model on a build that emits PatchSize via " +
                        "PatchEmbeddingLayer.GetMetadata, or pass an inputShape with " +
                        "positive height/width when constructing the layer manually.");
                }

                // Prefer the LEGACY 2+activation+init ctor over any newer
                // overload that adds non-nullable trailing parameters. Older
                // saved models don't carry metadata for new args, and falling
                // through to a wider overload would either need that metadata
                // or trip the "no default for non-nullable value type" guard.
                // The legacy ctor signature is (int patchSize, int embeddingDim,
                // IActivationFunction<T>?, IInitializationStrategy<T>?) — both
                // trailing args are nullable reference types.
                var allCtors = type.GetConstructors()
                    .Where(c => c.GetParameters().Length >= 2 &&
                        c.GetParameters()[0].ParameterType == typeof(int) &&
                        c.GetParameters()[1].ParameterType == typeof(int))
                    .ToArray();
                var ctor = allCtors
                    // Score 0 = ideal: only nullable trailing params. Score 1 =
                    // has trailing value-type params (newer eager-channel ctor).
                    .OrderBy(c => c.GetParameters()
                        .Skip(2)
                        .Any(p => p.ParameterType.IsValueType
                                  && Nullable.GetUnderlyingType(p.ParameterType) is null) ? 1 : 0)
                    .ThenBy(c => c.GetParameters().Length)  // prefer fewer args
                    .FirstOrDefault();
                if (ctor is null)
                {
                    throw new MissingLayerCtorException("Cannot find PatchEmbeddingLayer constructor.");
                }
                var ctorParams = ctor.GetParameters();
                var args = new object?[ctorParams.Length];
                args[0] = patchSize;
                args[1] = patchEmbedDim;
                for (int i = 2; i < ctorParams.Length; i++)
                {
                    // Use the constructor's declared default value when
                    // available, normalising sentinel values that
                    // ParameterInfo can return:
                    //   - Type.Missing  → ctor.Invoke fails when this is
                    //                     forwarded as-is for value types.
                    //   - DBNull.Value  → same problem.
                    // Both indicate "no real default" and should be treated
                    // like the no-default case below. For reference-type /
                    // Nullable<T> params we fall back to null; for non-
                    // nullable value types we throw because there's no safe
                    // value to invent.
                    object? defaultValue = ctorParams[i].HasDefaultValue
                        ? ctorParams[i].DefaultValue
                        : null;
                    bool isSentinel = ReferenceEquals(defaultValue, Type.Missing)
                                      || defaultValue is DBNull;
                    if (ctorParams[i].HasDefaultValue && !isSentinel)
                    {
                        args[i] = defaultValue;
                    }
                    else if (!ctorParams[i].ParameterType.IsValueType ||
                             Nullable.GetUnderlyingType(ctorParams[i].ParameterType) is not null)
                    {
                        args[i] = null;
                    }
                    else
                    {
                        throw new InvalidOperationException(
                            $"PatchEmbeddingLayer constructor parameter '{ctorParams[i].Name}' " +
                            $"(type {ctorParams[i].ParameterType.Name}) has no default value and " +
                            "is a non-nullable value type. Cannot deserialize without the explicit " +
                            "value — re-save the model on a build that emits this parameter via " +
                            "GetMetadata.");
                    }
                }
                instance = ctor.Invoke(args);
            }
            else if (genericDef == typeof(SpiralConvLayer<>))
            {
                // SpiralConvLayer(int outputChannels, int spiralLength, IActivationFunction<T>?).
                // OutputChannels + SpiralLength come from GetMetadata; InputChannels is lazy
                // and re-derived from the resolved input shape on the first forward. Without
                // these the generic ctor fallback picked a wrong SpiralLength, sizing the lazy
                // weights differently than the original and breaking Clone (#1450).
                int spOut = TryGetInt(additionalParams, "OutputChannels")
                    ?? (outputShape is { Length: > 0 } ? outputShape[^1] : throw new InvalidOperationException(
                        "SpiralConvLayer deserialize: missing OutputChannels metadata and no usable output shape."));
                int spLen = TryGetInt(additionalParams, "SpiralLength")
                    ?? throw new InvalidOperationException(
                        "SpiralConvLayer deserialize: missing SpiralLength metadata — re-save the model on a build "
                        + "that emits it via GetMetadata.");
                // SpiralConvLayer exposes both a scalar- and a vector-activation
                // constructor. Route the restored activation to the matching ctor so
                // a vector-configured layer round-trips with its real activation
                // instead of silently falling back to scalar behavior.
                var spActObj = TryRestoreActivation<T>(additionalParams);
                if (spActObj is IVectorActivationFunction<T> spVecAct)
                {
                    var spVecCtor = type.GetConstructor(new[] { typeof(int), typeof(int), typeof(IVectorActivationFunction<T>) });
                    if (spVecCtor is null)
                        throw new MissingLayerCtorException("Cannot find SpiralConvLayer(int, int, IVectorActivationFunction<T>) constructor.");
                    instance = spVecCtor.Invoke(new object?[] { spOut, spLen, spVecAct });
                }
                else
                {
                    var spAct = spActObj as IActivationFunction<T>;
                    var spCtor = type.GetConstructor(new[] { typeof(int), typeof(int), typeof(IActivationFunction<T>) });
                    if (spCtor is null)
                        throw new MissingLayerCtorException("Cannot find SpiralConvLayer(int, int, IActivationFunction<T>) constructor.");
                    instance = spCtor.Invoke(new object?[] { spOut, spLen, spAct });
                }
            }
            else if (genericDef == typeof(AiDotNet.PointCloud.Models.SetAbstractionLayer<>))
            {
                // SetAbstractionLayer is a multi-branch composite whose parameter
                // count is fixed by its per-branch MLP widths, radii, neighbour counts
                // and centroid count — none of which the generic type-name + shape +
                // flat-vector serialization carries. Its GetMetadata emits them here.
                // Rebuild every scale uniformly through the multi-scale constructor (a
                // single-scale layer is just one branch), so the reconstructed layer
                // has exactly the parameters the saved vector expects. Without this the
                // reflection fallback built a default-shaped shell and SetParameters
                // threw "Expected 4 parameters, but got 248" on Clone/DeepCopy (#1789).
                var inv = System.Globalization.CultureInfo.InvariantCulture;
                int saNumPoints = TryGetInt(additionalParams, "SA_NumPoints")
                    ?? throw new InvalidOperationException(
                        "SetAbstractionLayer deserialize: missing SA_NumPoints metadata — re-save the model on a "
                        + "build that emits it via GetMetadata.");
                int saInputChannels = TryGetInt(additionalParams, "SA_InputChannels")
                    ?? throw new InvalidOperationException(
                        "SetAbstractionLayer deserialize: missing SA_InputChannels metadata.");

                // TryParse, NOT Parse. This metadata is external input: a corrupt SA_Radii threw a bare
                // FormatException (or OverflowException) straight past the branch-failure handling, which
                // catches only MissingLayerCtorException and message-matched InvalidOperationException. The
                // caller saw neither the layer name nor the offending key, and the metadata matcher never
                // got its fallback. Each value now reports which key and which entry failed.
                double[] saRadii = ParseDelimited(
                    TryGetString(additionalParams, "SA_Radii"), '|', "SA_Radii",
                    token => double.TryParse(token, System.Globalization.NumberStyles.Float, inv, out var d)
                        ? d
                        : throw SaMetadataError("SA_Radii", token));
                int[] saNeighbors = ParseDelimited(
                    TryGetString(additionalParams, "SA_NeighborSamples"), '|', "SA_NeighborSamples",
                    token => int.TryParse(token, System.Globalization.NumberStyles.Integer, inv, out var i)
                        ? i
                        : throw SaMetadataError("SA_NeighborSamples", token));
                int[][] saMlp = (TryGetString(additionalParams, "SA_Mlp") ?? "")
                    .Split(new[] { ';' }, StringSplitOptions.RemoveEmptyEntries)
                    .Select(branch => ParseDelimited(
                        branch, ',', "SA_Mlp",
                        token => int.TryParse(token, System.Globalization.NumberStyles.Integer, inv, out var i)
                            ? i
                            : throw SaMetadataError("SA_Mlp", token)))
                    .ToArray();

                if (saRadii.Length == 0 || saRadii.Length != saNeighbors.Length || saRadii.Length != saMlp.Length)
                    throw new InvalidOperationException(
                        "SetAbstractionLayer deserialize: branch metadata (SA_Radii/SA_NeighborSamples/SA_Mlp) is "
                        + "missing or inconsistent.");

                var saCtor = type.GetConstructor(
                    new[] { typeof(int), typeof(double[]), typeof(int), typeof(int[][]), typeof(int[]) });
                if (saCtor is null)
                    throw new MissingLayerCtorException(
                        "Cannot find SetAbstractionLayer(int, double[], int, int[][], int[]) constructor.");
                instance = saCtor.Invoke(new object?[] { saNumPoints, saRadii, saInputChannels, saMlp, saNeighbors });
            }
            else if (genericDef == typeof(PositionalEncodingLayer<>))
            {
                // Handled by the generated factory above; this branch remains only for payloads
                // written before [LayerState] existed, which carry no metadata at all.
                int maxSeqLen = TryGetInt(additionalParams, "maxSequenceLength")
                    ?? (inputShape.Length > 0 && inputShape[0] > 0 ? inputShape[0] : 0);
                int embDim = TryGetInt(additionalParams, "embeddingSize")
                    ?? (inputShape.Length > 1 && inputShape[1] > 0 ? inputShape[1] : 0);

                if (maxSeqLen <= 0 || embDim <= 0)
                {
                    throw new InvalidOperationException(
                        "PositionalEncodingLayer needs maxSequenceLength and embeddingSize from metadata; " +
                        $"resolved maxSequenceLength={maxSeqLen}, embeddingSize={embDim}.");
                }

                var ctor = type.GetConstructor(new Type[] { typeof(int), typeof(int) });
                if (ctor is null)
                {
                    throw new MissingLayerCtorException("Cannot find PositionalEncodingLayer constructor with (int, int).");
                }
                instance = ctor.Invoke(new object[] { maxSeqLen, embDim });
            }
            else if (genericDef == typeof(DropoutLayer<>))
            {
                // DropoutLayer(double dropoutRate = 0.5)
                double rate = TryGetDouble(additionalParams, "DropoutRate") ?? 0.5;
                var ctor = type.GetConstructor(new Type[] { typeof(double) });
                if (ctor is null)
                {
                    throw new MissingLayerCtorException("Cannot find DropoutLayer constructor with (double).");
                }
                instance = ctor.Invoke(new object[] { rate });
            }
            else if (genericDef == typeof(LayerNormalizationLayer<>))
            {
                // LayerNormalizationLayer is now lazy: ctor signature is (double epsilon).
                // Feature size is inferred from input.Shape[^1] on first Forward.
                // The fallback ResolveFromShape below the per-branch dispatch picks up
                // the serialized inputShape so SetParameters has concrete shapes to load.
                double epsilon = TryGetDouble(additionalParams, "Epsilon") ?? NumericalStabilityHelper.LargeEpsilon;
                var ctor = type.GetConstructor(new Type[] { typeof(double) });
                if (ctor is null)
                {
                    throw new MissingLayerCtorException("Cannot find LayerNormalizationLayer constructor with (double).");
                }
                instance = ctor.Invoke(new object[] { epsilon });
            }
            else if (genericDef == typeof(BatchNormalizationLayer<>))
            {
                // BatchNormalizationLayer is now lazy: ctor signature is (double epsilon, double momentum).
                // Feature size is inferred from input.Shape[^1] on first Forward.
                double epsilon = TryGetDouble(additionalParams, "Epsilon") ?? NumericalStabilityHelper.LargeEpsilon;
                double momentum = TryGetDouble(additionalParams, "Momentum") ?? 0.9;
                var ctor = type.GetConstructor([typeof(double), typeof(double)]);
                if (ctor is null)
                {
                    throw new MissingLayerCtorException("Cannot find BatchNormalizationLayer constructor with (double, double).");
                }
                instance = ctor.Invoke([epsilon, momentum]);
            }
            else if (genericDef == typeof(MultiHeadAttentionLayer<>))
            {
                instance = CreateMultiHeadAttentionLayer<T>(type, inputShape, additionalParams);
            }
            else if (genericDef == typeof(CrossAttentionLayer<>))
            {
                instance = CreateCrossAttentionLayer<T>(type, inputShape, additionalParams);
            }
            else if (genericDef == typeof(STCConnectorLayer<>))
            {
                instance = CreateSTCConnectorLayer<T>(additionalParams);
            }
            else if (genericDef == typeof(ConformerBlockLayer<>))
            {
                instance = CreateConformerBlockLayer<T>(inputShape, additionalParams);
            }
            else if (genericDef == typeof(VocosGeneratorLayer<>))
            {
                instance = CreateVocosGeneratorLayer<T>(additionalParams);
            }
            else if (genericDef == typeof(ViTCoMerSegmentationLayer<>))
            {
                instance = CreateViTCoMerSegmentationLayer<T>(additionalParams);
            }
            else if (genericDef == typeof(VideoGigaGANGeneratorLayer<>))
            {
                instance = CreateVideoGigaGANGeneratorLayer<T>(additionalParams);
            }
            else if (genericDef == typeof(HippoMemoryCellLayer<>))
            {
                instance = new HippoMemoryCellLayer<T>(
                    hiddenSize: TryGetInt(additionalParams, "HiddenSize") ?? 256,
                    inputSize: TryGetInt(additionalParams, "InputSize") ?? inputShape[^1],
                    memoryOrder: TryGetInt(additionalParams, "MemoryOrder") ?? -1,
                    memorySize: TryGetInt(additionalParams, "MemorySize") ?? 1,
                    measure: TryGetString(additionalParams, "Measure") ?? "legs",
                    discretization: TryGetString(additionalParams, "Discretization") ?? "bilinear",
                    initialTime: TryGetInt(additionalParams, "InitialTime") ?? 0,
                    timeStep: TryGetDouble(additionalParams, "TimeStep") ?? 0.0,
                    timescaleMin: TryGetDouble(additionalParams, "TimescaleMin") ?? 0.0,
                    timescaleMax: TryGetDouble(additionalParams, "TimescaleMax") ?? double.PositiveInfinity,
                    useGate: TryGetBool(additionalParams, "UseGate") ?? true);
            }
            else if (genericDef == typeof(TransformerEncoderLayer<>))
            {
                // The current TransformerEncoderLayer<T> constructor is (numHeads, feedForwardDim);
                // the embeddingSize is resolved lazily from the first forward call. Use the
                // saved input shape to pre-resolve the layer so deserialized weights can be
                // reattached without an extra warm-up forward pass.
                int embeddingSize = inputShape[^1];
                int numHeads = TryGetInt(additionalParams, "NumHeads") ?? ResolveDefaultHeadCount(embeddingSize);
                int feedForwardDim = TryGetInt(additionalParams, "FeedForwardDim")
                    ?? TryGetInt(additionalParams, "FeedForwardDimension")
                    ?? embeddingSize * 4;

                instance = new TransformerEncoderLayer<T>(
                    numHeads, feedForwardDim, embeddingSize: -1, exactGelu: TryGetBool(additionalParams, "exactGelu") ?? false);

                // Pre-resolve and allocate sublayer weights from the saved inputShape so
                // SetParameters can populate them. We need full ResolveFromShape (not just
                // ResolveShapesOnly) because TransformerEncoderLayer constructs its
                // sublayers in EnsureInitialized.
                if (instance is LayerBase<T> layerBase && inputShape.Length > 0)
                {
                    int[] resolvedShape = embeddingSize > 0
                        ? inputShape.Select(d => d > 0 ? d : 1).ToArray()
                        : (numHeads > 0 ? new[] { 1, numHeads * 64 } : new[] { 1, 64 });
                    // Always pin the trailing axis to the embeddingSize the
                    // saved-shape declared. The previous form only corrected
                    // resolvedShape[^1] when it was <= 0 — a positive-but-stale
                    // last dim (e.g. saved shape carries a placeholder 1) would
                    // resolve the layer to the wrong embedding width and throw at
                    // SetParameters or load weights into a wrong-shape kernel.
                    if (embeddingSize > 0)
                        resolvedShape[^1] = embeddingSize;
                    else if (resolvedShape[^1] <= 0)
                        resolvedShape[^1] = numHeads > 0 ? numHeads * 64 : 64;
                    layerBase.ResolveFromShape(resolvedShape);
                }
            }
            else if (genericDef == typeof(IntersampleAttentionLayer<>))
            {
                // IntersampleAttentionLayer(int embeddingDim, int numHeads = 8, double dropoutRate = 0.1).
                // The embedding dim is the trailing axis of the saved shape; the four FC projections are
                // resolved eagerly in the ctor (probe forward), so the constructed instance already has
                // the right ParameterCount for SetParameters — no post-hoc ResolveFromShape needed.
                int embDim = outputShape.Length > 0 ? outputShape[^1] : inputShape[^1];
                int isaHeads = TryGetInt(additionalParams, "NumHeads") ?? ResolveDefaultHeadCount(embDim);
                double isaDropout = TryGetDouble(additionalParams, "DropoutRate") ?? 0.1;

                var isaCtor = type.GetConstructor(new[] { typeof(int), typeof(int), typeof(double) });
                if (isaCtor is null)
                {
                    throw new MissingLayerCtorException("Cannot find IntersampleAttentionLayer(int, int, double) constructor.");
                }
                instance = isaCtor.Invoke(new object[] { embDim, isaHeads, isaDropout });
            }
            else if (genericDef == typeof(TransformerDecoderLayer<>))
            {
                // TransformerDecoderLayer(int numHeads, int feedForwardDim,
                //                          int sequenceLength = 512,
                //                          IActivationFunction<T>? ffnActivation = null,
                //                          double dropoutRate = 0.0, bool causal = true)
                // _embeddingSize is resolved lazily from input.Shape[^1] on first Forward
                // (or eagerly via ResolveFromShape after this method returns).
                int embeddingSize = inputShape[^1];
                int numHeads = TryGetInt(additionalParams, "NumHeads") ?? ResolveDefaultHeadCount(embeddingSize);
                int feedForwardDim = TryGetInt(additionalParams, "FeedForwardDim")
                    ?? TryGetInt(additionalParams, "FeedForwardDimension")
                    ?? embeddingSize * 4;
                // Fallback hierarchy for sequenceLength:
                //   1. explicit "SequenceLength" metadata entry  (paper-faithful)
                //   2. derive from inputShape[0] when input is at least rank-2
                //   3. fallback to 1 for rank-1 feature-only inputs
                // The previous fallback used 512 (the transformer paper default)
                // which silently inflated memory/compute for feature-only inputs
                // that should be treated as a single token, and could OOM on
                // large embeddingSize because attention scores scale O(B·S²).
                // Callers that need a longer sequence must persist
                // "SequenceLength" explicitly in metadata.
                int sequenceLength = TryGetInt(additionalParams, "SequenceLength")
                    ?? (inputShape.Length >= 2 ? inputShape[0] : 1);
                // Clamp non-positive sequenceLength to 1. Serialized
                // inputShape[0] can carry 0 or -1 (lazy / placeholder shapes)
                // — those would otherwise produce an invalid decoder
                // configuration that fails later inside the ctor with a less
                // actionable error.
                if (sequenceLength <= 0) sequenceLength = 1;

                var activationFuncType = typeof(IActivationFunction<>).MakeGenericType(typeof(T));
                object? activation = TryCreateActivationInstance(additionalParams, "FfnActivationType", activationFuncType);

                // The generated [LayerState] bag writes the parameter names ("dropoutRate", "causal"); GetMetadata also
                // writes "DropoutRate" and "Causal". A model saved before the causal flag existed has neither and was
                // built bidirectional (the self-attention was unmasked), so a missing flag restores it that way.
                string causalKey = additionalParams is not null && additionalParams.ContainsKey("causal") ? "causal" : "Causal";
                bool? parsedCausal = TryGetBool(additionalParams, causalKey);
                if (additionalParams is not null && additionalParams.ContainsKey(causalKey) && !parsedCausal.HasValue)
                {
                    throw new InvalidOperationException(
                        $"TransformerDecoderLayer has invalid '{causalKey}' metadata '{additionalParams[causalKey]}'; expected true or false.");
                }

                bool causal = parsedCausal ?? false;
                double dropoutRate = TryGetDouble(additionalParams, "dropoutRate") ?? TryGetDouble(additionalParams, "DropoutRate") ?? 0.0;
                var ctor = type.GetConstructor(new Type[] { typeof(int), typeof(int), typeof(int), activationFuncType, typeof(double), typeof(bool) });
                if (ctor is null)
                {
                    throw new MissingLayerCtorException(
                        "Cannot find TransformerDecoderLayer constructor with (int numHeads, int feedForwardDim, int sequenceLength, IActivationFunction<T>?, double dropoutRate, bool causal).");
                }
                instance = ctor.Invoke(new object?[] { numHeads, feedForwardDim, sequenceLength, activation, dropoutRate, causal });
            }
            else if (genericDef == typeof(SelfAttentionLayer<>))
            {
                // SelfAttentionLayer(int sequenceLength, int embeddingDimension, int headCount = 8, IActivationFunction<T>? = null)
                if (inputShape.Length < 2)
                {
                    throw new InvalidOperationException("SelfAttentionLayer requires input shape [sequenceLength, embeddingDimension].");
                }

                int seqLen = inputShape[0];
                int embDim = inputShape[1];
                int headCount = TryGetInt(additionalParams, "HeadCount") ?? ResolveDefaultHeadCount(embDim);

                var activationFuncType = typeof(IActivationFunction<>).MakeGenericType(typeof(T));
                var ctor = type.GetConstructor(new Type[] { typeof(int), typeof(int), typeof(int), activationFuncType });
                if (ctor is null)
                {
                    throw new MissingLayerCtorException("Cannot find SelfAttentionLayer constructor with (int, int, int, IActivationFunction<T>).");
                }
                object? activation = TryCreateActivationInstance(additionalParams, "ScalarActivationType", activationFuncType);
                instance = ctor.Invoke(new object?[] { seqLen, embDim, headCount, activation });
            }
            else if (genericDef == typeof(AttentionLayer<>))
            {
                // AttentionLayer(int inputSize, int attentionSize, IActivationFunction<T>? = null)
                int inputSize = inputShape[0];
                int attentionSize = outputShape[0];

                var activationFuncType = typeof(IActivationFunction<>).MakeGenericType(typeof(T));
                var ctor = type.GetConstructor(new Type[] { typeof(int), typeof(int), activationFuncType });
                if (ctor is null)
                {
                    throw new MissingLayerCtorException("Cannot find AttentionLayer constructor with (int, int, IActivationFunction<T>).");
                }
                object? activation = TryCreateActivationInstance(additionalParams, "ScalarActivationType", activationFuncType);
                instance = ctor.Invoke(new object?[] { inputSize, attentionSize, activation });
            }
            else if (genericDef == typeof(InternImageBlockLayer<>))
            {
                int channels = TryGetInt(additionalParams, "Channels") ?? inputShape[0];
                int groups = TryGetInt(additionalParams, "Groups") ?? 1;
                var ctor = type.GetConstructor(new[] { typeof(int), typeof(int) });
                if (ctor is null)
                    throw new MissingLayerCtorException("Cannot find InternImageBlockLayer constructor with (int, int).");
                instance = ctor.Invoke(new object[] { channels, groups });
            }
            else if (genericDef == typeof(GraphAttentionLayer<>))
            {
                // GraphAttentionLayer(int inputFeatures, int outputFeatures, int numHeads = 1, double alpha = 0.2, double dropoutRate = 0.0, IActivationFunction<T>? = null)
                //
                // THE LAST AXIS, NOT THE FIRST -- the same rule the three sibling graph branches state:
                // "Graph tensors may include leading batch/node axes, so the feature width is always the
                // final axis." Reading axis 0 meant a rank-2 [numNodes, features] record reconstructed
                // inputFeatures = numNodes, so the layer was rebuilt at the wrong width and SetParameters
                // then rejected the saved vector -- or worse, accepted a coincidentally-matching one.
                int inputFeatures = inputShape[inputShape.Length - 1];
                int numHeads = TryGetInt(additionalParams, "NumHeads") ?? 1;
                bool concatenateHeads = TryGetBool(additionalParams, "ConcatenateHeads") ?? false;
                int outputWidth = outputShape[outputShape.Length - 1];
                int outputFeatures = TryGetInt(additionalParams, "HeadOutputFeatures")
                    ?? (concatenateHeads ? outputWidth / Math.Max(numHeads, 1) : outputWidth);
                double alpha = TryGetDouble(additionalParams, "Alpha") ?? 0.2;
                double dropout = TryGetDouble(additionalParams, "DropoutRate") ?? 0.0;

                var activationFuncType = typeof(IActivationFunction<>).MakeGenericType(typeof(T));
                var initStrategyType = typeof(IInitializationStrategy<>).MakeGenericType(typeof(T));
                // Try the current 8-param constructor, then legacy signatures.
                var ctor = type.GetConstructor(new Type[] { typeof(int), typeof(int), typeof(int), typeof(double), typeof(double), activationFuncType, initStrategyType, typeof(bool) })
                        ?? type.GetConstructor(new Type[] { typeof(int), typeof(int), typeof(int), typeof(double), typeof(double), activationFuncType, initStrategyType })
                        ?? type.GetConstructor(new Type[] { typeof(int), typeof(int), typeof(int), typeof(double), typeof(double), activationFuncType });
                if (ctor is null)
                {
                    throw new MissingLayerCtorException("Cannot find GraphAttentionLayer constructor with expected signature.");
                }
                object? activation = TryCreateActivationInstance(additionalParams, "ScalarActivationType", activationFuncType);

                // If the activation is LeakyReLU, restore the alpha parameter
                double? leakyAlpha = TryGetDouble(additionalParams, "LeakyReLUAlpha");
                if (leakyAlpha.HasValue && activation != null)
                {
                    var leakyType = typeof(LeakyReLUActivation<>).MakeGenericType(typeof(T));
                    if (leakyType.IsInstanceOfType(activation))
                    {
                        activation = Activator.CreateInstance(leakyType, leakyAlpha.Value);
                    }
                }

                instance = ctor.GetParameters().Length switch
                {
                    8 => ctor.Invoke(new object?[] { inputFeatures, outputFeatures, numHeads, alpha, dropout, activation, null, concatenateHeads }),
                    7 => ctor.Invoke(new object?[] { inputFeatures, outputFeatures, numHeads, alpha, dropout, activation, null }),
                    _ => ctor.Invoke(new object?[] { inputFeatures, outputFeatures, numHeads, alpha, dropout, activation })
                };
            }
            else if (genericDef == typeof(GraphConvolutionalLayer<>))
            {
                // Graph tensors may include leading batch/node axes, so the feature
                // width is always the final axis.
                int inputFeatures = inputShape[inputShape.Length - 1];
                int outputFeatures = outputShape[outputShape.Length - 1];
                bool useBias = TryGetBool(additionalParams, "UseBias") ?? true;

                var activationFuncType = typeof(IActivationFunction<>).MakeGenericType(typeof(T));
                var initStrategyType = typeof(IInitializationStrategy<>).MakeGenericType(typeof(T));
                object? activation = TryCreateActivationInstance(additionalParams, "ScalarActivationType", activationFuncType);

                // Reconstruct with implicitIdentityWhenUnset: true so a deserialized /
                // cloned graph layer tolerates a missing adjacency (falls back to a
                // self-loop identity) instead of throwing — the serialization path
                // does not carry the runtime-set adjacency, and a model that supplies a
                // real graph at runtime (e.g. GraphNeuralNetwork.SetAdjacencyMatrix)
                // simply overwrites the fallback. Direct construction via the 3-arg
                // ctor keeps the strict "a GCN requires a graph" contract (Kipf &
                // Welling 2017) that the layer's unit tests assert.
                // Prefer the full constructor so the serialized bias policy is
                // restored exactly. The four/three-argument fallbacks retain
                // compatibility with older layer assemblies.
                var ctor6 = type.GetConstructor(new Type[]
                {
                typeof(int), typeof(int), activationFuncType, typeof(bool),
                typeof(bool), initStrategyType
                });
                if (ctor6 is not null)
                {
                    instance = ctor6.Invoke(new object?[]
                    {
                    inputFeatures, outputFeatures, activation, true, useBias, null
                    });
                }
                else
                {
                    var ctor4 = type.GetConstructor(new Type[]
                    {
                    typeof(int), typeof(int), activationFuncType, typeof(bool)
                    });
                    if (ctor4 is not null)
                    {
                        instance = ctor4.Invoke(new object?[]
                        {
                        inputFeatures, outputFeatures, activation, true
                        });
                    }
                    else
                    {
                        var ctor = type.GetConstructor(new Type[]
                        {
                        typeof(int), typeof(int), activationFuncType
                        });
                        if (ctor is null)
                        {
                            throw new MissingLayerCtorException("Cannot find GraphConvolutionalLayer constructor with expected signature.");
                        }
                        instance = ctor.Invoke(new object?[] { inputFeatures, outputFeatures, activation });
                    }
                }
            }
            else if (genericDef == typeof(GraphSAGELayer<>))
            {
                // GraphSAGELayer(int inputFeatures, int outputFeatures, SAGEAggregatorType,
                //                bool normalize, IActivationFunction<T>?, IInitializationStrategy<T>?)
                // — Hamilton et al. 2017 "Inductive Representation Learning on Large Graphs":
                // GraphSAGE samples and aggregates neighborhood features. Default ctor
                // exposes the paper's per-layer parameters (input/output dim, aggregator
                // type, L2-normalize-output flag) plus AiDotNet's standard activation +
                // init-strategy slots. The init strategy defaults to Eager / Xavier; we
                // pass null so the layer applies its default at construction time.
                // Read feature dim from the LAST axis: serialized graph tensors are
                // [numNodes, features] (rank 2) or [batch, numNodes, features] (rank 3),
                // so axis 0 would be node count or batch — never the feature width.
                int inputFeatures = inputShape[inputShape.Length - 1];
                int outputFeatures = outputShape[outputShape.Length - 1];
                int aggType = TryGetInt(additionalParams, "AggregatorType") ?? 0;
                bool normalize = TryGetBool(additionalParams, "Normalize") ?? true;

                var activationFuncType = typeof(IActivationFunction<>).MakeGenericType(typeof(T));
                var initStrategyType = typeof(IInitializationStrategy<>).MakeGenericType(typeof(T));
                var ctor = type.GetConstructor(new Type[] { typeof(int), typeof(int), typeof(SAGEAggregatorType), typeof(bool), activationFuncType, initStrategyType });
                if (ctor is null)
                {
                    throw new MissingLayerCtorException("Cannot find GraphSAGELayer constructor with expected signature.");
                }
                object? activation = TryCreateActivationInstance(additionalParams, "ScalarActivationType", activationFuncType);
                instance = ctor.Invoke(new object?[] { inputFeatures, outputFeatures, (SAGEAggregatorType)aggType, normalize, activation, null });
            }
            else if (genericDef == typeof(GraphIsomorphismLayer<>))
            {
                // GraphIsomorphismLayer(int inputFeatures, int outputFeatures, int mlpHiddenDim,
                //                       bool learnEpsilon, double epsilon,
                //                       IActivationFunction<T>?, IInitializationStrategy<T>?)
                // — Xu et al. 2019, "How Powerful are Graph Neural Networks?" (GIN).
                // GIN updates h_v <- MLP((1+epsilon) * h_v + sum_u h_u). Default ctor
                // exposes the paper's MLP hidden dim, the learnable / fixed epsilon
                // pair, plus the standard activation + init-strategy slots.
                // Read feature dim from the LAST axis: serialized graph tensors are
                // [numNodes, features] (rank 2) or [batch, numNodes, features] (rank 3),
                // so axis 0 would be node count or batch — never the feature width.
                int inputFeatures = inputShape[inputShape.Length - 1];
                int outputFeatures = outputShape[outputShape.Length - 1];
                // Default to -1, matching the constructor default at
                // GraphIsomorphismLayer.cs:163, which then resolves the MLP
                // hidden dim to outputFeatures inside the layer ctor (line 174).
                // Hard-coding 64 here would silently produce a different
                // MLP shape than the original network for any GIN whose
                // outputFeatures != 64, breaking weight reattachment.
                int mlpHiddenDim = TryGetInt(additionalParams, "MlpHiddenDim") ?? -1;
                bool learnEpsilon = TryGetBool(additionalParams, "LearnEpsilon") ?? true;
                double initialEpsilon = TryGetDouble(additionalParams, "InitialEpsilon") ?? 0.0;

                var activationFuncType = typeof(IActivationFunction<>).MakeGenericType(typeof(T));
                var initStrategyType = typeof(IInitializationStrategy<>).MakeGenericType(typeof(T));
                var ctor = type.GetConstructor(new Type[] { typeof(int), typeof(int), typeof(int), typeof(bool), typeof(double), activationFuncType, initStrategyType });
                if (ctor is null)
                {
                    throw new MissingLayerCtorException("Cannot find GraphIsomorphismLayer constructor with expected signature.");
                }
                object? activation = TryCreateActivationInstance(additionalParams, "ScalarActivationType", activationFuncType);
                instance = ctor.Invoke(new object?[] { inputFeatures, outputFeatures, mlpHiddenDim, learnEpsilon, initialEpsilon, activation, null });
            }
            else if (genericDef == typeof(AiDotNet.NeuralNetworks.Layers.FlashAttentionLayer<>))
            {
                instance = CreateFlashAttentionLayer<T>(type, inputShape, additionalParams);
            }
            else if (genericDef == typeof(AiDotNet.Inference.CachedMultiHeadAttention<>))
            {
                instance = CreateCachedMultiHeadAttention<T>(type, inputShape, additionalParams);
            }
            else if (genericDef == typeof(AiDotNet.Inference.PagedCachedMultiHeadAttention<>))
            {
                instance = CreatePagedCachedMultiHeadAttention<T>(type, inputShape, additionalParams);
            }
            else if (genericDef == typeof(AiDotNet.LoRA.Adapters.MultiLoRAAdapter<>))
            {
                instance = CreateMultiLoRAAdapter<T>(type, inputShape, outputShape, additionalParams);
            }
            else if (genericDef == typeof(NeuralNetworks.Layers.MemoryReadLayer<>))
            {
                // MemoryReadLayer(int memoryDimension, int outputDimension, IActivationFunction<T>?)
                // memoryDimension is a free parameter — the default MemoryNetwork wires
                // memory == output == embeddingSize, so fall back to output size if the
                // serialized metadata doesn't pin it explicitly. inputDimension is
                // resolved lazily on the first forward (lazy-shape contract).
                //
                // Output dim comes from the LAST axis of the serialized output shape,
                // not Shape[0]. A batched output shape `[batch, features]` would
                // otherwise reconstruct outputDim = batch (which is wrong, would
                // make weights `[memoryDim, batch]`). Picking the last axis matches
                // the MemoryReadLayer Forward contract (output features in the
                // trailing axis) and the BottleneckBlock width-axis fix shipped
                // in e0c78b820.
                int outputDim = outputShape[outputShape.Length - 1];
                int memoryDim = TryGetInt(additionalParams, "MemoryDimension") ?? outputDim;

                var activationFuncType = typeof(IActivationFunction<>).MakeGenericType(typeof(T));
                var ctor = type.GetConstructor(new Type[] { typeof(int), typeof(int), activationFuncType });
                if (ctor is null)
                {
                    throw new MissingLayerCtorException("Cannot find MemoryReadLayer constructor with (int memoryDimension, int outputDimension, IActivationFunction<T>?).");
                }
                object? activation = TryCreateActivationInstance(additionalParams, "ScalarActivationType", activationFuncType);
                instance = ctor.Invoke(new object?[] { memoryDim, outputDim, activation });
            }
            else if (genericDef == typeof(NeuralNetworks.Layers.MemoryWriteLayer<>))
            {
                // MemoryWriteLayer(int memoryDimension, IActivationFunction<T>?)
                // inputDimension is resolved lazily on the first forward (lazy-shape contract).
                // Use the LAST axis of the serialized output shape so a batched
                // shape `[batch, memoryDim]` reconstructs the actual feature
                // dim, not the batch count.
                int memoryDim = TryGetInt(additionalParams, "MemoryDimension")
                    ?? outputShape[outputShape.Length - 1];

                var activationFuncType = typeof(IActivationFunction<>).MakeGenericType(typeof(T));
                var ctor = type.GetConstructor(new Type[] { typeof(int), activationFuncType });
                if (ctor is null)
                {
                    throw new MissingLayerCtorException("Cannot find MemoryWriteLayer constructor with (int memoryDimension, IActivationFunction<T>?).");
                }
                object? activation = TryCreateActivationInstance(additionalParams, "ScalarActivationType", activationFuncType);
                instance = ctor.Invoke(new object?[] { memoryDim, activation });
            }
            else if (genericDef == typeof(Conv1DLayer<>))
            {
                // Conv1DLayer(inputChannels?, outputChannels, kernelSize, dilation,
                // stride, padding?, activation?). The conv hyper-parameters are not
                // recoverable from the input/output shapes, so they come from the
                // metadata written by Conv1DLayer.GetMetadata(). When InputChannels
                // is known we use the eager ctor (concrete ParameterCount → the
                // per-layer Clone fast path and SetParameters both line up); the
                // lazy ctor still works because SetParameters infers inputChannels
                // from the restored parameter-vector length.
                int outputChannels = TryGetInt(additionalParams, "OutputChannels")
                    ?? (outputShape.Length > 0 ? outputShape[0] : 1);
                int kernelSize = TryGetInt(additionalParams, "KernelSize") ?? 3;
                int dilation = TryGetInt(additionalParams, "Dilation") ?? 1;
                int stride = TryGetInt(additionalParams, "Stride") ?? 1;
                int padding = TryGetInt(additionalParams, "Padding") ?? ((kernelSize - 1) * dilation / 2);
                int? inputChannels = TryGetInt(additionalParams, "InputChannels");
                // Absent in layers saved before grouped convolution existed, all of which were dense.
                int groups = TryGetInt(additionalParams, "Groups") ?? 1;

                var activationFuncType = typeof(IActivationFunction<>).MakeGenericType(typeof(T));
                object? activation = TryCreateActivationInstance(additionalParams, "ScalarActivationType", activationFuncType);
                if (activation is null && additionalParams is not null && additionalParams.ContainsKey("ScalarActivationType"))
                    throw new InvalidOperationException($"Failed to deserialize activation function of type '{additionalParams["ScalarActivationType"]}' for Conv1DLayer.");

                instance = (inputChannels.HasValue && inputChannels.Value > 0)
                    ? new Conv1DLayer<T>(inputChannels.Value, outputChannels, kernelSize, dilation, stride, padding, activation as IActivationFunction<T>, groups: groups)
                    : new Conv1DLayer<T>(outputChannels, kernelSize, dilation, stride, padding, activation as IActivationFunction<T>, groups: groups);
            }
            else if (genericDef == typeof(Conv1DTransposeLayer<>))
            {
                // Conv1DTransposeLayer(inputChannels?, outputChannels, kernelSize, stride,
                // padding?, outputPadding, dilation, activation?). Hyper-parameters come
                // from Conv1DTransposeLayer.GetMetadata(); eager ctor when InputChannels
                // is known, else lazy (SetParameters infers C_in from the vector length).
                int outputChannels = TryGetInt(additionalParams, "OutputChannels")
                    ?? (outputShape.Length > 0 ? outputShape[0] : 1);
                int kernelSize = TryGetInt(additionalParams, "KernelSize") ?? 1;
                int stride = TryGetInt(additionalParams, "Stride") ?? 1;
                int outputPadding = TryGetInt(additionalParams, "OutputPadding") ?? 0;
                int dilation = TryGetInt(additionalParams, "Dilation") ?? 1;
                int padding = TryGetInt(additionalParams, "Padding") ?? ((kernelSize - stride) / 2);
                int? inputChannels = TryGetInt(additionalParams, "InputChannels");

                var activationFuncType = typeof(IActivationFunction<>).MakeGenericType(typeof(T));
                object? activation = TryCreateActivationInstance(additionalParams, "ScalarActivationType", activationFuncType);
                if (activation is null && additionalParams is not null && additionalParams.ContainsKey("ScalarActivationType"))
                    throw new InvalidOperationException($"Failed to deserialize activation function of type '{additionalParams["ScalarActivationType"]}' for Conv1DTransposeLayer.");

                instance = (inputChannels.HasValue && inputChannels.Value > 0)
                    ? new Conv1DTransposeLayer<T>(inputChannels.Value, outputChannels, kernelSize, stride, padding, outputPadding, dilation, activation as IActivationFunction<T>)
                    : new Conv1DTransposeLayer<T>(outputChannels, kernelSize, stride, padding, outputPadding, dilation, activation as IActivationFunction<T>);
            }
            else if (genericDef == typeof(HiFiGANResBlockLayer<>))
            {
                // HiFiGANResBlockLayer(channels, kernelSizes?, dilations?) — fully
                // reconstructable from metadata; SetParameters restores the inner convs.
                int channels = TryGetInt(additionalParams, "Channels")
                    ?? (outputShape.Length > 0 ? outputShape[0] : 1);
                int[]? kernelSizes = TryGetIntArray(additionalParams, "KernelSizes");
                int[]? dilations = TryGetIntArray(additionalParams, "Dilations");
                instance = new HiFiGANResBlockLayer<T>(channels, kernelSizes, dilations);
            }
            else if (genericDef == typeof(WaveNetResidualBlockLayer<>))
            {
                // WaveNetResidualBlockLayer(channels, kernelSize, dilation) — fully
                // reconstructable from metadata; SetParameters restores the inner convs.
                int channels = TryGetInt(additionalParams, "Channels")
                    ?? (outputShape.Length > 0 ? outputShape[0] : 1);
                int kernelSize = TryGetInt(additionalParams, "KernelSize") ?? 3;
                int dilation = TryGetInt(additionalParams, "Dilation") ?? 1;
                instance = new WaveNetResidualBlockLayer<T>(channels, kernelSize, dilation);
            }
            else if (genericDef == typeof(DepthwiseConv1DLayer<>))
            {
                // DepthwiseConv1DLayer(channels, kernelSize, multiplier, stride, padding) — fully
                // reconstructable from metadata; SetParameters restores the kernel/bias.
                int channels = TryGetInt(additionalParams, "Channels")
                    ?? (outputShape.Length > 0 ? outputShape[0] : 1);
                int kernelSize = TryGetInt(additionalParams, "KernelSize") ?? 3;
                int multiplier = TryGetInt(additionalParams, "Multiplier") ?? 1;
                int stride = TryGetInt(additionalParams, "Stride") ?? 1;
                int padding = TryGetInt(additionalParams, "Padding") ?? ((kernelSize - 1) / 2);
                instance = new DepthwiseConv1DLayer<T>(channels, kernelSize, multiplier, stride, padding);
            }
            else if (genericDef == typeof(ContextNetBlockLayer<>))
            {
                // ContextNetBlockLayer is fully reconstructable from its paper-defined block state;
                // SetParameters and ILayerSerializationExtras restore trainable weights and BN state.
                int inputChannels = TryGetInt(additionalParams, "InputChannels")
                    ?? (inputShape.Length > 0 ? inputShape[0] : 1);
                int outputChannels = TryGetInt(additionalParams, "OutputChannels")
                    ?? (outputShape.Length > 0 ? outputShape[0] : 1);
                int kernelSize = TryGetInt(additionalParams, "KernelSize") ?? 5;
                int numConvolutions = TryGetInt(additionalParams, "NumConvolutions") ?? 5;
                int seReductionRatio = TryGetInt(additionalParams, "SeReductionRatio") ?? 8;
                double dropoutRate = TryGetDouble(additionalParams, "DropoutRate") ?? 0.0;
                int stride = TryGetInt(additionalParams, "Stride") ?? 1;
                bool useResidual = TryGetBool(additionalParams, "UseResidual") ?? true;
                // 0, NOT AN INVENTED 2027. A seed is consumed at construction and the RNG state has
                // already advanced past it by the time a trained layer is serialized, so a persisted or
                // invented seed describes nothing about the restored layer -- it only looks meaningful.
                // The NHiTSStackTensor branch reasons this way for the same concept; this now matches it.
                int seed = TryGetInt(additionalParams, "Seed") ?? 0;
                instance = new ContextNetBlockLayer<T>(
                    inputChannels, outputChannels, kernelSize, numConvolutions,
                    seReductionRatio, dropoutRate, stride, useResidual, seed);
            }
            else if (genericDef == typeof(CitrinetBlockLayer<>))
            {
                // CitrinetBlockLayer(channels, kernelSize, numSubBlocks, seReductionRatio, dropoutRate,
                // stride) — fully reconstructable from metadata; SetParameters restores the inner
                // depthwise/pointwise convs, BNs, and SE in TrainableSubLayers order.
                int channels = TryGetInt(additionalParams, "Channels")
                    ?? (outputShape.Length > 0 ? outputShape[0] : 1);
                int kernelSize = TryGetInt(additionalParams, "KernelSize") ?? 3;
                int numSubBlocks = TryGetInt(additionalParams, "NumSubBlocks") ?? 5;
                int seReductionRatio = TryGetInt(additionalParams, "SeReductionRatio") ?? 8;
                double dropoutRate = TryGetDouble(additionalParams, "DropoutRate") ?? 0.0;
                int stride = TryGetInt(additionalParams, "Stride") ?? 1;
                instance = new CitrinetBlockLayer<T>(channels, kernelSize, numSubBlocks, seReductionRatio, dropoutRate, stride);
            }
            else if (genericDef == typeof(DepthwiseSeparableConvolutionalLayer<>))
            {
                // DepthwiseSeparableConvolutionalLayer(int outputDepth, int kernelSize, int stride, int padding,
                //                                      IActivationFunction<T>?)
                // This layer had NO case here at all, so it fell through to the generic reconstruction path and was
                // rebuilt with a guessed output depth. Its parameter count is
                //   inputDepth * (kernelSize^2 + outputDepth) + outputDepth,
                // so a wrong outputDepth makes the layer reject its own saved weights — Clone() and
                // Clone_AfterTraining threw "Expected 2000 parameters, but got 5136" (a block built with
                // outputDepth 96 came back as 32). The layer now publishes these four values in GetMetadata. (#1789)
                int dsKernelSize = TryGetInt(additionalParams, "FilterSize") ?? 3;
                int dsStride = TryGetInt(additionalParams, "Stride") ?? 1;
                int dsPadding = TryGetInt(additionalParams, "Padding") ?? 0;
                // Prefer the published depth; fall back to the declared output shape, whose last axis carries
                // outputDepth for this layer (its base output shape is [-1, -1, outputDepth]).
                int dsOutputDepth = TryGetInt(additionalParams, "OutputDepth")
                    ?? (outputShape.Length > 0 ? outputShape[outputShape.Length - 1] : 1);

                // Constructed DIRECTLY rather than through GetConstructor/Invoke: T is a compile-time type parameter
                // of this method, so the concrete layer type is known here and no reflection is needed. That keeps
                // this case type-checked at compile time and avoids the reflection cost the ctor-matching paths pay.
                // (The one unavoidable reflective step is materializing the activation, whose type arrives as a
                // string in the metadata.)
                var dsActivationType = typeof(IActivationFunction<>).MakeGenericType(typeof(T));
                object? dsActivationObj = TryCreateActivationInstance(additionalParams, "ScalarActivationType", dsActivationType);
                if (dsActivationObj is null && additionalParams is not null
                    && additionalParams.TryGetValue("ScalarActivationType", out object? dsActivationTypeName))
                    throw new InvalidOperationException(
                        $"Failed to deserialize activation function of type '{dsActivationTypeName}' for DepthwiseSeparableConvolutionalLayer.");

                instance = new DepthwiseSeparableConvolutionalLayer<T>(
                    dsOutputDepth, dsKernelSize, dsStride, dsPadding, dsActivationObj as IActivationFunction<T>);
                // Left lazy on purpose: the caller resolves it from the layer's own serialized input shape, and
                // SetParameters can still infer inputDepth from the parameter vector if that shape is unavailable.
            }
            else if (genericDef == typeof(ConvolutionalLayer<>))
            {
                // ConvolutionalLayer(int outputDepth, int kernelSize, int stride, int padding, IActivationFunction<T>?, IInitializationStrategy<T>?)
                // Spatial dims (H/W) and inputDepth are resolved on the first Forward call via OnFirstForward.
                // The serialized inputShape/outputShape arrays are used only to size the weights via SetParameters
                // after construction — they do not feed the constructor anymore.
                int kernelSize = TryGetInt(additionalParams, "FilterSize") ?? 3;
                int stride = TryGetInt(additionalParams, "Stride") ?? 1;
                int padding = TryGetInt(additionalParams, "Padding") ?? 0;
                int groups = TryGetInt(additionalParams, "Groups") ?? 1; // #639 depthwise marker
                BiasMode biasMode = TryGetEnum<BiasMode>(additionalParams, "BiasMode") ?? BiasMode.Unspecified;
                // outputShape can be rank-4 [batch, depth, height, width] (NCHW) when
                // serialized after a batched forward, OR rank-3 [depth, height, width]
                // when GetOutputShape() returns the layer-only shape (no batch axis).
                // In rank-3, outputShape[1] is HEIGHT, not depth — reading axis 1 in
                // both cases produces wrong-depth weights on Clone() and breaks
                // SetParameters with "Expected N, but got M".
                int outputDepth = outputShape.Length switch
                {
                    >= 4 => outputShape[1],
                    3 => outputShape[0],
                    _ => outputShape[0]
                };

                var activationFuncType = typeof(IActivationFunction<>).MakeGenericType(typeof(T));
                var initStrategyType = typeof(AiDotNet.Initialization.IInitializationStrategy<>).MakeGenericType(typeof(T));
                // Try the 7-param ctor first (added nonlinearityForInit for paper-faithful
                // Conv→BN→LeakyReLU init gain). Fall back to the 6-param ctor for
                // backwards compatibility with older builds.
                // #639: prefer the 8-param ctor that carries `groups` (depthwise) when present.
                var ctor9 = type.GetConstructor(new Type[] { typeof(int), typeof(int), typeof(int), typeof(int), activationFuncType, initStrategyType, activationFuncType, typeof(int), typeof(BiasMode) });
                var ctor8 = type.GetConstructor(new Type[] { typeof(int), typeof(int), typeof(int), typeof(int), activationFuncType, initStrategyType, activationFuncType, typeof(int) });
                var ctor7 = type.GetConstructor(new Type[] { typeof(int), typeof(int), typeof(int), typeof(int), activationFuncType, initStrategyType, activationFuncType });
                var ctor = ctor9 ?? ctor8 ?? ctor7 ?? type.GetConstructor(new Type[] { typeof(int), typeof(int), typeof(int), typeof(int), activationFuncType, initStrategyType });
                if (ctor is null)
                {
                    throw new MissingLayerCtorException($"Cannot find ConvolutionalLayer constructor.");
                }
                object? activation = TryCreateActivationInstance(additionalParams, "ScalarActivationType", activationFuncType);
                if (activation is null && additionalParams is not null && additionalParams.ContainsKey("ScalarActivationType"))
                    throw new InvalidOperationException($"Failed to deserialize activation function of type '{additionalParams["ScalarActivationType"]}' for ConvolutionalLayer.");
                // Pass null for nonlinearityForInit on deserialization — weights are
                // restored from the saved parameter vector, so InitializeWeights
                // never runs and the gain choice is moot for the clone path.
                instance = ctor9 is not null
                    ? ctor.Invoke(new object?[] { outputDepth, kernelSize, stride, padding, activation, null, null, groups, biasMode })
                    : ctor8 is not null
                        ? ctor.Invoke(new object?[] { outputDepth, kernelSize, stride, padding, activation, null, null, groups })
                    : ctor7 is not null
                        ? ctor.Invoke(new object?[] { outputDepth, kernelSize, stride, padding, activation, null, null })
                        : ctor.Invoke(new object?[] { outputDepth, kernelSize, stride, padding, activation, null });

                // Pre-resolve the lazy layer using the serialized inputShape so SetParameters
                // sees the correct InputDepth and the kernel/bias counts match the saved
                // parameter vector exactly. Without this the auto-resolve heuristic in
                // ConvolutionalLayer.SetParameters can pick a different InputDepth than the
                // original (especially when outputDepth × kernelSize² happens to factor the
                // saved parameter count more than one way), and Clone()/DeepCopy() throw
                // "Expected N parameters, but got M".
                // Saved inputShape format: [batch, channels, height, width] (NCHW); some
                // legacy paths serialize without the batch dim, so accept rank 3 too.
                // Note: the rank-validation switch below now handles ALL ranks (not
                // just >= 3) — rank-1 and rank-2 payloads fall through to the
                // default branch and throw, instead of silently bypassing the
                // ConvolutionalLayer pre-resolve when inputShape.Length < 3 left
                // the layer in its lazy state (PR #1389 review C8oz1 — gate moved
                // from inputShape.Length >= 3 to inputShape != null so malformed
                // ranks fail fast). The previous `>= 3` guard was a relic from
                // when the switch only had the rank-3/rank-4 cases and rank-1/2
                // would have crashed on `inputShape[2]` — now they're explicitly
                // rejected with a clear error.
                if (instance is ConvolutionalLayer<T> conv && inputShape != null)
                {
                    // Saved-record axes: rank-4 = [batch, channels, H, W],
                    // rank-3 = [channels, H, W] (legacy unbatched). Any other
                    // rank is malformed and must fail fast — silently
                    // reinterpreting a rank-5 or rank-6 payload's leading
                    // axes as the legacy [C, H, W] layout would deserialize
                    // ConvolutionalLayer with the wrong channels/InputDepth
                    // and produce a Clone that disagrees with the original
                    // model's contract several layers downstream.
                    int savedInDepth, savedInH, savedInW;
                    switch (inputShape.Length)
                    {
                        case 4:
                            savedInDepth = inputShape[1];
                            savedInH = inputShape[2];
                            savedInW = inputShape[3];
                            break;
                        case 3:
                            savedInDepth = inputShape[0];
                            savedInH = inputShape[1];
                            savedInW = inputShape[2];
                            break;
                        default:
                            throw new InvalidOperationException(
                                $"ConvolutionalLayer deserialize: saved inputShape rank must be 3 ([C, H, W]) " +
                                $"or 4 ([N, C, H, W]); got rank {inputShape.Length} ([{string.Join(", ", inputShape)}]). " +
                                "This usually indicates a corrupted layer record or a forward-incompatible " +
                                "newer-format payload — abort deserialize rather than silently misinterpret " +
                                "the trailing axes.");
                    }

                    // Three branches based on what the saved inputShape resolved
                    // by serialize time:
                    //
                    // (a) InputDepth concrete: pre-resolve so SetParameters sees
                    //     the correct InputDepth and the kernel/bias counts match
                    //     the saved parameter vector exactly. Without this the
                    //     auto-resolve heuristic in ConvolutionalLayer.SetParameters
                    //     can pick a different InputDepth than the original
                    //     (especially when outputDepth × kernelSize² happens to
                    //     factor the saved parameter count more than one way),
                    //     and Clone()/DeepCopy() throw "Expected N parameters,
                    //     but got M". Spatial dims that were never forwarded
                    //     fall back to Math.Max(1, kernelSize) so
                    //     ConvolutionalLayer.OnFirstForward's kernel-size
                    //     constraint (inH + 2*Padding >= KernelSize) passes —
                    //     DCGAN's discriminator (kernel=4, padding=1, needs
                    //     inH >= 2) is the canary. The stored OutputShape after
                    //     this resolve is a placeholder; the first real Forward
                    //     call recomputes the actual output tensor dimensions
                    //     from the real input.
                    //
                    // (b) InputDepth deferred (saved as -1 because the layer
                    //     was serialized before its first Forward): skip the
                    //     pre-resolve entirely. ConvolutionalLayer.SetParameters
                    //     has its own auto-resolve fallback (~ line 1598) that
                    //     derives InputDepth from the saved parameter vector's
                    //     length — (length - OutputDepth) / (OutputDepth *
                    //     KernelSize²) — and that fallback uses KernelSize as
                    //     the spatial placeholder. Pre-resolving with a
                    //     placeholder InputDepth=1 would have locked
                    //     InputDepth=1 into the layer's state, then Forward
                    //     with the real RGB-3 input would throw
                    //     "Expected input depth 1, but got 3" before the lazy
                    //     resolve had a chance to fire. This is the failure
                    //     mode that surfaced on DCGAN clones where the
                    //     discriminator's layers had never seen the
                    //     [3, 64, 64] image input at clone time (the test's
                    //     pre-clone Predict only runs the generator).
                    //
                    // (c) inputShape supplied but malformed (rank < 3 case
                    //     handled by the outer guard).
                    if (savedInDepth > 0)
                    {
                        int spatialFallback = Math.Max(1, kernelSize);
                        int inH = savedInH > 0 ? savedInH : spatialFallback;
                        int inW = savedInW > 0 ? savedInW : spatialFallback;
                        conv.ResolveShapesOnly(new[] { savedInDepth, inH, inW });
                    }
                }
            }
            else if (genericDef == typeof(Conv3DLayer<>))
            {
                // Conv3DLayer(int outputChannels, int kernelSize, int stride, int padding, IActivationFunction<T>?)
                // — lazy ctor; spatial dims (D/H/W) and inputChannels resolved on first Forward.
                // outputShape can be:
                //   rank-5 [batch, channels, depth, height, width] (NCDHW after batched forward)
                //   rank-4 [channels, depth, height, width]        (layer-only OutputShape)
                // Reading axis 1 in rank-4 returns DEPTH, not channels — same trap as
                // ConvolutionalLayer. Switch on rank explicitly.
                int outputChannels = outputShape.Length switch
                {
                    >= 5 => outputShape[1],
                    4 => outputShape[0],
                    _ => outputShape.Length > 0 ? outputShape[0] : 1
                };
                int kernelSize = TryGetInt(additionalParams, "KernelSize") ?? 3;
                int stride = TryGetInt(additionalParams, "Stride") ?? 1;
                int padding = TryGetInt(additionalParams, "Padding") ?? 0;

                var activationFuncType = typeof(IActivationFunction<>).MakeGenericType(typeof(T));
                var ctor = type.GetConstructor(new Type[] { typeof(int), typeof(int), typeof(int), typeof(int), activationFuncType });
                if (ctor is null)
                    throw new MissingLayerCtorException("Cannot find Conv3DLayer constructor with expected signature.");
                var activation = TryRestoreActivation<T>(additionalParams);
                instance = ctor.Invoke(new object?[] { outputChannels, kernelSize, stride, padding, activation });

                // Pre-resolve from saved inputShape so SetParameters sees the correct
                // InputChannels and matches the saved parameter count.
                // inputShape is rank-4 [channels, depth, height, width] for the layer-only
                // OutputShape, or rank-5 [batch, channels, depth, height, width] post-batch.
                if (instance is Conv3DLayer<T> conv3d && inputShape != null && inputShape.Length >= 4)
                {
                    int inC, inD, inH, inW;
                    if (inputShape.Length == 5)
                    {
                        inC = inputShape[1] > 0 ? inputShape[1] : 1;
                        inD = inputShape[2] > 0 ? inputShape[2] : 1;
                        inH = inputShape[3] > 0 ? inputShape[3] : 1;
                        inW = inputShape[4] > 0 ? inputShape[4] : 1;
                    }
                    else
                    {
                        inC = inputShape[0] > 0 ? inputShape[0] : 1;
                        inD = inputShape[1] > 0 ? inputShape[1] : 1;
                        inH = inputShape[2] > 0 ? inputShape[2] : 1;
                        inW = inputShape[3] > 0 ? inputShape[3] : 1;
                    }
                    conv3d.ResolveShapesOnly(new[] { inC, inD, inH, inW });
                }
            }
            else if (genericDef == typeof(NeuralNetworks.Layers.DeformableConvolutionalLayer<>))
            {
                // DeformableConvolutionalLayer(int outputChannels, int kernelSize, int stride, int padding,
                //   int groups, int deformGroups, bool useModulation, IEngine? engine) — lazy ctor; input
                // channels / spatial dims resolve on first Forward. The construction-shape hyperparameters are
                // restored from GetMetadata; without them the reflection fallback built the layer with default
                // ctor args (padding 0, wrong output channels), producing a mis-shaped output and breaking Clone
                // for DCN-using models (InternImage, BasicVSR++).
                int outputChannels = TryGetInt(additionalParams, "OutputChannels")
                    ?? (outputShape.Length switch { >= 4 => outputShape[1], 3 => outputShape[0], _ => outputShape.Length > 0 ? outputShape[0] : 1 });
                int kernelSize = TryGetInt(additionalParams, "KernelSize") ?? 3;
                int stride = TryGetInt(additionalParams, "Stride") ?? 1;
                int padding = TryGetInt(additionalParams, "Padding") ?? 1;
                int groups = TryGetInt(additionalParams, "Groups") ?? 1;
                int deformGroups = TryGetInt(additionalParams, "DeformGroups") ?? 1;
                bool useModulation = TryGetBool(additionalParams, "UseModulation") ?? true;
                // Absent in checkpoints written before the separable (DCNv3) projection existed, and
                // false is what those models were built with.
                bool separableOffsetProjection = TryGetBool(additionalParams, "SeparableOffsetProjection") ?? false;

                var engineType = typeof(AiDotNet.Tensors.Engines.IEngine);

                // Prefer the form that carries the projection mode. Falling back to the older signature
                // keeps this working against a build that predates it, and the older form can only ever
                // mean a dense projection, which is what separableOffsetProjection already defaults to.
                var ctor = type.GetConstructor(new Type[]
                    { typeof(int), typeof(int), typeof(int), typeof(int), typeof(int), typeof(int), typeof(bool), typeof(bool), engineType });
                if (ctor is not null)
                {
                    instance = ctor.Invoke(new object?[]
                        { outputChannels, kernelSize, stride, padding, groups, deformGroups, useModulation, separableOffsetProjection, null });
                }
                else
                {
                    ctor = type.GetConstructor(new Type[]
                        { typeof(int), typeof(int), typeof(int), typeof(int), typeof(int), typeof(int), typeof(bool), engineType });
                    if (ctor is null)
                        throw new MissingLayerCtorException("Cannot find DeformableConvolutionalLayer constructor with expected signature.");
                    instance = ctor.Invoke(new object?[] { outputChannels, kernelSize, stride, padding, groups, deformGroups, useModulation, null });
                }

                // Modulation normalization is a settable property rather than a constructor parameter,
                // so that adding it did not change this type's constructor signature a second time.
                if (instance is NeuralNetworks.Layers.DeformableConvolutionalLayer<T> withModulation
                    && additionalParams is not null
                    && additionalParams.TryGetValue("ModulationNormalization", out var modulationValue)
                    && modulationValue is not null
                    && System.Enum.TryParse<AiDotNet.Enums.DeformableModulationNormalization>(
                           modulationValue.ToString(), ignoreCase: true, out var parsedModulation))
                {
                    withModulation.ModulationNormalization = parsedModulation;
                }

                // Pre-resolve from saved inputShape so SetParameters sizes the (offset/mask/main) weights to
                // match the saved parameter vector. inputShape is rank-3 [C,H,W] (layer-only) or rank-4
                // [B,C,H,W] post-batch.
                if (instance is NeuralNetworks.Layers.DeformableConvolutionalLayer<T> dcn && inputShape != null && inputShape.Length >= 3)
                {
                    // Mirror the sibling ConvolutionalLayer branch: explicitly reject any rank other than
                    // 3 ([C, H, W]) or 4 ([N, C, H, W]) instead of treating everything non-rank-4 as rank-3,
                    // so a corrupt / forward-incompatible rank-5+ payload fails fast at the deserialization
                    // boundary rather than being silently mis-shaped.
                    int savedInC, savedInH, savedInW;
                    switch (inputShape.Length)
                    {
                        case 4:
                            savedInC = inputShape[1];
                            savedInH = inputShape[2];
                            savedInW = inputShape[3];
                            break;
                        case 3:
                            savedInC = inputShape[0];
                            savedInH = inputShape[1];
                            savedInW = inputShape[2];
                            break;
                        default:
                            throw new InvalidOperationException(
                                $"DeformableConvolutionalLayer deserialize: saved inputShape rank must be 3 ([C, H, W]) " +
                                $"or 4 ([N, C, H, W]); got rank {inputShape.Length} ([{string.Join(", ", inputShape)}]).");
                    }

                    // Only pre-resolve when the saved input-channel count is concrete. Mirror the
                    // sibling ConvolutionalLayer branch: falling back to inC=1 here would mark the
                    // layer resolved with the wrong channel count, so SetParameters bypasses its
                    // pending-parameter auto-resolve path and writes into 0-length/mis-sized weights.
                    // When channels are unresolved (layer serialized before its first Forward, saved
                    // as <= 0), leave the layer lazy so SetParameters / the first real Forward size it.
                    if (savedInC > 0)
                    {
                        int spatialFallback = Math.Max(1, kernelSize);
                        int inH = savedInH > 0 ? savedInH : spatialFallback;
                        int inW = savedInW > 0 ? savedInW : spatialFallback;
                        dcn.ResolveShapesOnly(new[] { savedInC, inH, inW });
                    }
                }
            }
            else if (genericDef == typeof(NeuralNetworks.Layers.DeconvolutionalLayer<>))
            {
                // DeconvolutionalLayer(int outputDepth, int kernelSize, int stride, int padding, IActivationFunction<T>?)
                // — lazy ctor; spatial dims (H/W) and inputDepth resolved on first Forward.
                // Same NCHW vs CHW disambiguation as ConvolutionalLayer above.
                int outputDepth = outputShape.Length switch
                {
                    >= 4 => outputShape[1],
                    3 => outputShape[0],
                    _ => outputShape[0]
                };
                int kernelSize = TryGetInt(additionalParams, "KernelSize") ?? 3;
                int stride = TryGetInt(additionalParams, "Stride") ?? 1;
                int padding = TryGetInt(additionalParams, "Padding") ?? 0;

                var activationFuncType = typeof(IActivationFunction<>).MakeGenericType(typeof(T));
                var ctor = type.GetConstructor(new Type[] { typeof(int), typeof(int), typeof(int), typeof(int), activationFuncType });
                if (ctor is null)
                    throw new MissingLayerCtorException("Cannot find DeconvolutionalLayer constructor with expected signature.");
                object? activation = TryCreateActivationInstance(additionalParams, "ScalarActivationType", activationFuncType);
                instance = ctor.Invoke(new object?[] { outputDepth, kernelSize, stride, padding, activation });

                // Pre-resolve from inputShape so SetParameters matches saved counts.
                if (instance is NeuralNetworks.Layers.DeconvolutionalLayer<T> deconv && inputShape != null && inputShape.Length >= 3)
                {
                    int inDepth, inH, inW;
                    if (inputShape.Length == 4)
                    {
                        inDepth = inputShape[1] > 0 ? inputShape[1] : 1;
                        inH = inputShape[2] > 0 ? inputShape[2] : 1;
                        inW = inputShape[3] > 0 ? inputShape[3] : 1;
                    }
                    else
                    {
                        inDepth = inputShape[0] > 0 ? inputShape[0] : 1;
                        inH = inputShape[1] > 0 ? inputShape[1] : 1;
                        inW = inputShape[2] > 0 ? inputShape[2] : 1;
                    }
                    deconv.ResolveShapesOnly(new[] { inDepth, inH, inW });
                }
            }
            else if (genericDef == typeof(NeuralNetworks.Layers.FullyConnectedLayer<>))
            {
                // FullyConnectedLayer(int outputSize, IActivationFunction<T>? activationFunction = null)
                // — lazy ctor; input feature size resolved from input.Shape[^1] on first Forward.
                int outputSize = outputShape.Length > 0 ? outputShape[^1] : 0;
                if (outputSize <= 0)
                    throw new InvalidOperationException(
                        $"FullyConnectedLayer deserialization requires positive outputSize; got {outputSize}.");

                var activationFuncType = typeof(IActivationFunction<>).MakeGenericType(typeof(T));
                object? activation = TryCreateActivationInstance(additionalParams, "ScalarActivationType", activationFuncType);

                var ctor = type.GetConstructor(new Type[] { typeof(int), activationFuncType });
                if (ctor is null)
                    throw new MissingLayerCtorException("Cannot find FullyConnectedLayer constructor with (int, IActivationFunction<T>).");
                instance = ctor.Invoke(new object?[] { outputSize, activation });
            }
            else if (genericDef == typeof(NeuralNetworks.Layers.Upsample3DLayer<>))
            {
                // Upsample3DLayer(int scaleDepth, int scaleHeight, int scaleWidth) — preferred lazy ctor.
                // Falls back to (int scaleFactor) when only a single scale was serialized.
                int? scaleD = TryGetInt(additionalParams, "ScaleDepth");
                int? scaleH = TryGetInt(additionalParams, "ScaleHeight");
                int? scaleW = TryGetInt(additionalParams, "ScaleWidth");
                int? scaleF = TryGetInt(additionalParams, "ScaleFactor");

                if (scaleD.HasValue && scaleH.HasValue && scaleW.HasValue)
                {
                    var ctor3 = type.GetConstructor(new Type[] { typeof(int), typeof(int), typeof(int) });
                    if (ctor3 is null)
                        throw new MissingLayerCtorException("Cannot find Upsample3DLayer constructor with (int, int, int).");
                    instance = ctor3.Invoke(new object[] { scaleD.Value, scaleH.Value, scaleW.Value });
                }
                else
                {
                    int sf = scaleF ?? 2;
                    var ctor1 = type.GetConstructor(new Type[] { typeof(int) });
                    if (ctor1 is null)
                        throw new MissingLayerCtorException("Cannot find Upsample3DLayer constructor with (int).");
                    instance = ctor1.Invoke(new object[] { sf });
                }
            }
            else if (genericDef == typeof(NeuralNetworks.Layers.MeshPoolLayer<>))
            {
                // MeshPoolLayer(int inputChannels, int targetEdges, int numNeighbors)
                int inputChannels = inputShape[^1];
                int targetEdges = TryGetInt(additionalParams, "TargetEdges") ?? inputChannels;
                int numNeighbors = TryGetInt(additionalParams, "NumNeighbors") ?? 4;

                var ctor = type.GetConstructor(new Type[] { typeof(int), typeof(int), typeof(int) });
                if (ctor is null)
                    throw new MissingLayerCtorException("Cannot find MeshPoolLayer constructor.");
                instance = ctor.Invoke(new object[] { inputChannels, targetEdges, numNeighbors });
            }
            else if (genericDef == typeof(NeuralNetworks.Layers.MeshEdgeConvLayer<>))
            {
                // MeshEdgeConvLayer(int inputChannels, int outputChannels, int numNeighbors, IActivationFunction?)
                int inputChannels = inputShape[^1];
                int outputChannels = outputShape[^1];
                int numNeighbors = TryGetInt(additionalParams, "NumNeighbors") ?? 4;
                var activation = TryRestoreActivation<T>(additionalParams);

                var activationFuncType = typeof(IActivationFunction<>).MakeGenericType(typeof(T));
                var ctor = type.GetConstructor(new Type[] { typeof(int), typeof(int), typeof(int), activationFuncType });
                if (ctor is null)
                    throw new MissingLayerCtorException("Cannot find MeshEdgeConvLayer constructor.");
                instance = ctor.Invoke(new object?[] { inputChannels, outputChannels, numNeighbors, activation });
            }
            else if (genericDef == typeof(PrimaryCapsuleLayer<>))
            {
                // PrimaryCapsuleLayer(int inputChannels, int capsuleChannels, int capsuleDimension, int kernelSize, int stride, IActivationFunction<T>?)
                int inputChannels = inputShape.Length > 0 ? inputShape[0] : 1;
                int capsuleChannels = TryGetInt(additionalParams, "CapsuleChannels") ?? 32;
                int capsuleDimension = TryGetInt(additionalParams, "CapsuleDimension") ?? 8;
                int kernelSize = TryGetInt(additionalParams, "KernelSize") ?? 9;
                int stride = TryGetInt(additionalParams, "Stride") ?? 2;

                var activationFuncType = typeof(IActivationFunction<>).MakeGenericType(typeof(T));
                var ctor = type.GetConstructor(new Type[] { typeof(int), typeof(int), typeof(int), typeof(int), typeof(int), activationFuncType });
                if (ctor is null)
                    throw new MissingLayerCtorException("Cannot find PrimaryCapsuleLayer constructor with expected signature.");
                instance = ctor.Invoke(new object?[] { inputChannels, capsuleChannels, capsuleDimension, kernelSize, stride, null });
            }
            else if (genericDef == typeof(DigitCapsuleLayer<>))
            {
                // DigitCapsuleLayer(int inputCapsules, int inputCapsuleDimension, int numClasses, int outputCapsuleDimension, int routingIterations)
                int inputCapsules = TryGetInt(additionalParams, "InputCapsules") ?? inputShape[0];
                int inputCapsuleDim = TryGetInt(additionalParams, "InputCapsuleDimension") ?? (inputShape.Length > 1 ? inputShape[1] : 8);
                int numClasses = TryGetInt(additionalParams, "NumClasses") ?? outputShape[0];
                int outputCapsuleDim = TryGetInt(additionalParams, "OutputCapsuleDimension") ?? (outputShape.Length > 1 ? outputShape[1] : 16);
                int routingIter = TryGetInt(additionalParams, "RoutingIterations") ?? 3;

                var ctor = type.GetConstructor(new Type[] { typeof(int), typeof(int), typeof(int), typeof(int), typeof(int) });
                if (ctor is null)
                    throw new MissingLayerCtorException("Cannot find DigitCapsuleLayer constructor with expected signature.");
                instance = ctor.Invoke(new object[] { inputCapsules, inputCapsuleDim, numClasses, outputCapsuleDim, routingIter });
            }
            else if (genericDef == typeof(ReconstructionLayer<>))
            {
                // ReconstructionLayer(int inputDimension, int hidden1Dimension, int hidden2Dimension, int outputDimension, IActivationFunction<T>?, IActivationFunction<T>?)
                int inputDim = inputShape[0];
                int outputDim = outputShape[0];
                int hidden1 = TryGetInt(additionalParams, "Hidden1Dimension") ?? Math.Max(inputDim / 2, 64);
                int hidden2 = TryGetInt(additionalParams, "Hidden2Dimension") ?? Math.Max(inputDim / 4, 32);

                var activationFuncType = typeof(IActivationFunction<>).MakeGenericType(typeof(T));
                var ctor = type.GetConstructor(new Type[] { typeof(int), typeof(int), typeof(int), typeof(int), activationFuncType, activationFuncType });
                if (ctor is null)
                    throw new MissingLayerCtorException("Cannot find ReconstructionLayer constructor.");
                instance = ctor.Invoke(new object?[] { inputDim, hidden1, hidden2, outputDim, null, null });
            }
            else if (genericDef == typeof(MaxPool3DLayer<>))
            {
                // MaxPool3DLayer is now lazy: ctor signature is (int poolSize, int stride = 0).
                // Spatial dims (D/H/W) and channel count resolve on first Forward via OnFirstForward.
                // The fallback ResolveFromShape below the per-branch dispatch picks up the
                // serialized inputShape so the layer's lazy state is materialised before
                // SetParameters runs.
                int poolSize = TryGetInt(additionalParams, "PoolSize") ?? 2;
                int stride = TryGetInt(additionalParams, "Stride") ?? 0;

                var ctor = type.GetConstructor(new Type[] { typeof(int), typeof(int) });
                if (ctor is null)
                    throw new MissingLayerCtorException("Cannot find MaxPool3DLayer constructor with (int, int).");
                instance = ctor.Invoke(new object[] { poolSize, stride });
            }
            else if (genericDef == typeof(LearnedTokenTypeEmbeddingLayer<>))
            {
                int tokenTypeCount = TryGetInt(additionalParams, "TokenTypeCount") ?? 2;
                int embeddingSize = TryGetInt(additionalParams, "EmbeddingSize")
                    ?? outputShape[^1];
                var ctor = type.GetConstructor(new Type[] { typeof(int), typeof(int) });
                if (ctor is null)
                    throw new MissingLayerCtorException(
                        "Cannot find LearnedTokenTypeEmbeddingLayer constructor with (int, int).");
                instance = ctor.Invoke(new object[] { tokenTypeCount, embeddingSize });
            }
            else if (genericDef == typeof(PReLULayer<>))
            {
                // PReLU supports either one shared slope or one slope per channel. The
                // parameterization cannot be reconstructed from the tensor shape alone:
                // both forms have the same input/output shapes. Preserve the constructor
                // contract explicitly so a per-channel layer is not silently restored as
                // the legacy scalar default.
                int numParameters = TryGetInt(additionalParams, "NumParameters") ?? 1;
                int channelAxis = TryGetInt(additionalParams, "ChannelAxis") ?? 1;
                var ctor = type.GetConstructor(new Type[] { typeof(int), typeof(int), typeof(double) });
                if (ctor is null)
                    throw new MissingLayerCtorException(
                        "Cannot find PReLULayer constructor with (int, int, double).");
                instance = ctor.Invoke(new object[] { numParameters, channelAxis, 0.25 });
            }
            else if (genericDef == typeof(TemporalConv3DLayer<>))
            {
                int inputChannels = TryGetInt(additionalParams, "InputChannels")
                    ?? inputShape[0];
                int outputChannels = TryGetInt(additionalParams, "OutputChannels")
                    ?? outputShape[0];
                int kernelDepth = TryGetInt(additionalParams, "KernelDepth") ?? 3;
                int kernelHeight = TryGetInt(additionalParams, "KernelHeight") ?? 1;
                int kernelWidth = TryGetInt(additionalParams, "KernelWidth") ?? 1;
                int paddingDepth = TryGetInt(additionalParams, "PaddingDepth") ?? ((kernelDepth - 1) / 2);
                int paddingHeight = TryGetInt(additionalParams, "PaddingHeight") ?? ((kernelHeight - 1) / 2);
                int paddingWidth = TryGetInt(additionalParams, "PaddingWidth") ?? ((kernelWidth - 1) / 2);
                bool zeroInitialize = TryGetBool(additionalParams, "ZeroInitialize") ?? false;
                var ctor = type.GetConstructor(new Type[]
                {
                typeof(int), typeof(int), typeof(int), typeof(int), typeof(int),
                typeof(int?), typeof(int?), typeof(int?), typeof(bool)
                });
                if (ctor is null)
                    throw new MissingLayerCtorException("Cannot find TemporalConv3DLayer constructor.");
                instance = ctor.Invoke(new object?[]
                {
                inputChannels, outputChannels, kernelDepth, kernelHeight, kernelWidth,
                paddingDepth, paddingHeight, paddingWidth, zeroInitialize
                });
            }
            else if (genericDef == typeof(AiDotNet.Diffusion.NoisePredictors.TemporalModule3DLayer<>))
            {
                int channels = TryGetInt(additionalParams, "Channels")
                    ?? inputShape[0];
                int timeEmbeddingDim = TryGetInt(additionalParams, "TimeEmbeddingDim") ?? channels * 4;
                int spatialSize = TryGetInt(additionalParams, "SpatialSize")
                    ?? (inputShape.Length > 3 ? inputShape[^1] : 1);
                var ctor = type.GetConstructor(new Type[] { typeof(int), typeof(int), typeof(int) });
                if (ctor is null)
                    throw new MissingLayerCtorException("Cannot find TemporalModule3DLayer constructor.");
                instance = ctor.Invoke(new object[] { channels, timeEmbeddingDim, spatialSize });
            }
            else if (genericDef == typeof(AiDotNet.Diffusion.NoisePredictors.DiffusionAttentionLayer<>))
            {
                int queryDimension = TryGetInt(additionalParams, "QueryDimension")
                    ?? inputShape[^1];
                int contextDimension = TryGetInt(additionalParams, "ContextDimension")
                    ?? queryDimension;
                int headCount = TryGetInt(additionalParams, "HeadCount")
                    ?? ResolveDefaultHeadCount(queryDimension);
                bool zeroOutputProjection = TryGetBool(additionalParams, "ZeroOutputProjection") ?? false;
                var ctor = type.GetConstructor(new Type[]
                {
                typeof(int), typeof(int), typeof(int), typeof(bool)
                });
                if (ctor is null)
                    throw new MissingLayerCtorException("Cannot find DiffusionAttentionLayer constructor.");
                instance = ctor.Invoke(new object[]
                {
                queryDimension, contextDimension, headCount, zeroOutputProjection
                });
            }
            else if (genericDef == typeof(AiDotNet.Diffusion.NoisePredictors.VideoTransformer3DLayer<>))
            {
                int channels = TryGetInt(additionalParams, "Channels") ?? inputShape[0];
                int contextDimension = TryGetInt(additionalParams, "ContextDimension") ?? 1024;
                int headCount = TryGetInt(additionalParams, "HeadCount") ?? 8;
                int spatialSize = TryGetInt(additionalParams, "SpatialSize")
                    ?? (inputShape.Length > 3 ? inputShape[^1] : 1);
                bool onlyCrossAttention = TryGetBool(additionalParams, "OnlyCrossAttention") ?? false;
                var ctor = type.GetConstructor(new Type[]
                {
                typeof(int), typeof(int), typeof(int), typeof(int), typeof(bool)
                });
                if (ctor is null)
                    throw new MissingLayerCtorException("Cannot find VideoTransformer3DLayer constructor.");
                instance = ctor.Invoke(new object[]
                {
                channels, contextDimension, headCount, spatialSize, onlyCrossAttention
                });
            }
            else if (genericDef == typeof(AiDotNet.Diffusion.NoisePredictors.DiffusionResBlock<>))
            {
                int inChannels = TryGetInt(additionalParams, "InChannels")
                    ?? (inputShape.Length > 1 ? inputShape[1] : inputShape[0]);
                int outChannels = TryGetInt(additionalParams, "OutChannels")
                    ?? (outputShape.Length > 1 ? outputShape[1] : outputShape[0]);
                int spatialSize = TryGetInt(additionalParams, "SpatialSize")
                    ?? (inputShape.Length > 2 ? inputShape[^1] : 1);
                int timeEmbedDim = TryGetInt(additionalParams, "TimeEmbedDim") ?? 0;
                int numGroups = TryGetInt(additionalParams, "NumGroups") ?? 32;
                double epsilon = TryGetDouble(additionalParams, "Epsilon") ?? 1e-5;
                var ctor = type.GetConstructor(new Type[]
                {
                typeof(int), typeof(int), typeof(int), typeof(int), typeof(int), typeof(double)
                });
                if (ctor is null)
                    throw new MissingLayerCtorException("Cannot find DiffusionResBlock constructor.");
                instance = ctor.Invoke(new object[]
                {
                inChannels, outChannels, spatialSize, timeEmbedDim, numGroups, epsilon
                });
            }
            else if (genericDef == typeof(PoolingLayer<>))
            {
                // PoolingLayer's only constructor is the lazy (int poolSize, int stride, PoolingType type)
                // overload — the input depth/height/width are resolved on first forward, NOT ctor args.
                // The previous lookup asked for a 6-arg (inputDepth, inputHeight, inputWidth, poolSize,
                // stride, type) ctor that does not exist, so GetConstructor returned null, the branch
                // threw MissingLayerCtorException, and the generic reflection fallback rebuilt the layer
                // with the ctor's DEFAULT PoolingType.Max — silently converting every Average-pooling
                // layer to Max pooling on Clone/serialize round-trip (#1221 class). Max ≥ Average on the
                // non-negative post-ReLU activations, so a cloned CNN (PANNs CNN14, ResNet, VGG, …) drifts
                // and saturates. Use the real 3-arg ctor so the persisted pooling type is honored.
                int poolSize = TryGetInt(additionalParams, "PoolSize") ?? 2;
                int stride = TryGetInt(additionalParams, "Stride") ?? 2;
                PoolingType poolingType = TryGetEnum<PoolingType>(additionalParams, "PoolingType") ?? PoolingType.Max;

                var ctor = type.GetConstructor(new Type[] { typeof(int), typeof(int), typeof(PoolingType) });
                if (ctor is null)
                {
                    throw new MissingLayerCtorException("Cannot find PoolingLayer constructor (int poolSize, int stride, PoolingType type).");
                }
                instance = ctor.Invoke(new object[] { poolSize, stride, poolingType });
            }
            else if (genericDef == typeof(AiDotNet.NeuralNetworks.Layers.UpsamplingLayer<>) ||
                     (openGenericType.FullName != null && openGenericType.FullName.EndsWith(".NeuralNetworks.Layers.UpsamplingLayer`1")))
            {
                // UpsamplingLayer(int scaleFactor) — lazy: input shape resolved on first forward.
                // Keep the ScaleFactor > 0 validation guard; route through the new 1-arg
                // lazy ctor (the legacy 2-arg eager ctor was removed in the lazy-shape-
                // inference migration).
                int scaleFactor = TryGetInt(additionalParams, "ScaleFactor") ?? 2;
                if (scaleFactor <= 0)
                {
                    throw new InvalidOperationException(
                        $"Invalid UpsamplingLayer ScaleFactor metadata: {scaleFactor}. ScaleFactor must be positive.");
                }

                var ctor = type.GetConstructor(new Type[] { typeof(int) });
                if (ctor is null)
                {
                    throw new MissingLayerCtorException("Cannot find UpsamplingLayer constructor.");
                }
                instance = ctor.Invoke(new object[] { scaleFactor });
            }
            else if (genericDef == typeof(AiDotNet.PointCloud.Layers.MaxPoolingLayer<>))
            {
                // Point-cloud global max-pool over [N, C] -> [1, C], no learnable
                // parameters. Distinct from the image MaxPoolingLayer below; now that
                // layers serialize their full type name the two no longer collide.
                // It needs its channel count, which is the last dim of the input (or
                // output) shape it was serialized with.
                int pcFeatures = inputShape is { Length: > 0 } ? inputShape[^1] : 0;
                if (pcFeatures <= 0 && outputShape is { Length: > 0 })
                {
                    pcFeatures = outputShape[^1];
                }
                // A layer that drops leading channels (PointNet++'s centroid xyz) pools the output width, not the input's.
                int pcDropped = TryGetInt(additionalParams, "PC_LeadingChannelsDropped") ?? 0;
                if (pcDropped > 0 && outputShape is { Length: > 0 } && outputShape[^1] > 0)
                {
                    pcFeatures = outputShape[^1];
                }
                if (pcFeatures <= 0)
                {
                    throw new InvalidOperationException(
                        "PointCloud MaxPoolingLayer deserialize: cannot determine channel count from shape.");
                }
                var pcCtor = type.GetConstructor(new[] { typeof(int), typeof(int) });
                if (pcCtor is null)
                {
                    throw new MissingLayerCtorException("Cannot find PointCloud MaxPoolingLayer(int, int) constructor.");
                }
                instance = pcCtor.Invoke(new object?[] { pcFeatures, pcDropped });
            }
            else if (genericDef == typeof(AiDotNet.NeuralNetworks.Layers.MaxPoolingLayer<>) ||
                     (openGenericType.FullName != null && openGenericType.FullName.EndsWith(".NeuralNetworks.Layers.MaxPoolingLayer`1")))
            {
                // MaxPoolingLayer(int poolSize, int stride, int padding) — lazy ctor; spatial dims resolved on first
                // Forward. GetMetadata writes "Stride"; "Strides" is the key older payloads were read with.
                int poolSize = TryGetInt(additionalParams, "PoolSize") ?? 2;
                int strides = TryGetInt(additionalParams, "Stride") ?? TryGetInt(additionalParams, "Strides") ?? 2;
                int padding = TryGetInt(additionalParams, "Padding") ?? 0;

                var ctor = type.GetConstructor(new Type[] { typeof(int), typeof(int), typeof(int) });
                if (ctor is null)
                {
                    throw new MissingLayerCtorException($"Cannot find MaxPoolingLayer constructor.");
                }
                instance = ctor.Invoke(new object[] { poolSize, strides, padding });
            }
            else if (genericDef == typeof(AiDotNet.NeuralNetworks.Layers.DenseBlock<>) ||
                     (openGenericType.FullName != null && openGenericType.FullName.EndsWith(".NeuralNetworks.Layers.DenseBlock`1")))
            {
                // DenseBlock(int inputChannels, int numLayers, int growthRate, int inputHeight, int inputWidth, double bnMomentum = 0.1)
                int inputChannels = TryGetInt(additionalParams, "InputChannels") ?? (inputShape.Length > 1 ? inputShape[1] : inputShape[0]);
                int numLayers = TryGetInt(additionalParams, "NumLayers") ?? 4;
                int growthRate = TryGetInt(additionalParams, "GrowthRate") ?? 32;
                int inputHeight = inputShape.Length > 2 ? inputShape[2] : 1;
                int inputWidth = inputShape.Length > 3 ? inputShape[3] : 1;
                double bnMomentum = TryGetDouble(additionalParams, "BnMomentum") ?? 0.1;

                // A checkpoint written before ConvolutionBias existed has a bias on every convolution.
                bool convolutionBias = ReadBooleanOption(additionalParams, "ConvolutionBias", true);
                var lazyCtor = type.GetConstructor(new Type[] { typeof(int), typeof(int), typeof(double), typeof(bool) });
                var ctor = lazyCtor is null
                    ? type.GetConstructor(new Type[] { typeof(int), typeof(int), typeof(int), typeof(int), typeof(int), typeof(double) })
                    : null;
                if (lazyCtor is null && ctor is null)
                {
                    throw new MissingLayerCtorException($"Cannot find DenseBlock constructor.");
                }
                instance = lazyCtor is not null
                    ? lazyCtor.Invoke(new object[] { numLayers, growthRate, bnMomentum, convolutionBias })
                    : ctor!.Invoke(new object[] { inputChannels, numLayers, growthRate, inputHeight, inputWidth, bnMomentum });
            }
            else if (genericDef == typeof(AiDotNet.NeuralNetworks.Layers.InvertedResidualBlock<>) ||
                     (openGenericType.FullName != null && openGenericType.FullName.EndsWith(".NeuralNetworks.Layers.InvertedResidualBlock`1")))
            {
                // InvertedResidualBlock(int outChannels, int expansionRatio, int stride, bool useSE, int seRatio,
                // IActivationFunction<T>? activationFunction, int kernelSize, int expandedChannels) — lazy ctor; the input
                // width and spatial dims are resolved on first Forward.
                int outChannels = TryGetInt(additionalParams, "OutChannels") ?? (outputShape.Length > 1 ? outputShape[1] : outputShape[0]);
                int expansionRatio = TryGetInt(additionalParams, "ExpansionRatio") ?? 6;
                int stride = TryGetInt(additionalParams, "Stride") ?? 1;
                bool useSE = TryGetBool(additionalParams, "UseSE") ?? false;
                int seRatio = TryGetInt(additionalParams, "SERatio") ?? 4;
                int kernelSize = TryGetInt(additionalParams, "KernelSize") ?? 3;
                int expandedChannels = TryGetInt(additionalParams, "ExpandedChannels") ?? 0;

                var activationFuncType = typeof(IActivationFunction<>).MakeGenericType(typeof(T));
                var ctor = type.GetConstructor(new Type[] { typeof(int), typeof(int), typeof(int), typeof(bool), typeof(int), activationFuncType, typeof(int), typeof(int) });
                if (ctor is null)
                {
                    throw new MissingLayerCtorException($"Cannot find InvertedResidualBlock constructor.");
                }
                object? activation = TryCreateActivationInstance(additionalParams, "ScalarActivationType", activationFuncType);
                instance = ctor.Invoke(new object?[] { outChannels, expansionRatio, stride, useSE, seRatio, activation, kernelSize, expandedChannels });
            }
            else if (genericDef == typeof(AiDotNet.NeuralNetworks.Layers.BottleneckBlock<>) ||
                     (openGenericType.FullName != null && openGenericType.FullName.EndsWith(".NeuralNetworks.Layers.BottleneckBlock`1")))
            {
                // BottleneckBlock(int inChannels, int baseChannels, int stride, int inputHeight, int inputWidth, bool zeroInitResidual)
                int inChannels = TryGetInt(additionalParams, "InChannels") ?? (inputShape.Length > 0 ? inputShape[0] : 64);
                int outChannels = TryGetInt(additionalParams, "OutChannels")
                                  ?? (outputShape.Length > 0 ? outputShape[0] : inChannels);
                // Prefer the explicit BaseChannels from additionalParams when present; fall
                // back to the standard expansion=4 derivation otherwise. Blindly dividing by
                // 4 silently produces wrong constructor arguments when outputShape is empty
                // or when outChannels isn't divisible by 4.
                const int BottleneckExpansion = 4;
                int baseChannels = TryGetInt(additionalParams, "BaseChannels")
                                   ?? (outChannels / BottleneckExpansion);
                if (baseChannels <= 0)
                    throw new InvalidOperationException(
                        $"BottleneckBlock baseChannels must be positive (derived {baseChannels} " +
                        $"from outChannels={outChannels}); provide 'BaseChannels' in additionalParams.");
                if (baseChannels * BottleneckExpansion != outChannels)
                    throw new InvalidOperationException(
                        $"BottleneckBlock expansion mismatch: baseChannels={baseChannels} * 4 " +
                        $"!= outChannels={outChannels}. Populate 'BaseChannels' in additionalParams.");
                int stride = TryGetInt(additionalParams, "Stride") ?? 1;
                int inputHeight = inputShape.Length > 1 ? inputShape[1] : 56;
                int inputWidth = inputShape.Length > 2 ? inputShape[2] : 56;
                bool zeroInitResidual = TryGetBool(additionalParams, "ZeroInitResidual") ?? true;

                var ctor = type.GetConstructor(new Type[] { typeof(int), typeof(int), typeof(int), typeof(int), typeof(int), typeof(bool) });
                if (ctor is null)
                    throw new MissingLayerCtorException("Cannot find BottleneckBlock constructor.");
                instance = ctor.Invoke(new object[] { inChannels, baseChannels, stride, inputHeight, inputWidth, zeroInitResidual });
            }
            else if (genericDef == typeof(AiDotNet.NeuralNetworks.Layers.BasicBlock<>) ||
                     (openGenericType.FullName != null && openGenericType.FullName.EndsWith(".NeuralNetworks.Layers.BasicBlock`1")))
            {
                // BasicBlock(int inChannels, int outChannels, int stride, int inputHeight, int inputWidth, bool zeroInitResidual)
                int inChannels = TryGetInt(additionalParams, "InChannels") ?? (inputShape.Length > 0 ? inputShape[0] : 64);
                int outChannels = TryGetInt(additionalParams, "OutChannels") ?? (outputShape.Length > 0 ? outputShape[0] : inChannels);
                int stride = TryGetInt(additionalParams, "Stride") ?? 1;
                int inputHeight = inputShape.Length > 1 ? inputShape[1] : 56;
                int inputWidth = inputShape.Length > 2 ? inputShape[2] : 56;
                bool zeroInitResidual = TryGetBool(additionalParams, "ZeroInitResidual") ?? true;

                var ctor = type.GetConstructor(new Type[] { typeof(int), typeof(int), typeof(int), typeof(int), typeof(int), typeof(bool) });
                if (ctor is null)
                    throw new MissingLayerCtorException("Cannot find BasicBlock constructor.");
                instance = ctor.Invoke(new object[] { inChannels, outChannels, stride, inputHeight, inputWidth, zeroInitResidual });
            }
            else if (genericDef == typeof(AiDotNet.NeuralNetworks.Layers.TransitionLayer<>) ||
                     (openGenericType.FullName != null && openGenericType.FullName.EndsWith(".NeuralNetworks.Layers.TransitionLayer`1")))
            {
                // TransitionLayer(int inputChannels, int inputHeight, int inputWidth, double compressionFactor = 0.5)
                int inputChannels = TryGetInt(additionalParams, "InputChannels") ?? (inputShape.Length > 1 ? inputShape[1] : inputShape[0]);
                int inputHeight = inputShape.Length > 2 ? inputShape[2] : 1;
                int inputWidth = inputShape.Length > 3 ? inputShape[3] : 1;
                // Calculate compression factor from input and output channels
                int outputChannels = TryGetInt(additionalParams, "OutputChannels") ?? (outputShape.Length > 1 ? outputShape[1] : outputShape[0]);
                double compressionFactor = inputChannels > 0 ? (double)outputChannels / inputChannels : 0.5;

                bool convolutionBias = ReadBooleanOption(additionalParams, "ConvolutionBias", true);
                var lazyCtor = type.GetConstructor(new Type[] { typeof(double), typeof(bool) });
                var ctor = lazyCtor is null
                    ? type.GetConstructor(new Type[] { typeof(int), typeof(int), typeof(int), typeof(double) })
                    : null;
                if (lazyCtor is null && ctor is null)
                {
                    throw new MissingLayerCtorException($"Cannot find TransitionLayer constructor.");
                }
                instance = lazyCtor is not null
                    ? lazyCtor.Invoke(new object[] { compressionFactor, convolutionBias })
                    : ctor!.Invoke(new object[] { inputChannels, inputHeight, inputWidth, compressionFactor });
            }
            else if (genericDef == typeof(AiDotNet.NeuralNetworks.Layers.AdaptiveAveragePoolingLayer<>) ||
                     (openGenericType.FullName != null && openGenericType.FullName.EndsWith(".NeuralNetworks.Layers.AdaptiveAveragePoolingLayer`1")))
            {
                // AdaptiveAveragePoolingLayer(int outputHeight = 1, int outputWidth = 1) — lazy ctor;
                // input C/H/W resolve on first Forward.
                int outputHeight = outputShape.Length > 1 ? Math.Max(1, outputShape[outputShape.Length - 2]) : 1;
                int outputWidth = outputShape.Length > 0 ? Math.Max(1, outputShape[outputShape.Length - 1]) : 1;

                var ctor = type.GetConstructor(new Type[] { typeof(int), typeof(int) });
                if (ctor is null)
                {
                    throw new MissingLayerCtorException($"Cannot find AdaptiveAveragePoolingLayer constructor.");
                }
                instance = ctor.Invoke(new object[] { outputHeight, outputWidth });
            }
            else if (genericDef == typeof(ActivationLayer<>))
            {
                instance = CreateActivationLayer<T>(type, inputShape, additionalParams);
            }
            else if (genericDef == typeof(GRULayer<>))
            {
                instance = CreateGRULayer<T>(type, inputShape, outputShape, additionalParams);
            }
            else if (genericDef == typeof(LSTMLayer<>))
            {
                instance = CreateLSTMLayer<T>(type, inputShape, outputShape, additionalParams);
            }
            else if (genericDef == typeof(MixtureOfExpertsLayer<>))
            {
                // Recreate MoE with default expert count and router
                int inputSize = inputShape[0];
                int outputSize = outputShape[0];
                int numExperts = TryGetInt(additionalParams, "NumExperts") ?? 4;
                int topK = TryGetInt(additionalParams, "TopK") ?? 0;

                var experts = new List<ILayer<T>>();
                for (int e = 0; e < numExperts; e++)
                    experts.Add(new DenseLayer<T>(outputSize, new IdentityActivation<T>() as IActivationFunction<T>));

                var router = new DenseLayer<T>(numExperts, new SoftmaxActivation<T>() as IActivationFunction<T>);
                // Files written before the option existed carry no W_noise weights: restore them with the
                // router-logit noise they were trained with. A key that is present but holds an
                // unparseable or undefined value is a damaged file: reject it rather than silently
                // rebuilding a different parameter layout.
                var gatingNoise = MixtureOfExpertsGatingNoise.SoftplusOfRouterLogits;
                if (additionalParams is not null && additionalParams.ContainsKey("GatingNoise"))
                {
                    string? rawNoise = TryGetString(additionalParams, "GatingNoise");
                    if (rawNoise is null
                        || !Enum.TryParse<MixtureOfExpertsGatingNoise>(rawNoise, out var parsedNoise)
                        || !Enum.IsDefined(typeof(MixtureOfExpertsGatingNoise), parsedNoise))
                    {
                        throw new InvalidOperationException(
                            $"MixtureOfExpertsLayer has invalid GatingNoise metadata '{rawNoise}'.");
                    }

                    gatingNoise = parsedNoise;
                }
                var restoredMoe = new MixtureOfExpertsLayer<T>(experts, router, inputShape, outputShape, topK,
                    gatingNoise: gatingNoise);
                // Auxiliary-loss-free balancing adds a routing-bias buffer; recreate the slot before the saved values
                // (which include the trained bias) are poured in.
                if (TryGetDouble(additionalParams, "RouterBiasUpdateRate") is double routerBiasRate)
                    restoredMoe.ConfigureAuxiliaryLossFreeLoadBalancing(routerBiasRate);
                instance = restoredMoe;
            }
            else if (genericDef == typeof(ReservoirLayer<>))
            {
                int inputSize = inputShape[0];
                int reservoirSize = outputShape[0];
                double connProb = TryGetDouble(additionalParams, "ConnectionProbability") ?? 0.1;
                double specRadius = TryGetDouble(additionalParams, "SpectralRadius") ?? 0.9;
                double inpScaling = TryGetDouble(additionalParams, "InputScaling") ?? 1.0;
                double leakRate = TryGetDouble(additionalParams, "LeakingRate") ?? 1.0;
                instance = new ReservoirLayer<T>(inputSize, reservoirSize, connProb, specRadius, inpScaling, leakRate);
            }
            else if (genericDef == typeof(RBFLayer<>))
            {
                int inputSize = inputShape[0];
                int numCenters = TryGetInt(additionalParams, "NumCenters") ?? outputShape[0];
                instance = new RBFLayer<T>(inputSize, numCenters, new GaussianRBF<T>());
            }
            else if (genericDef == typeof(RecurrentLayer<>))
            {
                int inputSize = inputShape.Length > 0 ? inputShape[^1] : 128;
                int hiddenSize = outputShape.Length > 0 ? outputShape[^1] : 64;
                instance = new RecurrentLayer<T>(hiddenSize, (IActivationFunction<T>?)null);
            }
            else if (genericDef == typeof(SparseLinearLayer<>))
            {
                // SparseLinearLayer(int, int, double sparsity, IActivationFunction<T>?,
                //                   IInitializationStrategy<T>?). Restore sparsity +
                // activation from the saved metadata so a Clone of a layer with a
                // non-default activation (e.g., the IdentityActivation that
                // SparseNeuralNetwork uses on its regression output layer) doesn't
                // silently fall back to the default ReLU and clamp the output to
                // zero — clone_ShouldProduceIdenticalOutput would otherwise see
                // original≠0 vs cloned=0 for any negative pre-activation.
                int inputSize = inputShape[0];
                int outputSize = outputShape[0];
                var activationFuncType = typeof(IActivationFunction<>).MakeGenericType(typeof(T));
                object? activation = TryCreateActivationInstance(additionalParams, "ScalarActivationType", activationFuncType);
                // If metadata named an activation but TryCreateActivationInstance
                // couldn't materialise it (missing type, assembly-load failure,
                // ctor mismatch), the layer would silently fall back to the
                // ctor default — reintroducing the clone/output drift this
                // metadata exists to prevent. Surface the failure instead.
                if (activation is null
                    && additionalParams is not null
                    && additionalParams.ContainsKey("ScalarActivationType"))
                {
                    throw new InvalidOperationException(
                        $"Failed to deserialize activation function of type " +
                        $"'{additionalParams["ScalarActivationType"]}' for SparseLinearLayer. " +
                        $"Ensure the assembly providing this activation is loaded before deserialization.");
                }
                double sparsity = TryGetDouble(additionalParams, "Sparsity") ?? 0.9;
                instance = new SparseLinearLayer<T>(inputSize, outputSize, sparsity,
                    (IActivationFunction<T>?)activation);
            }
            else if (genericDef == typeof(OctonionLinearLayer<>))
            {
                // OctonionLinearLayer stores shapes as features*8 in base class
                // Divide by 8 to get actual octonion feature counts
                int inputFeatures = inputShape[0] / 8;
                int outputFeatures = outputShape[0] / 8;
                instance = new OctonionLinearLayer<T>(inputFeatures, outputFeatures);
            }
            else if (genericDef == typeof(HyperbolicLinearLayer<>))
            {
                int inputSize = inputShape[0];
                int outputSize = outputShape[0];
                double curvature = TryGetDouble(additionalParams, "Curvature") ?? -1.0;
                instance = new HyperbolicLinearLayer<T>(inputSize, outputSize, curvature);
            }
            else if (genericDef == typeof(SequenceLastLayer<>))
            {
                int featureSize = inputShape.Length > 0 ? inputShape[^1] : outputShape[0];
                instance = new SequenceLastLayer<T>(featureSize);
            }
            else if (genericDef.Name == "ConcatenateLayer`1" || genericDef.Name == "AddLayer`1" || genericDef.Name == "MultiplyLayer`1")
            {
                // Ctors: (int[][] inputShapes, [int axis,] IActivationFunction).
                // Pass two identical inputShape entries so binary concat / add /
                // multiply have a sane two-operand setup. Pick the constructor
                // by SHAPE — first ctor whose parameters are all int[][] / int /
                // activation / defaulted. Falling back to "highest-arity-with-
                // null-for-everything-else" was unsafe: a future ctor overload
                // taking a non-defaulted reference parameter (e.g. a custom
                // schedule object) would receive null and either NRE inside
                // the ctor or pass validation only to crash on first Forward.
                var defaultAxis = inputShape.Length > 0 ? inputShape.Length - 1 : 0;
                var activationFuncType = typeof(IActivationFunction<>).MakeGenericType(typeof(T));
                var ctorB = type.GetConstructors()
                    .Where(c =>
                    {
                        var ps = c.GetParameters();
                        foreach (var p in ps)
                        {
                            if (p.ParameterType == typeof(int[][])) continue;
                            if (p.ParameterType == typeof(int)) continue;
                            if (p.ParameterType == activationFuncType) continue;
                            if (p.HasDefaultValue) continue;
                            // Non-defaulted parameter we can't resolve from
                            // (inputShape, additionalParams, activation): reject
                            // this overload.
                            return false;
                        }
                        return ps.Length >= 1; // at minimum needs the inputShapes arg
                    })
                    .OrderByDescending(c => c.GetParameters().Length)
                    .FirstOrDefault();
                if (ctorB is null)
                {
                    // No safely-fillable ctor: fall through to the matcher
                    // which has its own activation-restoration + defaulting
                    // path and surfaces a clear error if it can't fill any
                    // ctor either.
                    instance = TryConstructByMatchingMetadata<T>(type, inputShape, outputShape, additionalParams, layerType);
                    if (instance is null)
                    {
                        throw new MissingLayerCtorException(
                            $"Cannot find a {layerType} constructor whose non-defaulted parameters " +
                            $"are all resolvable from (inputShape, additionalParams, activation). " +
                            $"Public ctors: [{string.Join(" | ", type.GetConstructors().Select(c => "(" + string.Join(", ", c.GetParameters().Select(p => p.ParameterType.Name + " " + p.Name)) + ")"))}].");
                    }
                }
                else
                {
                    var psB = ctorB.GetParameters();
                    var argsB = new object?[psB.Length];
                    for (int i = 0; i < psB.Length; i++)
                    {
                        var p = psB[i];
                        if (p.ParameterType == typeof(int[][])) argsB[i] = new int[][] { inputShape, inputShape };
                        else if (p.ParameterType == typeof(int)) argsB[i] = TryGetInt(additionalParams, "Axis") ?? defaultAxis;
                        else if (p.HasDefaultValue) argsB[i] = p.DefaultValue;
                        // Activation: TryRestoreActivation if metadata holds it,
                        // else null is safe — this ctor signature accepts null
                        // for activation (the layer's IdentityActivation default
                        // path).
                        else if (p.ParameterType == activationFuncType)
                            argsB[i] = TryCreateActivationInstance(additionalParams, "ScalarActivationType", activationFuncType);
                        else argsB[i] = null;
                    }
                    instance = ctorB.Invoke(argsB);
                }
            }
            else if (genericDef.Name == "ConvLSTMLayer`1")
            {
                // (int[] inputShape, int kernelSize, int filters, int padding,
                //  int strides, IActivationFunction).
                // ConvLSTM expects inputShape rank 4: [time, channels, H, W].
                // ConvLSTMLayer.GetMetadata persists KernelSize / Filters /
                // Padding / Strides — fail fast if any are missing or if the
                // input shape is degenerate, rather than fabricating values
                // that produce a structurally-wrong reconstruction (issue #1239).
                if (inputShape.Length < 4)
                {
                    throw new InvalidOperationException(
                        $"ConvLSTMLayer requires serialized inputShape with rank 4 " +
                        $"[time, channels, height, width]; got rank {inputShape.Length} " +
                        $"(shape [{string.Join(",", inputShape)}]). Re-serialize with the " +
                        $"current LayerBase shape persistence to recover.");
                }
                int kernelSize = TryGetInt(additionalParams, "KernelSize")
                    ?? throw new InvalidOperationException(
                        "ConvLSTMLayer requires 'KernelSize' metadata (added in #1239). " +
                        "Re-serialize the network with the current GetMetadata implementation.");
                int filters = TryGetInt(additionalParams, "Filters")
                    ?? throw new InvalidOperationException(
                        "ConvLSTMLayer requires 'Filters' metadata (added in #1239).");
                int padding = TryGetInt(additionalParams, "Padding")
                    ?? throw new InvalidOperationException(
                        "ConvLSTMLayer requires 'Padding' metadata (added in #1239).");
                int strides = TryGetInt(additionalParams, "Strides")
                    ?? throw new InvalidOperationException(
                        "ConvLSTMLayer requires 'Strides' metadata (added in #1239).");

                var ctorC = type.GetConstructors().OrderByDescending(c => c.GetParameters().Length).FirstOrDefault() ?? throw new MissingLayerCtorException($"Cannot find any public constructor for {layerType} during deserialization.");
                var psC = ctorC.GetParameters();
                var argsC = new object?[psC.Length];
                for (int i = 0; i < psC.Length; i++)
                {
                    var p = psC[i];
                    var n = (p.Name ?? "").ToLowerInvariant();
                    if (p.ParameterType == typeof(int[])) argsC[i] = inputShape;
                    else if (p.ParameterType == typeof(int))
                    {
                        argsC[i] = n switch
                        {
                            "kernelsize" => kernelSize,
                            "filters" => filters,
                            "padding" => padding,
                            "strides" => strides,
                            _ => p.HasDefaultValue && p.DefaultValue is int defaultValue ? defaultValue : throw new InvalidOperationException(
                                $"ConvLSTMLayer ctor parameter '{n}' has no metadata mapping " +
                                $"and no default value."),
                        };
                    }
                    else if (p.HasDefaultValue) argsC[i] = p.DefaultValue;
                    else argsC[i] = null;
                }
                instance = ctorC.Invoke(argsC);
            }
            else if (genericDef.Name == "TransformerEncoderBlock`1")
            {
                // Pre-LN transformer encoder block (ctor: hiddenSize, numHeads, ffnDim, dropoutRate).
                // TransformerEncoderBlock.GetMetadata persists all four — fail fast if the
                // dimension metadata is missing rather than fabricating defaults that may
                // violate hiddenSize % numHeads == 0.
                int hsTeb = TryGetInt(additionalParams, "HiddenSize")
                    ?? (inputShape.Length > 0 ? inputShape[inputShape.Length - 1] : throw new InvalidOperationException(
                        $"{genericDef.Name} requires 'HiddenSize' metadata or a rank>=1 inputShape."));
                int nhTeb = TryGetInt(additionalParams, "NumHeads")
                    ?? throw new InvalidOperationException($"{genericDef.Name} requires 'NumHeads' metadata.");
                int ffTeb = TryGetInt(additionalParams, "FfnDim")
                    ?? throw new InvalidOperationException($"{genericDef.Name} requires 'FfnDim' metadata.");
                double drTeb = TryGetDouble(additionalParams, "DropoutRate") ?? 0.0;
                // A block saved before LayerNormEpsilon was persisted used the LayerNorm default.
                double epsTeb = TryGetDouble(additionalParams, "LayerNormEpsilon") ?? NumericalStabilityHelper.LargeEpsilon;
                // A block saved before NormPlacement was persisted was always Pre-LN. A value that is present but not a
                // placement is corrupt metadata: rebuilding it with the other placement would compute a different function.
                var placementTeb = AiDotNet.Enums.TransformerNormPlacement.PreNorm;
                string? placementTextTeb = TryGetString(additionalParams, "NormPlacement");
                if (placementTextTeb is not null
                    && (!Enum.TryParse(placementTextTeb, ignoreCase: false, out placementTeb)
                        || !Enum.IsDefined(typeof(AiDotNet.Enums.TransformerNormPlacement), placementTeb)))
                    throw new InvalidOperationException(
                        $"{genericDef.Name} metadata is corrupt: NormPlacement '{placementTextTeb}' is not a TransformerNormPlacement.");
                // Validate positivity BEFORE the modulo: a corrupt numHeads of 0 would make
                // (hsTeb % nhTeb) throw DivideByZeroException, and a negative value would pass the
                // modulo (C# % takes the dividend's sign) yet yield a negative per-head dimension.
                if (hsTeb <= 0 || nhTeb <= 0 || ffTeb <= 0)
                    throw new InvalidOperationException(
                        $"{genericDef.Name} metadata is corrupt: hiddenSize ({hsTeb}), numHeads ({nhTeb}), " +
                        $"and ffnDim ({ffTeb}) must all be positive.");
                if (hsTeb % nhTeb != 0)
                {
                    throw new InvalidOperationException(
                        $"{genericDef.Name} divisibility violation: hiddenSize ({hsTeb}) must be a " +
                        $"multiple of numHeads ({nhTeb}). Serialized metadata is corrupt.");
                }
                var activationFuncTypeTeb = typeof(IActivationFunction<>).MakeGenericType(typeof(T));
                object? ffnActivationTeb = TryCreateActivationInstance(additionalParams, "FfnActivationType", activationFuncTypeTeb);
                var ctorTeb = type.GetConstructors().OrderByDescending(c => c.GetParameters().Length).FirstOrDefault()
                    ?? throw new MissingLayerCtorException($"Cannot find any public constructor for {layerType} during deserialization.");
                var psTeb = ctorTeb.GetParameters();
                var argsTeb = new object?[psTeb.Length];
                for (int i = 0; i < psTeb.Length; i++)
                {
                    var p = psTeb[i];
                    var n = (p.Name ?? "").ToLowerInvariant();
                    argsTeb[i] = (p.ParameterType, n) switch
                    {
                        (Type t, _) when t == typeof(int) && n == "hiddensize" => hsTeb,
                        (Type t, _) when t == typeof(int) && n == "numheads" => nhTeb,
                        (Type t, _) when t == typeof(int) && n == "ffndim" => ffTeb,
                        (Type t, _) when t == typeof(double) && n == "dropoutrate" => drTeb,
                        // Restore the FFN inner activation (GELU for BERT-class encoders);
                        // null falls back to the ctor default (ReLU) for blocks that did
                        // not persist one.
                        (_, "ffnactivation") => ffnActivationTeb,
                        (_, "normplacement") => placementTeb,
                        (Type t, _) when t == typeof(double) && n == "layernormepsilon" => epsTeb,
                        _ => p.HasDefaultValue ? p.DefaultValue : null,
                    };
                }
                var blockTeb = (NeuralNetworks.Layers.TransformerEncoderBlock<T>)ctorTeb.Invoke(argsTeb);
                if (blockTeb.AttentionLayer is MultiHeadAttentionLayer<T> attentionTeb)
                    RestoreNestedMultiHeadAttentionConfiguration(attentionTeb, additionalParams,
                        NeuralNetworks.Layers.TransformerEncoderBlock<T>.AttentionMetadataPrefix);
                blockTeb.DropsHiddenUnits = TryGetBool(additionalParams, "DropsHiddenUnits") ?? false;
                instance = blockTeb;
            }
            else if (genericDef.Name == "TimeSformerBlockLayer`1")
            {
                int hsTsb = TryGetInt(additionalParams, "HiddenSize")
                    ?? (inputShape.Length > 0 ? inputShape[inputShape.Length - 1] : throw new InvalidOperationException(
                        $"{genericDef.Name} requires 'HiddenSize' metadata or a rank>=1 inputShape."));
                int nhTsb = TryGetInt(additionalParams, "NumHeads")
                    ?? throw new InvalidOperationException($"{genericDef.Name} requires 'NumHeads' metadata.");
                int ffTsb = TryGetInt(additionalParams, "FfnDim")
                    ?? throw new InvalidOperationException($"{genericDef.Name} requires 'FfnDim' metadata.");
                int nfTsb = TryGetInt(additionalParams, "NumFrames")
                    ?? throw new InvalidOperationException($"{genericDef.Name} requires 'NumFrames' metadata.");

                if (hsTsb <= 0 || nhTsb <= 0 || ffTsb <= 0 || nfTsb <= 0)
                    throw new InvalidOperationException(
                        $"{genericDef.Name} metadata is corrupt: hiddenSize ({hsTsb}), numHeads ({nhTsb}), " +
                        $"ffnDim ({ffTsb}), and numFrames ({nfTsb}) must all be positive.");
                if (hsTsb % nhTsb != 0)
                {
                    throw new InvalidOperationException(
                        $"{genericDef.Name} divisibility violation: hiddenSize ({hsTsb}) must be a " +
                        $"multiple of numHeads ({nhTsb}). Serialized metadata is corrupt.");
                }

                var activationFuncTypeTsb = typeof(IActivationFunction<>).MakeGenericType(typeof(T));
                object? ffnActivationTsb = TryCreateActivationInstance(additionalParams, "FfnActivationType", activationFuncTypeTsb);
                var ctorTsb = type.GetConstructors().OrderByDescending(c => c.GetParameters().Length).FirstOrDefault()
                    ?? throw new MissingLayerCtorException($"Cannot find any public constructor for {layerType} during deserialization.");
                var psTsb = ctorTsb.GetParameters();
                var argsTsb = new object?[psTsb.Length];
                for (int i = 0; i < psTsb.Length; i++)
                {
                    var p = psTsb[i];
                    var n = (p.Name ?? "").ToLowerInvariant();
                    argsTsb[i] = (p.ParameterType, n) switch
                    {
                        (Type t, _) when t == typeof(int) && n == "hiddensize" => hsTsb,
                        (Type t, _) when t == typeof(int) && n == "numheads" => nhTsb,
                        (Type t, _) when t == typeof(int) && n == "ffndim" => ffTsb,
                        (Type t, _) when t == typeof(int) && n == "numframes" => nfTsb,
                        (_, "ffnactivation") => ffnActivationTsb,
                        _ => p.HasDefaultValue ? p.DefaultValue : null,
                    };
                }
                instance = ctorTsb.Invoke(argsTsb);
            }
            else if (genericDef.Name == "TransformerDecoderBlock`1")
            {
                // Pre-LN decoder block (ctor: hiddenSize, numHeads, ffnDim, dropoutRate).
                int hsTdb = TryGetInt(additionalParams, "HiddenSize")
                    ?? (inputShape.Length > 0 ? inputShape[inputShape.Length - 1] : throw new InvalidOperationException(
                        $"{genericDef.Name} requires 'HiddenSize' metadata or a rank>=1 inputShape."));
                int nhTdb = TryGetInt(additionalParams, "NumHeads")
                    ?? throw new InvalidOperationException($"{genericDef.Name} requires 'NumHeads' metadata.");
                int ffTdb = TryGetInt(additionalParams, "FfnDim")
                    ?? throw new InvalidOperationException($"{genericDef.Name} requires 'FfnDim' metadata.");
                double drTdb = TryGetDouble(additionalParams, "DropoutRate") ?? 0.0;
                // Validate positivity before the modulo (numHeads==0 would throw DivideByZeroException;
                // a negative value would slip past % and yield a negative per-head dimension).
                if (hsTdb <= 0 || nhTdb <= 0 || ffTdb <= 0)
                    throw new InvalidOperationException(
                        $"{genericDef.Name} metadata is corrupt: hiddenSize ({hsTdb}), numHeads ({nhTdb}), " +
                        $"and ffnDim ({ffTdb}) must all be positive.");
                if (hsTdb % nhTdb != 0)
                {
                    throw new InvalidOperationException(
                        $"{genericDef.Name} divisibility violation: hiddenSize ({hsTdb}) must be a " +
                        $"multiple of numHeads ({nhTdb}). Serialized metadata is corrupt.");
                }
                var ctorTdb = type.GetConstructors().OrderByDescending(c => c.GetParameters().Length).FirstOrDefault()
                    ?? throw new MissingLayerCtorException($"Cannot find any public constructor for {layerType} during deserialization.");
                var psTdb = ctorTdb.GetParameters();
                var argsTdb = new object?[psTdb.Length];
                for (int i = 0; i < psTdb.Length; i++)
                {
                    var p = psTdb[i];
                    var n = (p.Name ?? "").ToLowerInvariant();
                    argsTdb[i] = (p.ParameterType, n) switch
                    {
                        (Type t, _) when t == typeof(int) && n == "hiddensize" => hsTdb,
                        (Type t, _) when t == typeof(int) && n == "numheads" => nhTdb,
                        (Type t, _) when t == typeof(int) && n == "ffndim" => ffTdb,
                        (Type t, _) when t == typeof(double) && n == "dropoutrate" => drTdb,
                        (_, "ffnactivation") => TryCreateActivationInstance(additionalParams, "FfnActivationType",
                            typeof(IActivationFunction<>).MakeGenericType(typeof(T))),
                        _ => p.HasDefaultValue ? p.DefaultValue : null,
                    };
                }
                var blockTdb = (NeuralNetworks.Layers.TransformerDecoderBlock<T>)ctorTdb.Invoke(argsTdb);
                if (blockTdb.SelfAttentionLayer is MultiHeadAttentionLayer<T> selfAttentionTdb)
                    RestoreNestedMultiHeadAttentionConfiguration(selfAttentionTdb, additionalParams,
                        NeuralNetworks.Layers.TransformerDecoderBlock<T>.SelfAttentionMetadataPrefix);
                RestoreNestedMultiHeadAttentionConfiguration(blockTdb.CrossAttentionLayer, additionalParams,
                    NeuralNetworks.Layers.TransformerDecoderBlock<T>.CrossAttentionMetadataPrefix);
                instance = blockTdb;
            }
            else if (genericDef.Name == "GroupedQueryAttentionLayer`1" || genericDef.Name == "CachedGroupedQueryAttention`1")
            {
                // (int sequenceLength, int embeddingDimension, int numHeads, int numKVHeads, ...).
                // numHeads must be a multiple of numKVHeads, embeddingDimension % numHeads == 0.
                // GroupedQueryAttentionLayer.GetMetadata persists all four
                // dimensions — fail fast if any are missing rather than
                // fabricating defaults that may not satisfy the layer's
                // divisibility constraints (issue #1239).
                int seqLen = TryGetInt(additionalParams, "SequenceLength")
                    ?? (inputShape.Length > 0 ? inputShape[0] : throw new InvalidOperationException(
                        $"{genericDef.Name} requires 'SequenceLength' metadata or a rank>=1 inputShape."));
                int embDim = TryGetInt(additionalParams, "EmbeddingDimension")
                    ?? (inputShape.Length > 1 ? inputShape[1] : throw new InvalidOperationException(
                        $"{genericDef.Name} requires 'EmbeddingDimension' metadata or a rank>=2 inputShape."));
                int numHeads = TryGetInt(additionalParams, "NumHeads")
                    ?? throw new InvalidOperationException(
                        $"{genericDef.Name} requires 'NumHeads' metadata (added in #1239).");
                int numKVHeads = TryGetInt(additionalParams, "NumKVHeads")
                    ?? throw new InvalidOperationException(
                        $"{genericDef.Name} requires 'NumKVHeads' metadata (added in #1239).");
                // Enforce divisibility constraints — if violated, the metadata
                // is corrupt rather than something we should silently adjust.
                if (numHeads % numKVHeads != 0)
                {
                    throw new InvalidOperationException(
                        $"{genericDef.Name} divisibility violation: numHeads ({numHeads}) must be " +
                        $"a multiple of numKVHeads ({numKVHeads}). Serialized metadata is corrupt.");
                }
                if (embDim % numHeads != 0)
                {
                    throw new InvalidOperationException(
                        $"{genericDef.Name} divisibility violation: embeddingDimension ({embDim}) " +
                        $"must be a multiple of numHeads ({numHeads}). Serialized metadata is corrupt.");
                }
                // Restore the remaining shape/behaviour ctor arguments (added so clones stay functionally
                // identical): custom head dimension (Gemma), causal mask, Q/K/V projection bias (Qwen2), and the
                // attention logit soft-cap (Gemma-2). Missing => the pre-metadata default, preserving old payloads.
                int? headDimG = OptionalInt(additionalParams, "HeadDimension", genericDef.Name);
                bool useCausalMaskG = TryGetBool(additionalParams, "UseCausalMask") ?? false;
                // Absent => 0 (pre-window payloads); present but malformed => corrupt metadata, never 0,
                // which would silently turn a local-attention layer into full attention.
                int slidingWindowG = OptionalInt(additionalParams, "SlidingWindowSize", genericDef.Name) ?? 0;
                bool useProjBiasG = TryGetBool(additionalParams, "UseProjectionBias") ?? false;
                // Payloads written before the output bias became optional always had one.
                bool useOutputBiasG = TryGetBool(additionalParams, "UseOutputBias") ?? true;
                double softcapG = TryGetDouble(additionalParams, "AttnLogitSoftcap") ?? 0.0;

                var ctorG = type.GetConstructors().OrderByDescending(c => c.GetParameters().Length).FirstOrDefault() ?? throw new MissingLayerCtorException($"Cannot find any public constructor for {layerType} during deserialization.");
                var psG = ctorG.GetParameters();
                var argsG = new object?[psG.Length];
                for (int i = 0; i < psG.Length; i++)
                {
                    var p = psG[i];
                    var n = (p.Name ?? "").ToLowerInvariant();
                    argsG[i] = (p.ParameterType, n) switch
                    {
                        (Type t, _) when t == typeof(int) && n == "sequencelength" => seqLen,
                        (Type t, _) when t == typeof(int) && n == "embeddingdimension" => embDim,
                        (Type t, _) when t == typeof(int) && n == "numheads" => numHeads,
                        (Type t, _) when t == typeof(int) && n == "numkvheads" => numKVHeads,
                        (Type t, _) when t == typeof(int?) && n == "headdimension" => headDimG,
                        (Type t, _) when t == typeof(bool) && n == "usecausalmask" => useCausalMaskG,
                        (Type t, _) when t == typeof(int) && n == "slidingwindowsize" => slidingWindowG,
                        (Type t, _) when t == typeof(bool) && n == "useprojectionbias" => useProjBiasG,
                        (Type t, _) when t == typeof(bool) && n == "useoutputbias" => useOutputBiasG,
                        (Type t, _) when t == typeof(double) && n == "attnlogitsoftcap" => softcapG,
                        (Type t, _) when t == typeof(int) && n.Contains("layerindex") => 0,
                        (Type t, _) when t == typeof(int) => 1,
                        (Type t, _) when t == typeof(bool) => p.HasDefaultValue ? p.DefaultValue : false,
                        _ => p.HasDefaultValue ? p.DefaultValue : null,
                    };
                }
                instance = ctorG.Invoke(argsG);

                // Reconstruct RoPE / ALiBi. Both GQA layers configure positional encoding AFTER construction (it is
                // not a ctor argument), so a clone that skipped this lost RoPE entirely and diverged. Configure it
                // from the persisted type + theta via the layer's public method.
                var posEncStrG = additionalParams != null && additionalParams.TryGetValue("PositionalEncoding", out var peObj)
                    ? peObj?.ToString() : null;
                if (!string.IsNullOrEmpty(posEncStrG) && posEncStrG != "None"
                    && Enum.TryParse<Enums.PositionalEncodingType>(posEncStrG, out var peG)
                    && peG != Enums.PositionalEncodingType.None)
                {
                    double ropeThetaG = TryGetDouble(additionalParams, "RoPETheta") ?? 10000.0;
                    // Payloads written before the table length was persisted were configured with the sequence length.
                    int positionalMaxG = TryGetInt(additionalParams, "PositionalMaxSequenceLength") ?? seqLen;
                    var cfgMethod = type.GetMethod("ConfigurePositionalEncoding");
                    cfgMethod?.Invoke(instance, new object[] { peG, ropeThetaG, positionalMaxG });
                    if (peG == Enums.PositionalEncodingType.Rotary)
                        RestoreRotaryScaling(instance, additionalParams);
                }

                if (instance is NeuralNetworks.Layers.GroupedQueryAttentionLayer<T> gqaG)
                    RestoreQueryPreAttentionScalar(gqaG, additionalParams);
            }
            else if (genericDef.Name == "PreLNTransformerBlock`1")
            {
                // (int hiddenSize, int ffnDim, LayerBase<T> attention, IActivationFunction<T>? ffnActivation, bool gated).
                // The ctor rebuilds the RMSNorms + FFN from hiddenSize/ffnDim/gated/ffnActivation; only the injected
                // (polymorphic) attention sublayer must round-trip, so PreLNTransformerBlock.GetMetadata persists it
                // as an "Attn."-prefixed sub-blob (type + its own metadata + shapes) which we rebuild recursively.
                int hsPln = TryGetInt(additionalParams, "HiddenSize")
                    ?? throw new InvalidOperationException($"{genericDef.Name} requires 'HiddenSize' metadata.");
                int ffPln = TryGetInt(additionalParams, "FfnDim")
                    ?? throw new InvalidOperationException($"{genericDef.Name} requires 'FfnDim' metadata.");
                bool gatedPln = TryGetBool(additionalParams, "Gated")
                    ?? TryGetBool(additionalParams, "UseGatedSwiGLU")
                    ?? false;
                var activationFuncTypePln = typeof(IActivationFunction<>).MakeGenericType(typeof(T));
                object? ffnActivationPln = TryCreateActivationInstance(additionalParams, "FfnActivationType", activationFuncTypePln);

                string? attnTypePlnRaw = additionalParams != null && additionalParams.TryGetValue("Attn.LayerType", out var atObj)
                    ? atObj?.ToString() : null;
                if (attnTypePlnRaw is null || attnTypePlnRaw.Length == 0)
                    throw new InvalidOperationException(
                        $"{genericDef.Name} requires 'Attn.LayerType' metadata to rebuild its attention sublayer.");
                string attnTypePln = attnTypePlnRaw;
                int[] attnInPln = TryGetIntArray(additionalParams, "Attn.InputShape") ?? inputShape;
                int[] attnOutPln = TryGetIntArray(additionalParams, "Attn.OutputShape") ?? outputShape;
                var attnParamsPln = new Dictionary<string, object>();
                if (additionalParams != null)
                {
                    foreach (var kv in additionalParams)
                    {
                        if (kv.Key.Length > 5 && kv.Key.StartsWith("Attn.", StringComparison.Ordinal)
                            && kv.Key != "Attn.LayerType" && kv.Key != "Attn.InputShape" && kv.Key != "Attn.OutputShape")
                        {
                            attnParamsPln[kv.Key.Substring(5)] = kv.Value;
                        }
                    }
                }
                var attnLayerPln = CreateLayerFromType<T>(attnTypePln, attnInPln, attnOutPln, attnParamsPln) as LayerBase<T>
                    ?? throw new InvalidOperationException(
                        $"{genericDef.Name}: rebuilt attention '{attnTypePln}' is not a LayerBase<T>.");

                // Payloads written before the epsilon was persisted used the RMSNorm default.
                double normEpsPln = TryGetDouble(additionalParams, "NormEpsilon")
                    ?? NeuralNetworks.Layers.PreLNTransformerBlock<T>.DefaultNormEpsilon;
                // Payloads written before the FFN bias became optional had biases (Auto).
                var ffnBiasModePln = TryGetEnum<BiasMode>(additionalParams, "FfnBiasMode") ?? BiasMode.Auto;
                instance = new NeuralNetworks.Layers.PreLNTransformerBlock<T>(
                    hsPln, ffPln, attnLayerPln, (IActivationFunction<T>?)ffnActivationPln, gatedPln, normEpsPln, ffnBiasModePln);
            }
            else if (genericDef.Name == "MesaNetLayer`1")
            {
                // (sequenceLength, modelDimension, numHeads, regularization, IActivation, IInitStrategy)
                // MesaNetLayer.GetMetadata persists SequenceLength / ModelDimension
                // / NumHeads / Regularization — fail fast if any are missing
                // rather than fabricating defaults that may violate the layer's
                // divisibility / positivity constraints (issue #1239).
                int seqLen = TryGetInt(additionalParams, "SequenceLength")
                    ?? (inputShape.Length > 0 ? inputShape[0] : throw new InvalidOperationException(
                        "MesaNetLayer requires 'SequenceLength' metadata or a rank>=1 inputShape."));
                int modelDim = TryGetInt(additionalParams, "ModelDimension")
                    ?? throw new InvalidOperationException(
                        "MesaNetLayer requires 'ModelDimension' metadata (added in #1239).");
                int numHeads = TryGetInt(additionalParams, "NumHeads")
                    ?? throw new InvalidOperationException(
                        "MesaNetLayer requires 'NumHeads' metadata (added in #1239).");
                if (modelDim % numHeads != 0)
                {
                    throw new InvalidOperationException(
                        $"MesaNetLayer divisibility violation: modelDimension ({modelDim}) must be " +
                        $"a multiple of numHeads ({numHeads}). Serialized metadata is corrupt.");
                }
                // MesaNet's ctor validates Regularization > 0; persist it so we
                // don't fabricate the default 1e-3 when the original was different.
                double reg = TryGetDouble(additionalParams, "Regularization")
                    ?? throw new InvalidOperationException(
                        "MesaNetLayer requires 'Regularization' metadata (added in #1239).");
                var ctorM = type.GetConstructors().OrderByDescending(c => c.GetParameters().Length).FirstOrDefault() ?? throw new MissingLayerCtorException($"Cannot find any public constructor for {layerType} during deserialization.");
                var psM = ctorM.GetParameters();
                var argsM = new object?[psM.Length];
                for (int i = 0; i < psM.Length; i++)
                {
                    var p = psM[i];
                    var n = (p.Name ?? "").ToLowerInvariant();
                    argsM[i] = (p.ParameterType, n) switch
                    {
                        (Type t, _) when t == typeof(int) && n == "sequencelength" => seqLen,
                        (Type t, _) when t == typeof(int) && n == "modeldimension" => modelDim,
                        (Type t, _) when t == typeof(int) && n == "numheads" => numHeads,
                        (Type t, _) when t == typeof(double) => reg,
                        _ => p.HasDefaultValue ? p.DefaultValue : null,
                    };
                }
                instance = ctorM.Invoke(argsM);
            }
            else if (genericDef.Name == "NHiTSStackTensor`1")
            {
                // (lookback, horizon, numKnots, hiddenSize, numLayers, numBlocks, poolingSize, poolingMode,
                //  interpolationMode, dropoutRate, seed). NHiTSStackTensor.GetMetadata persists every argument
                // but seed, which only draws the initial weights the saved parameters replace (issue #1239).
                int RequireNHiTS(string key) => TryGetInt(additionalParams, key)
                    ?? throw new InvalidOperationException($"NHiTSStackTensor requires '{key}' metadata.");
                string RequireNHiTSText(string key) => additionalParams is not null && additionalParams.TryGetValue(key, out var v) && v is not null
                    ? v.ToString() ?? throw new InvalidOperationException($"NHiTSStackTensor requires '{key}' metadata.")
                    : throw new InvalidOperationException($"NHiTSStackTensor requires '{key}' metadata.");

                var poolingMode = (AiDotNet.Models.Options.NHiTSPoolingMode)Enum.Parse(
                    typeof(AiDotNet.Models.Options.NHiTSPoolingMode), RequireNHiTSText("PoolingMode"));
                var interpolationMode = (AiDotNet.Models.Options.NHiTSInterpolationMode)Enum.Parse(
                    typeof(AiDotNet.Models.Options.NHiTSInterpolationMode), RequireNHiTSText("InterpolationMode"));
                // Absent (a record written before dropout was persisted) means no dropout; a present value must be a
                // valid rate, never silently replaced by zero.
                double dropoutRate = ReadNHiTSDropoutRate(additionalParams);

                var ctorN = type.GetConstructors().OrderByDescending(c => c.GetParameters().Length).FirstOrDefault() ?? throw new MissingLayerCtorException($"Cannot find any public constructor for {layerType} during deserialization.");
                var psN = ctorN.GetParameters();
                var argsN = new object?[psN.Length];
                for (int i = 0; i < psN.Length; i++)
                {
                    var p = psN[i];
                    var n = (p.Name ?? "").ToLowerInvariant();
                    argsN[i] = n switch
                    {
                        "lookback" => RequireNHiTS("Lookback"),
                        "horizon" => RequireNHiTS("Horizon"),
                        "numknots" => RequireNHiTS("NumKnots"),
                        "hiddensize" => RequireNHiTS("HiddenSize"),
                        "numlayers" => RequireNHiTS("NumLayers"),
                        "numblocks" => RequireNHiTS("NumBlocks"),
                        "poolingsize" => RequireNHiTS("PoolingSize"),
                        "poolingmode" => poolingMode,
                        "interpolationmode" => interpolationMode,
                        "dropoutrate" => dropoutRate,
                        "seed" => 0,
                        _ when p.HasDefaultValue => p.DefaultValue,
                        _ => throw new InvalidOperationException(
                            $"NHiTSStackTensor ctor parameter '{n}' has no metadata mapping " +
                            $"and no default value."),
                    };
                }
                instance = ctorN.Invoke(argsN);
            }
            else if (genericDef.Name == "HybridBlockScheduler`1")
            {
                // (sequenceLength, ILayer<T>[] blocks, bool[] isAttentionBlock,
                //  HybridSchedulePattern, modelDimension, IActivationFunction)
                // HybridBlockScheduler.GetMetadata persists SequenceLength /
                // ModelDimension / NumBlocks / SchedulePattern. Fail fast if
                // missing — issue #1239. The inner blocks now round-trip as
                // proper MambaBlock / GatedLinearAttentionLayer instances based
                // on the AttentionPattern + per-type dimension metadata that
                // GetMetadata persists, so SetParameters can correctly route
                // params into each real sub-block (Jamba/Samba/Zamba Clone tests).
                int seqLen = TryGetInt(additionalParams, "SequenceLength")
                    ?? throw new InvalidOperationException(
                        "HybridBlockScheduler requires 'SequenceLength' metadata (added in #1239).");
                int modelDim = TryGetInt(additionalParams, "ModelDimension")
                    ?? throw new InvalidOperationException(
                        "HybridBlockScheduler requires 'ModelDimension' metadata (added in #1239).");
                int numBlocks = TryGetInt(additionalParams, "NumBlocks")
                    ?? throw new InvalidOperationException(
                        "HybridBlockScheduler requires 'NumBlocks' metadata (added in #1239).");

                // Recover the per-position attention/SSM pattern from metadata.
                // Older models without AttentionPattern metadata fall back to
                // all-SSM (the placeholder regime before block-typed deser).
                var isAttentionPattern = new bool[numBlocks];
                if (additionalParams is not null
                    && additionalParams.TryGetValue("AttentionPattern", out var patternObj)
                    && patternObj is string patternStr)
                {
                    int n = Math.Min(numBlocks, patternStr.Length);
                    for (int i = 0; i < n; i++)
                        isAttentionPattern[i] = patternStr[i] == '1';
                }

                // Per-type dimension metadata (sampled from the source model's
                // first SSM / first attention block in HybridBlockScheduler.GetMetadata).
                int mambaStateDim = TryGetInt(additionalParams, "MambaStateDimension") ?? 16;
                int mambaExpand = TryGetInt(additionalParams, "MambaExpandFactor") ?? 2;
                int mambaConv = TryGetInt(additionalParams, "MambaConvKernelSize") ?? 4;
                int mambaDtRank = TryGetInt(additionalParams, "MambaDtRank") ?? -1;
                int attnNumHeads = TryGetInt(additionalParams, "AttentionNumHeads") ?? 8;

                // Mamba2Block dims. Zamba2 uses Mamba2Block for BOTH its SSM AND its
                // attention-flagged positions, so SsmBlockType / AttnBlockType select
                // the concrete inner-block class per bucket. Without this the rebuild
                // used MambaBlock/GLA and the scheduler ParameterCount diverged from
                // the original (Zamba2 Clone_AfterTraining: 5052928 vs 5618976).
                int m2StateDim = TryGetInt(additionalParams, "Mamba2StateDimension") ?? 64;
                int m2NumHeads = TryGetInt(additionalParams, "Mamba2NumHeads") ?? 8;
                int m2Expand = TryGetInt(additionalParams, "Mamba2ExpandFactor") ?? 2;
                int m2Conv = TryGetInt(additionalParams, "Mamba2ConvKernelSize") ?? 4;
                int m2Chunk = TryGetInt(additionalParams, "Mamba2ChunkSize") ?? 64;
                string ssmType = (additionalParams?.TryGetValue("SsmBlockType", out var sst) == true ? sst as string : null) ?? "Mamba1";
                string attnType = (additionalParams?.TryGetValue("AttnBlockType", out var att) == true ? att as string : null) ?? "GLA";

                // Generic typed sub-blob ("AttnLayer." / "SsmLayer." prefix): softmax attention
                // (GroupedQueryAttentionLayer) and recurrent mixers without legacy keys (GatedDeltaNetLayer).
                ILayer<T> BuildBlobBlock(string prefix)
                {
                    string? blobType = additionalParams != null && additionalParams.TryGetValue(prefix + "LayerType", out var ltObj)
                        ? ltObj?.ToString() : null;
                    if (blobType is null || blobType.Length == 0)
                        throw new InvalidOperationException(
                            $"HybridBlockScheduler requires '{prefix}LayerType' metadata to rebuild its block.");
                    int[] blobIn = TryGetIntArray(additionalParams, prefix + "InputShape") ?? new[] { seqLen, modelDim };
                    int[] blobOut = TryGetIntArray(additionalParams, prefix + "OutputShape") ?? new[] { seqLen, modelDim };
                    var blobParams = new Dictionary<string, object>();
                    if (additionalParams != null)
                    {
                        foreach (var kv in additionalParams)
                        {
                            if (kv.Key.Length > prefix.Length && kv.Key.StartsWith(prefix, StringComparison.Ordinal)
                                && kv.Key != prefix + "LayerType" && kv.Key != prefix + "InputShape"
                                && kv.Key != prefix + "OutputShape")
                            {
                                blobParams[kv.Key.Substring(prefix.Length)] = kv.Value;
                            }
                        }
                    }
                    return CreateLayerFromType<T>(blobType, blobIn, blobOut, blobParams);
                }

                // Zamba ties one attention block across every attention position.
                bool sharedAttention = TryGetBool(additionalParams, "SharedAttention") ?? false;
                ILayer<T>? sharedAttentionBlock = null;

                ILayer<T> BuildSchedBlock(bool isAttn)
                {
                    if (isAttn && sharedAttention && sharedAttentionBlock is not null)
                        return sharedAttentionBlock;
                    var built = BuildSchedBlockCore(isAttn);
                    if (isAttn && sharedAttention)
                        sharedAttentionBlock = built;
                    return built;
                }

                ILayer<T> BuildSchedBlockCore(bool isAttn)
                {
                    string bt = isAttn ? attnType : ssmType;
                    if (bt == "Layer")
                        return BuildBlobBlock(isAttn ? "AttnLayer." : "SsmLayer.");
                    if (bt == "Mamba2")
                        return new NeuralNetworks.Layers.SSM.Mamba2Block<T>(
                            seqLen, modelDim, m2StateDim, m2NumHeads, m2Expand, m2Conv, m2Chunk);
                    if (isAttn)
                        return new NeuralNetworks.Layers.SSM.GatedLinearAttentionLayer<T>(
                            seqLen, modelDim, attnNumHeads);
                    return new NeuralNetworks.Layers.SSM.MambaBlock<T>(
                        seqLen, modelDim, mambaStateDim, mambaExpand, mambaConv, mambaDtRank);
                }

                // Construct numBlocks proper inner-block instances using the
                // metadata-driven type + dimensions. This makes the cloned
                // scheduler.ParameterCount match the original, so SetParameters
                // routes params into the correct sub-block shapes instead of
                // failing with a placeholder-vs-real mismatch.
                var blocksArrayType = typeof(ILayer<T>).MakeArrayType();
                var blocksArray = Array.CreateInstance(typeof(ILayer<T>), numBlocks);
                for (int b = 0; b < numBlocks; b++)
                    blocksArray.SetValue(BuildSchedBlock(isAttentionPattern[b]), b);

                var ctorH = type.GetConstructors().OrderByDescending(c => c.GetParameters().Length).FirstOrDefault() ?? throw new MissingLayerCtorException($"Cannot find any public constructor for {layerType} during deserialization.");
                var psH = ctorH.GetParameters();
                var argsH = new object?[psH.Length];
                for (int i = 0; i < psH.Length; i++)
                {
                    var p = psH[i];
                    var n = (p.Name ?? "").ToLowerInvariant();
                    if (p.ParameterType == blocksArrayType) argsH[i] = blocksArray;
                    else if (p.ParameterType == typeof(bool[])) argsH[i] = isAttentionPattern;
                    else if (p.ParameterType == typeof(int) && n == "sequencelength") argsH[i] = seqLen;
                    else if (p.ParameterType == typeof(int) && n == "modeldimension") argsH[i] = modelDim;
                    else if (p.ParameterType == typeof(int)) argsH[i] = 1;
                    else if (p.ParameterType.IsEnum) argsH[i] = Enum.GetValues(p.ParameterType).GetValue(0);
                    else if (p.HasDefaultValue) argsH[i] = p.DefaultValue;
                    else argsH[i] = null;
                }
                instance = ctorH.Invoke(argsH);

                RestoreSharedAttention((NeuralNetworks.Layers.SSM.HybridBlockScheduler<T>)instance, additionalParams);
            }
            else if (genericDef.Name == "HeterogeneousGraphLayer`1")
            {
                // (HeterogeneousGraphMetadata metadata, int outputFeatures,
                //  bool useBasis, int numBases, IActivationFunction)
                // The metadata type carries node/edge type info. Construct a
                // minimal valid instance with one node type ("default") and one
                // edge type ("default" -> "default") so the layer can be allocated.
                // Real Clone() would round-trip the actual metadata via
                // ILayerSerializationExtras.
                var hgmType = type.Assembly.GetTypes().FirstOrDefault(x => x.Name == "HeterogeneousGraphMetadata")
                    ?? throw new InvalidOperationException(
                        $"HeterogeneousGraphLayer reconstruction needs the `HeterogeneousGraphMetadata` " +
                        $"type to be present in {type.Assembly.FullName}, but no such type was found. " +
                        $"This usually means the type was renamed, moved to a different assembly, or " +
                        $"trimmed away by an aggressive linker / AOT compile. Restore the type or " +
                        $"adjust the deser branch to look up the new name.");
                object hgm = BuildPlaceholderHeterogeneousGraphMetadata(hgmType);

                var ctorHg = type.GetConstructors().OrderByDescending(c => c.GetParameters().Length).FirstOrDefault() ?? throw new MissingLayerCtorException($"Cannot find any public constructor for {layerType} during deserialization.");
                var psHg = ctorHg.GetParameters();
                var argsHg = new object?[psHg.Length];
                for (int i = 0; i < psHg.Length; i++)
                {
                    var p = psHg[i];
                    var n = (p.Name ?? "").ToLowerInvariant();
                    if (p.ParameterType == hgmType) argsHg[i] = hgm;
                    else if (p.ParameterType == typeof(int) && n.Contains("outputfeature")) argsHg[i] = 64;
                    else if (p.ParameterType == typeof(int) && n.Contains("numbase")) argsHg[i] = 4;
                    else if (p.ParameterType == typeof(int)) argsHg[i] = 1;
                    else if (p.ParameterType == typeof(bool)) argsHg[i] = p.HasDefaultValue ? p.DefaultValue : false;
                    else if (p.HasDefaultValue) argsHg[i] = p.DefaultValue;
                    else argsHg[i] = null;
                }
                instance = ctorHg.Invoke(argsHg);
            }
            else if (genericDef.Name == "GraphConvolutionalLoRAAdapter`1")
            {
                // (ILayer<T> baseLayer, int rank, double alpha, bool freezeBaseLayer)
                // The base layer must implement IGraphConvolutionLayer<T>; the
                // standard placeholder DenseLayer<T> doesn't, so allocate a real
                // GraphConvolutionalLayer<T> as the placeholder instead. Real
                // Clone() round-trips the actual wrapped graph layer via
                // ILayerSerializationExtras.
                var graphConvType = typeof(NeuralNetworks.Layers.GraphConvolutionalLayer<T>);
                var graphConvCtor = graphConvType.GetConstructor(new[] { typeof(int), typeof(int), typeof(IActivationFunction<T>) });
                var graphPlaceholder = graphConvCtor?.Invoke(new object?[] { 64, 64, null });
                if (graphPlaceholder is null)
                    throw new InvalidOperationException("Could not construct GraphConvolutionalLayer placeholder for GraphConvolutionalLoRAAdapter.");

                int gclRank = TryGetInt(additionalParams, "Rank") ?? 4;
                double gclAlpha = TryGetDouble(additionalParams, "Alpha") ?? -1.0;
                bool gclFreeze = TryGetBool(additionalParams, "FreezeBaseLayer") ?? true;
                var gclCtor = type.GetConstructors().First();
                instance = gclCtor.Invoke(new object?[] { graphPlaceholder, gclRank, gclAlpha, gclFreeze });
            }
            else if (IsLoRAAdapterWithSpecificValidation(genericDef))
            {
                // LoRA adapters with extra ctor validation (range checks,
                // index lookups against bank sizes, etc.). My matcher's generic
                // defaults sometimes violate the validation, so we hand-pick
                // safe values for these adapters here.
                instance = ConstructLoRAAdapterWithValidation<T>(type, genericDef, additionalParams, layerType);
                if (instance is null)
                {
                    throw new InvalidOperationException(
                        $"Could not construct {layerType} (LoRA adapter with constraint failures).");
                }
            }
            else if (IsLoRAAdapterRequiringSharedMatrices(genericDef))
            {
                // VeRA / TiedLoRA / DVoRA require their static
                // InitializeSharedMatrices to be called once before any adapter
                // instance is constructed. Initialize now using sensible defaults
                // so reconstruction succeeds. This is correct round-trip: real
                // Clone() should also call InitializeSharedMatrices once at the
                // network level, but doing it lazily here is the safer fallback.
                EnsureLoRASharedMatricesInitialized<T>(genericDef);
                instance = TryConstructByMatchingMetadata<T>(type, inputShape, outputShape, additionalParams, layerType);
                if (instance is null)
                {
                    throw new InvalidOperationException(
                        $"Could not construct {layerType} via reflection matcher even after initializing shared matrices.");
                }
            }
            else if (genericDef == typeof(SequenceTokenSliceLayer<>))
            {
                // SequenceTokenSliceLayer<T>(Position position) — round-tripped
                // via GetMetadata("Position") as its enum name. Use the shared
                // TryGetEnum<TEnum> helper so already-typed values pass through
                // (the inline Enum.TryParse path silently ignored non-string
                // values), and so the parsing convention stays consistent with
                // the rest of DeserializationHelper.
                //
                // Default to Position.Last only when the key is ABSENT.
                // GetMetadata always writes the enum name, so a present-but-
                // unparseable value means corrupt or incompatible serialized
                // data — surface that as an error rather than silently
                // collapsing to Last and changing layer semantics.
                SequenceTokenSliceLayer<T>.Position position;
                bool positionPresent = additionalParams is not null
                    && additionalParams.TryGetValue("Position", out _);
                if (!positionPresent)
                {
                    position = SequenceTokenSliceLayer<T>.Position.Last;
                }
                else
                {
                    var parsed = TryGetEnum<SequenceTokenSliceLayer<T>.Position>(additionalParams, "Position");
                    if (parsed is null)
                    {
                        var raw = (additionalParams ?? throw new InvalidOperationException("additionalParams is null where it is required."))["Position"];
                        throw new InvalidOperationException(
                            $"Invalid SequenceTokenSliceLayer Position metadata '{raw}' " +
                            $"(type {raw?.GetType().Name ?? "null"}). Expected one of: " +
                            $"{string.Join(", ", Enum.GetNames(typeof(SequenceTokenSliceLayer<T>.Position)))}.");
                    }
                    position = parsed.Value;
                }
                instance = new SequenceTokenSliceLayer<T>(position);
            }
            else if (genericDef == typeof(RBMLayer<>))
            {
                int visibleUnits = inputShape[0];
                int hiddenUnits = outputShape[0];
                instance = new RBMLayer<T>(visibleUnits, hiddenUnits, (IActivationFunction<T>?)null);
            }
            else if (genericDef == typeof(SpikingLayer<>))
            {
                int inputSize = inputShape[0];
                int outputSize = outputShape[0];
                instance = new SpikingLayer<T>(inputSize, outputSize);
            }
            else if (genericDef == typeof(TemporalMemoryLayer<>))
            {
                int columnCount = inputShape[0];
                int totalCells = outputShape[0];
                int cellsPerColumn = totalCells / Math.Max(1, columnCount);
                instance = new TemporalMemoryLayer<T>(columnCount, cellsPerColumn);
            }
            else if (genericDef == typeof(SpatialPoolerLayer<>))
            {
                int columnCount = outputShape[0];
                double sparsityThreshold = TryGetDouble(additionalParams, "SparsityThreshold") ?? 0.02;
                instance = new SpatialPoolerLayer<T>(columnCount, sparsityThreshold);
            }
            else if (genericDef == typeof(MeasurementLayer<>))
            {
                int size = inputShape[0];
                instance = new MeasurementLayer<T>(size);
            }
            else if (genericDef == typeof(QuantumLayer<>))
            {
                int inputSize = inputShape[0];
                int outputSize = outputShape[0];
                int numQubits = TryGetInt(additionalParams, "NumQubits") ?? Math.Max(4, (int)(Math.Log(Math.Max(inputSize, outputSize)) / Math.Log(2)));
                instance = new QuantumLayer<T>(inputSize, outputSize, numQubits);
            }
            else if (genericDef == typeof(MeanLayer<>) || genericDef == typeof(LogVarianceLayer<>))
            {
                // MeanLayer/LogVarianceLayer are now lazy: ctor signature is (int axis).
                // Resolve from input shape after construction so the deserialized layer
                // has concrete shapes for any subsequent SetParameters call.
                int axis = TryGetInt(additionalParams, "Axis") ?? 0;
                instance = Activator.CreateInstance(type, axis);
                if (instance is NeuralNetworks.Layers.LayerBase<T> meanOrVarLayer
                    && !meanOrVarLayer.IsShapeResolved
                    && inputShape.Length > 0
                    && Array.TrueForAll(inputShape, d => d > 0))
                {
                    meanOrVarLayer.ResolveFromShape(inputShape);
                }
            }
            else if (genericDef == typeof(ResidualLayer<>))
            {
                var scalarActivationFuncType = typeof(IActivationFunction<>).MakeGenericType(typeof(T));
                var vectorActivationFuncType = typeof(IVectorActivationFunction<>).MakeGenericType(typeof(T));
                // ResidualLayer can carry EITHER a scalar or a vector activation (it has a
                // ctor for each), and LayerBase.GetMetadata serializes whichever it holds
                // under ScalarActivationType / VectorActivationType. Restore both so a
                // vector-activation ResidualLayer doesn't silently round-trip to scalar/identity.
                bool hasResidualScalarActivation = additionalParams?.ContainsKey("ScalarActivationType") == true;
                bool hasResidualVectorActivation = additionalParams?.ContainsKey("VectorActivationType") == true;
                object? residualScalarActivation = TryCreateActivationInstance(additionalParams, "ScalarActivationType", scalarActivationFuncType);
                object? residualVectorActivation = TryCreateActivationInstance(additionalParams, "VectorActivationType", vectorActivationFuncType);
                // A present-but-unrestorable activation key means the saved model used an
                // activation we can't reconstruct. Falling through would silently swap it for
                // identity, deserializing a DIFFERENT model than was saved — reject instead.
                if (hasResidualScalarActivation && residualScalarActivation is null)
                    throw new InvalidOperationException(
                        $"ResidualLayer metadata contains ScalarActivationType='{(additionalParams ?? throw new InvalidOperationException("additionalParams is null where it is required."))["ScalarActivationType"]}' " +
                        "but it could not be restored; refusing to silently substitute identity.");
                if (hasResidualVectorActivation && residualVectorActivation is null)
                    throw new InvalidOperationException(
                        $"ResidualLayer metadata contains VectorActivationType='{(additionalParams ?? throw new InvalidOperationException("additionalParams is null where it is required."))["VectorActivationType"]}' " +
                        "but it could not be restored; refusing to silently substitute identity.");

                // Preferred path: reconstruct the inner layer by its REAL type from the
                // full type-name + I/O shapes + nested "Inner__" metadata written by
                // ResidualLayer.GetMetadata. This round-trips ANY inner layer (Conv,
                // Dense, …) instead of assuming a DenseLayer — without it, a ResidualLayer
                // wrapping a ConvolutionalLayer rebuilds as a wrong-sized DenseLayer and
                // SetParameters throws "Expected N parameters, but got M" on Clone/DeepCopy.
                ILayer<T>? innerLayer = null;
                string? innerTypeName = null;
                object? innerTypeObj = null;
                if (additionalParams != null
                    && additionalParams.TryGetValue("InnerLayerTypeName", out innerTypeObj))
                {
                    // The preferred metadata key is present, so an empty/non-string value is a
                    // HARD error: the legacy Dense fallback is only valid for older saves that
                    // never wrote InnerLayerTypeName at all. Silently rebuilding a named inner
                    // layer as Dense would deserialize the wrong architecture. The pattern match
                    // narrows innerTypeName to non-null on net471 too (string.IsNullOrWhiteSpace
                    // there lacks the [NotNullWhen] annotation the compiler would otherwise use).
                    if (innerTypeObj is not string innerTypeStr || string.IsNullOrWhiteSpace(innerTypeStr))
                        throw new InvalidOperationException(
                            "ResidualLayer metadata contains InnerLayerTypeName but it is empty or not a string; " +
                            "refusing to silently rebuild it as a Dense layer.");
                    innerTypeName = innerTypeStr;

                    int[]? innerIn = TryGetIntArray(additionalParams, "InnerLayerInputShape");
                    int[]? innerOut = TryGetIntArray(additionalParams, "InnerLayerOutputShape");
                    // The preferred (type-name) metadata is present, so corrupt/missing
                    // inner shapes must be a HARD error — falling through to the legacy
                    // Dense fallback would silently rebuild a Conv/other inner as the wrong
                    // Dense architecture. The legacy fallback is only for saves that never
                    // wrote InnerLayerTypeName at all.
                    if (innerIn is not { Length: > 0 } || innerOut is not { Length: > 0 })
                        throw new InvalidOperationException(
                            $"ResidualLayer metadata names inner layer '{innerTypeName}' but its " +
                            "InnerLayerInputShape/InnerLayerOutputShape is missing or unparseable; " +
                            "refusing to silently rebuild it as a Dense layer.");
                    {
                        // Strip the "Inner__" prefix so the inner layer's own metadata
                        // (FilterSize/Stride/Padding/ScalarActivationType/…) is read by
                        // CreateLayerFromType's per-type branch verbatim.
                        var innerParams = new Dictionary<string, object>();
                        foreach (var kv in additionalParams)
                        {
                            if (kv.Key.StartsWith("Inner__", StringComparison.Ordinal))
                                innerParams[kv.Key.Substring("Inner__".Length)] = kv.Value;
                        }

                        var built = CreateLayerFromType<T>(innerTypeName, innerIn, innerOut, innerParams);
                        if (built is LayerBase<T> builtBase
                            && !builtBase.IsShapeResolved
                            && System.Array.TrueForAll(innerIn, d => d > 0))
                        {
                            try { builtBase.ResolveFromShape(innerIn); }
                            catch (Exception resolveEx)
                            {
                                System.Diagnostics.Trace.TraceWarning(
                                    $"DeserializationHelper: ResolveFromShape on reconstructed ResidualLayer inner " +
                                    $"'{innerTypeName}' with shape [{string.Join(",", innerIn)}] failed: {resolveEx.Message}");
                            }
                        }
                        innerLayer = built;
                    }
                }

                if (innerLayer is null)
                {
                    // Legacy fallback: older saves stored only a scalar Dense size.
                    int innerInputSize = TryGetInt(additionalParams, "InnerInputSize") ?? inputShape[0];
                    int innerOutputSize = TryGetInt(additionalParams, "InnerOutputSize") ?? inputShape[0];
                    object? innerActivation = TryCreateActivationInstance(additionalParams, "ScalarActivationType", scalarActivationFuncType);
                    var denseInner = new DenseLayer<T>(innerOutputSize, innerActivation as IActivationFunction<T>);
                    // Eagerly resolve so ValidateInnerLayer sees concrete matching shapes.
                    denseInner.ResolveFromShape(new[] { innerInputSize });
                    innerLayer = denseInner;
                }

                // Create ResidualLayer directly to avoid constructor ambiguity. Prefer the
                // vector-activation ctor when a vector activation was serialized; else scalar.
                instance = residualVectorActivation is IVectorActivationFunction<T> residualVectorAct
                    ? new ResidualLayer<T>(innerLayer, residualVectorAct)
                    : new ResidualLayer<T>(innerLayer, residualScalarActivation as IActivationFunction<T>);
            }
            else if (openGenericType.FullName != null && openGenericType.FullName.EndsWith(".MambaBlock`1"))
            {
                // MambaBlock(int sequenceLength, int modelDimension, int stateDimension, int expandFactor, int convKernelSize, int dtRank)
                // Mamba publishes the sequence axis as -1 because sequence length is not an
                // architectural parameter (Falcon Mamba, Zuo et al. 2024, section 3.1).
                // The constructor still requires a positive value for validation, so use a
                // harmless one-token reconstruction sentinel; no parameter shape depends on it.
                int sequenceLength = inputShape.Length > 0 && inputShape[0] > 0 ? inputShape[0] : 1;
                int modelDimension = inputShape.Length > 1 ? inputShape[1] : 256;
                int stateDimension = TryGetInt(additionalParams, "StateDimension") ?? 16;
                int convKernelSize = TryGetInt(additionalParams, "ConvKernelSize") ?? 4;

                // ExpandFactor is the ctor argument; InnerDimension is what it produces
                // (inner = model * expand). Prefer the explicit key, but derive it from the pair when
                // restoring a model saved before MambaBlock published ExpandFactor — otherwise those
                // files silently rebuild at the ctor default of 2 and reject their own parameters.
                int? metadataModelDimension = TryGetInt(additionalParams, "ModelDimension");
                int? innerDimension = TryGetInt(additionalParams, "InnerDimension");
                int? derivedExpandFactor =
                    innerDimension is > 0 && metadataModelDimension is > 0 &&
                    innerDimension.Value % metadataModelDimension.Value == 0
                        ? (int?)(innerDimension.Value / metadataModelDimension.Value)
                        : null;
                int expandFactor = TryGetInt(additionalParams, "ExpandFactor") ?? derivedExpandFactor ?? 2;

                // The saved ModelDimension is authoritative. inputShape[1] is only a positional guess and
                // is wrong whenever the block's input axis is not the model width.
                if (metadataModelDimension is > 0) modelDimension = metadataModelDimension.Value;

                // dtRank defaults to ceil(modelDimension/16) when negative, so a rebuild that ignores the
                // saved value silently changes the dt projection's width for any block that set it.
                int dtRank = TryGetInt(additionalParams, "DtRank") ?? -1;

                // Falcon Mamba's selection-input RMSNorm (0 = plain Mamba; absent in files saved before it existed).
                // Zero only when the key is absent: a present value that is null, malformed, negative or non-finite would
                // silently turn the normalization off while keeping the layout, so it is rejected.
                double selectionNormEpsilon = 0.0;
                if (additionalParams is not null && additionalParams.TryGetValue("SelectionNormEpsilon", out var selEpsObj))
                {
                    if (selEpsObj is null
                        || !double.TryParse(Convert.ToString(selEpsObj, System.Globalization.CultureInfo.InvariantCulture),
                            System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out var selEps)
                        || double.IsNaN(selEps) || double.IsInfinity(selEps) || selEps < 0.0)
                    {
                        throw new System.IO.InvalidDataException(
                            $"MambaBlock metadata 'SelectionNormEpsilon' must be a finite, non-negative number; found '{selEpsObj ?? "null"}'.");
                    }
                    selectionNormEpsilon = selEps;
                }

                // MambaBlock has a constructor with all optional params after the first:
                // (int sequenceLength, int modelDimension = 256, int stateDimension = 16, int expandFactor = 2, int convKernelSize = 4, int dtRank = -1, IActivationFunction<T>? activationFunction = null)
                // Use reflection to find the constructor and call it with named parameter matching
                var ctors = type.GetConstructors();
                var ctor = ctors.FirstOrDefault(c =>
                {
                    var p = c.GetParameters();
                    return p.Length >= 1 && p[0].ParameterType == typeof(int);
                });
                if (ctor is not null)
                {
                    var parameters = ctor.GetParameters();
                    var args = new object?[parameters.Length];
                    args[0] = sequenceLength;
                    for (int pi = 1; pi < parameters.Length; pi++)
                    {
                        if (parameters[pi].Name == "modelDimension") args[pi] = modelDimension;
                        else if (parameters[pi].Name == "stateDimension") args[pi] = stateDimension;
                        else if (parameters[pi].Name == "expandFactor") args[pi] = expandFactor;
                        else if (parameters[pi].Name == "convKernelSize") args[pi] = convKernelSize;
                        else if (parameters[pi].Name == "dtRank") args[pi] = dtRank;
                        else if (parameters[pi].Name == "selectionNormEpsilon") args[pi] = selectionNormEpsilon;
                        else if (parameters[pi].HasDefaultValue) args[pi] = parameters[pi].DefaultValue;
                        else args[pi] = null;
                    }
                    instance = ctor.Invoke(args);
                }
                else
                {
                    // Keep NotSupportedException here (rather than the
                    // MissingLayerCtorException used by other branches) so
                    // we preserve the original observable behavior: the
                    // outer catch in CreateLayerFromType only re-routes
                    // MissingLayerCtorException to the metadata matcher;
                    // NotSupportedException propagates to the caller, which
                    // is the right signal when MambaBlock's expected named-
                    // parameter ctor isn't present (a specifically-shaped
                    // layer that the generic matcher cannot reconstruct).
                    throw new NotSupportedException("Cannot find MambaBlock constructor for deserialization.");
                }
            }
            else if (openGenericType.FullName != null && openGenericType.FullName.EndsWith(".ContinuumMemorySystemLayer`1"))
            {
                // ContinuumMemorySystemLayer(int[] inputShape, int hiddenDim,
                //                            int numFrequencyLevels = 3, ...)
                // numFrequencyLevels controls the count of internal MLP blocks
                // (Hope passes 5 from inContextLearningLevels per Behrouz et al.
                // 2025 §3.2). If the saved value isn't restored, the default 3
                // is used and the deserialized layer's ParameterCount is 3/5 of
                // the saved vector — SetParameters then rejects with
                // "Parameter vector length (X) does not match total parameters (Y)"
                // and Clone fails. Read NumFrequencyLevels from additionalParams
                // (serialized by the layer alongside its weights).
                int hiddenDim = TryGetInt(additionalParams, "HiddenDim")
                    ?? (inputShape.Length > 0 ? inputShape[inputShape.Length - 1] : 256);
                int numFreqLevels = TryGetInt(additionalParams, "NumFrequencyLevels") ?? 3;
                var ctor = type.GetConstructors()
                    .Where(c => c.GetParameters().Length >= 2 &&
                           c.GetParameters()[0].ParameterType == typeof(int[]) &&
                           c.GetParameters()[1].ParameterType == typeof(int))
                    .OrderBy(c => c.GetParameters().Length)
                    .FirstOrDefault();
                if (ctor != null)
                {
                    var parameters = ctor.GetParameters();
                    var args = new object?[parameters.Length];
                    args[0] = inputShape;
                    args[1] = hiddenDim;
                    for (int pi = 2; pi < parameters.Length; pi++)
                    {
                        if (parameters[pi].Name == "numFrequencyLevels")
                            args[pi] = numFreqLevels;
                        else
                            args[pi] = parameters[pi].HasDefaultValue ? parameters[pi].DefaultValue : null;
                    }
                    instance = ctor.Invoke(args);
                }
                else
                {
                    // Keep NotSupportedException to preserve original
                    // observable behavior — see MambaBlock branch above
                    // for rationale.
                    throw new NotSupportedException("Cannot find ContinuumMemorySystemLayer constructor for deserialization.");
                }
            }
            else if (openGenericType.FullName != null && openGenericType.FullName.EndsWith(".FeedForwardLayer`1"))
            {
                // FeedForwardLayer is now lazy:
                //   FeedForwardLayer(int outputSize, IActivationFunction<T>? activationFunction = null)
                // Input feature size is resolved from input.Shape[^1] on first Forward.
                int outputSize = outputShape.Length > 0 ? outputShape[^1] : 0;
                if (outputSize <= 0)
                    throw new InvalidOperationException(
                        $"FeedForwardLayer deserialization requires positive outputSize; got {outputSize}.");

                var activationFuncType = typeof(IActivationFunction<>).MakeGenericType(typeof(T));
                object? activation = TryCreateActivationInstance(additionalParams, "ScalarActivationType", activationFuncType);

                var ctor = type.GetConstructor(new Type[] { typeof(int), activationFuncType });
                if (ctor is null)
                    throw new MissingLayerCtorException(
                        "Cannot find FeedForwardLayer constructor with (int, IActivationFunction<T>).");
                instance = ctor.Invoke(new object?[] { outputSize, activation });
            }
            else if (openGenericType.FullName != null
                && (openGenericType.FullName.EndsWith(".RWKVLayer`1")
                    || openGenericType.FullName.EndsWith(".Mamba2Block`1")))
            {
                // RWKVLayer(int sequenceLength, int modelDimension = 256, int numHeads = 8, …)
                // Mamba2Block(int sequenceLength, int modelDimension = 256, int stateDimension = 64,
                //             int numHeads = 8, int expandFactor = 2, int convKernelSize = 4,
                //             int chunkSize = 64, IActivationFunction?, IInitializationStrategy?)
                // Both take (sequenceLength, modelDimension) derived from the 2D input shape,
                // with remaining positional int parameters matched from metadata by parameter name.
                int serializedSequenceLength = inputShape.Length > 0 ? inputShape[0] : 1;
                // RWKV's recurrent weights are independent of sequence length. Its published
                // input shape therefore carries -1 on the sequence axis, while its legacy
                // constructor requires a positive validation value during reconstruction.
                // Keep Mamba2 behavior unchanged here because this issue targets RWKV only.
                int sequenceLength = openGenericType.FullName.EndsWith(".RWKVLayer`1")
                    && serializedSequenceLength <= 0
                        ? 1
                        : serializedSequenceLength;
                int modelDimension = inputShape.Length > 1 ? inputShape[1] : 256;

                var ctor = type.GetConstructors()
                    .Where(c =>
                    {
                        var p = c.GetParameters();
                        return p.Length >= 1 && p[0].ParameterType == typeof(int);
                    })
                    .OrderByDescending(c => c.GetParameters().Length)
                    .FirstOrDefault();
                if (ctor is null)
                    throw new MissingLayerCtorException(
                        $"Cannot find {layerType} constructor for deserialization.");

                var parameters = ctor.GetParameters();
                var args = new object?[parameters.Length];
                for (int pi = 0; pi < parameters.Length; pi++)
                {
                    string name = parameters[pi].Name ?? string.Empty;
                    if (name == "sequenceLength") args[pi] = sequenceLength;
                    else if (name == "modelDimension") args[pi] = modelDimension;
                    else if (parameters[pi].ParameterType == typeof(int))
                        args[pi] = TryGetInt(additionalParams, char.ToUpperInvariant(name[0]) + name.Substring(1))
                            ?? (parameters[pi].HasDefaultValue ? (int?)parameters[pi].DefaultValue : null);
                    else
                        args[pi] = parameters[pi].HasDefaultValue ? parameters[pi].DefaultValue : null;
                }
                instance = ctor.Invoke(args);
            }
            else
            {
                // Default fallback path. Prior behavior was a single
                // type.GetConstructor(new[] { typeof(int[]) }) lookup, which left ~190
                // LayerBase<T> subclasses (the vast majority of layers in this
                // codebase: every Mamba/SSM, every graph layer, every conv variant,
                // every pooling/norm variant, every modern attention layer) crashing
                // Clone() / DeepCopy() with NotSupportedException because they have
                // no (int[]) constructor and no explicit branch above. Tracked as
                // #1235.
                //
                // The new fallback implements direction (1) of #1235's three proposed
                // fixes: a reflection-driven default-ctor matcher. It iterates
                // public constructors by descending arity and invokes the FIRST
                // overload whose parameters can all be resolved from
                // (inputShape, outputShape, additionalParams, default values).
                // This is a longest-fillable-first heuristic, not a true scored
                // match — see TryConstructByMatchingMetadata's remarks for the
                // selection caveat. It handles the overwhelming majority of leaf
                // layers without per-layer maintenance.
                //
                // Layers whose construction genuinely needs a wrapped layer instance
                // (LoRA / PEFT adapters, composite blocks) still cannot be handled
                // here — their reconstruction needs the wrapped layer reference,
                // which the helper API doesn't carry. Those still throw.
                instance = TryConstructByMatchingMetadata<T>(type, inputShape, outputShape, additionalParams, layerType);
                if (instance is null)
                {
                    // Last-resort legacy behavior: try the (int[]) catch-all that
                    // existed before this fallback. Preserves working semantics for
                    // any layer that previously hit this path.
                    var ctor = type.GetConstructor(new Type[] { typeof(int[]) });
                    if (ctor is null)
                    {
                        throw new NotSupportedException(
                            $"Layer type {layerType} is not supported for deserialization (no known constructor found). " +
                            $"Public constructors: [{string.Join(" | ", type.GetConstructors().Select(c => "(" + string.Join(", ", c.GetParameters().Select(p => p.ParameterType.Name + " " + p.Name)) + ")"))}]. " +
                            $"Either add a dedicated branch in DeserializationHelper.CreateLayerFromType, ensure GetMetadata persists the constructor parameters, or give the layer a (int[] inputShape) constructor.");
                    }

                    instance = ctor.Invoke(new object[] { inputShape });
                }
            }
        }
        catch (MissingLayerCtorException ex)
        {
            // Explicit branch reported a constructor lookup miss via the
            // structured marker exception. This is the preferred signal
            // for the matcher fall-through.
            branchFailure = ex;
            instance = null;
        }
        catch (InvalidOperationException ex) when (IsMissingCtorMessage(ex.Message))
        {
            // Defensive fallback: as of #1239 all 44 in-tree throw sites
            // have been migrated to MissingLayerCtorException, so the
            // catch above handles them via the structured marker. This
            // legacy-convention catch stays in place to handle third-
            // party serialization paths or test-only layer types that
            // might still surface "Cannot find ... constructor" via a
            // plain InvalidOperationException — keeps the matcher
            // fall-through behavior stable for those edge cases.
            branchFailure = ex;
            instance = null;
        }
        if (instance is null && branchFailure is not null)
        {
            instance = TryConstructByMatchingMetadata<T>(
                type,
                inputShape ?? Array.Empty<int>(),
                outputShape ?? Array.Empty<int>(),
                additionalParams,
                layerType);
            if (instance is null)
            {
                // Re-throw the original "Cannot find" so the caller still
                // sees the diagnostic if both paths fail.
                throw branchFailure;
            }
        }
        if (instance == null)
        {
            throw new InvalidOperationException($"Failed to create instance of layer type {layerType}.");
        }

        RestoreAttentionSinkFreeGate((ILayer<T>)instance, additionalParams);

        // Resolve lazy layers from the serialized inputShape so SetParameters
        // can land trained weights. Layers whose lazy SetParameters can self-
        // resolve from the parameter vector (DenseLayer, FullyConnectedLayer,
        // FeedForwardLayer, LayerNormalizationLayer, BatchNormalizationLayer)
        // tolerate ResolveFromShape failures here since SetParameters will
        // recover; for others the layer's first Forward resolves it.
        PreResolveLazyShape((ILayer<T>)instance, inputShape);

        return (ILayer<T>)instance;
    }

    /// <summary>
    /// Resolves a still-lazy layer's shapes from the recorded input shape, before its parameters are
    /// restored.
    /// </summary>
    /// <remarks>
    /// Extracted so BOTH reconstruction paths run it. The generated-factory branch used to return
    /// early and skip this, leaving a lazy layer unresolved with a ParameterCount of 0 -- and
    /// SetParameters then rejected the saved vector outright.
    /// </remarks>
    // Set while a copy-on-write clone rebuilds a layer whose trained tensors it is about to share from the source: the
    // rebuilt layer then needs its structure resolved, not its own freshly allocated and initialized weights.
    [ThreadStatic]
    private static bool t_structureOnlyPreResolve;

    /// <summary>
    /// Creates a layer as <see cref="CreateLayerFromType{T}"/> does, but resolves a lazy layer's structure only, without
    /// allocating its trainable tensors. For copy-on-write cloning, which installs the source's shared tensors next;
    /// allocating (and initializing) a full set of weights first only to replace them cost one model's worth of fresh
    /// arrays per clone.
    /// </summary>
    internal static ILayer<T> CreateLayerStructureFromType<T>(string layerType, int[] inputShape, int[] outputShape,
        Dictionary<string, object>? additionalParams)
    {
        using var structureOnly = StructureOnlyLayers();
        return CreateLayerFromType<T>(layerType, inputShape, outputShape, additionalParams);
    }

    /// <summary>
    /// While the returned scope is open on this thread, every layer <see cref="CreateLayerFromType{T}"/> builds has its
    /// structure resolved but no trainable tensors allocated. For a copy-on-write clone, which builds a fresh model
    /// (through its architecture's layer copies) and then installs the source's shared tensors.
    /// </summary>
    internal static StructureOnlyLayerScope StructureOnlyLayers() => new(true);

    /// <summary>
    /// True while a <see cref="StructureOnlyLayers"/> scope is open on this thread: the layers being built will adopt
    /// shared tensors, so a shape-only resolution may leave their trainable tensors unallocated.
    /// </summary>
    internal static bool IsBuildingStructureOnly => t_structureOnlyPreResolve;

    // Set while a network deserializer builds a layer whose saved parameter vector it applies next (#1622).
    [ThreadStatic]
    private static bool t_parametersRestoredAfterBuild;

    // The one layer whose freshly allocated trainable values a restore is about to overwrite, or null.
    [ThreadStatic]
    private static object? t_initializationOverwrittenByRestore;

    /// <summary>
    /// While the returned scope is open on this thread, each layer <see cref="CreateLayerFromType{T}"/> builds is about to
    /// receive its saved parameter vector, so a layer that opts in may skip drawing random initial values.
    /// </summary>
    /// <param name="active">False returns a scope that changes nothing, so a caller can pass its own condition.</param>
    internal static ParametersRestoredAfterBuildScope ParametersRestoredAfterBuild(bool active) => new(active);

    /// <summary>
    /// Marks <paramref name="layer"/>, and only that layer, as one whose trainable values the caller overwrites next with a
    /// full saved parameter vector. Nested layers it builds are not marked: a composite's parameter vector need not cover
    /// a sub-layer's state, so only the layer that receives the vector itself can skip its draw.
    /// </summary>
    internal static InitializationOverwrittenByRestoreScope InitializationOverwrittenByRestore(object layer) => new(layer);

    /// <summary>True when <paramref name="layer"/> is the layer the open restore scope marked.</summary>
    internal static bool IsInitializationOverwrittenByRestore(object layer)
        => t_initializationOverwrittenByRestore is { } owner && ReferenceEquals(owner, layer);

    /// <summary>Restores the previous build-for-restore setting on dispose.</summary>
    internal readonly struct ParametersRestoredAfterBuildScope : IDisposable
    {
        private readonly bool _previous;
        private readonly bool _changed;

        internal ParametersRestoredAfterBuildScope(bool active)
        {
            _previous = t_parametersRestoredAfterBuild;
            _changed = active;
            if (active) t_parametersRestoredAfterBuild = true;
        }

        public void Dispose()
        {
            if (_changed) t_parametersRestoredAfterBuild = _previous;
        }
    }

    /// <summary>Restores the previously marked layer on dispose.</summary>
    internal readonly struct InitializationOverwrittenByRestoreScope : IDisposable
    {
        private readonly object? _previous;
        // False for default(InitializationOverwrittenByRestoreScope), whose Dispose must leave the marked layer alone.
        private readonly bool _active;

        internal InitializationOverwrittenByRestoreScope(object layer)
        {
            _previous = t_initializationOverwrittenByRestore;
            t_initializationOverwrittenByRestore = layer;
            _active = true;
        }

        public void Dispose()
        {
            if (_active) t_initializationOverwrittenByRestore = _previous;
        }
    }

    /// <summary>Restores the previous structure-only setting on dispose.</summary>
    internal readonly struct StructureOnlyLayerScope : IDisposable
    {
        private readonly bool _previous;

        internal StructureOnlyLayerScope(bool enable)
        {
            _previous = t_structureOnlyPreResolve;
            t_structureOnlyPreResolve = enable;
        }

        public void Dispose() => t_structureOnlyPreResolve = _previous;
    }

    private static void PreResolveLazyShape<T>(ILayer<T> layer, int[]? inputShape)
    {
        if (t_parametersRestoredAfterBuild && !t_structureOnlyPreResolve && t_layerBuildDepth == 1)
        {
            // The caller applies this layer's saved parameter vector next (ParametersRestoredAfterBuild), so an opted-in
            // layer resolving here need not draw random values that the restore overwrites.
            using var restored = InitializationOverwrittenByRestore(layer);
            PreResolveLazyShapeCore(layer, inputShape);
            return;
        }

        PreResolveLazyShapeCore(layer, inputShape);
    }

    private static void PreResolveLazyShapeCore<T>(ILayer<T> layer, int[]? inputShape)
    {
        if (t_structureOnlyPreResolve)
        {
            if (layer is NeuralNetworks.Layers.LayerBase<T> structural
                && !structural.IsShapeResolved
                && inputShape is { Length: > 0 }
                && System.Array.TrueForAll(inputShape, d => d > 0))
            {
                try
                {
                    structural.ResolveStructureShapesOnly(inputShape);
                }
                catch (Exception ex) when (ex is ArgumentException || ex is InvalidOperationException)
                {
                    System.Diagnostics.Trace.TraceWarning(
                        $"DeserializationHelper: structure-only resolve failed for {structural.GetType().Name} " +
                        $"with inputShape [{string.Join(", ", inputShape)}]: {ex.GetType().Name}: {ex.Message}.");
                }
            }
            return;
        }

        if (layer is NeuralNetworks.Layers.LayerBase<T> lb
            && !lb.IsShapeResolved
            && inputShape != null
            && inputShape.Length > 0
            && System.Array.TrueForAll(inputShape, d => d > 0))
        {
            try
            {
                lb.ResolveFromPublishedShape(inputShape);
            }
            catch (Exception ex) when (ex is ArgumentException || ex is InvalidOperationException)
            {
                // Layer's OnFirstForward expects a different input rank.
                // SetParameters now self-resolves from the parameter vector
                // size for the lazy-migrated layer family, so the trained
                // weights still land. Trace it for telemetry -- silent swallow
                // hid #1221 for too long.
                System.Diagnostics.Trace.TraceWarning(
                    $"DeserializationHelper: ResolveFromShape failed for {lb.GetType().Name} " +
                    $"with inputShape [{string.Join(", ", inputShape)}]: {ex.GetType().Name}: {ex.Message}. " +
                    "Layer will resolve via SetParameters or first Forward.");
            }
        }

        // A RESOLVED PARENT CAN STILL HOLD UNRESOLVED CHILDREN, and the block above asks only about
        // the parent. A composite that takes its width as a constructor argument reports
        // IsShapeResolved = true the moment it is rebuilt, so it skipped pre-resolve entirely while
        // the lazy sub-layer it registered stayed a placeholder: CifAlignmentLayer came back holding
        // an _alphaPredictor with no weights, answered ParameterCount 0 instead of 66, and
        // SetParameters dropped all 66 trained values without a word. The parent's own shape is not
        // evidence about its children.
        //
        // EnsureParametersMaterialized already recurses through GetSubLayers and is idempotent, so
        // this drives the mechanism that was always there rather than adding a second one.
        if (layer is NeuralNetworks.Layers.LayerBase<T> composite)
        {
            try
            {
                composite.MaterializeParameters();
            }
            catch (Exception ex) when (ex is ArgumentException || ex is InvalidOperationException)
            {
                // Same contract as above: a child that cannot be sized from the parent's width still
                // has SetParameters' self-resolve ahead of it. Traced, never swallowed.
                System.Diagnostics.Trace.TraceWarning(
                    $"DeserializationHelper: MaterializeParameters failed for {composite.GetType().Name}: " +
                    $"{ex.GetType().Name}: {ex.Message}. Sub-layers will resolve via SetParameters or first Forward.");
            }
        }
    }

    private static object CreateDenseLayer<T>(Type type, int[] inputShape, int[] outputShape, Dictionary<string, object>? additionalParams)
    {
        // DenseLayer is now lazy-only:
        //   DenseLayer(int outputSize, IActivationFunction<T>? activationFunction = null,
        //              IInitializationStrategy<T>? initializationStrategy = null)
        // After construction we MUST call ResolveFromShape so SetParameters can load
        // saved weights without hitting the -1 sentinel guard.
        var activationFuncType = typeof(IActivationFunction<>).MakeGenericType(typeof(T));
        var initStrategyType = typeof(AiDotNet.Initialization.IInitializationStrategy<>).MakeGenericType(typeof(T));
        var ctor = type.GetConstructor(new Type[] { typeof(int), activationFuncType, initStrategyType });
        if (ctor is null)
        {
            throw new MissingLayerCtorException("Cannot find DenseLayer constructor with (int, IActivationFunction<T>, IInitializationStrategy<T>).");
        }

        object? activation = TryCreateActivationInstance(additionalParams, "ScalarActivationType", activationFuncType);
        object instance = ctor.Invoke(new object?[] { outputShape[0], activation, null });

        // Resolve lazy shape so SetParameters can populate weights/biases on the deserialized layer.
        if (instance is NeuralNetworks.Layers.LayerBase<T> layerBase && !layerBase.IsShapeResolved && inputShape.Length > 0 && inputShape[0] > 0)
        {
            layerBase.ResolveFromShape(new[] { inputShape[0] });
        }
        return instance;
    }

    private static object CreateMultiHeadAttentionLayer<T>(Type type, int[] inputShape, Dictionary<string, object>? additionalParams)
    {
        // MultiHeadAttentionLayer is now lazy:
        //   MultiHeadAttentionLayer(int headCount, int headDimension,
        //                           IActivationFunction<T>? activationFunction = null,
        //                           IInitializationStrategy<T>? initializationStrategy = null)
        // Sequence length is inferred per-forward; embeddingDimension = headCount * headDimension.
        // Q/K/V/O projection weights are allocated lazily on first Forward.
        //
        // The optional initializationStrategy parameter MUST be included in
        // the reflection signature even though it has a default — Type.GetConstructor
        // matches by exact parameter list, not by "first N + defaults".
        if (inputShape.Length < 2)
        {
            throw new InvalidOperationException("MultiHeadAttentionLayer requires input shape [sequenceLength, embeddingDimension].");
        }

        // Prefer the serialized EmbeddingDimension (headCount × headDimension, fixed at construction)
        // over inputShape[1]: a lazy MHA serialized before its first Forward reports a placeholder
        // input shape ([seq, 1]), which would otherwise make embDim=1 and fail the divisibility guard.
        int embDim = TryGetInt(additionalParams, "EmbeddingDimension") ?? inputShape[1];
        int headCount = TryGetInt(additionalParams, "HeadCount") ?? ResolveDefaultHeadCount(embDim);
        int headDimension = TryGetInt(additionalParams, "HeadDimension") ?? (embDim / headCount);
        if (headDimension * headCount != embDim)
        {
            throw new InvalidOperationException(
                $"MultiHeadAttentionLayer deserialization: embeddingDimension {embDim} is not divisible by headCount {headCount}.");
        }

        var activationFuncType = typeof(IActivationFunction<>).MakeGenericType(typeof(T));
        var initStrategyType = typeof(IInitializationStrategy<>).MakeGenericType(typeof(T));
        var ctor = type.GetConstructor(new Type[] { typeof(int), typeof(int), activationFuncType, initStrategyType });
        if (ctor is null)
        {
            throw new MissingLayerCtorException("Cannot find MultiHeadAttentionLayer constructor with (int, int, IActivationFunction<T>, IInitializationStrategy<T>).");
        }

        object? activation = TryCreateActivationInstance(additionalParams, "ScalarActivationType", activationFuncType);
        var attention = (MultiHeadAttentionLayer<T>)ctor.Invoke(
            new object?[] { headCount, headDimension, activation, null });
        RestoreMultiHeadAttentionConfiguration(attention, additionalParams);

        return attention;
    }

    /// <summary>
    /// Reconstructs a <see cref="ConformerBlockLayer{T}"/> from the metadata persisted by
    /// <c>ConformerBlockLayer.GetMetadata</c> (ModelDim/NumHeads/FfnExpansionFactor/ConvKernelSize
    /// plus the rotary settings). Sub-layer weights travel in the flat parameter vector, so only the
    /// structural configuration is needed here.
    /// </summary>
    private static object CreateConformerBlockLayer<T>(int[] inputShape, Dictionary<string, object>? additionalParams)
    {
        int modelDim = TryGetInt(additionalParams, "ModelDim")
            ?? (inputShape.Length > 0 ? inputShape[^1] : 0);
        if (modelDim <= 0)
        {
            throw new InvalidOperationException(
                "ConformerBlockLayer deserialization requires a positive ModelDim (from metadata or input shape).");
        }

        int numHeads = TryGetInt(additionalParams, "NumHeads") ?? ResolveDefaultHeadCount(modelDim);
        if (numHeads <= 0 || modelDim % numHeads != 0)
        {
            throw new InvalidOperationException(
                $"ConformerBlockLayer deserialization: ModelDim {modelDim} is not divisible by NumHeads {numHeads}.");
        }

        int ffnExpansionFactor = TryGetInt(additionalParams, "FfnExpansionFactor") ?? 4;
        int convKernelSize = TryGetInt(additionalParams, "ConvKernelSize") ?? 5;
        int attentionGroupSize = TryGetInt(additionalParams, "AttentionGroupSize") ?? 1;
        double ropeTheta = TryGetDouble(additionalParams, "RopeTheta") ?? 10000.0;
        int maxSeq = TryGetInt(additionalParams, "PositionalMaxSequenceLength") ?? 2048;
        int attentionChunkSize = TryGetInt(additionalParams, "AttentionChunkSize") ?? 0;
        bool causal = TryGetBool(additionalParams, "Causal") ?? false;
        int attentionLeftChunks = TryGetInt(additionalParams, "AttentionLeftChunks") ?? 0;
        bool causalConvolution = TryGetBool(additionalParams, "CausalConvolution") ?? false;
        int feedForwardUnits = TryGetInt(additionalParams, "FeedForwardUnits") ?? 0;

        return new ConformerBlockLayer<T>(
            modelDim, numHeads, ffnExpansionFactor, convKernelSize, ropeTheta, maxSeq, attentionGroupSize, attentionChunkSize, causal,
            attentionLeftChunks, causalConvolution, feedForwardUnits);
    }

    /// <summary>Reconstructs a paper-faithful Vocos generator from serialized layer metadata.</summary>
    private static object CreateVocosGeneratorLayer<T>(Dictionary<string, object>? additionalParams)
    {
        // STRUCTURAL VALUES ARE REQUIRED, not defaulted. Every one of these fixes the layer's
        // parameter count, so substituting a literal when the key is absent rebuilds a
        // differently-sized layer: SetParameters then either fails much later with an opaque count
        // mismatch, or loads the saved weights into wrong-shaped buffers and produces a model that
        // runs and is wrong. CreateSTCConnectorLayer sets the standard this follows.
        int numMels = RequireInt(additionalParams, "NumMels", nameof(VocosGeneratorLayer<T>));
        int hiddenDim = RequireInt(additionalParams, "HiddenDim", nameof(VocosGeneratorLayer<T>));
        int numBackboneBlocks = RequireInt(additionalParams, "NumBackboneBlocks", nameof(VocosGeneratorLayer<T>));
        int intermediateDim = RequireInt(additionalParams, "IntermediateDim", nameof(VocosGeneratorLayer<T>));
        int nFft = RequireInt(additionalParams, "NFft", nameof(VocosGeneratorLayer<T>));
        int hopLength = RequireInt(additionalParams, "HopLength", nameof(VocosGeneratorLayer<T>));

        return new VocosGeneratorLayer<T>(
            numMels,
            hiddenDim,
            numBackboneBlocks,
            intermediateDim,
            nFft,
            hopLength);
    }

    /// <summary>Reconstructs the complete native ViT-CoMer graph from serialized metadata.</summary>
    private static object CreateViTCoMerSegmentationLayer<T>(Dictionary<string, object>? additionalParams)
    {
        string layerName = nameof(ViTCoMerSegmentationLayer<T>);

        // THROWS on an unparseable element rather than falling back. Returning the default list for
        // a malformed entry silently rebuilds a different network: the channel widths and stage
        // depths determine every weight shape downstream.
        int[] ParseRequiredList(string key)
        {
            string? value = TryGetString(additionalParams, key);
            if (string.IsNullOrWhiteSpace(value))
            {
                throw new InvalidOperationException(
                    $"{layerName} deserialization requires '{key}' metadata; it determines the "
                    + "layer's weight shapes and cannot be defaulted.");
            }

            // net471's nullable-flow analysis does not learn the non-null state from
            // string.IsNullOrWhiteSpace, even though the guard above has returned.
            var parts = (value ?? throw new InvalidOperationException("value is null where it is required.")).Split(new[] { ',' }, StringSplitOptions.RemoveEmptyEntries)
                .Select(part => part.Trim())
                .ToArray();
            var result = new int[parts.Length];
            for (int i = 0; i < parts.Length; i++)
            {
                if (!int.TryParse(parts[i], System.Globalization.NumberStyles.Integer,
                    System.Globalization.CultureInfo.InvariantCulture, out result[i]))
                {
                    throw new InvalidOperationException(
                        $"{layerName} deserialization could not parse element {i} of '{key}' "
                        + $"('{parts[i]}') as an integer.");
                }
            }

            return result;
        }

        return new ViTCoMerSegmentationLayer<T>(
            TryGetInt(additionalParams, "InputChannels") ?? 3,
            TryGetInt(additionalParams, "InputHeight") ?? 512,
            TryGetInt(additionalParams, "InputWidth") ?? 512,
            RequireInt(additionalParams, "EmbedDim", layerName),
            ParseRequiredList("CnnChannels"),
            ParseRequiredList("Depths"),
            RequireInt(additionalParams, "DecoderDim", layerName),
            RequireInt(additionalParams, "NumClasses", layerName),
            // DropRate is a true behavioural default: it changes nothing about tensor shapes.
            TryGetDouble(additionalParams, "DropRate") ?? 0.1);
    }

    /// <summary>Reconstructs the complete native VideoGigaGAN generator from layer metadata.</summary>
    private static object CreateVideoGigaGANGeneratorLayer<T>(Dictionary<string, object>? additionalParams)
    {
        string layerName = nameof(VideoGigaGANGeneratorLayer<T>);

        return new VideoGigaGANGeneratorLayer<T>(
            TryGetInt(additionalParams, "InputChannels") ?? 3,
            TryGetInt(additionalParams, "InputHeight") ?? 64,
            TryGetInt(additionalParams, "InputWidth") ?? 64,
            RequireInt(additionalParams, "NumFeatures", layerName),
            RequireInt(additionalParams, "NumResBlocks", layerName),
            RequireInt(additionalParams, "NumStyleLayers", layerName),
            RequireInt(additionalParams, "ScaleFactor", layerName),
            RequireInt(additionalParams, "FlowPyramidLevels", layerName),
            // HFShuttleWeight is a true behavioural default: it changes nothing about tensor shapes.
            TryGetDouble(additionalParams, "HFShuttleWeight") ?? 0.5);
    }

    /// <summary>
    /// Reads an optional integer: <c>null</c> when the key is absent, the value when it parses, and an
    /// exception when it is present but malformed (a corrupt payload must not fall back to a default).
    /// </summary>
    private static int? OptionalInt(Dictionary<string, object>? additionalParams, string key, string layerName)
    {
        if (additionalParams is null || !additionalParams.TryGetValue(key, out var raw) || raw is null)
            return null;
        return TryGetInt(additionalParams, key)
            ?? throw new InvalidOperationException(
                $"{layerName} deserialization found malformed '{key}' metadata ('{raw}'); expected an integer.");
    }

    /// <summary>
    /// Reads a metadata value that fixes a layer's parameter count, failing when it is absent.
    /// </summary>
    /// <remarks>
    /// The distinction that matters: a BEHAVIOURAL default such as a dropout rate can be substituted
    /// safely, because the rebuilt layer still has the same weight shapes. A STRUCTURAL value cannot
    /// -- defaulting it produces a layer of a different size, and the failure then arrives later as
    /// an opaque parameter-count mismatch, or not at all if the counts happen to line up.
    /// </remarks>
    private static int RequireInt(Dictionary<string, object>? additionalParams, string key, string layerName)
        => TryGetInt(additionalParams, key)
            ?? throw new InvalidOperationException(
                $"{layerName} deserialization requires '{key}' metadata; it determines the layer's "
                + "parameter count and cannot be defaulted.");
    /// <summary>
    /// Reconstructs an <see cref="STCConnectorLayer{T}"/> from the metadata persisted by
    /// <c>STCConnectorLayer.GetMetadata</c>. All RegStage, Conv3D, and MLP weights travel in the
    /// flat parameter vector; the metadata reconstructs the complete connector structure first.
    /// </summary>
    private static object CreateSTCConnectorLayer<T>(Dictionary<string, object>? additionalParams)
    {
        int visionDim = TryGetInt(additionalParams, "VisionDim")
            ?? TryGetInt(additionalParams, "Dim")
            ?? 0;
        int decoderDim = TryGetInt(additionalParams, "DecoderDim") ?? visionDim;
        int patchesHeight = TryGetInt(additionalParams, "PatchesHeight") ?? 0;
        int patchesWidth = TryGetInt(additionalParams, "PatchesWidth") ?? 0;
        if (visionDim <= 0 || decoderDim <= 0 || patchesHeight <= 0 || patchesWidth <= 0)
        {
            throw new InvalidOperationException(
                "STCConnectorLayer deserialization requires positive VisionDim/Dim, DecoderDim, PatchesHeight, and PatchesWidth metadata.");
        }

        int kernelSize = TryGetInt(additionalParams, "KernelSize") ?? 2;
        int stride = TryGetInt(additionalParams, "Stride") ?? 2;
        int padding = TryGetInt(additionalParams, "Padding") ?? 1;
        int stageDepth = TryGetInt(additionalParams, "StageDepth") ?? 4;
        int mlpDepth = TryGetInt(additionalParams, "MlpDepth") ?? 2;

        return new STCConnectorLayer<T>(
            visionDim,
            decoderDim,
            patchesHeight,
            patchesWidth,
            kernelSize,
            stride,
            padding,
            stageDepth,
            mlpDepth);
    }

    private static object CreateCrossAttentionLayer<T>(Type type, int[] inputShape, Dictionary<string, object>? additionalParams)
    {
        // CrossAttentionLayer(int queryDim, int contextDim, int headCount, int sequenceLength = 64).
        // Its declared input shape is [sequenceLength, queryDim] — the SEQUENCE axis is FIRST, so
        // queryDim is the LAST axis (NOT inputShape[0], which is the sequence length). contextDim and
        // headCount are not encoded in the shape, so they come from the metadata written by
        // CrossAttentionLayer.GetMetadata (ContextDim / HeadCount); fall back to queryDim / a
        // shape-derived head count for any layer serialized before that metadata existed.
        if (inputShape.Length < 2)
        {
            throw new InvalidOperationException("CrossAttentionLayer requires input shape [sequenceLength, queryDim].");
        }

        int queryDim = inputShape[^1];
        int sequenceLength = inputShape[0];
        int contextDim = TryGetInt(additionalParams, "ContextDim") ?? queryDim;
        int headCount = TryGetInt(additionalParams, "HeadCount") ?? ResolveDefaultHeadCount(queryDim);
        bool zeroOutputProjection = TryGetBool(additionalParams, "ZeroOutputProjection") ?? false;
        if (headCount <= 0 || queryDim % headCount != 0)
        {
            throw new InvalidOperationException(
                $"CrossAttentionLayer deserialization: queryDim {queryDim} is not divisible by headCount {headCount}.");
        }

        var ctor = type.GetConstructor(new Type[]
        {
            typeof(int), typeof(int), typeof(int), typeof(int), typeof(bool)
        });
        if (ctor is null)
        {
            throw new MissingLayerCtorException(
                "Cannot find CrossAttentionLayer constructor with (int, int, int, int, bool).");
        }

        return ctor.Invoke(new object?[]
        {
            queryDim, contextDim, headCount, sequenceLength, zeroOutputProjection
        });
    }

    private static object CreateFlashAttentionLayer<T>(Type type, int[] inputShape, Dictionary<string, object>? additionalParams)
    {
        // FlashAttentionLayer(int sequenceLength, int embeddingDimension, int headCount, FlashAttentionConfig config, IActivationFunction<T>? activationFunction = null)
        if (inputShape.Length < 2)
        {
            throw new InvalidOperationException("FlashAttentionLayer requires input shape [sequenceLength, embeddingDimension].");
        }

        int seqLen = inputShape[0];
        int embDim = inputShape[1];
        int headCount = TryGetInt(additionalParams, "HeadCount") ?? ResolveDefaultHeadCount(embDim);
        bool useCausal = TryGetBool(additionalParams, "UseCausalMask") ?? false;

        var flashConfig = AiDotNet.NeuralNetworks.Attention.FlashAttentionConfig.Default;
        flashConfig.UseCausalMask = useCausal;

        var activationFuncType = typeof(IActivationFunction<>).MakeGenericType(typeof(T));
        var ctor = type.GetConstructor(new Type[] { typeof(int), typeof(int), typeof(int), typeof(AiDotNet.NeuralNetworks.Attention.FlashAttentionConfig), activationFuncType });
        if (ctor is null)
        {
            throw new MissingLayerCtorException("Cannot find FlashAttentionLayer constructor with expected signature.");
        }

        object? activation = TryCreateActivationInstance(additionalParams, "ScalarActivationType", activationFuncType);
        return ctor.Invoke(new object?[] { seqLen, embDim, headCount, flashConfig, activation });
    }

    private static object CreateCachedMultiHeadAttention<T>(Type type, int[] inputShape, Dictionary<string, object>? additionalParams)
    {
        // CachedMultiHeadAttention(int sequenceLength, int embeddingDimension, int headCount, bool useFlashAttention, int layerIndex, bool useCausalMask, IActivationFunction<T>? activationFunction = null)
        if (inputShape.Length < 2)
        {
            throw new InvalidOperationException("CachedMultiHeadAttention requires input shape [sequenceLength, embeddingDimension].");
        }

        int seqLen = inputShape[0];
        int embDim = inputShape[1];
        int headCount = TryGetInt(additionalParams, "HeadCount") ?? ResolveDefaultHeadCount(embDim);
        bool useFlash = TryGetBool(additionalParams, "UseFlashAttention") ?? true;
        bool useCausal = TryGetBool(additionalParams, "UseCausalMask") ?? true;

        var activationFuncType = typeof(IActivationFunction<>).MakeGenericType(typeof(T));
        var ctor = type.GetConstructor(new Type[] { typeof(int), typeof(int), typeof(int), typeof(bool), typeof(int), typeof(bool), activationFuncType });
        if (ctor is null)
        {
            throw new MissingLayerCtorException("Cannot find CachedMultiHeadAttention constructor with expected signature.");
        }

        object? activation = TryCreateActivationInstance(additionalParams, "ScalarActivationType", activationFuncType);
        return ctor.Invoke(new object?[] { seqLen, embDim, headCount, useFlash, 0, useCausal, activation });
    }

    private static object CreatePagedCachedMultiHeadAttention<T>(Type type, int[] inputShape, Dictionary<string, object>? additionalParams)
    {
        // PagedCachedMultiHeadAttention(int sequenceLength, int embeddingDimension, int headCount, bool useCausalMask, IActivationFunction<T>? activationFunction = null)
        if (inputShape.Length < 2)
        {
            throw new InvalidOperationException("PagedCachedMultiHeadAttention requires input shape [sequenceLength, embeddingDimension].");
        }

        int seqLen = inputShape[0];
        int embDim = inputShape[1];
        int headCount = TryGetInt(additionalParams, "HeadCount") ?? ResolveDefaultHeadCount(embDim);
        bool useCausal = TryGetBool(additionalParams, "UseCausalMask") ?? true;

        var activationFuncType = typeof(IActivationFunction<>).MakeGenericType(typeof(T));
        var ctor = type.GetConstructor(new Type[] { typeof(int), typeof(int), typeof(int), typeof(bool), activationFuncType });
        if (ctor is null)
        {
            throw new MissingLayerCtorException("Cannot find PagedCachedMultiHeadAttention constructor with expected signature.");
        }

        object? activation = TryCreateActivationInstance(additionalParams, "ScalarActivationType", activationFuncType);
        return ctor.Invoke(new object?[] { seqLen, embDim, headCount, useCausal, activation });
    }

    private static object CreateMultiLoRAAdapter<T>(Type type, int[] inputShape, int[] outputShape, Dictionary<string, object>? additionalParams)
    {
        // MultiLoRAAdapter(ILayer<T> baseLayer, string defaultTaskName, int defaultRank, double alpha, bool freezeBaseLayer)
        bool freezeBaseLayer = TryGetBool(additionalParams, "FreezeBaseLayer") ?? true;

        string? encodedBaseLayerId = additionalParams?.TryGetValue("BaseLayerTypeId", out var baseType) == true ? baseType as string : null;
        string baseLayerIdentifier = !string.IsNullOrWhiteSpace(encodedBaseLayerId)
            ? Uri.UnescapeDataString(encodedBaseLayerId)
            : "DenseLayer`1";

        var baseLayer = CreateLayerFromType<T>(baseLayerIdentifier, inputShape, outputShape, null);

        static string[] ParseList(string? raw)
        {
            if (string.IsNullOrWhiteSpace(raw) || raw is null) return Array.Empty<string>();
            return raw.Split(new[] { '|' }, StringSplitOptions.RemoveEmptyEntries);
        }

        static int[] ParseIntList(string? raw)
        {
            var parts = ParseList(raw);
            var result = new int[parts.Length];
            for (int i = 0; i < parts.Length; i++)
            {
                result[i] = int.TryParse(parts[i], System.Globalization.NumberStyles.Integer, System.Globalization.CultureInfo.InvariantCulture, out var v) ? v : 1;
            }
            return result;
        }

        static double[] ParseDoubleList(string? raw)
        {
            var parts = ParseList(raw);
            var result = new double[parts.Length];
            for (int i = 0; i < parts.Length; i++)
            {
                result[i] = double.TryParse(parts[i], System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out var v) ? v : -1;
            }
            return result;
        }

        string? tasksRaw = additionalParams?.TryGetValue("Tasks", out var tasksObj) == true ? tasksObj as string : null;
        var encodedTasks = ParseList(tasksRaw);
        if (encodedTasks.Length == 0)
        {
            encodedTasks = new string[] { "default" };
        }

        var tasks = encodedTasks.Select(Uri.UnescapeDataString).ToArray();
        var ranks = ParseIntList(additionalParams?.TryGetValue("TaskRanks", out var ranksObj) == true ? ranksObj as string : null);
        var alphas = ParseDoubleList(additionalParams?.TryGetValue("TaskAlphas", out var alphasObj) == true ? alphasObj as string : null);

        int defaultRank = ranks.Length > 0 ? ranks[0] : 1;
        double defaultAlpha = alphas.Length > 0 ? alphas[0] : -1;

        var iLayerType = typeof(ILayer<>).MakeGenericType(typeof(T));
        var ctor = type.GetConstructor(new Type[] { iLayerType, typeof(string), typeof(int), typeof(double), typeof(bool) });
        if (ctor is null)
        {
            throw new MissingLayerCtorException("Cannot find MultiLoRAAdapter constructor with expected signature.");
        }

        var instance = ctor.Invoke(new object[] { baseLayer, tasks[0], defaultRank, defaultAlpha, freezeBaseLayer });
        var multi = (AiDotNet.LoRA.Adapters.MultiLoRAAdapter<T>)instance;

        for (int taskIndex = 1; taskIndex < tasks.Length; taskIndex++)
        {
            int rank = taskIndex < ranks.Length ? ranks[taskIndex] : defaultRank;
            double alpha = taskIndex < alphas.Length ? alphas[taskIndex] : -1;
            multi.AddTask(tasks[taskIndex], rank, alpha);
        }

        if (additionalParams?.TryGetValue("CurrentTask", out var currentTaskObj) == true &&
            currentTaskObj is string currentTaskEncoded)
        {
            string currentTask = Uri.UnescapeDataString(currentTaskEncoded);
            if (!string.IsNullOrWhiteSpace(currentTask))
            {
                multi.SetCurrentTask(currentTask);
            }
        }

        return instance;
    }

    private static object CreateActivationLayer<T>(Type type, int[] inputShape, Dictionary<string, object>? additionalParams)
    {
        // ActivationLayer(int[] inputShape, IActivationFunction<T> activationFunction)
        var scalarActivationType = typeof(IActivationFunction<>).MakeGenericType(typeof(T));
        var vectorActivationType = typeof(IVectorActivationFunction<>).MakeGenericType(typeof(T));

        object? vectorActivation = TryCreateActivationInstance(additionalParams, "VectorActivationType", vectorActivationType);
        object? scalarActivation = TryCreateActivationInstance(additionalParams, "ScalarActivationType", scalarActivationType);

        object? activationFunction = vectorActivation ?? scalarActivation;

        if (activationFunction == null)
        {
            // Back-compat fallback: use enum if available, otherwise default ReLU.
            ActivationFunction activationFunctionEnum = additionalParams?.TryGetValue("ActivationFunction", out var af) == true
                ? (ActivationFunction)af : ActivationFunction.ReLU;

            var factoryType = typeof(ActivationFunctionFactory<>).MakeGenericType(typeof(T));
            var createMethod = factoryType.GetMethod("CreateActivationFunction", BindingFlags.Public | BindingFlags.Static);
            if (createMethod is null)
            {
                throw new MissingLayerCtorException("Cannot find ActivationFunctionFactory.CreateActivationFunction method.");
            }

            activationFunction = createMethod.Invoke(null, new object[] { activationFunctionEnum });
        }

        if (activationFunction == null)
        {
            throw new InvalidOperationException("Failed to create activation function for ActivationLayer.");
        }

        if (vectorActivationType.IsInstanceOfType(activationFunction))
        {
            var ctor = type.GetConstructor(new Type[] { vectorActivationType });
            if (ctor is null)
            {
                throw new MissingLayerCtorException("Cannot find ActivationLayer constructor with (IVectorActivationFunction<T>).");
            }
            return ctor.Invoke(new object[] { activationFunction });
        }

        var scalarCtor = type.GetConstructor(new Type[] { scalarActivationType });
        if (scalarCtor is null)
        {
            throw new MissingLayerCtorException("Cannot find ActivationLayer constructor with (IActivationFunction<T>).");
        }
        return scalarCtor.Invoke(new object[] { activationFunction });
    }

    /// <summary>
    /// Creates a GRU layer during deserialization.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> GRU (Gated Recurrent Unit) layers process sequences of data
    /// and maintain memory of previous inputs. This method recreates a GRU layer with the
    /// correct input size and hidden size from the serialized shape data.</para>
    /// </remarks>
    private static object CreateGRULayer<T>(Type type, int[] inputShape, int[] outputShape, Dictionary<string, object>? additionalParams)
    {
        // GRULayer(int hiddenSize, bool returnSequences = false, IActivationFunction<T>? activation = null, IActivationFunction<T>? recurrentActivation = null)
        // inputSize is now resolved lazily on first forward (lazy-shape contract from #1220).
        int hiddenSize = TryGetInt(additionalParams, "HiddenSize")
            ?? (outputShape.Length >= 2 ? outputShape[^1] : outputShape[0]);
        // ReturnSequences serialization contract: when missing from
        // additionalParams, infer from the persisted output shape rather
        // than hard-coding `true` (which contradicts the GRULayer ctor
        // default of `false` and silently changes output rank for any
        // checkpoint that doesn't pin the value). If the persisted output
        // has the same rank as the input, the layer was emitting full
        // [batch, time, hidden] sequences; otherwise it was returning the
        // last hidden state only.
        bool returnSequences = TryGetBool(additionalParams, "ReturnSequences")
            ?? (outputShape.Length == inputShape.Length);

        var activationFuncType = typeof(IActivationFunction<>).MakeGenericType(typeof(T));
        var activation = TryCreateActivationInstance(additionalParams, "ScalarActivationType", activationFuncType)
            as IActivationFunction<T>;
        var recurrentActivation = TryCreateActivationInstance(additionalParams, "RecurrentActivationType", activationFuncType)
            as IActivationFunction<T>;

        // Construct directly (this method is generic in T) rather than via a reflection ctor-type
        // match. The GRULayer ctor gained a trailing optional `stateful` parameter, so the old
        // GetConstructor(int, bool, IActivationFunction, IActivationFunction) lookup no longer matched
        // (GetConstructor ignores optional params), threw MissingLayerCtorException, and fell through to
        // the metadata-matching fallback — which built the GRU WITHOUT a ctor, leaving the readonly
        // _activation/_recurrentActivation fields null. A cloned GRU then ran its gates/candidate through
        // the wrong (identity) activation and diverged from the source despite byte-identical weights.
        // Passing null activations lets the ctor restore its Tanh (candidate) / Sigmoid (gate) defaults,
        // which match the model's default GRU construction.
        // A layer saved before ResetAfter existed applied the reset gate before the recurrent product.
        bool resetAfter = ReadBooleanOption(additionalParams, "ResetAfter", false);
        return new GRULayer<T>(hiddenSize, returnSequences, activation, recurrentActivation, stateful: false,
            resetAfter: resetAfter);
    }

    /// <summary>
    /// Creates an LSTM layer during deserialization.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> LSTM (Long Short-Term Memory) layers are a type of recurrent
    /// neural network that can learn long-term dependencies. This method recreates an LSTM layer
    /// with the correct input size, hidden size, and input shape from serialized data.</para>
    /// </remarks>
    private static object CreateLSTMLayer<T>(Type type, int[] inputShape, int[] outputShape, Dictionary<string, object>? additionalParams)
    {
        // LSTMLayer(int hiddenSize, IActivationFunction<T>? activation = null, IActivationFunction<T>? recurrentActivation = null)
        // Lazy layer — _inputSize is resolved from input shape on first forward.
        int hiddenSize = outputShape.Length >= 2 ? outputShape[^1] : outputShape[0];

        var activationFuncType = typeof(IActivationFunction<>).MakeGenericType(typeof(T));
        var ctor = type.GetConstructor(new Type[] { typeof(int), activationFuncType, activationFuncType });
        if (ctor is null)
        {
            throw new MissingLayerCtorException("Cannot find LSTMLayer constructor with (int, IActivationFunction<T>, IActivationFunction<T>).");
        }

        object? activation = TryCreateActivationInstance(additionalParams, "ScalarActivationType", activationFuncType);
        return ctor.Invoke(new object?[] { hiddenSize, activation, null });
    }

    private static bool TryParseLayerTypeIdentifier(
        string identifier,
        out string typeName,
        out Dictionary<string, object> parameters)
    {
        typeName = identifier;
        parameters = new Dictionary<string, object>(StringComparer.Ordinal);

        int sep = identifier.IndexOf(';');
        if (sep < 0)
        {
            return false;
        }

        typeName = identifier.Substring(0, sep);
        var parts = identifier.Substring(sep + 1).Split(new[] { ';' }, StringSplitOptions.RemoveEmptyEntries);
        foreach (var part in parts)
        {
            int eq = part.IndexOf('=');
            if (eq <= 0 || eq == part.Length - 1)
            {
                continue;
            }

            string key = part.Substring(0, eq);
            string value = part.Substring(eq + 1);

            if (int.TryParse(value, System.Globalization.NumberStyles.Integer, System.Globalization.CultureInfo.InvariantCulture, out int i))
            {
                parameters[key] = i;
            }
            else if (long.TryParse(value, System.Globalization.NumberStyles.Integer, System.Globalization.CultureInfo.InvariantCulture, out long l))
            {
                parameters[key] = l;
            }
            else if (double.TryParse(value, System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out double d))
            {
                parameters[key] = d;
            }
            else if (bool.TryParse(value, out bool b))
            {
                parameters[key] = b;
            }
            else
            {
                parameters[key] = value;
            }
        }

        return true;
    }

    private static Dictionary<string, object> MergeParams(
        Dictionary<string, object>? original,
        Dictionary<string, object> parsed)
    {
        if (original == null || original.Count == 0)
        {
            return parsed;
        }

        foreach (var kvp in parsed)
        {
            original[kvp.Key] = kvp.Value;
        }

        return original;
    }

    /// <summary>
    /// Tries to restore an activation function from serialized metadata.
    /// </summary>
    private static object? TryRestoreActivation<T>(Dictionary<string, object>? additionalParams)
    {
        return TryCreateActivationInstance(
            additionalParams,
            "ScalarActivationType",
            typeof(IActivationFunction<>).MakeGenericType(typeof(T)));
    }

    private static object? TryRestoreVectorActivation<T>(Dictionary<string, object>? additionalParams)
    {
        return TryCreateActivationInstance(
            additionalParams,
            "VectorActivationType",
            typeof(IVectorActivationFunction<>).MakeGenericType(typeof(T)));
    }

    private static void RestoreEmbeddingConfiguration<T>(
        EmbeddingLayer<T> embedding,
        Dictionary<string, object>? additionalParams)
    {
        if (additionalParams != null && additionalParams.TryGetValue("ScaleBySqrtDimension", out var scaleObj))
        {
            var scaleStr = scaleObj?.ToString();
            if (!bool.TryParse(scaleStr, out var scaleVal))
                throw new InvalidOperationException(
                    $"EmbeddingLayer metadata 'ScaleBySqrtDimension' has an unparseable value " +
                    $"'{scaleStr}'. Expected 'true' or 'false'.");
            embedding.ScaleBySqrtDimension = scaleVal;
        }
    }

    /// <summary>
    /// Restores the attention-sink-free output gate flag, which attention layers take after construction and which
    /// (for most of them) adds a weight. Runs before the parameters are poured in so the layout matches the payload;
    /// payloads written before the flag existed carry no key and keep it off.
    /// </summary>
    private static void RestoreAttentionSinkFreeGate<T>(ILayer<T> layer, Dictionary<string, object>? additionalParams)
    {
        // ReadBooleanOption rejects a malformed value ("tru") instead of silently leaving the gate off; an absent key
        // (legacy payload) still keeps it off.
        if (layer is NeuralNetworks.Attention.IAttentionSinkFreeGatedLayer gated
            && ReadBooleanOption(additionalParams, NeuralNetworks.Attention.AttentionSinkFreeOutputGate.MetadataKey, legacyDefault: false))
        {
            gated.UseAttentionSinkFreeSigmoidGate = true;
        }
    }

    /// <summary>
    /// Restores Gemma-2's <c>query_pre_attn_scalar</c>, which the layer takes after construction. Payloads written
    /// before it was persisted (or with 0) keep the head-dimension scale.
    /// </summary>
    private static void RestoreQueryPreAttentionScalar<T>(
        NeuralNetworks.Layers.GroupedQueryAttentionLayer<T> layer,
        Dictionary<string, object>? additionalParams)
    {
        double scalar = TryGetDouble(additionalParams, "QueryPreAttentionScalar") ?? 0.0;
        if (scalar > 0.0)
            layer.ConfigureQueryPreAttentionScalar(scalar);
    }

    /// <summary>Gives a TabNet encoder from a file without a normalization per step the layout that file was saved with.</summary>
    private static void ShareTabNetStepNormalization<T>(ILayer<T>? layer, Dictionary<string, object>? additionalParams)
    {
        if (layer is not TabNetEncoderLayer<T> encoder) return;

        const string key = TabNetEncoderLayer<T>.StepNormalizationKey;
        object? normalization = null;
        additionalParams?.TryGetValue(key, out normalization);
        switch (normalization?.ToString())
        {
            case "Separate":
                break;
            case null: // A file from before the key: all its steps shared one normalization.
            case "Shared":
                encoder.ShareStepNormalization();
                break;
            default:
                throw new InvalidOperationException(
                    $"TabNetEncoderLayer metadata has an unknown {key} '{normalization}'; expected 'Separate' or 'Shared'.");
        }
    }

    /// <summary>
    /// Adds the shared transformer block of a Zamba2 schedule, which is enabled after construction, so its tensors
    /// exist before the saved parameters load.
    /// </summary>
    private static void RestoreSharedAttention<T>(
        NeuralNetworks.Layers.SSM.HybridBlockScheduler<T> scheduler,
        Dictionary<string, object>? additionalParams)
    {
        if (TryGetInt(additionalParams, "SharedAttentionHeads") is not int heads) return;
        scheduler.EnableSharedAttention(
            heads,
            TryGetInt(additionalParams, "SharedAttentionAdapterRank")
                ?? throw new InvalidOperationException("Missing 'SharedAttentionAdapterRank' metadata."),
            TryGetInt(additionalParams, "SharedAttentionFfnDimension")
                ?? throw new InvalidOperationException("Missing 'SharedAttentionFfnDimension' metadata."));
    }

    /// <summary>
    /// Restores behavior selected after construction for every generated layer factory.
    /// </summary>
    /// <remarks>
    /// Generated factories own constructor state, but a few reusable layer protocols intentionally
    /// configure behavior after construction. Keeping that protocol here prevents each layer from
    /// needing a serialization/clone override and ensures newly generated factories do not bypass it.
    /// </remarks>
    private static void RestorePostConstructionConfiguration<T>(
        ILayer<T> layer,
        Dictionary<string, object>? additionalParams)
    {
        ShareTabNetStepNormalization(layer, additionalParams);
        RestoreAttentionSinkFreeGate(layer, additionalParams);

        // Before its first forward, which builds the sublayers by it.
        if (layer is InvertedResidualBlock<T> residual
            && TryGetEnum<InvertedResidualReference>(additionalParams, "Reference") is { } reference)
            residual.Reference = reference;

        if (layer is NeuralNetworks.Layers.SSM.HybridBlockScheduler<T> scheduler)
            RestoreSharedAttention(scheduler, additionalParams);

        if (layer is NeuralNetworks.Layers.GroupedQueryAttentionLayer<T> groupedQuery)
            RestoreQueryPreAttentionScalar(groupedQuery, additionalParams);

        if (layer is EmbeddingLayer<T> embedding)
        {
            RestoreEmbeddingConfiguration(embedding, additionalParams);
        }

        // Auxiliary-loss-free balancing is switched on after construction and carries its own update rate. The
        // generated factory path rebuilt the layer without it, so the routing-bias slot came back (through the
        // parameter layout) at the default rate rather than the saved one.
        if (layer is MixtureOfExpertsLayer<T> mixture
            && TryGetDouble(additionalParams, "RouterBiasUpdateRate") is double routerBiasRate)
        {
            mixture.ConfigureAuxiliaryLossFreeLoadBalancing(routerBiasRate);
        }

        if (layer is MultiHeadAttentionLayer<T> attention)
        {
            RestoreMultiHeadAttentionConfiguration(attention, additionalParams);
            return;
        }

        // Older checkpoints omit the layout and keep finding it from the shape.
        if (layer is PrimaryCapsuleLayer<T> primaryCapsules)
        {
            primaryCapsules.InputIsChannelsFirst =
                TryGetBool(additionalParams, nameof(PrimaryCapsuleLayer<T>.InputIsChannelsFirst)) ?? false;
            return;
        }

        // Older checkpoints omit the rank-3 layout and retain Infer.
        if (layer is BatchNormalizationLayer<T> batchNorm)
        {
            string? layout = TryGetString(additionalParams, "Layout");
            if (!string.IsNullOrEmpty(layout))
            {
                if (!Enum.TryParse<BatchNormDataLayout>(layout, ignoreCase: false, out var parsed))
                    throw new InvalidOperationException($"BatchNormalizationLayer persisted an unknown layout '{layout}'.");
                batchNorm.Layout = parsed;
            }
            return;
        }

        if (layer is NeuralNetworks.Layers.TransformerEncoderBlock<T> droppingBlock
            && TryGetBool(additionalParams, "DropsHiddenUnits") == true)
            droppingBlock.DropsHiddenUnits = true;

        if (layer is NeuralNetworks.Layers.TransformerEncoderBlock<T> encoderBlock
            && encoderBlock.AttentionLayer is MultiHeadAttentionLayer<T> encoderAttention)
        {
            RestoreNestedMultiHeadAttentionConfiguration(
                encoderAttention,
                additionalParams,
                NeuralNetworks.Layers.TransformerEncoderBlock<T>.AttentionMetadataPrefix);
        }
        else if (layer is NeuralNetworks.Layers.TransformerDecoderBlock<T> decoderBlock)
        {
            if (decoderBlock.SelfAttentionLayer is MultiHeadAttentionLayer<T> selfAttention)
            {
                RestoreNestedMultiHeadAttentionConfiguration(
                    selfAttention,
                    additionalParams,
                    NeuralNetworks.Layers.TransformerDecoderBlock<T>.SelfAttentionMetadataPrefix);
            }

            RestoreNestedMultiHeadAttentionConfiguration(
                decoderBlock.CrossAttentionLayer,
                additionalParams,
                NeuralNetworks.Layers.TransformerDecoderBlock<T>.CrossAttentionMetadataPrefix);
        }

        string? positionalEncoding = TryGetString(additionalParams, "PositionalEncoding");
        if (string.IsNullOrWhiteSpace(positionalEncoding)
            || !Enum.TryParse<Enums.PositionalEncodingType>(
                positionalEncoding, ignoreCase: true, out var positionalType)
            || positionalType == Enums.PositionalEncodingType.None)
        {
            return;
        }

        // ConfigurePositionalEncoding is a common layer protocol (GQA, cached/paged attention,
        // flash attention). Discovering the protocol by its public signature keeps this restoration
        // generic; a new implementation gets round-trip support without another type switch.
        MethodInfo? configure = layer.GetType().GetMethod(
            "ConfigurePositionalEncoding",
            BindingFlags.Public | BindingFlags.Instance,
            binder: null,
            types: new[] { typeof(Enums.PositionalEncodingType), typeof(double), typeof(int) },
            modifiers: null);
        if (configure is null)
        {
            throw new InvalidOperationException(
                $"Layer '{layer.GetType().Name}' persisted positional encoding '{positionalEncoding}' "
                + "but does not expose ConfigurePositionalEncoding(PositionalEncodingType, double, int).");
        }

        double ropeTheta = TryGetDouble(additionalParams, "RoPETheta")
            ?? TryGetDouble(additionalParams, "RopeTheta")
            ?? 10000.0;
        int maxSequenceLength = TryGetInt(additionalParams, "PositionalMaxSequenceLength")
            ?? TryGetInt(additionalParams, "MaxSequenceLength")
            ?? TryGetInt(additionalParams, "SequenceLength")
            ?? 2048;
        configure.Invoke(layer, new object[] { positionalType, ropeTheta, maxSequenceLength });
        if (positionalType == Enums.PositionalEncodingType.Rotary)
            RestoreRotaryScaling(layer, additionalParams);
    }

    /// <summary>
    /// Re-applies a persisted Hugging Face <c>rope_scaling</c> rule (llama3, longrope, yarn, ...) to a layer whose RoPE was
    /// just configured, so a clone or reload keeps the checkpoint's scaled frequencies instead of plain RoPE.
    /// </summary>
    private static void RestoreRotaryScaling(object? layer, Dictionary<string, object>? additionalParams)
    {
        string? serialized = TryGetString(additionalParams, NeuralNetworks.Layers.RotaryScaling.MetadataKey);
        if (string.IsNullOrWhiteSpace(serialized) || layer is not NeuralNetworks.Layers.IRotaryScalingHost host)
            return;
        host.ConfigureRotaryScaling(new NeuralNetworks.Layers.RotaryScaling(serialized ?? string.Empty));
    }

    /// <summary>
    /// Restores the post-construction settings (causal mask, attention dropout, positional encoding) of an attention
    /// layer hosted inside a composite block, from the keys the block wrote under <paramref name="prefix"/> through
    /// <see cref="MultiHeadAttentionLayer{T}.WriteConfigurationMetadata"/>.
    /// </summary>
    /// <remarks>
    /// The block's constructor rebuilds the attention from its own arguments, which never include these settings, so
    /// without this a causal block deserialized on its own came back bidirectional and without attention dropout.
    /// Blocks saved before the keys existed carry none of them and keep the constructor defaults, as before.
    /// </remarks>
    private static void RestoreNestedMultiHeadAttentionConfiguration<T>(
        MultiHeadAttentionLayer<T> attention,
        Dictionary<string, object>? additionalParams,
        string prefix)
    {
        if (additionalParams is null) return;
        var nested = new Dictionary<string, object>();
        foreach (var kv in additionalParams.Where(kv => kv.Key.Length > prefix.Length
                     && kv.Key.StartsWith(prefix, StringComparison.Ordinal)))
        {
            nested[kv.Key.Substring(prefix.Length)] = kv.Value;
        }

        if (nested.Count > 0)
            RestoreMultiHeadAttentionConfiguration(attention, nested);
    }

    private static void RestoreMultiHeadAttentionConfiguration<T>(
        MultiHeadAttentionLayer<T> attention,
        Dictionary<string, object>? additionalParams)
    {
        // ONLY WHEN THE KEY IS PRESENT. This wrote false whenever the key was absent, which is the
        // opposite of every other restore in this file -- RestoreEmbeddingConfiguration directly above
        // leaves the constructor default alone. It matters most on the generated-factory path, where
        // [LayerState] may already have supplied useCausalMask as a constructor argument: that value
        // was then overwritten with false and a causal attention layer silently reloaded as
        // bidirectional, which changes what the model attends to without failing anywhere.
        bool? causalMask = TryGetBool(additionalParams, "UseCausalMask");
        if (causalMask.HasValue)
        {
            attention.UseCausalMask = causalMask.Value;
        }

        // Before any weight is loaded: the biases are parameter slots, so they must exist when the vector is sliced.
        bool queryBias = TryGetBool(additionalParams, "QueryBias") ?? false;
        bool valueBias = TryGetBool(additionalParams, "ValueBias") ?? false;
        if (queryBias || valueBias)
        {
            attention.ConfigureProjectionBiases(queryBias, valueBias);
        }

        double? attentionDropoutRate = TryGetDouble(additionalParams, "AttentionDropoutRate");
        if (attentionDropoutRate is double rate && rate > 0.0)
        {
            attention.ConfigureAttentionDropout(rate);
        }

        string? positionalEncoding = TryGetString(additionalParams, "PositionalEncoding");
        if (string.IsNullOrWhiteSpace(positionalEncoding)
            || !Enum.TryParse<Enums.PositionalEncodingType>(
                positionalEncoding, ignoreCase: true, out var positionalType)
            || positionalType == Enums.PositionalEncodingType.None)
        {
            return;
        }

        double ropeTheta = TryGetDouble(additionalParams, "RopeTheta") ?? 10000.0;
        int maxSequenceLength =
            TryGetInt(additionalParams, "PositionalMaxSequenceLength") ?? 2048;
        attention.ConfigurePositionalEncoding(positionalType, ropeTheta, maxSequenceLength);

        // A structurally pruned layer rotates only the pairs it kept.
        string? keptPairs = TryGetString(additionalParams, "RotaryKeptPairs");
        if (positionalType == Enums.PositionalEncodingType.Rotary && !string.IsNullOrWhiteSpace(keptPairs))
        {
            attention.RestoreRotaryKeptPairs(ParseDelimited(keptPairs, ',', "RotaryKeptPairs",
                token => int.Parse(token, System.Globalization.CultureInfo.InvariantCulture)));
        }
    }

    /// <summary>
    /// Splits a delimited metadata value and converts each token, reporting the key and the offending
    /// token when a token is malformed.
    /// </summary>
    /// <remarks>
    /// Serialized metadata is external input, so a malformed token has to surface as a diagnosable
    /// <see cref="InvalidOperationException"/> naming the key -- not as a bare <c>FormatException</c>
    /// from deep inside a LINQ projection, which escapes the branch-failure handling entirely.
    /// </remarks>
    private static TValue[] ParseDelimited<TValue>(
        string? raw, char separator, string keyName, Func<string, TValue> convert)
    {
        // `raw is null` rather than string.IsNullOrEmpty: the net471 reference assemblies carry no
        // [NotNullWhen] on that method, so its result does not narrow the nullability of `raw` and
        // the split below is a CS8602 on that target only. Spelling the check out satisfies both.
        if (raw is null || raw.Length == 0)
        {
            return Array.Empty<TValue>();
        }

        var tokens = raw.Split(new[] { separator }, StringSplitOptions.RemoveEmptyEntries);
        var values = new TValue[tokens.Length];
        for (int i = 0; i < tokens.Length; i++)
        {
            values[i] = convert(tokens[i].Trim());
        }

        return values;
    }

    private static InvalidOperationException SaMetadataError(string keyName, string token) =>
        new InvalidOperationException(
            $"SetAbstractionLayer deserialize: metadata '{keyName}' contains a value that is not a "
            + $"number: '{token}'. The payload is corrupt or was written by an incompatible build.");

    private static int? TryGetInt(Dictionary<string, object>? parameters, string key)
    {
        if (parameters != null && parameters.TryGetValue(key, out var value) && value != null)
        {
            if (value is int i)
                return i;
            if (value is long l && l >= int.MinValue && l <= int.MaxValue)
                return (int)l;
            if (int.TryParse(value.ToString() ?? string.Empty, out int parsed))
                return parsed;
        }
        return null;
    }

    private static int[]? TryGetIntArray(Dictionary<string, object>? parameters, string key)
    {
        if (parameters is null || !parameters.TryGetValue(key, out var value) || value is null)
            return null;

        if (value is int[] arr)
            return arr;

        string str = value.ToString() ?? string.Empty;
        if (string.IsNullOrWhiteSpace(str))
            return null;

        var parts = str.Split(new[] { ',', ' ' }, StringSplitOptions.RemoveEmptyEntries);
        var result = new int[parts.Length];
        for (int i = 0; i < parts.Length; i++)
        {
            if (!int.TryParse(parts[i], out result[i]))
                return null;
        }
        return result;
    }

    /// <summary>Reads a <c>double[]</c> constructor argument, parsing the serialized string form.</summary>
    /// <remarks>
    /// Mirrors <see cref="TryGetIntArray"/>, which is what lets a layer round-trip an array through
    /// string metadata. Without a double[] reader the reflective matcher had no arm for that type at
    /// all, so any constructor taking one (SetAbstractionLayer's multi-scale radii) could never be
    /// satisfied from metadata no matter how the keys were named.
    /// InvariantCulture, matching TryGetDouble: a model saved under a comma-decimal locale must load
    /// under a period-decimal one.
    /// </remarks>
    private static double[]? TryGetDoubleArray(Dictionary<string, object>? parameters, string key)
    {
        if (parameters is null || !parameters.TryGetValue(key, out var value) || value is null)
            return null;

        if (value is double[] arr)
            return arr;

        string str = value.ToString() ?? string.Empty;
        if (string.IsNullOrWhiteSpace(str))
            return null;

        var parts = str.Split(new[] { ',', ' ' }, StringSplitOptions.RemoveEmptyEntries);
        var result = new double[parts.Length];
        for (int i = 0; i < parts.Length; i++)
        {
            if (!double.TryParse(parts[i], System.Globalization.NumberStyles.Float,
                    System.Globalization.CultureInfo.InvariantCulture, out result[i]))
                return null;
        }
        return result;
    }

    /// <summary>Reads an <c>int[][]</c> argument: groups separated by ';', values within a group by ','.</summary>
    /// <remarks>
    /// The int[][] arm previously accepted only a value that was ALREADY int[][], so a jagged array
    /// serialized into string metadata could never be read back and fell through to a shape-derived
    /// placeholder.
    /// </remarks>
    private static int[][]? TryGetIntJagged(Dictionary<string, object>? parameters, string key)
    {
        if (parameters is null || !parameters.TryGetValue(key, out var value) || value is null)
            return null;

        if (value is int[][] jagged)
            return jagged;

        string str = value.ToString() ?? string.Empty;
        if (string.IsNullOrWhiteSpace(str))
            return null;

        // None, NOT RemoveEmptyEntries: the option stripped malformed groups before the
        // parts.Length == 0 check below could reject them, so ";;" parsed to a non-null EMPTY
        // jagged array and was then accepted downstream as valid metadata. Keeping the empty
        // groups lets the existing validation see them and return null.
        var groups = str.Split(new[] { ';' }, StringSplitOptions.None);
        var result = new int[groups.Length][];
        for (int g = 0; g < groups.Length; g++)
        {
            var parts = groups[g].Split(new[] { ',', ' ' }, StringSplitOptions.RemoveEmptyEntries);
            if (parts.Length == 0) return null;
            result[g] = new int[parts.Length];
            for (int i = 0; i < parts.Length; i++)
            {
                if (!int.TryParse(parts[i], System.Globalization.NumberStyles.Integer,
                        System.Globalization.CultureInfo.InvariantCulture, out result[g][i]))
                    return null;
            }
        }
        return result;
    }

    /// <summary>
    /// The dropout rate recorded for an N-HiTS stack: 0 when the key is absent (a payload written before the rate was
    /// persisted), otherwise the recorded value, which must parse as a number in [0, 1).
    /// </summary>
    /// <exception cref="InvalidOperationException">The key is present but its value is unreadable, NaN, infinite or
    /// outside [0, 1).</exception>
    internal static double ReadNHiTSDropoutRate(Dictionary<string, object>? parameters)
    {
        if (parameters is null || !parameters.TryGetValue("DropoutRate", out var raw))
            return 0.0;
        double? rate = TryGetDouble(parameters, "DropoutRate");
        if (rate is not double value || !(value >= 0.0 && value < 1.0))
        {
            throw new InvalidOperationException(
                $"NHiTSStackTensor 'DropoutRate' metadata must be a number in [0, 1); got '{raw}'.");
        }
        return value;
    }

    private static double? TryGetDouble(Dictionary<string, object>? parameters, string key)
    {
        if (parameters != null && parameters.TryGetValue(key, out var value) && value != null)
        {
            if (value is double d)
                return d;
            if (double.TryParse(value.ToString() ?? string.Empty, System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out double parsed))
                return parsed;
        }
        return null;
    }

    private static bool? TryGetBool(Dictionary<string, object>? parameters, string key)
    {
        if (parameters != null && parameters.TryGetValue(key, out var value) && value != null)
        {
            if (value is bool b)
                return b;
            if (bool.TryParse(value.ToString() ?? string.Empty, out bool parsed))
                return parsed;
        }
        return null;
    }

    /// <summary>
    /// A persisted behaviour flag: <paramref name="legacyDefault"/> when the key is absent (a checkpoint written before
    /// the flag existed), the parsed value when present. A present value that is not a boolean throws, because a
    /// silently defaulted flag can load the same parameter count and compute a different layer.
    /// </summary>
    private static bool ReadBooleanOption(Dictionary<string, object>? parameters, string key, bool legacyDefault)
    {
        if (parameters is null || !parameters.TryGetValue(key, out var value) || value is null)
            return legacyDefault;
        return TryGetBool(parameters, key)
            ?? throw new InvalidOperationException($"Invalid '{key}' layer metadata '{value}'; expected true or false.");
    }

    private static string? TryGetString(Dictionary<string, object>? parameters, string key)
    {
        if (parameters != null && parameters.TryGetValue(key, out var value) && value != null)
        {
            return value as string ?? value.ToString();
        }
        return null;
    }

    private static TEnum? TryGetEnum<TEnum>(Dictionary<string, object>? parameters, string key) where TEnum : struct, Enum
    {
        if (parameters != null && parameters.TryGetValue(key, out var value) && value != null)
        {
            if (value is TEnum e)
                return e;
            if (Enum.TryParse<TEnum>(value.ToString() ?? string.Empty, out TEnum parsed))
                return parsed;
        }
        return null;
    }

    private static object? TryCreateActivationInstance(
        Dictionary<string, object>? parameters,
        string key,
        Type expectedInterface)
    {
        if (parameters == null || !parameters.TryGetValue(key, out var value) || value == null)
        {
            return null;
        }

        string? typeName = value as string ?? value.ToString() ?? string.Empty;
        if (string.IsNullOrWhiteSpace(typeName))
        {
            return null;
        }

        var type = Type.GetType(typeName, throwOnError: false);
        if (type == null)
        {
            return null;
        }

        // Recover per-instance scalar parameters that LayerBase.GetMetadata
        // captured under "ScalarActivationAlpha" / "VectorActivationAlpha"
        // (LayerBase.CaptureScalarActivationParameters). Without this, a
        // layer wired with LeakyReLU(0.2) round-trips through clone as
        // LeakyReLU(0.01) because the default Activator.CreateInstance call
        // below uses the constructor's default alpha — the network's
        // negative-input forward then diverges by the slope ratio.
        double? alpha = TryGetDouble(parameters,
            key == "VectorActivationType" ? "VectorActivationAlpha" : "ScalarActivationAlpha");

        try
        {
            object? instance = null;

            // Try the single-double constructor (LeakyReLU, ELU, PReLU,
            // RReLU, SELU all expose `Activation(double alpha = …)`) when
            // we have a saved alpha value. Falls through to the
            // parameterless / defaulted-parameter path otherwise.
            if (alpha.HasValue)
            {
                var doubleCtor = type.GetConstructor(new Type[] { typeof(double) });
                if (doubleCtor is not null)
                {
                    try { instance = doubleCtor.Invoke(new object?[] { alpha.Value }); }
                    catch (TargetInvocationException) { instance = null; }
                }
            }

            if (instance is null)
            {
                try
                {
                    instance = Activator.CreateInstance(type);
                }
                catch (MissingMethodException)
                {
                    // Fall back to constructors with all-optional parameters
                    var ctor = type.GetConstructors()
                        .FirstOrDefault(c => c.GetParameters().All(p => p.HasDefaultValue));
                    instance = ctor?.Invoke(ctor.GetParameters().Select(p => p.DefaultValue).ToArray());
                }
            }

            if (instance == null)
            {
                return null;
            }

            return expectedInterface.IsInstanceOfType(instance) ? instance : null;
        }
        catch (MissingMethodException)
        {
            return null;
        }
        catch (TargetInvocationException ex) when (ex.InnerException is MissingMethodException)
        {
            return null;
        }
        catch (Exception ex)
        {
            // Best-effort: deserialization should not throw if an optional activation cannot be created.
            System.Diagnostics.Debug.WriteLine($"Unexpected error deserializing activation {typeName}: {ex.Message}");
            return null;
        }
    }

    /// <summary>
    /// Sensible-default lookup for int-typed ML hyperparameters whose names
    /// don't match the input/output-shape naming heuristic. Used by
    /// <see cref="TryConstructByMatchingMetadata{T}"/> as a final fallback
    /// before declaring a constructor-parameter unresolvable. These defaults
    /// only fire when the layer's <c>GetMetadata</c> didn't persist the
    /// parameter, which on the real Clone() path it should — but lots of
    /// existing layers don't yet (tracked in #1235). The defaults keep
    /// Clone() / DeepCopy() functional in that case rather than throwing.
    /// </summary>
    private static int? TryDefaultMlIntHyperparameter(string pNameLower)
    {
        // Attention head counts.
        if (pNameLower.Contains("numhead") || pNameLower == "headcount" || pNameLower == "numkvhead") return 4;
        // Convolution / pooling kernels.
        if (pNameLower.Contains("kernelsize") || pNameLower == "kernel") return 3;
        if (pNameLower.Contains("poolsize") || pNameLower == "pool") return 2;
        if (pNameLower.Contains("stride")) return 1;
        if (pNameLower.Contains("dilation")) return 1;
        if (pNameLower.Contains("padding")) return 0;
        if (pNameLower.Contains("upscalefactor") || pNameLower == "upscale") return 2;
        // Time-series / video.
        if (pNameLower.Contains("numframe")) return 1;
        if (pNameLower.Contains("contextlength")) return 16;
        if (pNameLower.Contains("inputlength") || pNameLower.Contains("outputlength")) return 16;
        if (pNameLower.Contains("inputseqlen") || pNameLower.Contains("seqlen")) return 16;
        // Spatial.
        if (pNameLower.Contains("spatialsize") || pNameLower == "height" || pNameLower == "width") return 8;
        if (pNameLower.Contains("inputheight") || pNameLower.Contains("inputwidth")) return 8;
        if (pNameLower.Contains("outputspatialsize") || pNameLower.Contains("inputspatialsize")) return 8;
        // Normalisation / blocks.
        if (pNameLower.Contains("numgroup")) return 1;
        // Channel/dim defaults are 64 not 4: many layers (attention, group-norm,
        // SE, mixers) carry divisibility constraints (channels divisible by
        // numHeads, numChannels divisible by numGroups, etc.) and 64 satisfies
        // 1/2/4/8/16/32/64 head counts and 1/2/4/8 group counts.
        if (pNameLower == "numchannel" || pNameLower == "channels" || pNameLower == "numchannels") return 64;
        if (pNameLower.Contains("inputchannel") || pNameLower.Contains("inchannel")) return 64;
        if (pNameLower.Contains("outputchannel") || pNameLower.Contains("outchannel")) return 64;
        if (pNameLower.Contains("skipchannel")) return 64;
        // numChannels suffix matchers — covers any *Channels naming.
        if (pNameLower.EndsWith("channels", StringComparison.Ordinal)) return 64;
        // numMembers (BatchEnsembleLayer ensemble size).
        if (pNameLower.Contains("nummember")) return 4;
        // numSplits (SplitLayer).
        if (pNameLower.Contains("numsplit")) return 2;
        // chainLength (ChainLoRAAdapter), layerIndex (TiedLoRAAdapter),
        // numberOfExperts / numBasis / quantizationBits etc.
        if (pNameLower.Contains("chainlength")) return 2;
        if (pNameLower.Contains("layerindex")) return 0;
        if (pNameLower.Contains("numberofexpert")) return 4;
        if (pNameLower.Contains("filters")) return 64;
        // model/sequence/intermediate dimensions used by MesaNet etc.
        if (pNameLower.Contains("modeldimension")) return 64;
        if (pNameLower.Contains("sequencelength")) return 16;
        if (pNameLower.Contains("numblock") || pNameLower.Contains("numlayer")) return 1;
        if (pNameLower.Contains("numresblock")) return 1;
        if (pNameLower.Contains("growthrate")) return 8;
        if (pNameLower.Contains("ffnmultiplier") || pNameLower.Contains("expansionfactor") || pNameLower == "mlpratio") return 2;
        // Rank / capacity.
        if (pNameLower == "rank" || pNameLower.Contains("maxrank") || pNameLower.Contains("ttrank")
            || pNameLower.Contains("expertrank") || pNameLower.Contains("weightrank") || pNameLower.Contains("activationrank")) return 4;
        if (pNameLower.Contains("numcore")) return 2;
        if (pNameLower.Contains("numexpert") || pNameLower == "topk") return 4;
        if (pNameLower.Contains("numbasis") || pNameLower.Contains("numbase")) return 4;
        if (pNameLower.Contains("hiddendim") || pNameLower.Contains("hiddensize") || pNameLower == "latentdim"
            || pNameLower.Contains("intermediatesize")) return 64;
        if (pNameLower.Contains("basechannel")) return 64;
        if (pNameLower.Contains("latentchannel")) return 64;
        if (pNameLower.Contains("attentionsize") || pNameLower.Contains("feedforwardsize")) return 64;
        if (pNameLower.Contains("feedforwarddim") || pNameLower.Contains("ffwidth") || pNameLower.Contains("ffdim")
            || pNameLower.Contains("ffnwidth") || pNameLower.Contains("ffnhidden")) return 64;
        if (pNameLower.Contains("memorydim") || pNameLower.Contains("memorysize")
            || pNameLower.Contains("memoryslots") || pNameLower.Contains("controllersize")
            || pNameLower.Contains("vectordim")) return 16;
        if (pNameLower.Contains("activerank")) return 4;
        // Extended context length must be > original context length per
        // LongLoRAAdapter's validation. Pair with originalContextLength=16
        // above and return 32 for extended.
        if (pNameLower.Contains("extendedcontextlength")) return 32;
        if (pNameLower.Contains("contextdim") || pNameLower.Contains("querydim")) return 64;
        if (pNameLower.Contains("embeddingdim") || pNameLower.Contains("embedding") || pNameLower == "embeddim"
            || pNameLower.Contains("modeldim") || pNameLower == "dim") return 64;
        if (pNameLower.Contains("headdim") || pNameLower.Contains("headdimension")) return 4;
        if (pNameLower.Contains("transformdim")) return 4;
        if (pNameLower.Contains("numfeature")) return 64;
        if (pNameLower.Contains("numpatch")) return 4;
        if (pNameLower.Contains("maxsequencelength")) return 16;
        if (pNameLower.Contains("numclasses") || pNameLower == "numclass") return 2;
        // (filters matched above; this duplicate was dead code.)
        if (pNameLower.Contains("numpoint")) return 4;
        if (pNameLower.Contains("numprototype")) return 4;
        if (pNameLower.Contains("numroutingiteration")) return 3;
        if (pNameLower.Contains("numcapsule") || pNameLower.Contains("capsuledimension")) return 4;
        if (pNameLower.Contains("neighborsample")) return 4;
        if (pNameLower.Contains("numalternatingiteration")) return 1;
        if (pNameLower.Contains("powerit")) return 1;
        if (pNameLower.Contains("flashattentionthreshold")) return 256;
        if (pNameLower.Contains("autocorrelationfactor") || pNameLower.Contains("sparsityfactor")
            || pNameLower.Contains("distillingfactor")) return 1;
        if (pNameLower.Contains("movingavgkernel")) return 3;
        // Note: extendedcontextlength is already matched above (returns 32 to
        // satisfy LongLoRA's "extended > original" validation); originalcontextlength
        // and attentionshiftsize land here.
        if (pNameLower.Contains("originalcontextlength") || pNameLower.Contains("attentionshiftsize")) return 16;
        // (layerindex matched above; this duplicate was dead code.)
        if (pNameLower.Contains("restartinterval")) return 100;
        if (pNameLower.Contains("warmupstep")) return 0;
        if (pNameLower.Contains("resamplinginterval") || pNameLower.Contains("pruninginterval")
            || pNameLower.Contains("importanceupdateinterval")) return 100;
        if (pNameLower.Contains("minrank")) return 1;
        if (pNameLower.Contains("maxloadedadapter")) return 4;
        if (pNameLower.Contains("quantizationbit") || pNameLower.Contains("quantizationblocksize") || pNameLower == "groupsize") return 8;
        if (pNameLower.Contains("banksize") || pNameLower.Contains("modes") || pNameLower.Contains("width")) return 8;
        if (pNameLower.Contains("seed")) return 0;
        if (pNameLower.Contains("historycapacity")) return 100;
        // (topk matched above; this duplicate Contains-form was partially
        // unreachable. Single-letter "k" stays here.)
        if (pNameLower == "k") return 4;
        if (pNameLower.Contains("windowsize") || pNameLower.Contains("shiftsize")) return 4;
        if (pNameLower.Contains("spirallength")) return 4;
        if (pNameLower.Contains("timeembeddim")) return 16;
        if (pNameLower.Contains("reductionratio")) return 2;
        if (pNameLower.Contains("totalcell")) return 4;
        if (pNameLower.Contains("columncount")) return 4;
        return null;
    }

    /// <summary>
    /// Builds a minimal valid <c>HeterogeneousGraphMetadata</c> for layer
    /// reconstruction: one node type ("default"), one self-loop edge type
    /// ("default" → "default"), 64-dim node features. Real Clone() round-trips
    /// the actual metadata via ILayerSerializationExtras.
    /// </summary>
    private static object BuildPlaceholderHeterogeneousGraphMetadata(Type hgmType)
    {
        var hgm = Activator.CreateInstance(hgmType)
            ?? throw new InvalidOperationException("Could not allocate HeterogeneousGraphMetadata.");

        (hgmType.GetProperty("NodeTypes") ?? throw new InvalidOperationException("hgmType.GetProperty(\"NodeTypes\") is null where it is required.")).SetValue(hgm, new[] { "default" });
        (hgmType.GetProperty("EdgeTypes") ?? throw new InvalidOperationException("hgmType.GetProperty(\"EdgeTypes\") is null where it is required.")).SetValue(hgm, new[] { "default" });

        var nodeFeats = new System.Collections.Generic.Dictionary<string, int> { ["default"] = 64 };
        (hgmType.GetProperty("NodeTypeFeatures") ?? throw new InvalidOperationException("hgmType.GetProperty(\"NodeTypeFeatures\") is null where it is required.")).SetValue(hgm, nodeFeats);

        // EdgeTypeSchema is Dictionary<string, (string, string)>. Build via reflection.
        var schemaType = typeof(System.Collections.Generic.Dictionary<,>)
            .MakeGenericType(typeof(string), typeof(ValueTuple<string, string>));
        var schema = Activator.CreateInstance(schemaType);
        var addMethod = schemaType.GetMethod("Add");
        (addMethod ?? throw new InvalidOperationException("addMethod is null where it is required.")).Invoke(schema, new object?[] { "default", ("default", "default") });
        (hgmType.GetProperty("EdgeTypeSchema") ?? throw new InvalidOperationException("hgmType.GetProperty(\"EdgeTypeSchema\") is null where it is required.")).SetValue(hgm, schema);

        return hgm;
    }

    /// <summary>
    /// True when this LoRA adapter's constructor performs validation that the
    /// generic matcher's HP defaults can't satisfy without targeted tweaks.
    /// These need a hand-tuned construction path.
    /// </summary>
    private static bool IsLoRAAdapterWithSpecificValidation(Type genericDef)
    {
        var n = genericDef.Name;
        return n == "ChainLoRAAdapter`1"
            || n == "DeltaLoRAAdapter`1"
            || n == "GLoRAAdapter`1"
            || n == "GraphConvolutionalLoRAAdapter`1"
            || n == "LongLoRAAdapter`1"
            || n == "LoRETTAAdapter`1"
            || n == "NOLAAdapter`1"
            || n == "ReLoRAAdapter`1"
            || n == "XLoRAAdapter`1";
    }

    /// <summary>
    /// Reads InnerLayerTypeName / InnerLayerInputShape / InnerLayerOutputShape
    /// from <paramref name="additionalParams"/> (written by
    /// <see cref="LoRA.Adapters.LoRAAdapterBase{T}.GetMetadata"/>) and
    /// recursively builds the wrapped layer via
    /// <see cref="CreateLayerFromType{T}"/>. Falls back to <c>null</c> when
    /// the metadata is absent so callers can take the legacy placeholder
    /// path. Issue #1239 wrapped-layer round-trip.
    /// </summary>
    private static object? TryConstructInnerLayerFromMetadata<T>(Dictionary<string, object>? additionalParams)
    {
        if (additionalParams is null) return null;

        if (!additionalParams.TryGetValue("InnerLayerTypeName", out var typeNameObj)
            || typeNameObj is not string innerTypeName
            || string.IsNullOrEmpty(innerTypeName))
        {
            return null;
        }

        // Parse shape strings — comma-joined int lists written by
        // LoRAAdapterBase.GetMetadata.
        int[] ParseShape(string key)
        {
            if (!additionalParams.TryGetValue(key, out var sObj) || sObj is not string s || string.IsNullOrEmpty(s))
                return Array.Empty<int>();
            var parts = s.Split(',');
            var result = new int[parts.Length];
            for (int i = 0; i < parts.Length; i++)
            {
                if (!int.TryParse(parts[i], out result[i])) return Array.Empty<int>();
            }
            return result;
        }

        var innerInputShape = ParseShape("InnerLayerInputShape");
        var innerOutputShape = ParseShape("InnerLayerOutputShape");
        if (innerInputShape.Length == 0 || innerOutputShape.Length == 0) return null;

        try
        {
            // Recursive deser. A wrapper that nests its inner layer's own metadata under the
            // "Inner__" prefix (ResidualLayer, ManifoldHyperConnectionLayer) hands it back here, so a
            // wrapped layer's scalar settings (a MultiHeadAttention's NumHeads, an activation) rebuild
            // too; a wrapper that writes only the type and shapes rebuilds from those alone.
            Dictionary<string, object>? innerParams = null;
            foreach (var kv in additionalParams)
            {
                if (!kv.Key.StartsWith("Inner__", StringComparison.Ordinal)) continue;
                innerParams ??= new Dictionary<string, object>();
                innerParams[kv.Key.Substring("Inner__".Length)] = kv.Value;
            }

            var inner = CreateLayerFromType<T>(innerTypeName, innerInputShape, innerOutputShape, additionalParams: innerParams);

            // Force-resolve the inner layer's shape so its weight tensors
            // are allocated immediately. Without this, lazy layers like
            // DenseLayer / LSTM stay at ParameterCount==0, which makes the
            // wrapper's flat-vector SetParameters(208) fail with "Expected
            // 0 parameters, but got 208" because the wrapper's
            // ParameterCount delegates to the unresolved inner.
            if (inner is NeuralNetworks.Layers.LayerBase<T> innerBase
                && !innerBase.IsShapeResolved
                && innerInputShape.All(d => d > 0))
            {
                try { innerBase.ResolveFromShape(innerInputShape); }
                catch (Exception resolveEx)
                {
                    // ResolveFromShape can throw if the shape rank doesn't
                    // match what the layer expects. Trace and continue —
                    // the layer's own first Forward may still resolve it.
                    System.Diagnostics.Trace.TraceWarning(
                        $"DeserializationHelper.TryConstructInnerLayerFromMetadata: " +
                        $"ResolveFromShape on reconstructed '{innerTypeName}' " +
                        $"with shape [{string.Join(",", innerInputShape)}] failed: " +
                        $"{resolveEx.Message}");
                }
            }

            return inner;
        }
        catch (Exception ex)
        {
            // Trace and fall back to placeholder so callers don't crash;
            // user can inspect the trace to see why the inner-layer round-
            // trip didn't apply.
            System.Diagnostics.Trace.TraceWarning(
                $"DeserializationHelper.TryConstructInnerLayerFromMetadata: " +
                $"failed to reconstruct inner layer of type '{innerTypeName}' " +
                $"with shape [{string.Join(",", innerInputShape)}] -> " +
                $"[{string.Join(",", innerOutputShape)}]: {ex.Message}");
            return null;
        }
    }

    /// <summary>
    /// Construct a LoRA adapter with constraint-aware defaults. Each adapter
    /// has its own validation requirements (rank-vs-bank-size, original-vs-
    /// extended context, etc.) which the generic matcher can't infer; this
    /// path picks values known to satisfy each adapter's preconditions.
    /// </summary>
    private static object? ConstructLoRAAdapterWithValidation<T>(
        Type type, Type genericDef,
        Dictionary<string, object>? additionalParams, string layerType)
    {
        var ctor = type.GetConstructors().OrderByDescending(c => c.GetParameters().Length).FirstOrDefault();
        if (ctor is null) return null;
        var ps = ctor.GetParameters();
        var args = new object?[ps.Length];

        // Reconstruct the actual wrapped layer from
        // LoRAAdapterBase.GetMetadata's InnerLayerTypeName + shape if
        // present; otherwise fall back to the DenseLayer placeholder for
        // legacy networks serialized before #1239 added the metadata.
        // The placeholder path stays for backward-compatibility — newly
        // serialized networks take the proper round-trip via the
        // metadata-driven branch.
        var baseLayer = TryConstructInnerLayerFromMetadata<T>(additionalParams);
        if (baseLayer is null && !TryCreatePlaceholderInnerLayer<T>(typeof(ILayer<T>), out baseLayer))
            return null;

        for (int i = 0; i < ps.Length; i++)
        {
            var p = ps[i];
            var pt = p.ParameterType;
            string n = (p.Name ?? "").ToLowerInvariant();

            if (pt.IsGenericType && pt.GetGenericTypeDefinition() == typeof(ILayer<>))
            {
                args[i] = baseLayer;
                continue;
            }

            // Honor persisted LoRAAdapterBase.GetMetadata() scalars (Rank, Alpha, FreezeBaseLayer)
            // before falling back to constructor defaults or constraint-safe guesses so non-default
            // LoRA configurations round-trip with matching parameter counts.
            if (pt == typeof(int) && n == "rank" && TryGetInt(additionalParams, "Rank") is int savedRank)
            {
                args[i] = savedRank;
                continue;
            }
            if (pt == typeof(double) && n == "alpha" && TryGetDouble(additionalParams, "Alpha") is double savedAlpha)
            {
                args[i] = savedAlpha;
                continue;
            }
            if (pt == typeof(bool) && n.Contains("freeze") && TryGetBool(additionalParams, "FreezeBaseLayer") is bool savedFreeze)
            {
                args[i] = savedFreeze;
                continue;
            }
            // exists — those are the layer author's chosen safe values and
            // already satisfy all internal validation. Only hand-pick values
            // for parameters with no default.
            if (p.HasDefaultValue)
            {
                args[i] = p.DefaultValue;
                continue;
            }
            // Pick a value the layer's constraints will accept.
            object? value = (pt, n) switch
            {
                _ when pt == typeof(int) && n.Contains("rank") => 4,
                _ when pt == typeof(int) && n.Contains("ttrank") => 4,
                _ when pt == typeof(int) && n.Contains("expertrank") => 4,
                _ when pt == typeof(int) && n.Contains("numcore") => 2,
                _ when pt == typeof(int) && n.Contains("numbasis") => 4,
                _ when pt == typeof(int) && n.Contains("numbase") => 4,
                _ when pt == typeof(int) && n.Contains("numberofexpert") => 4,
                _ when pt == typeof(int) && n.Contains("chainlength") => 2,
                _ when pt == typeof(int) && n.Contains("originalcontextlength") => 16,
                _ when pt == typeof(int) && n.Contains("extendedcontextlength") => 32,
                _ when pt == typeof(int) && n.Contains("attentionshiftsize") => 8,
                _ when pt == typeof(int) && n.Contains("layerindex") => 0,
                _ when pt == typeof(int) && n.Contains("seed") => 0,
                _ when pt == typeof(int) && n.Contains("restartinterval") => 100,
                _ when pt == typeof(int) && n.Contains("warmupstep") => 0,
                _ when pt == typeof(int) => 4,
                _ when pt == typeof(double) && n.Contains("alpha") => 1.0,
                _ when pt == typeof(double) && n.Contains("deltascaling") => 0.1,
                _ when pt == typeof(double) => 0.5,
                _ when pt == typeof(bool) && n.Contains("freeze") => true,
                _ when pt == typeof(bool) => false,
                _ => null,
            };
            args[i] = value;
        }

        try { return ctor.Invoke(args); }
        catch (Exception ex)
        {
            // Trace the actual failure reason before falling through to the
            // generic "Could not construct ..." error at the caller. The
            // ctor.Invoke wrap turns validation errors into TargetInvocation-
            // Exceptions; unwrap to keep the message actionable.
            System.Diagnostics.Trace.TraceWarning(
                $"DeserializationHelper: LoRA adapter {type.Name} construction failed: " +
                $"{(ex is TargetInvocationException tie ? tie.InnerException?.Message : ex.Message)}");
            return null;
        }
    }

    /// <summary>
    /// True when the adapter type requires
    /// <c>InitializeSharedMatrices</c> to be called once before any instance
    /// is constructed. These adapters use static shared low-rank factors
    /// across all instances and can't be allocated without the shared
    /// state seeded first.
    /// </summary>
    private static bool IsLoRAAdapterRequiringSharedMatrices(Type genericDef)
    {
        var n = genericDef.Name;
        return n == "VeRAAdapter`1"
            || n == "TiedLoRAAdapter`1"
            || n == "DVoRAAdapter`1";
    }

    /// <summary>
    /// Calls the adapter type's <c>InitializeSharedMatrices(int, int, int)</c>
    /// static method with sensible defaults so reflection-based reconstruction
    /// can construct an adapter instance afterwards.
    /// </summary>
    private static void EnsureLoRASharedMatricesInitialized<T>(Type genericDef)
    {
        var closed = genericDef.MakeGenericType(typeof(T));
        var init = closed.GetMethod("InitializeSharedMatrices", BindingFlags.Public | BindingFlags.Static);
        if (init is null) return;
        var ps = init.GetParameters();
        var args = new object?[ps.Length];
        for (int i = 0; i < ps.Length; i++)
        {
            if (ps[i].ParameterType == typeof(int))
            {
                // (inputSize, outputSize, rank) — the canonical signature.
                args[i] = ps[i].Name?.ToLowerInvariant() switch
                {
                    "rank" => 4,
                    _ => 64,
                };
            }
            else if (ps[i].HasDefaultValue) args[i] = ps[i].DefaultValue;
            else args[i] = null;
        }
        try { init.Invoke(null, args); }
        catch (Exception ex)
        {
            // Surface the failure at Trace level instead of swallowing
            // silently — a failed shared-matrix init would otherwise let
            // the next adapter ctor fall through and report a confusing
            // downstream error (e.g., "shared matrices not initialized")
            // with no breadcrumb back to the actual failure here.
            System.Diagnostics.Trace.TraceWarning(
                $"DeserializationHelper.EnsureLoRASharedMatricesInitialized: " +
                $"InitializeSharedMatrices for {genericDef.Name} failed: " +
                $"{(ex is TargetInvocationException tie ? tie.InnerException?.Message : ex.Message)}");
        }
    }

    /// <summary>
    /// Builds a placeholder inner-layer instance when a constructor parameter
    /// expects an <c>ILayer&lt;T&gt;</c> / <c>LayerBase&lt;T&gt;</c> /
    /// <c>ILayer&lt;T&gt;[]</c> / <c>List&lt;ILayer&lt;T&gt;&gt;</c> /
    /// <c>IEnumerable&lt;ILayer&lt;T&gt;&gt;</c> reference.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>Known limitation (issue #1235 follow-up):</b> the placeholder is
    /// a tiny <c>DenseLayer&lt;T&gt;</c> — enough to satisfy null-check
    /// preconditions in LoRA adapters / composite layers so the matcher's
    /// construction step doesn't crash, but NOT semantically equivalent to
    /// the original wrapped layer. Adapters reconstructed via this path
    /// have the WRONG inner layer (a generic DenseLayer instead of e.g.
    /// the original Conv2D / MultiHeadAttention / etc.). Their structural
    /// metadata round-trips; their wrapped layer's parameters do not.
    /// </para>
    /// <para>
    /// Each call emits a <c>Trace.TraceWarning</c> so the placeholder
    /// usage is visible in diagnostics rather than silent. The proper fix
    /// is for each adapter to embed its wrapped base layer through
    /// <c>ILayerSerializationExtras</c>; until that ships, this fallback
    /// keeps Clone()/DeepCopy() functional for the architecture-only
    /// round-trip cases that don't depend on inner-layer parameter values.
    /// </para>
    /// </remarks>
    private static bool TryCreatePlaceholderInnerLayer<T>(Type pType, out object? placeholder)
    {
        placeholder = null;
        Type denseType = typeof(NeuralNetworks.Layers.DenseLayer<T>);

        object? CreatePlaceholderDense()
        {
            // DenseLayer<T> has two overloads with the same arity differing in
            // their activation type (IActivationFunction vs
            // IVectorActivationFunction); Activator.CreateInstance throws
            // AmbiguousMatchException when handed null for the activation
            // slot. Resolve the unambiguous scalar overload by hand.
            //
            // Output size is 64 (not 1) so wrappers like LoRA adapters that
            // read min(inputSize, outputSize) from the wrapped layer's shape
            // don't reject typical rank defaults (rank=4 etc.). The dense
            // layer's input shape is resolved lazily on first forward, so
            // outputSize is the only ctor arg.
            var ctor = denseType.GetConstructor(new[]
            {
                typeof(int),
                typeof(IActivationFunction<T>),
                typeof(Initialization.IInitializationStrategy<T>),
            });
            var dense = ctor?.Invoke(new object?[] { 64, null, null });
            // Pre-resolve to a 64-input/64-output shape so wrappers can read
            // both dims immediately. Use the layer base's ResolveFromShape if
            // available; otherwise let the layer stay lazy.
            if (dense is NeuralNetworks.Layers.LayerBase<T> lb)
            {
                try { lb.ResolveFromShape(new[] { 64 }); }
                catch { /* lazy-resolve failure is non-fatal — wrapper may still cope */ }
            }
            return dense;
        }

        // ILayer<T> or LayerBase<T> (single layer).
        bool isLayerBase = pType == typeof(NeuralNetworks.Layers.LayerBase<T>);
        bool isILayer = pType.IsGenericType && pType.GetGenericTypeDefinition() == typeof(ILayer<>) && pType.GetGenericArguments()[0] == typeof(T);
        if (isLayerBase || isILayer)
        {
            placeholder = CreatePlaceholderDense();
            // Surface the placeholder usage at Trace level so callers can
            // detect that the reconstructed adapter doesn't have its
            // original wrapped layer. Issue #1235 follow-up will replace
            // this with proper ILayerSerializationExtras round-trip.
            System.Diagnostics.Trace.TraceWarning(
                $"DeserializationHelper.TryCreatePlaceholderInnerLayer: " +
                $"injected DenseLayer<T> placeholder for ctor parameter of type {pType.Name}; " +
                $"reconstructed layer is NOT semantically equivalent to the original (wrapped " +
                $"layer parameters were not round-tripped). Tracked under issue #1235.");
            return placeholder is not null;
        }

        // ILayer<T>[] (array of layers).
        if (pType.IsArray && pType.GetElementType() is Type elem
            && elem.IsGenericType && elem.GetGenericTypeDefinition() == typeof(ILayer<>)
            && elem.GetGenericArguments()[0] == typeof(T))
        {
            var instance = CreatePlaceholderDense();
            var arr = Array.CreateInstance(elem, 1);
            arr.SetValue(instance, 0);
            placeholder = arr;
            return true;
        }

        // List<ILayer<T>> / IEnumerable<ILayer<T>> / IList<ILayer<T>>.
        if (pType.IsGenericType)
        {
            var def = pType.GetGenericTypeDefinition();
            var ga = pType.GetGenericArguments();
            if (ga.Length == 1 && ga[0].IsGenericType
                && ga[0].GetGenericTypeDefinition() == typeof(ILayer<>)
                && ga[0].GetGenericArguments()[0] == typeof(T))
            {
                if (def == typeof(System.Collections.Generic.List<>)
                    || def == typeof(System.Collections.Generic.IList<>)
                    || def == typeof(System.Collections.Generic.IEnumerable<>)
                    || def == typeof(System.Collections.Generic.IReadOnlyList<>)
                    || def == typeof(System.Collections.Generic.IReadOnlyCollection<>)
                    || def == typeof(System.Collections.Generic.ICollection<>))
                {
                    var listType = typeof(System.Collections.Generic.List<>).MakeGenericType(ga[0]);
                    var list = Activator.CreateInstance(listType);
                    var addMethod = listType.GetMethod("Add");
                    var instance = CreatePlaceholderDense();
                    addMethod?.Invoke(list, new[] { instance });
                    placeholder = list;
                    return true;
                }
            }
        }

        return false;
    }

    /// <summary>Sensible-default lookup for double-typed ML hyperparameters
    /// — analog of <see cref="TryDefaultMlIntHyperparameter"/>.</summary>
    private static double? TryDefaultMlDoubleHyperparameter(string pNameLower)
    {
        if (pNameLower.Contains("epsilon") || pNameLower == "eps") return 1e-5;
        if (pNameLower.Contains("dropout") || pNameLower.Contains("dropoutrate")) return 0.0;
        if (pNameLower == "alpha" || pNameLower.Contains("weightalpha") || pNameLower.Contains("activationalpha")) return 1.0;
        if (pNameLower.Contains("momentum") || pNameLower.Contains("decay")) return 0.9;
        if (pNameLower.Contains("threshold") || pNameLower.Contains("anomalythreshold")) return 0.5;
        if (pNameLower.Contains("smoothingfactor")) return 0.1;
        if (pNameLower.Contains("temperature")) return 1.0;
        if (pNameLower.Contains("theta")) return 10000.0;
        if (pNameLower.Contains("learningrateratio")) return 1.0;
        if (pNameLower.Contains("rankinitscale") || pNameLower == "scale") return 1.0;
        if (pNameLower.Contains("sparsethreshold") || pNameLower.Contains("deltascaling")) return 0.0;
        // [0,1)-range hyperparameters: pruning thresholds, EMA factors,
        // momentum factors. AdaLoRA / HRA / DeltaLoRA validate these.
        if (pNameLower.Contains("sparsityratio") || pNameLower.Contains("rankpruningthreshold")
            || pNameLower.Contains("momentumfactor") || pNameLower.Contains("importancescoreema")
            || pNameLower.Contains("importanceema")) return 0.5;
        if (pNameLower.Contains("searchradius") || pNameLower.Contains("radii")) return 1.0;
        if (pNameLower.Contains("bnmomentum")) return 0.99;
        if (pNameLower.Contains("density")) return 0.1;
        if (pNameLower.Contains("regularization")) return 0.0;
        if (pNameLower.Contains("spectralradius")) return 0.9;
        return null;
    }

    private static int ResolveDefaultHeadCount(int embeddingDimension)
    {
        // Conservative but practical default: prefer common head counts if divisible, otherwise fall back to 1.
        foreach (var candidate in new[] { 8, 4, 16, 12, 6, 2, 1 })
        {
            if (candidate > 0 && embeddingDimension % candidate == 0)
            {
                return candidate;
            }
        }
        return 1;
    }

    /// <summary>
    /// Reflection-driven constructor matcher used as the universal fallback
    /// when no dedicated branch exists for a layer. Walks every public
    /// constructor, classifies how each parameter would be resolved from
    /// (inputShape, outputShape, additionalParams, default values),
    /// computes a per-ctor score weighted toward exact-metadata matches,
    /// and invokes the highest-scoring constructor whose parameters can
    /// all be filled. Returns null if no constructor can be filled —
    /// caller falls back to the legacy (int[]) path or throws.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>Scoring (#1239):</b> previously this matcher ordered constructors
    /// by descending arity and picked the first one that fully resolved.
    /// That heuristic let a broad overload accepting our heuristic /
    /// defaulted arguments beat a narrower overload whose parameters
    /// would have been an exact metadata match — purely because it had
    /// more parameters. The new score ranks candidates by:
    /// </para>
    /// <list type="number">
    ///   <item><b>Metadata matches × 1000</b> — the parameter's name was
    ///     a direct hit in <c>additionalParams</c>. Highest weight because
    ///     the user explicitly persisted that exact value at serialize time.</item>
    ///   <item><b>Shape-derived matches × 100</b> — the parameter's name
    ///     pattern (<c>input*</c> / <c>output*</c> / <c>sequenceLength</c> /
    ///     <c>modelDimension</c> / etc.) let us derive its value from
    ///     <c>inputShape</c> or <c>outputShape</c>. Less authoritative
    ///     than metadata but still informed by the layer's runtime shape.</item>
    ///   <item><b>Default fallback × 0</b> — framework default value, ML-
    ///     domain hyperparameter default, or hardcoded safe fallback.
    ///     These contribute nothing to the score so a ctor with all-defaults
    ///     never beats a ctor with even a single metadata hit.</item>
    ///   <item><b>Arity tie-break</b> — parameter count adds 1 per param,
    ///     so when two ctors are otherwise tied the longer one wins
    ///     (preserves the prior heuristic for layers without metadata).</item>
    /// </list>
    /// <para>
    /// Constructors are scored without invoking, sorted by descending score,
    /// then attempted in order. First successful invoke wins. Failed invokes
    /// are logged via <c>Trace.TraceWarning</c> and don't count against the
    /// score (any ctor whose resolved args don't satisfy a runtime
    /// precondition gets skipped, and the next-best score is tried).
    /// </para>
    /// </remarks>
    /// <remarks>
    /// <para>
    /// Naming conventions used to map parameters from shape arrays:
    /// </para>
    /// <list type="bullet">
    ///   <item><c>int</c> parameters whose name contains "input" / "feature" / "in" / "size" / "dim" / "channel" / "vocab" / "embedding" → first try <c>additionalParams</c>; fall back to <c>inputShape[0]</c> or <c>inputShape[^1]</c>.</item>
    ///   <item><c>int</c> parameters whose name contains "output" / "out" → first try <c>additionalParams</c>; fall back to <c>outputShape[0]</c> or <c>outputShape[^1]</c>.</item>
    ///   <item><c>int[]</c> parameters named like inputShape / outputShape → use the corresponding array directly; otherwise look up in <c>additionalParams</c>.</item>
    ///   <item><c>bool</c> / <c>double</c> / <c>float</c> / <c>string</c> / <c>enum</c> — look up in <c>additionalParams</c> by parameter-name (capitalised first letter); fall back to default value if available.</item>
    ///   <item><c>IActivationFunction&lt;T&gt;</c> / <c>IVectorActivationFunction&lt;T&gt;</c> — restored via <see cref="TryRestoreActivation{T}"/> (already used by the explicit branches).</item>
    ///   <item>Other reference types — default value if available, otherwise <c>null</c>.</item>
    /// </list>
    /// </remarks>
    private static object? TryConstructByMatchingMetadata<T>(
        Type type,
        int[] inputShape,
        int[] outputShape,
        Dictionary<string, object>? additionalParams,
        string layerType)
    {
        var ctors = type.GetConstructors();

        // Score each ctor without invoking. We accumulate a candidate list
        // of (score, ctor, args) for every constructor whose parameters
        // are all resolvable, then sort by descending score and try
        // invokes in order. Pre-#1239 this loop just returned the first
        // fully-resolvable ctor in descending-arity order, which let
        // a 6-param all-defaults ctor beat a 4-param all-metadata-matched
        // ctor purely on arity.
        var candidates = new List<(int score, ConstructorInfo ctor, object?[] args, int arity, string sig)>();

        foreach (var ctor in ctors)
        {
            var parameters = ctor.GetParameters();
            var args = new object?[parameters.Length];
            int metadataMatches = 0;
            int shapeMatches = 0;
            bool allResolved = true;

            for (int pi = 0; pi < parameters.Length; pi++)
            {
                var p = parameters[pi];
                var pType = p.ParameterType;
                string pName = p.Name ?? string.Empty;
                string pNameLower = pName.ToLowerInvariant();
                string capName = pName.Length == 0
                    ? string.Empty
                    : char.ToUpperInvariant(pName[0]) + pName.Substring(1);

                // 1. int-array parameters
                if (pType == typeof(int[]))
                {
                    var arr = TryGetIntArray(additionalParams, capName);
                    if (arr is not null) { args[pi] = arr; metadataMatches++; continue; }
                    if (pNameLower.Contains("input") && pNameLower.Contains("shape")) { args[pi] = inputShape; shapeMatches++; continue; }
                    if (pNameLower.Contains("output") && pNameLower.Contains("shape")) { args[pi] = outputShape; shapeMatches++; continue; }
                    if (pNameLower.Contains("input")) { args[pi] = inputShape; shapeMatches++; continue; }
                    if (pNameLower.Contains("output")) { args[pi] = outputShape; shapeMatches++; continue; }
                    if (p.HasDefaultValue) { args[pi] = p.DefaultValue; continue; }
                    // Safe fallback: a single-element array. Used by params like
                    // padding (PaddingLayer), cropTop/Bottom/Left/Right
                    // (CroppingLayer), spatialDimensions (FourierLayer),
                    // patchSizes (KairosMultiSizePatchLayer), activeRanks
                    // (DyLoRAAdapter), mlpDimensions (SetAbstractionLayer).
                    // Real Clone() always supplies these via metadata; this
                    // path only fires on metadata-less reconstruction.
                    args[pi] = new int[] { 1 };
                    continue;
                }

                // 1b. double[] parameters — e.g. SetAbstractionLayer's multi-scale radii. Without
                // this arm the matcher had no case for the type and fell through to the generic
                // fallback, so the constructor could never be satisfied from metadata.
                if (pType == typeof(double[]))
                {
                    var darr = TryGetDoubleArray(additionalParams, capName);
                    if (darr is not null) { args[pi] = darr; metadataMatches++; continue; }
                    if (p.HasDefaultValue) { args[pi] = p.DefaultValue; continue; }
                    // NO INVENTED VALUE. This used to substitute new double[] { 1.0 }, which for
                    // SetAbstractionLayer is the multi-scale RADII -- they select neighbourhoods, so a
                    // made-up value makes a restored model produce different results from the one that
                    // was saved, silently and with a successful-looking load. With no metadata and no
                    // constructor default there is nothing to restore from, so the constructor is left
                    // unresolved and the matcher moves on to another one or reports the payload
                    // incomplete -- the same signal every other unsatisfiable parameter raises.
                    allResolved = false; break;
                }

                // 2. int parameters
                if (pType == typeof(int))
                {
                    var v = TryGetInt(additionalParams, capName);
                    if (v.HasValue) { args[pi] = v.Value; metadataMatches++; continue; }
                    // Common transformer naming
                    if (pNameLower == "sequencelength" && inputShape.Length > 0) { args[pi] = inputShape[0]; shapeMatches++; continue; }
                    if (pNameLower == "modeldimension" && inputShape.Length > 1) { args[pi] = inputShape[1]; shapeMatches++; continue; }
                    bool inputish = pNameLower.Contains("input") || pNameLower.Contains("feature") || pNameLower.Contains("vocab")
                        || pNameLower.Contains("embedding") || pNameLower == "size" || pNameLower == "indim" || pNameLower == "infeatures"
                        || pNameLower.Contains("inputchannel") || pNameLower.Contains("inchannel");
                    bool outputish = pNameLower.Contains("output") || pNameLower == "outdim" || pNameLower == "outfeatures"
                        || pNameLower.Contains("outputchannel") || pNameLower.Contains("outchannel") || pNameLower == "numclass";
                    if (inputish && inputShape.Length > 0) { args[pi] = inputShape[^1]; shapeMatches++; continue; }
                    if (outputish && outputShape.Length > 0) { args[pi] = outputShape[^1]; shapeMatches++; continue; }
                    // ML-domain defaults take priority over any compiler-supplied
                    // default value, because divisibility constraints across
                    // hyperparameters (channels divisible by numHeads, etc.)
                    // commonly invalidate the constructor's per-parameter
                    // defaults when only one of the two is overridden. Defaults
                    // here are chosen to satisfy common cross-parameter
                    // constraints (channels=64 divides 1/2/4/8/16/32/64 head
                    // counts; embeddingDim=64 likewise).
                    var hpDefault = TryDefaultMlIntHyperparameter(pNameLower);
                    if (hpDefault.HasValue) { args[pi] = hpDefault.Value; continue; }
                    if (p.HasDefaultValue) { args[pi] = p.DefaultValue; continue; }
                    allResolved = false; break;
                }

                // 3. bool / double / float / string parameters
                if (pType == typeof(bool))
                {
                    var v = TryGetBool(additionalParams, capName);
                    if (v.HasValue) { args[pi] = v.Value; metadataMatches++; continue; }
                    if (p.HasDefaultValue) { args[pi] = p.DefaultValue; continue; }
                    // Safe default: false. Most ML bool hyperparameters
                    // (freezeBaseLayer, useBias, useFlashAttention, causal,
                    // useDoubleQuantization, etc.) default to false in their
                    // declared constructors, and false is the conservative
                    // round-trip choice when metadata is absent.
                    args[pi] = false;
                    continue;
                }
                if (pType == typeof(double))
                {
                    var v = TryGetDouble(additionalParams, capName);
                    if (v.HasValue) { args[pi] = v.Value; metadataMatches++; continue; }
                    var hpDefault = TryDefaultMlDoubleHyperparameter(pNameLower);
                    if (hpDefault.HasValue) { args[pi] = hpDefault.Value; continue; }
                    if (p.HasDefaultValue) { args[pi] = p.DefaultValue; continue; }
                    args[pi] = 0.0;  // safe metadata-less fallback
                    continue;
                }
                if (pType == typeof(float))
                {
                    var v = TryGetDouble(additionalParams, capName);
                    if (v.HasValue) { args[pi] = (float)v.Value; metadataMatches++; continue; }
                    var hpDefault = TryDefaultMlDoubleHyperparameter(pNameLower);
                    if (hpDefault.HasValue) { args[pi] = (float)hpDefault.Value; continue; }
                    if (p.HasDefaultValue) { args[pi] = p.DefaultValue; continue; }
                    args[pi] = 0.0f;
                    continue;
                }
                if (pType == typeof(string))
                {
                    if (additionalParams != null && additionalParams.TryGetValue(capName, out var sv) && sv is string s) { args[pi] = s; metadataMatches++; continue; }
                    if (p.HasDefaultValue) { args[pi] = p.DefaultValue; continue; }
                    args[pi] = string.Empty;
                    continue;
                }

                // 4. enum parameters — look up by name, parse string (GetMetadata persists enum.ToString())
                if (pType.IsEnum)
                {
                    // .NET Framework 4.7.1 doesn't expose the non-generic
                    // Enum.TryParse(Type, ...) overload, so we route through
                    // Enum.Parse with try/catch to keep both targets happy.
                    // Already-typed enum values (rare but possible) pass
                    // through directly; strings get parsed.
                    if (additionalParams != null && additionalParams.TryGetValue(capName, out var ev) && ev is not null)
                    {
                        if (ev.GetType() == pType)
                        {
                            args[pi] = ev; metadataMatches++; continue;
                        }
                        if (ev is string es)
                        {
                            try
                            {
                                args[pi] = Enum.Parse(pType, es);
                                metadataMatches++;
                                continue;
                            }
                            catch (ArgumentException)
                            {
                                // Fall through to default-value / unresolved
                                // path so the matcher tries the next ctor
                                // overload instead of crashing here.
                            }
                        }
                    }
                    if (p.HasDefaultValue) { args[pi] = p.DefaultValue; continue; }
                    allResolved = false; break;
                }

                // 5. activation functions — reuse the existing restorer
                bool isScalarAct = pType.IsGenericType && pType.GetGenericTypeDefinition() == typeof(IActivationFunction<>);
                bool isVectorAct = pType.IsGenericType && pType.GetGenericTypeDefinition() == typeof(IVectorActivationFunction<>);
                if (isScalarAct || isVectorAct)
                {
                    var act = TryRestoreActivation<T>(additionalParams);
                    if (act != null && pType.IsAssignableFrom(act.GetType())) { args[pi] = act; metadataMatches++; continue; }
                    if (p.HasDefaultValue) { args[pi] = p.DefaultValue; continue; }
                    if (!pType.IsValueType) { args[pi] = null; continue; }  // most activation params are nullable interface refs
                    allResolved = false; break;
                }

                // 6. IEngine — use the ambient process engine.
                if (pType == typeof(AiDotNet.Tensors.Engines.IEngine))
                {
                    args[pi] = AiDotNet.Tensors.Engines.AiDotNetEngine.Current;
                    continue;
                }

                // 7. int[][] (jagged arrays for AddLayer, MultiplyLayer,
                //    ConcatenateLayer "inputShapes") — try metadata, fall back
                //    to a two-element jagged wrap of inputShape (most binary
                //    composite layers expect at least two input shapes).
                if (pType == typeof(int[][]))
                {
                    // Parses the serialized "1,2;3,4" form as well as an already-typed int[][], so a
                    // jagged argument survives a string-metadata round-trip instead of falling
                    // through to the shape-derived placeholder below.
                    var jarr = TryGetIntJagged(additionalParams, capName);
                    if (jarr is not null)
                    {
                        args[pi] = jarr;
                        metadataMatches++;
                        continue;
                    }
                    args[pi] = new int[][] { inputShape, inputShape };
                    continue;
                }

                // 8. ILayer<T> / LayerBase<T> / single-base-layer references —
                //    used by LoRA/PEFT adapters, BidirectionalLayer,
                //    SpectralNormalizationLayer, TimeDistributedLayer.
                //    Per-adapter round-trip via LoRAAdapterBase.GetMetadata
                //    (issue #1239): InnerLayerTypeName / InnerLayerInputShape
                //    / InnerLayerOutputShape lets the deser path reconstruct
                //    the actual wrapped layer instead of a placeholder. Falls
                //    back to the DenseLayer<T> placeholder for legacy
                //    networks serialized before that metadata existed —
                //    those reconstructions are NOT semantically equivalent
                //    (only the wrapper's structural metadata round-trips).
                bool isSingleLayerParam = pType == typeof(NeuralNetworks.Layers.LayerBase<T>)
                    || (pType.IsGenericType
                        && pType.GetGenericTypeDefinition() == typeof(ILayer<>)
                        && pType.GetGenericArguments()[0] == typeof(T));
                if (isSingleLayerParam)
                {
                    var fromMeta = TryConstructInnerLayerFromMetadata<T>(additionalParams);
                    if (fromMeta is not null)
                    {
                        args[pi] = fromMeta;
                        metadataMatches++;
                        continue;
                    }
                }
                if (TryCreatePlaceholderInnerLayer<T>(pType, out var placeholderInner))
                {
                    args[pi] = placeholderInner;
                    continue;
                }

                // 8b. Required unary tensor transform (e.g. LambdaLayer<T> forwardFunction when reconstructed
                //     from shapes only in DeserializationFallbackHorizontalIssue1235Tests; real Clone/Deserialize
                //     routes through LayerStateGenerator's persisted program/expression factory first).
                if (pType == typeof(Func<Tensor<T>, Tensor<T>>))
                {
                    if (additionalParams != null
                        && (additionalParams.TryGetValue(pName, out var fnObj) || additionalParams.TryGetValue(capName, out fnObj))
                        && fnObj is Func<Tensor<T>, Tensor<T>> fn)
                    {
                        args[pi] = fn;
                        metadataMatches++;
                        continue;
                    }
                    if (p.HasDefaultValue) { args[pi] = p.DefaultValue; continue; }
                    args[pi] = (Func<Tensor<T>, Tensor<T>>)(static x => x);
                    continue;
                }

                // 9. other reference types — default value or null. Reject value
                // types we don't know how to fill (otherwise we'd hand the ctor
                // a default(T) that probably violates a precondition).
                if (p.HasDefaultValue) { args[pi] = p.DefaultValue; continue; }
                if (!pType.IsValueType) { args[pi] = null; continue; }
                allResolved = false; break;
            }

            if (allResolved)
            {
                // Score formula (#1239 — see method docstring): metadata
                // hits dominate (×1000), shape-derived hits secondary
                // (×100), arity tie-breaks (+1 per param). Defaults
                // contribute 0 so a ctor with all-defaults can never beat
                // a ctor with even a single metadata hit.
                int score = (metadataMatches * 1000) + (shapeMatches * 100) + parameters.Length;
                // Capture parameter-type FullName signature as the final
                // tie-break key. List<T>.Sort is not guaranteed stable, so
                // when (score, arity) collide (e.g., two overloads of the
                // same arity differing only by IActivationFunction<T> vs
                // IInitializationStrategy<T>) we need a deterministic key
                // to make ctor selection reproducible across runs. Sorting
                // signatures lexicographically gives us cross-process /
                // cross-machine determinism that depends only on the
                // type's metadata, not on reflection iteration order.
                // Use AssemblyQualifiedName when available so two types
                // sharing a simple name in different assemblies (e.g. an
                // internal `MyLayer` in two assemblies linked together)
                // can't collide on the tie-break and silently switch
                // ctor selection. FullName drops the assembly identity
                // and Name additionally drops the namespace — both
                // weaker. ToString() is the deterministic fallback for
                // open generic parameters / dynamic types where AQN
                // returns null.
                string sig = string.Join(",",
                    parameters.Select(p => p.ParameterType.AssemblyQualifiedName ?? p.ParameterType.ToString()));
                candidates.Add((score, ctor, args, parameters.Length, sig));
            }
        }

        // Sort by descending score, then by parameter-type signature
        // ascending. Score already incorporates arity (+1 per parameter
        // in the score formula), so a separate arity tie-break would be
        // redundant — when scores tie, arities tie too. The signature
        // key turns an unstable tie-break into a deterministic one for
        // the case of two same-arity overloads differing only by
        // parameter type (e.g. IActivationFunction<T> vs
        // IInitializationStrategy<T>) — see the candidates.Add call
        // above for the rationale.
        candidates.Sort((a, b) =>
        {
            int byScore = b.score.CompareTo(a.score);
            if (byScore != 0) return byScore;
            return string.CompareOrdinal(a.sig, b.sig);
        });

        foreach (var (_, ctor, args, _, _) in candidates)
        {
            try { return ctor.Invoke(args); }
            catch (Exception ex)
            {
                // Best-effort matcher: any failure means this constructor
                // didn't accept our resolved args — try the next-best score.
                // Trace the rejection so a missing fallback default in
                // TryDefaultMlIntHyperparameter / TryDefaultMlDouble-
                // Hyperparameter is debuggable when reconstruction fails
                // downstream with no breadcrumb back to here.
                System.Diagnostics.Trace.TraceWarning(
                    $"DeserializationHelper.TryConstructByMatchingMetadata: " +
                    $"ctor {ctor} for {type.Name} rejected our resolved args: " +
                    $"{(ex is TargetInvocationException tie ? tie.InnerException?.Message : ex.Message)}");
            }
        }

        return null;
    }

    /// <summary>
    /// Deserializes and creates an instance of an interface based on the type name read from a BinaryReader.
    /// </summary>
    /// <typeparam name="TInterface">The interface type to deserialize.</typeparam>
    /// <param name="reader">The BinaryReader to read the type name from.</param>
    /// <returns>An instance of the deserialized interface, or null if no type name was provided.</returns>
    /// <exception cref="InvalidOperationException">Thrown when the type cannot be found or instantiated.</exception>
    public static TInterface? DeserializeInterface<TInterface>(BinaryReader reader) where TInterface : class
    {
        string typeName = reader.ReadString();
        if (string.IsNullOrEmpty(typeName))
        {
            return null;
        }

        Type? type = Type.GetType(typeName);
        if (type == null)
        {
            throw new InvalidOperationException($"Cannot find type {typeName}");
        }

        if (!typeof(TInterface).IsAssignableFrom(type))
        {
            throw new InvalidOperationException($"Type {typeName} does not implement interface {typeof(TInterface).Name}");
        }

        try
        {
            return (TInterface?)Activator.CreateInstance(type)
                ?? throw new InvalidOperationException($"Failed to create instance of type {typeName}");
        }
        catch (MissingMethodException)
        {
            // Some implementations require constructor arguments.
            // Treat them as optional on deserialization and let callers provide sensible defaults.
            return null;
        }
        catch (TargetInvocationException ex) when (ex.InnerException is MissingMethodException)
        {
            // Same as above: no parameterless ctor available.
            return null;
        }
        catch (Exception ex)
        {
            throw new InvalidOperationException($"Failed to instantiate type {typeName}", ex);
        }
    }
}
