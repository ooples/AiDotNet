using System.Globalization;
using System.Collections;
using System.Collections.Concurrent;
using System.Reflection;

namespace AiDotNet.Serialization;

/// <summary>
/// The saved constructor state of a single layer, as read back at deserialization time.
/// </summary>
/// <remarks>
/// <para>
/// Generated factories built from <see cref="AiDotNet.Attributes.LayerStateAttribute"/> read their
/// constructor arguments through this type. Every accessor throws a message naming the layer, the
/// key and the keys that <i>were</i> present when a value is missing or unparseable, because the
/// alternative — silently substituting a default — is how a restored layer ends up quietly the wrong
/// size and only fails much later in a numeric comparison.
/// </para>
/// <para>
/// Lookup is case-insensitive so that generated readers keyed on a camelCase parameter name find the
/// PascalCase keys existing hand-written <c>GetMetadata</c> overrides already write.
/// </para>
/// </remarks>
public readonly struct LayerStateBag
{
    private const string LayerObjectPrefix = "aidotnet-layer-v1:";

    // The same payload without the parameter values, for a layer whose values the network's file has after the
    // description (see NestedLayerValues).
    private const string LayerWithoutValuesPrefix = "aidotnet-layer-v2:";
    private const string LayerCollectionPrefix = "aidotnet-layer-list-v1:";

    // An element of a layer collection that is the SAME instance as an earlier element (tied weights, e.g.
    // Zamba's one attention block reused at every attention position) is written as this prefix plus the
    // earlier index, so the rebuilt collection shares one instance instead of untying it into copies.
    private const string LayerCollectionBackReferencePrefix = "aidotnet-layer-ref-v1:";
    private readonly Dictionary<string, object>? _values;
    private readonly string _layerName;

    /// <summary>Creates a bag over the metadata restored for a layer.</summary>
    /// <param name="values">The saved metadata, or <c>null</c> when none was stored.</param>
    /// <param name="layerName">The layer type name, used only to make failures legible.</param>
    public LayerStateBag(Dictionary<string, object>? values, string layerName)
    {
        if (values is null)
        {
            _values = null;
        }
        else
        {
            // Copied entry by entry rather than through the copy constructor: a layer that also
            // hand-writes GetMetadata records the same value under its own casing ("DropoutRate"
            // beside the generated "dropoutRate"), and the copy constructor treats those as a
            // duplicate key and throws. Both hold the same value, so last one wins.
            _values = new Dictionary<string, object>(values.Count, StringComparer.OrdinalIgnoreCase);
            foreach (var kvp in values)
            {
                _values[kvp.Key] = kvp.Value;
            }
        }

        _layerName = layerName;
    }

    /// <summary>The layer type name this state belongs to.</summary>
    public string LayerName => _layerName;

    /// <summary><c>true</c> when every one of <paramref name="keys"/> is present.</summary>
    /// <param name="keys">The metadata keys a rebuild requires.</param>
    /// <returns><c>true</c> when all are present.</returns>
    /// <remarks>
    /// Guards against rebuilding a layer from state that belongs to something else. A wrapper such
    /// as <c>BidirectionalLayer</c> reconstructs its inner layer recursively and passes ITS OWN
    /// metadata down, so a factory keyed on the inner layer's parameter names can be handed a
    /// dictionary that never described it. Reporting "not mine" lets the caller fall back to the
    /// shape-derived path that has always handled the recursive case.
    /// </remarks>
    public bool HasAll(params string[] keys)
    {
        foreach (var key in keys)
        {
            if (!Has(key)) return false;
        }
        return true;
    }

    /// <summary><c>true</c> when a value is present for <paramref name="key"/>.</summary>
    public bool Has(string key) => TryRaw(key, out _);

    internal bool TryGetRaw(string key, [System.Diagnostics.CodeAnalysis.NotNullWhen(true)] out object? value) => TryRaw(key, out value);

    // [NotNullWhen(true)] states the contract the body already keeps: value is non-null on
    // every true return. Without it each caller sees object? and needs its own suppression,
    // which is how `null!` spreads outward from one place that knew better.
    private bool TryRaw(string key, [System.Diagnostics.CodeAnalysis.NotNullWhen(true)] out object? value)
    {
        value = null;
        if (_values is null || !_values.TryGetValue(key, out var v) || v is null) return false;
        value = v;
        return true;
    }

    private string Describe()
        => _values is null || _values.Count == 0
            ? "no metadata was saved for this layer at all"
            : "saved keys were: " + string.Join(", ", _values.Keys.OrderBy(k => k, StringComparer.Ordinal));

    private InvalidOperationException Missing(string key, string wanted)
        => new(
            $"Cannot rebuild {_layerName}: its constructor needs '{key}' ({wanted}), but {Describe()}. " +
            "This value is written at save time by the generated GetMetadata override for parameters " +
            "marked [LayerState]. A payload saved before that parameter was marked will not contain it.");

    /// <summary>Reads the tagged payload used for nullable construction state.</summary>
    /// <remarks>
    /// New values use <c>n:</c> for null and <c>v:</c> before a present value. Untagged text is
    /// accepted as the legacy non-null representation, so packages produced before nullable state
    /// support remain readable.
    /// </remarks>
    private string? NullableText(string key, string wanted)
    {
        if (!TryRaw(key, out var value)) throw Missing(key, wanted);
        string text = AsText(value);
        if (string.Equals(text, "n:", StringComparison.Ordinal)) return null;
        return text.StartsWith("v:", StringComparison.Ordinal) ? text.Substring(2) : text;
    }

    /// <summary>Reads a required 32-bit integer.</summary>
    /// <param name="key">The metadata key.</param>
    /// <returns>The stored value.</returns>
    public int Int32(string key)
    {
        if (!TryRaw(key, out var v)) throw Missing(key, "an integer");
        if (v is int i) return i;
        if (v is long l && l >= int.MinValue && l <= int.MaxValue) return (int)l;
        if (int.TryParse(AsText(v), NumberStyles.Integer, CultureInfo.InvariantCulture, out var p)) return p;
        throw Unparseable(key, v, "an integer");
    }

    /// <summary>Reads a 32-bit integer, or <paramref name="fallback"/> when it was not saved.</summary>
    /// <param name="key">The metadata key.</param>
    /// <param name="fallback">Value to use when the key is absent.</param>
    /// <returns>The stored value, or the fallback.</returns>
    public int Int32(string key, int fallback) => Has(key) ? Int32(key) : fallback;

    /// <summary>Reads a nullable 32-bit integer while preserving an explicitly saved null.</summary>
    public int? NullableInt32(string key)
    {
        string? text = NullableText(key, "an integer or null");
        if (text is null) return null;
        if (int.TryParse(text, NumberStyles.Integer, CultureInfo.InvariantCulture, out int value)) return value;
        throw Unparseable(key, text, "an integer or null");
    }

    /// <summary>Reads a required 64-bit integer.</summary>
    /// <param name="key">The metadata key.</param>
    /// <returns>The stored value.</returns>
    public long Int64(string key)
    {
        if (!TryRaw(key, out var v)) throw Missing(key, "an integer");
        if (v is long l) return l;
        if (v is int i) return i;
        if (long.TryParse(AsText(v), NumberStyles.Integer, CultureInfo.InvariantCulture, out var p)) return p;
        throw Unparseable(key, v, "an integer");
    }

    /// <summary>Reads a nullable 64-bit integer while preserving an explicitly saved null.</summary>
    public long? NullableInt64(string key)
    {
        string? text = NullableText(key, "an integer or null");
        if (text is null) return null;
        if (long.TryParse(text, NumberStyles.Integer, CultureInfo.InvariantCulture, out long value)) return value;
        throw Unparseable(key, text, "an integer or null");
    }

    /// <summary>Reads a required double.</summary>
    /// <param name="key">The metadata key.</param>
    /// <returns>The stored value.</returns>
    public double Double(string key)
    {
        if (!TryRaw(key, out var v)) throw Missing(key, "a number");
        if (v is double d) return d;
        if (v is float f) return f;
        if (double.TryParse(AsText(v), NumberStyles.Float, CultureInfo.InvariantCulture, out var p)) return p;
        throw Unparseable(key, v, "a number");
    }

    /// <summary>Reads a double, or <paramref name="fallback"/> when it was not saved.</summary>
    /// <param name="key">The metadata key.</param>
    /// <param name="fallback">Value to use when the key is absent.</param>
    /// <returns>The stored value, or the fallback.</returns>
    public double Double(string key, double fallback) => Has(key) ? Double(key) : fallback;

    /// <summary>Reads a nullable double while preserving an explicitly saved null.</summary>
    public double? NullableDouble(string key)
    {
        string? text = NullableText(key, "a number or null");
        if (text is null) return null;
        if (double.TryParse(text, NumberStyles.Float, CultureInfo.InvariantCulture, out double value)) return value;
        throw Unparseable(key, text, "a number or null");
    }

    /// <summary>Reads a required single-precision float.</summary>
    /// <param name="key">The metadata key.</param>
    /// <returns>The stored value.</returns>
    public float Single(string key) => (float)Double(key);

    /// <summary>Reads a nullable single-precision value while preserving an explicitly saved null.</summary>
    public float? NullableSingle(string key)
    {
        double? value = NullableDouble(key);
        return value.HasValue ? (float)value.Value : null;
    }

    /// <summary>Reads a required boolean.</summary>
    /// <param name="key">The metadata key.</param>
    /// <returns>The stored value.</returns>
    public bool Boolean(string key)
    {
        if (!TryRaw(key, out var v)) throw Missing(key, "true or false");
        if (v is bool b) return b;
        if (bool.TryParse(AsText(v), out var p)) return p;
        throw Unparseable(key, v, "true or false");
    }

    /// <summary>Reads a boolean, or <paramref name="fallback"/> when it was not saved.</summary>
    /// <param name="key">The metadata key.</param>
    /// <param name="fallback">Value to use when the key is absent.</param>
    /// <returns>The stored value, or the fallback.</returns>
    public bool Boolean(string key, bool fallback) => Has(key) ? Boolean(key) : fallback;

    /// <summary>Reads a nullable boolean while preserving an explicitly saved null.</summary>
    public bool? NullableBoolean(string key)
    {
        string? text = NullableText(key, "true, false, or null");
        if (text is null) return null;
        if (bool.TryParse(text, out bool value)) return value;
        throw Unparseable(key, text, "true, false, or null");
    }

    /// <summary>Reads a required string.</summary>
    /// <param name="key">The metadata key.</param>
    /// <returns>The stored value.</returns>
    public string String(string key)
        => TryRaw(key, out var v) ? AsText(v) : throw Missing(key, "text");

    /// <summary>Reads a string, or <paramref name="fallback"/> when it was not saved.</summary>
    /// <param name="key">The metadata key.</param>
    /// <param name="fallback">Value to use when the key is absent.</param>
    /// <returns>The stored value, or the fallback.</returns>
    public string? String(string key, string? fallback) => Has(key) ? String(key) : fallback;

    /// <summary>Reads nullable text while distinguishing null from the empty string.</summary>
    public string? NullableString(string key) => NullableText(key, "text or null");

    /// <summary>Reads a required enum value.</summary>
    /// <typeparam name="TEnum">The enum type.</typeparam>
    /// <param name="key">The metadata key.</param>
    /// <returns>The stored value.</returns>
    public TEnum Enum<TEnum>(string key) where TEnum : struct, Enum
    {
        if (!TryRaw(key, out var v)) throw Missing(key, $"one of {string.Join("/", System.Enum.GetNames(typeof(TEnum)))}");
        if (v is TEnum e) return e;
        if (System.Enum.TryParse<TEnum>(AsText(v), ignoreCase: true, out var p)) return p;
        throw Unparseable(key, v, $"one of {string.Join("/", System.Enum.GetNames(typeof(TEnum)))}");
    }

    /// <summary>Reads an enum value, or <paramref name="fallback"/> when it was not saved.</summary>
    /// <typeparam name="TEnum">The enum type.</typeparam>
    /// <param name="key">The metadata key.</param>
    /// <param name="fallback">Value to use when the key is absent.</param>
    /// <returns>The stored value, or the fallback.</returns>
    public TEnum Enum<TEnum>(string key, TEnum fallback) where TEnum : struct, Enum
        => Has(key) ? Enum<TEnum>(key) : fallback;

    /// <summary>Reads a nullable enum while preserving an explicitly saved null.</summary>
    public TEnum? NullableEnum<TEnum>(string key) where TEnum : struct, Enum
    {
        string? text = NullableText(key, $"one of {string.Join("/", System.Enum.GetNames(typeof(TEnum)))} or null");
        if (text is null) return null;
        if (System.Enum.TryParse<TEnum>(text, ignoreCase: true, out var value)) return value;
        throw Unparseable(key, text, $"one of {string.Join("/", System.Enum.GetNames(typeof(TEnum)))} or null");
    }

    /// <summary>Reads an array of enum values stored by name.</summary>
    public TEnum[] EnumArray<TEnum>(string key) where TEnum : struct, Enum
    {
        if (!TryRaw(key, out var value)) throw Missing(key, $"a list of {typeof(TEnum).Name} values");
        if (value is TEnum[] typed) return (TEnum[])typed.Clone();

        string text = AsText(value);
        if (text.Length == 0) return [];

        string[] parts = text.Split([','], StringSplitOptions.RemoveEmptyEntries);
        var result = new TEnum[parts.Length];
        for (int i = 0; i < parts.Length; i++)
        {
            if (!System.Enum.TryParse(parts[i], ignoreCase: true, out result[i]))
                throw Unparseable(key, value, $"a list of {typeof(TEnum).Name} values");
        }
        return result;
    }

    /// <summary>Reads a JSON-backed, compile-time-fixed configuration object.</summary>
    public TConfiguration JsonObject<TConfiguration>(string key) where TConfiguration : class
    {
        if (!TryRaw(key, out var value)) throw Missing(key, typeof(TConfiguration).Name);

        // The object-valued in-memory clone channel must not alias mutable configuration. Passing
        // it through the same fixed-type JSON representation used by durable metadata gives both
        // paths identical deep-copy semantics without enabling TypeNameHandling.
        string json = value is TConfiguration configured
            ? Newtonsoft.Json.JsonConvert.SerializeObject(configured)
            : AsText(value);
        try
        {
            return Newtonsoft.Json.JsonConvert.DeserializeObject<TConfiguration>(json)
                ?? throw Missing(key, typeof(TConfiguration).Name);
        }
        catch (Newtonsoft.Json.JsonException ex)
        {
            throw new InvalidOperationException(
                $"Cannot rebuild {_layerName}: '{key}' is not valid {typeof(TConfiguration).Name} JSON.", ex);
        }
    }

    /// <summary>
    /// Reads and independently clones an object supplied through the in-memory construction channel.
    /// </summary>
    /// <remarks>
    /// Used for mutable child collections and tensors that cannot be reduced to a type name without
    /// losing their state. A durable payload containing only that type name fails explicitly rather
    /// than silently substituting the constructor default and changing the layer topology.
    /// </remarks>
    public TObject CloneObject<TObject>(string key) where TObject : class
    {
        if (!TryRaw(key, out var value)) throw Missing(key, typeof(TObject).Name);
        if (typeof(Delegate).IsAssignableFrom(typeof(TObject)) && value is string savedDelegate
            && IsDelegateStateForm(savedDelegate))
        {
            var load = typeof(DelegateState).GetMethod(nameof(DelegateState.Load))
                ?? throw new InvalidOperationException("DelegateState.Load is missing.");
            try
            {
                return load.MakeGenericMethod(typeof(TObject)).Invoke(null, [savedDelegate, _layerName, key]) is TObject rebuilt
                    ? rebuilt
                    : throw new InvalidOperationException(
                        $"Cannot rebuild {_layerName}: delegate '{key}' did not rebuild as {typeof(TObject).Name}.");
            }
            catch (TargetInvocationException ex) when (ex.InnerException is not null)
            {
                // Surface DelegateState's own InvalidOperationException (with its reason), not the reflection wrapper.
                System.Runtime.ExceptionServices.ExceptionDispatchInfo.Capture(ex.InnerException).Throw();
                throw;
            }
        }
        if (value is string text && IsLayerObject(text))
        {
            object restored = RestoreLayerConstructionObject(typeof(TObject), text);
            if (restored is TObject typed) return typed;

            throw new InvalidOperationException(
                $"Cannot rebuild {_layerName}: durable construction object '{key}' restored as "
                + $"{restored.GetType().FullName}, which is not assignable to {typeof(TObject).FullName}.");
        }
        if (value is string collectionText
            && collectionText.StartsWith(LayerCollectionPrefix, StringComparison.Ordinal))
        {
            object restored = RestoreLayerConstructionCollection(
                typeof(TObject), collectionText.Substring(LayerCollectionPrefix.Length));
            if (restored is TObject typed) return typed;

            throw new InvalidOperationException(
                $"Cannot rebuild {_layerName}: durable construction collection '{key}' restored as "
                + $"{restored.GetType().FullName}, which is not assignable to {typeof(TObject).FullName}.");
        }

        if (value is not TObject configured)
        {
            throw new InvalidOperationException(
                $"Cannot rebuild {_layerName}: '{key}' is a live {typeof(TObject).Name} construction "
                + "object and the durable payload contains only its type description. Substituting "
                + "the constructor default would change parameter ownership or layer topology.");
        }

        return (TObject)CloneConstructionObject(
            configured,
            new Dictionary<object, object>(ConstructionReferenceComparer.Instance));
    }

    /// <summary>
    /// Formats a delegate-typed construction value for layer metadata through <see cref="DelegateState"/>: a
    /// <c>Func&lt;Tensor&lt;T&gt;, Tensor&lt;T&gt;&gt;</c> written in engine ops is traced into a portable tensor program at the
    /// layer's input shape; anything else keeps the legacy type
    /// description, which a durable load rejects.
    /// </summary>
    public static string FormatDelegate(Delegate? value, int[]? inputShape)
    {
        if (value is null) return string.Empty;
        var saved = DelegateState.Save(value, inputShape);
        // Only a tensor program is persisted (see IsDelegateStateForm: a model file never names a method to bind).
        // Anything else keeps the legacy type description, which the in-memory clone channel ignores and a durable
        // load rejects with the reason.
        return saved.StartsWith(DelegateState.ProgramScheme, StringComparison.Ordinal) ? saved : FormatCloneObject(value);
    }

    // Only the forms that are safe by construction are activated from a model file: a tensor program (replay binds
    // only to AiDotNet.Tensors' generated engine-op catalog) or a legacy graph (translated to engine ops). A method
    // reference would name an assembly and method to load from file data, which a model file must never be able to do.
    private static bool IsDelegateStateForm(string saved) =>
        saved.StartsWith(DelegateState.ProgramScheme, StringComparison.Ordinal)
        || saved.StartsWith(DelegateState.GraphScheme, StringComparison.Ordinal);

    /// <summary>
    /// Formats an owned construction object for layer metadata.
    /// </summary>
    /// <remarks>
    /// Layer objects use a registry-checked binary payload containing their generated construction
    /// metadata and complete layer state. Delegates go through <see cref="FormatDelegate"/> instead. Other
    /// construction objects retain the legacy type description and are intentionally not activated from a
    /// durable payload. The in-memory object channel still clones all supported shapes directly.
    /// </remarks>
    public static string FormatCloneObject(object? value)
    {
        if (value is null) return string.Empty;

        Type? layerBase = FindGenericBase(value.GetType(), "AiDotNet.NeuralNetworks.Layers.LayerBase`1");
        if (layerBase is null)
        {
            if (TryGetLayerCollection(value, out var layers))
                return FormatLayerCollection(layers);
            return FormatType(value);
        }

        bool withoutValues = NestedLayerValues.AreSavedByOwner(value);
        // Everything inside a layer that keeps its values keeps them too: nothing after it restores them.
        using var values = withoutValues ? null : (IDisposable)NestedLayerValues.KeepValues();

        var inputShape = (int[]?)value.GetType().GetMethod("GetInputShape", Type.EmptyTypes)?.Invoke(value, null)
            ?? Array.Empty<int>();
        var outputShape = (int[]?)value.GetType().GetMethod("GetOutputShape", Type.EmptyTypes)?.Invoke(value, null)
            ?? Array.Empty<int>();
        // GetMetadata is the internal virtual persistence contract on LayerBase. Looking it up on
        // the runtime type with the public-only convenience overload silently returned null, so a
        // nested construction layer was emitted with no constructor metadata at all. Invoke the
        // base declaration explicitly; reflection still performs virtual dispatch to any derived
        // override (for example GQA's head-count and RoPE metadata).
        var metadata = layerBase.GetMethod(
                "GetMetadata",
                BindingFlags.NonPublic | BindingFlags.Instance)
            ?.Invoke(value, null) as IDictionary<string, string>
            ?? new Dictionary<string, string>(StringComparer.Ordinal);

        using var stream = new MemoryStream();
        using (var writer = new BinaryWriter(stream, System.Text.Encoding.UTF8, leaveOpen: true))
        {
            Type runtimeType = value.GetType();
            Type definition = runtimeType.IsGenericType
                ? runtimeType.GetGenericTypeDefinition()
                : runtimeType;
            writer.Write(definition.FullName is { } definitionName ? definitionName : definition.Name);
            WriteShape(writer, inputShape);
            WriteShape(writer, outputShape);
            writer.Write(metadata.Count);
            foreach (var pair in metadata.OrderBy(pair => pair.Key, StringComparer.Ordinal))
            {
                writer.Write(pair.Key ?? string.Empty);
                writer.Write(pair.Value ?? string.Empty);
            }

            if (withoutValues && value is INestedLayerState nested)
            {
                nested.SerializeWithoutValues(writer);
            }
            else
            {
                var serialize = layerBase.GetMethod(
                    "Serialize",
                    BindingFlags.Public | BindingFlags.Instance,
                    binder: null,
                    new[] { typeof(BinaryWriter) },
                    modifiers: null);
                if (serialize is null)
                    throw new InvalidOperationException(
                        $"Cannot persist construction layer {runtimeType.FullName}: Serialize(BinaryWriter) is unavailable.");
                serialize.Invoke(value, new object[] { writer });
            }

            writer.Flush();
        }

        return (withoutValues ? LayerWithoutValuesPrefix : LayerObjectPrefix) + Convert.ToBase64String(stream.ToArray());
    }

    /// <summary>
    /// Compares two generated in-memory construction manifests without serializing owned layers.
    /// </summary>
    /// <remarks>
    /// Constructor-owned layer collections contain weights, so routing them through
    /// <see cref="FormatCloneObject"/> just to compare topology defeats copy-on-write and can exceed
    /// the CLR stream limit. This comparison walks generated constructor state, shapes, and component
    /// configuration only; learned tensors are intentionally excluded because the COW adoption pass
    /// compares and transfers those separately.
    /// </remarks>
    internal static bool AreCloneConstructionValuesEquivalent(
        IReadOnlyDictionary<string, object> left,
        IReadOnlyDictionary<string, object> right)
    {
        if (left.Count != right.Count) return false;

        var visited = new HashSet<(object Left, object Right)>(ConstructionPairComparer.Instance);
        foreach (var pair in left)
        {
            if (!right.TryGetValue(pair.Key, out object? other)
                || !AreCloneConstructionValuesEquivalent(pair.Value, other, visited))
            {
                return false;
            }
        }

        return true;
    }

    private static bool AreCloneConstructionValuesEquivalent(
        object? left,
        object? right,
        HashSet<(object Left, object Right)> visited)
    {
        if (ReferenceEquals(left, right)) return true;
        if (left is null || right is null || left.GetType() != right.GetType()) return false;

        Type type = left.GetType();
        if (type.IsValueType || left is string) return left.Equals(right);
        if (!visited.Add((left, right))) return true;

        Type? layerBase = FindGenericBase(type, "AiDotNet.NeuralNetworks.Layers.LayerBase`1");
        if (layerBase is not null)
        {
            int[] leftInput = (int[]?)type.GetMethod("GetInputShape", Type.EmptyTypes)?.Invoke(left, null)
                ?? Array.Empty<int>();
            int[] rightInput = (int[]?)type.GetMethod("GetInputShape", Type.EmptyTypes)?.Invoke(right, null)
                ?? Array.Empty<int>();
            int[] leftOutput = (int[]?)type.GetMethod("GetOutputShape", Type.EmptyTypes)?.Invoke(left, null)
                ?? Array.Empty<int>();
            int[] rightOutput = (int[]?)type.GetMethod("GetOutputShape", Type.EmptyTypes)?.Invoke(right, null)
                ?? Array.Empty<int>();
            if (!leftInput.SequenceEqual(rightInput) || !leftOutput.SequenceEqual(rightOutput))
                return false;

            MethodInfo? capture = layerBase.GetMethod(
                "CaptureConstructionValuesForClone",
                BindingFlags.NonPublic | BindingFlags.Instance);
            if (capture?.Invoke(left, null) is not IReadOnlyDictionary<string, object> leftState
                || capture.Invoke(right, null) is not IReadOnlyDictionary<string, object> rightState)
            {
                return false;
            }

            if (leftState.Count != rightState.Count) return false;
            foreach (var pair in leftState)
            {
                if (!rightState.TryGetValue(pair.Key, out object? other)
                    || !AreCloneConstructionValuesEquivalent(pair.Value, other, visited))
                {
                    return false;
                }
            }

            return true;
        }

        if (TryGetLayerCollection(left, out var leftLayers)
            && TryGetLayerCollection(right, out var rightLayers))
        {
            if (leftLayers.Count != rightLayers.Count) return false;
            for (int i = 0; i < leftLayers.Count; i++)
            {
                if (!AreCloneConstructionValuesEquivalent(leftLayers[i], rightLayers[i], visited))
                    return false;
            }
            return true;
        }

        if (left is Array leftArray && right is Array rightArray)
        {
            if (leftArray.Rank != rightArray.Rank || leftArray.Length != rightArray.Length)
                return false;
            for (int dimension = 0; dimension < leftArray.Rank; dimension++)
            {
                if (leftArray.GetLength(dimension) != rightArray.GetLength(dimension))
                    return false;
            }

            var leftItems = leftArray.Cast<object?>().GetEnumerator();
            var rightItems = rightArray.Cast<object?>().GetEnumerator();
            while (leftItems.MoveNext() && rightItems.MoveNext())
            {
                if (!AreCloneConstructionValuesEquivalent(leftItems.Current, rightItems.Current, visited))
                    return false;
            }
            return true;
        }

        // Components are construction configuration rather than learned state. FormatType captures
        // their constructor-backed public properties (for example LeakyReLU's slope) without walking
        // arbitrary object fields or parameter tensors.
        return string.Equals(FormatType(left), FormatType(right), StringComparison.Ordinal);
    }

    private sealed class ConstructionPairComparer : IEqualityComparer<(object Left, object Right)>
    {
        internal static ConstructionPairComparer Instance { get; } = new();

        public bool Equals((object Left, object Right) x, (object Left, object Right) y)
            => ReferenceEquals(x.Left, y.Left) && ReferenceEquals(x.Right, y.Right);

        public int GetHashCode((object Left, object Right) pair)
            => HashCode.Combine(
                System.Runtime.CompilerServices.RuntimeHelpers.GetHashCode(pair.Left),
                System.Runtime.CompilerServices.RuntimeHelpers.GetHashCode(pair.Right));
    }

    private static bool TryGetLayerCollection(object value, out List<object> layers)
    {
        layers = new List<object>();
        if (value is string || value is not IEnumerable enumerable) return false;

        Type? elementType = FindEnumerableElementType(value.GetType());
        if (elementType is null || FindLayerInterface(elementType) is null) return false;

        foreach (object? item in enumerable)
        {
            if (item is null
                || FindGenericBase(item.GetType(), "AiDotNet.NeuralNetworks.Layers.LayerBase`1") is null)
            {
                layers.Clear();
                return false;
            }
            layers.Add(item);
        }
        return true;
    }

    private static string FormatLayerCollection(IReadOnlyList<object> layers)
    {
        using var stream = new MemoryStream();
        using (var writer = new BinaryWriter(stream, System.Text.Encoding.UTF8, leaveOpen: true))
        {
            writer.Write(layers.Count);
            for (int i = 0; i < layers.Count; i++)
            {
                int earlier = -1;
                for (int j = 0; j < i; j++)
                {
                    if (ReferenceEquals(layers[j], layers[i])) { earlier = j; break; }
                }
                writer.Write(earlier >= 0
                    ? LayerCollectionBackReferencePrefix + earlier.ToString(System.Globalization.CultureInfo.InvariantCulture)
                    : FormatCloneObject(layers[i]));
            }
            writer.Flush();
        }
        return LayerCollectionPrefix + Convert.ToBase64String(stream.ToArray());
    }

    private object RestoreLayerConstructionCollection(Type expectedType, string encoded)
    {
        Type? elementType = FindEnumerableElementType(expectedType);
        if (elementType is null || FindLayerInterface(elementType) is null)
            throw new InvalidOperationException(
                $"Cannot rebuild {_layerName}: {expectedType.FullName} is not a layer collection.");

        byte[] bytes;
        try { bytes = Convert.FromBase64String(encoded); }
        catch (FormatException ex)
        {
            throw new InvalidOperationException(
                $"Cannot rebuild {_layerName}: a durable construction-layer collection is not valid base64.", ex);
        }

        using var stream = new MemoryStream(bytes, writable: false);
        using var reader = new BinaryReader(stream, System.Text.Encoding.UTF8, leaveOpen: true);
        int count = reader.ReadInt32();
        if (count < 0) throw new InvalidDataException("Construction-layer collection count cannot be negative.");

        Type listType = typeof(List<>).MakeGenericType(elementType);
        var list = (IList)(Activator.CreateInstance(listType)
            ?? throw new InvalidOperationException($"Cannot create {listType.FullName}."));
        for (int i = 0; i < count; i++)
        {
            string item = reader.ReadString();
            if (item.StartsWith(LayerCollectionBackReferencePrefix, StringComparison.Ordinal))
            {
                if (!int.TryParse(item.Substring(LayerCollectionBackReferencePrefix.Length),
                        System.Globalization.NumberStyles.None, System.Globalization.CultureInfo.InvariantCulture,
                        out int earlier)
                    || earlier < 0 || earlier >= i)
                    throw new InvalidDataException("Construction-layer collection has an invalid back-reference.");
                list.Add(list[earlier]);
                continue;
            }
            if (!IsLayerObject(item))
                throw new InvalidDataException("Construction-layer collection contains a non-layer payload.");
            list.Add(RestoreLayerConstructionObject(elementType, item));
        }
        if (stream.Position != stream.Length)
            throw new InvalidDataException("Construction-layer collection payload has trailing data.");

        if (!expectedType.IsArray) return list;
        Array array = Array.CreateInstance(elementType, count);
        list.CopyTo(array, 0);
        return array;
    }

    private static bool IsLayerObject(string text)
        => text.StartsWith(LayerObjectPrefix, StringComparison.Ordinal)
            || text.StartsWith(LayerWithoutValuesPrefix, StringComparison.Ordinal);

    private object RestoreLayerConstructionObject(Type expectedType, string text)
    {
        bool withValues = text.StartsWith(LayerObjectPrefix, StringComparison.Ordinal);
        string encoded = text.Substring((withValues ? LayerObjectPrefix : LayerWithoutValuesPrefix).Length);
        byte[] bytes;
        try
        {
            bytes = Convert.FromBase64String(encoded);
        }
        catch (FormatException ex)
        {
            throw new InvalidOperationException(
                $"Cannot rebuild {_layerName}: a durable construction-layer payload is not valid base64.", ex);
        }

        Type? layerInterface = FindLayerInterface(expectedType);
        Type? numericType = layerInterface?.GetGenericArguments()[0];
        if (numericType is null)
        {
            throw new InvalidOperationException(
                $"Cannot rebuild {_layerName}: the requested construction object does not expose ILayer<T>.");
        }

        MethodInfo restore = typeof(LayerStateBag).GetMethod(
            nameof(RestoreLayerConstructionObjectCore),
            BindingFlags.NonPublic | BindingFlags.Static)
            ?? throw new InvalidOperationException("Layer construction restore helper is unavailable.");
        try
        {
            return restore.MakeGenericMethod(numericType).Invoke(null, new object[] { bytes, withValues })
                ?? throw new InvalidOperationException("Layer construction restore returned null.");
        }
        catch (TargetInvocationException ex) when (ex.InnerException is not null)
        {
            throw new InvalidOperationException(
                $"Cannot rebuild {_layerName}: its durable construction layer could not be restored.",
                ex.InnerException);
        }
    }

    private static object RestoreLayerConstructionObjectCore<T>(byte[] bytes, bool withValues)
    {
        using var stream = new MemoryStream(bytes, writable: false);
        using var reader = new BinaryReader(stream, System.Text.Encoding.UTF8, leaveOpen: true);
        string typeName = reader.ReadString();
        int[] inputShape = ReadShape(reader);
        int[] outputShape = ReadShape(reader);
        int metadataCount = reader.ReadInt32();
        if (metadataCount < 0)
            throw new InvalidDataException("Construction-layer metadata count cannot be negative.");

        var metadata = new Dictionary<string, object>(metadataCount, StringComparer.Ordinal);
        for (int i = 0; i < metadataCount; i++) metadata[reader.ReadString()] = reader.ReadString();

        object created = AiDotNet.Helpers.DeserializationHelper.CreateLayerFromType<T>(
            typeName, inputShape, outputShape, metadata);
        if (created is not AiDotNet.NeuralNetworks.Layers.LayerBase<T> layer)
            throw new InvalidDataException(
                $"Construction object '{typeName}' did not rebuild as LayerBase<{typeof(T).Name}>.");

        if (withValues) layer.Deserialize(reader);
        else layer.DeserializeWithoutValues(reader);
        if (stream.Position != stream.Length)
            throw new InvalidDataException(
                $"Construction-layer payload for '{typeName}' has trailing data.");
        return layer;
    }

    private static Type? FindLayerInterface(Type type)
    {
        if (type.IsGenericType
            && type.GetGenericTypeDefinition().FullName == "AiDotNet.Interfaces.ILayer`1")
            return type;

        return type.GetInterfaces().FirstOrDefault(candidate =>
            candidate.IsGenericType
            && candidate.GetGenericTypeDefinition().FullName == "AiDotNet.Interfaces.ILayer`1");
    }

    private static Type? FindEnumerableElementType(Type type)
    {
        if (type.IsArray) return type.GetElementType();
        if (type.IsGenericType && type.GetGenericArguments().Length == 1
            && type.GetGenericTypeDefinition() is Type definition
            && (definition == typeof(IEnumerable<>)
                || definition == typeof(ICollection<>)
                || definition == typeof(IList<>)
                || definition == typeof(IReadOnlyCollection<>)
                || definition == typeof(IReadOnlyList<>)
                || definition == typeof(List<>)))
        {
            return type.GetGenericArguments()[0];
        }

        foreach (Type candidate in type.GetInterfaces())
        {
            if (candidate.IsGenericType
                && candidate.GetGenericTypeDefinition() == typeof(IEnumerable<>))
                return candidate.GetGenericArguments()[0];
        }
        return null;
    }

    private static Type? FindGenericBase(Type type, string genericDefinitionName)
    {
        for (Type? current = type; current is not null && current != typeof(object); current = current.BaseType)
        {
            if (current.IsGenericType
                && current.GetGenericTypeDefinition().FullName == genericDefinitionName)
                return current;
        }
        return null;
    }

    private static void WriteShape(BinaryWriter writer, int[] shape)
    {
        writer.Write(shape.Length);
        for (int i = 0; i < shape.Length; i++) writer.Write(shape[i]);
    }

    private static int[] ReadShape(BinaryReader reader)
    {
        int count = reader.ReadInt32();
        if (count < 0 || count > 64)
            throw new InvalidDataException($"Construction-layer shape rank {count} is invalid.");
        var shape = new int[count];
        for (int i = 0; i < count; i++) shape[i] = reader.ReadInt32();
        return shape;
    }

    private static object CloneConstructionObject(
        object source,
        Dictionary<object, object> visited)
    {
        Type type = source.GetType();
        if (type.IsValueType || source is string) return source;
        if (visited.TryGetValue(source, out object? prior)) return prior;

        // Delegates are immutable invocation descriptors. Their target may be compiler-generated
        // closure state that cannot be reconstructed safely by setting readonly runtime fields; the
        // callable itself is construction configuration, not learned mutable tensor state.
        if (source is Delegate) return source;

        if (source is Array array)
        {
            var copy = (Array)array.Clone();
            visited[source] = copy;
            if (!(type.GetElementType() ?? throw new InvalidOperationException("type.GetElementType() is null where it is required.")).IsValueType)
            {
                // Array.GetValue(int) is valid only for rank-one arrays. Construction objects can
                // legitimately contain rectangular arrays, so walk the actual bounds and preserve
                // every dimension while recursively cloning reference elements.
                var indices = new int[array.Rank];
                for (int dimension = 0; dimension < indices.Length; dimension++)
                    indices[dimension] = array.GetLowerBound(dimension);

                for (int visitedElements = 0; visitedElements < array.Length; visitedElements++)
                {
                    if (array.GetValue(indices) is object item)
                        copy.SetValue(CloneConstructionObject(item, visited), indices);

                    for (int dimension = indices.Length - 1; dimension >= 0; dimension--)
                    {
                        if (indices[dimension] < array.GetUpperBound(dimension))
                        {
                            indices[dimension]++;
                            break;
                        }

                        indices[dimension] = array.GetLowerBound(dimension);
                    }
                }
            }
            return copy;
        }

        if (source is IList list)
        {
            if (Activator.CreateInstance(type) is not IList copy)
                throw new InvalidOperationException($"Cannot clone construction list {type.FullName}.");

            visited[source] = copy;
            foreach (object? item in list)
                copy.Add(item is null ? null : CloneConstructionObject(item, visited));
            return copy;
        }

        MethodInfo? publicClone = type.GetMethod(
            "Clone",
            BindingFlags.Public | BindingFlags.Instance,
            binder: null,
            Type.EmptyTypes,
            modifiers: null);
        if (publicClone is not null && publicClone.Invoke(source, null) is object cloned)
        {
            visited[source] = cloned;
            return cloned;
        }

        // Scalar activation parameters are often stored in the network's numeric type even though
        // the public constructor accepts double (LeakyReLU<T>.Alpha is T, while its constructor is
        // LeakyReLU(double)). CloneEngine's exact-type constructor mapping therefore treats the
        // optional argument as absent and replays its default, silently changing LeakyReLU(0.2) to
        // LeakyReLU(0.01). Reconstruct this common immutable activation contract explicitly from the
        // live value before falling back to the general configuration copier. This mirrors the Alpha
        // metadata contract used for durable layer reconstruction and still returns a distinct object.
        if (TryCloneParameterizedActivation(source, out object? configuredActivation))
        {
            visited[source] = configuredActivation;
            return configuredActivation;
        }

        object structural = AiDotNet.Models.CloneEngine.CopyConfiguration(source);
        visited[source] = structural;
        CopyAttributedConstructionState(source, structural, visited);
        return structural;
    }

    private static bool TryCloneParameterizedActivation(object source, [System.Diagnostics.CodeAnalysis.NotNullWhen(true)] out object? clone)
    {
        clone = null;
        Type type = source.GetType();
        bool isActivation = type.GetInterfaces().Any(iface =>
            iface.IsGenericType
            && (iface.GetGenericTypeDefinition() == typeof(AiDotNet.Interfaces.IActivationFunction<>)
                || iface.GetGenericTypeDefinition() == typeof(AiDotNet.Interfaces.IVectorActivationFunction<>)));
        if (!isActivation) return false;

        PropertyInfo? alpha = type.GetProperty(
            "Alpha",
            BindingFlags.Public | BindingFlags.Instance);
        ConstructorInfo? constructor = type.GetConstructor(new[] { typeof(double) });
        if (alpha?.GetValue(source) is not object value || constructor is null)
            return false;

        try
        {
            double converted = Convert.ToDouble(value, CultureInfo.InvariantCulture);
            clone = constructor.Invoke(new object[] { converted });
            return true;
        }
        catch (Exception ex) when (ex is FormatException
                                   or InvalidCastException
                                   or OverflowException)
        {
            return false;
        }
    }

    private static void CopyAttributedConstructionState(
        object source,
        object destination,
        Dictionary<object, object> visited)
    {
        for (Type? current = source.GetType(); current is not null && current != typeof(object); current = current.BaseType)
        {
            foreach (FieldInfo field in current.GetFields(
                         BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic
                         | BindingFlags.DeclaredOnly))
            {
                bool persistent = field.GetCustomAttributes(inherit: false).Any(attribute =>
                    attribute.GetType().Name is "TrainableParameterAttribute" or "FittedParameterAttribute");
                if (!persistent || field.GetValue(source) is not object value) continue;

                field.SetValue(destination, CloneConstructionObject(value, visited));
            }
        }
    }

    private sealed class ConstructionReferenceComparer : IEqualityComparer<object>
    {
        internal static readonly ConstructionReferenceComparer Instance = new();
        public new bool Equals(object? x, object? y) => ReferenceEquals(x, y);
        public int GetHashCode(object obj) => System.Runtime.CompilerServices.RuntimeHelpers.GetHashCode(obj);
    }

    /// <summary>Reads a nullable double array while distinguishing null from an empty array.</summary>
    public double[]? NullableDoubleArray(string key)
    {
        string? text = NullableText(key, "a comma-separated list of numbers or null");
        if (text is null) return null;
        if (text.Length == 0) return [];

        var parts = text.Split([',', ' '], StringSplitOptions.RemoveEmptyEntries);
        var result = new double[parts.Length];
        for (int i = 0; i < parts.Length; i++)
        {
            if (!double.TryParse(parts[i], NumberStyles.Float, CultureInfo.InvariantCulture, out result[i]))
                throw Unparseable(key, text, "a comma-separated list of numbers or null");
        }
        return result;
    }

    /// <summary>Reads a required integer array, stored comma-separated.</summary>
    /// <param name="key">The metadata key.</param>
    /// <returns>The stored value.</returns>
    public int[] Int32Array(string key)
    {
        if (!TryRaw(key, out var v)) throw Missing(key, "a comma-separated list of integers");
        if (v is int[] arr) return arr;

        var text = AsText(v);
        if (text.Length == 0) return [];

        var parts = text.Split([',', ' '], StringSplitOptions.RemoveEmptyEntries);
        var result = new int[parts.Length];
        for (int i = 0; i < parts.Length; i++)
        {
            if (!int.TryParse(parts[i], NumberStyles.Integer, CultureInfo.InvariantCulture, out result[i]))
                throw Unparseable(key, v, "a comma-separated list of integers");
        }
        return result;
    }

    /// <summary>Reads a nullable integer array while distinguishing null from an empty array.</summary>
    public int[]? NullableInt32Array(string key)
    {
        string? text = NullableText(key, "a comma-separated list of integers or null");
        if (text is null) return null;
        if (text.Length == 0) return [];

        var parts = text.Split([',', ' '], StringSplitOptions.RemoveEmptyEntries);
        var result = new int[parts.Length];
        for (int i = 0; i < parts.Length; i++)
        {
            if (!int.TryParse(parts[i], NumberStyles.Integer, CultureInfo.InvariantCulture, out result[i]))
                throw Unparseable(key, text, "a comma-separated list of integers or null");
        }
        return result;
    }

    /// <summary>Reads an integer array, or <paramref name="fallback"/> when it was not saved.</summary>
    /// <param name="key">The metadata key.</param>
    /// <param name="fallback">Value to use when the key is absent.</param>
    /// <returns>The stored value, or the fallback.</returns>
    public int[]? Int32Array(string key, int[]? fallback) => Has(key) ? Int32Array(key) : fallback;

    // The four accessors below exist for the SAME reason Int32Array does: a layer whose constructor
    // takes an array must be able to read it back, and a factory that cannot read its own saved
    // value would rebuild the layer with a default instead -- silently, because nothing throws when
    // a constructor is handed a plausible wrong argument. They are used by the out-of-assembly
    // factory registry, where the constructor cannot be named at compile time.

    /// <summary>Reads a value that carries its own state via <see cref="ILayerStatePersistable"/>.</summary>
    /// <typeparam name="TState">The implementing type; needs a public parameterless constructor.</typeparam>
    /// <param name="key">The metadata key.</param>
    /// <remarks>
    /// The generic escape hatch: a type that implements the contract round-trips with no generator
    /// change, which is the point -- every other value kind here had to be taught individually.
    /// </remarks>
    public TState PersistableState<TState>(string key)
        where TState : ILayerStatePersistable, new()
    {
        if (!TryRaw(key, out var v)) throw Missing(key, typeof(TState).Name);
        if (v is TState already) return already;

        var state = new TState();
        state.LoadState(AsText(v));
        return state;
    }

    /// <summary>Reads a required double array, stored comma-separated.</summary>
    /// <param name="key">The metadata key.</param>
    /// <returns>The stored value.</returns>
    public double[] DoubleArray(string key)
    {
        if (!TryRaw(key, out var v)) throw Missing(key, "a comma-separated list of numbers");
        if (v is double[] arr) return arr;

        var text = AsText(v);
        if (text.Length == 0) return [];

        var parts = text.Split([',', ' '], StringSplitOptions.RemoveEmptyEntries);
        var result = new double[parts.Length];
        for (int i = 0; i < parts.Length; i++)
        {
            if (!double.TryParse(parts[i], NumberStyles.Float, CultureInfo.InvariantCulture, out result[i]))
                throw Unparseable(key, v, "a comma-separated list of numbers");
        }
        return result;
    }

    /// <summary>Reads a double array, or <paramref name="fallback"/> when it was not saved.</summary>
    /// <param name="key">The metadata key.</param>
    /// <param name="fallback">Value to use when the key is absent.</param>
    /// <returns>The stored value, or the fallback.</returns>
    public double[]? DoubleArray(string key, double[]? fallback) => Has(key) ? DoubleArray(key) : fallback;

    /// <summary>Reads a required boolean array, stored comma-separated.</summary>
    /// <param name="key">The metadata key.</param>
    /// <returns>The stored value.</returns>
    public bool[] BooleanArray(string key)
    {
        if (!TryRaw(key, out var v)) throw Missing(key, "a comma-separated list of true/false");
        if (v is bool[] arr) return arr;

        var text = AsText(v);
        if (text.Length == 0) return [];

        var parts = text.Split([',', ' '], StringSplitOptions.RemoveEmptyEntries);
        var result = new bool[parts.Length];
        for (int i = 0; i < parts.Length; i++)
        {
            if (!bool.TryParse(parts[i], out result[i]))
                throw Unparseable(key, v, "a comma-separated list of true/false");
        }
        return result;
    }

    /// <summary>Reads a boolean array, or <paramref name="fallback"/> when it was not saved.</summary>
    /// <param name="key">The metadata key.</param>
    /// <param name="fallback">Value to use when the key is absent.</param>
    /// <returns>The stored value, or the fallback.</returns>
    public bool[]? BooleanArray(string key, bool[]? fallback) => Has(key) ? BooleanArray(key) : fallback;

    /// <summary>Reads a required string array, stored newline-separated.</summary>
    /// <param name="key">The metadata key.</param>
    /// <returns>The stored value.</returns>
    /// <remarks>
    /// Newline-separated rather than comma-separated: a saved string may legitimately contain a
    /// comma, and splitting on one would turn a single vocabulary entry into two.
    /// </remarks>
    public string[] StringArray(string key)
    {
        if (!TryRaw(key, out var v)) throw Missing(key, "a newline-separated list of strings");
        if (v is string[] arr) return arr;

        var text = AsText(v);
        return text.Length == 0 ? [] : text.Split('\n');
    }

    /// <summary>Reads a string array, or <paramref name="fallback"/> when it was not saved.</summary>
    /// <param name="key">The metadata key.</param>
    /// <param name="fallback">Value to use when the key is absent.</param>
    /// <returns>The stored value, or the fallback.</returns>
    public string[]? StringArray(string key, string[]? fallback) => Has(key) ? StringArray(key) : fallback;

    /// <summary>Reads a required jagged integer array: rows separated by ';', values by ','.</summary>
    /// <param name="key">The metadata key.</param>
    /// <returns>The stored value.</returns>
    public int[][] Int32Jagged(string key)
    {
        if (!TryRaw(key, out var v)) throw Missing(key, "semicolon-separated rows of comma-separated integers");
        if (v is int[][] arr) return arr;

        var text = AsText(v);
        if (text.Length == 0) return [];

        var rows = text.Split([';'], StringSplitOptions.RemoveEmptyEntries);
        var result = new int[rows.Length][];
        for (int r = 0; r < rows.Length; r++)
        {
            var parts = rows[r].Split([',', ' '], StringSplitOptions.RemoveEmptyEntries);
            result[r] = new int[parts.Length];
            for (int c = 0; c < parts.Length; c++)
            {
                if (!int.TryParse(parts[c], NumberStyles.Integer, CultureInfo.InvariantCulture, out result[r][c]))
                    throw Unparseable(key, v, "semicolon-separated rows of comma-separated integers");
            }
        }
        return result;
    }

    /// <summary>Reads a jagged integer array, or <paramref name="fallback"/> when it was not saved.</summary>
    /// <param name="key">The metadata key.</param>
    /// <param name="fallback">Value to use when the key is absent.</param>
    /// <returns>The stored value, or the fallback.</returns>
    public int[][]? Int32Jagged(string key, int[][]? fallback) => Has(key) ? Int32Jagged(key) : fallback;

    /// <summary>
    /// Rebuilds a pluggable component (an RBF kernel, a distance metric, ...) from the concrete
    /// type recorded at save time.
    /// </summary>
    /// <typeparam name="TComponent">The interface the constructor takes.</typeparam>
    /// <param name="key">The metadata key.</param>
    /// <returns>
    /// The saved implementation, or <c>null</c> when none was recorded so the constructor's own
    /// default applies.
    /// </returns>
    /// <remarks>
    /// Recording the concrete type is what separates "reconstructable" from "reconstructed
    /// correctly": a layer built with a Multiquadric kernel that reloads as the default Gaussian is
    /// a different function, and nothing downstream would report it. This mirrors how the base
    /// layer already round-trips activations.
    /// </remarks>
    public TComponent? Component<TComponent>(string key) where TComponent : class
    {
        if (!TryRaw(key, out var v)) return null;

        // In-memory cloning supplies the live configured component rather than reducing it to a
        // type name. This preserves constructor configuration and also supports components with no
        // parameterless constructor. Durable payloads still arrive as text below.
        if (v is TComponent component)
        {
            return (TComponent)CloneConstructionObject(
                component,
                new Dictionary<object, object>(ConstructionReferenceComparer.Instance));
        }

        var descriptor = AsText(v);
        if (descriptor.Length == 0) return null;

        // A descriptor written before configuration capture is a bare type name and has no
        // separator, so it parses unchanged here and rebuilds exactly as it always did.
        string typeName = descriptor;
        string configuration = string.Empty;
        int separator = descriptor.IndexOf(ComponentConfigurationSeparator);
        if (separator >= 0)
        {
            typeName = descriptor.Substring(0, separator);
            configuration = descriptor.Substring(separator + 1);
        }

        var type = Type.GetType(typeName);
        // Legacy layer metadata stored activation enum names (for example "ReLU") rather than
        // assembly-qualified implementation types. Preserve that wire format at the component
        // boundary, while keeping arbitrary component names fail-closed below.
        if (type is null
            && System.Enum.TryParse<AiDotNet.Enums.ActivationFunction>(typeName, ignoreCase: true, out var activation)
            && typeof(TComponent).IsGenericType)
        {
            Type contract = typeof(TComponent).GetGenericTypeDefinition();
            string? factoryMethod = contract == typeof(AiDotNet.Interfaces.IActivationFunction<>)
                ? "CreateActivationFunction"
                : contract == typeof(AiDotNet.Interfaces.IVectorActivationFunction<>)
                    ? "CreateVectorActivationFunction"
                    : null;

            if (factoryMethod is not null)
            {
                Type numericType = typeof(TComponent).GetGenericArguments()[0];
                Type factoryType = typeof(AiDotNet.Factories.ActivationFunctionFactory<>)
                    .MakeGenericType(numericType);
                MethodInfo? create = factoryType.GetMethod(
                    factoryMethod,
                    BindingFlags.Public | BindingFlags.Static);

                if (create?.Invoke(null, new object[] { activation }) is TComponent legacyActivation)
                {
                    return legacyActivation;
                }
            }
        }

        if (type is null)
        {
            throw new InvalidOperationException(
                $"Cannot rebuild {_layerName}: it was saved using '{typeName}' for '{key}', but that " +
                "type could not be loaded. Substituting a default would silently change what the " +
                "layer computes, so the rebuild fails instead.");
        }

        if (type.IsGenericTypeDefinition)
        {
            var args = typeof(TComponent).GetGenericArguments();
            if (args.Length > 0)
            {
                // MakeGenericType throws ArgumentException on an arity mismatch. Raw, that escapes
                // with neither the layer name nor the key, so a payload naming a two-parameter type
                // where a one-parameter one belongs reports nothing about which layer or field.
                try
                {
                    type = type.MakeGenericType(args);
                }
                catch (ArgumentException ex)
                {
                    throw new InvalidOperationException(
                        $"Cannot rebuild {_layerName}: '{typeName}' was saved for '{key}', but its "
                        + $"generic arity does not match {typeof(TComponent).Name}.", ex);
                }
            }
        }

        // ASSIGNABILITY IS CHECKED BEFORE CONSTRUCTION, not after. typeName comes out of a model
        // file, and Activator.CreateInstance runs the named type's constructor -- so filtering with
        // `as TComponent` afterwards prevented nothing: the object, and any side effect its
        // constructor had, already existed. Any type in any loadable assembly with a public
        // parameterless constructor was reachable from a crafted payload.
        if (!typeof(TComponent).IsAssignableFrom(type))
        {
            throw new InvalidOperationException(
                $"Cannot rebuild {_layerName}: '{key}' names '{typeName}', which is not a "
                + $"{typeof(TComponent).Name}. Substituting a default would silently change what the "
                + "layer computes, so the rebuild fails instead.");
        }

        // A WRONG TYPE THROWS RATHER THAN RETURNING NULL, for the reason this class documents about
        // itself: a caller that receives null applies its own constructor default, and a layer built
        // with a Multiquadric kernel that reloads as the default Gaussian is a different function
        // that nothing downstream would report. The unloadable-type path above already throws; this
        // one now matches it.
        try
        {
            object? created;
            // CONFIGURATION FIRST. The parameterless constructor is what silently downgraded
            // LeakyReLU(0.2) to LeakyReLU(0.01): it succeeds, so nothing below ever ran and nothing
            // reported that the rebuilt component computes something else. When the payload carries
            // the values a constructor takes, that constructor is the faithful one.
            if (TryConstructConfigured(type, configuration, out object? configured))
            {
                created = configured;
            }
            else if (type.GetConstructor(Type.EmptyTypes) is { } parameterless)
            {
                created = parameterless.Invoke(null);
            }
            else
            {
                // Reflection does not regard `(bool enabled = true)` as parameterless even though
                // every C# caller can invoke it with no arguments. Bind Type.Missing so optional
                // defaults work for components such as initialization strategies.
                var optional = type.GetConstructors()
                    .FirstOrDefault(c => c.GetParameters().Length > 0
                        && c.GetParameters().All(p => p.IsOptional));
                if (optional is null) throw new MissingMethodException();
                var defaults = Enumerable.Repeat<object?>(Type.Missing, optional.GetParameters().Length).ToArray();
                created = optional.Invoke(
                    System.Reflection.BindingFlags.OptionalParamBinding,
                    binder: null,
                    parameters: defaults,
                    culture: null);
            }

            if (created is null) throw new InvalidOperationException(
                    $"Activator returned null for '{type.FullName}'. A component type that cannot be "
                    + "instantiated must fail here rather than hand back a null component that only "
                    + "reports itself much later, as a null reference in unrelated code.");

            return (TComponent)created;
        }
        catch (MissingMethodException ex)
        {
            throw new InvalidOperationException(
                $"Cannot rebuild {_layerName}: '{typeName}' was saved for '{key}', but it has no "
                + "public parameterless constructor to rebuild it with.", ex);
        }
    }

    /// <summary>Records a component's concrete type so it can be rebuilt exactly.</summary>
    /// <param name="value">The component instance, or <c>null</c>.</param>
    /// <returns>The assembly-qualified type name, or empty when there is nothing to record.</returns>
    public static string FormatType(object? value)
    {
        if (value is null) return string.Empty;

        Type type = value.GetType();
        string assemblyQualified = type.AssemblyQualifiedName is { } qualifiedName ? qualifiedName : type.FullName ?? string.Empty;
        if (assemblyQualified.Length == 0) return string.Empty;

        // THE TYPE ALONE IS NOT THE COMPONENT. This class already refuses to rebuild a component
        // whose recorded type is wrong, on the grounds that "a layer built with a Multiquadric
        // kernel that reloads as the default Gaussian is a different function that nothing
        // downstream would report". A PARAMETERIZED component has exactly that problem one level
        // down: recording only the type of LeakyReLU(0.2) rebuilds it through the parameterless
        // constructor as LeakyReLU(0.01), a different function, silently. Measured on GraFPrint,
        // whose paper stem activation is LeakyReLU(0.2): every weight round-tripped bit-identically
        // and the clone's first activation output was still off by exactly the ratio of the two
        // slopes, 20x.
        //
        // So the configuration travels with the type. Only values that a constructor actually
        // takes are recorded, which keeps this to genuine construction inputs rather than arbitrary
        // computed properties.
        string configuration = CaptureComponentConfiguration(value, type);
        return configuration.Length == 0
            ? assemblyQualified
            : assemblyQualified + ComponentConfigurationSeparator + configuration;
    }

    /// <summary>
    /// Separates a component's assembly-qualified type name from its recorded configuration.
    /// </summary>
    /// <remarks>
    /// A newline, because an assembly-qualified name cannot contain one while it CAN contain the
    /// commas, equals signs and spaces that a more obvious delimiter would need. A payload written
    /// before configuration was captured has no separator and therefore still parses as a bare type
    /// name, which is what keeps existing saved models loadable.
    /// </remarks>
    private const char ComponentConfigurationSeparator = (char)10; // newline

    /// <summary>Separates one recorded name=value pair from the next.</summary>
    /// <remarks>ASCII unit separator: it cannot appear in a parameter name and does not appear
    /// in the numeric, boolean or enum forms written here.</remarks>
    private const char ConfigurationPairSeparator = (char)31;

    /// <summary>Marks descriptors whose values use explicit present/null tags and escaping.</summary>
    private const string ConfigurationFormatV1 = "v1";

    /// <summary>
    /// Records the constructor inputs of a component whose configuration changes what it computes.
    /// </summary>
    /// <remarks>
    /// Scoped deliberately: a value is recorded only when some public constructor takes a parameter
    /// of that name AND a readable public property of the same name can supply it, so this captures
    /// construction inputs rather than derived state. Values are written in invariant culture, and
    /// numeric values keep their own invariant representation so wide integers, decimals and generic
    /// floating-point activation parameters all reach the rebuilding constructor without precision loss.
    /// </remarks>
    private static string CaptureComponentConfiguration(object value, Type type)
    {
        ConfigurationSlot[] plan = ConfigurationPlans.GetOrAdd(type, BuildConfigurationPlan);
        if (plan.Length == 0) return string.Empty;

        List<string>? recorded = null;
        foreach (ConfigurationSlot slot in plan)
        {
            object? current;
            try
            {
                current = slot.Property.GetValue(value);
            }
            catch (TargetInvocationException)
            {
                // A property that throws is not construction state worth recording.
                continue;
            }
            if (current is null)
            {
                if (recorded is null) recorded = new List<string>(plan.Length);
                recorded.Add(slot.Name + "=n:");
                continue;
            }

            if (!TryFormatConfigurationValue(current, out string text)) continue;
            if (recorded is null) recorded = new List<string>(plan.Length);
            recorded.Add(slot.Name + "=v:" + EscapeConfigurationText(text));
        }

        return recorded is null
            ? string.Empty
            : ConfigurationFormatV1 + ConfigurationPairSeparatorText
                + string.Join(ConfigurationPairSeparatorText, recorded);
    }

    /// <summary>One configuration input: the constructor parameter name and the property supplying it.</summary>
    private readonly struct ConfigurationSlot
    {
        public ConfigurationSlot(string name, PropertyInfo property)
        {
            Name = name;
            Property = property;
        }

        public string Name { get; }

        public PropertyInfo Property { get; }
    }

    /// <summary>
    /// Which configuration values each component type records, worked out once per type.
    /// </summary>
    /// <remarks>
    /// The reflection here - every public constructor, every parameter, then a property lookup per
    /// name - depends only on the TYPE, but it used to run again for every instance written. A
    /// foundation model writes a component descriptor for every activation of every layer, and the
    /// per-instance cost showed up as a measured regression rather than as a theory: GR00TN1
    /// allocated 2.50x its baseline (65.5 MB to 163.9 MB) and its peak working set rose 1.81x,
    /// both past the CI ceilings. Caching the type-level plan leaves the emitted descriptor byte
    /// for byte what it was - the ordinal ordering of the names is preserved - and reduces the
    /// per-instance work to reading the properties.
    /// </remarks>
    private static readonly ConcurrentDictionary<Type, ConfigurationSlot[]> ConfigurationPlans =
        new ConcurrentDictionary<Type, ConfigurationSlot[]>();

    /// <summary>The pair separator as a string, so formatting one does not allocate per component.</summary>
    private static readonly string ConfigurationPairSeparatorText =
        ConfigurationPairSeparator.ToString();

    /// <summary>Shared empty plan, so a type that records nothing allocates no array.</summary>
    private static readonly ConfigurationSlot[] NoConfiguration = new ConfigurationSlot[0];

    private static ConfigurationSlot[] BuildConfigurationPlan(Type type)
    {
        var names = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        foreach (ConstructorInfo constructor in type.GetConstructors())
        {
            foreach (ParameterInfo parameter in constructor.GetParameters())
            {
                if (parameter.Name is { Length: > 0 } name && IsCapturableConfigurationType(parameter.ParameterType))
                    names.Add(name);
            }
        }
        if (names.Count == 0) return NoConfiguration;

        var slots = new List<ConfigurationSlot>(names.Count);
        foreach (string name in names.OrderBy(n => n, StringComparer.Ordinal))
        {
            PropertyInfo? property = type.GetProperty(
                name,
                BindingFlags.Public | BindingFlags.Instance | BindingFlags.IgnoreCase);
            if (property is null || !property.CanRead || property.GetIndexParameters().Length > 0) continue;

            slots.Add(new ConfigurationSlot(name, property));
        }

        return slots.Count == 0 ? NoConfiguration : slots.ToArray();
    }

    /// <summary>
    /// Rebuilds a component through the constructor its recorded configuration satisfies.
    /// </summary>
    /// <remarks>
    /// Picks the constructor that consumes the MOST recorded values, so a type offering both
    /// <c>LeakyReLU()</c> and <c>LeakyReLU(double)</c> is rebuilt through the one that carries the
    /// slope. Any parameter the payload does not name must be optional, and the value is converted
    /// to the parameter's own type, which is what lets a slope stored as T satisfy a
    /// <c>double</c> parameter. Returns false when nothing was recorded or nothing fits, leaving
    /// the existing parameterless and all-optional paths to run exactly as before.
    /// </remarks>
    private static bool TryConstructConfigured(Type type, string configuration, out object? created)
    {
        created = null;
        if (configuration.Length == 0) return false;

        string[] pairs = configuration.Split(ConfigurationPairSeparator);
        bool tagged = pairs.Length > 1
            && string.Equals(pairs[0], ConfigurationFormatV1, StringComparison.Ordinal);
        int firstPair = tagged ? 1 : 0;
        var values = new Dictionary<string, string?>(StringComparer.OrdinalIgnoreCase);
        for (int pairIndex = firstPair; pairIndex < pairs.Length; pairIndex++)
        {
            string pair = pairs[pairIndex];
            int equals = pair.IndexOf('=');
            if (equals <= 0) continue;
            string encoded = pair.Substring(equals + 1);
            if (!tagged)
            {
                // Pre-v1 descriptors were unescaped. Preserve their text byte-for-byte, including
                // a literal sequence such as "\\n", instead of interpreting it as a new delimiter.
                values[pair.Substring(0, equals)] = encoded;
            }
            else if (string.Equals(encoded, "n:", StringComparison.Ordinal))
            {
                values[pair.Substring(0, equals)] = null;
            }
            else if (encoded.StartsWith("v:", StringComparison.Ordinal))
            {
                values[pair.Substring(0, equals)] = UnescapeConfigurationText(encoded.Substring(2));
            }
        }
        if (values.Count == 0) return false;

        ConstructorInfo? best = null;
        object?[]? bestArguments = null;
        int bestMatched = 0;

        foreach (ConstructorInfo constructor in type.GetConstructors())
        {
            ParameterInfo[] parameters = constructor.GetParameters();
            if (parameters.Length == 0) continue;

            var arguments = new object?[parameters.Length];
            int matched = 0;
            bool usable = true;

            for (int i = 0; i < parameters.Length; i++)
            {
                ParameterInfo parameter = parameters[i];
                if (parameter.Name is { Length: > 0 } name
                    && values.TryGetValue(name, out string? text))
                {
                    bool acceptsNull = !parameter.ParameterType.IsValueType
                        || Nullable.GetUnderlyingType(parameter.ParameterType) is not null;
                    if (text is null && acceptsNull)
                    {
                        arguments[i] = null;
                        matched++;
                        continue;
                    }
                    if (text is not null
                        && TryParseConfigurationValue(text, parameter.ParameterType, out object? value))
                    {
                        arguments[i] = value;
                        matched++;
                        continue;
                    }
                }

                if (parameter.IsOptional)
                {
                    arguments[i] = Type.Missing;
                }
                else
                {
                    usable = false;
                    break;
                }
            }

            if (usable && matched > bestMatched)
            {
                best = constructor;
                bestArguments = arguments;
                bestMatched = matched;
            }
        }

        if (best is null || bestArguments is null) return false;

        try
        {
            created = best.Invoke(
                BindingFlags.OptionalParamBinding | BindingFlags.Instance | BindingFlags.Public | BindingFlags.CreateInstance,
                binder: null,
                bestArguments,
                CultureInfo.InvariantCulture);
            return created is not null;
        }
        catch (Exception ex) when (ex is TargetInvocationException or MemberAccessException or ArgumentException)
        {
            // A component that rejects its own recorded values is not rebuildable this way; the
            // caller's existing paths still get their turn.
            created = null;
            return false;
        }
    }

    /// <summary>Converts a recorded configuration value to a constructor parameter's type.</summary>
    private static bool TryParseConfigurationValue(string text, Type target, out object? value)
    {
        value = null;
        Type actual = Nullable.GetUnderlyingType(target) ?? target;
        try
        {
            if (actual == typeof(string)) { value = text; return true; }
            if (actual.IsEnum) { value = System.Enum.Parse(actual, text, ignoreCase: true); return true; }
            if (actual == typeof(bool))
            {
                if (!bool.TryParse(text, out bool parsed)) return false;
                value = parsed;
                return true;
            }
            if (actual == typeof(char))
            {
                if (text.Length != 1) return false;
                value = text[0];
                return true;
            }
            if (actual == typeof(double))
            {
                if (!double.TryParse(text, NumberStyles.Float, CultureInfo.InvariantCulture, out double parsed))
                    return false;
                value = parsed;
                return true;
            }
            if (actual == typeof(float))
            {
                if (!float.TryParse(text, NumberStyles.Float, CultureInfo.InvariantCulture, out float parsed))
                    return false;
                value = parsed;
                return true;
            }
            if (actual == typeof(decimal))
            {
                if (!decimal.TryParse(text, NumberStyles.Float, CultureInfo.InvariantCulture, out decimal parsed))
                    return false;
                value = parsed;
                return true;
            }

            // Convert from the invariant string directly to an integral target. Routing through double
            // rounds long and ulong values above 2^53 before the constructor ever sees them.
            value = Convert.ChangeType(text, actual, CultureInfo.InvariantCulture);
            return true;
        }
        catch (Exception ex) when (ex is FormatException or InvalidCastException or OverflowException or ArgumentException)
        {
            return false;
        }
    }

    /// <summary>Whether a constructor parameter type is one this records as configuration.</summary>
    private static bool IsCapturableConfigurationType(Type type)
    {
        Type target = Nullable.GetUnderlyingType(type) ?? type;
        return target.IsEnum
            || target == typeof(string)
            || target == typeof(bool)
            || target == typeof(char)
            || target == typeof(byte)
            || target == typeof(sbyte)
            || target == typeof(short)
            || target == typeof(ushort)
            || target == typeof(int)
            || target == typeof(uint)
            || target == typeof(long)
            || target == typeof(ulong)
            || target == typeof(float)
            || target == typeof(double)
            || target == typeof(decimal);
    }

    /// <summary>Writes a configuration value in a culture-independent, re-parseable form.</summary>
    private static bool TryFormatConfigurationValue(object value, out string text)
    {
        text = string.Empty;
        Type type = value.GetType();
        try
        {
            if (type == typeof(string)) { text = (string)value; return true; }
            if (type == typeof(bool)) { text = ((bool)value) ? "true" : "false"; return true; }
            if (type.IsEnum) { text = value.ToString() ?? string.Empty; return text.Length > 0; }
            if (type == typeof(char)) { text = ((char)value).ToString(); return true; }
            if (type == typeof(double))
            {
                text = ((double)value).ToString("R", CultureInfo.InvariantCulture);
                return true;
            }
            if (type == typeof(float))
            {
                text = ((float)value).ToString("R", CultureInfo.InvariantCulture);
                return true;
            }
            if (value is IFormattable formattable)
            {
                // Integral and decimal values stay in their own exact representation. In particular,
                // long/ulong must not pass through double, whose integer precision stops at 2^53.
                text = formattable.ToString(null, CultureInfo.InvariantCulture);
                return text.Length > 0;
            }
        }
        catch (Exception ex) when (ex is FormatException or InvalidCastException or OverflowException)
        {
            return false;
        }
        return false;
    }

    private static string EscapeConfigurationText(string text)
    {
        System.Text.StringBuilder? escaped = null;
        for (int i = 0; i < text.Length; i++)
        {
            string? replacement = text[i] switch
            {
                '\\' => "\\\\",
                '\r' => "\\r",
                ComponentConfigurationSeparator => "\\n",
                ConfigurationPairSeparator => "\\u",
                _ => null
            };
            if (replacement is null)
            {
                escaped?.Append(text[i]);
                continue;
            }

            if (escaped is null)
            {
                escaped = new System.Text.StringBuilder(text.Length + 4);
                escaped.Append(text, 0, i);
            }
            escaped.Append(replacement);
        }
        return escaped?.ToString() ?? text;
    }

    private static string UnescapeConfigurationText(string text)
    {
        int firstEscape = text.IndexOf('\\');
        if (firstEscape < 0) return text;

        var unescaped = new System.Text.StringBuilder(text.Length);
        unescaped.Append(text, 0, firstEscape);
        for (int i = firstEscape; i < text.Length; i++)
        {
            if (text[i] != '\\' || i + 1 >= text.Length)
            {
                unescaped.Append(text[i]);
                continue;
            }

            char code = text[++i];
            switch (code)
            {
                case '\\': unescaped.Append('\\'); break;
                case 'r': unescaped.Append('\r'); break;
                case 'n': unescaped.Append(ComponentConfigurationSeparator); break;
                case 'u': unescaped.Append(ConfigurationPairSeparator); break;
                default:
                    unescaped.Append('\\');
                    unescaped.Append(code);
                    break;
            }
        }
        return unescaped.ToString();
    }

    private InvalidOperationException Unparseable(string key, object value, string wanted)
        => new($"Cannot rebuild {_layerName}: metadata key '{key}' should be {wanted} but held '{AsText(value)}'.");

    private static string AsText(object value)
        => value as string ?? Convert.ToString(value, CultureInfo.InvariantCulture) ?? string.Empty;

    /// <summary>Formats a value for storage in layer metadata.</summary>
    /// <param name="value">The value to format.</param>
    /// <returns>The invariant-culture text form.</returns>
    public static string Format(int value) => value.ToString(CultureInfo.InvariantCulture);

    /// <inheritdoc cref="Format(int)"/>
    public static string Format(long value) => value.ToString(CultureInfo.InvariantCulture);

    /// <inheritdoc cref="Format(int)"/>
    /// <remarks>Round-trip ("R") so a restored double is bit-identical to the saved one.</remarks>
    public static string Format(double value) => value.ToString("R", CultureInfo.InvariantCulture);

    /// <summary>Formats a bool array as the comma-separated true/false text <see cref="BooleanArray"/> reads.</summary>
    public static string Format(bool[]? value) => value is null
        ? string.Empty
        : string.Join(",", System.Linq.Enumerable.Select(value, b => b ? "true" : "false"));

    /// <summary>Formats a string array as the NEWLINE-separated text <see cref="StringArray"/> reads.</summary>
    /// <remarks>Newline, not comma, because the reader splits on it and a stored string may contain commas.</remarks>
    public static string Format(string[]? value) => value is null ? string.Empty : string.Join("\n", value);

    /// <summary>Formats a double array as the comma-separated text <see cref="DoubleArray"/> reads.</summary>
    public static string Format(double[]? value) => value is null
        ? string.Empty
        : string.Join(",", System.Linq.Enumerable.Select(value, d => d.ToString("R", CultureInfo.InvariantCulture)));

    /// <inheritdoc cref="Format(int)"/>
    public static string Format(float value) => value.ToString("R", CultureInfo.InvariantCulture);

    /// <inheritdoc cref="Format(int)"/>
    public static string Format(bool value) => value ? "true" : "false";

    /// <inheritdoc cref="Format(int)"/>
    public static string Format(string? value) => value ?? string.Empty;

    /// <inheritdoc cref="Format(int)"/>
    public static string Format(Enum value) => value.ToString();

    /// <inheritdoc cref="Format(int)"/>
    public static string Format(int[]? value) => value is null ? string.Empty : string.Join(",", value);

    /// <summary>Formats jagged integer state as semicolon-separated rows.</summary>
    public static string Format(int[][]? value)
        => value is null ? string.Empty : string.Join(";", value.Select(row => string.Join(",", row)));

    /// <summary>Formats an enum array by member name.</summary>
    public static string FormatEnumArray<TEnum>(TEnum[]? value) where TEnum : struct, Enum
        => value is null ? string.Empty : string.Join(",", value);

    /// <summary>Formats a fixed-type configuration object without polymorphic type metadata.</summary>
    public static string FormatJson(object? value)
        => value is null ? "null" : Newtonsoft.Json.JsonConvert.SerializeObject(value);

    /// <summary>Formats nullable integer state without conflating null with a real value.</summary>
    public static string FormatNullable(int? value) => value.HasValue ? "v:" + Format(value.Value) : "n:";

    /// <summary>Formats nullable long state without conflating null with a real value.</summary>
    public static string FormatNullable(long? value) => value.HasValue ? "v:" + Format(value.Value) : "n:";

    /// <summary>Formats nullable double state without conflating null with a real value.</summary>
    public static string FormatNullable(double? value) => value.HasValue ? "v:" + Format(value.Value) : "n:";

    /// <summary>Formats nullable float state without conflating null with a real value.</summary>
    public static string FormatNullable(float? value) => value.HasValue ? "v:" + Format(value.Value) : "n:";

    /// <summary>Formats nullable boolean state without conflating null with a real value.</summary>
    public static string FormatNullable(bool? value) => value.HasValue ? "v:" + Format(value.Value) : "n:";

    /// <summary>Formats nullable text without conflating null with the empty string.</summary>
    public static string FormatNullable(string? value) => value is null ? "n:" : "v:" + value;

    /// <summary>Formats nullable enum state without conflating null with a real value.</summary>
    public static string FormatNullable<TEnum>(TEnum? value) where TEnum : struct, Enum
        => value.HasValue ? "v:" + value.Value.ToString() : "n:";

    /// <summary>Formats nullable integer-array state without conflating null with an empty array.</summary>
    public static string FormatNullable(int[]? value) => value is null ? "n:" : "v:" + string.Join(",", value);
}
