using System;
using System.Collections;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;
using System.Runtime.CompilerServices;
using AiDotNet.Tensors.Helpers;

namespace AiDotNet.Tests.ModelFamilyTests.Base;

/// <summary>
/// Finds fitted model state whose storage still belongs to a <see cref="TensorArena"/>.
/// </summary>
/// <remarks>
/// <para>
/// An engine op run while an arena is active rents its result from that arena, and the arena hands
/// the same array to a later rent once it is reset or disposed. A long-lived field (fitted weights,
/// derived constants, encodings, bases) assigned such a result is therefore overwritten by whatever
/// runs next. The bug is silent: the model trains, predicts and serializes normally until some
/// unrelated step reuses the buffer.
/// </para>
/// <para>
/// <see cref="Find"/> walks a model's instance fields across its type hierarchy and reports the path
/// of every <c>Tensor&lt;T&gt;</c>, <c>Vector&lt;T&gt;</c> or <c>Matrix&lt;T&gt;</c> whose backing array the
/// arena issued. It skips <c>[Scratch]</c> fields (per-step working state that is never persisted)
/// and the bookkeeping fields of <c>ModelBase</c>. It recurses into arrays, lists and dictionary
/// values, and into nested AiDotNet objects that are not layers or networks: layers keep their
/// weights in pinned storage and have their own tests.
/// </para>
/// </remarks>
internal static class ArenaResidency
{
    private const int MaxDepth = 8;
    private const int MaxElementsPerCollection = 4096;

    private static readonly Assembly LibraryAssembly = typeof(AiDotNet.Models.ModelBase<,,>).Assembly;
    private static readonly Type ModelBaseDefinition = typeof(AiDotNet.Models.ModelBase<,,>);

    /// <summary>Returns the field path of every arena-issued tensor, vector or matrix reachable from <paramref name="model"/>.</summary>
    public static IReadOnlyList<string> Find(object model)
    {
        if (model is null) throw new ArgumentNullException(nameof(model));
        var hits = new List<string>();
        var visited = new HashSet<object>(ReferenceComparer.Instance);
        WalkObject(model, model.GetType().Name, 0, visited, hits, isRoot: true);
        return hits;
    }

    /// <summary>A failure message listing every hit, or null when there are none.</summary>
    public static string? Describe(object model)
    {
        var hits = Find(model);
        if (hits.Count == 0) return null;
        return $"{model.GetType().Name} keeps {hits.Count} fitted value(s) in TensorArena scratch memory, which the arena " +
               "reissues after Reset/Dispose. Build each one under `using var noArena = TensorArena.Suspend();` " +
               "(or copy it into owned storage), or mark it [Scratch] if it is truly per-step:" +
               Environment.NewLine + "  " + string.Join(Environment.NewLine + "  ", hits);
    }

    private static void WalkValue(object? value, string path, int depth, HashSet<object> visited, List<string> hits)
    {
        if (value is null || depth > MaxDepth) return;
        var type = value.GetType();
        if (type.IsPrimitive || type.IsEnum || value is string || value is Type || value is Delegate
            || value is MemberInfo || value is Pointer)
            return;

        if (TryGetBackingArray(value, out var backing))
        {
            if (backing is not null && TensorArena.IsArenaIssued(backing))
                hits.Add(path);
            return;
        }

        if (!type.IsValueType && !visited.Add(value)) return;

        switch (value)
        {
            case Array array:
            {
                var elementType = type.GetElementType();
                if (elementType is not null && (elementType.IsPrimitive || elementType.IsEnum)) return;
                int i = 0;
                foreach (var item in array)
                {
                    if (i >= MaxElementsPerCollection) break;
                    WalkValue(item, $"{path}[{i}]", depth + 1, visited, hits);
                    i++;
                }
                return;
            }
            case IDictionary dictionary:
            {
                int i = 0;
                foreach (DictionaryEntry entry in dictionary)
                {
                    if (i >= MaxElementsPerCollection) break;
                    WalkValue(entry.Value, $"{path}[{entry.Key}]", depth + 1, visited, hits);
                    i++;
                }
                return;
            }
            case IList list:
            {
                int count = Math.Min(list.Count, MaxElementsPerCollection);
                for (int i = 0; i < count; i++)
                    WalkValue(list[i], $"{path}[{i}]", depth + 1, visited, hits);
                return;
            }
        }

        // A per-key cache (ConditionalWeakTable) holds long-lived values too. It is enumerable on .NET Core;
        // on .NET Framework it is not, and its entries cannot be reached.
        if (type.IsGenericType && type.GetGenericTypeDefinition() == typeof(ConditionalWeakTable<,>))
        {
            if (value is IEnumerable entries)
            {
                int i = 0;
                foreach (var entry in entries)
                {
                    if (i >= MaxElementsPerCollection || entry is null) break;
                    var entryValue = entry.GetType().GetProperty("Value")?.GetValue(entry);
                    WalkValue(entryValue, $"{path}[{i}]", depth + 1, visited, hits);
                    i++;
                }
            }
            return;
        }

        if (type.Assembly != LibraryAssembly) return;
        if (IsLayerOrNetwork(type)) return;
        WalkObject(value, path, depth, visited, hits, isRoot: false);
    }

    private static void WalkObject(object obj, string path, int depth, HashSet<object> visited, List<string> hits, bool isRoot)
    {
        if (isRoot) visited.Add(obj);
        for (var t = obj.GetType(); t is not null && t != typeof(object); t = t.BaseType)
        {
            if (t.IsGenericType && t.GetGenericTypeDefinition() == ModelBaseDefinition) continue;
            foreach (var field in t.GetFields(BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.DeclaredOnly))
            {
                if (IsScratch(field, t)) continue;
                object? value;
                try { value = field.GetValue(obj); }
                catch (Exception) { continue; }
                WalkValue(value, $"{path}.{DisplayName(field)}", depth + 1, visited, hits);
            }
        }
    }

    private static bool IsScratch(FieldInfo field, Type declaringType)
    {
        if (HasScratch(field)) return true;
        // [Scratch] may sit on an auto-property; its backing field is <Name>k__BackingField.
        var name = field.Name;
        if (name.StartsWith("<", StringComparison.Ordinal) && name.EndsWith(">k__BackingField", StringComparison.Ordinal))
        {
            var property = declaringType.GetProperty(name.Substring(1, name.IndexOf('>') - 1),
                BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.DeclaredOnly);
            if (property is not null && HasScratch(property)) return true;
        }
        return false;
    }

    private static bool HasScratch(MemberInfo member) =>
        member.GetCustomAttributes(inherit: false).Any(a => a.GetType().Name is "ScratchAttribute" or "Scratch");

    private static string DisplayName(FieldInfo field)
    {
        var name = field.Name;
        if (name.StartsWith("<", StringComparison.Ordinal))
        {
            int close = name.IndexOf('>');
            if (close > 1) return name.Substring(1, close - 1);
        }
        return name;
    }

    private static bool IsLayerOrNetwork(Type type)
    {
        foreach (var i in type.GetInterfaces())
        {
            if (!i.IsGenericType) continue;
            var definition = i.GetGenericTypeDefinition();
            if (definition == typeof(AiDotNet.Interfaces.ILayer<>) || definition == typeof(AiDotNet.Interfaces.INeuralNetwork<>))
                return true;
        }
        return false;
    }

    // A tensor names its storage through the internal IBackingArraySource (visible to this assembly via
    // InternalsVisibleTo) whatever its layout: a transposed or sliced view reports the array it reads, without
    // materializing anything. GetDataArray would return a ToArray() snapshot for such a view and miss the arena
    // array behind it. Vector and Matrix are always simple layouts, so their GetDataArray is the backing array.
    // The concrete element type is only known at run time, so the accessor is resolved per closed type and cached.
    private static readonly Dictionary<Type, MethodInfo?> AccessorCache = new();

    private static bool TryGetBackingArray(object value, out Array? backing)
    {
        backing = null;
        if (value is AiDotNet.Tensors.LinearAlgebra.IBackingArraySource source)
        {
            // False for a deferred value not yet realized: it owns no array, so there is nothing to report.
            if (source.TryGetBackingArray(out var array)) backing = array;
            return true;
        }
        MethodInfo? accessor;
        var type = value.GetType();
        lock (AccessorCache)
        {
            if (!AccessorCache.TryGetValue(type, out accessor))
            {
                accessor = IsTensorLike(type)
                    ? type.GetMethod("GetDataArray", BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic, null, Type.EmptyTypes, null)
                    : null;
                AccessorCache[type] = accessor;
            }
        }
        if (accessor is null) return false;
        try { backing = accessor.Invoke(value, null) as Array; }
        catch (TargetInvocationException) { backing = null; }
        return true;
    }

    private static bool IsTensorLike(Type type)
    {
        for (var t = type; t is not null; t = t.BaseType)
        {
            if (!t.IsGenericType) continue;
            var definition = t.GetGenericTypeDefinition();
            if (definition == typeof(AiDotNet.Tensors.LinearAlgebra.TensorBase<>)
                || definition == typeof(AiDotNet.Tensors.LinearAlgebra.VectorBase<>)
                || definition == typeof(AiDotNet.Tensors.LinearAlgebra.MatrixBase<>))
                return true;
        }
        return false;
    }

    private sealed class ReferenceComparer : IEqualityComparer<object>
    {
        public static readonly ReferenceComparer Instance = new();
        public new bool Equals(object? x, object? y) => ReferenceEquals(x, y);
        public int GetHashCode(object obj) => RuntimeHelpers.GetHashCode(obj);
    }
}
