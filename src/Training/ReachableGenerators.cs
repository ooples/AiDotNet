using System.Collections;
using System.Collections.Concurrent;
using System.Reflection;
using System.Runtime.CompilerServices;

namespace AiDotNet.Training;

/// <summary>
/// Finds every random generator a model can reach through its own objects, so that undoing a training step that did not
/// happen can rewind all of them.
/// </summary>
/// <remarks>
/// A model's training randomness does not have to live in a field of the model: X-Decoder's belongs to its inner network,
/// which shares it with the backbone. Looking only at the model's own fields missed it, and an undone step left that
/// generator advanced.
/// </remarks>
internal static class ReachableGenerators
{
    private static readonly Assembly Library = typeof(ReachableGenerators).Assembly;

    // The instance fields of a type that can lead to a generator.
    private static readonly ConcurrentDictionary<Type, FieldInfo[]> FieldsByType = new();

    // What the last search of a model found, and how many training steps have asked for it.
    private static readonly ConditionalWeakTable<object, Found> LastFound = new();

    private sealed class Found
    {
        internal int Requests, Layers;
        internal List<Entry> Entries = new();
    }

    // A generator and the field that held it; no field when it came from a collection.
    private readonly record struct Entry(Random Generator, object? Holder, FieldInfo? Field);

    /// <summary>
    /// The generators of <paramref name="model"/> for one training step. A step asks every time and a search takes longer
    /// than a small model's step can spare, so the last result is used again while every field still holds its generator and
    /// the model has as many layers. A generator created after the search is found by the next one: the search runs again on
    /// the 2nd, 4th, 8th request and so on.
    /// </summary>
    internal static IEnumerable<Random> ForStep(object model, int layers)
    {
        var last = LastFound.GetValue(model, static _ => new Found());
        lock (last)
        {
            int request = ++last.Requests;
            bool searchAgain = (request & (request - 1)) == 0 || last.Layers != layers
                || last.Entries.Exists(e => e.Field is not null && !ReferenceEquals(e.Field.GetValue(e.Holder), e.Generator));
            if (searchAgain)
            {
                last.Entries = Search(model);
                last.Layers = layers;
            }

            return last.Entries.ConvertAll(e => e.Generator);
        }
    }

    /// <summary>Each distinct generator reachable from <paramref name="model"/>.</summary>
    /// <remarks>
    /// Optimizers, compiled plans and the seeded streams a layer's base class restores itself are left out: an objective
    /// does not draw from the first two, and the third has its own snapshot.
    /// </remarks>
    internal static IEnumerable<Random> Of(object model) => Search(model).ConvertAll(e => e.Generator);

    private static List<Entry> Search(object model)
    {
        var found = new List<Entry>();
        var seen = new HashSet<object>(Helpers.TensorReferenceComparer<object>.Instance);
        var pending = new Stack<(object Value, object? Holder, FieldInfo? Field)>();
        pending.Push((model, null, null));
        while (pending.Count > 0)
        {
            var (current, holder, heldBy) = pending.Pop();
            var type = current.GetType();
            if (!type.IsValueType && !seen.Add(current)) continue;
            // A generator this library wraps around another one is an ordinary holder of the wrapped generator.
            if (current is Random generator && type.Assembly != Library)
            {
                found.Add(new Entry(generator, holder, heldBy));
                continue;
            }

            if (current is ICollection collection)
            {
                if (!LeadsToGenerators(ElementType(type))) continue;
                foreach (object? item in current is IDictionary map ? map.Values : collection)
                    if (item is not null) pending.Push((item, null, null));
                continue;
            }

            if (!ReferenceEquals(current, model) && !Descends(type, model.GetType().Assembly)) continue;
            foreach (var field in FieldsByType.GetOrAdd(type, FieldsOf))
                if (field.GetValue(current) is { } value) pending.Push((value, type.IsValueType ? null : current, type.IsValueType ? null : field));
        }

        return found;
    }

    private static bool Descends(Type type, Assembly modelAssembly)
        => type.Assembly == Library || type.Assembly == modelAssembly || (type.IsValueType && type.IsGenericType);

    private static FieldInfo[] FieldsOf(Type type)
    {
        var fields = new List<FieldInfo>();
        for (Type? t = type; t is not null && t != typeof(object); t = t.BaseType)
        {
            bool isLayerBase = t.IsGenericType && t.GetGenericTypeDefinition() == typeof(NeuralNetworks.Layers.LayerBase<>);
            foreach (var field in t.GetFields(BindingFlags.Instance | BindingFlags.NonPublic | BindingFlags.Public
                                              | BindingFlags.DeclaredOnly))
            {
                if (!LeadsToGenerators(field.FieldType)) continue;
                if (isLayerBase && typeof(Random).IsAssignableFrom(field.FieldType)) continue;
                fields.Add(field);
            }
        }

        return fields.ToArray();
    }

    // What a collection holds, as far as its type says; a dictionary's values.
    private static Type ElementType(Type collection)
    {
        if (collection.IsArray) return collection.GetElementType() ?? typeof(object);
        var arguments = collection.IsGenericType ? collection.GetGenericArguments() : Type.EmptyTypes;
        return arguments.Length == 0 ? typeof(object) : arguments[arguments.Length - 1];
    }

    // False for types that cannot hold a generator, or hold one no objective draws from.
    private static bool LeadsToGenerators(Type type)
    {
        if (typeof(Random).IsAssignableFrom(type)) return true;
        if (type.IsPrimitive || type.IsEnum || type.IsPointer || type == typeof(string) || type == typeof(decimal)
            || typeof(Delegate).IsAssignableFrom(type) || typeof(MemberInfo).IsAssignableFrom(type))
            return false;
        if (type.Namespace is { } name && (name == "AiDotNet.Training" || name.StartsWith("AiDotNet.Optimizers", StringComparison.Ordinal)
                                           || name.StartsWith("AiDotNet.Tensors", StringComparison.Ordinal)
                                           || name.StartsWith("System.Threading", StringComparison.Ordinal)))
            return false;
        return !type.IsArray || LeadsToGenerators(type.GetElementType() ?? typeof(object));
    }
}
