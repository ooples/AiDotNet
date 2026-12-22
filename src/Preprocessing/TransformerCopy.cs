using System.Collections;
using System.Reflection;
using System.Runtime.CompilerServices;
using System.Text;
using AiDotNet.Models;

namespace AiDotNet.Preprocessing;

/// <summary>
/// Copies a transformer in memory, with everything it holds, so that fitting the copy cannot change the original. Unlike
/// saving, this also works for a transformer that holds a function, and for a user's own class.
/// </summary>
/// <remarks>
/// Objects are copied field by field, each one once, so two references to one object in the original are two references to
/// one object in the copy. Some things stay shared: functions (what a lambda captured cannot be told apart from what it is
/// meant to share), engines and numeric operations, and system objects such as streams, loggers and cultures.
/// </remarks>
internal static class TransformerCopy
{
    private static readonly MethodInfo MemberwiseCopy =
        typeof(object).GetMethod("MemberwiseClone", BindingFlags.Instance | BindingFlags.NonPublic)
        ?? throw new InvalidOperationException("object.MemberwiseClone is missing.");

    public static TTransformer Of<TTransformer>(TTransformer source)
        where TTransformer : class
        => (TTransformer)new Copier().CopyFields(source);

    public static bool IsTransformer(Type type) => type.GetInterfaces().Any(implemented =>
        implemented.IsGenericType && implemented.GetGenericTypeDefinition() == typeof(Interfaces.IDataTransformer<,,>));

    private sealed class Copier
    {
        private static readonly Assembly Library = typeof(TransformerCopy).Assembly;
        private static readonly Assembly Tensors = typeof(Tensor<>).Assembly;

        private readonly Dictionary<object, object?> _copies = new(ByReference.Instance);

        public object CopyFields(object source)
        {
            object copy = MemberwiseCopy.Invoke(source, null)
                ?? throw new InvalidOperationException($"{source.GetType().Name} could not be copied.");
            _copies[source] = copy;
            CopyFieldValues(source, copy);
            return copy;
        }

        private void CopyFieldValues(object source, object copy)
        {
            for (var type = source.GetType(); type is not null && type != typeof(object); type = type.BaseType)
            {
                foreach (var field in type.GetFields(
                    BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.DeclaredOnly))
                {
                    if (!MayHoldReferences(field.FieldType)) continue;
                    object? value = field.GetValue(source);
                    object? copied = CopyValue(value);
                    if (!ReferenceEquals(value, copied)) field.SetValue(copy, copied);
                }
            }
        }

        private object? CopyValue(object? value)
        {
            if (value is null or string or Type or MemberInfo or Assembly) return value;
            var type = value.GetType();
            if (type.IsValueType) return CopyStruct(value, type);
            if (_copies.TryGetValue(value, out object? known)) return known;
            object? copy = CopyObject(value, type);
            _copies[value] = copy;
            return copy;
        }

        private object? CopyObject(object value, Type type)
        {
            switch (value)
            {
                case Delegate function: return Rebind(function);
                case Random random: return ModelStateRegistry<double>.CopyRandom(random);
                case StringBuilder text: return new StringBuilder(text.ToString(), text.Capacity);
                case Array array: return CopyArray(array);
            }

            if (IsHashed(type)) return CopyHashed(value, type);
            if (IsTransformer(type)) return CopyFields(value);
            if (IsSystem(type)) return IsSystemContainer(type) ? CopyFields(value) : value;

            // A model or an options object has a copy of its own kind. A user's other classes are never asked for their
            // Clone(), which may be a shallow one.
            if (type.Assembly != Library && type.Assembly != Tensors)
            {
                object? component = CloneEngine.DuplicateSubModel(value);
                return ReferenceEquals(component, value) ? CopyFields(value) : component;
            }

            if (value is ModelOptions) return CloneEngine.CopyConfiguration(value);
            if (CloneEngine.TryCopyFittedValue(value, out object? copy)) return copy;
            return type.Assembly == Tensors ? value : CopyFields(value);
        }

        // Functions are shared, but one that calls the copied object itself has to call its copy.
        private Delegate Rebind(Delegate function)
        {
            var calls = function.GetInvocationList();
            if (!calls.Any(call => call.Target is { } target && _copies.ContainsKey(target))) return function;
            var bound = calls.Select(call => call.Target is { } target && _copies.TryGetValue(target, out object? copy)
                ? Delegate.CreateDelegate(call.GetType(), copy, call.Method)
                : call).ToArray();
            return Delegate.Combine(bound) ?? function;
        }

        private Array CopyArray(Array source)
        {
            var copy = (Array)source.Clone();
            _copies[source] = copy;
            if (source.Length == 0 || !MayHoldReferences(source.GetType().GetElementType() ?? typeof(object))) return copy;

            var index = new int[source.Rank];
            for (int i = 0; i < source.Length; i++)
            {
                int rest = i;
                for (int dimension = source.Rank - 1; dimension >= 0; dimension--)
                {
                    int length = source.GetLength(dimension);
                    index[dimension] = source.GetLowerBound(dimension) + (rest % length);
                    rest /= length;
                }

                copy.SetValue(CopyValue(source.GetValue(index)), index);
            }

            return copy;
        }

        // Copied keys have other hash codes, so these are filled again rather than copied field by field.
        private object CopyHashed(object source, Type type)
        {
            object? comparer = type.GetProperty("Comparer")?.GetValue(source);
            object copy = (comparer is null ? Activator.CreateInstance(type) : Activator.CreateInstance(type, comparer))
                ?? throw new InvalidOperationException($"{type.Name} could not be copied.");
            _copies[source] = copy;
            if (copy is IDictionary entries)
            {
                foreach (DictionaryEntry entry in (IDictionary)source)
                {
                    entries.Add(CopyValue(entry.Key) ?? entry.Key, CopyValue(entry.Value));
                }

                return copy;
            }

            var insert = type.GetMethod("Add", type.GetGenericArguments())
                ?? throw new InvalidOperationException($"{type.Name} has no Add method.");
            foreach (object? item in (IEnumerable)source) insert.Invoke(copy, new[] { CopyValue(item) });
            return copy;
        }

        private object CopyStruct(object value, Type type)
        {
            if (!MayHoldReferences(type)) return value;

            // The value is boxed already, and nothing else holds this box.
            CopyFieldValues(value, value);
            return value;
        }

        private static bool IsHashed(Type type)
        {
            if (!type.IsGenericType) return false;
            var definition = type.GetGenericTypeDefinition();
            return definition == typeof(Dictionary<,>) || definition == typeof(HashSet<>)
                || definition == typeof(System.Collections.Concurrent.ConcurrentDictionary<,>);
        }

        private static bool IsSystem(Type type)
            => type.Namespace is { } name && (name == "System" || name.StartsWith("System.", StringComparison.Ordinal)
                || name == "Microsoft" || name.StartsWith("Microsoft.", StringComparison.Ordinal));

        private static bool IsSystemContainer(Type type)
            => type.Namespace is { } name && (name == "System.Collections"
                || name.StartsWith("System.Collections.", StringComparison.Ordinal)
                || (name == "System" && type.IsGenericType && type.Name.StartsWith("Tuple`", StringComparison.Ordinal)))
                && !typeof(IComparer).IsAssignableFrom(type) && !typeof(IEqualityComparer).IsAssignableFrom(type);

        /// <summary>Whether a field of this type can lead to an object that would have to be copied.</summary>
        private static bool MayHoldReferences(Type type)
        {
            if (type.IsPointer || type.IsPrimitive || type.IsEnum || type == typeof(string)) return false;
            if (!type.IsValueType) return true;
            if (IsSystem(type) && !type.IsGenericType) return false;
            return type.GetFields(BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic)
                .Any(field => MayHoldReferences(field.FieldType));
        }
    }

    private sealed class ByReference : IEqualityComparer<object>
    {
        public static readonly ByReference Instance = new();

        public new bool Equals(object? x, object? y) => ReferenceEquals(x, y);

        public int GetHashCode(object value) => RuntimeHelpers.GetHashCode(value);
    }
}
