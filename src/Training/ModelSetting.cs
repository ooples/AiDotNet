using System.Collections.Concurrent;
using System.Reflection;

namespace AiDotNet.Training;

/// <summary>
/// One public settable number, flag, enum or text property of a model, layer, activation, loss or options object, with
/// the value it had when a training step was traced.
/// </summary>
/// <remarks>
/// A traced step contains such a value as a constant. Comparing the settings before every replay is what lets a user
/// change one (a loss weight, a temperature, a causal mask flag) in the middle of training on every model alike. The
/// comparison calls typed property getters: no reflection and no allocation per step.
/// </remarks>
internal abstract class ModelSetting
{
    private static readonly ConcurrentDictionary<Type, Func<object, ModelSetting?>[]> ByType = new();

    private protected ModelSetting(string name) => Name = name;

    /// <summary>The property's name.</summary>
    internal string Name { get; }

    /// <summary>The object the property belongs to.</summary>
    internal abstract object Owner { get; }

    /// <summary>Whether the property now has another value than when this record was made.</summary>
    internal abstract bool Changed { get; }

    internal bool IsSameSetting(ModelSetting other) => ReferenceEquals(Owner, other.Owner) && Name == other.Name;

    public override string ToString() => Owner.GetType().Name + "." + Name;

    /// <summary>The settings of one object, with their current values.</summary>
    internal static IEnumerable<ModelSetting> Of(object owner)
    {
        foreach (var create in ByType.GetOrAdd(owner.GetType(), Readers))
            if (create(owner) is { } setting) yield return setting;
    }

    private static Func<object, ModelSetting?>[] Readers(Type type)
        => type.GetProperties(BindingFlags.Instance | BindingFlags.Public).Where(IsSetting).Select(Reader).ToArray();

    private static bool IsSetting(PropertyInfo property)
    {
        if (property.GetIndexParameters().Length > 0 || property.GetGetMethod() is not { } getter
            || getter.DeclaringType is not { IsValueType: false } || property.GetSetMethod() is not { } setter)
            return false;
        // An init-only property cannot change after construction.
        if (setter.ReturnParameter.GetRequiredCustomModifiers().Any(m => m.FullName == "System.Runtime.CompilerServices.IsExternalInit"))
            return false;
        var value = Nullable.GetUnderlyingType(property.PropertyType) ?? property.PropertyType;
        return value.IsPrimitive || value.IsEnum || value == typeof(decimal) || value == typeof(string);
    }

    private static Func<object, ModelSetting?> Reader(PropertyInfo property)
    {
        var getter = property.GetGetMethod() ?? throw new InvalidOperationException($"{property.Name} has no public getter.");
        var declaring = getter.DeclaringType ?? throw new InvalidOperationException($"{property.Name} has no declaring type.");
        var read = Delegate.CreateDelegate(typeof(Func<,>).MakeGenericType(declaring, property.PropertyType), getter);
        var setting = typeof(Setting<,>).MakeGenericType(declaring, property.PropertyType);
        return owner =>
        {
            try
            {
                return (ModelSetting?)Activator.CreateInstance(setting, BindingFlags.Instance | BindingFlags.NonPublic, null,
                    new object[] { owner, read, property.Name }, null);
            }
            catch (TargetInvocationException)
            {
                // The getter refuses in the object's present state (a value only some configurations have), so the step
                // cannot have read it.
                return null;
            }
        };
    }

    private sealed class Setting<TOwner, TValue> : ModelSetting
        where TOwner : class
    {
        private readonly TOwner _owner;
        private readonly Func<TOwner, TValue> _read;
        private readonly TValue _traced;

        internal Setting(TOwner owner, Func<TOwner, TValue> read, string name)
            : base(name)
        {
            _owner = owner;
            _read = read;
            _traced = read(owner);
        }

        internal override object Owner => _owner;

        internal override bool Changed => !EqualityComparer<TValue>.Default.Equals(_read(_owner), _traced);
    }
}
