using System.Reflection;

namespace AiDotNet.Models;

/// <summary>
/// Copies the settings the generated clone plan does not see. The plan carries every PUBLIC settable property; an
/// options type's internal settings (test-scale widths, architecture overrides, internal loss weights) were each copied
/// by a hand-written <see cref="IConfigurationCopyCompletion"/>, and one that was missed or incomplete made a clone
/// rebuild a different network. Options bases call this from their completion so every derived type is covered.
/// </summary>
internal static class NonPublicConfigurationCopy
{
    private const BindingFlags Declared = BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.DeclaredOnly;

    /// <summary>
    /// Copies every instance property of <paramref name="source"/>'s runtime type that has both accessors but not both
    /// public onto <paramref name="target"/> (arrays are copied, not shared). Properties marked
    /// <c>[NotConfiguration]</c> or <c>[ExternalResource]</c> are left alone, as the clone plan leaves them.
    /// </summary>
    public static void Copy(object source, object target)
    {
        if (source is null) throw new ArgumentNullException(nameof(source));
        if (target is null) throw new ArgumentNullException(nameof(target));
        if (source.GetType() != target.GetType())
            throw new ArgumentException($"A configuration copy needs the same type; got {source.GetType().Name} and {target.GetType().Name}.", nameof(target));

        for (var type = target.GetType(); type is not null && type != typeof(object); type = type.BaseType)
        {
            foreach (var property in type.GetProperties(Declared))
            {
                if (property.GetIndexParameters().Length != 0) continue;
                var getter = property.GetGetMethod(true);
                var setter = property.GetSetMethod(true);
                if (getter is null || setter is null || (getter.IsPublic && setter.IsPublic)) continue;
                if (property.GetCustomAttributes(true).Any(a => a.GetType().Name is "NotConfigurationAttribute" or "ExternalResourceAttribute" or "ScratchAttribute"))
                    continue;
                var value = property.GetValue(source);
                property.SetValue(target, value is Array array ? array.Clone() : value);
            }
        }
    }
}
