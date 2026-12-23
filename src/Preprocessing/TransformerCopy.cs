using System.Reflection;
using AiDotNet.Models;

namespace AiDotNet.Preprocessing;

/// <summary>A transformer that holds others in a form the field-by-field copy does not look into.</summary>
internal interface INestedTransformers
{
    /// <summary>Replaces each held transformer with a copy. Called on a copy, whose list is already its own.</summary>
    void CopyNestedTransformers();
}

/// <summary>
/// Copies a transformer in memory: fitted state and models it owns are duplicated, functions and engines are shared.
/// Unlike saving, this also works for a transformer that holds a function.
/// </summary>
internal static class TransformerCopy
{
    private static readonly MethodInfo MemberwiseCopy =
        typeof(object).GetMethod("MemberwiseClone", BindingFlags.Instance | BindingFlags.NonPublic)
        ?? throw new InvalidOperationException("object.MemberwiseClone is missing.");

    public static TTransformer Of<TTransformer>(TTransformer source)
        where TTransformer : class
    {
        var copy = (TTransformer)(MemberwiseCopy.Invoke(source, null)
            ?? throw new InvalidOperationException($"{source.GetType().Name} could not be copied."));
        CloneEngine.CopyFittedFields(source, copy);
        (copy as INestedTransformers)?.CopyNestedTransformers();
        return copy;
    }

    /// <summary>Whether a value is an audio enhancer, which holds the noise profile it learned.</summary>
    public static bool IsAudioEnhancer(Type type) => type.GetInterfaces().Any(implemented =>
        implemented.IsGenericType && implemented.GetGenericTypeDefinition() == typeof(Interfaces.IAudioEnhancer<>));

    public static bool IsTransformer(Type type) => type.GetInterfaces().Any(implemented =>
        implemented.IsGenericType && implemented.GetGenericTypeDefinition() == typeof(Interfaces.IDataTransformer<,,>));
}
