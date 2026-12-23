using System.Reflection;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Tokenization.Algorithms;
using AiDotNet.Tokenization.Interfaces;

namespace AiDotNet.Tokenization;

/// <summary>
/// Says, when a model saved by an earlier version is loaded, that text it reads through CLIP's vocabulary gets other token
/// ids than when it was saved.
/// </summary>
/// <remarks>
/// Earlier versions did not read the <c>&lt;/w&gt;</c> that ends a word in CLIP's vocabulary. A saved model does not hold its
/// tokenizer, so what decides is the tokenizer of the loading model and whether the file's header carries
/// <see cref="ModelFileMetadata.ReadsClipWordEnds"/>, which every file written since then does.
/// </remarks>
internal static class ClipTokenIdNotice
{
    internal const string Text =
        "[AiDotNet] This model was saved by a version that split words wrongly with CLIP's published vocabulary. It loads as " +
        "before, but its text now gets the token ids of the original CLIP tokenizer. Published CLIP weights become more " +
        "accurate. If you trained the text side with the earlier version, train it again; if you stored text embeddings, " +
        "compute them again. Saving the model with this version ends this notice.";

    /// <summary>Writes the notice when <paramref name="file"/> is an earlier version's and a tokenizer of
    /// <paramref name="model"/>, or <paramref name="attached"/>, reads CLIP's vocabulary.</summary>
    public static void AfterLoading(object model, ModelFileMetadata file, ITokenizer? attached = null)
    {
        if (file.ReadsClipWordEnds) return;
        if (IsAffected(attached) || HoldsAffected(model, new HashSet<object>(ReferenceComparer.Instance)))
            System.Diagnostics.Trace.TraceWarning(Text);
    }

    /// <inheritdoc cref="AfterLoading(object, ModelFileMetadata, ITokenizer?)"/>
    public static void AfterLoading(object model, string filePath)
    {
        using var file = new FileStream(filePath, FileMode.Open, FileAccess.Read, FileShare.Read);
        AfterLoading(model, ModelFileHeader.ReadHeaderFromStream(file).Metadata);
    }

    private static bool IsAffected(ITokenizer? tokenizer) => tokenizer is BpeTokenizer { MarksWordEnds: true };

    // The tokenizers of a model are fields of the model, of its options, or of a text encoder it holds.
    private static bool HoldsAffected(object owner, HashSet<object> seen)
    {
        if (!seen.Add(owner)) return false;
        for (var type = owner.GetType(); type is not null && type != typeof(object); type = type.BaseType)
        {
            foreach (var field in type.GetFields(BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.DeclaredOnly))
            {
                if (field.FieldType.IsValueType || field.FieldType == typeof(string)) continue;
                switch (field.GetValue(owner))
                {
                    case ITokenizer tokenizer when IsAffected(tokenizer):
                        return true;
                    case IModelSerializer or ModelOptions:
                        if (field.GetValue(owner) is { } part && HoldsAffected(part, seen)) return true;
                        break;
                }
            }
        }
        return false;
    }

    private sealed class ReferenceComparer : IEqualityComparer<object>
    {
        public static readonly ReferenceComparer Instance = new();

        bool IEqualityComparer<object>.Equals(object? x, object? y) => ReferenceEquals(x, y);

        int IEqualityComparer<object>.GetHashCode(object obj) => System.Runtime.CompilerServices.RuntimeHelpers.GetHashCode(obj);
    }
}
