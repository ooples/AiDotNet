using AiDotNet.AnomalyDetection.Linear;
using AiDotNet.AnomalyDetection.Statistical;

namespace AiDotNet.Helpers;

/// <summary>
/// The removed model classes whose saved files another class reads, for finding the type of a saved model.
/// </summary>
/// <remarks>
/// The table is fixed: an entry is an exact old full name and a type written here. Nothing in a file can choose another type, and
/// nothing outside this class can add one. The replacement converts the state itself, see <c>ReplacedDetector</c>.
/// </remarks>
internal static class ReplacedModelTypes
{
    private static readonly Dictionary<string, Type> Replacements = new(StringComparer.Ordinal)
    {
        ["AiDotNet.AnomalyDetection.Linear.MCDDetector`1"] = typeof(EllipticEnvelopeDetector<>),
        ["AiDotNet.Regression.MultinomialLogisticRegression`1"] = typeof(AiDotNet.Regression.LogisticRegression<>),
        ["AiDotNet.AnomalyDetection.Statistical.ESDDetector`1"] = typeof(GESDDetector<>),
        ["AiDotNet.AnomalyDetection.Statistical.ModifiedZScoreDetector`1"] = typeof(MADDetector<>),
    };

    /// <summary>The class that reads the files of a removed one, or null when the name is not in the table.</summary>
    /// <param name="assemblyQualifiedName">The full or assembly-qualified name in the file.</param>
    internal static Type? Find(string? assemblyQualifiedName)
    {
        if (assemblyQualifiedName is null) return null;

        // The full name of the class ends where its type arguments or its assembly begin.
        int end = assemblyQualifiedName.IndexOfAny(new[] { '[', ',' });
        string fullName = end < 0 ? assemblyQualifiedName : assemblyQualifiedName.Substring(0, end);
        return Replacements.TryGetValue(fullName, out Type? replacement) ? replacement : null;
    }
}
