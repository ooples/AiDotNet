using AiDotNet.Enums;

namespace AiDotNet.Preprocessing.TextVectorizers;

/// <summary>The options and fitted values of a <see cref="SIFVectorizer{T}"/>, as plain values that can be saved.</summary>
internal sealed class SIFVectorizerState
{
    public double Alpha { get; set; }
    public bool RemovePrincipalComponent { get; set; }
    public int PrincipalComponentCount { get; set; }
    public int VectorSize { get; set; }
    public string[] Words { get; set; } = [];
    public double[][] Vectors { get; set; } = [];

    /// <summary>The words the fit counted, known or not, with their share of the corpus in <see cref="Frequencies"/>.</summary>
    public string[] CountedWords { get; set; } = [];
    public double[] Frequencies { get; set; } = [];
    public double[][] PrincipalComponents { get; set; } = [];
    public int Documents { get; set; }
    public bool Lowercase { get; set; } = true;

    /// <summary>The excluded words in ordinal order, or null when none were given.</summary>
    public string[]? StopWords { get; set; }
}
