using AiDotNet.Enums;

namespace AiDotNet.Preprocessing.TextVectorizers;

/// <summary>The options and fitted values of a <see cref="Word2VecVectorizer{T}"/>, as plain values that can be saved.</summary>
internal sealed class Word2VecVectorizerState
{
    public int VectorSize { get; set; }
    public int WindowSize { get; set; }
    public int MinCount { get; set; }
    public int Epochs { get; set; }
    public double LearningRate { get; set; }
    public int NegativeSamples { get; set; }
    public double SubsamplingThreshold { get; set; }
    public bool UseHierarchicalSoftmax { get; set; }
    public bool UseDynamicWindow { get; set; }
    public Word2VecType Architecture { get; set; }
    public Word2VecAggregation Aggregation { get; set; }
    public int? RandomState { get; set; }
    public string[] Words { get; set; } = [];
    public double[][] Vectors { get; set; } = [];
    public int[] DocumentFrequency { get; set; } = [];
    public int Documents { get; set; }
    public bool Lowercase { get; set; } = true;

    /// <summary>The excluded words in ordinal order, or null when none were given.</summary>
    public string[]? StopWords { get; set; }
}
