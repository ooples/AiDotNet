using AiDotNet.Enums;

namespace AiDotNet.Preprocessing.TextVectorizers;

/// <summary>The options and fitted values of a <see cref="Doc2VecVectorizer{T}"/>, as plain values that can be saved.</summary>
internal sealed class Doc2VecVectorizerState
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
    public Doc2VecArchitecture Architecture { get; set; }
    public int InferenceEpochs { get; set; }
    public int? RandomState { get; set; }
    public string[] Words { get; set; } = [];
    public double[] Counts { get; set; } = [];

    /// <summary>One row per word and a last one that pads the windows, row after row.</summary>
    public double[] InputWeights { get; set; } = [];
    public double[] OutputWeights { get; set; } = [];
    public double[] NodeWeights { get; set; } = [];

    /// <summary>The seed the fit used; inference starts from it.</summary>
    public int FittedSeed { get; set; }
    public int Documents { get; set; }
    public bool Lowercase { get; set; } = true;

    /// <summary>The excluded words in ordinal order, or null when none were given.</summary>
    public string[]? StopWords { get; set; }
}
