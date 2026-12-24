using System;
using AiDotNet.TimeSeries;

namespace AiDotNet.Models.Options;

/// <summary>
/// The sizes, tokenizer, decoding and training settings of a Chronos-T5 model (Ansari et al. 2024), held by both
/// <see cref="ChronosOptions{T}"/> and <see cref="ChronosFinanceOptions{T}"/>.
/// </summary>
/// <remarks>
/// <para>
/// The defaults are Chronos-T5 (Small) and the paper's training recipe (section 5.2). The released sizes are Tiny
/// (d_model 256, d_ff 1024, 4 heads, 4 layers), Mini (384, 1536, 8, 4), Small (512, 2048, 8, 6), Base (768, 3072, 12, 12)
/// and Large (1024, 4096, 16, 24), all with d_kv 64. A model copies its settings when it is built, so editing them
/// afterwards does not change it.
/// </para>
/// <para><b>For Beginners:</b> Chronos turns numbers into "words" and uses a language model (a T5) to predict the next
/// ones. These settings say how large that language model is, how numbers become words, how forecasts are sampled and
/// how the model is trained. The defaults are the published ones; make the sizes smaller to train on your own data.</para>
/// </remarks>
/// <example>
/// <code>
/// var options = new ChronosOptions&lt;double&gt;
/// {
///     T5 = new ChronosT5Settings { ModelDim = 256, FeedForwardDim = 1024, NumHeads = 4, NumLayers = 4 },
/// };
/// </code>
/// </example>
public class ChronosT5Settings : IConfigurationCloneable
{
    /// <summary>Initializes the settings with the defaults.</summary>
    public ChronosT5Settings()
    {
    }

    /// <summary>Copies <paramref name="other"/>.</summary>
    /// <param name="other">The settings to copy.</param>
    /// <exception cref="ArgumentNullException">Thrown when <paramref name="other"/> is null.</exception>
    public ChronosT5Settings(ChronosT5Settings other)
    {
        if (other is null) throw new ArgumentNullException(nameof(other));
        ContextLength = other.ContextLength;
        PredictionLength = other.PredictionLength;
        NumTokens = other.NumTokens;
        LowLimit = other.LowLimit;
        HighLimit = other.HighLimit;
        ModelDim = other.ModelDim;
        FeedForwardDim = other.FeedForwardDim;
        KeyValueDim = other.KeyValueDim;
        NumHeads = other.NumHeads;
        NumLayers = other.NumLayers;
        RelativeAttentionBuckets = other.RelativeAttentionBuckets;
        RelativeAttentionMaxDistance = other.RelativeAttentionMaxDistance;
        NumSamples = other.NumSamples;
        Temperature = other.Temperature;
        TopK = other.TopK;
        TopP = other.TopP;
        LearningRate = other.LearningRate;
        WeightDecay = other.WeightDecay;
        TrainingSteps = other.TrainingSteps;
        BatchSize = other.BatchSize;
        MinPast = other.MinPast;
        MissingValueProbability = other.MissingValueProbability;
        MaxGradNorm = other.MaxGradNorm;
    }

    /// <summary>The context the model reads: the last ContextLength values (the paper's 512).</summary>
    public int ContextLength { get; set; } = 512;

    /// <summary>The steps one sampling pass predicts, and the label length in training (the paper's 64).</summary>
    public int PredictionLength { get; set; } = 64;

    /// <summary>The vocabulary: the bins plus PAD and EOS (the paper's 4096).</summary>
    public int NumTokens { get; set; } = 4096;

    /// <summary>The lowest bin center, in units of the mean scale (the paper's −15).</summary>
    public double LowLimit { get; set; } = -15.0;

    /// <summary>The highest bin center, in units of the mean scale (the paper's 15).</summary>
    public double HighLimit { get; set; } = 15.0;

    /// <summary>T5's d_model.</summary>
    public int ModelDim { get; set; } = 512;

    /// <summary>T5's d_ff.</summary>
    public int FeedForwardDim { get; set; } = 2048;

    /// <summary>T5's d_kv, the width of each attention head.</summary>
    public int KeyValueDim { get; set; } = 64;

    /// <summary>T5's attention heads.</summary>
    public int NumHeads { get; set; } = 8;

    /// <summary>The encoder's and the decoder's blocks.</summary>
    public int NumLayers { get; set; } = 6;

    /// <summary>T5's relative attention buckets.</summary>
    public int RelativeAttentionBuckets { get; set; } = 32;

    /// <summary>T5's relative attention maximum distance.</summary>
    public int RelativeAttentionMaxDistance { get; set; } = 128;

    /// <summary>The sample paths a forecast draws (the paper's 20).</summary>
    public int NumSamples { get; set; } = 20;

    /// <summary>The sampling temperature (the official 1).</summary>
    public double Temperature { get; set; } = 1.0;

    /// <summary>The top-k cut of sampling (the official 50).</summary>
    public int TopK { get; set; } = 50;

    /// <summary>The nucleus cut of sampling (the official 1, none).</summary>
    public double TopP { get; set; } = 1.0;

    /// <summary>AdamW's learning rate, decayed linearly to zero over TrainingSteps (the paper's 0.001).</summary>
    public double LearningRate { get; set; } = 0.001;

    /// <summary>AdamW's weight decay (the paper's 0.01).</summary>
    public double WeightDecay { get; set; } = 0.01;

    /// <summary>The optimizer steps (the paper's 200K).</summary>
    public int TrainingSteps { get; set; } = 200_000;

    /// <summary>The windows per step (the paper's effective batch of 256).</summary>
    public int BatchSize { get; set; } = 256;

    /// <summary>The values a training window's split point is at least past the start (the official 60).</summary>
    public int MinPast { get; set; } = 60;

    /// <summary>The largest per-window probability of dropping a value to missing in training (the official 0.2).</summary>
    public double MissingValueProbability { get; set; } = 0.2;

    /// <summary>The global gradient norm clip (the transformers default 1; 0 disables it).</summary>
    public double MaxGradNorm { get; set; } = 1.0;

    /// <summary>Checks every size and setting.</summary>
    /// <exception cref="ArgumentException">Thrown when a setting is out of range.</exception>
    public void Validate()
    {
        if (ContextLength < 1 || PredictionLength < 1)
            throw new ArgumentException("ContextLength and PredictionLength must be positive.");
        if (NumTokens <= ChronosTokenizer.SpecialTokens + 1)
            throw new ArgumentException($"NumTokens must exceed {ChronosTokenizer.SpecialTokens + 1} (the special tokens and one bin).");
        if (!IsFinite(LowLimit) || !IsFinite(HighLimit) || !(HighLimit > LowLimit))
            throw new ArgumentException("LowLimit and HighLimit must be finite and HighLimit must exceed LowLimit.");
        if (ModelDim < 1 || FeedForwardDim < 1 || KeyValueDim < 1 || NumHeads < 1 || NumLayers < 1)
            throw new ArgumentException("The T5 sizes must be positive.");
        if (RelativeAttentionBuckets < 2 || RelativeAttentionMaxDistance < 1)
            throw new ArgumentException("RelativeAttentionBuckets must be at least 2 and RelativeAttentionMaxDistance positive.");
        if (NumSamples < 1) throw new ArgumentException("NumSamples must be positive.");
        if (!IsFinite(Temperature) || Temperature <= 0)
            throw new ArgumentException("Temperature must be finite and positive.");
        if (!(TopP > 0 && TopP <= 1)) throw new ArgumentException("TopP must be in (0, 1].");
        if (TrainingSteps < 1 || BatchSize < 1 || MinPast < 0)
            throw new ArgumentException("TrainingSteps and BatchSize must be positive and MinPast non-negative.");
        if (!IsFinite(LearningRate) || !IsFinite(WeightDecay) || !IsFinite(MaxGradNorm)
            || LearningRate <= 0 || WeightDecay < 0 || MaxGradNorm < 0)
            throw new ArgumentException("Optimizer settings must be finite. LearningRate must be positive, and WeightDecay and MaxGradNorm non-negative.");
        if (!(MissingValueProbability >= 0 && MissingValueProbability < 1))
            throw new ArgumentException("MissingValueProbability must be in [0, 1).");
    }

    private static bool IsFinite(double value) => !double.IsNaN(value) && !double.IsInfinity(value);

    /// <summary>A model rebuilt from another's options gets settings of its own.</summary>
    object IConfigurationCloneable.CloneConfiguration() => new ChronosT5Settings(this);
}
