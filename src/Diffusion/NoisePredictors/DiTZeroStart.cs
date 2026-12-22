namespace AiDotNet.Diffusion.NoisePredictors;

/// <summary>The layers of a <see cref="DiTNoisePredictor{T}"/> that start at zero. Papers that share the network differ here.</summary>
[Flags]
internal enum DiTZeroStart
{
    /// <summary>Every layer starts at random values.</summary>
    None = 0,

    /// <summary>The output layer: the untrained network predicts zero.</summary>
    Output = 1,

    /// <summary>Each block's modulation: the untrained block is the identity.</summary>
    BlockModulation = 2,

    /// <summary>The modulation before the output layer.</summary>
    FinalModulation = 4,

    /// <summary>The output projection of each cross-attention.</summary>
    CrossAttention = 8,

    /// <summary>The second layer of each feed-forward network.</summary>
    FeedForward = 16,

    /// <summary>DiT's own start (facebookresearch/DiT, models.py, initialize_weights).</summary>
    DiT = Output | BlockModulation | FinalModulation,
}
