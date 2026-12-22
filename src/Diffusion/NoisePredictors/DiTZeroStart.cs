namespace AiDotNet.Diffusion.NoisePredictors;

/// <summary>The layers of a <see cref="DiTNoisePredictor{T}"/> that start at zero. Papers that share the network differ here.</summary>
/// <remarks>
/// <para>
/// Not verified: for the models below the start is assumed from DiT, no official source found.
/// </para>
/// <list type="bullet">
/// <item><description>The official network code states no start: LTX-Video, MAGI-1, Step-Video, Allegro.</description></item>
/// <item><description>The official repository is gone or holds no network code: Mochi 1 (and its preview), Oasis, SkyReels V1,
/// GameGen-X, Snap Video, Loong.</description></item>
/// <item><description>No official code found: Sora, Sora 2, Kling, Kling 2.6, Luma Ray 2 and 3, Veo, Veo 3, Pika 2.1, Runway
/// Gen-4, Movie Gen, MiniMax Video, Seedance 1, VideoPoet, Emu Video, Emu Video 2, Genie 2, UniSim, Udio.</description></item>
/// <item><description>The joint transformers (<see cref="MMDiTNoisePredictor{T}"/>): Stable Diffusion 3 and 3.5 and FLUX.1. Their
/// repositories hold inference code only; that they start like DiT is a conclusion from the Stable Diffusion 3 paper, which
/// builds on it.</description></item>
/// </list>
/// </remarks>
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
