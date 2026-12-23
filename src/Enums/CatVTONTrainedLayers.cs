namespace AiDotNet.Enums;

/// <summary>The layers of CatVTON's denoiser that training changes.</summary>
/// <remarks>
/// <para>
/// The paper trains each of these sets and finds similar quality, so it settles on the smallest (Sec. 3.2 and Table 4).
/// </para>
/// <para><b>For Beginners:</b> The model starts from a network that can already draw. Changing only a small part of it takes less
/// memory and time, and the network forgets less of what it knew.</para>
/// </remarks>
public enum CatVTONTrainedLayers
{
    /// <summary>The self-attention layers, where the person and the garment meet: 49.57 million weights at full size.</summary>
    SelfAttention = 0,

    /// <summary>The whole transformer at each attention site.</summary>
    TransformerBlocks = 1,

    /// <summary>Every layer of the denoiser.</summary>
    WholeNetwork = 2
}
