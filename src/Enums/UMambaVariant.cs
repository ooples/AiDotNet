namespace AiDotNet.Enums;

/// <summary>
/// The two U-Mamba networks: where the Mamba layers sit in nnU-Net's residual encoder-decoder.
/// </summary>
/// <remarks>
/// <para>
/// <b>Reference:</b> Ma, Li and Wang, "U-Mamba: Enhancing Long-range Dependency for Biomedical Image Segmentation",
/// arXiv 2024.
/// </para>
/// </remarks>
public enum UMambaVariant
{
    /// <summary>U-Mamba_Bot: one Mamba layer on the bottleneck features.</summary>
    Bot,

    /// <summary>U-Mamba_Enc: a Mamba layer after every other encoder stage, the last included.</summary>
    Enc
}
