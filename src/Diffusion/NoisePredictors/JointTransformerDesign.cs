namespace AiDotNet.Diffusion.NoisePredictors;

/// <summary>What sets a transformer with joint blocks apart from Stable Diffusion 3's, beyond <see cref="MMDiTOptions"/>.</summary>
internal sealed class JointTransformerDesign
{
    /// <summary>The number of single-stream blocks after the joint ones.</summary>
    public int NumSingleLayers { get; set; }

    /// <summary>
    /// The channels of a head that rotate with the sequence, row and column position and, as a fourth axis, with a text token's
    /// place in the text. Null adds Stable Diffusion 3's position table to the image tokens instead.
    /// </summary>
    public int[]? RotaryAxes { get; set; }

    /// <summary>The base of the rotary frequencies.</summary>
    public double RotaryTheta { get; set; } = 10000;

    /// <summary>The guidance scale a guidance-distilled network embeds when none is given. Null: the network reads none.</summary>
    public double? EmbeddedGuidance { get; set; }

    /// <summary>Whether the last joint block updates its text although nothing reads it, as FLUX.1's stores those weights.</summary>
    public bool KeepsLastText { get; set; }

    /// <summary>Whether a predicted patch is ordered [channel, y, x], like the embedded one, instead of [y, x, channel].</summary>
    public bool PredictsChannelFirst { get; set; }

    /// <summary>
    /// Whether this is FLUX.2's network: no layer has a bias, all joint blocks share one modulation per stream and all
    /// single-stream blocks another, and half of each feed-forward network's first layer gates the other half (SwiGLU).
    /// </summary>
    public bool IsFlux2 { get; set; }

    /// <summary>The name of the patch embedding in diffusers' state dict.</summary>
    public string PatchEmbeddingName { get; set; } = "pos_embed.proj";
}
