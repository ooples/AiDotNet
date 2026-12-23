namespace AiDotNet.Enums;

/// <summary>The published FLUX.2 models.</summary>
public enum Flux2Variant
{
    /// <summary>FLUX.2 [dev]: 32 billion parameters, reads the guidance scale as an input.</summary>
    Dev,
    /// <summary>FLUX.2 [klein] 4B: the small network, distilled to 4 steps without guidance.</summary>
    Klein4B,
    /// <summary>FLUX.2 [klein] 9B: the middle network, distilled to 4 steps without guidance.</summary>
    Klein9B,
    /// <summary>FLUX.2 [klein] base 4B: the small network before its distillation.</summary>
    KleinBase4B,
    /// <summary>FLUX.2 [klein] base 9B: the middle network before its distillation.</summary>
    KleinBase9B
}
