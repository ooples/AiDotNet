namespace AiDotNet.Enums;

/// <summary>
/// How DirectLiNGAM measures which variable is not caused by the others (the <c>measure</c> of the Python package lingam).
/// </summary>
public enum LingamMeasure
{
    /// <summary>The pairwise likelihood ratio of Hyvarinen and Smith (2013), <c>pwling</c>. Fast.</summary>
    PairwiseLikelihood = 0,

    /// <summary>The kernel estimate of mutual information of Bach and Jordan (2002), <c>kernel</c>. It makes fewer
    /// assumptions about the noise and takes much longer.</summary>
    Kernel = 1
}
