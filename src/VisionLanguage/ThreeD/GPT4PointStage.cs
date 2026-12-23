namespace AiDotNet.VisionLanguage.ThreeD;

/// <summary>GPT4Point's two stages (Qi et al. 2024, section 3.2), each a network of its own.</summary>
public enum GPT4PointStage
{
    /// <summary>Stage 1: the querying transformer reads point clouds and text, to compare, match and retrieve them.</summary>
    Alignment,

    /// <summary>Stage 2: a frozen language model writes about what the querying transformer read from a point cloud.</summary>
    Understanding,
}
