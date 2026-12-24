namespace AiDotNet.Enums;

/// <summary>
/// How a k-nearest-neighbour anomaly detector turns the distances to the k nearest neighbours into one score.
/// </summary>
/// <remarks>
/// <b>For Beginners:</b> Every row gets k distances. This picks which single number represents them.
/// </remarks>
public enum KNNScoreMethod
{
    /// <summary>The distance to the k-th neighbour (Ramaswamy et al. 2000), PyOD's default.</summary>
    Largest = 0,

    /// <summary>The average of the k distances (Angiulli and Pizzuti 2002).</summary>
    Mean = 1,

    /// <summary>The median of the k distances, which one very near or far neighbour cannot move.</summary>
    Median = 2
}
