namespace AiDotNet.Clustering.Options;

/// <summary>
/// How a clustering assigns rows to its fitted clusters when the algorithm itself has no rule for that.
/// </summary>
/// <remarks>
/// <para>
/// The same rule applies to training rows and new rows, and before and after saving. With
/// <see cref="RepresentativePoints"/> and <see cref="NearestTrainingRow"/> a training row gets its fitted label.
/// </para>
/// <para><b>For Beginners:</b> Some clusterings only group the rows they were trained on. This setting decides which group
/// a new row belongs to. Keep the default unless your groups are round (then <see cref="NearestCenter"/> is enough) or you
/// want the closest fit to the training data and may store it (<see cref="NearestTrainingRow"/>).</para>
/// </remarks>
public enum ClusterPredictionRule
{
    /// <summary>
    /// Several points inside each cluster stand for it, and a row joins the cluster of the nearest one. This follows curved
    /// and uneven clusters. Points are added near the border until every training row gets its fitted label. Saved files
    /// contain the points, and a point can be equal to a training row. For sensitive data use <see cref="NearestCenter"/>.
    /// </summary>
    RepresentativePoints,

    /// <summary>
    /// A row joins the cluster with the nearest mean. It is the best rule for round or overlapping clusters: there it
    /// agrees better with a fit on all rows than the other two. It is wrong for curved clusters such as moons and rings, and a
    /// training row near a border can get another cluster than its fitted label. It is also the choice for sensitive data, since
    /// files contain only the means. The mean of a cluster with one row is that row.
    /// </summary>
    NearestCenter,

    /// <summary>
    /// A row joins the cluster of the nearest training row. This needs <see cref="ClusteringOptions{T}.SaveTrainingRows"/>,
    /// because saved files must contain the training rows. Training refuses this rule without it.
    /// </summary>
    NearestTrainingRow,

    /// <summary>
    /// Only the points that the algorithm itself chose, as in its paper: for CURE a row joins the cluster of the nearest
    /// representative. A training row can get another cluster than its fitted label. Models without such points refuse this rule.
    /// </summary>
    ModelPoints
}
