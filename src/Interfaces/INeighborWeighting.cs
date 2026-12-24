namespace AiDotNet.Interfaces;

/// <summary>
/// Decides how much each of the nearest neighbors counts in a prediction.
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> Use this when none of the built-in weighting schemes fits, for example to ignore every
/// neighbor beyond a distance that means something in your data.</para>
/// </remarks>
public interface INeighborWeighting
{
    /// <summary>
    /// Computes the weights of one row's neighbors.
    /// </summary>
    /// <param name="distances">The distances to the neighbors, nearest first.</param>
    /// <returns>
    /// One finite weight of zero or more per neighbor, with at least one above zero. Only their ratios matter.
    /// </returns>
    double[] GetWeights(double[] distances);
}
