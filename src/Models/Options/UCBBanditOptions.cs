namespace AiDotNet.Models.Options;

/// <summary>Options of <c>UCBBanditAgent</c>.</summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
public class UCBBanditOptions<T> : BanditOptions<T>
{
    /// <summary>
    /// The size c of the bonus c * sqrt(ln t / pulls). Default 2, as in Sutton &amp; Barto (2018), Section 2.7. UCB1 (Auer
    /// et al. 2002) is c = sqrt(2) for rewards between 0 and 1; scale c with the range of the rewards.
    /// </summary>
    public double ExplorationParameter { get; init; } = 2.0;
}
