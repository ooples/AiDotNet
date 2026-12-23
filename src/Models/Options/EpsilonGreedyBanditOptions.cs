namespace AiDotNet.Models.Options;

/// <summary>Options of <c>EpsilonGreedyBanditAgent</c>.</summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
public class EpsilonGreedyBanditOptions<T> : BanditOptions<T>
{
    /// <summary>The probability of a random arm during training. Default 0.1.</summary>
    public double Epsilon { get; init; } = 0.1;
}
