namespace AiDotNet.Models.Options;

/// <summary>Options of <c>GradientBanditAgent</c>.</summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
public class GradientBanditOptions<T> : BanditOptions<T>
{
    /// <summary>The step size alpha of the preferences. Default 0.1.</summary>
    public double Alpha { get; init; } = 0.1;

    /// <summary>Whether a reward is compared with the mean of the rewards before it. Default true.</summary>
    public bool UseBaseline { get; init; } = true;
}
