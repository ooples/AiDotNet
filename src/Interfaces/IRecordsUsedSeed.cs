namespace AiDotNet.Interfaces;

/// <summary>
/// Something that draws random numbers and can say which seed they came from.
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> Many algorithms use random numbers. A seed decides which ones: the same seed gives the
/// same numbers. If you set no seed, a random one is picked for you, and this tells you which, so you can set it next
/// time and get the same result again.</para>
/// </remarks>
public interface IRecordsUsedSeed
{
    /// <summary>
    /// Gets the seed the random draws came from, or null when nothing has been drawn yet or no seed was recorded.
    /// </summary>
    int? UsedSeed { get; }
}
