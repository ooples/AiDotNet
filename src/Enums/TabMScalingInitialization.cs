namespace AiDotNet.Enums;

/// <summary>What the scales that make TabM's members different start with.</summary>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> All members would learn the same if they started the same. These random starting values keep them
/// apart.
/// </para>
/// </remarks>
public enum TabMScalingInitialization
{
    /// <summary>1 or -1, each as likely.</summary>
    RandomSigns,

    /// <summary>A normal distribution with mean 0 and deviation 1.</summary>
    Normal,
}
