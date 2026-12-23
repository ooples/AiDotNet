using AiDotNet.Enums;

namespace AiDotNet.CausalDiscovery;

/// <summary>Corrects p-values for the number of tests.</summary>
internal static class PValueCorrection
{
    /// <summary>
    /// The adjusted p-values of <paramref name="method"/>, in the order of <paramref name="pValues"/>; unchanged for
    /// <see cref="FalseDiscoveryRateMethod.None"/>.
    /// </summary>
    public static double[] Adjust(double[] pValues, FalseDiscoveryRateMethod method)
        => throw new NotImplementedException("The correction of p-values is added separately.");
}
