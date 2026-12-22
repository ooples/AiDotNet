namespace AiDotNet.Enums;

/// <summary>
/// How p-values are corrected to control the false discovery rate, the expected share of false findings among all
/// findings.
/// </summary>
public enum FalseDiscoveryRateMethod
{
    /// <summary>No correction.</summary>
    None = 0,

    /// <summary>Benjamini and Hochberg (1995). Valid for independent or positively dependent tests.</summary>
    BenjaminiHochberg = 1,

    /// <summary>Benjamini and Yekutieli (2001). Valid under any dependence between the tests, and stricter.</summary>
    BenjaminiYekutieli = 2
}
