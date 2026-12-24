namespace AiDotNet.Enums;

/// <summary>How a constraint-based method decides whether two variables are independent given others.</summary>
public enum ConditionalIndependenceTest
{
    /// <summary>Fisher's z-test of the partial correlation, for linear relations with Gaussian noise.</summary>
    FisherZ = 0,

    /// <summary>Pearson's chi-square test of counts, for categorical data. Every distinct value is a category.</summary>
    ChiSquare = 1,

    /// <summary>The likelihood-ratio (G) test of counts, for categorical data. Every distinct value is a category.</summary>
    GSquare = 2,

    /// <summary>
    /// The kernel test of Zhang et al. (2011), for relations of any form between continuous variables. Its time grows
    /// with the cube and its memory with the square of the number of samples.
    /// </summary>
    Kernel = 3
}
