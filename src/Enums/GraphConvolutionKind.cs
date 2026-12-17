namespace AiDotNet.Enums;

/// <summary>
/// The spectral graph convolution a spatio-temporal graph model applies to its node features
/// (STGCN, Yu et al. 2018, Sec. 3.2).
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> A graph convolution mixes each node's features with its neighbours'. Both kinds
/// normalize the adjacency first, so a node with many neighbours is not scaled up by its degree.</para>
/// </remarks>
public enum GraphConvolutionKind
{
    /// <summary>
    /// The Chebyshev polynomial filter sum_k theta_k T_k(L~) H of order K (STGCN eq. 5), with the scaled Laplacian
    /// L~ = 2 L / lambda_max - I, L = I - D^-1/2 A D^-1/2 and lambda_max = 2. The coefficients theta_k are learned.
    /// </summary>
    Chebyshev,

    /// <summary>
    /// The first-order approximation D~^-1/2 (A + I) D~^-1/2 H (STGCN eq. 7; Kipf and Welling 2017), with
    /// D~ the degrees of A + I.
    /// </summary>
    FirstOrder
}
