namespace AiDotNet.Enums;

/// <summary>
/// Which settings a GANomaly detector uses where its paper and its authors' program differ.
/// </summary>
/// <remarks>
/// <b>For Beginners:</b> The authors' program trains more slowly than the paper says and measures the difference between two
/// codes in another way. Choose the one whose results you want to reproduce.
/// </remarks>
public enum GANomalyVariant
{
    /// <summary>
    /// The paper: a learning rate of 0.002, and the sum of absolute differences as the score (equation 5).
    /// </summary>
    Paper = 0,

    /// <summary>
    /// The authors' program: a learning rate of 0.0002, the mean of squared differences as the score, and a discriminator that
    /// starts again when it has become perfect.
    /// </summary>
    AuthorsCode = 1,
}
