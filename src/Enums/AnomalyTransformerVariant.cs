namespace AiDotNet.Enums;

/// <summary>
/// Which published version of the Anomaly Transformer the detector follows.
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> The paper, the program of its authors and the version in the PyOD library differ in their settings
/// and in some formulas, so they give different scores. Keep <see cref="Paper"/> unless you want to compare with one of the
/// two programs.</para>
/// </remarks>
public enum AnomalyTransformerVariant
{
    /// <summary>
    /// The paper's settings and formulas. Where the paper is silent, the authors' program decides.
    /// </summary>
    Paper = 0,

    /// <summary>
    /// The settings of the authors' program: overlapping training windows, batches of 256, 3 epochs, the mean instead of the sum of
    /// the squared errors of a row, and a temperature of 50 on the discrepancy, which is summed over the layers in the score.
    /// </summary>
    AuthorsCode = 1,

    /// <summary>
    /// PyOD's network and training: learned positions, one prior width per head, and widths trained in a step of their own that
    /// increases the discrepancy where the paper decreases it.
    /// </summary>
    PyOD = 2,
}
