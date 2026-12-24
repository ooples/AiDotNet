namespace AiDotNet.Enums;

/// <summary>
/// How a kernel's coefficient gamma is derived from the training data when no value is given.
/// </summary>
/// <remarks>
/// <para>
/// A gamma that is given always wins over the mode.
/// </para>
/// <para>
/// <b>For Beginners:</b> Gamma decides how close two rows must be to count as similar. A good value depends on how large the
/// numbers in your data are, so it is better to derive it from the data than to guess it.
/// </para>
/// </remarks>
public enum KernelGammaMode
{
    /// <summary>
    /// 1 / (number of columns * variance of all training values), or 1 for data without variance. It adapts to the size of the
    /// values. scikit-learn calls it "scale".
    /// </summary>
    Scale = 0,

    /// <summary>
    /// 1 / number of columns. It suits columns that were already scaled to a variance of about 1; with larger values nearly every
    /// new row looks like an outlier. scikit-learn calls it "auto".
    /// </summary>
    Auto = 1,
}
