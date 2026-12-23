namespace AiDotNet.Enums;

/// <summary>
/// How TabNet turns the scores of a step into a mask, the share of attention each column gets.
/// </summary>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> Both functions give shares that sum to 1 and set unimportant columns to exactly 0. Sparsemax sets more of
/// them to 0. Keep the default unless you want to compare.
/// </para>
/// </remarks>
public enum TabNetMaskFunction
{
    /// <summary>Sparsemax (Martins and Astudillo 2016), the paper's choice.</summary>
    Sparsemax,

    /// <summary>Entmax with alpha 1.5 (Peters et al. 2019), between softmax and sparsemax.</summary>
    Entmax15,
}
