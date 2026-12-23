namespace AiDotNet.Enums;

/// <summary>
/// How SPLADE combines a vocabulary word's weights over the tokens of a text.
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> Every token of a text votes for words that describe it. The votes for one word can be added
/// up, or only the strongest can count.</para>
/// </remarks>
public enum SpladePooling
{
    /// <summary>The sum of the weights (Formal et al. 2021).</summary>
    Sum,

    /// <summary>The largest weight, as in the later SPLADE models.</summary>
    Max
}
