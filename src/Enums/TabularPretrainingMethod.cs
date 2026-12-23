namespace AiDotNet.Enums;

/// <summary>
/// What a tabular network learns to do on rows without answers, before it is trained on rows with answers.
/// </summary>
/// <remarks>
/// <para>Huang et al. 2020, "TabTransformer", section 2.</para>
/// <para><b>For Beginners:</b> Both methods spoil a few cells of each row and let the network find out what was there or
/// which cells are wrong. To do that well it has to learn how the columns belong together.</para>
/// </remarks>
public enum TabularPretrainingMethod
{
    /// <summary>Some categories are replaced by others, and the network tells for every cell whether it was replaced.</summary>
    ReplacedTokenDetection,

    /// <summary>Some categories are marked as missing, and the network names the original ones.</summary>
    MaskedLanguageModeling,
}
