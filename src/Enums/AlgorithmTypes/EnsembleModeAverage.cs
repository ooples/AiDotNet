namespace AiDotNet.Enums.AlgorithmTypes;

/// <summary>
/// How the ensemble variants of empirical mode decomposition average an oscillation that not every noisy copy has.
/// </summary>
/// <remarks>
/// <para>Wu and Huang (2009) divide by the number of all copies, but assume that every copy has the oscillation. When some do not,
/// the paper does not say how to average.</para>
/// <para><b>For Beginners:</b> Each noisy copy is split by itself, and some copies give one oscillation more than others. This
/// decides how much such an extra oscillation counts.</para>
/// </remarks>
public enum EnsembleModeAverage
{
    /// <summary>The mean over the copies that have the oscillation, as in PyEMD.</summary>
    /// <remarks><para><b>For Beginners:</b> An oscillation found in only a few copies counts in full.</para></remarks>
    CopiesWithMode = 0,

    /// <summary>The sum divided by the number of all copies; a copy without the oscillation counts as zero.</summary>
    /// <remarks><para><b>For Beginners:</b> An oscillation found in few copies hardly counts, and its share stays in the trend.
    /// Choose it when the trend matters most and the copies differ in their number of oscillations.</para></remarks>
    AllCopies = 1
}
