namespace AiDotNet.Enums;

/// <summary>
/// How a linear support vector classifier handles more than two classes.
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> Keep <see cref="OneVsRest"/>. It is faster and usually predicts as well.
/// </para>
/// </remarks>
public enum LinearSvmMultiClass
{
    /// <summary>One classifier per class, which separates it from all others.</summary>
    OneVsRest = 0,

    /// <summary>
    /// One problem for all classes together, by Crammer and Singer. It has its own loss: how far the best other class comes
    /// within one of the true class.
    /// </summary>
    CrammerSinger = 1,
}
