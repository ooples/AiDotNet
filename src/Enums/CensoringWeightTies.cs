namespace AiDotNet.Enums;

/// <summary>
/// Chooses the censoring weight of a subject whose event happened at the same time as someone else's censoring.
/// </summary>
/// <remarks>
/// <para>
/// The scores for censored data divide by G, the probability of still being under observation. The two settings differ
/// only when an event and a censoring share a time.
/// </para>
/// <para><b>For Beginners:</b> Some subjects leave a study early, so the ones who stay count a little more. This setting
/// says how much more when somebody left on the very day another subject's event happened. Keep the default unless you
/// compare your numbers with a tool that uses the other rule.</para>
/// </remarks>
public enum CensoringWeightTies
{
    /// <summary>
    /// An event at time u has the weight 1/G(u-), with G just before u. An event at u is seen whenever the censoring
    /// comes at u or later, so this is its exact probability, and the weights add up to the number of subjects.
    /// </summary>
    BeforeCensoring,

    /// <summary>
    /// An event at time u has the weight 1/G(u), the form printed in the papers for times without ties. With ties it
    /// gives such an event a larger weight than <see cref="BeforeCensoring"/> does.
    /// </summary>
    AtCensoring
}
