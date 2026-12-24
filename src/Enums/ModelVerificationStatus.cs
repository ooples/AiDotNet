namespace AiDotNet.Enums;

/// <summary>
/// Says what a model has been checked against.
/// </summary>
/// <remarks>
/// <para>
/// A model gets a status other than <see cref="NotYetVerified"/> only when continuous integration has proven every point of
/// the project's definition of done for it: its output and training step match the reference, its options and features do
/// what they say, it works through the builder, it is fast enough, and it has no known problems.
/// </para>
/// <para><b>For Beginners:</b> Many models here are rewritten from research papers. This tells you how sure we are that
/// ours behaves like the original, and what "the original" was. <see cref="NotYetVerified"/> does not mean that a model is
/// wrong. It means that nobody has proven yet that it is right.
/// </para>
/// </remarks>
public enum ModelVerificationStatus
{
    /// <summary>Not every check has passed yet.</summary>
    NotYetVerified = 0,

    /// <summary>Matches the authors' own code, or the library that defines the model.</summary>
    VerifiedAgainstOfficialCode = 1,

    /// <summary>Matches a well-known implementation by someone else, because there is no official code.</summary>
    VerifiedAgainstIndependentCode = 2,

    /// <summary>Matches values derived by hand from the paper's formulas, because there is no code to compare with.</summary>
    VerifiedAgainstPaperOnly = 3,

    /// <summary>Our own approximation of a model whose details are not public.</summary>
    Approximation = 4,
}
