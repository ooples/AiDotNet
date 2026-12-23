namespace AiDotNet.Attributes;

/// <summary>
/// Declares that the paper behind a model states no value for any setting of this options class, and records what was checked.
/// </summary>
/// <remarks>
/// <para>
/// An options class whose model cites a paper normally declares the paper's values with <see cref="PaperDefaultAttribute"/>;
/// the build reports one that declares none (ADNOPT002). Some papers state no such value. This attribute says so instead of
/// inventing one. A blank reason is a build error (ADNOPT004), and so is using it together with a
/// <see cref="PaperDefaultAttribute"/> (ADNOPT003).
/// </para>
/// <para>
/// Write in the reason which text was read. If the text was not accessible, say that.
/// </para>
/// <para>
/// <b>For Beginners:</b> Many papers say which settings they used, and the tests check that the library uses the same. This
/// attribute marks the settings of a model whose paper names none, so nobody has to wonder whether that check was forgotten.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// using AiDotNet.Attributes;
/// using AiDotNet.Models.Options;
///
/// [NoPaperDefaults("Smith 1990, full text read: the estimate has no settings.")]
/// public class MyEstimatorOptions : ModelOptions
/// {
/// }
/// </code>
/// </example>
[AttributeUsage(AttributeTargets.Class, AllowMultiple = false, Inherited = false)]
public sealed class NoPaperDefaultsAttribute : Attribute
{
    /// <summary>Declares that the paper states no value for the settings of this class.</summary>
    /// <param name="reason">What was checked, and what it showed. Required, and not blank (ADNOPT004).</param>
    public NoPaperDefaultsAttribute(string reason)
    {
        Reason = reason;
    }

    /// <summary>What was checked, and what it showed.</summary>
    public string Reason { get; }
}
