namespace AiDotNet.Models;

/// <summary>
/// An options class that treats a setting the user made differently from the same value as a default.
/// </summary>
/// <remarks>
/// Restoring saved options writes every value, which would make each of them look set. The names saved with the values say
/// which ones were. A file without them counts as "nothing set".
/// </remarks>
internal interface IRemembersSetOptions
{
    /// <summary>
    /// The names of the settings the user made, separated by commas. Writing it leaves every value as it is.
    /// </summary>
    string SetOptionNames { get; set; }
}
