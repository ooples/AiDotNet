namespace AiDotNet.Attributes;

/// <summary>
/// Marks an option that is not saved with the model, because it holds training data, such as a group per row or a list of
/// row numbers, or because it is private to the user. The file carries only its name, and loading reports it. On a member of
/// a model it needs a reason; the file then does not mention the member.
/// </summary>
[AttributeUsage(AttributeTargets.Property | AttributeTargets.Field)]
internal sealed class NotSavedWithModelAttribute : Attribute
{
    public NotSavedWithModelAttribute(string? reason = null) => Reason = reason;

    public string? Reason { get; }
}
