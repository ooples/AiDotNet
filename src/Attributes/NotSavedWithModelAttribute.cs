namespace AiDotNet.Attributes;

/// <summary>
/// Marks an option that is not saved with the model, because it holds training data, such as a group per row or a list of
/// row numbers, or because it is private to the user. The file carries only its name, and loading reports it.
/// </summary>
[AttributeUsage(AttributeTargets.Property)]
internal sealed class NotSavedWithModelAttribute : Attribute
{
}
