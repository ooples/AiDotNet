namespace AiDotNet.Attributes;

/// <summary>
/// Marks persisted model state that every payload of the current format carries. Loading a payload without the entry
/// throws <see cref="System.IO.InvalidDataException"/> instead of restoring a model that lacks it: readers accept only
/// the current format, and a model whose other state is meaningless without this entry must not load half-restored.
/// </summary>
/// <remarks>
/// The state generator emits <c>state.RequiredInPayload(...)</c> for the member; entries without this attribute keep
/// restoring from payloads that do not carry them.
/// </remarks>
[AttributeUsage(AttributeTargets.Field | AttributeTargets.Property, AllowMultiple = false, Inherited = false)]
internal sealed class RequiredStateAttribute : Attribute
{
}
