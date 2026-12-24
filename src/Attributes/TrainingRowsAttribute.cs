namespace AiDotNet.Attributes;

/// <summary>
/// Marks fitted state from which training rows can be read and that prediction does not need. Saved files leave it out
/// unless the training data is asked for; copies in memory keep it.
/// </summary>
/// <remarks>
/// The state generator declares the member like any other and emits <c>state.LeaveOutOfFiles(...)</c> for it. A loaded
/// model has the member at its absent value, so whatever reads it must explain that it was left out. State that the
/// prediction rule compares new rows with cannot be marked: document it instead.
/// </remarks>
[AttributeUsage(AttributeTargets.Field | AttributeTargets.Property, AllowMultiple = false, Inherited = false)]
internal sealed class TrainingRowsAttribute : Attribute
{
}
