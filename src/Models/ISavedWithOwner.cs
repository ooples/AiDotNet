namespace AiDotNet.Models;

/// <summary>
/// A part with weights that is not a model of its own and is saved inside the file of the model it was given to. The type
/// also has a constructor that takes a <see cref="BinaryReader"/> at the start of what <see cref="Save"/> wrote.
/// </summary>
internal interface ISavedWithOwner
{
    /// <summary>Writes everything needed to build the same part, with the weights unless the owner saves them itself.</summary>
    void Save(BinaryWriter writer);

    /// <summary>Takes the weights and settings <see cref="Save"/> wrote for a part of the same size.</summary>
    /// <exception cref="InvalidOperationException">This part has another size than the saved one.</exception>
    void Load(BinaryReader reader);
}
