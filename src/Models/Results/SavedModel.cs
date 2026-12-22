namespace AiDotNet.Models.Results;

/// <summary>
/// A further model inside a saved result, such as a member of a deep ensemble.
/// </summary>
/// <typeparam name="T">The numeric type of the model.</typeparam>
/// <typeparam name="TInput">The input type of the model.</typeparam>
/// <typeparam name="TOutput">The output type of the model.</typeparam>
/// <remarks>Without a skeleton it stands for the result's own model, which the file already holds.</remarks>
internal sealed class SavedModel<T, TInput, TOutput>
{
    /// <summary>The model's type and constructor arguments, to create the instance that reads the state.</summary>
    [JsonProperty(NullValueHandling = NullValueHandling.Ignore)]
    internal IFullModel<T, TInput, TOutput>? Skeleton { get; private set; }

    /// <summary>The bytes of the model's own serializer.</summary>
    [JsonProperty(NullValueHandling = NullValueHandling.Ignore)]
    internal byte[]? State { get; private set; }

    internal static SavedModel<T, TInput, TOutput> Of(IFullModel<T, TInput, TOutput> model)
    {
        using (ModelPersistenceGuard.InternalOperation())
        {
            return new SavedModel<T, TInput, TOutput> { Skeleton = model, State = model.Serialize() };
        }
    }

    internal IFullModel<T, TInput, TOutput>? Restore()
    {
        if (Skeleton is null || State is null) return Skeleton;
        using (ModelPersistenceGuard.InternalOperation())
        using (AiDotNet.NeuralNetworks.SerializedArchitectureAdoption.Begin())
        {
            Skeleton.Deserialize(State);
        }

        return Skeleton;
    }
}
