namespace AiDotNet.Models.Results;

/// <summary>
/// A further model inside a saved result, such as a member of a deep ensemble.
/// </summary>
/// <typeparam name="T">The numeric type of the model.</typeparam>
/// <typeparam name="TInput">The input type of the model.</typeparam>
/// <typeparam name="TOutput">The output type of the model.</typeparam>
/// <remarks>When both skeleton and state are absent, the entry refers to the result's own model.</remarks>
internal sealed class SavedModel<T, TInput, TOutput>
{
    /// <summary>The model's type and constructor arguments, to create the instance that reads the state.</summary>
    [JsonProperty(NullValueHandling = NullValueHandling.Ignore)]
    internal IFullModel<T, TInput, TOutput>? Skeleton { get; private set; }

    /// <summary>The bytes of the model's own serializer.</summary>
    [JsonProperty(NullValueHandling = NullValueHandling.Ignore)]
    internal byte[]? State { get; private set; }

    /// <summary>Columns in the order the member learned them, after shared preprocessing.</summary>
    [JsonProperty(NullValueHandling = NullValueHandling.Ignore)]
    internal List<int>? SelectedFeatureIndices { get; private set; }

    internal static SavedModel<T, TInput, TOutput> Of(IFullModel<T, TInput, TOutput> model,
        bool isPrimary, List<int>? features)
    {
        var snapshot = new SavedModel<T, TInput, TOutput> { SelectedFeatureIndices = features };
        if (isPrimary) return snapshot;
        using (ModelPersistenceGuard.InternalOperation())
        {
            snapshot.Skeleton = model;
            snapshot.State = model.Serialize();
            return snapshot;
        }
    }

    internal IFullModel<T, TInput, TOutput>? Restore()
    {
        if (Skeleton is null && State is null) return null;
        if (Skeleton is null || State is null)
            throw new InvalidOperationException("A saved ensemble member must contain both its model skeleton and fitted state.");
        using (ModelPersistenceGuard.InternalOperation())
        using (AiDotNet.NeuralNetworks.SerializedArchitectureAdoption.Begin())
        {
            Skeleton.Deserialize(State);
        }

        return Skeleton;
    }
}
