using AiDotNet.Models;

namespace AiDotNet.Diffusion;

/// <summary>The networks a diffusion model was given: its registered components are saved with it, others are not.</summary>
public abstract partial class DiffusionModelBase<T> : INestedWeightOwner
{
    bool INestedWeightOwner.HasWeights => true;

    bool INestedWeightOwner.SavesWeightsOf(object nested)
        => ParameterComponents.Any(component => ReferenceEquals(component, nested)
            || component is AiDotNet.Models.Parameters.ComponentAccessorParameterSource<T> accessor && ReferenceEquals(accessor.Current, nested));

    /// <summary>Runs after a load gave a network that is no component of this model, such as a second text encoder, other weights.</summary>
    private protected virtual void OnNestedWeightsLoaded()
        => OnParametersRestored();
}
