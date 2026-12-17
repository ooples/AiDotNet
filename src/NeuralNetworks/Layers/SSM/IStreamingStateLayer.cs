namespace AiDotNet.NeuralNetworks.Layers.SSM;

/// <summary>
/// A recurrent sequence layer that can continue, on its next inference forward, from the state its previous
/// forward ended in, so a sequence fed in chunks (or one token at a time) gives the outputs of one full forward.
/// </summary>
/// <remarks>
/// The fused scans start every call from a zero state, so a layer that carries state runs the recurrence from the
/// carried state when it has one, and keeps whatever else is causal across calls (the short convolution's last
/// inputs). Training forwards neither read nor write the carried state, and <c>ResetState</c> clears it.
/// <see cref="HybridBlockScheduler{T}.CarriesStateAcrossCalls"/> switches it on for its blocks.
/// </remarks>
internal interface IStreamingStateLayer
{
    /// <summary>
    /// Whether an inference forward continues from the state the previous inference forward left.
    /// </summary>
    bool CarriesState { get; set; }
}
