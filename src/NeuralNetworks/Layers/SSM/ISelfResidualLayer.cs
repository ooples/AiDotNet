namespace AiDotNet.NeuralNetworks.Layers.SSM;

/// <summary>
/// A sequence-mixing layer that can run either as a complete residual block (its default, used when the layer is
/// stacked on its own) or as a bare mixer whose caller adds the residual.
/// </summary>
/// <remarks>
/// <see cref="HybridBlockScheduler{T}"/> computes <c>h + mixer(RMSNorm(h))</c> per block, so it switches its blocks
/// to the bare-mixer form; a block that also added its own input counted the residual twice (#3020).
/// </remarks>
internal interface ISelfResidualLayer
{
    /// <summary>
    /// Whether the layer adds its own input to its output (true) or returns the mixer output alone (false).
    /// </summary>
    bool AppliesOwnResidual { get; set; }
}
