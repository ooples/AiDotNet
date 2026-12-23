namespace AiDotNet.Interfaces;

/// <summary>
/// A model that can tell which parameters its last <c>ComputeGradients</c> call found a gradient for. The flat gradient
/// vector holds zeros for the others (buffers, frozen parameters, parameters the loss did not reach), which cannot be
/// told from a zero gradient.
/// </summary>
internal interface IGradientPresenceSource
{
    /// <summary>
    /// One entry per run of the flat gradient vector, in its order, or null when the last call did not record them.
    /// </summary>
    IReadOnlyList<(int Length, bool HasGradient)>? LastGradientRuns { get; }
}
