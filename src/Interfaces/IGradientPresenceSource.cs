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

/// <summary>
/// A model that can tell whether its last gradient call reached any weight at all. A gradient vector of zeros does not
/// tell: the loss may not depend on the weights, or the model may be at a minimum.
/// </summary>
internal interface IGradientReachSource
{
    /// <summary>Null when the last call did not record it.</summary>
    bool? LastGradientReachedAWeight { get; }
}
