namespace AiDotNet.Enums;

/// <summary>How a table generator turns noise into a row.</summary>
public enum TabularGenerationProcess
{
    /// <summary>
    /// Diffusion, the method of TabDDPM (Kotelnikov et al. 2023): numbers lose Gaussian noise and categories are redrawn, in a
    /// fixed number of small random steps.
    /// </summary>
    Diffusion = 0,

    /// <summary>
    /// Variational flow matching, the method of TabbyFlow (Guzman-Cordero, Eijkelboom and van de Meent 2025, "Exponential Family
    /// Variational Flow Matching for Tabular Data Generation"): the network names the row it expects at the end, and noise
    /// moves towards it along a smooth path.
    /// </summary>
    /// <remarks>
    /// The training target and the sampling are TabbyFlow's. The network and its training length are the ones TabDDPM is set to;
    /// the paper uses a larger network with attention between the columns.
    /// </remarks>
    VariationalFlowMatching = 1,
}
