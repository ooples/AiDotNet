using AiDotNet.Configuration;
using AiDotNet.Models.Options;
using AiDotNet.Reasoning.Models;

namespace AiDotNet.NeuralNetworks.Options;

/// <summary>
/// Configuration options for the Transformer neural network.
/// </summary>
public class TransformerOptions : NeuralNetworkOptions
{
    /// <summary>
    /// Gets or sets optional reasoning configuration carried through to <c>AiModelResult.ReasonAsync</c>.
    /// </summary>
    public ReasoningConfig? Reasoning { get; set; }

    /// <summary>
    /// Gets or sets optional speculative decoding tuning for autoregressive generation.
    /// </summary>
    public SpeculativeDecodingOptions? SpeculativeDecoding { get; set; }
}
