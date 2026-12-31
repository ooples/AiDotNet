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
    /// <value>The reasoning configuration, or <c>null</c> to use per-call or default reasoning settings.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Set this property to control default multi-step reasoning behavior
    /// (such as maximum steps or temperature) when calling <c>ReasonAsync</c> on the built model result.</para>
    /// </remarks>
    [AiDotNet.Attributes.OptionBehaviourExempt("Post-build reasoning configuration for AiModelResult.ReasonAsync; does not alter model training or Predict outputs. Covered by Bucket9_AdvancedAITests.")]
    public ReasoningConfig? Reasoning { get; set; }

    /// <summary>
    /// Gets or sets optional speculative decoding tuning for autoregressive generation.
    /// </summary>
    /// <value>The speculative decoding options, or <c>null</c> to use the inference optimization defaults.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Set this property to enable or tune speculative decoding for faster
    /// autoregressive token generation when <c>ConfigureInferenceOptimizations</c> is not explicitly overridden.</para>
    /// </remarks>
    [AiDotNet.Attributes.OptionBehaviourExempt("Inference-time speculative decoding tuning; does not alter model training or single-pass Predict outputs.")]
    public SpeculativeDecodingOptions? SpeculativeDecoding { get; set; }
}
