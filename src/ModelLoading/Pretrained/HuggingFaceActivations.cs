using AiDotNet.ActivationFunctions;

namespace AiDotNet.ModelLoading.Pretrained;

/// <summary>Maps a Hugging Face <c>hidden_act</c> name to the activation Transformers applies for it.</summary>
internal static class HuggingFaceActivations
{
    public static IActivationFunction<T> Create<T>(string name) => (name ?? string.Empty).ToLowerInvariant() switch
    {
        "silu" or "swish" => new SiLUActivation<T>(),
        // Transformers' "gelu" is the exact erf form; the tanh approximation has its own names.
        "gelu" => new ExactGELUActivation<T>(),
        "gelu_pytorch_tanh" or "gelu_new" or "gelu_fast" => new GELUActivation<T>(),
        "relu" => new ReLUActivation<T>(),
        _ => throw new NotSupportedException($"Unsupported Hugging Face activation '{name}'."),
    };
}
