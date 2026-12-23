using AiDotNet.Interfaces;

namespace AiDotNet.Diffusion.Conditioning;

/// <summary>
/// One text encoder's contribution to SDXL or Stable Diffusion 3, as diffusers' <c>encode_prompt</c> takes it: the denoiser reads
/// the output of the second-to-last block, before the final norm, while pooling reads the final normalized state.
/// </summary>
/// <remarks>Only a CLIP conditioner running its own encoder has a second-to-last block to read. Any other conditioner
/// supplies its encoding for both.</remarks>
/// <typeparam name="T">The numeric type.</typeparam>
internal static class SdxlTextEncoding<T>
{
    /// <summary>The cross-attention states of <paramref name="prompt"/> and the encoding to pool.</summary>
    public static (Tensor<T> Sequence, Tensor<T> Encoded) Encode(IConditioningModule<T> conditioner, string prompt) =>
        Encode(conditioner, conditioner.Tokenize(prompt));

    /// <summary>The same for the empty prompt.</summary>
    public static (Tensor<T> Sequence, Tensor<T> Encoded) Unconditional(IConditioningModule<T> conditioner)
    {
        if (conditioner is CLIPTextConditioner<T>) return Encode(conditioner, string.Empty);
        var encoded = conditioner.GetUnconditionalEmbedding(1);
        return (encoded, encoded);
    }

    /// <summary>The same for token ids <c>[batch, length]</c>.</summary>
    public static (Tensor<T> Sequence, Tensor<T> Encoded) Encode(IConditioningModule<T> conditioner, Tensor<T> tokenIds)
    {
        if (conditioner is CLIPTextConditioner<T> { RunsDefaultEncoder: true } clip) return clip.EncodeWithPenultimate(tokenIds);
        var encoded = conditioner.EncodeText(tokenIds);
        return (encoded, encoded);
    }
}
