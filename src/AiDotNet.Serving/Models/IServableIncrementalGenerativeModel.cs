using AiDotNet.Serving.ContinuousBatching;

namespace AiDotNet.Serving.Models;

/// <summary>
/// Capability interface for servable language models that provide native KV-cached incremental
/// generation and asynchronous token streaming without re-evaluating the full prompt on each step.
/// </summary>
/// <remarks>
/// <para>
/// <see cref="TextGenerationService"/> dispatches to this interface before falling back to
/// stateless full-context <see cref="IServableGenerativeModel{T}.Forward"/> decoding. Both the
/// built-in <see cref="ServableModelWrapper{T}"/> (continuous-batching engine) and external
/// adapters such as <see cref="CausalLanguageModelServableAdapter{T}"/> implement this contract
/// without cloning model weights.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used by the model.</typeparam>
public interface IServableIncrementalGenerativeModel<T> : IServableGenerativeModel<T>
{
    /// <summary>
    /// Gets the cumulative speculative-decoding acceptance rate if speculation is supported and
    /// has run, or <c>null</c> otherwise.
    /// </summary>
    double? SpeculationAcceptanceRate { get; }

    /// <summary>
    /// Runs an incremental generation request to completion asynchronously.
    /// </summary>
    /// <param name="request">The generation request (prompt tokens, sampling parameters, stop tokens, constraints).</param>
    /// <param name="cancellationToken">Cancels generation before completion.</param>
    /// <returns>The completed generation result.</returns>
    Task<GenerationResult<T>> GenerateIncrementalAsync(
        GenerationRequest<T> request,
        CancellationToken cancellationToken = default);

    /// <summary>
    /// Streams generated token IDs asynchronously as they are produced. End-of-sequence and stop
    /// tokens terminate the stream and are not yielded.
    /// </summary>
    /// <param name="request">The generation request.</param>
    /// <param name="eosTokenId">The resolved end-of-sequence token ID.</param>
    /// <param name="cancellationToken">Cancels streaming generation.</param>
    /// <returns>An asynchronous stream of generated token IDs.</returns>
    IAsyncEnumerable<int> StreamGenerationAsync(
        GenerationRequest<T> request,
        int eosTokenId,
        CancellationToken cancellationToken = default);
}
