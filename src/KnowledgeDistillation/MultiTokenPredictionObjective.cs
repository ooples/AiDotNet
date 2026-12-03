using System;
using System.Collections.Generic;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.KnowledgeDistillation;

/// <summary>
/// The DeepSeek-V3 multi-token prediction (MTP) auxiliary objective added to a knowledge-distillation step: <c>D</c>
/// sequential <see cref="MultiTokenPredictionHeadLayer{T}"/> modules attached to a token-level student, trained with
/// <c>weight * mean_k CE_k</c> next to the distillation loss.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// The student must be a <see cref="NeuralNetworkBase{T}"/> whose first layer is an <see cref="EmbeddingLayer{T}"/>
/// over token ids (<c>[batch, sequence]</c>) and whose last layer is the output head mapping the final hidden state
/// (<c>[.., d]</c>) to vocabulary logits. The main head at position <c>i</c> predicts token <c>t_{i+1}</c>; depth
/// <c>k</c> (1-based) combines <c>h_i^{k-1}</c> (the trunk's final hidden state for <c>k = 1</c>) with
/// <c>Emb(t_{i+k})</c> and predicts <c>t_{i+k+1}</c> through the shared output head, for every position with such a
/// target (DeepSeek-V3 Section 2.2, Eq. 21 to 25). The embedding layer and output head are shared, so they receive the
/// MTP gradient too, as in the paper.
/// </para>
/// <para>
/// The final hidden states are recomputed by running the student's layers before the output head on the step's input
/// within the same gradient tape, so the auxiliary gradient reaches the trunk without changing the student's own
/// forward. The heads are attached to the student as training-only extra layers for the duration of training and are
/// detached afterwards unless they are kept for export.
/// </para>
/// </remarks>
internal sealed class MultiTokenPredictionObjective<T>
{
    private readonly NeuralNetworkBase<T> _student;
    private readonly ILayer<T> _embedding;
    private readonly ILayer<T> _outputHead;
    private readonly MultiTokenPredictionHeadLayer<T>[] _heads;
    private readonly double _weight;
    private Tensor<T>? _currentTokens;

    private MultiTokenPredictionObjective(
        NeuralNetworkBase<T> student, ILayer<T> embedding, ILayer<T> outputHead, MultiTokenPredictionHeadLayer<T>[] heads, double weight)
    {
        _student = student;
        _embedding = embedding;
        _outputHead = outputHead;
        _heads = heads;
        _weight = weight;
    }

    /// <summary>The attached modules, depth 1 first.</summary>
    internal IReadOnlyList<MultiTokenPredictionHeadLayer<T>> Heads => _heads;

    /// <summary>
    /// Creates the <paramref name="depth"/> MTP modules for <paramref name="student"/> and attaches them as
    /// training-only extra layers.
    /// </summary>
    /// <exception cref="NotSupportedException">The student is not a token-level network with an embedding first layer.</exception>
    internal static MultiTokenPredictionObjective<T> Attach(object? student, int depth, double weight)
    {
        if (depth <= 0) throw new ArgumentOutOfRangeException(nameof(depth), depth, "MTP depth must be positive.");
        if (student is not NeuralNetworkBase<T> network)
        {
            throw new NotSupportedException(
                "KnowledgeDistillationOptions.MultiTokenLookaheadSteps requires a neural-network student (NeuralNetworkBase<T>); "
                + $"got '{student?.GetType().Name ?? "null"}'.");
        }

        if (network.Layers.Count < 2 || network.Layers[0] is not EmbeddingLayer<T> embedding)
        {
            throw new NotSupportedException(
                "KnowledgeDistillationOptions.MultiTokenLookaheadSteps requires a token-level student whose first layer is an "
                + "EmbeddingLayer over token ids and whose last layer is the vocabulary output head; "
                + $"'{network.GetType().Name}' does not have that layout.");
        }

        int dimension = embedding.EmbeddingDimension;
        var heads = new MultiTokenPredictionHeadLayer<T>[depth];
        for (int k = 0; k < depth; k++)
            heads[k] = new MultiTokenPredictionHeadLayer<T>(dimension);

        network.AttachAuxiliaryTrainingHeads(heads);
        return new MultiTokenPredictionObjective<T>(network, embedding, network.Layers[network.Layers.Count - 1], heads, weight);
    }

    /// <summary>Sets the token-id input of the next training step.</summary>
    internal void BeginStep(Tensor<T> tokenIds) => _currentTokens = tokenIds ?? throw new ArgumentNullException(nameof(tokenIds));

    /// <summary>
    /// The weighted MTP loss <c>weight * (1 / D) * sum_k CE_k</c> for the current step as a tape-connected scalar, or
    /// <c>null</c> when no step input is set.
    /// </summary>
    /// <param name="mainPrediction">The student's main-head prediction of this step, used to confirm it covers the step input.</param>
    internal Tensor<T>? ComputeTapeLoss(Tensor<T> mainPrediction)
    {
        var tokens = _currentTokens;
        if (tokens is null) return null;

        var engine = AiDotNetEngine.Current;
        int batch = tokens.Rank >= 2 ? tokens.Shape[0] : 1;
        int sequence = tokens.Length / batch;
        if (mainPrediction.Length % (batch * sequence) != 0 || mainPrediction.Rank < 2)
        {
            throw new InvalidOperationException(
                $"Multi-token prediction needs one prediction row per token: the step input has {batch} x {sequence} tokens but "
                + $"the prediction is [{string.Join(", ", mainPrediction.Shape.ToArray())}].");
        }

        int depth = _heads.Length;
        if (sequence < depth + 2)
        {
            throw new InvalidOperationException(
                $"Multi-token prediction with {depth} lookahead step(s) needs sequences of at least {depth + 2} tokens; got {sequence}.");
        }

        var ids = engine.Reshape(tokens, new[] { batch, sequence });

        // h^0: the trunk's final hidden state, recomputed on this step's tape; the embedding output is kept for Emb(t_{i+k}).
        var embedded = _embedding.Forward(ids);
        var hidden = embedded;
        var layers = _student.Layers;
        for (int i = 1; i < layers.Count - 1; i++)
            hidden = layers[i].Forward(hidden);

        Tensor<T>? total = null;
        var previous = hidden;
        for (int k = 1; k <= depth; k++)
        {
            int positions = sequence - k - 1;
            var hPrev = engine.TensorNarrow(previous, 1, 0, positions);
            var nextEmbedding = engine.TensorNarrow(embedded, 1, k, positions);
            var hk = _heads[k - 1].Forward(new[] { hPrev, nextEmbedding });
            var logits = _outputHead.Forward(hk);
            int vocabulary = logits.Shape[logits.Rank - 1];
            int rows = batch * positions;
            var logits2D = engine.Reshape(logits, new[] { rows, vocabulary });

            Tensor<T> targets;
            using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>())
            {
                var narrowed = engine.TensorNarrow(ids, 1, k + 1, positions);
                targets = engine.Reshape(narrowed.IsContiguous ? narrowed : narrowed.Contiguous(), new[] { rows });
            }

            var ce = DistillationTensorEngineBridge<T>.HardLabelCrossEntropy(engine, logits2D, targets, null, rows, vocabulary);
            total = total is null ? ce : engine.TensorAdd(total, ce);
            previous = hk;
        }

        if (total is null) return null;
        var numOps = MathHelper.GetNumericOperations<T>();
        return engine.TensorMultiplyScalar(total, numOps.FromDouble(_weight / depth));
    }

    /// <summary>Ends training: clears the step input and, when <paramref name="discard"/> is set, detaches the heads.</summary>
    internal void Finish(bool discard)
    {
        _currentTokens = null;
        if (discard) _student.DetachAuxiliaryTrainingHeads();
    }
}
