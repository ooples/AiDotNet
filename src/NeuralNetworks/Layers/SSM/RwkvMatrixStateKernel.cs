namespace AiDotNet.NeuralNetworks.Layers.SSM;

/// <summary>
/// The multi-head matrix-valued WKV recurrence shared by RWKV-5 (Eagle) and RWKV-6 (Finch).
/// </summary>
/// <remarks>
/// <para>
/// Per head h with head size N, keys index the state's rows and values its columns:
/// <code>
///   out_t = r_t (diag(u) k_tᵀ v_t + S_{t-1})
///   S_t   = diag(w_t) S_{t-1} + k_tᵀ v_t
/// </code>
/// The bonus u rewards the current token inside the head. RWKV-5 passes a time-invariant decay
/// w = exp(-exp(time_decay)); RWKV-6 passes the data-dependent w_t. The readout of the bonus term is
/// r_t (diag(u) k_tᵀ v_t) = (Σ_i r_i u_i k_i) v_t, so it is computed for the whole sequence at once and only
/// the state recurrence runs token by token.
/// </para>
/// <para>
/// Every op is an engine op, so the recurrence is on the autodiff tape and all inputs receive gradients.
/// </para>
/// <para>
/// <b>Reference:</b> Peng et al., "Eagle and Finch: RWKV with Matrix-Valued States and Dynamic Recurrence", 2024,
/// https://arxiv.org/abs/2404.05892; the reference recurrence is <c>naive_recurrent_rwkv6</c> in flash-linear-attention.
/// </para>
/// </remarks>
internal static class RwkvMatrixStateKernel
{
    /// <summary>
    /// Runs the recurrence from a zero state.
    /// </summary>
    /// <param name="engine">The engine to run on.</param>
    /// <param name="r">Receptance, [batch, seqLen, numHeads * headDim].</param>
    /// <param name="k">Key, same shape.</param>
    /// <param name="v">Value, same shape.</param>
    /// <param name="decay">Decay multiplier w in (0, 1), same shape.</param>
    /// <param name="bonus">The per-channel bonus u, [numHeads * headDim] (any shape with that many elements).</param>
    /// <param name="batchSize">Batch size.</param>
    /// <param name="seqLen">Sequence length.</param>
    /// <param name="numHeads">Number of heads.</param>
    /// <param name="headDim">Head size.</param>
    /// <returns>The per-head readout, [batch, seqLen, numHeads * headDim].</returns>
    internal static Tensor<T> Run<T>(
        IEngine engine,
        Tensor<T> r, Tensor<T> k, Tensor<T> v, Tensor<T> decay, Tensor<T> bonus,
        int batchSize, int seqLen, int numHeads, int headDim)
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        int channels = numHeads * headDim;
        int bsl = batchSize * seqLen;
        int bh = batchSize * numHeads;

        // Bonus readout for every token: (Σ_i r_i u_i k_i) v per head.
        var rku = engine.TensorMultiply(
            engine.TensorMultiply(r, k),
            engine.Reshape(bonus, new[] { 1, 1, channels }));
        var rkuPerHead = engine.ReduceSum(
            engine.Reshape(rku, new[] { bsl, numHeads, headDim }), new[] { 2 }, keepDims: true); // [bsl, H, 1]
        var bonusOut = engine.Reshape(
            engine.TensorMultiply(engine.Reshape(v, new[] { bsl, numHeads, headDim }), rkuPerHead),
            new[] { batchSize, seqLen, channels });

        var state = Tensor<T>.CreateDefault(new[] { bh, headDim, headDim }, numOps.Zero);
        var outputs = new System.Collections.Generic.List<Tensor<T>>(seqLen);
        for (int t = 0; t < seqLen; t++)
        {
            // Recorded slices (TensorNarrow), as in RWKVLayer: a bare view would leave the tape and freeze in
            // compiled plans.
            var rRow = engine.Reshape(engine.TensorNarrow(r, 1, t, 1), new[] { bh, 1, headDim });
            outputs.Add(engine.Reshape(engine.BatchMatMul(rRow, state), new[] { batchSize, 1, channels }));

            if (t == seqLen - 1) break;
            var kCol = engine.Reshape(engine.TensorNarrow(k, 1, t, 1), new[] { bh, headDim, 1 });
            var vRow = engine.Reshape(engine.TensorNarrow(v, 1, t, 1), new[] { bh, 1, headDim });
            // The decay scales the state's rows (the key index); it broadcasts along the columns.
            var wCol = engine.Reshape(engine.TensorNarrow(decay, 1, t, 1), new[] { bh, headDim, 1 });
            state = engine.TensorAdd(engine.TensorMultiply(state, wCol), engine.BatchMatMul(kCol, vRow));
        }

        var stateOut = seqLen > 0
            ? engine.TensorConcatenate(outputs.ToArray(), axis: 1)
            : new Tensor<T>(new[] { batchSize, seqLen, channels });
        return engine.TensorAdd(stateOut, bonusOut);
    }
}
