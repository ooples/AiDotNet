namespace AiDotNet.Diffusion.NoisePredictors;

/// <summary>
/// SDXL's added conditions (diffusers' <c>text_embeds</c> and <c>time_ids</c>, Podell et al., 2023, section 2.2): the
/// pooled text embedding followed by sinusoidal features of the size and crop conditions, which a U-Net's add-embedding
/// projects and adds to its time embedding.
/// </summary>
internal static class SdxlAddConditions<T>
{
    /// <summary>
    /// Number of SDXL base size/crop conditions: original (height, width), crop (top, left), target (height, width).
    /// </summary>
    internal const int ConditionCount = 6;

    /// <summary>Pixels per latent cell of SDXL's VAE.</summary>
    internal const int VaeScaleFactor = 8;

    /// <summary>
    /// SDXL's addition_time_embed_dim for a time embedding of <paramref name="timeEmbeddingDim"/> values: the
    /// paper's 256 per condition for 1280, i.e. one fifth, rounded down to an even count (at least 2).
    /// </summary>
    internal static int FourierWidth(int timeEmbeddingDim) => Math.Max(2, timeEmbeddingDim / 10 * 2);

    /// <summary>
    /// Sinusoidal features of each condition value, as diffusers' <c>Timesteps(dim, flip_sin_to_cos=True,
    /// downscale_freq_shift=0)</c>: <c>[cos(v f_i), sin(v f_i)]</c> with <c>f_i = exp(-ln(10000) i / (dim / 2))</c>,
    /// flattened condition by condition into [1, count * dim].
    /// </summary>
    /// <remarks>
    /// The phases v * f_i reach the image sizes (1024 and more), so they are formed and reduced in double and only
    /// the features are converted to T, as diffusers computes this projection in float32 whatever the model dtype:
    /// in Half a phase near 1024 is only resolved to 0.5 rad and the features would be noise.
    /// </remarks>
    internal static Tensor<T> FourierEmbed(Tensor<T> conditions, int dim)
    {
        var engine = AiDotNetEngine.Current;
        int half = dim / 2;
        int count = conditions.Length;
        var grid = new[] { count, half };
        var frequencies = engine.TensorExp(engine.TensorArange<double>(0.0, (half - 0.5) * (-Math.Log(10000.0) / half),
            -Math.Log(10000.0) / half));
        var arguments = engine.TensorMultiply(
            engine.TensorBroadcastTo(conditions.Cast<double>().Reshape(new[] { count, 1 }), grid),
            engine.TensorBroadcastTo(frequencies.Reshape(new[] { 1, half }), grid));
        var features = engine.TensorConcatenate(new[] { engine.TensorCos(arguments), engine.TensorSin(arguments) }, 1);
        return features.Reshape(new[] { 1, count * 2 * half }).Cast<T>();
    }

    /// <summary>
    /// The added conditions [batch, addEmbeddingInputDim] for a pooled text embedding [batch, pooledDim] and the six
    /// size/crop values: <c>[pooled, fourier(conditions)]</c>.
    /// </summary>
    internal static Tensor<T> Concatenate(Tensor<T> pooled, Tensor<T> conditions, int fourierWidth)
    {
        var engine = AiDotNetEngine.Current;
        int batch = pooled.Shape[0];
        var timeIds = FourierEmbed(conditions, fourierWidth);
        if (batch > 1)
            timeIds = engine.TensorBroadcastTo(timeIds, new[] { batch, timeIds.Shape[1] });
        return engine.TensorConcatenate(new[] { pooled, timeIds }, 1);
    }

    /// <summary>
    /// The default added conditions a U-Net with an add-embedding of input width <paramref name="addEmbeddingInputDim"/>
    /// reads when its caller gives none: the pooled text is the one attached to the context, otherwise the token mean of the context's trailing columns (the
    /// second text encoder's, in SDXL's dual-encoder concatenation), zero without a context; the image is the sample's
    /// latent size times the VAE factor, uncropped, as diffusers' pipelines default original_size and target_size to
    /// the generated size and crops_coords_top_left to (0, 0).
    /// </summary>
    /// <param name="noisySample">The latent [batch, channels, height, width].</param>
    /// <param name="context">The text context [batch, tokens, width], or null.</param>
    /// <param name="addEmbeddingInputDim">The add-embedding's input width.</param>
    /// <param name="timeEmbeddingDim">The U-Net's time-embedding width.</param>
    internal static Tensor<T> Default(Tensor<T> noisySample, Tensor<T>? context, int addEmbeddingInputDim, int timeEmbeddingDim)
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        var engine = AiDotNetEngine.Current;
        int fourierWidth = FourierWidth(timeEmbeddingDim);
        int pooledDim = addEmbeddingInputDim - (ConditionCount * fourierWidth);
        if (pooledDim <= 0)
            throw new InvalidOperationException(
                $"An add-embedding of input width {addEmbeddingInputDim} has no room for the pooled text beside " +
                $"{ConditionCount} x {fourierWidth} condition features.");

        var sampleShape = noisySample.Shape;
        int batch = sampleShape.Length >= 4 ? sampleShape[0] : 1;
        int height = sampleShape[sampleShape.Length - 2] * VaeScaleFactor;
        int width = sampleShape[sampleShape.Length - 1] * VaeScaleFactor;

        Tensor<T> pooled;
        if (context is null)
        {
            pooled = new Tensor<T>(new[] { batch, pooledDim });
        }
        else if (Conditioning.PooledText<T>.For(context) is { } attached)
        {
            if (attached.Rank != 2 || attached.Shape[1] != pooledDim)
                throw new ArgumentException(
                    $"The pooled text must be [batch, {pooledDim}]; got [{string.Join(", ", attached.Shape.ToArray())}].", nameof(context));
            pooled = attached.Shape[0] == 1 && batch > 1 ? engine.TensorBroadcastTo(attached, new[] { batch, pooledDim }) : attached;
        }
        else
        {
            var shape = context.Shape;
            int contextWidth = shape[shape.Length - 1];
            int contextBatch = shape.Length >= 3 ? shape[0] : 1;
            int tokens = context.Length / (contextBatch * contextWidth);
            var sequence = context.Reshape(new[] { contextBatch, tokens, contextWidth });
            int take = Math.Min(pooledDim, contextWidth);
            var trailing = take == contextWidth ? sequence : engine.TensorNarrow(sequence, 2, contextWidth - take, take);
            pooled = engine.ReduceMean(trailing, new[] { 1 }, false);
            if (take < pooledDim)
                pooled = engine.TensorConcatenate(new[] { pooled, new Tensor<T>(new[] { contextBatch, pooledDim - take }) }, 1);
            if (contextBatch == 1 && batch > 1)
                pooled = engine.TensorBroadcastTo(pooled, new[] { batch, pooledDim });
        }

        var conditions = new Tensor<T>(new[] { 1, ConditionCount });
        var span = conditions.AsWritableSpan();
        span[0] = numOps.FromDouble(height);
        span[1] = numOps.FromDouble(width);
        span[2] = numOps.Zero;
        span[3] = numOps.Zero;
        span[4] = numOps.FromDouble(height);
        span[5] = numOps.FromDouble(width);
        return Concatenate(pooled, conditions, fourierWidth);
    }
}
