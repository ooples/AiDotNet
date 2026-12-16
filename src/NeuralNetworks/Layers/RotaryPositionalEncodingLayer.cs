using AiDotNet.Attributes;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.Engines.Autodiff;

namespace AiDotNet.NeuralNetworks.Layers;

/// <summary>
/// Implements Rotary Position Embedding (RoPE) as described by Su et al., 2021.
/// </summary>
/// <remarks>
/// <para>
/// RoPE encodes absolute position by rotating query and key vectors in 2D subspaces
/// using rotation matrices derived from position-dependent frequencies. The dot product
/// of rotated queries and keys naturally captures relative position information.
/// </para>
/// <para>
/// The rotation formula for each pair of dimensions (2i, 2i+1):
/// <code>
/// x'[2i]   = x[2i]   * cos(pos * freq_i) - x[2i+1] * sin(pos * freq_i)
/// x'[2i+1] = x[2i]   * sin(pos * freq_i) + x[2i+1] * cos(pos * freq_i)
/// where freq_i = 1 / theta^(2i / headDim)
/// </code>
/// </para>
/// <para><b>For Beginners:</b> RoPE is the most popular position encoding for modern LLMs.
///
/// Instead of adding position information to embeddings (like sinusoidal encoding),
/// RoPE rotates the query and key vectors based on their position. This means:
/// - The angle of rotation depends on the token's position
/// - When two tokens attend to each other, the rotation encodes their relative distance
/// - This works naturally with KV-caching (just rotate new tokens at their position)
///
/// Used by Llama 2/3, Mistral, Phi-3, Gemma, and most modern LLMs.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations, typically float or double.</typeparam>
[LayerCategory(LayerCategory.Positional)]
[LayerTask(LayerTask.PositionalEncoding)]
[LayerProperty(IsTrainable = false, TestInputShape = "16, 8", TestConstructorArgs = "16, 8")]
// Rotates query/key pairs by position: shape-preserving at rank 2 [Time, Features]. Needs a real
// sequence axis to rotate against, so it is not declared rank-agnostic.
[TensorLayout(TensorAxis.Time, TensorAxis.Features, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Time, TensorAxis.Features, Direction = TensorLayoutDirection.Output)]
[AutoParameters]
public partial class RotaryPositionalEncodingLayer<T> : LayerBase<T>, IShapeContract
{
    private int _maxSequenceLength;
    private readonly int _headDimension;
    private readonly double _theta;

    /// <summary>
    /// The cos and sin tables published together: cos[pos, i] = cos(pos * freq_i) and
    /// sin[pos, i] = sin(pos * freq_i), both [Length, headDimension / 2].
    /// </summary>
    /// <remarks>
    /// One immutable object swapped by a single reference write, so a reader that takes one snapshot
    /// always gets a cos and sin table of the same length. Publishing the two tables through two
    /// fields let a lock-free reader observe the grown cos table beside the old sin table.
    /// </remarks>
    private sealed class RopeCacheSnapshot
    {
        public RopeCacheSnapshot(Tensor<T> cos, Tensor<T> sin, int length)
        {
            Cos = cos;
            Sin = sin;
            Length = length;
        }

        public Tensor<T> Cos { get; }

        public Tensor<T> Sin { get; }

        public int Length { get; }
    }

    // Memoised tables for a deterministic function of position; recomputed on demand, never learned.
    [Scratch]
    private volatile RopeCacheSnapshot _caches;

    private readonly object _cacheLock = new();

    /// <inheritdoc />
    public override bool SupportsTraining => false; // Precomputed frequency caches, no trainable parameters

    /// <summary>
    /// Gets the head dimension this RoPE layer operates on.
    /// </summary>
    public int HeadDimension => _headDimension;

    /// <summary>
    /// Gets the base frequency parameter theta.
    /// </summary>
    public double Theta => _theta;

    /// <summary>
    /// Creates a new Rotary Position Embedding layer.
    /// </summary>
    /// <param name="maxSequenceLength">Initial maximum sequence length for pre-computation (auto-extends).</param>
    /// <param name="headDimension">Dimension of each attention head (must be even).</param>
    /// <param name="theta">Base frequency parameter (default: 10000.0, standard for Llama/Mistral).</param>
    public RotaryPositionalEncodingLayer(int maxSequenceLength, int headDimension, double theta = 10000.0)
        : base([maxSequenceLength, headDimension], [maxSequenceLength, headDimension])
    {
        if (headDimension % 2 != 0)
        {
            throw new ArgumentException(
                $"Head dimension must be even for RoPE rotation pairs. Got: {headDimension}",
                nameof(headDimension));
        }

        _maxSequenceLength = maxSequenceLength;
        _headDimension = headDimension;
        _theta = theta;

        var (cos, sin) = BuildCacheRows(0, maxSequenceLength);
        _caches = new RopeCacheSnapshot(cos, sin, Math.Max(0, _maxSequenceLength));
    }

    /// <summary>
    /// Builds the cos/sin cache rows for positions [startPos, endPos):
    /// angle[pos, i] = pos * freq_i with freq_i = 1 / theta^(2i / headDim).
    /// </summary>
    private (Tensor<T> Cos, Tensor<T> Sin) BuildCacheRows(int startPos, int endPos)
    {
        int halfDim = _headDimension / 2;
        int count = endPos - startPos;
        if (count <= 0 || halfDim <= 0)
        {
            return (new Tensor<T>([Math.Max(0, count), halfDim]), new Tensor<T>([Math.Max(0, count), halfDim]));
        }

        // The caches are constants built from fresh tensors, so they stay off the tape. They outlive the call, so they
        // are built outside any tensor arena and scope: built inside one (a constructor or a first forward run inside a
        // caller's arena), the arena recycled their memory at its next reset and the tables read whatever was written
        // there next (a trained model then predicted differently from its own clone).
        using var arena = AiDotNet.Tensors.Helpers.TensorArena.Suspend();
        using var scope = TensorScope.Suspend();
        using var noGrad = new NoGradScope<T>();
        var positions = Engine.TensorArange<T>(startPos, endPos, 1.0);                                // [count]
        var frequencies = Engine.TensorLogspace<T>(0.0, -(2.0 * (halfDim - 1)) / _headDimension, halfDim, _theta);
        var angles = Engine.TensorOuter(positions, frequencies);                                      // [count, halfDim]
        return (Engine.TensorCos(angles), Engine.TensorSin(angles));
    }

    /// <summary>
    /// Ensures the cache covers at least up to the specified sequence length.
    /// </summary>
    /// <summary>
    /// Ensures the cos/sin caches cover <paramref name="requiredLength"/> positions and returns them as
    /// <c>[maxSeq, headDim/2]</c> tensors laid out for the fused interleaved-RoPE engine op
    /// (<see cref="AiDotNet.Tensors.Engines.IEngine.ApplyRoPEInterleaved"/>). Lets a caller apply RoPE as a
    /// single device-agnostic (and, on GPU, graph-recordable) op instead of this layer's managed rotation.
    /// </summary>
    public (Tensor<T> Cos, Tensor<T> Sin) GetInterleavedCaches(int requiredLength)
    {
        var caches = EnsureCacheLength(requiredLength);
        return (caches.Cos, caches.Sin);
    }

    /// <summary>
    /// Returns a cache snapshot covering at least <paramref name="requiredLength"/> positions, growing and
    /// publishing a new one under the lock when needed. Callers use both tables from the one snapshot.
    /// </summary>
    private RopeCacheSnapshot EnsureCacheLength(int requiredLength)
    {
        var caches = _caches;
        if (requiredLength <= caches.Length)
            return caches;

        lock (_cacheLock)
        {
            caches = _caches;
            if (requiredLength <= caches.Length)
                return caches;

            // Grow geometrically (at least doubling), so decoding that keeps advancing the absolute position (a
            // sliding-window KV cache) reallocates the tables a logarithmic number of times, not on every token.
            // Rows are absolute positions, so the extra rows are simply positions not yet used.
            long doubled = Math.Max(1L, 2L * caches.Length);
            int newLength = (int)Math.Min(int.MaxValue, Math.Max(requiredLength, doubled));

            // Keep the existing rows and append the new positions; both tables are complete before
            // the single reference write that publishes them.
            var (extraCos, extraSin) = BuildCacheRows(caches.Length, newLength);
            Tensor<T> newCos;
            Tensor<T> newSin;
            using (AiDotNet.Tensors.Helpers.TensorArena.Suspend())
            using (TensorScope.Suspend())
            using (new NoGradScope<T>())
            {
                newCos = Engine.TensorConcatenate(new[] { caches.Cos, extraCos }, 0);
                newSin = Engine.TensorConcatenate(new[] { caches.Sin, extraSin }, 0);
            }

            var grown = new RopeCacheSnapshot(newCos, newSin, newLength);
            _caches = grown;
            _maxSequenceLength = newLength;
            return grown;
        }
    }

    /// <summary>
    /// Applies RoPE rotation to query and key tensors.
    /// </summary>
    /// <param name="queries">Query tensor with shape [..., seqLen, headDim].</param>
    /// <param name="keys">Key tensor with shape [..., seqLen, headDim].</param>
    /// <param name="startPosition">Starting position offset (for incremental decoding with KV-cache).</param>
    /// <returns>Tuple of rotated (queries, keys) with the same shapes.</returns>
    public (Tensor<T> RotatedQueries, Tensor<T> RotatedKeys) ApplyRoPE(
        Tensor<T> queries, Tensor<T> keys, int startPosition = 0)
    {
        if (startPosition < 0)
        {
            throw new ArgumentOutOfRangeException(
                nameof(startPosition),
                $"startPosition must be non-negative. Got: {startPosition}.");
        }

        int rank = queries.Shape.Length;
        int seqLen = queries.Shape[rank - 2];
        int headDim = queries.Shape[rank - 1];

        if (headDim != _headDimension)
        {
            throw new ArgumentException(
                $"Expected head dimension {_headDimension}, got {headDim}.");
        }

        // Validate key tensor shape matches query head dimension
        int keyHeadDim = keys.Shape[keys.Shape.Length - 1];
        if (keyHeadDim != _headDimension)
        {
            throw new ArgumentException(
                $"Key head dimension ({keyHeadDim}) must match query head dimension ({_headDimension}).",
                nameof(keys));
        }

        int endPosition = startPosition + seqLen;
        var caches = EnsureCacheLength(endPosition);

        // Route the rotation through the engine primitive. Besides using the same optimized
        // CPU/GPU implementation as decoder inference, ApplyRoPEInterleaved records its inverse
        // rotation on an active gradient tape. The former scalar-copy implementation returned
        // detached tensors and silently discarded every Q/K contribution during tape training.
        var rotatedQ = Engine.ApplyRoPEInterleaved(
            queries, caches.Cos, caches.Sin, startPosition);
        var rotatedK = Engine.ApplyRoPEInterleaved(
            keys, caches.Cos, caches.Sin, startPosition);

        return (rotatedQ, rotatedK);
    }

    /// <summary>
    /// Applies inverse RoPE rotation to query and key gradients (for backward pass).
    /// Since RoPE rotation is orthogonal, the inverse is rotation by the negative angle.
    /// </summary>
    /// <param name="gradQuery">Gradient tensor for queries in the rotated space.</param>
    /// <param name="gradKey">Gradient tensor for keys in the rotated space.</param>
    /// <param name="startPosition">Starting position offset (must match the forward pass).</param>
    /// <returns>Tuple of un-rotated (gradQuery, gradKey) with the same shapes.</returns>
    public (Tensor<T> GradQuery, Tensor<T> GradKey) ApplyInverseRoPE(
        Tensor<T> gradQuery, Tensor<T> gradKey, int startPosition = 0)
    {
        int seqLen = gradQuery.Shape[gradQuery.Shape.Length - 2];
        int endPosition = startPosition + seqLen;
        var caches = EnsureCacheLength(endPosition);

        var unrotatedGradQ = InverseRotateTensor(gradQuery, startPosition, caches);
        var unrotatedGradK = InverseRotateTensor(gradKey, startPosition, caches);

        return (unrotatedGradQ, unrotatedGradK);
    }

    /// <summary>
    /// Applies inverse RoPE rotation (for backward pass).
    /// Since rotation is orthogonal, the inverse is simply rotating by -angle.
    /// </summary>
    private Tensor<T> InverseRotateTensor(Tensor<T> input, int startPosition, RopeCacheSnapshot caches)
    {
        // Inverse rotation: use -sin (transpose of rotation matrix)
        // x'[2i]   = x[2i] * cos + x[2i+1] * sin
        // x'[2i+1] = -x[2i] * sin + x[2i+1] * cos
        // i.e. the forward interleaved rotation with the sine table negated. Manual backward
        // into a fresh tensor, as master: not recorded on the tape.
        using var noGrad = new NoGradScope<T>();
        return Engine.ApplyRoPEInterleaved(input, caches.Cos, Engine.TensorNegate(caches.Sin), startPosition);
    }

    /// <summary>
    /// Forward pass applies RoPE rotation to the input tensor.
    /// </summary>
    /// <param name="input">Input tensor with shape [..., seqLen, headDim].</param>
    /// <returns>Rotated tensor with the same shape.</returns>
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        int rank = input.Shape.Length;
        if (rank < 2)
        {
            throw new ArgumentException(
                $"RoPE input rank must be at least 2 ([..., sequence, head dimension]); got rank {rank}.",
                nameof(input));
        }

        int headDim = input.Shape[rank - 1];
        if (headDim != _headDimension)
        {
            throw new ArgumentException(
                $"RoPE expected head dimension {_headDimension}, got {headDim}.",
                nameof(input));
        }

        int seqLen = input.Shape[rank - 2];
        var caches = EnsureCacheLength(seqLen);

        return Engine.ApplyRoPEInterleaved(input, caches.Cos, caches.Sin, startPosition: 0);
    }

    /// <inheritdoc />
    public override void ResetState()
    {
        // Cache is stateless across sequences
    }
}
