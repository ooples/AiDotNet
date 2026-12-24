using AiDotNet.Models.Parameters;

namespace AiDotNet.ComputerVision;

/// <summary>
/// Base for the hand-rolled building blocks of the computer-vision detection and OCR models - an
/// encoder layer, a cross-attention block, a detection head - that own weights but are neither a
/// <c>LayerBase</c> nor a <c>ModelBase</c>.
/// </summary>
/// <remarks>
/// <para>
/// The parameter generator registers a model field only when its type is a parameter source, a layer
/// or layer collection, or follows the <c>EnumerateLayers()</c> convention. A field typed as a plain
/// helper class matched none of those, so everything behind it was invisible: missing from
/// <c>GetParameters()</c>, from <c>Serialize</c>, from the rebuild-and-reload <c>DeepCopy</c>, and from
/// training. For DETR that was the entire encoder and decoder.
/// </para>
/// <para>
/// Deriving from this class makes a block a parameter source in its own right, so the generator picks
/// it up, and the block exposes its weights as LIVE chunks - the very tensor instances its forward pass
/// reads. That matters for training: the autodiff tape keys gradients by reference, so an optimizer
/// can only update a weight if it is handed that exact instance.
/// </para>
/// <para>
/// A derived block declares, in a fixed order, the child components it owns
/// (<see cref="ParameterChildren"/>) and any raw weight tensors it holds directly
/// (<see cref="OwnParameterTensors"/>). Every child must itself expose live chunks; a child that can
/// only produce a copy is rejected at first use, because silently training a copy would leave the real
/// weight untouched.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type of the weights.</typeparam>
internal abstract class CvParameterModule<T> : IParameterSource<T>, IParameterChunkSource<T>, IParameterLayoutSource
{
    /// <summary>
    /// The child components this block owns, in a fixed order. Null entries (an optional component
    /// the configuration did not build) are skipped.
    /// </summary>
    protected abstract IEnumerable<IParameterSource<T>?> ParameterChildren();

    /// <summary>
    /// Raw weight tensors this block holds directly (a learnable query embedding, a norm's scale and
    /// shift), in a fixed order. They are exposed and restored in place.
    /// </summary>
    protected virtual IEnumerable<Tensor<T>> OwnParameterTensors() => Array.Empty<Tensor<T>>();

    /// <inheritdoc />
    /// <remarks>
    /// Follows the same own-then-child order and relative IDs as the value/chunk surfaces. Child
    /// schemas are queried directly: counting or describing the module must not run a forward pass
    /// or materialize a lazy child merely to infer its shape from values.
    /// </remarks>
    public IReadOnlyList<ParameterSlotDescriptor> GetParameterLayout()
    {
        var slots = new List<ParameterSlotDescriptor>();
        int own = 0;
        foreach (var tensor in OwnParameterTensors())
        {
            slots.Add(new ParameterSlotDescriptor(
                $"w{own}", ParameterSlotRole.Trainable,
                tensor.Length == 0 ? ParameterReadiness.ParameterFree : ParameterReadiness.Materialized,
                tensor.Length, shape: tensor.Shape.ToArray(), elementType: typeof(T).FullName));
            own++;
        }

        int index = 0;
        foreach (var child in Children())
        {
            IReadOnlyList<ParameterSlotDescriptor> childSlots = child switch
            {
                IParameterLayoutSource layout => layout.GetParameterLayout(),
                IParameterManifestProvider manifest => manifest.ParameterLayout.Slots,
                _ => throw new InvalidOperationException(
                    $"{GetType().Name} child #{index} ({child.GetType().Name}) must expose a parameter "
                    + "layout alongside its live chunks so the registry can validate the same state.")
            };
            string prefix = ParameterStableId.IndexSegment(index);
            foreach (var slot in childSlots)
            {
                string id = slot.StableId == "$" ? prefix : prefix + "/" + slot.StableId;
                slots.Add(new ParameterSlotDescriptor(
                    id, slot.Role, slot.Readiness, slot.ParameterCount,
                    shape: slot.Shape, elementType: slot.ElementType,
                    updatePolicy: slot.UpdatePolicy, persistence: slot.Persistence,
                    ownership: slot.Ownership, availability: slot.Availability,
                    materializedParameterCount: slot.MaterializedParameterCount));
            }
            index++;
        }
        return slots;
    }

    /// <inheritdoc />
    public long ParameterCount
    {
        get
        {
            long total = 0;
            foreach (var tensor in OwnParameterTensors())
            {
                total += tensor.Length;
            }

            foreach (var child in Children())
            {
                total += child.ParameterCount;
            }

            return total;
        }
    }

    /// <inheritdoc />
    public Vector<T> GetParameters()
    {
        var result = new Vector<T>(checked((int)ParameterCount));
        int offset = 0;
        var destination = result.AsWritableSpan();
        foreach (var tensor in OwnParameterTensors())
        {
            tensor.AsSpan().CopyTo(destination.Slice(offset, tensor.Length));
            offset += tensor.Length;
        }

        foreach (var child in Children())
        {
            var values = child.GetParameters();
            values.AsSpan().CopyTo(destination.Slice(offset, values.Length));
            offset += values.Length;
        }

        return result;
    }

    /// <inheritdoc />
    public void SetParameters(Vector<T> parameters)
    {
        if (parameters is null)
        {
            throw new ArgumentNullException(nameof(parameters));
        }

        long expected = ParameterCount;
        if (parameters.Length != expected)
        {
            throw new ArgumentException(
                $"{GetType().Name} expects {expected} parameter values but received {parameters.Length}.",
                nameof(parameters));
        }

        int offset = 0;
        foreach (var tensor in OwnParameterTensors())
        {
            // Written through, never replaced: the forward pass keeps reading this instance.
            parameters.AsSpan().Slice(offset, tensor.Length).CopyTo(tensor.AsWritableSpan());
            offset += tensor.Length;
        }

        foreach (var child in Children())
        {
            int count = checked((int)child.ParameterCount);
            var slice = new Vector<T>(parameters.AsSpan().Slice(offset, count).ToArray());
            offset += count;

            child.SetParameters(slice);
        }
    }

    /// <inheritdoc />
    public IEnumerable<ParameterChunk<T>> GetParameterStateChunks()
    {
        int own = 0;
        foreach (var tensor in OwnParameterTensors())
        {
            if (tensor.Length > 0)
            {
                yield return new ParameterChunk<T>($"w{own}", ParameterSlotRole.Trainable, tensor);
            }

            own++;
        }

        int index = 0;
        foreach (var child in Children())
        {
            if (child is not IParameterChunkSource<T> chunked)
            {
                throw new InvalidOperationException(
                    $"{GetType().Name} child #{index} ({child.GetType().Name}) exposes parameters only as a "
                    + "copy. It must implement IParameterChunkSource<T> so training updates the live weight.");
            }

            string prefix = ParameterStableId.IndexSegment(index);
            foreach (var chunk in chunked.GetParameterStateChunks())
            {
                string id = chunk.StableId == "$" ? prefix : prefix + "/" + chunk.StableId;
                yield return new ParameterChunk<T>(id, chunk.Role, chunk.Tensor, chunk.SourceTensor, chunk.IsWritableInPlace);
            }

            index++;
        }
    }

    /// <summary>Writes every weight and running statistic as doubles.</summary>
    internal void WriteState(System.IO.BinaryWriter writer)
    {
        var tensors = GetParameterStateChunks().Select(chunk => chunk.Tensor).ToList();
        writer.Write(checked((int)tensors.Sum(tensor => (long)tensor.Length)));
        foreach (var tensor in tensors)
            foreach (double value in ConversionsHelper.ToDoubles<T>(tensor.AsSpan())) writer.Write(value);
    }

    /// <summary>Reads what <see cref="WriteState"/> wrote; a file that does not fit or ends early changes nothing.</summary>
    /// <exception cref="System.IO.InvalidDataException">The file holds another number of values.</exception>
    internal void ReadState(System.IO.BinaryReader reader)
    {
        var tensors = GetParameterStateChunks().Select(chunk => chunk.IsWritableInPlace ? chunk.Tensor
            : throw new InvalidOperationException($"{GetType().Name} exposes {chunk.StableId} only as a copy.")).ToList();
        long expected = tensors.Sum(tensor => (long)tensor.Length);
        int count = reader.ReadInt32();
        if (count != expected)
            throw new System.IO.InvalidDataException($"The weight file holds {count} values for {GetType().Name}; the model has {expected}.");
        var values = tensors.Select(tensor =>
        {
            var part = new double[tensor.Length];
            for (int i = 0; i < part.Length; i++) part[i] = reader.ReadDouble();
            return new Tensor<double>(part, tensor.Shape.ToArray()).Cast<T>();
        }).ToList();
        for (int i = 0; i < tensors.Count; i++) AiDotNet.Training.TensorCheckpoint<T>.CopyValues(values[i], tensors[i]);
    }

    /// <summary>The non-null child parameter sources, for walks that classify parameters by the module holding them.</summary>
    internal IEnumerable<IParameterSource<T>> ChildSources() => Children();

    private IEnumerable<IParameterSource<T>> Children()
    {
        foreach (var child in ParameterChildren())
        {
            if (child is not null)
            {
                yield return child;
            }
        }
    }
}

/// <summary>
/// A <see cref="CvParameterModule{T}"/> whose children and own tensors are supplied by delegates.
/// </summary>
/// <remarks>
/// For public building blocks (the region proposal network, for one) that cannot derive from the
/// internal <see cref="CvParameterModule{T}"/>: they hold one of these and forward
/// <see cref="IParameterSource{T}"/> and <see cref="IParameterChunkSource{T}"/> to it.
/// </remarks>
/// <typeparam name="T">The numeric type of the weights.</typeparam>
internal sealed class DelegatingCvParameterModule<T> : CvParameterModule<T>
{
    private readonly Func<IEnumerable<IParameterSource<T>?>> _children;
    private readonly Func<IEnumerable<Tensor<T>>>? _own;

    /// <summary>Creates a module over the given children and, optionally, raw tensors.</summary>
    public DelegatingCvParameterModule(
        Func<IEnumerable<IParameterSource<T>?>> children,
        Func<IEnumerable<Tensor<T>>>? own = null)
    {
        _children = children ?? throw new ArgumentNullException(nameof(children));
        _own = own;
    }

    /// <inheritdoc />
    protected override IEnumerable<IParameterSource<T>?> ParameterChildren() => _children();

    /// <inheritdoc />
    protected override IEnumerable<Tensor<T>> OwnParameterTensors() => _own?.Invoke() ?? Array.Empty<Tensor<T>>();
}
