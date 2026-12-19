using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.Interfaces;
using AiDotNet.Tensors.LinearAlgebra;
using Newtonsoft.Json;
using System.Text;

namespace AiDotNet.Models.Parameters;

/// <summary>
/// A single scalar exposed as a one-element parameter surface, optionally gated so it contributes
/// nothing until the model is fitted.
/// </summary>
/// <remarks>
/// <para>
/// Reads and writes go through delegates rather than a captured value, because the scalar lives in
/// a field the model keeps mutating; capturing it once would freeze the surface at whatever the
/// value was when the component was registered.
/// </para>
/// <para>
/// The gate exists for detectors whose threshold is only meaningful after fitting. It applies to the
/// COUNT as well as the vector, so the two never disagree: an unfitted model reports zero from both.
/// </para>
/// </remarks>
public sealed class ScalarParameterSource<T> : IParameterSource<T>
{
    private readonly Func<T> _get;
    private readonly Action<T> _set;
    private readonly Func<bool>? _isPresent;

    /// <summary>Creates a source over one scalar.</summary>
    /// <param name="get">Reads the current value.</param>
    /// <param name="set">Writes a restored value.</param>
    /// <param name="isPresent">Optional gate; when it returns false the scalar contributes nothing.</param>
    public ScalarParameterSource(Func<T> get, Action<T> set, Func<bool>? isPresent = null)
    {
        _get = get ?? throw new ArgumentNullException(nameof(get));
        _set = set ?? throw new ArgumentNullException(nameof(set));
        _isPresent = isPresent;
    }

    /// <inheritdoc />
    public long ParameterCount => _isPresent is null || _isPresent() ? 1 : 0;

    /// <inheritdoc />
    public Vector<T> GetParameters()
    {
        if (ParameterCount == 0) return new Vector<T>(0);
        var result = new Vector<T>(1);
        result[0] = _get();
        return result;
    }

    /// <inheritdoc />
    public void SetParameters(Vector<T> parameters)
    {
        if (parameters is null) throw new ArgumentNullException(nameof(parameters));
        int expected = _isPresent is null || _isPresent() ? 1 : 0;
        if (parameters.Length != expected)
            throw new ArgumentException(
                $"Expected exactly {expected} values for the scalar parameter, got {parameters.Length}.",
                nameof(parameters));
        if (expected == 0) return;
        _set(parameters[0]);
    }
}

/// <summary>
/// A component whose width is decided BY the vector it is restored from, not checked against it.
/// </summary>
/// <remarks>
/// For models that genuinely do not know their own size until they are fitted -- a propensity
/// model has no coefficients yet, a Kaplan-Meier curve has as many points as the data had event
/// times. A fresh instance of one declares zero parameters, and restoring a checkpoint INTO a
/// fresh instance is the whole point of a checkpoint, so a strict length check made every such
/// load throw. The registry gives a component marked this way whatever the fixed-size components
/// leave; at most one may be registered, and it must be last.
/// </remarks>
public interface IVariableLengthParameterSource<T> : IParameterSource<T>
{
    /// <summary>
    /// Gets whether this source may learn a different width from the next restore payload.
    /// </summary>
    /// <remarks>
    /// Some sources are genuinely variable for their whole lifetime. A replaceable vector field is
    /// different: it needs one deferred restore while empty, then its materialized width becomes an
    /// exact contract. Keeping that distinction here prevents a later malformed checkpoint from
    /// silently resizing an already initialized model.
    /// </remarks>
    bool CanResizeOnRestore { get; }
}

/// <summary>
/// Persists the non-numeric structure that gives a variable parameter surface its shape.
/// </summary>
/// <remarks>
/// A flat parameter vector can restore values only after the destination owns the same slots. Sparse
/// tables are the canonical example: their state/action keys are topology, while the values stored at
/// those keys are parameters. Model bases write this small topology block before restoring the vector,
/// keeping values single-owned by <see cref="IParameterSource{T}"/>.
/// </remarks>
public interface IParameterTopologySource
{
    /// <summary>Writes the keys/shapes required to recreate this source's parameter slots.</summary>
    void WriteParameterTopology(BinaryWriter writer);

    /// <summary>Recreates this source's parameter slots without restoring their numeric values.</summary>
    void ReadParameterTopology(BinaryReader reader);
}

/// <summary>
/// A whole <see cref="Vector{T}"/> field exposed as a parameter surface.
/// </summary>
/// <remarks>
/// Takes a setter as well as a getter because the models that hold parameters this way REPLACE the
/// vector on restore rather than writing into it. A source that only read the field would restore
/// into a vector the model no longer references.
/// </remarks>
public sealed class VectorFieldParameterSource<T> : IVariableLengthParameterSource<T>, IParameterLayoutSource
{
    private readonly Func<Vector<T>?> _get;
    private readonly Action<Vector<T>> _set;

    /// <summary>Creates a source over a vector-valued field.</summary>
    public VectorFieldParameterSource(Func<Vector<T>?> get, Action<Vector<T>> set)
    {
        _get = get ?? throw new ArgumentNullException(nameof(get));
        _set = set ?? throw new ArgumentNullException(nameof(set));
    }

    /// <inheritdoc />
    public long ParameterCount => _get()?.Length ?? 0;

    /// <inheritdoc />
    public bool CanResizeOnRestore => ParameterCount == 0;

    /// <inheritdoc />
    public IReadOnlyList<ParameterSlotDescriptor> GetParameterLayout()
    {
        var value = _get();
        return new[]
        {
            new ParameterSlotDescriptor(
                "$", ParameterSlotRole.Trainable,
                value is null ? ParameterReadiness.ShapeDeferred
                    : value.Length == 0 ? ParameterReadiness.ShapeResolvedUnmaterialized
                    : ParameterReadiness.Materialized,
                value is null ? null : (long?)value.Length,
                shape: value is null ? null : new[] { value.Length },
                elementType: typeof(T).FullName)
        };
    }

    /// <inheritdoc />
    public Vector<T> GetParameters()
    {
        var current = _get();
        if (current is null) return new Vector<T>(0);
        var result = new Vector<T>(current.Length);
        current.AsSpan().CopyTo(result.AsWritableSpan());
        return result;
    }

    /// <inheritdoc />
    public void SetParameters(Vector<T> parameters)
    {
        if (parameters is null) throw new ArgumentNullException(nameof(parameters));
        _set(parameters);
    }
}

/// <summary>
/// Adapts a component that already exposes count / read / write but does not implement
/// <see cref="IParameterSource{T}"/>.
/// </summary>
/// <remarks>
/// For types the registry cannot hold directly because they sit outside the interface hierarchy --
/// a projector head, a helper network, an internal block. Preferable to widening those types'
/// interfaces when they are not ours to change; where they ARE ours, implementing
/// <see cref="IParameterSource{T}"/> on them directly is cleaner and this adapter is unnecessary.
/// </remarks>
public sealed class DelegatingParameterSource<T> : IParameterSource<T>
{
    private readonly Func<long> _count;
    private readonly Func<Vector<T>> _get;
    private readonly Action<Vector<T>> _set;

    /// <summary>Creates a source from count, read and write delegates.</summary>
    public DelegatingParameterSource(Func<long> count, Func<Vector<T>> get, Action<Vector<T>> set)
    {
        _count = count ?? throw new ArgumentNullException(nameof(count));
        _get = get ?? throw new ArgumentNullException(nameof(get));
        _set = set ?? throw new ArgumentNullException(nameof(set));
    }

    /// <inheritdoc />
    public long ParameterCount => _count();

    /// <inheritdoc />
    public Vector<T> GetParameters() => _get();

    /// <inheritdoc />
    public void SetParameters(Vector<T> parameters)
    {
        if (parameters is null) throw new ArgumentNullException(nameof(parameters));
        _set(parameters);
    }
}

/// <summary>
/// Like <see cref="DelegatingParameterSource{T}"/>, but sized BY the vector it is restored from.
/// </summary>
/// <remarks>
/// For a model that packs several pieces into one vector whose width it does not know until it is
/// fitted -- an online learner writes its weights and then a bias, and learns how many weights
/// there are from the first vector it sees. Splitting that into two components would put the
/// variable-length piece FIRST, which the registry cannot slice; owning the whole packing in one
/// component keeps the layout exactly as it was and still leaves one place that decides it.
/// </remarks>
public sealed class VariableLengthParameterSource<T> :
    IVariableLengthParameterSource<T>, IParameterLayoutSource
{
    private readonly Func<long> _count;
    private readonly Func<Vector<T>> _get;
    private readonly Action<Vector<T>> _set;

    /// <summary>Creates a source from count, read and write delegates.</summary>
    public VariableLengthParameterSource(Func<long> count, Func<Vector<T>> get, Action<Vector<T>> set)
    {
        _count = count ?? throw new ArgumentNullException(nameof(count));
        _get = get ?? throw new ArgumentNullException(nameof(get));
        _set = set ?? throw new ArgumentNullException(nameof(set));
    }

    /// <inheritdoc />
    public long ParameterCount => _count();

    /// <inheritdoc />
    public bool CanResizeOnRestore => true;

    /// <inheritdoc />
    public IReadOnlyList<ParameterSlotDescriptor> GetParameterLayout()
    {
        try
        {
            long count = _count();
            if (count < 0)
                throw new InvalidOperationException(
                    $"A variable-length parameter source reported a negative count ({count}).");

            return new[]
            {
                new ParameterSlotDescriptor(
                    "$", ParameterSlotRole.Trainable,
                    count == 0 ? ParameterReadiness.ParameterFree : ParameterReadiness.Materialized,
                    count)
            };
        }
        catch (ParameterLayoutNotReadyException)
        {
            // A composite source often computes its width by packing a child model. Before that
            // child is fitted, asking for the width is a metadata query, not a value read. Preserve
            // the deferred layout so capability checks can select the direct training path without
            // forcing the child to expose parameters prematurely.
            return new[]
            {
                new ParameterSlotDescriptor(
                    "$", ParameterSlotRole.Trainable,
                    ParameterReadiness.FitDeferred, null)
            };
        }
    }

    /// <inheritdoc />
    public Vector<T> GetParameters() => _get();

    /// <inheritdoc />
    public void SetParameters(Vector<T> parameters)
    {
        if (parameters is null) throw new ArgumentNullException(nameof(parameters));
        _set(parameters);
    }
}

/// <summary>
/// Exposes an explicitly classified fitted object graph through the canonical numeric parameter
/// manifest without requiring its model to hand-write count, flatten and restore methods.
/// </summary>
/// <remarks>
/// <para>
/// Tree ensembles and other non-gradient models learn topology as well as numeric leaves. Treating
/// only tensors as persistent parameters silently loses the actual model, while guessing that every
/// object is persistent would capture caches and services. This adapter is therefore generator-only
/// and opt-in through <c>[FittedParameter]</c>.
/// </para>
/// <para>
/// Compact UTF-8 JSON bytes are represented as exact numeric values in the flat vector. Every byte
/// is exactly representable by the framework's supported floating-point types, restore validates
/// the integral byte domain before deserializing, and the learned-state role keeps this surface out
/// of optimizer initialization. A null value remains fit-deferred; a fresh model can accept one
/// variable-width restore, after which its materialized width becomes an exact contract.
/// </para>
/// </remarks>
public sealed class SerializedObjectParameterSource<T> :
    IVariableLengthParameterSource<T>, IParameterLayoutSource
{
    private static readonly JsonSerializerSettings SerializerSettings = new()
    {
        ConstructorHandling = ConstructorHandling.AllowNonPublicDefaultConstructor,
        Formatting = Formatting.None,
        TypeNameHandling = TypeNameHandling.None
    };

    private readonly Func<object?> _get;
    private readonly Action<object?> _set;
    private readonly Type _stateType;

    /// <summary>Creates a source over one assignable fitted-state member.</summary>
    public SerializedObjectParameterSource(
        Func<object?> get,
        Action<object?> set,
        Type stateType)
    {
        _get = get ?? throw new ArgumentNullException(nameof(get));
        _set = set ?? throw new ArgumentNullException(nameof(set));
        _stateType = stateType ?? throw new ArgumentNullException(nameof(stateType));
    }

    /// <inheritdoc />
    public long ParameterCount => SerializeCurrent()?.LongLength ?? 0;

    /// <inheritdoc />
    public bool CanResizeOnRestore => _get() is null;

    /// <inheritdoc />
    public IReadOnlyList<ParameterSlotDescriptor> GetParameterLayout()
    {
        var bytes = SerializeCurrent();
        return new[]
        {
            new ParameterSlotDescriptor(
                "$",
                ParameterSlotRole.LearnedState,
                bytes is null ? ParameterReadiness.FitDeferred : ParameterReadiness.Materialized,
                bytes?.LongLength,
                shape: bytes is null ? null : new[] { bytes.Length },
                elementType: _stateType.FullName)
        };
    }

    /// <inheritdoc />
    public Vector<T> GetParameters()
    {
        var bytes = SerializeCurrent();
        if (bytes is null) return new Vector<T>(0);

        var values = new double[bytes.Length];
        for (int i = 0; i < bytes.Length; i++) values[i] = bytes[i];
        return new Vector<T>(ConversionsHelper.FromDoubles<T>(values));
    }

    /// <inheritdoc />
    public void SetParameters(Vector<T> parameters)
    {
        if (parameters is null) throw new ArgumentNullException(nameof(parameters));
        if (parameters.Length == 0)
        {
            _set(null);
            return;
        }

        var bytes = new byte[parameters.Length];
        var values = ConversionsHelper.ToDoubles<T>(parameters.AsSpan());
        for (int i = 0; i < values.Length; i++)
        {
            double value = values[i];
            double integral = Math.Round(value);
            // AiDotNet targets net471, where double.IsFinite is unavailable.
            if (double.IsNaN(value) || double.IsInfinity(value)
                || value < byte.MinValue || value > byte.MaxValue
                || value != integral)
            {
                throw new ArgumentException(
                    $"Value at offset {i} is {value}; serialized fitted state requires integral " +
                    $"bytes in the inclusive range [{byte.MinValue}, {byte.MaxValue}].",
                    nameof(parameters));
            }
            bytes[i] = checked((byte)integral);
        }

        string json = Encoding.UTF8.GetString(bytes);
        object? restored;
        try
        {
            restored = JsonConvert.DeserializeObject(json, _stateType, SerializerSettings);
        }
        catch (JsonException exception)
        {
            throw new ArgumentException(
                $"The parameter vector is not valid serialized fitted state for " +
                $"'{_stateType.FullName}'.",
                nameof(parameters),
                exception);
        }

        if (restored is null)
            throw new ArgumentException(
                $"The parameter vector deserialized to null for fitted state " +
                $"'{_stateType.FullName}'.",
                nameof(parameters));
        _set(restored);
    }

    private byte[]? SerializeCurrent()
    {
        var current = _get();
        if (current is null) return null;
        string json = JsonConvert.SerializeObject(current, Formatting.None, SerializerSettings);
        return Encoding.UTF8.GetBytes(json);
    }
}

/// <summary>
/// One or more tensor lists exposed as a single parameter surface, concatenated in the order the
/// lists are given and, within each list, in index order.
/// </summary>
/// <remarks>
/// <para>
/// For models that hold weights as bare <c>List&lt;Tensor&lt;T&gt;&gt;</c> rather than layers -- a
/// feature-pyramid neck keeps a lateral weight and bias per level, and an output pair per level.
/// The tensors are written THROUGH, never replaced, so a restore reaches the same instances the
/// forward pass reads.
/// </para>
/// <para>
/// The lists are also exposed as LIVE chunks, one per tensor. Without that the registry could only
/// hand an optimizer a flat copy of these weights, and a tape-based training step - which keys
/// gradients by tensor reference - had nothing it could update in place, so every neck weight stayed
/// at its initial value.
/// </para>
/// </remarks>
public sealed class TensorListParameterSource<T> : IParameterSource<T>, IParameterChunkSource<T>, IParameterLayoutSource
{
    private readonly Func<IReadOnlyList<Tensor<T>>>[] _lists;

    /// <inheritdoc />
    public IReadOnlyList<ParameterSlotDescriptor> GetParameterLayout()
    {
        var slots = new List<ParameterSlotDescriptor>();
        foreach (var chunk in GetParameterStateChunks())
        {
            slots.Add(new ParameterSlotDescriptor(
                chunk.StableId, chunk.Role, ParameterReadiness.Materialized, chunk.Tensor.Length,
                shape: chunk.Tensor.Shape.ToArray(), elementType: typeof(T).FullName));
        }
        return slots;
    }

    /// <summary>Creates a source over the given tensor lists, in order.</summary>
    public TensorListParameterSource(params Func<IReadOnlyList<Tensor<T>>>[] lists)
    {
        _lists = lists ?? throw new ArgumentNullException(nameof(lists));
    }

    private IEnumerable<Tensor<T>> Tensors()
    {
        foreach (var list in _lists)
        {
            var items = list();
            if (items is null) continue;
            foreach (var t in items)
            {
                if (t is not null) yield return t;
            }
        }
    }

    /// <inheritdoc />
    public long ParameterCount
    {
        get
        {
            long total = 0;
            foreach (var t in Tensors()) total += t.Length;
            return total;
        }
    }

    /// <inheritdoc />
    public Vector<T> GetParameters()
    {
        var result = new Vector<T>(checked((int)ParameterCount));
        int idx = 0;
        var destination = result.AsWritableSpan();
        foreach (var t in Tensors())
        {
            t.ToArray().AsSpan().CopyTo(destination.Slice(idx));
            idx += t.Length;
        }
        return result;
    }

    /// <inheritdoc />
    public void SetParameters(Vector<T> parameters)
    {
        if (parameters is null) throw new ArgumentNullException(nameof(parameters));
        int expected = checked((int)ParameterCount);
        if (parameters.Length != expected)
            throw new ArgumentException(
                $"Expected exactly {expected} values for the tensor lists, got {parameters.Length}.",
                nameof(parameters));
        int idx = 0;
        var source = parameters.AsSpan();
        foreach (var t in Tensors())
        {
            ParameterChunkBuffer.WriteLogical<T>(source.Slice(idx, t.Length), t);
            idx += t.Length;
        }
    }

    /// <inheritdoc />
    public IEnumerable<ParameterChunk<T>> GetParameterStateChunks()
    {
        for (int list = 0; list < _lists.Length; list++)
        {
            var items = _lists[list]();
            if (items is null) continue;
            for (int i = 0; i < items.Count; i++)
            {
                var tensor = items[i];
                if (tensor is null || tensor.Length == 0) continue;
                yield return new ParameterChunk<T>($"{list}.{i}", ParameterSlotRole.Trainable, tensor);
            }
        }
    }
}
