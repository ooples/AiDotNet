using AiDotNet.Validation;
using AiDotNet.Helpers;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Training;

namespace AiDotNet.SelfSupervisedLearning;

/// <summary>Copies or averages live projector tensors without flattening weights onto the host.</summary>
internal static class ProjectorParameterTransfer<T>
{
    internal static IEnumerable<AiDotNet.Models.Parameters.ParameterChunk<T>> StateChunks(IProjectorHead<T> projector)
    {
        var tensors = projector.GetTrainableTensors();
        for (int i = 0; i < tensors.Count; i++)
            yield return new AiDotNet.Models.Parameters.ParameterChunk<T>($"tensor={i:D8}",
                AiDotNet.Models.Parameters.ParameterSlotRole.Trainable, tensors[i]);
    }

    internal static IReadOnlyList<AiDotNet.Models.Parameters.ParameterSlotDescriptor> Layout(IProjectorHead<T> projector)
        => StateChunks(projector).Select(chunk => new AiDotNet.Models.Parameters.ParameterSlotDescriptor(
            chunk.StableId, chunk.Role, AiDotNet.Models.Parameters.ParameterReadiness.Materialized,
            chunk.Tensor.Length, shape: chunk.Tensor.Shape.ToArray(), elementType: typeof(T).FullName)).ToArray();

    internal static void Copy(IProjectorHead<T> source, IProjectorHead<T> destination, bool leadingProjectorOnly = false)
        => Update(source, destination, 0, leadingProjectorOnly);

    internal static void Update(IProjectorHead<T> source, IProjectorHead<T> destination,
        double momentum, bool leadingProjectorOnly = false)
    {
        if (double.IsNaN(momentum) || momentum < 0 || momentum > 1) throw new ArgumentOutOfRangeException(nameof(momentum));
        var from = source.GetTrainableTensors();
        var to = destination.GetTrainableTensors();
        if (from.Count < to.Count || (!leadingProjectorOnly && from.Count != to.Count))
            throw new ArgumentException("Projector parameter layouts differ.", nameof(source));
        for (int i = 0; i < to.Count; i++)
            if (!from[i].Shape.ToArray().SequenceEqual(to[i].Shape.ToArray()))
                throw new ArgumentException($"Projector tensor {i} has an incompatible shape.", nameof(source));
        using var noGrad = new NoGradScope<T>();
        using var noArena = AiDotNet.Tensors.Helpers.TensorArena.Suspend();
        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        var keep = ops.FromDouble(momentum);
        var take = ops.FromDouble(1 - momentum);
        // Compute every source before writing: even aliased or reordered live tensors are safe.
        var updated = momentum == 0
            ? TensorCheckpoint<T>.Capture(from.Take(to.Count).ToArray())
            : to.Select((tensor, i) => engine.TensorAdd(
                engine.TensorMultiplyScalar(tensor, keep),
                engine.TensorMultiplyScalar(from[i], take))).ToArray();
        TensorCheckpoint<T>.Restore(to, updated);
    }

    /// <summary>Joins tensors into one vector.</summary>
    internal static Vector<T> Flatten(IReadOnlyList<Tensor<T>> tensors)
    {
        var values = new Vector<T>(tensors.Sum(tensor => tensor.Length));
        int position = 0;
        foreach (var tensor in tensors)
        {
            tensor.Contiguous().AsSpan().CopyTo(values.AsWritableSpan().Slice(position, tensor.Length));
            position += tensor.Length;
        }

        return values;
    }

    /// <summary>Writes a vector made by <see cref="Flatten"/> back into tensors.</summary>
    internal static void Unflatten(Vector<T> values, IReadOnlyList<Tensor<T>> tensors)
    {
        Guard.NotNull(values);
        int count = tensors.Sum(tensor => tensor.Length);
        if (values.Length != count)
            throw new ArgumentException($"Expected {count} values, got {values.Length}.", nameof(values));
        int position = 0;
        foreach (var tensor in tensors)
        {
            values.AsSpan().Slice(position, tensor.Length).CopyTo(tensor.AsWritableSpan());
            AiDotNetEngine.Current.InvalidatePersistentTensor(tensor);
            position += tensor.Length;
        }
    }
}
