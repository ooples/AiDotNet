using AiDotNet.Agentic.Models.Local;

namespace AiDotNet.ModelLoading;

internal abstract partial class TorchTensorSource
{
    /// <summary>A tensor that a checkpoint stores as some rows of a larger matrix.</summary>
    /// <param name="Name">The stored matrix's name.</param>
    /// <param name="StoredRows">The stored matrix's rows.</param>
    /// <param name="Columns">The columns of both.</param>
    /// <param name="Rows">The tensor's own rows.</param>
    /// <param name="RowOf">The tensor's row that a stored row holds, or -1. Must rise with the stored row, so the values
    /// arrive in the tensor's order.</param>
    internal sealed record JointRows(string Name, int StoredRows, int Columns, int Rows, Func<int, int> RowOf);

    /// <summary>The same tensors, those that <paramref name="find"/> knows read out of the matrix that holds them.</summary>
    /// <param name="find">Where a name's rows are stored; null for a tensor stored on its own.</param>
    public TorchTensorSource WithJointRows(Func<string, JointRows?> find) => new Joint(this, find);

    private sealed class Joint : TorchTensorSource
    {
        private readonly TorchTensorSource _inner;
        private readonly Func<string, JointRows?> _find;

        public Joint(TorchTensorSource inner, Func<string, JointRows?> find) { _inner = inner; _find = find; }

        protected override string Description => _inner.Description;

        public override bool Contains(string name) => _inner.Contains(_find(name)?.Name ?? name);

        public override long[]? ShapeOf(string name) =>
            _find(name) is { } part ? new long[] { part.Rows, part.Columns } : _inner.ShapeOf(name);

        public override double[]? TryRead(string name, int[]? shape = null) =>
            _find(name) is null ? _inner.TryRead(name, shape) : base.TryRead(name, shape);

        protected override long Decode(string name, int[] shape, SafetensorsFile.DecodedChunk sink)
        {
            if (_find(name) is not { } part) return _inner.Decode(name, shape, sink);
            long read = 0;
            _inner.ReadChunks(part.Name, new[] { part.StoredRows, part.Columns }, (start, values) =>
            {
                for (int at = 0; at < values.Length;)
                {
                    int column = (start + at) % part.Columns;
                    int count = Math.Min(part.Columns - column, values.Length - at);
                    int row = part.RowOf((start + at) / part.Columns);
                    if (row >= 0)
                    {
                        sink(row * part.Columns + column, values.Slice(at, count));
                        read += count;
                    }
                    at += count;
                }
            });
            return read;
        }
    }
}
