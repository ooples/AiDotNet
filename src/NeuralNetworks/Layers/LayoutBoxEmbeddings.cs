using AiDotNet.Tensors.Engines;

namespace AiDotNet.NeuralNetworks.Layers;

/// <summary>
/// The learned embeddings of a token's box that the LayoutLM models and LiLT add or join: left, top, right, bottom, height
/// and width, each looked up in its table and laid side by side (Xu et al. 2021, Section 3.1).
/// </summary>
/// <remarks>Left and right share a table, and so do top and bottom. Coordinates are whole numbers from 0 to 1000, as the
/// papers normalize a page.</remarks>
internal sealed class LayoutBoxEmbeddings<T>
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();
    private readonly IEngine _engine;
    private readonly int _rows;
    private readonly int _coordinate;
    private readonly int _shape;
    private readonly BiasFreeLinearLayer<T> _x;
    private readonly BiasFreeLinearLayer<T> _y;
    private readonly BiasFreeLinearLayer<T> _height;
    private readonly BiasFreeLinearLayer<T> _width;

    /// <param name="engine">The engine every operation runs on.</param>
    /// <param name="layers">Receives the four tables.</param>
    /// <param name="rows">Rows of each table: one more than the largest coordinate it can hold (1024 in the papers).</param>
    /// <param name="coordinate">Width of a coordinate's embedding.</param>
    /// <param name="shape">Width of a height's or width's embedding.</param>
    public LayoutBoxEmbeddings(IEngine engine, List<LayerBase<T>> layers, int rows, int coordinate, int shape)
    {
        _engine = engine;
        _rows = rows;
        _coordinate = coordinate;
        _shape = shape;
        BiasFreeLinearLayer<T> Table(int width)
        {
            var table = new BiasFreeLinearLayer<T>(1, rows * width);
            layers.Add(table);
            return table;
        }
        _x = Table(coordinate);
        _y = Table(coordinate);
        _height = Table(shape);
        _width = Table(shape);
    }

    /// <summary>Width of the joined embeddings.</summary>
    public int Width => (4 * _coordinate) + (2 * _shape);

    /// <summary>The tables in stored order.</summary>
    public IEnumerable<BiasFreeLinearLayer<T>> Tables => new[] { _x, _y, _height, _width };

    /// <summary>The joined embeddings <c>[N, Width]</c> of boxes <c>[N, 4]</c> (left, top, right, bottom).</summary>
    public Tensor<T> Embed(Tensor<T> boxes) => _engine.TensorConcatenate(Parts(boxes), 1);

    /// <summary>The sum of the six embeddings <c>[N, width]</c>, as LayoutLM uses them (Xu et al. 2020, Section 2.2); all are
    /// equally wide.</summary>
    public Tensor<T> Sum(Tensor<T> boxes)
    {
        if (_coordinate != _shape) throw new InvalidOperationException("Embeddings of different widths can't be added.");
        return Parts(boxes).Aggregate((a, b) => _engine.TensorAdd(a, b));
    }

    private Tensor<T>[] Parts(Tensor<T> boxes)
    {
        int n = boxes.Shape[0];
        Tensor<T> left, top, right, bottom, height, width;
        using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>())
        {
            Tensor<T> Column(int column) => _engine.Reshape(_engine.TensorSlice(boxes, new[] { 0, column }, new[] { n, 1 }), new[] { n });
            // A box whose corners are swapped has extent 0, and none is larger than the table (the official clip).
            Tensor<T> Extent(Tensor<T> to, Tensor<T> from) =>
                _engine.TensorClamp(_engine.TensorSubtract(to, from), NumOps.Zero, NumOps.FromDouble(_rows - 1));
            (left, top, right, bottom) = (Column(0), Column(1), Column(2), Column(3));
            (height, width) = (Extent(bottom, top), Extent(right, left));
        }
        Tensor<T> Look(BiasFreeLinearLayer<T> table, int size, Tensor<T> at) => _engine.TensorEmbeddingLookupFromFloatIndices(
            _engine.Reshape(table.Forward(new Tensor<T>(new[] { 1, 1 }, new Vector<T>(new[] { NumOps.One }))), new[] { _rows, size }), at);
        return new[]
        {
            Look(_x, _coordinate, left), Look(_y, _coordinate, top), Look(_x, _coordinate, right), Look(_y, _coordinate, bottom),
            Look(_height, _shape, height), Look(_width, _shape, width),
        };
    }
}
