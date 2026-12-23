using AiDotNet.Tensors.Engines;

namespace AiDotNet.VisionLanguage.ThreeD;

/// <summary>Lifts the pixels or patches of a camera image into 3D points, and moves points between coordinates.</summary>
internal static class PinholeCamera
{
    /// <summary>
    /// One point for every cell of a <paramref name="rows"/>×<paramref name="columns"/> grid over the image whose center has a
    /// depth, in the camera's coordinates (x right, y down, z forward).
    /// </summary>
    /// <param name="depth">Each pixel's distance along the camera's axis <c>[height, width]</c>; 0 where it is unknown.</param>
    /// <param name="intrinsics">The camera matrix <c>[3, 3]</c> for the depth image's pixels.</param>
    /// <returns>The cells that have a point, and the points' positions, three values each.</returns>
    public static (int[] Cells, double[] Positions) Lift<T>(Tensor<T> depth, Tensor<T> intrinsics, int rows, int columns)
    {
        double[] z = depth.Cast<double>().ToArray(), k = intrinsics.Cast<double>().ToArray();
        if (k[0] == 0 || k[4] == 0) throw new ArgumentException("The camera matrix needs its focal lengths.", nameof(intrinsics));
        int height = depth.Shape[0], width = depth.Shape[1];
        var cells = new List<int>();
        var positions = new List<double>();
        for (int cell = 0; cell < rows * columns; cell++)
        {
            // The cell's center, where whole numbers are the centers of pixels.
            double v = (cell / columns + 0.5) * height / rows - 0.5, u = (cell % columns + 0.5) * width / columns - 0.5;
            double d = z[(int)Math.Floor(v + 0.5) * width + (int)Math.Floor(u + 0.5)];
            if (!(d > 0) || double.IsInfinity(d)) continue;
            double y = (v - k[5]) / k[4];
            cells.Add(cell);
            positions.Add((u - k[2] - k[1] * y) / k[0] * d);
            positions.Add(y * d);
            positions.Add(d);
        }
        return cells.Count > 0 ? (cells.ToArray(), positions.ToArray()) : throw new ArgumentException("No pixel has a depth.", nameof(depth));
    }

    /// <summary>The given cells of feature planes <c>[channels, height, width]</c>, one row each.</summary>
    public static Tensor<T> Rows<T>(IEngine engine, Tensor<T> planes, int[] cells) => engine.TensorIndexSelect(
        engine.TensorPermute(engine.Reshape(planes, new[] { planes.Shape[0], planes.Shape[1] * planes.Shape[2] }), new[] { 1, 0 }),
        new Tensor<int>(cells, new[] { cells.Length }), 0);

    /// <summary>Points whose last three values, the position, are moved by a pose <c>[4, 4]</c>.</summary>
    public static Tensor<T> Move<T>(IEngine engine, Tensor<T> points, Tensor<T> pose)
    {
        int n = points.Shape[0], width = points.Shape[1];
        var upper = engine.TensorNarrow(pose, 0, 0, 3);
        var turn = engine.TensorPermute(engine.TensorNarrow(upper, 1, 0, 3), new[] { 1, 0 });
        var shift = engine.TensorPermute(engine.TensorNarrow(upper, 1, 3, 1), new[] { 1, 0 });
        var moved = engine.TensorMatMul(engine.TensorNarrow(points, 1, width - 3, 3), turn);
        return engine.TensorConcatenate(new[]
        {
            engine.TensorNarrow(points, 1, 0, width - 3), engine.TensorAdd(moved, engine.TensorBroadcastTo(shift, new[] { n, 3 })),
        }, 1);
    }

    /// <summary>Refuses a tensor of another shape; -1 is any size.</summary>
    public static void Require<T>(Tensor<T> tensor, string name, params int[] shape)
    {
        if (tensor is null) throw new ArgumentNullException(name);
        if (tensor.Rank != shape.Length || tensor.Length == 0 || shape.Where((size, axis) => size >= 0 && tensor.Shape[axis] != size).Any())
            throw new ArgumentException($"{name} must be [{string.Join(", ", shape.Select(s => s < 0 ? "any" : s.ToString()))}]; got "
                + $"[{string.Join(", ", tensor.Shape.ToArray())}].", name);
    }
}
