using AiDotNet.Helpers;

namespace AiDotNet.Tests.UnitTests.PointCloud;

/// <summary>Balls and cubes as point clouds, for the tests of the point networks on batches.</summary>
internal static class TurnedShapes
{
    internal const int Points = 96;

    /// <summary>Points on a ball (even rows) or a cube (odd rows), each turned another way and scaled to the unit ball.</summary>
    internal static Tensor<double> Shapes(int first, int count)
    {
        var clouds = new Tensor<double>(new[] { count, Points, 3 });
        for (int c = 0; c < count; c++)
        {
            var random = RandomHelper.CreateSeededRandom(first + c);
            double Normal() => Math.Sqrt(-2 * Math.Log(1 - random.NextDouble())) * Math.Cos(2 * Math.PI * random.NextDouble());
            // A random unit quaternion is a random rotation.
            var q = new[] { Normal(), Normal(), Normal(), Normal() };
            double size = Math.Sqrt(q.Sum(v => v * v));
            double w = q[0] / size, x = q[1] / size, y = q[2] / size, z = q[3] / size;
            var turn = new[,]
            {
                { 1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w) },
                { 2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w) },
                { 2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y) },
            };
            double reach = (first + c) % 2 == 0 ? 1 : Math.Sqrt(3);
            for (int p = 0; p < Points; p++)
            {
                double[] at;
                if ((first + c) % 2 == 0)
                {
                    at = new[] { Normal(), Normal(), Normal() };
                    double length = Math.Sqrt(at.Sum(v => v * v));
                    at = at.Select(v => v / length).ToArray();
                }
                else
                {
                    at = new[] { 2 * random.NextDouble() - 1, 2 * random.NextDouble() - 1, 2 * random.NextDouble() - 1 };
                    at[random.Next(3)] = random.Next(2) * 2 - 1;
                }

                for (int d = 0; d < 3; d++) clouds[c, p, d] = (at[0] * turn[d, 0] + at[1] * turn[d, 1] + at[2] * turn[d, 2]) / reach;
            }
        }

        return clouds;
    }

    internal static Tensor<double> Classes(int count, int? changed = null)
    {
        var target = new Tensor<double>(new[] { count, 2 });
        for (int c = 0; c < count; c++) target[c, c == changed ? 1 - c % 2 : c % 2] = 1;
        return target;
    }

    internal static Tensor<double> One(Tensor<double> clouds, int index)
    {
        var one = new Tensor<double>(new[] { Points, 3 });
        for (int p = 0; p < Points; p++)
            for (int d = 0; d < 3; d++) one[p, d] = clouds[index, p, d];
        return one;
    }
}
