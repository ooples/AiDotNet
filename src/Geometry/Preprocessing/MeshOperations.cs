using AiDotNet.Geometry.Data;
using AiDotNet.PointCloud.Data;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.Interfaces;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Geometry.Preprocessing;

/// <summary>
/// Provides mesh processing operations for triangle meshes.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
public static class MeshOperations<T>
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();

    /// <summary>
    /// Computes face normals for a triangle mesh.
    /// </summary>
    public static Tensor<T> ComputeFaceNormals(TriangleMeshData<T> mesh)
    {
        if (mesh.NumFaces == 0)
        {
            return new Tensor<T>(new[] { 0, 3 });
        }

        var crossProducts = GeometryEngineOps<T>.FaceCrossProducts(mesh.Vertices, mesh.Faces);
        return GeometryEngineOps<T>.NormalizeRowsAbove(crossProducts, NumOps.FromDouble(1e-10));
    }

    /// <summary>
    /// Computes vertex normals by averaging adjacent face normals.
    /// </summary>
    public static Tensor<T> ComputeVertexNormals(TriangleMeshData<T> mesh)
    {
        var faceNormals = ComputeFaceNormals(mesh);
        var sums = GeometryEngineOps<T>.AccumulateToVertices(faceNormals, mesh.Faces, mesh.NumVertices);
        return GeometryEngineOps<T>.NormalizeRowsAbove(sums, NumOps.FromDouble(1e-10));
    }

    /// <summary>
    /// Builds a vertex adjacency list (which vertices are connected by edges).
    /// </summary>
    public static List<int>[] BuildVertexAdjacency(TriangleMeshData<T> mesh)
    {
        int numVertices = mesh.NumVertices;

        var adjacency = new List<int>[numVertices];
        for (int v = 0; v < numVertices; v++)
        {
            adjacency[v] = [];
        }

        var faces = mesh.Faces.ToArray();
        for (int offset = 0; offset + 2 < faces.Length; offset += 3)
        {
            int v0 = faces[offset];
            int v1 = faces[offset + 1];
            int v2 = faces[offset + 2];

            AddEdge(adjacency, v0, v1);
            AddEdge(adjacency, v1, v2);
            AddEdge(adjacency, v2, v0);
        }

        return adjacency;
    }

    /// <summary>
    /// Samples points uniformly from the mesh surface.
    /// </summary>
    public static PointCloudData<T> SamplePoints(
        TriangleMeshData<T> mesh,
        int numSamples,
        int? seed = null,
        bool includeNormals = true)
    {
        var engine = AiDotNetEngine.Current;
        int numFaces = mesh.NumFaces;
        var random = seed.HasValue ? RandomHelper.CreateSeededRandom(seed.Value) : RandomHelper.CreateSecureRandom();

        var crossProducts = GeometryEngineOps<T>.FaceCrossProducts(mesh.Vertices, mesh.Faces);
        var doubleAreasTensor = engine.TensorSqrt(GeometryEngineOps<T>.RowSquaredNorms(crossProducts)).Cast<double>();
        var doubleAreasSpan = (doubleAreasTensor.IsContiguous ? doubleAreasTensor : doubleAreasTensor.Contiguous()).AsSpan();

        var areas = new double[numFaces];
        double totalArea = 0;

        for (int f = 0; f < numFaces; f++)
        {
            double area = 0.5 * doubleAreasSpan[f];
            areas[f] = area;
            totalArea += area;
        }

        var cdf = new double[numFaces];
        double cumulative = 0;
        for (int f = 0; f < numFaces; f++)
        {
            cumulative += areas[f] / totalArea;
            cdf[f] = cumulative;
        }

        Tensor<T>? faceNormals = includeNormals ? ComputeFaceNormals(mesh) : null;
        var verticesDouble = mesh.Vertices.Cast<double>();
        var verticesSpan = (verticesDouble.IsContiguous ? verticesDouble : verticesDouble.Contiguous()).AsSpan();
        var facesSpan = (mesh.Faces.IsContiguous ? mesh.Faces : mesh.Faces.Contiguous()).AsSpan();

        int numFeatures = includeNormals ? 6 : 3;
        var sampledPositionsDouble = new double[numSamples * 3];
        var sampledFaceIndices = new int[numSamples];

        for (int i = 0; i < numSamples; i++)
        {
            double r = random.NextDouble();
            int faceIdx = Array.BinarySearch(cdf, r);
            if (faceIdx < 0)
            {
                faceIdx = ~faceIdx;
            }
            faceIdx = Math.Min(faceIdx, numFaces - 1);
            sampledFaceIndices[i] = faceIdx;

            double u = random.NextDouble();
            double v = random.NextDouble();
            if (u + v > 1)
            {
                u = 1 - u;
                v = 1 - v;
            }
            double w = 1 - u - v;

            int faceOffset = faceIdx * 3;
            int v0 = facesSpan[faceOffset] * 3;
            int v1 = facesSpan[faceOffset + 1] * 3;
            int v2 = facesSpan[faceOffset + 2] * 3;

            int posIdx = i * 3;
            sampledPositionsDouble[posIdx] = w * verticesSpan[v0] + u * verticesSpan[v1] + v * verticesSpan[v2];
            sampledPositionsDouble[posIdx + 1] = w * verticesSpan[v0 + 1] + u * verticesSpan[v1 + 1] + v * verticesSpan[v2 + 1];
            sampledPositionsDouble[posIdx + 2] = w * verticesSpan[v0 + 2] + u * verticesSpan[v1 + 2] + v * verticesSpan[v2 + 2];
        }

        var positionsTensor = new Tensor<double>(sampledPositionsDouble, [numSamples, 3]).Cast<T>();

        if (includeNormals && faceNormals != null)
        {
            var posSpan = (positionsTensor.IsContiguous ? positionsTensor : positionsTensor.Contiguous()).AsSpan();
            var normSpan = (faceNormals.IsContiguous ? faceNormals : faceNormals.Contiguous()).AsSpan();
            var pointData = new T[numSamples * numFeatures];
            for (int i = 0; i < numSamples; i++)
            {
                int baseIdx = i * numFeatures;
                int posIdx = i * 3;
                pointData[baseIdx] = posSpan[posIdx];
                pointData[baseIdx + 1] = posSpan[posIdx + 1];
                pointData[baseIdx + 2] = posSpan[posIdx + 2];

                int normIdx = sampledFaceIndices[i] * 3;
                pointData[baseIdx + 3] = normSpan[normIdx];
                pointData[baseIdx + 4] = normSpan[normIdx + 1];
                pointData[baseIdx + 5] = normSpan[normIdx + 2];
            }

            return new PointCloudData<T>(new Tensor<T>(pointData, [numSamples, numFeatures]));
        }

        return new PointCloudData<T>(positionsTensor);
    }

    /// <summary>
    /// Computes mesh statistics (surface area, volume, bounding box).
    /// </summary>
    public static MeshStatistics<T> ComputeStatistics(TriangleMeshData<T> mesh)
    {
        var engine = AiDotNetEngine.Current;
        int numFaces = mesh.NumFaces;
        int numVertices = mesh.NumVertices;

        var boundsMin = (NumOps.MaxValue, NumOps.MaxValue, NumOps.MaxValue);
        var boundsMax = (NumOps.MinValue, NumOps.MinValue, NumOps.MinValue);
        if (numVertices > 0)
        {
            // Math.Min/Math.Max propagate NaN, so a column holding NaN reports NaN for both bounds.
            var (min, max) = GeometryEngineOps<T>.PropagatingColumnBounds(mesh.Vertices);
            boundsMin = (min[0], min[1], min[2]);
            boundsMax = (max[0], max[1], max[2]);
        }

        T surfaceArea = NumOps.Zero;
        T signedVolume = NumOps.Zero;
        if (numFaces > 0 && typeof(T) == typeof(Half))
        {
            // Half cross products, squares and triple products overflow above about 40 units; measure in float.
            var widened = MeshOperations<float>.ComputeStatistics(
                new TriangleMeshData<float>(mesh.Vertices.Cast<float>(), mesh.Faces, validateIndices: false));
            surfaceArea = NumOps.FromDouble(widened.SurfaceArea);
            signedVolume = NumOps.FromDouble(widened.Volume);
        }
        else if (numFaces > 0)
        {
            var crossProducts = GeometryEngineOps<T>.FaceCrossProducts(mesh.Vertices, mesh.Faces);
            var doubleAreas = engine.TensorSqrt(GeometryEngineOps<T>.RowSquaredNorms(crossProducts));
            // Halved by division: FromDouble(0.5) is zero for integral types.
            surfaceArea = NumOps.Divide(engine.TensorSum(doubleAreas), NumOps.FromDouble(2));

            // Divergence theorem: each face contributes p0 . (p1 x p2) / 6.
            var p0 = GeometryEngineOps<T>.FaceCorner(mesh.Vertices, mesh.Faces, 0);
            var p1 = GeometryEngineOps<T>.FaceCorner(mesh.Vertices, mesh.Faces, 1);
            var p2 = GeometryEngineOps<T>.FaceCorner(mesh.Vertices, mesh.Faces, 2);
            var tripleProducts = engine.TensorMultiply(p0, engine.TensorCross(p1, p2, 1));
            signedVolume = NumOps.Divide(engine.TensorSum(tripleProducts), NumOps.FromDouble(6.0));
        }

        return new MeshStatistics<T>(
            NumVertices: numVertices,
            NumFaces: numFaces,
            NumEdges: CountEdges(mesh),
            SurfaceArea: surfaceArea,
            Volume: NumOps.Abs(signedVolume),
            BoundingBoxMin: boundsMin,
            BoundingBoxMax: boundsMax);
    }

    private static double ComputeFaceArea(TriangleMeshData<T> mesh, int faceIdx)
    {
        int v0 = mesh.Faces[faceIdx, 0];
        int v1 = mesh.Faces[faceIdx, 1];
        int v2 = mesh.Faces[faceIdx, 2];

        double x0 = NumOps.ToDouble(mesh.Vertices[v0, 0]);
        double y0 = NumOps.ToDouble(mesh.Vertices[v0, 1]);
        double z0 = NumOps.ToDouble(mesh.Vertices[v0, 2]);

        double x1 = NumOps.ToDouble(mesh.Vertices[v1, 0]);
        double y1 = NumOps.ToDouble(mesh.Vertices[v1, 1]);
        double z1 = NumOps.ToDouble(mesh.Vertices[v1, 2]);

        double x2 = NumOps.ToDouble(mesh.Vertices[v2, 0]);
        double y2 = NumOps.ToDouble(mesh.Vertices[v2, 1]);
        double z2 = NumOps.ToDouble(mesh.Vertices[v2, 2]);

        double e1x = x1 - x0, e1y = y1 - y0, e1z = z1 - z0;
        double e2x = x2 - x0, e2y = y2 - y0, e2z = z2 - z0;

        double cx = e1y * e2z - e1z * e2y;
        double cy = e1z * e2x - e1x * e2z;
        double cz = e1x * e2y - e1y * e2x;

        return 0.5 * Math.Sqrt(cx * cx + cy * cy + cz * cz);
    }

    private static int CountEdges(TriangleMeshData<T> mesh)
    {
        var edges = new HashSet<(int, int)>();
        var faces = mesh.Faces.ToArray();

        for (int offset = 0; offset + 2 < faces.Length; offset += 3)
        {
            int v0 = faces[offset];
            int v1 = faces[offset + 1];
            int v2 = faces[offset + 2];

            edges.Add((Math.Min(v0, v1), Math.Max(v0, v1)));
            edges.Add((Math.Min(v1, v2), Math.Max(v1, v2)));
            edges.Add((Math.Min(v2, v0), Math.Max(v2, v0)));
        }

        return edges.Count;
    }

    private static void AddEdge(List<int>[] adjacency, int v1, int v2)
    {
        if (!adjacency[v1].Contains(v2))
        {
            adjacency[v1].Add(v2);
        }
        if (!adjacency[v2].Contains(v1))
        {
            adjacency[v2].Add(v1);
        }
    }
}
/// <summary>
/// Contains statistics about a triangle mesh.
/// </summary>
/// <typeparam name="T">The numeric type of the mesh coordinates.</typeparam>
public record MeshStatistics<T>(
    int NumVertices,
    int NumFaces,
    int NumEdges,
    T SurfaceArea,
    T Volume,
    (T X, T Y, T Z) BoundingBoxMin,
    (T X, T Y, T Z) BoundingBoxMax);
