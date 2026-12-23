using System;
using System.Linq;
using AiDotNet.ActivationFunctions;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.NeuralNetworks;

/// <summary>
/// Golden tests for the MeshCNN layers against the reference implementation (github.com/ranahanocka/MeshCNN,
/// models/layers/mesh_conv.py and mesh_pool.py) run with torch 2.15 in float64.
/// </summary>
/// <remarks>
/// The mesh is a regular icosahedron (12 vertices, 20 faces, 30 edges) built with the reference
/// <c>mesh_prepare.build_gemm</c>; the adjacency below is its <c>gemm_edges</c>. Python used (abridged):
/// <code>
/// torch.set_default_dtype(torch.float64); m = Mesh.__new__(Mesh); build_gemm(m, faces, np.ones(20))
/// g = torch.Generator().manual_seed(7); x = torch.randn(1, 3, 30, generator=g)
/// conv = MeshConv(3, 2); conv.conv.weight.copy_(torch.randn(2, 3, 1, 5, generator=g) * 0.5)
/// conv.conv.bias.copy_(torch.tensor([0.1, -0.2])); y = conv(x, [m])
/// pooled = MeshPool(21)(x, [m2])                     # m2: a fresh copy of the same mesh
/// </code>
/// The layer's weight row is laid out block-major over [e, a+c, b+d, |a-c|, |b-d|], so
/// <c>W[o, k * C + c] = conv.weight[o, c, 0, k]</c>.
/// </remarks>
public class MeshCnnReferenceTests
{
    private const int Edges = 30;
    private const int Channels = 3;

    private static readonly int[] IcosahedronGemm =
    {
        1, 2, 8, 9,
        2, 0, 12, 13,
        0, 1, 3, 4,
        4, 2, 10, 11,
        2, 3, 5, 6,
        6, 4, 18, 19,
        4, 5, 7, 8,
        8, 6, 16, 17,
        6, 7, 9, 0,
        0, 8, 14, 15,
        11, 3, 13, 21,
        3, 10, 29, 18,
        13, 1, 15, 23,
        1, 12, 21, 10,
        15, 9, 17, 25,
        9, 14, 23, 12,
        17, 7, 19, 27,
        7, 16, 25, 14,
        19, 5, 11, 29,
        5, 18, 27, 16,
        21, 22, 28, 29,
        22, 20, 10, 13,
        20, 21, 23, 24,
        24, 22, 12, 15,
        22, 23, 25, 26,
        26, 24, 14, 17,
        24, 25, 27, 28,
        28, 26, 16, 19,
        26, 27, 29, 20,
        20, 28, 18, 11
    };

    // x[0].T: [30 edges, 3 channels]
    private static readonly double[] Features =
    {
        0.066267539664499428, -0.28387899021947915, -0.65411026215351764, 0.046991555243924087, 0.45257550210102954, -1.378913736646689,
        1.8365386300294015, -1.2691447748183204, -1.4245652245923288, 1.3676903985367781, 1.2846434528276631, -0.4275695310980957,
        1.1213586638784168, -0.55823648884443045, -0.32259764339944641, 1.859747196003376, -0.33669564107567568, 0.2546306881185898,
        0.60122900278052371, 0.11198907026783235, -0.25429147515013184, 0.73782957541014171, 0.15963283549858176, 1.0885145540738355,
        -0.80678154363679633, 0.57520810163944447, -0.53534897256171177, -0.79834750324662129, -0.56663040950519283, -0.81003850307609082,
        0.76777390484935959, 0.67382464723483604, -0.81807549205352759, 0.51735551678449709, -0.93717286533012845, -0.059705887495672107,
        1.9642472974584737, 0.72805904426892298, 1.3804712853915959, 0.44813898489805787, 0.044656711248645668, 1.1961309178087804,
        0.58036375697368647, 0.63963286653843376, -0.6159605275748441, -1.0492146121597965, 0.31721505759683177, 0.6285444885185657,
        0.12877206565947644, -1.5290464222497286, 0.36883700130823022, -0.29104147095938915, 0.73195779843008846, -0.18573838068401924,
        0.45801695358702993, 1.2349828412037434, -0.46025489477149051, 1.6932749764073567, 0.97600497702260391, 0.88606510458425747,
        1.457454937932726, 0.13433198209504749, -1.7053547238687297, 1.9322148600102931, -0.081646917712176539, -0.33563682103400655,
        -1.4418139927522924, 0.20859454649498049, 0.7617003868881761, 0.72776034787169763, -1.7196224128603383, 0.56430905793338537,
        -0.10001574724121115, 0.53894672481590178, -0.68888585584445827, -2.4292519067023499, -2.2193864255489442, 0.95275452346094269,
        -0.15213162349367035, -0.37321646696733984, -0.90207054099783823, -2.6909171061771864, -1.5441264247453323, -0.35408008452949064,
        1.7421050311620636, -0.16284188039102038, -0.020171269889189936, -0.52396102071238604, -0.96926899836149683, 2.1794688860578373
    };

    private static readonly double[] ConvWeights =
    {
        -0.47832711351772456, -0.25727149334246419, 0.23116113159460566, 0.28223421131370069, 0.8686928713656431, -0.35816691057284528,
        -0.66552396295401073, -0.33070639791614437, -0.15994182884300659, 0.67147899051380211, -0.8986111452119091, 0.6911028151881291,
        0.56918514415689037, -0.55060928523647434, -0.39102851954506002, -0.29413808035685085, -0.84779258671890789, -0.2941895958878189,
        0.46041239228288461, -0.46289877986554873, 0.87565246424431176, -0.45789558460939334, -0.048137817817715013, 0.36506733902500937,
        -0.27505919816420199, -0.63850783113660758, 0.032689871981130818, 0.27252478876340464, -0.87094050725347016, -0.47008085904519109
    };

    private static readonly double[] ConvBias = { 0.10000000000000001, -0.20000000000000001 };

    // conv(x, [m]).squeeze(-1)[0].T: [30, 2]
    private static readonly double[] ConvExpected =
    {
        3.54642609526362, -3.9592056637852728, -0.54654880268167172, -0.52670900345232263, -0.32739326191536972, -3.5826067364210106,
        -1.0338550459719194, -4.7006149062456677, -1.9022428898025641, -1.1994291482933255, -2.7830761224387746, -4.8994553747879426,
        0.18861663354135044, -0.23850768751674742, -1.915954396504814, -3.1327021933875292, -0.24806191680917961, -3.1313013279079724,
        1.3945259091564366, -0.82025239292122487, -4.4463176857832138, -2.435403421162281, -0.50417106107802612, -1.3301523125449253,
        -1.5985096780840511, -4.4258804095972053, 0.57208267132441837, -4.1767266748377585, 2.9646867628796998, -2.0530294693734095,
        -2.623681104527579, -2.2358978987033731, 6.0891258658424743, 0.7530547357561419, -4.3676066293936646, -3.7046387809055883,
        -1.0481166448580086, -1.5033246930537523, -2.1350385139201755, -6.3832928693765023, 0.6077832895017995, 1.7268926858832565,
        0.017695758808547124, -4.4557787216436484, 0.42306721588854024, -2.1340572755770464, 5.7233226377220268, 2.7069680930269682,
        -5.4410324700929209, -3.4990066193690352, 2.5141959997759447, -0.53241648606089453, 0.82962992697159965, -3.680097791140625,
        -0.85374204621817085, 0.3979634748672356, 1.8582530725602231, -0.60752544883563686, 3.2802391576313896, -3.820577649813703
    };

    // MeshPool(21)(x, [m])[0].T: [21, 3]
    private static readonly double[] PoolExpected =
    {
        0.64993257497927504, -0.36681608764558998, -1.1525297411308451, 1.3676903985367781, 1.2846434528276631, -0.4275695310980957,
        1.1941116208874387, -0.26098101988409123, -0.10741947681032948, -0.051724619189737933, -0.11439543087692193, -0.14031086260620079,
        0.76777390484935959, 0.67382464723483604, -0.81807549205352759, 0.51735551678449709, -0.93717286533012845, -0.059705887495672107,
        1.9642472974584737, 0.72805904426892298, 1.3804712853915959, 0.44813898489805787, 0.044656711248645668, 1.1961309178087804,
        -1.0492146121597965, 0.31721505759683177, 0.6285444885185657, 0.45801695358702993, 1.2349828412037434, -0.46025489477149051,
        1.6932749764073567, 0.97600497702260391, 0.88606510458425747, 1.457454937932726, 0.13433198209504749, -1.7053547238687297,
        1.9322148600102931, -0.081646917712176539, -0.33563682103400655, -1.4418139927522924, 0.20859454649498049, 0.7617003868881761,
        0.72776034787169763, -1.7196224128603383, 0.56430905793338537, -0.10001574724121115, 0.53894672481590178, -0.68888585584445827,
        -0.71330987356268416, -0.28259858686014067, 0.050351871734026443, -0.15213162349367035, -0.37321646696733984, -0.90207054099783823,
        -2.6909171061771864, -1.5441264247453323, -0.35408008452949064, 1.7421050311620636, -0.16284188039102038, -0.020171269889189936,
        -0.52396102071238604, -0.96926899836149683, 2.1794688860578373
    };

    // m.gemm_edges after MeshPool(21) and mesh.clean: [21, 4]
    private static readonly int[] PoolExpectedGemm =
    {
        1, 2, 6, 7,
        2, 0, 4, 5,
        0, 1, 9, 10,
        16, 8, 10, 18,
        5, 1, 7, 12,
        1, 4, 20, 9,
        7, 0, 8, 14,
        0, 6, 12, 4,
        3, 16, 14, 6,
        10, 2, 5, 20,
        2, 9, 18, 3,
        12, 13, 19, 20,
        13, 11, 4, 7,
        11, 12, 14, 15,
        15, 13, 6, 8,
        13, 14, 16, 17,
        17, 15, 8, 3,
        15, 16, 18, 19,
        19, 17, 3, 10,
        17, 18, 20, 11,
        11, 19, 9, 5
    };

    private static int[,] ToAdjacency(int[] flat, int rows)
    {
        var adjacency = new int[rows, 4];
        for (int i = 0; i < rows; i++)
        {
            for (int j = 0; j < 4; j++)
            {
                adjacency[i, j] = flat[i * 4 + j];
            }
        }

        return adjacency;
    }

    private static MeshEdgeConvLayer<double> CreateReferenceConv()
    {
        var conv = new MeshEdgeConvLayer<double>(Channels, 2, 4, (IActivationFunction<double>)new IdentityActivation<double>());
        conv.SetParameters(new Vector<double>(ConvWeights.Concat(ConvBias).ToArray()));
        return conv;
    }

    [Fact]
    public void MeshEdgeConv_MatchesReferenceMeshConv()
    {
        var conv = CreateReferenceConv();
        conv.SetEdgeAdjacency(ToAdjacency(IcosahedronGemm, Edges));

        var y = conv.Forward(new Tensor<double>((double[])Features.Clone(), new[] { Edges, Channels }));

        Assert.Equal(new[] { Edges, 2 }, y.Shape.ToArray());
        var actual = y.ToArray();
        for (int i = 0; i < ConvExpected.Length; i++)
        {
            Assert.Equal(ConvExpected[i], actual[i], 12);
        }
    }

    [Fact]
    public void MeshEdgeConv_IsInvariantToFaceOrderSwap()
    {
        // MeshCNN fixes the one-ring only up to (a, b, c, d) <-> (c, d, a, b); the convolution must not see it.
        var adjacency = ToAdjacency(IcosahedronGemm, Edges);
        var swapped = new int[Edges, 4];
        for (int e = 0; e < Edges; e++)
        {
            swapped[e, 0] = adjacency[e, 2];
            swapped[e, 1] = adjacency[e, 3];
            swapped[e, 2] = adjacency[e, 0];
            swapped[e, 3] = adjacency[e, 1];
        }

        var input = new Tensor<double>((double[])Features.Clone(), new[] { Edges, Channels });
        var conv = CreateReferenceConv();
        conv.SetEdgeAdjacency(adjacency);
        var y0 = conv.Forward(input).ToArray();
        conv.SetEdgeAdjacency(swapped);
        var y1 = conv.Forward(input).ToArray();

        for (int i = 0; i < y0.Length; i++)
        {
            Assert.Equal(y0[i], y1[i], 12);
        }
    }

    [Fact]
    public void MeshPool_MatchesReferenceEdgeCollapse()
    {
        var pool = new MeshPoolLayer<double>(Channels, 21);
        pool.SetEdgeAdjacency(ToAdjacency(IcosahedronGemm, Edges));

        var y = pool.Forward(new Tensor<double>((double[])Features.Clone(), new[] { Edges, Channels }));

        Assert.Equal(new[] { 21, Channels }, y.Shape.ToArray());
        var actual = y.ToArray();
        for (int i = 0; i < PoolExpected.Length; i++)
        {
            Assert.Equal(PoolExpected[i], actual[i], 12);
        }

        var adjacency = pool.UpdatedAdjacency;
        Assert.NotNull(adjacency);
        if (adjacency is null) return;
        for (int i = 0; i < 21; i++)
        {
            for (int j = 0; j < 4; j++)
            {
                Assert.Equal(PoolExpectedGemm[i * 4 + j], adjacency[i, j]);
            }
        }
    }

    [Fact]
    public void MeshCnn_LayersBeforeThePoolTrain()
    {
        var net = new MeshCNN<double>(new MeshCNNOptions
        {
            NumClasses = 3,
            InputFeatures = Channels,
            ConvChannels = new[] { 8, 8 },
            PoolTargets = new[] { 21 },
            FullyConnectedSizes = new[] { 8 },
            DropoutRate = 0,
            UseBatchNorm = false,
        });
        net.SetEdgeAdjacency(ToAdjacency(IcosahedronGemm, Edges));
        var x = new Tensor<double>((double[])Features.Clone(), new[] { Edges, Channels });
        var target = new Tensor<double>(new[] { 0.0, 1.0, 0.0 }, new[] { 3 });

        var firstConvBefore = net.Layers[0].GetParameters().ToArray();
        for (int i = 0; i < 20; i++)
        {
            net.Train(x, target);
        }

        var firstConvAfter = net.Layers[0].GetParameters().ToArray();
        double maxChange = firstConvBefore.Zip(firstConvAfter, (a, b) => Math.Abs(a - b)).Max();
        Assert.True(maxChange > 1e-6, $"The convolution before the MeshPool did not train (max change {maxChange}).");
    }

    /// <summary>
    /// MeshCNN's build_gemm for consistently oriented faces: edges are numbered by first appearance, and for edge
    /// (v_i, v_i+1) of a face the next two face edges in cyclic order fill the first free neighbor pair.
    /// </summary>
    private static int[,] BuildGemm(int[][] faces, out System.Collections.Generic.Dictionary<(int, int), int> edgeIds)
    {
        edgeIds = new System.Collections.Generic.Dictionary<(int, int), int>();
        var faceEdges = new int[faces.Length][];
        for (int f = 0; f < faces.Length; f++)
        {
            faceEdges[f] = new int[3];
            for (int i = 0; i < 3; i++)
            {
                int a = faces[f][i], b = faces[f][(i + 1) % 3];
                var key = (Math.Min(a, b), Math.Max(a, b));
                if (!edgeIds.TryGetValue(key, out int id))
                {
                    id = edgeIds.Count;
                    edgeIds[key] = id;
                }

                faceEdges[f][i] = id;
            }
        }

        var gemm = new int[edgeIds.Count, 4];
        var used = new int[edgeIds.Count];
        for (int e = 0; e < edgeIds.Count; e++)
            for (int j = 0; j < 4; j++) gemm[e, j] = -1;
        foreach (var edges in faceEdges)
        {
            for (int i = 0; i < 3; i++)
            {
                int e = edges[i];
                gemm[e, used[e]] = edges[(i + 1) % 3];
                gemm[e, used[e] + 1] = edges[(i + 2) % 3];
                used[e] += 2;
            }
        }

        return gemm;
    }

    [Fact]
    public void MeshPool_RemovedTripletVertexIsNotACommonNeighbor()
    {
        // Octahedron (equator 0..3, poles 4 and 5) with face (0, 1, 4) split at vertex 6. Collapsing (0, 1) first
        // removes the valence-3 triplet (0,6), (1,6), (4,6); vertex 6 is then detached and the live common
        // neighbors of 0 and 1 are 4 and 5, so (0, 1) collapses and the mesh reaches 9 edges, still closed.
        // The stale incidence lists counted 6 as a third common neighbor and skipped the collapse.
        int[][] faces =
        {
            new[] { 0, 1, 6 }, new[] { 1, 4, 6 }, new[] { 4, 0, 6 },
            new[] { 1, 2, 4 }, new[] { 2, 3, 4 }, new[] { 3, 0, 4 },
            new[] { 1, 0, 5 }, new[] { 2, 1, 5 }, new[] { 3, 2, 5 }, new[] { 0, 3, 5 },
        };
        var gemm = BuildGemm(faces, out var edgeIds);
        int edges = edgeIds.Count;
        Assert.Equal(15, edges);
        int target = edgeIds[(0, 1)];
        var features = new double[edges];
        for (int e = 0; e < edges; e++) features[e] = e == target ? 0.1 : 1.0 + e;

        var pool = new MeshPoolLayer<double>(1, 9);
        pool.SetEdgeAdjacency(gemm);
        var y = pool.Forward(new Tensor<double>(features, new[] { edges, 1 }));

        Assert.Equal(new[] { 9, 1 }, y.Shape.ToArray());
        Assert.DoesNotContain(target, pool.RemainingEdgeIndices!);
        var adjacency = pool.UpdatedAdjacency!;
        for (int r = 0; r < 9; r++)
            for (int j = 0; j < 4; j++)
                Assert.True(adjacency[r, j] >= 0, $"row {r} lost a face: the collapse fell back to absorption.");
    }

    [Fact]
    public void MeshPool_EdgeWithNoSurvivingNeighbor_IsNotSilentlyDropped()
    {
        // One boundary triangle, target 1. Edge 0 merges into edge 1 and their face is deleted, leaving edges 1 and
        // 2 with no neighbor. Removing either anyway returned [3], discarding edges 0 and 1; the topology cannot
        // reach one edge, so the layer must say so.
        var adjacency = new int[,] { { 1, 2, -1, -1 }, { 2, 0, -1, -1 }, { 0, 1, -1, -1 } };
        var pool = new MeshPoolLayer<double>(1, 1);
        pool.SetEdgeAdjacency(adjacency);

        Assert.Throws<InvalidOperationException>(
            () => pool.Forward(new Tensor<double>(new[] { 1.0, 2.0, 3.0 }, new[] { 3, 1 })));
    }

    private static MeshCNN<double> CreateSmallNetwork(string kind)
    {
        var network = new MeshCNN<double>(new MeshCNNOptions
        {
            NumClasses = 2,
            InputFeatures = 2,
            ConvChannels = new[] { 2 },
            PoolTargets = kind == "pooled" ? new[] { 27 } : Array.Empty<int>(),
            FullyConnectedSizes = new[] { 2 },
            DropoutRate = 0,
            UseBatchNorm = false,
        });
        network.SetEdgeAdjacency(ToAdjacency(IcosahedronGemm, Edges));
        return network;
    }

    private static void AssertRefusedUntouched(MeshCNN<double> network, byte[] file)
    {
        var x = new Tensor<double>(Features.Take(2 * Edges).ToArray(), new[] { Edges, 2 });
        var prediction = network.Predict(x).ToArray();
        var parameters = network.GetParameters().ToArray();
        int layers = network.Layers.Count;

        var error = Assert.Throws<System.IO.InvalidDataException>(() => network.Deserialize(file));

        Assert.Contains("saved by AiDotNet 0.237.1 or earlier", error.Message);
        Assert.Contains("train the model again", error.Message);
        Assert.Equal(layers, network.Layers.Count);
        Assert.Equal(parameters, network.GetParameters().ToArray());
        Assert.Equal(prediction, network.Predict(x).ToArray());
    }

    // The files were saved by the released package 0.236.1 with the settings of CreateSmallNetwork.
    [Theory]
    [InlineData("plain")]
    [InlineData("pooled")]
    public void MeshCnn_RefusesFilesOf0_236_1(string kind)
    {
        string file = MeshCnnReferenceFiles.Read("meshcnn_saved_by_0_236_1.json", kind);
        AssertRefusedUntouched(CreateSmallNetwork(kind), Convert.FromBase64String(file));
    }

    [Fact]
    public void MeshCnn_RefusesFilesWithoutItsLayoutVersionAndLoadsItsOwn()
    {
        var saved = CreateSmallNetwork("plain");
        var x = new Tensor<double>(Features.Take(2 * Edges).ToArray(), new[] { Edges, 2 });
        var expected = saved.Predict(x).ToArray();
        var current = saved.Serialize();
        // The name under which files have carried the version since the features changed; renaming it would refuse them.
        Assert.Contains("MeshCNN._edgeConvFeatureBasis", System.Text.Encoding.ASCII.GetString(current));

        // A file ends with the block of declared state, the length of the block and a magic number.
        int block = BitConverter.ToInt32(current, current.Length - 8);
        var withoutBlock = current.Take(current.Length - 8 - block).ToArray();
        var emptyBlock = withoutBlock.Concat(BitConverter.GetBytes(0)).Concat(BitConverter.GetBytes(4))
            .Concat(current.Skip(current.Length - 4)).ToArray();
        var network = CreateSmallNetwork("plain");
        AssertRefusedUntouched(network, withoutBlock);
        AssertRefusedUntouched(network, emptyBlock);

        network.Deserialize(current);
        Assert.Equal(expected, network.Predict(x).ToArray());
    }

    [Fact]
    public void MeshEdgeConv_RejectsCheckpointsOfTheLegacyFeatureBasis()
    {
        var conv = CreateReferenceConv();
        conv.SetEdgeAdjacency(ToAdjacency(IcosahedronGemm, Edges));
        conv.Forward(new Tensor<double>((double[])Features.Clone(), new[] { Edges, Channels }));

        byte[] payload;
        using (var stream = new System.IO.MemoryStream())
        {
            using (var writer = new System.IO.BinaryWriter(stream, System.Text.Encoding.UTF8, leaveOpen: true))
                conv.Serialize(writer);
            payload = stream.ToArray();
        }

        // The current payload round-trips.
        var restored = CreateReferenceConv();
        using (var reader = new System.IO.BinaryReader(new System.IO.MemoryStream(payload)))
            restored.Deserialize(reader);
        Assert.Equal(conv.GetParameters().ToArray(), restored.GetParameters().ToArray());

        // A legacy payload is the bare layer payload without the feature-basis header: same shapes, raw-neighbor
        // weights. It must be rejected rather than run on the symmetric features.
        var legacy = payload.Skip(8).ToArray();
        using (var reader = new System.IO.BinaryReader(new System.IO.MemoryStream(legacy)))
            Assert.Throws<System.IO.InvalidDataException>(() => CreateReferenceConv().Deserialize(reader));
    }
}

/// <summary>Reads files under NeuralNetworks/ReferenceData.</summary>
internal static class MeshCnnReferenceFiles
{
    internal static string Read(string file, string name)
    {
        string relative = System.IO.Path.Combine("NeuralNetworks", "ReferenceData", file);
        for (var folder = new System.IO.DirectoryInfo(AppContext.BaseDirectory); folder is not null; folder = folder.Parent)
        {
            foreach (string path in new[]
            {
                System.IO.Path.Combine(folder.FullName, relative),
                System.IO.Path.Combine(folder.FullName, "tests", "AiDotNet.Tests", relative),
            })
            {
                if (!System.IO.File.Exists(path)) continue;
                using var document = System.Text.Json.JsonDocument.Parse(System.IO.File.ReadAllText(path));
                return document.RootElement.GetProperty(name).GetString() ?? throw new System.IO.InvalidDataException(name);
            }
        }

        throw new System.IO.FileNotFoundException(relative);
    }
}
