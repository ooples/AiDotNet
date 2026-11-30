using AiDotNet.ModelLoading;
using AiDotNet.ModelLoading.Pretrained;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNet.Tests.ModelLoading;

/// <summary>
/// Every catalog entry, loaded through <see cref="PretrainedSource.Safetensors"/>, reproduces the PyTorch float32
/// logits that <c>catalog/v1/verify_catalog.py</c> wrote for token IDs [1, 2, 3]. Local-only: point
/// <c>AIDOTNET_CATALOG_DIR</c> at the script's output directory; entries without a reference folder are skipped.
/// </summary>
public sealed class ModelHubCatalogParityTests(ITestOutputHelper output)
{
    private static readonly int[] Tokens = { 1, 2, 3 };

    public static IEnumerable<object[]> Entries()
        => ModelHub.Catalog.Parse(ModelHub.Catalog.LoadEmbeddedIndex()).Select(m => new object[] { m.ModelId });

    [SkippableTheory]
    [Trait("Category", "Fixture")]
    [MemberData(nameof(Entries))]
    public void CatalogEntry_ReproducesPyTorchFloat32Logits(string modelId)
    {
        string root = Environment.GetEnvironmentVariable("AIDOTNET_CATALOG_DIR") ?? string.Empty;
        string dir = Path.Combine(root, modelId.Replace("/", "__"));
        string refPath = Path.Combine(dir, "ref_logits.f32");
        Skip.IfNot(root.Length > 0 && File.Exists(refPath),
            $"No reference for {modelId} (run catalog/v1/verify_catalog.py and set AIDOTNET_CATALOG_DIR).");

        var model = PretrainedLoader<float>.Load(PretrainedSource.Safetensors(dir));
        var net = Assert.IsType<NeuralNetwork<float>>(model);
        var input = new Tensor<float>(new[] { 1, Tokens.Length });
        for (int p = 0; p < Tokens.Length; p++) input[0, p] = Tokens[p];
        float[] logits = net.Predict(input).ToArray();

        var bytes = File.ReadAllBytes(refPath);
        var reference = new float[bytes.Length / sizeof(float)];
        Buffer.BlockCopy(bytes, 0, reference, 0, bytes.Length);
        Assert.Equal(reference.Length, logits.Length);
        int vocab = reference.Length / Tokens.Length;

        double maxAbs = 0, maxRef = 0;
        for (int i = 0; i < reference.Length; i++)
        {
            Assert.True(!float.IsNaN(logits[i]) && !float.IsInfinity(logits[i]), $"{modelId}: logit {i} is {logits[i]}.");
            maxAbs = Math.Max(maxAbs, Math.Abs(logits[i] - reference[i]));
            maxRef = Math.Max(maxRef, Math.Abs(reference[i]));
        }

        for (int r = 0; r < Tokens.Length; r++)
        {
            int ours = 0, theirs = 0;
            for (int c = 1; c < vocab; c++)
            {
                if (logits[r * vocab + c] > logits[r * vocab + ours]) ours = c;
                if (reference[r * vocab + c] > reference[r * vocab + theirs]) theirs = c;
            }
            Assert.True(ours == theirs, $"{modelId}: position {r} picks token {ours}; PyTorch picks {theirs}.");
        }

        output.WriteLine($"{modelId}: {reference.Length:N0} logits, max |error| {maxAbs:G3} (max |logit| {maxRef:G3})");
        // Only float32 accumulation order differs between the two implementations: the 0.5B-1.1B entries land at
        // 1e-4..1.2e-3. A wrong norm epsilon (5e-2) or a misplaced projection bias (argmax flips) is far outside this.
        Assert.True(maxAbs <= 1e-3 + 2e-4 * maxRef, $"{modelId}: max absolute logit error {maxAbs:G4}.");
    }
}
