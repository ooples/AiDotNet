using System;
using System.IO;
using System.Linq;
using AiDotNet.ComputerVision.Weights;
using Newtonsoft.Json.Linq;
using Xunit;

namespace AiDotNet.Tests.ComputerVision;

/// <summary>
/// WeightLoader on a checkpoint in torch.save's legacy (non-ZIP) format (tools/reference-data/legacy_torch_reference.py):
/// nested dictionaries flattened with dots, views sharing a storage (a transpose and a slice) read through their strides,
/// and float64 and float16 storages, as torch reads them.
/// </summary>
public class WeightLoaderLegacyTorchTests
{
    private static string Find(string fileName)
    {
        string path = Path.Combine(AppContext.BaseDirectory, "ComputerVision", "ReferenceData", fileName);
        for (var dir = new DirectoryInfo(AppContext.BaseDirectory); !File.Exists(path) && dir is not null; dir = dir.Parent)
            path = Path.Combine(dir.FullName, "tests", "AiDotNet.Tests", "ComputerVision", "ReferenceData", fileName);
        return path;
    }

    [Fact]
    public void LegacyCheckpoint_LoadsAsTorchReadsIt()
    {
        var expected = JObject.Parse(File.ReadAllText(Find("legacy_torch.json")));
        var weights = new WeightLoader().LoadWeights(Find("legacy_torch.pt"));
        Assert.Equal(expected.Properties().Select(p => p.Name).OrderBy(n => n, StringComparer.Ordinal), weights.Keys.OrderBy(n => n, StringComparer.Ordinal));
        foreach (var p in expected.Properties())
        {
            var tensor = weights[p.Name];
            Assert.Equal(p.Value["shape"]!.Select(v => (int)v), tensor.Shape.ToArray());
            var values = p.Value["values"]!.Select(v => (float)(double)v).ToArray();
            Assert.Equal(values, tensor.ToArray());
        }
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void AFileOfAnOldTorchOrPython_IsRead(bool python2)
    {
        // torchvision's vgg16-397923af.pth names torch._utils._rebuild_tensor, which has no requires_grad, and LPIPS's vgg.pth
        // is Python 2's OrderedDict([["weight", tensor]]). Both were refused.
        string path = Path.Combine(Path.GetTempPath(), Path.GetRandomFileName() + ".pth");
        try
        {
            using (var writer = new BinaryWriter(File.Create(path)))
            {
                void Pickle(string body)
                {
                    writer.Write(new byte[] { 0x80, 2 });
                    writer.Write(body.Select(c => (byte)c).ToArray());
                    writer.Write((byte)'.');
                }
                static string Text(string value) => "X" + (char)value.Length + "\0\0\0" + value;

                Pickle("K\u0001");
                Pickle("K\u0001");
                Pickle("}");
                // {"weight": _rebuild_tensor(storage "7" of four floats, offset 0, size (2, 2), stride (1, 2))}
                string tensor = "ctorch._utils\n_rebuild_tensor\n((" + Text("storage") + "ctorch\nFloatStorage\n"
                    + Text("7") + Text("cpu") + "K\u0004NtQK\0(K\u0002K\u0002t(K\u0001K\u0002ttR";
                Pickle(python2
                    ? "ccollections\nOrderedDict\n(](](" + Text("weight") + tensor + "eetR"
                    : "}" + Text("weight") + tensor + "s");
                Pickle("]" + Text("7") + "a");
                writer.Write(4L);
                foreach (float value in new[] { 1f, 2f, 3f, 4f }) writer.Write(value);
            }

            var weight = new WeightLoader().LoadWeights(path)["weight"];

            Assert.Equal(new[] { 2, 2 }, weight.Shape.ToArray());
            Assert.Equal(new[] { 1f, 3f, 2f, 4f }, weight.ToArray());
        }
        finally
        {
            File.Delete(path);
        }
    }
}
