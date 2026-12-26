using System;
using System.IO;
using System.Threading.Tasks;
using AiDotNet.Data.Vision;
using AiDotNet.Data.Vision.Benchmarks;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Data;

/// <summary>
/// A folder of pictures loads channel-first by default, the order the convolutional networks expect,
/// and channel-last when <see cref="ImageFolderDatasetOptions.Layout"/> asks for it.
/// </summary>
public class ImageFolderLayoutTests
{
    // 2x2 RGB image, pixel (y, x) -> (R, G, B).
    private static readonly byte[,,] Pixels =
    {
        { { 0, 10, 20 }, { 100, 110, 120 } },
        { { 200, 210, 220 }, { 50, 60, 70 } },
    };

    private static string WriteFolder()
    {
        string root = Path.Combine(Path.GetTempPath(), "imgfolder-" + Guid.NewGuid().ToString("N"));
        string classDir = Path.Combine(root, "only");
        Directory.CreateDirectory(classDir);
        using (var stream = File.Create(Path.Combine(classDir, "a.ppm")))
        {
            byte[] header = System.Text.Encoding.ASCII.GetBytes("P6\n2 2\n255\n");
            stream.Write(header, 0, header.Length);
            for (int y = 0; y < 2; y++)
                for (int x = 0; x < 2; x++)
                    for (int c = 0; c < 3; c++)
                        stream.WriteByte(Pixels[y, x, c]);
        }

        return root;
    }

    private static async Task<AiDotNet.Tensors.LinearAlgebra.Tensor<double>> LoadAsync(string root, ImageTensorLayout? layout)
    {
        var options = new ImageFolderDatasetOptions { RootDirectory = root, ImageWidth = 2, ImageHeight = 2, Channels = 3 };
        if (layout is ImageTensorLayout chosen) options.Layout = chosen;
        var dataset = new ImageFolderDataset<double>(options);
        await dataset.LoadAsync();
        return dataset.Features;
    }

    private static void AssertShape(AiDotNet.Tensors.LinearAlgebra.Tensor<double> tensor, params int[] expected)
    {
        Assert.Equal(expected.Length, tensor.Shape.Length);
        for (int i = 0; i < expected.Length; i++) Assert.Equal(expected[i], tensor.Shape[i]);
    }

    [Fact(Timeout = 60000)]
    public async Task ByDefault_PicturesAreChannelFirst()
    {
        string root = WriteFolder();
        try
        {
            var features = await LoadAsync(root, null);

            AssertShape(features, 1, 3, 2, 2);
            for (int c = 0; c < 3; c++)
                for (int y = 0; y < 2; y++)
                    for (int x = 0; x < 2; x++)
                        Assert.Equal(Pixels[y, x, c] / 255.0, features[0, c, y, x], 9);
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
    }

    [Fact(Timeout = 60000)]
    public async Task AnUnknownLayout_IsRefused()
    {
        string root = WriteFolder();
        try
        {
            var error = await Assert.ThrowsAsync<ArgumentOutOfRangeException>(() => LoadAsync(root, (ImageTensorLayout)7));
            Assert.Equal("Layout", error.ParamName);
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
    }

    [Fact(Timeout = 60000)]
    public async Task Nhwc_KeepsPicturesChannelLast()
    {
        string root = WriteFolder();
        try
        {
            var features = await LoadAsync(root, ImageTensorLayout.NHWC);

            AssertShape(features, 1, 2, 2, 3);
            for (int y = 0; y < 2; y++)
                for (int x = 0; x < 2; x++)
                    for (int c = 0; c < 3; c++)
                        Assert.Equal(Pixels[y, x, c] / 255.0, features[0, y, x, c], 9);
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
    }
}
