using System;
using System.IO;
using System.Text;
using System.Threading.Tasks;
using AiDotNet.Data.Vision;
using AiDotNet.Data.Vision.Benchmarks;
using Xunit;

namespace AiDotNetTests.IntegrationTests.Data.Vision;

/// <summary>
/// Integration tests for <see cref="ImageFolderDataset{T}"/> layout and loading behavior.
/// </summary>
public class ImageFolderDatasetTests
{
    private static string CreateTempImageFolder(int width, int height)
    {
        string root = Path.Combine(Path.GetTempPath(), "aidotnet-imgfolder-" + Guid.NewGuid().ToString("N"));
        string cats = Path.Combine(root, "cats");
        string dogs = Path.Combine(root, "dogs");
        Directory.CreateDirectory(cats);
        Directory.CreateDirectory(dogs);

        // Write P6 binary PPM files (supported on every target framework) with distinct R/G/B values per pixel
        // so an accidental NCHW <-> NHWC transpose is immediately caught.
        WritePpm(Path.Combine(cats, "c0.ppm"), width, height, (x, y) => ((byte)(10 + x * 20), (byte)(100 + y * 20), (byte)220));
        WritePpm(Path.Combine(cats, "c1.ppm"), width, height, (x, y) => ((byte)(30 + x * 10), (byte)(120 + y * 10), (byte)200));
        WritePpm(Path.Combine(dogs, "d0.ppm"), width, height, (x, y) => ((byte)(200 + x * 5), (byte)(40 + y * 10), (byte)15));
        WritePpm(Path.Combine(dogs, "d1.ppm"), width, height, (x, y) => ((byte)(180 + x * 5), (byte)(60 + y * 10), (byte)35));
        return root;
    }

    private static void WritePpm(string path, int width, int height, Func<int, int, (byte R, byte G, byte B)> pixel)
    {
        using var fs = File.Create(path);
        byte[] header = Encoding.ASCII.GetBytes($"P6\n{width} {height}\n255\n");
        fs.Write(header, 0, header.Length);
        for (int y = 0; y < height; y++)
        {
            for (int x = 0; x < width; x++)
            {
                var (r, g, b) = pixel(x, y);
                fs.WriteByte(r);
                fs.WriteByte(g);
                fs.WriteByte(b);
            }
        }
    }

    [Fact]
    public void Options_LayoutDefaultsToNchw()
    {
        var options = new ImageFolderDatasetOptions();
        Assert.Equal(ImageTensorLayout.NCHW, options.Layout);
    }

    [Fact]
    public void Constructor_InvalidLayout_ThrowsArgumentOutOfRange()
    {
        var options = new ImageFolderDatasetOptions
        {
            RootDirectory = Path.GetTempPath(),
            Layout = (ImageTensorLayout)999
        };
        Assert.Throws<ArgumentOutOfRangeException>(() => new ImageFolderDataset<float>(options));
    }

    [Fact(Timeout = 60000)]
    public async Task LoadAsync_DefaultNchw_ProducesChannelFirstShapeAndValues()
    {
        const int width = 4;
        const int height = 3;
        string root = CreateTempImageFolder(width, height);
        try
        {
            var dataset = new ImageFolderDataset<float>(new ImageFolderDatasetOptions
            {
                RootDirectory = root,
                ImageWidth = width,
                ImageHeight = height,
                Channels = 3,
                NormalizePixels = false
            });

            await dataset.LoadAsync();

            Assert.Equal(4, dataset.TotalCount);
            Assert.Equal(2, dataset.NumClasses);
            Assert.Equal(new[] { 4, 3, height, width }, dataset.Features.Shape.ToArray());

            // Verify sample 0 (c0.ppm) has exact channel-first ordering [0, c, y, x].
            for (int y = 0; y < height; y++)
            {
                for (int x = 0; x < width; x++)
                {
                    Assert.InRange(dataset.Features[0, 0, y, x], 10 + x * 20 - 0.5f, 10 + x * 20 + 0.5f);
                    Assert.InRange(dataset.Features[0, 1, y, x], 100 + y * 20 - 0.5f, 100 + y * 20 + 0.5f);
                    Assert.InRange(dataset.Features[0, 2, y, x], 219.5f, 220.5f);
                }
            }

            // Verify Split preserves NCHW shape.
            var (train, val, test) = dataset.Split(trainRatio: 0.5, validationRatio: 0.25, seed: 42);
            await train.LoadAsync();
            await val.LoadAsync();
            await test.LoadAsync();
            Assert.Equal(new[] { 2, 3, height, width }, train.Features.Shape.ToArray());
            Assert.Equal(new[] { 1, 3, height, width }, val.Features.Shape.ToArray());
            Assert.Equal(new[] { 1, 3, height, width }, test.Features.Shape.ToArray());
        }
        finally
        {
            if (Directory.Exists(root))
            {
                Directory.Delete(root, recursive: true);
            }
        }
    }

    [Fact(Timeout = 60000)]
    public async Task LoadAsync_Nhwc_ProducesChannelLastShapeAndMatchesNchwPixels()
    {
        const int width = 4;
        const int height = 3;
        string root = CreateTempImageFolder(width, height);
        try
        {
            var nchwDataset = new ImageFolderDataset<float>(new ImageFolderDatasetOptions
            {
                RootDirectory = root,
                ImageWidth = width,
                ImageHeight = height,
                Channels = 3,
                NormalizePixels = true,
                Layout = ImageTensorLayout.NCHW
            });
            var nhwcDataset = new ImageFolderDataset<float>(new ImageFolderDatasetOptions
            {
                RootDirectory = root,
                ImageWidth = width,
                ImageHeight = height,
                Channels = 3,
                NormalizePixels = true,
                Layout = ImageTensorLayout.NHWC
            });

            await nchwDataset.LoadAsync();
            await nhwcDataset.LoadAsync();

            Assert.Equal(new[] { 4, 3, height, width }, nchwDataset.Features.Shape.ToArray());
            Assert.Equal(new[] { 4, height, width, 3 }, nhwcDataset.Features.Shape.ToArray());

            for (int n = 0; n < 4; n++)
            {
                for (int y = 0; y < height; y++)
                {
                    for (int x = 0; x < width; x++)
                    {
                        for (int c = 0; c < 3; c++)
                        {
                            Assert.Equal(
                                nchwDataset.Features[n, c, y, x],
                                nhwcDataset.Features[n, y, x, c],
                                precision: 5);
                        }
                    }
                }
            }

            // Verify Split preserves NHWC shape.
            var (train, _, _) = nhwcDataset.Split(trainRatio: 0.5, validationRatio: 0.25, seed: 42);
            await train.LoadAsync();
            Assert.Equal(new[] { 2, height, width, 3 }, train.Features.Shape.ToArray());
        }
        finally
        {
            if (Directory.Exists(root))
            {
                Directory.Delete(root, recursive: true);
            }
        }
    }
}
