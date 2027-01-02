using System;
using System.IO;
using System.Text;
using AiDotNet.LinearAlgebra;
using StbImageSharp;

namespace AiDotNet.Helpers;

/// <summary>
/// Helper class for loading and saving images as tensors.
/// </summary>
/// <remarks>
/// <para>
/// Reads BMP (uncompressed), PPM/PGM and RAW (with explicit dimensions) itself, and PNG, JPEG, GIF, TGA, PSD and
/// HDR through StbImageSharp on every target framework. TIFF and WebP are not supported.
/// </para>
/// <para>
/// <b>For Beginners:</b> This class converts image files into tensors for neural networks.
/// Images are loaded as [channels, height, width] or [batch, channels, height, width] tensors.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for tensor values.</typeparam>
public static class ImageHelper<T>
{
    /// <summary>
    /// Loads an image from a file path and returns it as a tensor.
    /// </summary>
    /// <param name="filePath">Path to the image file.</param>
    /// <param name="normalize">Whether to normalize pixel values to [0, 1] range.</param>
    /// <returns>Tensor with shape [1, channels, height, width].</returns>
    /// <exception cref="FileNotFoundException">If the file does not exist.</exception>
    /// <exception cref="NotSupportedException">If the image format is not supported.</exception>
    public static Tensor<T> LoadImage(string filePath, bool normalize = true)
    {
        if (!File.Exists(filePath))
        {
            throw new FileNotFoundException($"Image file not found: {filePath}", filePath);
        }

        var extension = Path.GetExtension(filePath).ToLowerInvariant();
        return extension switch
        {
            ".bmp" => LoadBmp(filePath, normalize),
            ".ppm" => LoadPpm(filePath, normalize),
            ".pgm" => LoadPgm(filePath, normalize),
            ".raw" => throw new NotSupportedException("RAW format requires explicit dimensions. Use LoadRaw method."),
            _ => LoadEncodedImage(filePath, normalize)
        };
    }

    /// <summary>
    /// Loads a BMP (Windows Bitmap) image file.
    /// </summary>
    /// <param name="filePath">Path to the BMP file.</param>
    /// <param name="normalize">Whether to normalize to [0, 1].</param>
    /// <returns>Tensor with shape [1, 3, height, width] for RGB images.</returns>
    public static Tensor<T> LoadBmp(string filePath, bool normalize = true)
    {
        using var stream = File.OpenRead(filePath);
        using var reader = new BinaryReader(stream);

        // BMP Header (14 bytes)
        var signature = reader.ReadUInt16();
        if (signature != 0x4D42) // "BM" in little-endian
        {
            throw new InvalidDataException("Invalid BMP file signature.");
        }

        reader.ReadUInt32(); // File size
        reader.ReadUInt32(); // Reserved
        var dataOffset = reader.ReadUInt32();

        // DIB Header
        var headerSize = reader.ReadUInt32();
        int width, height;
        ushort bitsPerPixel;
        uint compression = 0;

        if (headerSize >= 40) // BITMAPINFOHEADER or later
        {
            width = reader.ReadInt32();
            height = reader.ReadInt32();
            reader.ReadUInt16(); // Color planes
            bitsPerPixel = reader.ReadUInt16();
            compression = reader.ReadUInt32();
            // Skip rest of header
            stream.Seek(dataOffset, SeekOrigin.Begin);
        }
        else
        {
            throw new NotSupportedException($"Unsupported BMP header size: {headerSize}");
        }

        if (compression != 0)
        {
            throw new NotSupportedException("Compressed BMP files are not supported.");
        }

        // Handle bottom-up vs top-down
        bool bottomUp = height > 0;
        height = Math.Abs(height);

        int channels = bitsPerPixel / 8;
        if (channels < 3)
        {
            channels = 3; // Treat as RGB
        }

        // Row padding (rows must be multiple of 4 bytes)
        int rowSize = (width * (bitsPerPixel / 8) + 3) & ~3;

        var tensor = new Tensor<T>(new[] { 1, 3, height, width });
        int plane = height * width;
        var pixels = new double[3 * plane];
        var normFactor = normalize ? 255.0 : 1.0;

        var rowBuffer = new byte[rowSize];

        for (int y = 0; y < height; y++)
        {
            int actualY = bottomUp ? (height - 1 - y) : y;
            reader.Read(rowBuffer, 0, rowSize);

            for (int x = 0; x < width; x++)
            {
                int pixelOffset = x * (bitsPerPixel / 8);

                // BMP stores as BGR
                byte b = rowBuffer[pixelOffset];
                byte g = rowBuffer[pixelOffset + 1];
                byte r = rowBuffer[pixelOffset + 2];

                // Store as RGB in [C, H, W] format
                int pos = actualY * width + x;
                pixels[pos] = r / normFactor;
                pixels[plane + pos] = g / normFactor;
                pixels[2 * plane + pos] = b / normFactor;
            }
        }

        if (pixels.Length > 0)
        {
            ConversionsHelper.FromDoubles<T>(pixels, tensor.AsWritableSpan());
        }

        return tensor;
    }

    /// <summary>
    /// Loads a PPM (Portable Pixmap) image file.
    /// </summary>
    /// <param name="filePath">Path to the PPM file.</param>
    /// <param name="normalize">Whether to normalize to [0, 1].</param>
    /// <returns>Tensor with shape [1, 3, height, width].</returns>
    public static Tensor<T> LoadPpm(string filePath, bool normalize = true)
    {
        using var stream = File.OpenRead(filePath);
        using var reader = new BinaryReader(stream);

        // Read magic number
        var magic = ReadPnmToken(reader);
        bool isBinary = magic == "P6";
        if (magic != "P3" && magic != "P6")
        {
            throw new InvalidDataException($"Invalid PPM magic number: {magic}. Expected P3 or P6.");
        }

        // Read dimensions
        int width = int.Parse(ReadPnmToken(reader));
        int height = int.Parse(ReadPnmToken(reader));
        int maxVal = int.Parse(ReadPnmToken(reader));

        var tensor = new Tensor<T>(new[] { 1, 3, height, width });
        int plane = height * width;
        var pixels = new double[3 * plane];
        var normFactor = normalize ? (double)maxVal : 1.0;

        if (isBinary)
        {
            // Binary PPM
            var bytesPerChannel = maxVal > 255 ? 2 : 1;
            for (int y = 0; y < height; y++)
            {
                for (int x = 0; x < width; x++)
                {
                    double r, g, b;
                    if (bytesPerChannel == 1)
                    {
                        r = reader.ReadByte();
                        g = reader.ReadByte();
                        b = reader.ReadByte();
                    }
                    else
                    {
                        r = (reader.ReadByte() << 8) | reader.ReadByte();
                        g = (reader.ReadByte() << 8) | reader.ReadByte();
                        b = (reader.ReadByte() << 8) | reader.ReadByte();
                    }

                    int pos = y * width + x;
                    pixels[pos] = r / normFactor;
                    pixels[plane + pos] = g / normFactor;
                    pixels[2 * plane + pos] = b / normFactor;
                }
            }
        }
        else
        {
            // ASCII PPM
            for (int y = 0; y < height; y++)
            {
                for (int x = 0; x < width; x++)
                {
                    double r = int.Parse(ReadPnmToken(reader));
                    double g = int.Parse(ReadPnmToken(reader));
                    double b = int.Parse(ReadPnmToken(reader));

                    int pos = y * width + x;
                    pixels[pos] = r / normFactor;
                    pixels[plane + pos] = g / normFactor;
                    pixels[2 * plane + pos] = b / normFactor;
                }
            }
        }

        if (pixels.Length > 0)
        {
            ConversionsHelper.FromDoubles<T>(pixels, tensor.AsWritableSpan());
        }

        return tensor;
    }

    /// <summary>
    /// Loads a PGM (Portable Graymap) image file.
    /// </summary>
    /// <param name="filePath">Path to the PGM file.</param>
    /// <param name="normalize">Whether to normalize to [0, 1].</param>
    /// <returns>Tensor with shape [1, 1, height, width].</returns>
    public static Tensor<T> LoadPgm(string filePath, bool normalize = true)
    {
        using var stream = File.OpenRead(filePath);
        using var reader = new BinaryReader(stream);

        var magic = ReadPnmToken(reader);
        bool isBinary = magic == "P5";
        if (magic != "P2" && magic != "P5")
        {
            throw new InvalidDataException($"Invalid PGM magic number: {magic}. Expected P2 or P5.");
        }

        int width = int.Parse(ReadPnmToken(reader));
        int height = int.Parse(ReadPnmToken(reader));
        int maxVal = int.Parse(ReadPnmToken(reader));

        var tensor = new Tensor<T>(new[] { 1, 1, height, width });
        var pixels = new double[height * width];
        var normFactor = normalize ? (double)maxVal : 1.0;

        if (isBinary)
        {
            var bytesPerPixel = maxVal > 255 ? 2 : 1;
            for (int y = 0; y < height; y++)
            {
                for (int x = 0; x < width; x++)
                {
                    double val;
                    if (bytesPerPixel == 1)
                    {
                        val = reader.ReadByte();
                    }
                    else
                    {
                        val = (reader.ReadByte() << 8) | reader.ReadByte();
                    }
                    pixels[y * width + x] = val / normFactor;
                }
            }
        }
        else
        {
            for (int y = 0; y < height; y++)
            {
                for (int x = 0; x < width; x++)
                {
                    double val = int.Parse(ReadPnmToken(reader));
                    pixels[y * width + x] = val / normFactor;
                }
            }
        }

        if (pixels.Length > 0)
        {
            ConversionsHelper.FromDoubles<T>(pixels, tensor.AsWritableSpan());
        }

        return tensor;
    }

    /// <summary>
    /// Loads raw pixel data from a file.
    /// </summary>
    /// <param name="filePath">Path to the raw data file.</param>
    /// <param name="width">Image width.</param>
    /// <param name="height">Image height.</param>
    /// <param name="channels">Number of channels (1 for grayscale, 3 for RGB).</param>
    /// <param name="bytesPerChannel">Bytes per channel (1 for 8-bit, 2 for 16-bit).</param>
    /// <param name="normalize">Whether to normalize values.</param>
    /// <returns>Tensor with shape [1, channels, height, width].</returns>
    public static Tensor<T> LoadRaw(string filePath, int width, int height, int channels = 3,
        int bytesPerChannel = 1, bool normalize = true)
    {
        var data = File.ReadAllBytes(filePath);
        var expectedSize = width * height * channels * bytesPerChannel;
        if (data.Length < expectedSize)
        {
            throw new InvalidDataException($"Raw file too small. Expected {expectedSize} bytes, got {data.Length}.");
        }

        var tensor = new Tensor<T>(new[] { 1, channels, height, width });
        int plane = height * width;
        var pixels = new double[channels * plane];
        var maxVal = bytesPerChannel == 1 ? 255.0 : 65535.0;
        var normFactor = normalize ? maxVal : 1.0;

        int idx = 0;
        for (int y = 0; y < height; y++)
        {
            for (int x = 0; x < width; x++)
            {
                for (int c = 0; c < channels; c++)
                {
                    double val;
                    if (bytesPerChannel == 1)
                    {
                        val = data[idx++];
                    }
                    else
                    {
                        val = data[idx++] | (data[idx++] << 8);
                    }
                    pixels[c * plane + y * width + x] = val / normFactor;
                }
            }
        }

        if (pixels.Length > 0)
        {
            ConversionsHelper.FromDoubles<T>(pixels, tensor.AsWritableSpan());
        }

        return tensor;
    }

    /// <summary>
    /// Saves a tensor as a BMP image file.
    /// </summary>
    /// <param name="tensor">Tensor with shape [1, channels, height, width] or [channels, height, width].</param>
    /// <param name="filePath">Output file path.</param>
    /// <param name="denormalize">Whether to denormalize from [0, 1] to [0, 255].</param>
    public static void SaveBmp(Tensor<T> tensor, string filePath, bool denormalize = true)
    {
        var shape = tensor._shape;
        int channels, height, width;

        if (shape.Length == 4)
        {
            channels = shape[1];
            height = shape[2];
            width = shape[3];
        }
        else if (shape.Length == 3)
        {
            channels = shape[0];
            height = shape[1];
            width = shape[2];
        }
        else
        {
            throw new ArgumentException("Tensor must have 3 or 4 dimensions.");
        }

        var values = ConversionsHelper.ToDoubles<T>(tensor.AsSpan());
        int plane = height * width;
        var scale = denormalize ? 255.0 : 1.0;

        // BMP row padding
        int rowSize = (width * 3 + 3) & ~3;
        int dataSize = rowSize * height;
        int fileSize = 54 + dataSize;

        using var stream = File.Create(filePath);
        using var writer = new BinaryWriter(stream);

        // BMP Header
        writer.Write((ushort)0x4D42); // "BM"
        writer.Write(fileSize);
        writer.Write(0); // Reserved
        writer.Write(54); // Data offset

        // DIB Header (BITMAPINFOHEADER)
        writer.Write(40); // Header size
        writer.Write(width);
        writer.Write(-height); // Negative for top-down
        writer.Write((ushort)1); // Color planes
        writer.Write((ushort)24); // Bits per pixel
        writer.Write(0); // Compression
        writer.Write(dataSize);
        writer.Write(2835); // Horizontal resolution (72 DPI)
        writer.Write(2835); // Vertical resolution
        writer.Write(0); // Colors in palette
        writer.Write(0); // Important colors

        // Pixel data
        var rowBuffer = new byte[rowSize];
        for (int y = 0; y < height; y++)
        {
            for (int x = 0; x < width; x++)
            {
                int pos = y * width + x;
                double r, g, b;
                if (channels == 1)
                {
                    r = g = b = values[pos];
                }
                else
                {
                    r = values[pos];
                    g = values[plane + pos];
                    b = values[2 * plane + pos];
                }

                // BMP is BGR
                rowBuffer[x * 3 + 0] = (byte)MathPolyfill.Clamp(b * scale, 0, 255);
                rowBuffer[x * 3 + 1] = (byte)MathPolyfill.Clamp(g * scale, 0, 255);
                rowBuffer[x * 3 + 2] = (byte)MathPolyfill.Clamp(r * scale, 0, 255);
            }
            writer.Write(rowBuffer, 0, rowSize);
        }
    }

    /// <summary>
    /// Saves a tensor as a PPM image file.
    /// </summary>
    /// <param name="tensor">Tensor with shape [1, 3, height, width] or [3, height, width].</param>
    /// <param name="filePath">Output file path.</param>
    /// <param name="denormalize">Whether to denormalize from [0, 1] to [0, 255].</param>
    /// <param name="binary">Whether to save as binary (P6) or ASCII (P3).</param>
    public static void SavePpm(Tensor<T> tensor, string filePath, bool denormalize = true, bool binary = true)
    {
        var shape = tensor._shape;
        int height, width;

        if (shape.Length == 4)
        {
            height = shape[2];
            width = shape[3];
        }
        else if (shape.Length == 3)
        {
            height = shape[1];
            width = shape[2];
        }
        else
        {
            throw new ArgumentException("Tensor must have 3 or 4 dimensions.");
        }

        var values = ConversionsHelper.ToDoubles<T>(tensor.AsSpan());
        int plane = height * width;
        var scale = denormalize ? 255.0 : 1.0;

        using var stream = File.Create(filePath);
        using var writer = new StreamWriter(stream, Encoding.ASCII);

        writer.WriteLine(binary ? "P6" : "P3");
        writer.WriteLine($"{width} {height}");
        writer.WriteLine("255");
        writer.Flush();

        if (binary)
        {
            using var bw = new BinaryWriter(stream, Encoding.ASCII, leaveOpen: true);
            for (int y = 0; y < height; y++)
            {
                for (int x = 0; x < width; x++)
                {
                    int pos = y * width + x;
                    double r = values[pos];
                    double g = values[plane + pos];
                    double b = values[2 * plane + pos];

                    bw.Write((byte)MathPolyfill.Clamp(r * scale, 0, 255));
                    bw.Write((byte)MathPolyfill.Clamp(g * scale, 0, 255));
                    bw.Write((byte)MathPolyfill.Clamp(b * scale, 0, 255));
                }
            }
        }
        else
        {
            for (int y = 0; y < height; y++)
            {
                for (int x = 0; x < width; x++)
                {
                    int pos = y * width + x;
                    double r = values[pos];
                    double g = values[plane + pos];
                    double b = values[2 * plane + pos];

                    writer.Write($"{(int)MathPolyfill.Clamp(r * scale, 0, 255)} ");
                    writer.Write($"{(int)MathPolyfill.Clamp(g * scale, 0, 255)} ");
                    writer.Write($"{(int)MathPolyfill.Clamp(b * scale, 0, 255)} ");
                }
                writer.WriteLine();
            }
        }
    }

    /// <summary>
    /// Decodes PNG, JPEG, GIF (first frame), TGA, PSD or HDR with StbImageSharp (MIT; no license key, and it runs on
    /// .NET Framework too). It replaced SixLabors.ImageSharp, whose 3.x line has unpatched decoder advisories and
    /// whose patched 4.x line needs a commercial license key to build.
    /// </summary>
    /// <param name="filePath">Path to the image file.</param>
    /// <param name="normalize">Whether to normalize pixel values to [0, 1] range.</param>
    /// <returns>Tensor with shape [1, 3, height, width].</returns>
    /// <exception cref="NotSupportedException">The file is not in a format the decoder recognizes (TIFF, WebP, ...).</exception>
    /// <exception cref="InvalidDataException">The format is recognized but the content cannot be decoded.</exception>
    private static Tensor<T> LoadEncodedImage(string filePath, bool normalize)
    {
        // THE HEADER FIRST, from the file rather than from memory: an unrecognized file is rejected
        // before it is loaded whole, and a header declaring dimensions no managed array can hold is
        // rejected before the decoder allocates 4 bytes per pixel for it.
        ImageInfo? info;
        using (var header = new FileStream(filePath, FileMode.Open, FileAccess.Read, FileShare.Read))
        {
            info = ImageInfo.FromStream(header);
        }
        if (info is null)
        {
            throw new NotSupportedException(
                $"Unsupported or unrecognized image format for file: {filePath}. Supported: BMP, PPM, PGM, PNG, JPEG, "
                + "GIF, TGA, PSD and HDR.");
        }
        RequireDecodableSize(info.Value.Width, info.Value.Height, filePath);

        return DecodeEncoded(File.ReadAllBytes(filePath), normalize ? 255.0 : 1.0, $"file: {filePath}");
    }

    /// <summary>Decodes an image held in memory (PNG, JPEG, GIF, BMP, TGA, PSD or HDR) to RGB <c>[3, height, width]</c> with
    /// values from 0 to 1; transparency is dropped.</summary>
    /// <exception cref="NotSupportedException">The bytes are not in a format the decoder recognizes.</exception>
    /// <exception cref="InvalidDataException">The format is recognized but the content cannot be decoded.</exception>
    internal static Tensor<T> DecodeRgb(byte[] bytes)
    {
        if (bytes is null) throw new ArgumentNullException(nameof(bytes));
        ImageInfo? info;
        using (var header = new MemoryStream(bytes, writable: false)) info = ImageInfo.FromStream(header);
        if (info is null)
            throw new NotSupportedException("The bytes are not an image in a supported format (PNG, JPEG, GIF, BMP, TGA, PSD, HDR).");
        RequireDecodableSize(info.Value.Width, info.Value.Height, "the image's bytes");
        var batch = DecodeEncoded(bytes, 255.0, "bytes in memory");
        return batch.Reshape(new[] { 3, batch.Shape[2], batch.Shape[3] });
    }

    // The pixels [1, 3, height, width] of an encoded image, divided by the scale.
    private static Tensor<T> DecodeEncoded(byte[] bytes, double scale, string source)
    {
        ImageResult image;
        try
        {
            image = ImageResult.FromMemory(bytes, ColorComponents.RedGreenBlueAlpha);
        }
        catch (Exception ex) when (ex is not OutOfMemoryException)
        {
            // stb reports a decode failure as a plain Exception carrying its failure reason.
            throw new InvalidDataException($"Image file is corrupted or has invalid content: {source}", ex);
        }

        int width = image.Width;
        int height = image.Height;
        var data = image.Data;
        if (width <= 0 || height <= 0 || data is null || data.Length < 4L * width * height)
            throw new InvalidDataException($"Image file decoded to no pixel data: {source}");
        // Checked again on what was decoded: the loop below indexes with int arithmetic (3 * plane,
        // 4 * i + 2), which the bound keeps in range.
        RequireDecodableSize(width, height, source);

        int plane = height * width;
        var pixels = new double[3 * plane];
        for (int i = 0; i < plane; i++)
        {
            // RGBA rows, top to bottom; the alpha channel is dropped as before.
            pixels[i] = data[4 * i] / scale;
            pixels[plane + i] = data[4 * i + 1] / scale;
            pixels[2 * plane + i] = data[4 * i + 2] / scale;
        }

        return new Tensor<double>(pixels, new[] { 1, 3, height, width }).Cast<T>();
    }

    /// <summary>
    /// Rejects dimensions whose RGBA buffer could not be held in one managed array.
    /// </summary>
    /// <remarks>
    /// Four bytes per pixel is the larger of the two buffers involved (the decoder's RGBA output
    /// against the three-channel tensor), so this bound also keeps every <c>int</c> index the
    /// conversion computes in range.
    /// </remarks>
    /// <exception cref="InvalidDataException">The dimensions are non-positive or too large.</exception>
    private static void RequireDecodableSize(int width, int height, string filePath)
    {
        if (width <= 0 || height <= 0 || 4L * width * height > int.MaxValue)
        {
            throw new InvalidDataException(
                $"Image dimensions {width}x{height} are invalid or too large to decode: {filePath}");
        }
    }

    /// <summary>
    /// Reads a token from a PNM file (skipping comments and whitespace).
    /// </summary>
    private static string ReadPnmToken(BinaryReader reader)
    {
        var sb = new StringBuilder();
        bool inComment = false;

        while (true)
        {
            int b = reader.Read();
            if (b < 0) break;

            char c = (char)b;

            if (c == '#')
            {
                inComment = true;
                continue;
            }

            if (inComment)
            {
                if (c == '\n' || c == '\r')
                {
                    inComment = false;
                }
                continue;
            }

            if (char.IsWhiteSpace(c))
            {
                if (sb.Length > 0)
                {
                    break;
                }
                continue;
            }

            sb.Append(c);
        }

        return sb.ToString();
    }
}
