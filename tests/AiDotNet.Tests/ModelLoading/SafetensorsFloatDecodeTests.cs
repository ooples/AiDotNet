using System;
using System.Collections.Generic;
using System.IO;
using System.Text;
using AiDotNet.Agentic.Models.Local;
using AiDotNet.ModelLoading.Pretrained;
using Xunit;

namespace AiDotNet.Tests.ModelLoading;

/// <summary>
/// The float decode path (bf16 widened by a shift, F32 copied, no per-element double) gives the double path's values
/// narrowed to float, bit for bit, for every dtype, for byte- and stream-backed files, and through the loader's
/// transposed and plain reads, including runs that start and end mid-row.
/// </summary>
public class SafetensorsFloatDecodeTests
{
    private static readonly string[] DTypes = { "BF16", "F16", "F32", "F64" };

    // Element bit patterns of a dtype: every class of value but NaN (whose payload a double round trip may change).
    private static byte[] Payload(string dtype, int count, int seed)
    {
        var rng = new Random(seed);
        int size = dtype switch { "F64" => 8, "F32" => 4, _ => 2 };
        var bytes = new byte[count * size];
        for (int i = 0; i < count; i++)
        {
            switch (dtype)
            {
                case "BF16":
                case "F16":
                {
                    ushort bits;
                    int exponentMask = dtype == "BF16" ? 0x7F80 : 0x7C00, mantissaMask = dtype == "BF16" ? 0x7F : 0x3FF;
                    do bits = (ushort)rng.Next(0, 65536);
                    while ((bits & exponentMask) == exponentMask && (bits & mantissaMask) != 0);
                    BitConverter.GetBytes(bits).CopyTo(bytes, i * 2);
                    break;
                }
                case "F32":
                    BitConverter.GetBytes((float)((rng.NextDouble() * 2 - 1) * Math.Pow(2, rng.Next(-140, 120)))).CopyTo(bytes, i * 4);
                    break;
                default:
                    BitConverter.GetBytes((rng.NextDouble() * 2 - 1) * Math.Pow(2, rng.Next(-160, 140))).CopyTo(bytes, i * 8);
                    break;
            }
        }
        // Specials at the start: +0, -0, +inf, -inf, and the smallest subnormal (non-F64 dtypes).
        if (dtype is "BF16" or "F16")
        {
            ushort inf = dtype == "BF16" ? (ushort)0x7F80 : (ushort)0x7C00;
            ushort[] specials = { 0x0000, 0x8000, inf, (ushort)(inf | 0x8000), 0x0001, 0x8001 };
            for (int i = 0; i < specials.Length && i < count; i++) BitConverter.GetBytes(specials[i]).CopyTo(bytes, i * 2);
        }
        return bytes;
    }

    private static byte[] File(string name, string dtype, int rows, int cols, byte[] payload)
    {
        string header = "{\"" + name + "\":{\"dtype\":\"" + dtype + "\",\"shape\":[" + rows + "," + cols
            + "],\"data_offsets\":[0," + payload.Length + "]}}";
        var json = Encoding.UTF8.GetBytes(header);
        var file = new byte[8 + json.Length + payload.Length];
        BitConverter.GetBytes((ulong)json.Length).CopyTo(file, 0);
        json.CopyTo(file, 8);
        payload.CopyTo(file, 8 + json.Length);
        return file;
    }

    private static IEnumerable<SafetensorsFile> Sources(byte[] file)
    {
        yield return SafetensorsReader.Read(file);
        yield return SafetensorsReader.Read(new MemoryStream(file));
    }

    private static double[] DoublePath(SafetensorsFile file, string name, int count)
    {
        var values = new double[count];
        file.Decode(name, (offset, chunk) => chunk.CopyTo(values.AsSpan(offset)));
        return values;
    }

    private static void AssertSameBits(float expected, float actual, string where)
    {
        int e = BitConverter.ToInt32(BitConverter.GetBytes(expected), 0), a = BitConverter.ToInt32(BitConverter.GetBytes(actual), 0);
        Assert.True(e == a, $"{where}: 0x{a:X8} ({actual}) vs the double path's 0x{e:X8} ({expected})");
    }

    [Theory]
    [InlineData("BF16")]
    [InlineData("F16")]
    [InlineData("F32")]
    [InlineData("F64")]
    public void Float_decode_equals_the_double_path_narrowed_bit_for_bit(string dtype)
    {
        // More than one 65,536-element run, ending mid-run.
        const int rows = 3, cols = 50_001;
        var file = File("w", dtype, rows, cols, Payload(dtype, rows * cols, 7));
        foreach (var source in Sources(file))
        {
            var expected = DoublePath(source, "w", rows * cols);
            var actual = new float[rows * cols];
            int runs = 0;
            source.DecodeFloat("w", (offset, chunk) => { chunk.CopyTo(actual.AsSpan(offset)); runs++; });
            Assert.True(runs > 1);
            for (int i = 0; i < actual.Length; i++) AssertSameBits((float)expected[i], actual[i], $"{dtype}[{i}]");
        }
    }

    [Fact]
    public void Bf16_widening_matches_the_scalar_shift_at_every_length()
    {
        var rng = new Random(3);
        for (int n = 0; n < 70; n++)
        {
            var bf16 = new ushort[n];
            for (int i = 0; i < n; i++) bf16[i] = (ushort)rng.Next(0, 65536);
            var widened = new float[n];
            SafetensorsFile.WidenBf16(bf16, widened);
            for (int i = 0; i < n; i++)
                Assert.Equal((uint)bf16[i] << 16, BitConverter.ToUInt32(BitConverter.GetBytes(widened[i]), 0));
        }
    }

    [Theory]
    [InlineData("BF16", 37, 4099)]   // runs start and end mid-row
    [InlineData("BF16", 2, 70_000)]  // a row longer than a run
    [InlineData("F16", 64, 1024)]    // runs of whole rows
    [InlineData("F32", 5, 33)]
    public void The_loaders_float_reads_equal_the_double_path(string dtype, int outDim, int inDim)
    {
        var file = File("w", dtype, outDim, inDim, Payload(dtype, outDim * inDim, 11));
        foreach (var source in Sources(file))
        {
            var expected = DoublePath(source, "w", outDim * inDim);

            var transposed = new float[outDim * inDim];
            LlamaModelBuilder<float>.DecodeTransposed(source, "w", outDim, inDim, transposed);
            for (int o = 0; o < outDim; o++)
                for (int i = 0; i < inDim; i++)
                    AssertSameBits((float)expected[o * inDim + i], transposed[i * outDim + o], $"transposed [{o},{i}]");

            var plain = LlamaModelBuilder<float>.ReadTensor(source, "w", outDim * inDim);
            for (int k = 0; k < plain.Length; k++) AssertSameBits((float)expected[k], plain[k], $"plain [{k}]");
        }
    }
}
