using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text;
using AiDotNet.ModelLoading;
using Xunit;

namespace AiDotNet.Tests.UnitTests.ModelLoading;

/// <summary>
/// The safetensors dtype loaders now widen to double (or go through the float span path) and convert to T in one
/// call. These write a small file with five dtypes and check every decoded value, for float and double.
/// </summary>
public class SafeTensorsLoaderDtypeEquivalenceTests
{
    [Fact]
    public void Load_Double_DecodesEveryDtype() => AssertLoad<double>();

    [Fact]
    public void Load_Float_DecodesEveryDtype() => AssertLoad<float>();

    private static void AssertLoad<T>()
    {
        var f64 = new[] { 1.5, -2.25, 3.0 };
        var f32 = new[] { 0.5f, -1.25f, 2.0f };
        var i16 = new short[] { -3, 7, 300 };
        var bf16 = new ushort[] { 0x3F80, 0xC000, 0x3F00 }; // 1.0, -2.0, 0.5
        var i8 = new sbyte[] { -5, 0, 9 };

        var data = new List<byte>();
        foreach (var v in f64) data.AddRange(BitConverter.GetBytes(v));
        foreach (var v in f32) data.AddRange(BitConverter.GetBytes(v));
        foreach (var v in i16) data.AddRange(BitConverter.GetBytes(v));
        foreach (var v in bf16) data.AddRange(BitConverter.GetBytes(v));
        foreach (var v in i8) data.Add(unchecked((byte)v));

        string header = "{"
            + "\"f64\":{\"dtype\":\"F64\",\"shape\":[3],\"data_offsets\":[0,24]},"
            + "\"f32\":{\"dtype\":\"F32\",\"shape\":[3],\"data_offsets\":[24,36]},"
            + "\"i16\":{\"dtype\":\"I16\",\"shape\":[3],\"data_offsets\":[36,42]},"
            + "\"bf16\":{\"dtype\":\"BF16\",\"shape\":[3],\"data_offsets\":[42,48]},"
            + "\"i8\":{\"dtype\":\"I8\",\"shape\":[3],\"data_offsets\":[48,51]}"
            + "}";
        while (header.Length % 8 != 0) header += " ";
        var headerBytes = System.Text.Encoding.UTF8.GetBytes(header);

        string path = Path.Combine(Path.GetTempPath(), "ew-safetensors-" + Guid.NewGuid().ToString("N") + ".safetensors");
        try
        {
            using (var stream = File.Create(path))
            {
                stream.Write(BitConverter.GetBytes((ulong)headerBytes.Length), 0, 8);
                stream.Write(headerBytes, 0, headerBytes.Length);
                var payload = data.ToArray();
                stream.Write(payload, 0, payload.Length);
            }

            var tensors = new SafeTensorsLoader<T>().Load(path);
            AssertValues(tensors["f64"].ToArray(), f64);
            AssertValues(tensors["f32"].ToArray(), f32.Select(v => (double)v).ToArray());
            AssertValues(tensors["i16"].ToArray(), i16.Select(v => (double)v).ToArray());
            AssertValues(tensors["bf16"].ToArray(), new[] { 1.0, -2.0, 0.5 });
            AssertValues(tensors["i8"].ToArray(), i8.Select(v => (double)v).ToArray());
        }
        finally
        {
            File.Delete(path);
        }
    }

    private static void AssertValues<T>(T[] actual, double[] expected)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
        {
            Assert.Equal(expected[i], Convert.ToDouble(actual[i]));
        }
    }
}
