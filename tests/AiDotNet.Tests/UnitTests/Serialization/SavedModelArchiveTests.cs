using System;
using System.Collections.Generic;
using System.IO;
using System.IO.Compression;
using System.Linq;
using AiDotNet.Serialization;
using Newtonsoft.Json.Linq;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Serialization;

/// <summary>The zip layout of a model saved in parts, and the files it refuses.</summary>
public class SavedModelArchiveTests
{
    private static readonly byte[] First = Enumerable.Range(0, 200_000).Select(i => (byte)(i * 7)).ToArray();

    private static SavedModelPart Part(string name, SavedModelPartKind kind = SavedModelPartKind.BuiltIn) =>
        new() { Name = name, Kind = kind, Type = "Some.Class", Settings = "{\"width\":4}" };

    private static MemoryStream Saved()
    {
        var file = new MemoryStream();
        using (var writer = new SavedModelWriter(file))
        {
            writer.Add(Part("vae"), stream => stream.Write(First, 0, First.Length));
            writer.Add(Part("empty", SavedModelPartKind.Own), _ => { });
            var outside = Part("textEncoder", SavedModelPartKind.Reference);
            outside.Length = 5;
            outside.Sha256 = new string('a', 64);
            writer.AddReference(outside);
            writer.Complete();
        }
        file.Position = 0;
        return file;
    }

    // Writes the entries of a saved file again, after changing them.
    private static MemoryStream Changed(Action<List<(string Name, byte[] Bytes)>> change, CompressionLevel level = CompressionLevel.NoCompression)
    {
        var entries = new List<(string Name, byte[] Bytes)>();
        using (var zip = new ZipArchive(Saved()))
            foreach (var entry in zip.Entries)
            {
                using var stream = entry.Open();
                using var bytes = new MemoryStream();
                stream.CopyTo(bytes);
                entries.Add((entry.FullName, bytes.ToArray()));
            }
        change(entries);
        var file = new MemoryStream();
        using (var zip = new ZipArchive(file, ZipArchiveMode.Create, leaveOpen: true))
            foreach (var (name, bytes) in entries)
            {
                using var stream = zip.CreateEntry(name, level).Open();
                stream.Write(bytes, 0, bytes.Length);
            }
        file.Position = 0;
        return file;
    }

    private static MemoryStream WithManifest(Action<JObject> change) => Changed(entries =>
    {
        int at = entries.FindIndex(entry => entry.Name == "manifest.json");
        var manifest = JObject.Parse(System.Text.Encoding.UTF8.GetString(entries[at].Bytes));
        change(manifest);
        entries[at] = ("manifest.json", System.Text.Encoding.UTF8.GetBytes(manifest.ToString()));
    });

    private static JObject At(JObject manifest, int part) =>
        manifest["parts"] is JArray parts && parts[part] is JObject found ? found : throw new InvalidOperationException("no such part");

    private static void Refused(Stream file, string message)
    {
        using (file)
            Assert.Contains(message, Assert.Throws<InvalidDataException>(() => new SavedModelReader(file)).Message);
    }

    private static byte[] Content(SavedModelReader reader, string name)
    {
        var bytes = new MemoryStream();
        reader.Read(reader.Find(name) ?? throw new InvalidOperationException(name), stream => stream.CopyTo(bytes));
        return bytes.ToArray();
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void Parts_ComeBackAsSaved(bool seekable)
    {
        using var file = Saved();
        Assert.True(SavedModelArchive.IsArchive(file.ToArray()));
        using var reader = new SavedModelReader(seekable ? file : new OneWay(file));
        Assert.Equal(new[] { "vae", "empty", "textEncoder" }, reader.Parts.Select(part => part.Name));
        Assert.Equal(First, Content(reader, "vae"));
        Assert.Empty(Content(reader, "empty"));
        var outside = reader.Find("textEncoder") ?? throw new InvalidOperationException();
        Assert.Equal((SavedModelPartKind.Reference, 5L, "Some.Class", "{\"width\":4}"), (outside.Kind, outside.Length, outside.Type, outside.Settings));
        Assert.Throws<InvalidOperationException>(() => reader.Read(outside, _ => { }));
        Assert.Null(reader.Find("other"));
    }

    [Fact]
    public void APartReadOnlyPartly_IsStillChecked()
    {
        using var file = Changed(entries => entries[0].Bytes[First.Length - 1] ^= 1);
        using var reader = new SavedModelReader(file);
        var part = reader.Find("vae") ?? throw new InvalidOperationException();
        Assert.Contains("damaged", Assert.Throws<InvalidDataException>(() => reader.Read(part, stream => stream.ReadByte())).Message);
    }

    [Fact]
    public void AnUnfinishedFile_IsRefused()
    {
        var file = new MemoryStream();
        using (var writer = new SavedModelWriter(file)) writer.Add(Part("vae"), stream => stream.WriteByte(1));
        file.Position = 0;
        Refused(file, "no manifest");
    }

    [Fact]
    public void AFileThatContradictsItsManifest_IsRefused()
    {
        Refused(WithManifest(m => m["version"] = 2), "version 2");
        Refused(WithManifest(m => m["format"] = "other"), "unknown format");
        Refused(WithManifest(m => At(m, 0)["kind"] = "magic"), "unknown kind");
        Refused(WithManifest(m => At(m, 0)["entry"] = 9), "lacks the content");
        Refused(WithManifest(m => At(m, 0)["entry"] = 1), "bytes instead of");
        Refused(WithManifest(m => At(m, 1)["name"] = "vae"), "two parts");
        Refused(WithManifest(m => At(m, 0)["length"] = 3), "bytes instead of 3");
        Refused(WithManifest(m => At(m, 0)["sha256"] = "x"), "SHA-256");
        Refused(WithManifest(m => At(m, 0)["fileName"] = "../model.onnx"), "plain file name");
        Refused(WithManifest(m => At(m, 0).Remove("entry")), "either content or a reference");
        Refused(Changed(entries => entries.Add(("../evil", new byte[1]))), "does not list");
        Refused(Changed(entries => entries.Add(("parts/0", new byte[1]))), "two entries");
        Refused(Changed(_ => { }, CompressionLevel.Optimal), "compressed");
    }

    [Theory]
    [InlineData("model.onnx", true)]
    [InlineData("weights 1.data", true)]
    [InlineData("COM10.bin", true)]
    [InlineData("", false)]
    [InlineData("..", false)]
    [InlineData("a/b", false)]
    [InlineData("a\\b", false)]
    [InlineData("C:x", false)]
    [InlineData("nul", false)]
    [InlineData("Con.txt", false)]
    [InlineData("lpt1.onnx", false)]
    [InlineData("end.", false)]
    [InlineData("end ", false)]
    [InlineData("a\nb", false)]
    public void OnlyPlainFileNames_AreAccepted(string name, bool plain) => Assert.Equal(plain, SavedModelArchive.IsPlainFileName(name));

    [Fact]
    public void FilesOfOneGroup_NeedDifferentNames()
    {
        using var writer = new SavedModelWriter(new MemoryStream());
        SavedModelPart File(string name, string group, string fileName)
        {
            var part = Part(name);
            part.Group = group;
            part.FileName = fileName;
            return part;
        }
        writer.Add(File("a", "one", "model.onnx"), _ => { });
        writer.Add(File("b", "two", "model.onnx"), _ => { });
        Assert.Throws<InvalidDataException>(() => writer.Add(File("c", "one", "MODEL.onnx"), _ => { }));
    }

    // A stream that can only be read forward, like a download.
    private sealed class OneWay(Stream inner) : Stream
    {
        public override bool CanRead => true;
        public override bool CanSeek => false;
        public override bool CanWrite => false;
        public override long Length => throw new NotSupportedException();
        public override long Position { get => throw new NotSupportedException(); set => throw new NotSupportedException(); }
        public override int Read(byte[] buffer, int offset, int count) => inner.Read(buffer, offset, count);
        public override void Flush() { }
        public override long Seek(long offset, SeekOrigin origin) => throw new NotSupportedException();
        public override void SetLength(long value) => throw new NotSupportedException();
        public override void Write(byte[] buffer, int offset, int count) => throw new NotSupportedException();
    }
}
