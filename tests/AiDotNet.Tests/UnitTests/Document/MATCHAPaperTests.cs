using System.Xml.Linq;
using AiDotNet.Document;
using AiDotNet.Document.Options;
using AiDotNet.Document.PixelToSequence;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Document;

/// <summary>
/// MatCha: the network is Pix2Struct's, which <see cref="Pix2StructPaperTests"/> compares with the official code; here are its own
/// sizes and its tables.
/// </summary>
public sealed class MATCHAPaperTests
{
    // The form in which DePlot writes a chart's table (Liu et al. 2023, "DePlot", Sec. 3).
    private const string Written = "TITLE | Visitors <0x0A> Year | Adults, paying | \"Free\" <0x0A> 2020 | 1.5 | <b> <0x0A> 2021 | 7 |";

    public MATCHAPaperTests() => TestModuleInitializer.EnsureInitialized();

    [Fact]
    public void Defaults_AreThePublishedCheckpoints()
    {
        var options = new MATCHAOptions();
        Assert.Equal((768, 2048, 64, 12, 12, 12), (options.HiddenDim, options.FeedForwardDim, options.KeyValueDim, options.NumHeads, options.NumEncoderLayers, options.NumDecoderLayers));
        Assert.Equal((2048, 16, 50244), (options.MaxPatches, options.PatchSize, options.VocabSize));
        options.Validate();
    }

    [Fact]
    public void AWrittenTable_BecomesCells()
    {
        var table = MATCHA<double>.ParseTable(Written, 0.25);
        Assert.Equal((4, 3), (table.NumRows, table.NumColumns));
        Assert.Equal(new[] { 1 }, table.HeaderRows);
        Assert.Equal(new[] { "Year", "Adults, paying", "\"Free\"" }, table.Cells.Where(c => c.IsHeader).Select(c => c.Text));
        Assert.Equal(new[] { "2021", "7", "" }, table.ToStringGrid()[3]);
        Assert.Equal(0.25, table.Confidence);
        Assert.Equal(0, MATCHA<double>.ParseTable(" ", 0.0).NumRows);
    }

    [Fact]
    public void Exports_KeepEveryCellReadable()
    {
        var table = MATCHA<double>.ParseTable(Written, 1.0);
        string Export(TableExportFormat format) => MATCHA<double>.Export(table, format).Replace("\r\n", "\n");
        Assert.Equal("TITLE,Visitors,\nYear,\"Adults, paying\",\"\"\"Free\"\"\"\n2020,1.5,<b>\n2021,7,\n", Export(TableExportFormat.CSV));
        var rows = Newtonsoft.Json.Linq.JArray.Parse(Export(TableExportFormat.JSON));
        Assert.Equal(2, rows.Count);
        Assert.Equal("<b>", (string?)rows[0]["\"Free\""]);
        Assert.Contains("<th>Adults, paying</th>", Export(TableExportFormat.HTML));
        Assert.Contains("<td>&lt;b&gt;</td>", Export(TableExportFormat.HTML));
        Assert.StartsWith("TITLE Visitors\n| Year | Adults, paying | \"Free\" |\n| --- | --- | --- |\n| 2020 |", Export(TableExportFormat.Markdown));
        XNamespace sheet = "urn:schemas-microsoft-com:office:spreadsheet";
        var data = XDocument.Parse(Export(TableExportFormat.Excel)).Descendants(sheet + "Data").ToList();
        Assert.Equal(12, data.Count);
        Assert.Equal(("1.5", "Number"), (data[7].Value, (string?)data[7].Attribute(sheet + "Type")));
        Assert.Equal(("<b>", "String"), (data[8].Value, (string?)data[8].Attribute(sheet + "Type")));
    }

    [Fact]
    public void Charts_AreReadAsTheTextTheModelWrites()
    {
        var options = Pix2StructPaperTests.Shrink(new MATCHAOptions { TablePrompt = "" });
        using var model = new MATCHA<double>(Pix2StructPaperTests.Architecture(), options, Pix2StructPaperTests.Tokenizer());
        Pix2StructPaperTests.Load(model);
        var chart = Pix2StructPaperTests.FirstPage();
        string text = model.ParseScreenshot(chart);
        var table = model.RecognizeStructure(chart);
        Assert.Equal(MATCHA<double>.ParseTable(text, table.Confidence).ToStringGrid(), table.ToStringGrid());
        Assert.InRange(table.Confidence, 0.0, 1.0);
        Assert.Equal(table.NumRows > 0 ? 1 : 0, model.ExtractTableContent(chart).Count());
        Assert.Throws<NotSupportedException>(() => model.DetectTables(chart));

        options.TablePrompt = "a";
        string? asked = null;
        options.QuestionRenderer = question =>
        {
            asked = question;
            return Tensor<double>.CreateDefault(new[] { 3, 4, 12 }, 1.0);
        };
        model.RecognizeStructure(chart);
        Assert.Equal("a", asked);
    }
}
