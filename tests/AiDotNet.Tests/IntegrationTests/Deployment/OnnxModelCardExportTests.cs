using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.Data.Loaders;
using AiDotNet.Deployment.Configuration;
using AiDotNet.Onnx;
using AiDotNet.Onnx.Protobuf;
using AiDotNet.Regression;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.Deployment;

/// <summary>
/// #425 Phase 1: the model card configured with <c>ConfigureExport</c> is written to the ONNX file's
/// <c>producer_version</c>, <c>doc_string</c>, <c>model_version</c> and <c>metadata_props</c>, and onnxruntime import
/// reads it back as <see cref="OnnxModelMetadata.ModelCard"/>.
/// </summary>
public class OnnxModelCardExportTests
{
    private static ExportConfig Card() => new()
    {
        ModelName = "ridge-demo",
        ModelVersion = "3",
        ModelDescription = "Ridge regression for the ONNX model card test.",
        License = "Apache-2.0",
        Authors = new List<string> { "Ada", "Grace" },
        Tags = new List<string> { "regression", "tabular" },
        Properties = new Dictionary<string, string> { ["dataset"] = "synthetic-v1" }
    };

    [Fact(Timeout = 120000)]
    public async Task Export_writes_the_model_card_and_onnxruntime_reads_it_back()
    {
        var result = await new AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigureDataLoader(DataLoaders.FromMatrixVector(Features(40), Targets(40)))
            .ConfigureModel(new RidgeRegression<double>())
            .ConfigureExport(Card())
            .BuildAsync();

        string path = Path.Combine(Path.GetTempPath(), $"onnx-card-{Guid.NewGuid():N}.onnx");
        try
        {
            // The instance method goes through the deployment exporter, the stream overload through the extension.
            result.ExportToOnnx(path);
            using var stream = new MemoryStream();
            result.ExportToOnnx(stream);

            foreach (byte[] bytes in new[] { File.ReadAllBytes(path), stream.ToArray() })
            {
                var proto = ModelProto.Parser.ParseFrom(bytes);
                var props = proto.MetadataProps.ToDictionary(p => p.Key, p => p.Value);
                Assert.Equal("ridge-demo", props["name"]);
                Assert.Equal("3", props["version"]);
                Assert.Equal("Apache-2.0", props["license"]);
                Assert.Equal("[\"Ada\",\"Grace\"]", props["authors"]);
                Assert.Equal("[\"regression\",\"tabular\"]", props["tags"]);
                Assert.Equal("float64", props["element_type"]);
                Assert.Equal("synthetic-v1", props["dataset"]);
                Assert.Equal(3L, proto.ModelVersion);
                Assert.Equal("Ridge regression for the ONNX model card test.", proto.DocString);
                Assert.Equal("AiDotNet", proto.ProducerName);
                Assert.False(string.IsNullOrEmpty(proto.ProducerVersion));

                using var imported = new OnnxModel<float>(bytes);
                var card = Assert.IsType<OnnxModelMetadata>(imported.Metadata).ModelCard;
                Assert.Equal("ridge-demo", card.Name);
                Assert.Equal("3", card.Version);
                Assert.Equal("Ridge regression for the ONNX model card test.", card.Description);
                Assert.Equal("Apache-2.0", card.License);
                Assert.Equal(new[] { "Ada", "Grace" }, card.Authors);
                Assert.Equal(new[] { "regression", "tabular" }, card.Tags);
                Assert.Equal("float64", card.ElementType);
                Assert.Equal("synthetic-v1", card.Properties["dataset"]);
                Assert.Equal("AiDotNet", card.ProducerName);
            }
        }
        finally
        {
            if (File.Exists(path)) File.Delete(path);
        }
    }

    [Fact]
    public void Import_keeps_entries_it_cannot_parse_as_properties()
    {
        var props = new Dictionary<string, string>
        {
            ["license"] = "Some custom license text",
            ["tags"] = "not json",
            ["name"] = "external-model",
            ["framework"] = "other-tool"
        };

        var card = OnnxModelCard.FromOnnx(props, "doc string", "other-tool", "9.9");

        Assert.Equal("external-model", card.Name);
        Assert.Null(card.License);
        Assert.Empty(card.Tags);
        Assert.Equal("doc string", card.Description);
        Assert.Equal("Some custom license text", card.Properties["license"]);
        Assert.Equal("not json", card.Properties["tags"]);
        Assert.Equal("other-tool", card.Properties["framework"]);
        Assert.Equal("other-tool", card.ProducerName);
        Assert.Equal("9.9", card.ProducerVersion);
    }

    [Fact]
    public void Explicit_export_options_win_over_the_configured_card()
    {
        var explicitProps = new Dictionary<string, string> { ["owner"] = "team-a" };
        var options = OnnxModelCard.WithModelCard(
            new OnnxExportOptions { MetadataProps = explicitProps, ModelDescription = "explicit", ModelVersion = 7 },
            Card(), typeof(double));

        Assert.Same(explicitProps, options.MetadataProps);
        Assert.Equal("explicit", options.ModelDescription);
        Assert.Equal(7L, options.ModelVersion);
    }

    [Fact]
    public void An_explicit_description_is_also_the_description_property()
    {
        var options = OnnxModelCard.WithModelCard(new OnnxExportOptions { ModelDescription = "explicit" }, Card(), typeof(double));

        Assert.Equal("explicit", options.ModelDescription);
        var props = options.MetadataProps ?? throw new InvalidOperationException("No metadata_props.");
        Assert.Equal("explicit", props["description"]);
        Assert.Equal("explicit", OnnxModelCard.FromOnnx(props, options.ModelDescription, null, null).Description);
    }

    [Theory]
    [InlineData("[\"a\"] trailing-junk")]
    [InlineData("[\"a\"]]")]
    public void Import_keeps_an_array_with_trailing_content_as_a_property(string raw)
    {
        var card = OnnxModelCard.FromOnnx(new Dictionary<string, string> { ["tags"] = raw, ["authors"] = raw }, null, null, null);

        Assert.Empty(card.Tags);
        Assert.Empty(card.Authors);
        Assert.Equal(raw, card.Properties["tags"]);
        Assert.Equal(raw, card.Properties["authors"]);
    }

    [Fact]
    public void IncludeMetadata_false_leaves_out_the_description_and_version_header_fields()
    {
        var config = new AiDotNet.Deployment.Export.ExportConfiguration
        {
            ModelDescription = "configured",
            ModelVersion = "5",
            IncludeMetadata = false
        };

        var options = OnnxModelCard.ForExporter(13, config);

        Assert.Null(options.ModelDescription);
        Assert.Equal(0L, options.ModelVersion);
        Assert.Null(options.MetadataProps);

        config.IncludeMetadata = true;
        var included = OnnxModelCard.ForExporter(13, config);
        Assert.Equal("configured", included.ModelDescription);
        Assert.Equal(5L, included.ModelVersion);
    }

    [Fact]
    public void ExportConfig_rejects_a_property_that_shadows_a_card_field()
    {
        var config = new ExportConfig { Properties = new Dictionary<string, string> { ["license"] = "MIT" } };

        Assert.Throws<ArgumentException>(() => config.Validate());
    }

    private static Matrix<double> Features(int rows)
    {
        var x = new Matrix<double>(rows, 3);
        for (int i = 0; i < rows; i++)
        {
            for (int j = 0; j < 3; j++) x[i, j] = Math.Sin(0.37 * i + 1.1 * j);
        }

        return x;
    }

    private static Vector<double> Targets(int rows)
    {
        var x = Features(rows);
        var y = new Vector<double>(rows);
        for (int i = 0; i < rows; i++) y[i] = 2 * x[i, 0] - x[i, 1] + 0.5 * x[i, 2];
        return y;
    }
}
